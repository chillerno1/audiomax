const std = @import("std");
const golden = @import("golden.zig");
const metal = @import("metal.zig");
const weights = @import("model_weights.zig");
const conditioner = @import("conditioner.zig");
const dit = @import("dit.zig");
const sampler = @import("sampler.zig");
const allocator = std.testing.allocator;
const io = std.testing.io;
const Slice = metal.BufferSlice;

const Metrics = struct {
    finite: usize = 0,
    max_abs: f64 = 0,
    rel_l2: f64 = 0,
    cosine: f64 = 0,
};

fn differences(actual: []align(1) const f16, expected: anytype) !Metrics {
    try std.testing.expectEqual(expected.len, actual.len);
    var m = Metrics{};
    var err_sq: f64 = 0;
    var a_sq: f64 = 0;
    var e_sq: f64 = 0;
    var dot: f64 = 0;
    for (actual, expected) |a, e| {
        if (!std.math.isFinite(a) or !std.math.isFinite(e)) continue;
        m.finite += 1;
        const aa: f64 = a;
        const ee: f64 = e;
        const delta = aa - ee;
        m.max_abs = @max(m.max_abs, @abs(delta));
        err_sq += delta * delta;
        a_sq += aa * aa;
        e_sq += ee * ee;
        dot += aa * ee;
    }
    m.rel_l2 = @sqrt(err_sq / e_sq);
    m.cosine = dot / @sqrt(a_sq * e_sq);
    return m;
}

fn report(label: []const u8, m: Metrics) void {
    std.debug.print("\n{s} finite={d} rel_l2={d:.7} max_abs={d:.7} cosine={d:.8}\n", .{ label, m.finite, m.rel_l2, m.max_abs, m.cosine });
}

fn validate(label: []const u8, actual: []align(1) const f16, expected: []align(1) const f16, max_rel_l2: f64) !void {
    const m = try differences(actual, expected);
    report(label, m);
    try std.testing.expectEqual(actual.len, m.finite);
    try std.testing.expect(m.rel_l2 < max_rel_l2);
    try std.testing.expect(m.cosine > 0.9995);
}

fn tensor(blob: golden.Binary, comptime T: type, field: []const u8) ![]align(1) const T {
    return (try blob.tensor(field)).asSlice(T);
}

fn upload(ctx: metal.MetalCtx, values: []align(1) const f16) !metal.MetalBuf {
    const buf = try ctx.allocShared(values.len * @sizeOf(f16));
    @memcpy(buf.asSlice(f16)[0..values.len], values);
    return buf;
}

fn checkConditioning(fixtures: golden.Fixtures, model: *dit.DiT, cross: []f16, global: []f16) !void {
    const embeds = try fixtures.loadBinary("t5gemma_embeds_synth.bin");
    defer embeds.deinit();
    const mask = try fixtures.loadBinary("t5gemma_mask_synth.bin");
    defer mask.deinit();
    const empty_embeds = try fixtures.loadBinary("t5gemma_embeds_empty.bin");
    defer empty_embeds.deinit();
    const empty_mask = try fixtures.loadBinary("t5gemma_mask_empty.bin");
    defer empty_mask.deinit();
    const prompt: conditioner.Prompt = .{ .embeddings = try tensor(embeds, f16, "embeds"), .mask = try tensor(mask, i32, "mask") };
    const negative: conditioner.Prompt = .{ .embeddings = try tensor(empty_embeds, f16, "embeds"), .mask = try tensor(empty_mask, i32, "mask") };
    const cross_len = conditioner.cross_tokens * conditioner.channels;
    const global_len = conditioner.channels;
    for ([_]struct { file: []const u8, seconds: f32 }{
        .{ .file = "cond_30s.bin", .seconds = 30 },
        .{ .file = "cond_5s.bin", .seconds = 5 },
    }) |case| {
        const fixture = try fixtures.loadBinary(case.file);
        defer fixture.deinit();
        try model.conditioner.buildCfgInto(prompt, null, case.seconds, 3, cross, global);
        const x = try differences(cross[0..cross_len], try tensor(fixture, f16, "cross_attn_cond_raw"));
        const g = try differences(global[0..global_len], try tensor(fixture, f16, "global_cond_raw"));
        report(case.file, x);
        report("seconds token", g);
        try std.testing.expectEqual(cross_len, x.finite);
        try std.testing.expectEqual(global_len, g.finite);
        try std.testing.expect(x.max_abs < 1e-3 and g.max_abs < 1e-3);
        for (cross[cross_len..]) |v| try std.testing.expectEqual(@as(f16, 0), v);
        try std.testing.expectEqualSlices(f16, global[0..global_len], global[global_len..]);
    }
    try model.conditioner.buildCfgInto(prompt, negative, 5, 3, cross, global);
    try std.testing.expectEqualSlices(f16, global[0..global_len], cross[cross.len - global_len ..]);
    for (negative.mask, 0..) |m, row| {
        const expected = if (m == 0) &model.conditioner.padding else negative.embeddings[row * global_len ..][0..global_len];
        try std.testing.expectEqualSlices(u8, std.mem.asBytes(expected), std.mem.asBytes(cross[cross_len + row * global_len ..][0..global_len]));
    }
}

fn checkForward(ctx: metal.MetalCtx, model: *dit.DiT, fixtures: golden.Fixtures, name: []const u8, inpaint: bool) !void {
    const fixture = try fixtures.loadBinary(name);
    defer fixture.deinit();
    var x = try upload(ctx, try tensor(fixture, f16, "x"));
    defer x.deinit();
    var cross = try upload(ctx, try tensor(fixture, f16, "cross"));
    defer cross.deinit();
    var global = try upload(ctx, try tensor(fixture, f16, "gcond"));
    defer global.deinit();
    var local = if (inpaint) try upload(ctx, try tensor(fixture, f16, "local_add_cond")) else null;
    defer if (local) |b| b.deinit();
    var velocity = try ctx.allocShared(x.len());
    defer velocity.deinit();
    const shape: dit.Shape = .{ .batch = 1, .latent = 54 };
    var prepared: dit.PreparedContext = .{};
    defer prepared.deinit();
    try model.reserve(ctx, shape);
    try prepared.reserve(ctx, shape, inpaint);
    const sigma = (try tensor(fixture, f32, "t"))[0];
    try ctx.begin(true);
    errdefer ctx.discard();
    try model.prepareContextInto(ctx, Slice.whole(&cross), Slice.whole(&global), if (local) |*b| Slice.whole(b) else null, &prepared);
    try model.forwardStepInto(ctx, Slice.whole(&x), &.{sigma}, &prepared, Slice.whole(&velocity));
    _ = try ctx.commitWait();
    try validate(name, velocity.asSlice(f16), try tensor(fixture, f16, "v"), 1e-2);
}

fn checkReplay(ctx: metal.MetalCtx, session: *sampler.SamplerSession, fixtures: golden.Fixtures, name: []const u8, cfg: f32, apg: f32, cross: Slice, global: Slice) !void {
    const fixture = try fixtures.loadBinary(name);
    defer fixture.deinit();
    const schedule = try tensor(fixture, f32, "schedule");
    const x_init = try tensor(fixture, f16, "x_init");
    const eps = try tensor(fixture, f16, "eps");
    const states = try tensor(fixture, f16, "x_steps");
    var native_schedule: [9]f32 = undefined;
    try sampler.buildPingpongSchedule(&native_schedule, 1, true);
    for (&native_schedule, schedule) |a, b| try std.testing.expectApproxEqAbs(b, a, 3e-7);
    try session.prepare(ctx, .{ .latent = 54, .cfg = cfg, .apg = apg }, cross, global, .{ .x_init = x_init, .eps = eps, .schedule = schedule });
    // CFG amplifies differences in the two FP16 forwards across the replay.
    const max_rel_l2: f64 = if (cfg == 1) 1e-2 else 2e-2;
    std.debug.print("\n{s}\n", .{name});
    for (0..8) |i| {
        const ms = try session.step(ctx);
        var label: [64]u8 = undefined;
        try validate(try std.fmt.bufPrint(&label, "step {d} ({d:.1} ms)", .{ i + 1, ms }), sessionState(session), states[i * x_init.len ..][0..x_init.len], max_rel_l2);
    }
    try std.testing.expect(session.done());
    try validate("final", sessionState(session), try tensor(fixture, f16, "x_final"), max_rel_l2);
    if (cfg == 1) {
        const stock = try fixtures.loadBinary("dit_8step_stock_cli.bin");
        defer stock.deinit();
        for ([_][]const u8{ "schedule", "x_init", "eps" }) |field| {
            try std.testing.expectEqualSlices(u8, (try fixture.tensor(field)).bytes, (try stock.tensor(field)).bytes);
        }
        const stock_final = try tensor(stock, f32, "x_final");
        report("stock CLI final drift", try differences(sessionState(session), stock_final));
        report("strict fixture vs stock CLI final drift", try differences(try tensor(fixture, f16, "x_final"), stock_final));
    }
}

fn sessionState(session: *sampler.SamplerSession) []const f16 {
    const slice = session.state() catch unreachable;
    return slice.buf.asSlice(f16)[0 .. slice.byte_len / @sizeOf(f16)];
}

fn checkModes(ctx: metal.MetalCtx, session: *sampler.SamplerSession, cross: Slice, global: Slice) !void {
    const length = 3;
    const count = length * dit.IO_CHANNELS;
    var init: [count]f16 = @splat(0.75);
    init[0] = @bitCast(@as(u16, 0x8000));
    const options: sampler.Options = .{ .latent = length, .steps = 1, .sigma_max = 0.4 };
    try session.prepare(ctx, options, cross, global, .{});
    var noise: [count]f16 = undefined;
    @memcpy(&noise, sessionState(session));
    var a2a = options;
    a2a.mode = .{ .audio_to_audio = &init };
    a2a.sigma_max = 0.009;
    try std.testing.expectError(error.InvalidAudioSigma, session.prepare(ctx, a2a, cross, global, .{}));
    a2a.sigma_max = options.sigma_max;
    try session.prepare(ctx, a2a, cross, global, .{});
    for (sessionState(session), noise, init) |actual, pure, initial| {
        const expected = @as(f16, initial * @as(f16, 0.6)) + @as(f16, pure * @as(f16, 0.4));
        try std.testing.expectEqual(expected, actual);
    }
    _ = try session.runAll(ctx);

    const mask = [_]u8{ 1, 0, 1 };
    var paint = options;
    paint.cfg = 3;
    paint.apg = 0.5;
    paint.mode = .{ .inpaint = .{ .latents = &init, .mask = &mask } };
    try session.prepare(ctx, paint, cross, global, .{});
    try std.testing.expectEqualSlices(f16, &noise, sessionState(session));
    _ = try session.runAll(ctx);
    var changed: usize = 0;
    for (sessionState(session), 0..) |actual, i| {
        try std.testing.expect(std.math.isFinite(actual));
        if (mask[i % length] == 1) {
            try std.testing.expectEqual(@as(u16, @bitCast(init[i])), @as(u16, @bitCast(actual)));
        } else if (actual != init[i]) changed += 1;
    }
    try std.testing.expect(changed > 0);
}

test "Pingpong schedule endpoints and subunit sigma shift" {
    var linear: [5]f32 = undefined;
    var shifted: [5]f32 = undefined;
    try sampler.buildPingpongSchedule(&linear, 0.5, false);
    try sampler.buildPingpongSchedule(&shifted, 0.5, true);
    try std.testing.expectEqualSlices(f32, &.{ 0.5, 0.375, 0.25, 0.125, 0 }, &linear);
    try std.testing.expectEqual(@as(f32, 0.5), shifted[0]);
    try std.testing.expectApproxEqAbs(@as(f32, 0.5 * (1 + (2.0 / (1.0 + @exp(-1.075)) - 1.0))), shifted[1], 1e-7);
    try std.testing.expectEqual(@as(f32, 0), shifted[4]);
}

test "SA3 conditioner, DiT, Pingpong goldens and warm generation latency" {
    const dir = golden.envDir() orelse return error.SkipZigTest;
    const models = weights.envModelsDir() orelse return error.SkipZigTest;
    const fixtures = try golden.Fixtures.open(allocator, io, dir);
    defer fixtures.deinit();
    const library = try allocator.dupeSentinel(u8, @import("test_options").metallib, 0);
    defer allocator.free(library);
    const ctx = try metal.MetalCtx.init(library);
    defer ctx.deinit();
    var load_metrics: weights.Metrics = undefined;
    var model = try dit.DiT.load(allocator, io, ctx, models, &load_metrics);
    defer model.deinit();
    const cross_len = dit.CROSS_TOKENS * dit.COND_TOKEN_DIM;
    const global_len = dit.GLOBAL_COND_DIM;
    var cross = try ctx.allocShared(2 * cross_len * @sizeOf(f16));
    defer cross.deinit();
    var global = try ctx.allocShared(2 * global_len * @sizeOf(f16));
    defer global.deinit();
    try checkConditioning(fixtures, &model, cross.asSlice(f16), global.asSlice(f16));
    try checkForward(ctx, &model, fixtures, "dit_step_t2a.bin", false);
    try checkForward(ctx, &model, fixtures, "dit_step_inpaint.bin", true);

    var session = try sampler.SamplerSession.init(allocator, &model, ctx);
    defer session.deinit();
    const cond5 = try fixtures.loadBinary("cond_5s.bin");
    defer cond5.deinit();
    const cross5 = try tensor(cond5, f16, "cross_attn_cond_raw");
    const global5 = try tensor(cond5, f16, "global_cond_raw");
    @memcpy(cross.asSlice(f16)[0..cross_len], cross5);
    @memset(cross.asSlice(f16)[cross_len..], 0);
    @memcpy(global.asSlice(f16)[0..global_len], global5);
    @memcpy(global.asSlice(f16)[global_len..], global5);
    const raw_cross = Slice.whole(&cross);
    const raw_global = Slice.whole(&global);
    try checkReplay(ctx, &session, fixtures, "dit_8step_cfg1.bin", 1, 0, raw_cross, raw_global);
    try checkReplay(ctx, &session, fixtures, "dit_8step_cfg3_apg1.bin", 3, 1, raw_cross, raw_global);
    try checkModes(ctx, &session, raw_cross, raw_global);

    for ([_]struct { seconds: f32, latent: u32 }{ .{ .seconds = 30, .latent = 323 }, .{ .seconds = 120, .latent = 1292 } }) |case| {
        const time = global.asSlice(f16)[0..global_len];
        model.conditioner.seconds_total.embed(case.seconds, time);
        @memcpy(cross.asSlice(f16)[cross_len - global_len .. cross_len], time);
        const options: sampler.Options = .{ .latent = case.latent };
        try session.prepare(ctx, options, raw_cross, raw_global, .{});
        _ = try session.runAll(ctx);
        try session.prepare(ctx, options, raw_cross, raw_global, .{});
        const sample_ms = try session.runAll(ctx);
        for (sessionState(&session)) |value| try std.testing.expect(std.math.isFinite(value));
        std.debug.print("\n{s} warm {d}s T_lat={d}, CFG=1, prepare + 8 steps: {d:.2} ms ({d:.2} + {d:.2})\n", .{ ctx.deviceName(), case.seconds, case.latent, session.prepare_gpu_ms + sample_ms, session.prepare_gpu_ms, sample_ms });
    }

    // Exercise the longest supported sequence with the larger CFG batch.
    try session.prepare(ctx, .{ .latent = dit.MAX_LATENTS, .steps = 1, .cfg = 3 }, raw_cross, raw_global, .{});
    _ = try session.step(ctx);
    try std.testing.expectEqual(@as(usize, dit.IO_CHANNELS * dit.MAX_LATENTS), sessionState(&session).len);
    for (sessionState(&session)) |value| try std.testing.expect(std.math.isFinite(value));
}

test "GPU CFG and APG blend orthogonal and parallel denoised components" {
    const abi = @import("kernel_abi");
    const library = try allocator.dupeSentinel(u8, @import("test_options").metallib, 0);
    defer allocator.free(library);
    const ctx = try metal.MetalCtx.init(library);
    defer ctx.deinit();
    const apg = try ctx.getKernel("am_dit_apg");
    const mix = try ctx.getKernel("am_dit_sample");
    const count = dit.IO_CHANNELS;
    const x_values: [count]f16 = @splat(0.25);
    var v_values: [2 * count]f16 = @splat(0.5);
    // With sigma=0.5, cond_d=(1,0,...) and diff=(0.5,0.25,0,...).
    v_values[0] = -1.5;
    v_values[count] = -0.5;
    v_values[count + 1] = 1;
    var x = try upload(ctx, &x_values);
    defer x.deinit();
    var v = try upload(ctx, &v_values);
    defer v.deinit();
    var out = try ctx.allocShared(count * @sizeOf(f16));
    defer out.deinit();
    var projection = try ctx.allocShared(@sizeOf(f32));
    defer projection.deinit();

    for ([_]f32{ 0, 0.5, 1, 1 }, [_]f16{ 2, 1.5, 1, -1 }) |strength, first| {
        if (first == -1) {
            // cond_d=0 exercises the norm floor. The guidance is all orthogonal.
            v.asSlice(f16)[0] = 0.5;
        }
        const params: abi.AMDitSample = .{ .count = count, .latent = 1, .flags = 0, .current = 0.5, .next = 0, .cfg = 3, .apg = strength };
        try ctx.begin(true);
        errdefer ctx.discard();
        if (strength > 0) {
            ctx.setBuf(&x, 0, 0);
            ctx.setBuf(&v, 0, 1);
            ctx.setBuf(&projection, 0, 2);
            ctx.setBytes(std.mem.asBytes(&params), 3);
            ctx.dispatchThreadgroups(apg, .{ 1, 1, 1 }, .{ 256, 1, 1 });
            ctx.barrier();
        }
        for ([_]*metal.MetalBuf{ &x, &v, &x, &projection, &x, &x, &out }, 0..) |buffer, slot| {
            ctx.setBuf(buffer, 0, @intCast(slot));
        }
        ctx.setBytes(std.mem.asBytes(&params), 7);
        ctx.dispatchThreadgroups(mix, .{ count / 128, 1, 1 }, .{ 128, 1, 1 });
        _ = try ctx.commitWait();
        try std.testing.expectEqual(first, out.asSlice(f16)[0]);
        try std.testing.expectEqual(@as(f16, 0.5), out.asSlice(f16)[1]);
        for (out.asSlice(f16)[2..]) |value| try std.testing.expectEqual(@as(f16, 0), value);
    }
}
