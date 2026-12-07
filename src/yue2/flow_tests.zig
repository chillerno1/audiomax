const std = @import("std");
const yue2 = @import("yue2");
const flow = yue2.flow;
const common = yue2.common;
const testing = std.testing;
const allocator = testing.allocator;
const latent = common.latent_channels;
const e2e = "e2e_inst_4s/dump/";

fn fixtures() !yue2.golden.Fixtures {
    return yue2.golden.Fixtures.open(allocator, testing.io, yue2.golden.envDir()) catch |err| {
        if (err == error.FileNotFound and std.c.getenv("AUDIOMAX_YUE2_GOLDEN_DIR") == null) return error.SkipZigTest;
        return err;
    };
}

fn modelPath() ![]u8 {
    const dir = yue2.envYue2Dir() orelse return error.SkipZigTest;
    return std.fs.path.join(allocator, &.{ dir, common.backbone_file });
}

fn context() !yue2.metal.MetalCtx {
    return .init(@import("test_options").metallib ++ "");
}

fn cosine(name: []const u8, actual: []const f32, expected: []align(1) const f32, threshold: f64) !void {
    try testing.expectEqual(expected.len, actual.len);
    var aa: f64 = 0;
    var bb: f64 = 0;
    var ab: f64 = 0;
    for (actual, expected) |x, y| {
        const a: f64 = x;
        const b: f64 = y;
        aa += a * a;
        bb += b * b;
        ab += a * b;
    }
    const similarity = ab / @sqrt(aa * bb);
    std.debug.print("  {s}: cosine {d:.12}\n", .{ name, similarity });
    try testing.expect(similarity >= threshold);
}

fn rawParity(f: yue2.golden.Fixtures, comptime base: []const u8, actual: []const f32, threshold: f64) !void {
    inline for (.{ "_cpu.bin", "_mtl.bin" }) |suffix| {
        const expected = try f.loadTensor(f32, base ++ suffix);
        defer expected.deinit();
        try cosine(base ++ suffix, actual, expected.data, threshold);
    }
}

const Dump = struct {
    bytes: []u8,
    values: []align(1) const f32,

    fn load(f: yue2.golden.Fixtures, name: []const u8, shape: []const u32) !Dump {
        var path: [128]u8 = undefined;
        const bytes = try f.readFile(try std.fmt.bufPrint(&path, "{s}{s}", .{ e2e, name }));
        errdefer allocator.free(bytes);
        const header = 4 * (1 + shape.len);
        try testing.expect(bytes.len >= header);
        try testing.expectEqual(shape.len, std.mem.readInt(u32, bytes[0..4], .little));
        var count: usize = 1;
        for (shape, 1..) |dim, i| {
            try testing.expectEqual(dim, std.mem.readInt(u32, bytes[4 * i ..][0..4], .little));
            count *= dim;
        }
        try testing.expectEqual(header + count * @sizeOf(f32), bytes.len);
        return .{ .bytes = bytes, .values = std.mem.bytesAsSlice(f32, bytes[header..]) };
    }

    fn deinit(self: Dump) void {
        allocator.free(self.bytes);
    }
};

test "YuE2 Sound Flow fixed velocity and four-step midpoint Ruach parity" {
    const path = try modelPath();
    defer allocator.free(path);
    const f = try fixtures();
    defer f.deinit();
    const ctx = try context();
    defer ctx.deinit();
    const engine = try flow.Engine.init(allocator, ctx, path);
    defer engine.deinit();

    // Use a padded capacity to exercise the per-layer stride and live prefix end.
    var kv = try common.KvStream.init(ctx, .checkpoint, 64);
    defer kv.deinit();
    kv.used_rows = 59;
    for ([_][]const u8{ "ar_sealed_kv_k.bin", "ar_sealed_kv_v.bin" }, [_]yue2.metal.MetalBuf{ kv.k, kv.v }) |name, buffer| {
        const source = try f.loadTensor(f16, name);
        defer source.deinit();
        const live = kv.used_rows * kv.rowBytes();
        const stride = kv.capacity_rows * kv.rowBytes();
        for (0..kv.num_layers) |layer| {
            const dst = buffer.bytes()[layer * stride ..][0..stride];
            @memcpy(dst[0..live], std.mem.sliceAsBytes(source.data)[layer * live ..][0..live]);
            @memset(dst[live..], 0xff);
        }
    }

    const source = try f.loadTensor(f32, "noise_4646_t16.bin");
    defer source.deinit();
    var noise: [16 * latent]f32 = undefined;
    @memcpy(&noise, source.data);
    var session = try flow.FlowSession.init(engine, &kv, .{ .frames = 16, .steps = 4, .solver = .midpoint, .initial_noise = &noise });
    defer session.deinit();

    try rawParity(f, "nar_vel_t0", try session.velocity(&noise, 0), 0.9999);
    try rawParity(f, "nar_vel_t20", try session.velocity(&noise, 20), 0.9999);
    for (1..5) |step| {
        try session.advance();
        try testing.expectEqual(step, session.completed_steps);
    }
    try testing.expect(session.done());
    try rawParity(f, "nar_midpoint4", session.latents(), 0.9999);
}

test "YuE2 Sound Flow eight-step AB2 E2E Ruach parity" {
    const path = try modelPath();
    defer allocator.free(path);
    const f = try fixtures();
    defer f.deinit();
    const ctx = try context();
    defer ctx.deinit();
    const ids = try Dump.load(f, "ar_ids.bin", &.{137});
    defer ids.deinit();
    var tokens: [137]u32 = undefined;
    for (&tokens, ids.values) |*token, value| token.* = @intFromFloat(value);
    var kv = try common.KvStream.init(ctx, .checkpoint, 144);
    defer kv.deinit();
    {
        const ar = try yue2.ar.Engine.init(allocator, ctx, path);
        defer ar.deinit();
        _ = try ar.prefill(&kv, &tokens, null);
    }

    const frames = 100;
    const source = try Dump.load(f, "noise.bin", &.{ frames, latent });
    defer source.deinit();
    var noise: [frames * latent]f32 = undefined;
    @memcpy(&noise, source.values);
    const engine = try flow.Engine.init(allocator, ctx, path);
    defer engine.deinit();
    var session = try flow.FlowSession.init(engine, &kv, .{ .frames = frames, .steps = 8, .initial_noise = &noise });
    defer session.deinit();
    for (0..8) |step| {
        try session.advance();
        try testing.expectEqual(step + 1, session.completed_steps);
        if (step < 2) {
            const name = if (step == 0) "nar_step0_xt.bin" else "nar_step1_xt.bin";
            const expected = try Dump.load(f, name, &.{ frames, latent });
            defer expected.deinit();
            try cosine(name, session.latents(), expected.values, 0.999);
        }
    }
    try testing.expect(session.done());
    const expected = try Dump.load(f, "nar_x0.bin", &.{ frames, latent });
    defer expected.deinit();
    try cosine("nar_x0.bin", session.latents(), expected.values, 0.999);
}

test "YuE2 Sound Flow one-frame Euler and Heun complete in bounded ticks" {
    const path = try modelPath();
    defer allocator.free(path);
    const ctx = try context();
    defer ctx.deinit();
    const engine = try flow.Engine.init(allocator, ctx, path);
    defer engine.deinit();
    var kv = try common.KvStream.init(ctx, .checkpoint, 1);
    defer kv.deinit();
    @memset(kv.k.bytes(), 0);
    @memset(kv.v.bytes(), 0);
    kv.used_rows = 1;

    for ([_]flow.Solver{ .euler, .heun }) |solver| {
        var session = try flow.FlowSession.init(engine, &kv, .{ .frames = 1, .steps = 2, .solver = solver, .seed = 4646 });
        defer session.deinit();
        var expected: [latent]f32 = session.latents()[0..latent].*;
        var first: [latent]f32 = (try session.velocity(&expected, 20))[0..latent].*;
        if (solver == .heun) {
            var predictor: [latent]f32 = undefined;
            for (&predictor, expected, first) |*dst, x, v| dst.* = x - 0.5 * v;
            const second = try session.velocity(&predictor, 0);
            for (&expected, first, second) |*x, v1, v2| x.* -= 0.25 * (v1 + v2);
        } else {
            for (&expected, first) |*x, v| x.* -= 0.5 * v;
        }
        try session.advance();
        try testing.expect(!session.done());
        try testing.expectEqualSlices(f32, &expected, session.latents());

        first = (try session.velocity(&expected, 0))[0..latent].*;
        for (&expected, first) |*x, v| x.* -= 0.5 * v;
        try session.advance();
        try testing.expect(session.done());
        try session.advance();
        try testing.expectEqualSlices(f32, &expected, session.latents());
    }
}

test "YuE2 Sound Flow warm velocity at 30 seconds and three minutes" {
    const path = try modelPath();
    defer allocator.free(path);
    const ctx = try context();
    defer ctx.deinit();
    const engine = try flow.Engine.init(allocator, ctx, path);
    defer engine.deinit();
    std.debug.print("\n  {s}, flow weight arena {d} bytes\n", .{ ctx.deviceName(), engine.residentBytes() });

    for ([_]struct { frames: usize, prefix: usize }{ .{ .frames = 750, .prefix = 1500 }, .{ .frames = 4500, .prefix = 6000 } }) |size| {
        var kv = try common.KvStream.init(ctx, .checkpoint, size.prefix);
        defer kv.deinit();
        @memset(kv.k.bytes(), 0);
        @memset(kv.v.bytes(), 0);
        kv.used_rows = size.prefix;
        var session = try flow.FlowSession.init(engine, &kv, .{ .frames = size.frames, .seed = 4646 });
        defer session.deinit();

        _ = try session.velocity(session.latents(), 0);
        const start: std.Io.Clock.Timestamp = .now(testing.io, .awake);
        const result = try session.velocity(session.latents(), 0);
        const wall_ms = @as(f64, @floatFromInt(start.durationTo(.now(testing.io, .awake)).raw.toNanoseconds())) / 1e6;
        try testing.expectEqual(size.frames * latent, result.len);
        for (result) |v| try testing.expect(std.math.isFinite(v));
        try testing.expect(session.scratchBytes() < 512 * 1024 * 1024);
        std.debug.print("  T={d}, A={d}: {d:.3} ms/eval wall, {d:.3} ms/eval GPU, {d:.3} s projected for 48 steps, {d} bytes scratch\n", .{
            size.frames, size.prefix, wall_ms, session.last_gpu_ms, wall_ms * 48 / 1000, session.scratchBytes(),
        });
    }
}
