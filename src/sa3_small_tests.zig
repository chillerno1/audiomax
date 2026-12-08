const std = @import("std");
const api = @import("backend.zig");
const small = @import("sa3_small_backend.zig");
const dit = @import("dit_small.zig");
const codec = @import("same_s.zig");
const sampler = @import("sampler.zig");
const metal = @import("metal.zig");
const weights = @import("model_weights.zig");
const golden = @import("golden.zig");
const registry_mod = @import("registry.zig");
const wav = @import("wav.zig");
const cli = @import("cli_tools.zig");

const allocator = std.testing.allocator;
const io = std.testing.io;
const Slice = metal.BufferSlice;
const fixture_dir = "/tmp/audiomax_sa3_small_golden";
const prompt = "TrackType: Music, VocalType: Instrumental, Warm acoustic piano arpeggios and cello swell, 90 BPM";

fn context() !api.Context {
    return .{ .allocator = allocator, .io = io, .metal = try .init(@import("test_options").metallib ++ "") };
}

fn modelsDir() ![]const u8 {
    return weights.envModelsDir() orelse error.SkipZigTest;
}

fn openFixtures() !golden.Fixtures {
    const path = if (std.c.getenv("AUDIOMAX_SA3_SMALL_GOLDEN_DIR")) |p| std.mem.span(p) else fixture_dir;
    return golden.Fixtures.open(allocator, io, path) catch |err| switch (err) {
        error.FileNotFound => error.SkipZigTest,
        else => err,
    };
}

fn tensor(fixture: golden.Binary, comptime T: type, field: []const u8) ![]align(1) const T {
    return (try fixture.tensor(field)).asSlice(T);
}

fn upload(ctx: metal.MetalCtx, comptime T: type, values: []align(1) const T) !metal.MetalBuf {
    const buf = try ctx.allocShared(values.len * @sizeOf(T));
    @memcpy(buf.asSlice(T)[0..values.len], values);
    return buf;
}

fn compare(label: []const u8, actual: anytype, expected: anytype, minimum: f64) !void {
    @setFloatMode(.strict);
    try std.testing.expectEqual(expected.len, actual.len);
    var aa: f64 = 0;
    var bb: f64 = 0;
    var ab: f64 = 0;
    for (actual, expected) |a, b| {
        if (!std.math.isFinite(a) or !std.math.isFinite(b)) return error.NonFiniteOutput;
        const x: f64 = a;
        const y: f64 = b;
        aa += x * x;
        bb += y * y;
        ab += x * y;
    }
    const cosine = ab / @sqrt(aa * bb);
    std.debug.print("\n{s}: cosine {d:.9}\n", .{ label, cosine });
    try std.testing.expect(cosine >= minimum);
}

test "Small-Music discovers three components and preserves Medium's registry position" {
    var registry: registry_mod.ModelRegistry = .{};
    var bundles: registry_mod.Bundles = .{};
    try bundles.discover(&registry, allocator, io, .{});
    try std.testing.expectEqual(@as(?usize, 0), registry.find(api.default_model));
    try std.testing.expectEqual(@as(?usize, 1), registry.find(small.id));
    const backend = registry.storage[1].backend;
    const model = backend.describe();
    try std.testing.expect(!model.available);
    const expected = [_][]const u8{ "t5gemma_f16.npz", dit.filename, codec.filename };
    try std.testing.expectEqual(expected.len, model.missing_components.len);
    for (expected, model.missing_components) |a, b| try std.testing.expectEqualStrings(a, b);
    try std.testing.expectEqualSlices(api.InputRole, &.{ .prompt, .negative_prompt }, model.accepted_input_roles);
    try std.testing.expect(model.supports.progress_events and model.supports.negative_prompt);
    try std.testing.expectError(error.UnsupportedAudioToAudio, backend.estimate(.{ .model = small.id, .prompt = prompt, .options = .{ .init_audio = "x" } }));
    try std.testing.expectError(error.UnsupportedInpainting, backend.estimate(.{ .model = small.id, .prompt = prompt, .options = .{ .inpaint_start = 1 } }));
}

test "Small-Music validates every DiT Small and SAME-S tensor" {
    const dir = try modelsDir();
    const ctx = try context();
    defer ctx.metal.deinit();
    var metrics: weights.Metrics = undefined;
    var model = try dit.DiT.load(allocator, io, ctx.metal, dir, &metrics);
    defer model.deinit();
    try std.testing.expectEqual(dit.key_count, model.bundle.archive.count());
    var decoder = try codec.Decoder.load(allocator, io, ctx.metal, dir);
    defer decoder.deinit();
    try std.testing.expectEqual(codec.key_count, decoder.bundle.archive.count());
}

test "DiT Small single-step and eight-step Pingpong at CFG 1 and CFG 3 APG 1" {
    const dir = try modelsDir();
    const fixtures = try openFixtures();
    defer fixtures.deinit();
    const ctx = try context();
    defer ctx.metal.deinit();
    const gpu = ctx.metal;
    var metrics: weights.Metrics = undefined;
    var model = try dit.DiT.load(allocator, io, gpu, dir, &metrics);
    defer model.deinit();
    var session = try sampler.Session(dit.DiT).init(allocator, &model, gpu);
    defer session.deinit();

    inline for (.{ .{ "cfg1", 1 }, .{ "cfg3_apg1", 3 } }) |case| {
        const label, const cfg = case;
        const step = try fixtures.loadBinary("dit_step_" ++ label ++ ".bin");
        defer step.deinit();
        const replay = try fixtures.loadBinary("dit_8step_" ++ label ++ ".bin");
        defer replay.deinit();
        const x = try tensor(step, f16, "x");
        const source_cross = try tensor(step, f16, "cross");
        const source_global = try tensor(step, f16, "gcond");
        const batch = if (cfg == 1) 1 else 2;
        var cross = try gpu.allocShared(batch * source_cross.len * 2);
        defer cross.deinit();
        @memset(cross.asSlice(f16), 0);
        @memcpy(cross.asSlice(f16)[0..source_cross.len], source_cross);
        var global = try gpu.allocShared(batch * source_global.len * 2);
        defer global.deinit();
        for (0..batch) |b| @memcpy(global.asSlice(f16)[b * source_global.len ..][0..source_global.len], source_global);

        const t = (try tensor(step, f32, "t"))[0];
        const schedule = [_]f32{ t, 0 };
        const velocity = try tensor(step, f16, "v");
        try session.prepare(gpu, .{ .latent = 54, .steps = 1, .sigma_max = t, .cfg = cfg, .apg = 1 }, .whole(&cross), .whole(&global), .{ .x_init = x, .schedule = &schedule });
        _ = try session.step(gpu);
        const actual = try session.state();
        const recovered = try allocator.alloc(f32, x.len);
        defer allocator.free(recovered);
        for (recovered, x, half(actual)) |*v, input, denoised| v.* = (@as(f32, input) - @as(f32, denoised)) / t;
        try compare("DiT Small one-step " ++ label, recovered, velocity, 0.999);

        try session.prepare(gpu, .{ .latent = 54, .cfg = cfg, .apg = 1 }, .whole(&cross), .whole(&global), try samplerReplay(replay));
        while (!session.done()) _ = try session.step(gpu);
        try compare("DiT Small eight-step " ++ label, half(try session.state()), try tensor(replay, f16, "x_final"), 0.999);
    }
}

fn half(slice: Slice) []align(1) const f16 {
    return std.mem.bytesAsSlice(f16, slice.ptr()[0..slice.byte_len]);
}

fn samplerReplay(fixture: golden.Binary) !sampler.Replay {
    return .{
        .x_init = try tensor(fixture, f16, "x_init"),
        .eps = try tensor(fixture, f16, "eps"),
        .schedule = try tensor(fixture, f32, "schedule"),
    };
}

test "SAME-S strict FP32 and stock GPU audio across full, shifted, and odd windows" {
    const dir = try modelsDir();
    const fixtures = try openFixtures();
    defer fixtures.deinit();
    const ctx = try context();
    defer ctx.metal.deinit();
    var scratch = try codec.Scratch.init(ctx.metal);
    defer scratch.deinit();

    for (profiles) |profile| {
        var decoder = try codec.Decoder.loadWithPrecision(allocator, io, ctx.metal, dir, profile.precision);
        defer decoder.deinit();
        for ([_]u32{ 1, 5, 7, 11, 12, 16, 54 }) |length| {
            var name_buf: [40]u8 = undefined;
            const name = try std.fmt.bufPrint(&name_buf, "same_s_{d}_{s}.bin", .{ length, profile.name });
            const fixture = try fixtures.loadBinary(name);
            defer fixture.deinit();
            var input = try upload(ctx.metal, f32, try tensor(fixture, f32, "latents"));
            defer input.deinit();
            var output = try ctx.metal.allocShared(length * codec.STRIDE * codec.OUT_CHANNELS * 4);
            defer output.deinit();
            var session = try codec.DecodeSession.init(&decoder, &scratch, .whole(&input), .whole(&output), length);
            var chunks: u32 = 0;
            while (try session.nextChunk(ctx.metal)) |_| chunks += 1;
            try std.testing.expectEqual(codec.chunkCount(length), chunks);
            const audio = try wav.patchedDecode(allocator, output.asSlice(f32));
            defer allocator.free(audio);
            try compare(name, audio, try tensor(fixture, f32, "audio"), 0.9995);
        }
    }
}

const profiles = [_]struct { name: []const u8, precision: codec.Precision }{
    .{ .name = "fp32", .precision = .fp32 },
    .{ .name = "fast", .precision = .mlx_gpu_fixture },
};

test "Small-Music end-to-end stereo WAV in both decoder profiles" {
    const dir = try modelsDir();
    const fixtures = try openFixtures();
    defer fixtures.deinit();
    const replay = try fixtures.loadBinary("dit_8step_cfg1.bin");
    defer replay.deinit();
    const ctx = try context();
    defer ctx.metal.deinit();

    for (profiles) |profile| {
        var model = try small.Backend.discover(allocator, io, dir, profile.precision);
        const backend = model.backend();
        try backend.load(ctx);
        defer backend.unload();
        const request: api.Request = .{ .model = small.id, .prompt = prompt, .seed = 42, .options = .{ .seconds = 5 } };
        const estimate = try backend.estimate(request);
        const job = try model.start(ctx, request);
        defer small.Job.destroy(job);
        job.replay = try samplerReplay(replay);
        const artifact = while (true) {
            switch (try job.advance(ctx)) {
                .working => |p| try std.testing.expectEqual(estimate.estimated_units, p.total_units),
                .completed => |a| break a,
                .cancelled => return error.UnexpectedCancellation,
            }
        };
        defer allocator.free(artifact.wav);
        try std.testing.expectEqual(estimate.estimated_units, artifact.completed_units.?);
        var name_buf: [32]u8 = undefined;
        const name = try std.fmt.bufPrint(&name_buf, "e2e_5s_{s}.wav", .{profile.name});
        const expected = try fixtures.readFile(name);
        defer allocator.free(expected);
        const ref_pcm = try wav.decodeWavBytes(allocator, expected);
        defer ref_pcm.deinit(allocator);
        const pcm = try wav.decodeWavBytes(allocator, artifact.wav);
        defer pcm.deinit(allocator);
        try std.testing.expectEqual(@as(usize, 44100 * 5 * 2), pcm.samples.len);
        try std.testing.expectEqual(@as(u32, 44100), pcm.sample_rate);
        try std.testing.expectEqual(@as(u16, 2), (try wav.inspectPcm(artifact.wav)).channels);
        try compare(name, pcm.samples, ref_pcm.samples, 0.999);
    }
}

test "Small-Music registry residency and cancellation permit a subsequent job" {
    const dir = try modelsDir();
    const ctx = try context();
    defer ctx.metal.deinit();
    var registry: registry_mod.ModelRegistry = .{};
    var bundles: registry_mod.Bundles = .{};
    try bundles.discover(&registry, allocator, io, .{ .models_dir = dir, .precision = .mlx_gpu_fixture });
    defer registry.unloadAll();
    const index = registry.find(small.id).?;
    const candidate = registry.storage[index].backend;
    try std.testing.expect(candidate.describe().available);
    const request: api.Request = .{ .model = small.id, .prompt = prompt, .seed = 42, .options = .{
        .seconds = 1,
        .steps = 2,
        .cfg = 3,
        .negative_prompt = "Vocals and spoken words",
    } };
    registry.configureBudget(ctx.metal.workingSetSize(), null);
    const estimate = try candidate.estimate(request);
    const backend = try registry.acquire(index, ctx, estimate);
    try std.testing.expect(backend.residentBytes() > 0);
    {
        const job = try backend.startJob(ctx, request);
        defer job.deinit();
        try std.testing.expectError(error.ModelBusy, backend.startJob(ctx, request));
        try std.testing.expectEqualStrings("t5", (try job.advance(ctx)).working.stage);
        try std.testing.expectEqualStrings("prep", (try job.advance(ctx)).working.stage);
        try std.testing.expectEqualStrings("sample", (try job.advance(ctx)).working.stage);
        job.cancel();
        try std.testing.expectEqual(.cancelled, std.meta.activeTag(try job.advance(ctx)));
    }
    registry.release(index);
    var residency: [registry_mod.max_models]registry_mod.ModelRegistry.Residency = undefined;
    try std.testing.expectEqual(@as(usize, 1), registry.residency(&residency));
    try std.testing.expectEqual(@as(usize, 0), residency[0].pins);
    _ = try registry.acquire(index, ctx, estimate);
    defer registry.release(index);
    const artifact = try cli.run(ctx, backend, request);
    defer allocator.free(artifact.wav);
    try std.testing.expectEqual(@as(u64, 44100), artifact.timings.frames);
}
