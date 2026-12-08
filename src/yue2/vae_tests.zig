const std = @import("std");
const yue2 = @import("yue2");
const vae = yue2.vae;
const common = yue2.common;
const testing = std.testing;
const allocator = testing.allocator;

fn fixtures() !yue2.golden.Fixtures {
    return yue2.golden.Fixtures.open(allocator, testing.io, yue2.golden.envDir()) catch |err| {
        if (err == error.FileNotFound and std.c.getenv("AUDIOMAX_YUE2_GOLDEN_DIR") == null) return error.SkipZigTest;
        return err;
    };
}

fn modelPath() ![]u8 {
    const dir = yue2.envYue2Dir() orelse return error.SkipZigTest;
    return std.fs.path.join(allocator, &.{ dir, common.vae_file });
}

fn context() !yue2.metal.MetalCtx {
    return .init(@import("test_options").metallib ++ "");
}

fn compare(name: []const u8, actual: []const f32, expected: []align(1) const f32, stride: usize, channel: usize) !void {
    var aa: f64 = 0;
    var bb: f64 = 0;
    var ab: f64 = 0;
    var peak: f64 = 0;
    for (actual, 0..) |x, i| {
        const a: f64 = x;
        const b: f64 = expected[i * stride];
        try testing.expect(std.math.isFinite(a) and std.math.isFinite(b));
        aa += a * a;
        bb += b * b;
        ab += a * b;
        peak = @max(peak, @abs(a - b));
    }
    const similarity = ab / @sqrt(aa * bb);
    std.debug.print("  {s} {s}: cosine {d:.13}, max absolute error {e:.4}\n", .{
        name, if (channel == 0) "L" else "R", similarity, peak,
    });
    try testing.expect(similarity >= 0.9999);
}

fn decode(engine: *const vae.Engine, source: []align(1) const f32, core: usize) !vae.VaeSession {
    var session = try vae.VaeSession.init(engine, source, .{ .core = core });
    errdefer session.deinit();
    const frames = source.len / common.latent_channels;
    try testing.expectEqual(@as(?[]const f32, null), session.pcm());
    var completed: usize = 0;
    while (!session.done()) {
        try session.advance();
        completed = @min(completed + core, frames);
        try testing.expectEqual(completed, session.completed_frames);
    }
    try testing.expectEqual(2 * (1920 * frames - 64), session.pcm().?.len);
    const last_gpu_ms = session.last_gpu_ms;
    try session.advance();
    try testing.expectEqual(last_gpu_ms, session.last_gpu_ms);
    return session;
}

fn compareFixture(f: yue2.golden.Fixtures, name: []const u8, actual: []const f32, interleaved: bool) !void {
    const reference = try f.loadTensor(f32, name);
    defer reference.deinit();
    const frames = actual.len / 2;
    const shape: [2]usize = if (interleaved) .{ frames, 2 } else .{ 2, frames };
    try testing.expectEqualSlices(usize, &shape, reference.shape);
    for (0..2) |channel| {
        const signal = actual[channel * frames ..][0..frames];
        const ref = reference.data[if (interleaved) channel else channel * frames..];
        try compare(name, signal, ref, if (interleaved) 2 else 1, channel);
    }
}

test "YuE2 VAE whole and core-64 stereo match Ruach CPU and Metal at tile seams" {
    const path = try modelPath();
    defer allocator.free(path);
    const f = try fixtures();
    defer f.deinit();
    const ctx = try context();
    defer ctx.deinit();
    const engine = try vae.Engine.init(allocator, ctx, path, .fp32);
    defer engine.deinit();
    try testing.expectError(error.InvalidVaeShape, vae.VaeSession.init(&engine, &.{}, .{}));
    try testing.expectError(error.InvalidVaeShape, vae.VaeSession.init(&engine, &.{1}, .{}));

    for ([_]usize{ 1, 65, 193 }) |frames| {
        var name: [64]u8 = undefined;
        const source = try f.loadTensor(f32, try std.fmt.bufPrint(&name, "vae_latent_t{d}.bin", .{frames}));
        defer source.deinit();
        try testing.expectEqualSlices(usize, &.{ frames, common.latent_channels }, source.shape);
        try testing.expectError(error.InvalidVaeShape, vae.VaeSession.init(&engine, source.data, .{ .core = 0 }));

        var whole = try decode(&engine, source.data, frames);
        defer whole.deinit();
        var tiled = try decode(&engine, source.data, 64);
        defer tiled.deinit();
        for ([_][]const u8{ "cpu", "mtl" }) |backend| {
            try compareFixture(f, try std.fmt.bufPrint(&name, "vae_t{d}_full_{s}.bin", .{ frames, backend }), whole.pcm().?, false);
            try compareFixture(f, try std.fmt.bufPrint(&name, "vae_t{d}_tiled64_{s}.bin", .{ frames, backend }), tiled.pcm().?, false);
        }
        // Bitwise agreement covers all samples on both sides of each seam.
        try testing.expectEqualSlices(u8, std.mem.sliceAsBytes(whole.pcm().?), std.mem.sliceAsBytes(tiled.pcm().?));
        std.debug.print("  T={d}: whole and core-64 stereo PCM match bitwise\n", .{frames});
    }
}

test "YuE2 VAE decodes the four-second instrumental latent to finite stereo PCM" {
    const path = try modelPath();
    defer allocator.free(path);
    const f = try fixtures();
    defer f.deinit();
    const ctx = try context();
    defer ctx.deinit();
    const engine = try vae.Engine.init(allocator, ctx, path, .fp32);
    defer engine.deinit();
    const source = try f.loadTensor(f32, "e2e_inst_4s/output.vae");
    defer source.deinit();
    try testing.expectEqualSlices(usize, &.{ 100, 64 }, source.shape);
    var session = try decode(&engine, source.data, vae.default_core);
    defer session.deinit();
    try testing.expectEqual(2 * 191936, session.pcm().?.len);
    try compareFixture(f, "e2e_inst_4s/pcm_f32_interleaved.bin", session.pcm().?, true);
}

fn elapsedMs(start: std.Io.Clock.Timestamp) f64 {
    return @as(f64, @floatFromInt(start.untilNow(testing.io).raw.toNanoseconds())) / 1e6;
}

test "YuE2 VAE warm interior tile and thirty-second clip benchmark" {
    const path = try modelPath();
    defer allocator.free(path);
    const ctx = try context();
    defer ctx.deinit();
    const engine = try vae.Engine.init(allocator, ctx, path, .fp32);
    defer engine.deinit();

    // Two full cores and a trailing halo. The first advance warms the decoder
    // for a second advance that has both halos and uses the peak tile window.
    const input = try allocator.alloc(f32, (2 * vae.default_core + engine.config.halo_frames) * @as(usize, common.latent_channels));
    defer allocator.free(input);
    var prng = std.Random.DefaultPrng.init(42);
    const rng = prng.random();
    for (input) |*x| x.* = rng.float(f32) - 0.5;

    var interior_ms: f64 = undefined;
    {
        var session = try vae.VaeSession.init(&engine, input, .{});
        defer session.deinit();
        try session.advance();
        const start = std.Io.Clock.Timestamp.now(testing.io, .awake);
        try session.advance();
        interior_ms = elapsedMs(start);
        try testing.expectEqual(2 * vae.default_core, session.completed_frames);
        try testing.expect(!session.done());
        try testing.expect(session.scratchBytes() < 5 * (1 << 29));
        const output_bytes = 2 * try vae.audioFrames(input.len / common.latent_channels) * @sizeOf(f32);
        try testing.expectEqual(engine.residentBytes() + session.scratchBytes() + output_bytes, session.residentBytes());
        std.debug.print("\n  {s} warm 632-frame interior tile: {d:.1} ms wall, {d:.1} ms GPU\n" ++
            "  weights: {d} bytes, peak working: {d} bytes\n", .{
            ctx.deviceName(), interior_ms, session.last_gpu_ms, engine.residentBytes(), session.scratchBytes(),
        });
    }
    var clip = try vae.VaeSession.init(&engine, input[0 .. 750 * common.latent_channels], .{});
    defer clip.deinit();
    const start = std.Io.Clock.Timestamp.now(testing.io, .awake);
    while (!clip.done()) {
        const tile_start = std.Io.Clock.Timestamp.now(testing.io, .awake);
        try clip.advance();
        std.debug.print("  30-second clip through latent {d}: {d:.1} ms wall, {d:.1} ms GPU\n", .{
            clip.completed_frames, elapsedMs(tile_start), clip.last_gpu_ms,
        });
    }
    const measured_ms = elapsedMs(start);
    try testing.expectEqual(2 * 1439936, clip.pcm().?.len);
    const halo: usize = engine.config.halo_frames;
    const core = vae.default_core;
    const interior_frames: f64 = @floatFromInt(core + 2 * halo);
    const work30: f64 = @floatFromInt(750 + 2 * halo);
    const work180: f64 = @floatFromInt(4500 + 2 * halo * ((4500 - 1) / core));
    std.debug.print("  30 seconds measured: {d:.1} ms, scratch: {d} bytes\n" ++
        "  Projected by total latent frames decoded with halos: 30 s {d:.1} ms, 180 s {d:.1} ms\n", .{
        measured_ms, clip.scratchBytes(), interior_ms * work30 / interior_frames, interior_ms * work180 / interior_frames,
    });
}

test "YuE2 fast residual convolutions preserve stereo signal at tile seams" {
    @setFloatMode(.strict);
    const path = try modelPath();
    defer allocator.free(path);
    const f = try fixtures();
    defer f.deinit();
    const ctx = try context();
    defer ctx.deinit();
    const source = try f.loadTensor(f32, "e2e_inst_4s/output.vae");
    defer source.deinit();
    const strict = try vae.Engine.init(allocator, ctx, path, .fp32);
    defer strict.deinit();
    const fast = try vae.Engine.init(allocator, ctx, path, .mlx_gpu_fixture);
    defer fast.deinit();
    try testing.expect(fast.residentBytes() < strict.residentBytes());
    var reference = try decode(&strict, source.data, 64);
    defer reference.deinit();
    var candidate = try decode(&fast, source.data, 64);
    defer candidate.deinit();

    var signal: f64 = 0;
    var noise: f64 = 0;
    var power: f64 = 0;
    var dot: f64 = 0;
    for (reference.output, candidate.output) |x, y| {
        const a: f64 = x;
        const b: f64 = y;
        signal += a * a;
        power += b * b;
        dot += a * b;
        noise += (a - b) * (a - b);
    }
    const snr = 10 * @log10(signal / noise);
    const cosine = dot / @sqrt(signal * power);
    std.debug.print("  fast stereo vs strict: {d:.2} dB SNR, cosine {d:.10}\n", .{ snr, cosine });
    try testing.expect(snr >= 55 and cosine >= 0.99999);
}
