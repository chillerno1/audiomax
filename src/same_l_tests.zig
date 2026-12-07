const std = @import("std");
const golden = @import("golden.zig");
const weights = @import("model_weights.zig");
const metal = @import("metal.zig");
const same_l = @import("same_l.zig");
const wav = @import("wav.zig");

const testing = std.testing;
const allocator = testing.allocator;
const io = testing.io;
const Slice = metal.BufferSlice;

test "SAME-L patch and unpatch preserve channel and sample positions" {
    var audio: [3 * wav.patch_size * wav.channels]f32 = @splat(0);
    const frames = audio.len / wav.channels;
    audio[wav.patch_size + 27] = 0.75;
    audio[frames + 2 * wav.patch_size + 14] = -0.5;
    const patches = try wav.patchAudio(allocator, &audio);
    defer allocator.free(patches);
    try testing.expectEqual(@as(f32, 0.75), patches[3 * 27 + 1]);
    try testing.expectEqual(@as(f32, -0.5), patches[3 * (wav.patch_size + 14) + 2]);
    const restored = try wav.patchedDecode(allocator, patches);
    defer allocator.free(restored);
    try testing.expectEqualSlices(f32, &audio, restored);
    try testing.expectError(error.InvalidAudioShape, wav.patchAudio(allocator, audio[1..]));

    try testing.expectEqual(@as(usize, 1), try wav.latentsForSeconds(0));
    try testing.expectEqual(@as(usize, 54), try wav.latentsForSeconds(5));
    try testing.expectEqual(@as(usize, 323), try wav.latentsForSeconds(30));
    try testing.expectEqual(@as(usize, 1292), try wav.latentsForSeconds(120));
    try testing.expectEqual(@as(usize, 220500), try wav.samplesForSeconds(5));
    try testing.expectEqual(@as(usize, 0), try wav.samplesForSeconds(0.5 / 44100.0));
    try testing.expectEqual(@as(usize, 2), try wav.samplesForSeconds(1.5 / 44100.0));
    try testing.expectError(error.InvalidAudioDuration, wav.samplesForSeconds(-1));
    var trim = [_]f32{ 1, 2, 3, 4, 5, 6 };
    try testing.expectEqualSlices(f32, &.{ 1, 2, 4, 5 }, try wav.trimAudio(&trim, 2.0 / 44100.0));
}

test "WAV PCM16 stereo interleave, clipping, file I/O, and non-finite rejection" {
    const samples = [_]f32{ 1.25, 0.5, -0.25, -1.5, -0.5, 0.25 };
    const encoded = try wav.encodeWavBytes(allocator, &samples, .{});
    defer allocator.free(encoded);
    try testing.expectEqual(@as(usize, 44 + 12), encoded.len);
    const expected_pcm = [_]i16{ 32767, -32767, 16383, -16383, -8191, 8191 };
    for (expected_pcm, 0..) |sample, i| {
        try testing.expectEqual(sample, std.mem.readInt(i16, encoded[44 + i * 2 ..][0..2], .little));
    }
    var tmp = testing.tmpDir(.{});
    defer tmp.cleanup();
    try wav.writeWav(allocator, io, tmp.dir, "stereo.wav", &samples, .{});
    const decoded = try wav.readWav(allocator, io, tmp.dir, "stereo.wav");
    defer decoded.deinit(allocator);
    try testing.expectEqual(@as(u32, 44100), decoded.sample_rate);
    for (samples, decoded.samples) |original, restored| {
        try testing.expectApproxEqAbs(std.math.clamp(original, -1, 1), restored, 1.0 / 32767.0);
    }
    for ([_]f32{ std.math.nan(f32), std.math.inf(f32), -std.math.inf(f32) }) |bad| {
        try testing.expectError(error.NonFiniteAudio, wav.encodeWavBytes(allocator, &.{ 0, bad }, .{}));
    }
}

test "WAV reads mono as stereo and skips padded ancillary chunks" {
    const encoded = try wav.encodeWavBytes(allocator, &.{ -1, 0, 1 }, .{ .channels = 1, .sample_rate = 48000 });
    defer allocator.free(encoded);
    const junk = "JUNK\x03\x00\x00\x00abc\x00";
    const list = "LIST\x04\x00\x00\x00INFO";
    var tagged: [50 + junk.len + list.len]u8 = undefined;
    @memcpy(tagged[0..12], encoded[0..12]);
    @memcpy(tagged[12..][0..junk.len], junk);
    @memcpy(tagged[12 + junk.len ..][0..24], encoded[12..36]);
    @memcpy(tagged[36 + junk.len ..][0..list.len], list);
    @memcpy(tagged[36 + junk.len + list.len ..], encoded[36..]);
    std.mem.writeInt(u32, tagged[4..8], tagged.len - 8, .little);
    const decoded = try wav.decodeWavBytes(allocator, &tagged);
    defer decoded.deinit(allocator);
    try testing.expectEqual(@as(u32, 48000), decoded.sample_rate);
    try testing.expectEqualSlices(f32, &.{ -1, 0, 1, -1, 0, 1 }, decoded.samples);
    try testing.expectError(error.InvalidWav, wav.decodeWavBytes(allocator, tagged[0 .. tagged.len - 1]));
    std.mem.writeInt(u32, tagged[16..20], std.math.maxInt(u32), .little);
    try testing.expectError(error.InvalidWav, wav.decodeWavBytes(allocator, &tagged));
}

fn buffer(ctx: metal.MetalCtx, elements: usize) !metal.MetalBuf {
    return ctx.allocShared(elements * @sizeOf(f32));
}

fn fixtureTensor(fixture: golden.Binary, name: []const u8, dimensions: []const usize) ![]align(1) const f32 {
    const tensor = try fixture.tensor(name);
    try testing.expectEqualSlices(usize, dimensions, tensor.shape);
    return tensor.asSlice(f32);
}

fn parity(label: []const u8, stage: []const u8, actual: []align(1) const f32, expected: []align(1) const f32) !void {
    try testing.expectEqual(expected.len, actual.len);
    var error_sq: f64 = 0;
    var expected_sq: f64 = 0;
    var actual_sq: f64 = 0;
    var dot: f64 = 0;
    for (actual, expected) |a, e| {
        if (!std.math.isFinite(a) or !std.math.isFinite(e)) return error.NonFiniteGoldenComparison;
        const x: f64 = a;
        const y: f64 = e;
        const diff = x - y;
        error_sq += diff * diff;
        expected_sq += y * y;
        actual_sq += x * x;
        dot += x * y;
    }
    const rel_l2 = @sqrt(error_sq / expected_sq);
    const psnr = 10 * @log10(@as(f64, @floatFromInt(actual.len)) / error_sq);
    const cosine = dot / @sqrt(actual_sq * expected_sq);
    std.debug.print("\n{s} {s} rel_l2={d:.9} PSNR={d:.2} dB cosine={d:.11}\n", .{ label, stage, rel_l2, psnr, cosine });
    try testing.expect(rel_l2 < 1e-4);
    try testing.expect(psnr > 70);
    try testing.expect(cosine > 0.99999);
}

fn comparePcm(label: []const u8, actual: []const f32, expected: []align(1) const f32) !void {
    const actual_bytes = try wav.encodeWavBytes(allocator, actual, .{});
    defer allocator.free(actual_bytes);
    const expected_bytes = try wav.encodeWavBytes(allocator, expected, .{});
    defer allocator.free(expected_bytes);
    try compareWav(label, actual_bytes, expected_bytes);
}

fn compareWav(label: []const u8, actual_bytes: []const u8, expected_bytes: []const u8) !void {
    const actual_pcm = try wav.decodeWavBytes(allocator, actual_bytes);
    defer actual_pcm.deinit(allocator);
    const expected_pcm = try wav.decodeWavBytes(allocator, expected_bytes);
    defer expected_pcm.deinit(allocator);
    try testing.expectEqual(expected_pcm.sample_rate, actual_pcm.sample_rate);
    try parity(label, "PCM16", actual_pcm.samples, expected_pcm.samples);
}

fn testDecoder(ctx: metal.MetalCtx, dir: []const u8, fixtures: golden.Fixtures, scratch: *same_l.Scratch) !void {
    var decoder = try same_l.Decoder.loadWithPrecision(allocator, io, ctx, dir, .mlx_gpu_fixture);
    defer decoder.deinit();
    const max_frames = 323;
    var input = try buffer(ctx, same_l.LATENT_DIM * max_frames);
    defer input.deinit();
    var output = try buffer(ctx, same_l.OUT_CHANNELS * same_l.STRIDE * max_frames);
    defer output.deinit();
    const input_slice: Slice = .whole(&input);
    const output_slice: Slice = .whole(&output);

    const cases = [_]struct { frames: u32, windows: u32 }{
        .{ .frames = 54, .windows = 1 },  .{ .frames = 144, .windows = 1 },
        .{ .frames = 145, .windows = 2 }, .{ .frames = 180, .windows = 2 },
        .{ .frames = 323, .windows = 3 },
    };
    for (cases) |case| {
        const frames = case.frames;
        const patches = frames * same_l.STRIDE;
        var name_buf: [48]u8 = undefined;
        const name = try std.fmt.bufPrint(&name_buf, "same_l_dec_{d}{s}.bin", .{ frames, if (frames == 54) "" else "_chunked" });
        const fixture = try fixtures.loadBinary(name);
        defer fixture.deinit();
        const latents = try fixtureTensor(fixture, "latents", &.{ 1, same_l.LATENT_DIM, frames });
        const expected_patches = try fixtureTensor(fixture, "patches", &.{ 1, same_l.OUT_CHANNELS, patches });
        const expected_audio = try fixtureTensor(fixture, "audio", &.{ 1, 2, frames * wav.samples_per_latent });
        @memcpy(input.asSlice(f32)[0..latents.len], latents);
        var session = try same_l.DecodeSession.init(&decoder, scratch, input_slice, output_slice, frames);
        var windows: u32 = 0;
        var completed: u32 = 0;
        while (try session.nextChunk(ctx)) |progress| {
            windows += 1;
            try testing.expect(progress.latents_completed > completed);
            completed = progress.latents_completed;
        }
        try testing.expectEqual(case.windows, windows);
        try testing.expectEqual(frames, completed);
        try testing.expectEqual(null, try session.nextChunk(ctx));
        const actual_patches = output.asSlice(f32)[0..expected_patches.len];
        try parity(name, "patches", actual_patches, expected_patches);
        const actual_audio = try wav.patchedDecode(allocator, actual_patches);
        defer allocator.free(actual_audio);
        try parity(name, "audio", actual_audio, expected_audio);
        try comparePcm(name, actual_audio, expected_audio);
    }

    // Replay the exact sampler output used to export the standalone 5s WAV.
    {
        const fixture = try fixtures.loadBinary("dit_8step_cfg1.bin");
        defer fixture.deinit();
        const sampler_latents = try (try fixture.tensor("x_final")).asSlice(f16);
        for (input.asSlice(f32)[0..sampler_latents.len], sampler_latents) |*x, value| x.* = value;
        _ = try decoder.decodeChunked(ctx, scratch, input_slice, output_slice, 54);
        const patches = output.asSlice(f32)[0 .. 54 * same_l.STRIDE * same_l.OUT_CHANNELS];
        const audio = try wav.patchedDecode(allocator, patches);
        defer allocator.free(audio);
        const trimmed = try wav.trimAudio(audio, 5);
        const bytes = try wav.encodeWavBytes(allocator, trimmed, .{});
        defer allocator.free(bytes);
        const expected = try fixtures.readFile("e2e_5s.wav");
        defer allocator.free(expected);
        try compareWav("e2e_5s.wav", bytes, expected);
    }
}

fn testEncoder(ctx: metal.MetalCtx, dir: []const u8, fixtures: golden.Fixtures, scratch: *same_l.Scratch) !void {
    var encoder = try same_l.Encoder.loadWithPrecision(allocator, io, ctx, dir, .mlx_gpu_fixture);
    defer encoder.deinit();
    const name = "same_l_enc_54.bin";
    const fixture = try fixtures.loadBinary(name);
    defer fixture.deinit();
    const patches = try fixtureTensor(fixture, "audio_patches", &.{ 1, same_l.OUT_CHANNELS, 54 * same_l.STRIDE });
    const latents = try fixtureTensor(fixture, "latents", &.{ 1, same_l.LATENT_DIM, 54 });
    var input = try buffer(ctx, patches.len);
    defer input.deinit();
    var output = try buffer(ctx, latents.len);
    defer output.deinit();
    const input_slice: Slice = .whole(&input);
    const output_slice: Slice = .whole(&output);
    @memcpy(input.asSlice(f32)[0..patches.len], patches);
    _ = try encoder.encode(ctx, scratch, input_slice, output_slice, 54);
    try parity(name, "latents", output.asSlice(f32)[0..latents.len], latents);
}

test "SAME-L decoder and encoder replay MLX GPU goldens" {
    const dir = weights.envModelsDir() orelse return error.SkipZigTest;
    const golden_dir = golden.envDir() orelse return error.SkipZigTest;
    const fixtures = try golden.Fixtures.open(allocator, io, golden_dir);
    defer fixtures.deinit();
    const ctx = try metal.MetalCtx.init(@import("test_options").metallib ++ "");
    defer ctx.deinit();
    var scratch = try same_l.Scratch.init(ctx);
    defer scratch.deinit();
    try testDecoder(ctx, dir, fixtures, &scratch);
    try testEncoder(ctx, dir, fixtures, &scratch);
}

fn expectFiniteSignal(samples: []const f32) !void {
    var peak: f32 = 0;
    for (samples) |x| {
        if (!std.math.isFinite(x)) return error.NonFiniteSameLOutput;
        peak = @max(peak, @abs(x));
    }
    try testing.expect(peak > 0);
}

fn benchmarkDecode(ctx: metal.MetalCtx, dir: []const u8, scratch: *same_l.Scratch) !void {
    var decoder = try same_l.Decoder.load(allocator, io, ctx, dir);
    defer decoder.deinit();
    const max_frames = 1292;
    var input = try buffer(ctx, same_l.LATENT_DIM * max_frames + 16);
    defer input.deinit();
    var output = try buffer(ctx, same_l.OUT_CHANNELS * same_l.STRIDE * max_frames + 16);
    defer output.deinit();
    const input_slice = try Slice.whole(&input).subslice(64, input.len() - 64);
    const output_slice = try Slice.whole(&output).subslice(64, output.len() - 64);

    // One 17-token group, recorded into the caller's concurrent command buffer.
    const samples = input.asSlice(f32)[16..];
    const single = samples[0..same_l.LATENT_DIM];
    for (single, 0..) |*x, i| x.* = @as(f32, @floatFromInt(i)) / 256 - 0.5;
    {
        try ctx.begin(true);
        errdefer ctx.discard();
        try decoder.recordWindow(ctx, scratch, input_slice, output_slice, 1);
        _ = try ctx.commitWait();
    }
    try expectFiniteSignal(output.asSlice(f32)[16..][0 .. same_l.OUT_CHANNELS * same_l.STRIDE]);

    var rng = std.Random.DefaultPrng.init(42);
    for (samples) |*x| x.* = rng.random().float(f32) - 0.5;
    const cases = [_]struct { frames: u32, windows: usize }{
        .{ .frames = 54, .windows = 1 },
        .{ .frames = 323, .windows = 3 },
        .{ .frames = max_frames, .windows = 10 },
    };
    for (cases) |case| {
        _ = try decoder.decodeChunked(ctx, scratch, input_slice, output_slice, case.frames);
        var session = try same_l.DecodeSession.init(&decoder, scratch, input_slice, output_slice, case.frames);
        var gpu_ms: f64 = 0;
        var windows: usize = 0;
        while (try session.nextChunk(ctx)) |chunk| {
            gpu_ms += chunk.gpu_ms;
            windows += 1;
        }
        try testing.expectEqual(case.windows, windows);
        try testing.expect(gpu_ms > 0);
        try expectFiniteSignal(output.asSlice(f32)[16..][0 .. case.frames * same_l.OUT_CHANNELS * same_l.STRIDE]);
        std.debug.print("\nSAME-L strict FP32 warm decode {d} latents / {d} windows: {d:.2} ms GPU\n", .{ case.frames, windows, gpu_ms });
    }
}

fn benchmarkEncode(ctx: metal.MetalCtx, dir: []const u8, scratch: *same_l.Scratch) !void {
    var encoder = try same_l.Encoder.load(allocator, io, ctx, dir);
    defer encoder.deinit();
    const frames = 162;
    var input = try buffer(ctx, same_l.OUT_CHANNELS * same_l.STRIDE * frames);
    defer input.deinit();
    var output = try buffer(ctx, same_l.LATENT_DIM * frames);
    defer output.deinit();
    var rng = std.Random.DefaultPrng.init(43);
    for (input.asSlice(f32)) |*x| x.* = rng.random().float(f32) - 0.5;
    _ = try encoder.encode(ctx, scratch, .whole(&input), .whole(&output), frames);
    const ms = try encoder.encode(ctx, scratch, .whole(&input), .whole(&output), frames);
    try testing.expect(ms > 0);
    try expectFiniteSignal(output.asSlice(f32));
    std.debug.print("\nSAME-L strict FP32 warm encode {d} latents: {d:.2} ms GPU\n", .{ frames, ms });
}

test "SAME-L strict FP32 one-group smoke test and warm latency" {
    const dir = weights.envModelsDir() orelse return error.SkipZigTest;
    const ctx = try metal.MetalCtx.init(@import("test_options").metallib ++ "");
    defer ctx.deinit();
    var scratch = try same_l.Scratch.init(ctx);
    defer scratch.deinit();
    try benchmarkDecode(ctx, dir, &scratch);
    try benchmarkEncode(ctx, dir, &scratch);
}
