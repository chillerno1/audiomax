const std = @import("std");
const api = @import("backend.zig");
const sa3 = @import("sa3_backend.zig");
const sampler = @import("sampler.zig");
const golden = @import("golden.zig");
const wav = @import("wav.zig");
const codec = @import("same_l.zig");
const metal = @import("metal.zig");
const Writer = std.Io.Writer;

const VerifyMeta = struct {
    prompt: []const u8,
    seconds: f64,
    seed: u64,
    cfg: f32,
    steps: u32,
    sample_rate: u32,
    channels: u16,
    samples_per_channel: usize,
    T_lat: usize,
    latent_fixture: []const u8,
    latent_field: []const u8,
    peak: f64,
    rms: f64,
};

fn tensor(blob: golden.Binary, comptime T: type, field: []const u8) ![]align(1) const T {
    return (try blob.tensor(field)).asSlice(T);
}

fn compare(out: *Writer, name: []const u8, actual: anytype, expected: anytype, tolerance: f64) !bool {
    @setFloatMode(.strict);
    if (actual.len != expected.len or actual.len == 0) return error.GoldenShapeMismatch;
    var squared: f64 = 0;
    var reference: f64 = 0;
    var energy: f64 = 0;
    var dot: f64 = 0;
    var peak: f64 = 0;
    for (actual, expected) |x, y| {
        if (!std.math.isFinite(x) or !std.math.isFinite(y)) return error.NonFiniteAudio;
        const a: f64 = x;
        const b: f64 = y;
        squared += (a - b) * (a - b);
        reference += b * b;
        energy += a * a;
        dot += a * b;
        peak = @max(peak, @abs(a - b));
    }
    const relative = @sqrt(squared / reference);
    const cosine = dot / @sqrt(energy * reference);
    const passed = relative <= tolerance and std.math.isFinite(cosine);
    try out.print("{s:<19} {d:>12.7} {d:>12.7} {d:>12.8} {s:>5}\n", .{
        name, relative, peak, cosine, if (passed) "PASS" else "FAIL",
    });
    return passed;
}

pub fn verify(ctx: api.Context, model: *sa3.Backend, dir: []const u8, out: *Writer) !void {
    const a = ctx.allocator;
    const fixtures = try golden.Fixtures.open(a, ctx.io, dir);
    defer fixtures.deinit();
    const metadata = try fixtures.readFile("e2e_5s_meta.json");
    defer a.free(metadata);
    const parsed = try std.json.parseFromSlice(VerifyMeta, a, metadata, .{});
    defer parsed.deinit();
    const meta = parsed.value;
    const fixture = try fixtures.loadBinary(meta.latent_fixture);
    defer fixture.deinit();
    const conditioning = try fixtures.loadBinary("cond_5s.bin");
    defer conditioning.deinit();
    const replay: sampler.Replay = .{
        .x_init = try tensor(fixture, f16, "x_init"),
        .eps = try tensor(fixture, f16, "eps"),
        .schedule = try tensor(fixture, f32, "schedule"),
    };
    const states = try tensor(fixture, f16, "x_steps");
    const count = replay.x_init.?.len;
    if (count != meta.T_lat * codec.LATENT_DIM or states.len != count * meta.steps) return error.GoldenShapeMismatch;
    const expected_wav = try fixtures.readFile("e2e_5s.wav");
    defer a.free(expected_wav);
    const expected_pcm = try wav.decodeWavBytes(a, expected_wav);
    defer expected_pcm.deinit(a);

    const job = try model.start(ctx, .{
        .prompt = meta.prompt,
        .seed = meta.seed,
        .options = .{ .seconds = meta.seconds, .cfg = meta.cfg, .steps = meta.steps },
    });
    defer sa3.Job.destroy(job);
    job.replay = replay;
    job.capture_float = true;
    try out.writeAll("Checkpoint                Rel L2      Max abs       Cosine  Check\n");
    var passed = true;
    var step: usize = 0;
    // Track B replays fixture conditioning. Here the live T5 output also
    // contributes FP16 rounding drift, which accumulates across the eight steps.
    const latent_tolerance = 0.015;
    const artifact: api.Artifact = while (true) {
        switch (try job.advance(ctx)) {
            .working => |progress| {
                if (std.mem.eql(u8, progress.stage, "t5")) {
                    passed = (try compare(out, "T5 + Conditioner", job.conditioning(), try tensor(conditioning, f16, "cross_attn_cond_raw"), 0.01)) and passed;
                }
                if (std.mem.eql(u8, progress.stage, "sample")) {
                    var buf: [32]u8 = undefined;
                    const label = try std.fmt.bufPrint(&buf, "DiT step {d}", .{step + 1});
                    passed = (try compare(out, label, try job.state(), states[step * count ..][0..count], latent_tolerance)) and passed;
                    step += 1;
                }
            },
            .completed => |artifact| break artifact,
            .cancelled => return error.Cancelled,
        }
    };
    defer a.free(artifact.wav);
    passed = (try compare(out, "Final latent", try job.state(), try tensor(fixture, f16, meta.latent_field), latent_tolerance)) and passed;

    const t = artifact.timings;
    if (t.frames != meta.samples_per_channel or t.sample_rate != meta.sample_rate or t.channels != meta.channels or
        expected_pcm.sample_rate != t.sample_rate or step != meta.steps) return error.GoldenShapeMismatch;
    const actual_pcm = try wav.decodeWavBytes(a, artifact.wav);
    defer actual_pcm.deinit(a);
    passed = (try compare(out, "End-to-end WAV", actual_pcm.samples, expected_pcm.samples, 0.05)) and passed;
    const audio = job.float_audio.?[0 .. t.frames * t.channels];
    var peak: f64 = 0;
    var squared: f64 = 0;
    for (audio) |value| {
        const x: f64 = value;
        peak = @max(peak, @abs(x));
        squared += x * x;
    }
    const rms = @sqrt(squared / @as(f64, @floatFromInt(audio.len)));
    const float_ok = @abs(peak - meta.peak) < 0.05 and @abs(rms - meta.rms) < 0.01;
    // The baseline stores uncropped float samples in the codec fixture, but
    // the end-to-end export stores only PCM and unclipped peak/RMS metadata.
    try out.print("Float audio peak {d:.7} (ref {d:.7}), RMS {d:.7} (ref {d:.7}) {s}\n", .{
        peak, meta.peak, rms, meta.rms, if (float_ok) "PASS" else "FAIL",
    });
    try out.print("{d} frames at {d} Hz, {d} channels, {d:.1} ms wall, {d:.1} ms GPU\n", .{
        t.frames, t.sample_rate, t.channels, t.wall_ms, t.gpu_ms,
    });
    passed = (try verifyFloat(ctx, model, fixtures, out)) and passed;
    try out.flush();
    if (!passed or !float_ok) return error.GoldenMismatch;
}

fn verifyFloat(ctx: api.Context, model: *sa3.Backend, fixtures: golden.Fixtures, out: *Writer) !bool {
    const fixture = try fixtures.loadBinary("same_l_dec_54.bin");
    defer fixture.deinit();
    const expected = try tensor(fixture, f32, "audio");
    const latents = try tensor(fixture, f32, "latents");
    const length = 54;
    if (latents.len != length * codec.LATENT_DIM or expected.len != length * wav.samples_per_latent * wav.channels)
        return error.GoldenShapeMismatch;

    var input = try ctx.metal.allocShared(latents.len * @sizeOf(f32));
    defer input.deinit();
    @memcpy(input.asSlice(f32), latents);
    var output = try ctx.metal.allocShared(expected.len * @sizeOf(f32));
    defer output.deinit();
    try model.decodeFixture(ctx, metal.BufferSlice.whole(&input), metal.BufferSlice.whole(&output), length);
    const audio = try wav.patchedDecode(ctx.allocator, output.asSlice(f32));
    defer ctx.allocator.free(audio);
    // The reference used MLX's GPU arithmetic, including TF32 input rounding.
    return compare(out, "SAME-L float audio", audio, expected, if (model.precision == .fp32) 0.03 else 0.0001);
}

pub fn run(ctx: api.Context, backend: api.AudioBackend, request: api.Request) !api.Artifact {
    _ = try backend.estimate(request);
    const job = try backend.startJob(ctx, request);
    defer job.deinit();
    while (true) switch (try job.advance(ctx)) {
        .working => {},
        .completed => |artifact| return artifact,
        .cancelled => return error.Cancelled,
    };
}

const Stats = struct { median: f64, p95: f64 };

fn stats(scratch: []f64, runs: []const api.Timings, comptime field: []const u8) Stats {
    for (scratch, runs) |*value, timing| value.* = @field(timing, field);
    std.mem.sort(f64, scratch, {}, std.sort.asc(f64));
    const n = scratch.len;
    return .{
        .median = (scratch[(n - 1) / 2] + scratch[n / 2]) / 2,
        .p95 = scratch[(95 * n + 99) / 100 - 1],
    };
}

const Measure = struct {
    wall_ms: Stats,
    gpu_ms: Stats,
    t5_ms: Stats,
    encode_ms: Stats,
    prep_ms: Stats,
    sample_ms: Stats,
    decode_ms: Stats,
};

pub fn bench(ctx: api.Context, backend: api.AudioBackend, precision: codec.Precision, count: usize, ledger: ?[]const u8, out: *Writer) !void {
    const allocator = ctx.allocator;
    const runs = try allocator.alloc(api.Timings, count);
    defer allocator.free(runs);
    const scratch = try allocator.alloc(f64, count);
    defer allocator.free(scratch);
    const guide = try benchGuide(allocator);
    defer allocator.free(guide);
    const file = if (ledger) |path| try std.Io.Dir.cwd().createFile(ctx.io, path, .{ .truncate = false }) else null;
    defer if (file) |f| f.close(ctx.io);

    const label = if (precision == .fp32) "fp32" else "fast";
    try out.print("Codec {s}, {d} measured runs per case (ms, median/p95)\n", .{ label, count });
    try out.writeAll("Case            Wall             GPU              T5            Encode          Prep           Sample           Decode\n");
    try out.flush();
    for ([_]struct { label: []const u8, seconds: f64, a2a: bool = false }{
        .{ .label = "5s", .seconds = 5 },     .{ .label = "30s", .seconds = 30 },
        .{ .label = "120s", .seconds = 120 }, .{ .label = "15s a2a", .seconds = 15, .a2a = true },
    }) |scenario| {
        const request: api.Request = .{
            .prompt = "Warm analog synthwave with punchy drums, 118 BPM",
            .seed = 42,
            .options = .{ .seconds = scenario.seconds, .init_audio = if (scenario.a2a) guide else null },
        };
        const warmup = try run(ctx, backend, request);
        allocator.free(warmup.wav);
        for (runs) |*timing| {
            const artifact = try run(ctx, backend, request);
            timing.* = artifact.timings;
            allocator.free(artifact.wav);
        }
        var measure: Measure = undefined;
        inline for (@typeInfo(Measure).@"struct".field_names) |field| @field(measure, field) = stats(scratch, runs, field);
        try out.print("{s:<8}", .{scenario.label});
        inline for (@typeInfo(Measure).@"struct".field_names) |field| {
            const m = @field(measure, field);
            try out.print(" {d:>7.1}/{d:<7.1}", .{ m.median, m.p95 });
        }
        try out.writeByte('\n');
        try out.flush();
        if (file) |f| {
            try f.lock(ctx.io, .exclusive);
            defer f.unlock(ctx.io);
            var buffer: [4096]u8 = undefined;
            var writer = f.writer(ctx.io, &buffer);
            try writer.seekTo((try f.stat(ctx.io)).size);
            try std.json.Stringify.value(.{
                .model = backend.describe().id,
                .device = ctx.metal.deviceName(),
                .codec_precision = label,
                .case = scenario.label,
                .seconds = scenario.seconds,
                .runs = count,
                .metrics = measure,
                .samples = runs,
            }, .{}, &writer.interface);
            try writer.interface.writeByte('\n');
            try writer.interface.flush();
        }
    }
}

fn benchGuide(allocator: std.mem.Allocator) ![]u8 {
    const frames = wav.sample_rate * 15;
    const samples = try allocator.alloc(f32, frames * wav.channels);
    defer allocator.free(samples);
    for (samples[0..frames], samples[frames..], 0..) |*left, *right, i| {
        const time = @as(f64, @floatFromInt(i)) / wav.sample_rate;
        left.* = @floatCast(0.2 * @sin(2 * std.math.pi * 220 * time));
        right.* = @floatCast(0.2 * @sin(2 * std.math.pi * 330 * time));
    }
    return wav.encodeWavBytes(allocator, samples, .{});
}
