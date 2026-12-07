const std = @import("std");
const yue2 = @import("yue2");
const ar = yue2.ar;
const testing = std.testing;
const allocator = testing.allocator;

fn fixtures() !yue2.golden.Fixtures {
    return yue2.golden.Fixtures.open(allocator, testing.io, yue2.golden.envDir()) catch |err| {
        if (err == error.FileNotFound and std.c.getenv("AUDIOMAX_YUE2_GOLDEN_DIR") == null) return error.SkipZigTest;
        return err;
    };
}

const Cosine = struct {
    aa: f64 = 0,
    bb: f64 = 0,
    ab: f64 = 0,

    fn add(self: *Cosine, actual: anytype, expected: @TypeOf(actual)) void {
        const a: f64 = @floatCast(actual);
        const b: f64 = @floatCast(expected);
        self.aa += a * a;
        self.bb += b * b;
        self.ab += a * b;
    }

    fn value(self: Cosine) f64 {
        return self.ab / @sqrt(self.aa * self.bb);
    }
};

fn logitsParity(f: yue2.golden.Fixtures, phase: []const u8, branch: usize, logits: []const f32) !bool {
    var passed = true;
    for ([_][]const u8{ "cpu", "mtl" }) |device| {
        var name: [128]u8 = undefined;
        const reference = try f.loadTensor(f32, try std.fmt.bufPrint(&name, "ar_{s}_{s}_{d}_logits.bin", .{ device, phase, branch }));
        defer reference.deinit();
        var cosine: Cosine = .{};
        for (logits, reference.data) |a, b| cosine.add(a, b);
        std.debug.print("  {s} {d} vs {s}: cosine {d:.12}\n", .{ phase, branch, device, cosine.value() });
        passed = passed and cosine.value() >= 0.99999;
    }
    return passed;
}

test "YuE2 full-vocabulary AR and sealed KV Ruach parity" {
    const dir = yue2.envYue2Dir() orelse return error.SkipZigTest;
    const f = try fixtures();
    defer f.deinit();
    const ctx = try yue2.metal.MetalCtx.init(@import("test_options").metallib ++ "");
    defer ctx.deinit();
    const path = try std.fs.path.join(allocator, &.{ dir, yue2.common.backbone_file });
    defer allocator.free(path);
    const engine = try ar.Engine.init(allocator, ctx, path);
    defer engine.deinit();

    var cache = try yue2.common.KvCache.init(ctx, .checkpoint, .three_stream, 64);
    defer cache.deinit();
    const branches: [3][]const u32 = .{ &.{ 151643, 0, 151847 }, &.{ 151643, 1, 2, 151847 }, &.{ 151643, 3, 151847 } };
    var decode: [3]ar.DecodeInput = undefined;
    var passed = true;
    for ((yue2.qwen_bpe.CfgMode.three_stream).branches(), branches, 0..) |branch, ids, i| {
        const stream = cache.get(branch).?;
        const logits = try engine.prefill(stream, ids[0 .. ids.len - 1], .full);
        passed = (try logitsParity(f, "prefill", i, logits)) and passed;
        decode[i] = .{ .stream = stream, .token = ids[ids.len - 1] };
    }
    const logits = try engine.decode(&decode, .full);
    for (0..3) |i| {
        const n = ar.VocabWindow.full.len();
        passed = (try logitsParity(f, "decode", i, logits[i * n ..][0..n])) and passed;
        try testing.expectEqual(branches[i].len, decode[i].stream.used_rows);
    }

    const ids_fixture = try f.loadTensor(i32, "ar_sealed_ids.bin");
    defer ids_fixture.deinit();
    const stream = cache.get(.C).?;
    stream.used_rows = 0;
    const ids: []align(1) const u32 = @ptrCast(ids_fixture.data);
    var aligned: [59]u32 = undefined;
    @memcpy(&aligned, ids);
    _ = try engine.prefill(stream, &aligned, null);
    try testing.expectEqual(59, stream.used_rows);
    for ([_][]const u8{ "ar_sealed_kv_k.bin", "ar_sealed_kv_v.bin" }, [_]yue2.metal.MetalBuf{ stream.k, stream.v }) |name, buf| {
        const reference = try f.loadTensor(f16, name);
        defer reference.deinit();
        const stride = stream.rowBytes() / @sizeOf(f16);
        var cosine: Cosine = .{};
        var worst: f64 = 1;
        for (0..stream.num_layers) |layer| {
            const actual = buf.asSlice(f16)[layer * stream.capacity_rows * stride ..][0 .. stream.used_rows * stride];
            const expected = reference.data[layer * actual.len ..][0..actual.len];
            var layer_cosine: Cosine = .{};
            for (actual, expected) |a, b| {
                cosine.add(a, b);
                layer_cosine.add(a, b);
            }
            worst = @min(worst, layer_cosine.value());
        }
        std.debug.print("  {s}: cosine {d:.12}, worst layer {d:.12}\n", .{ name, cosine.value(), worst });
        passed = passed and cosine.value() >= 0.9999 and worst >= 0.9999;
    }
    try testing.expect(passed);
}

const sampler = yue2.sampler;
const qwen = yue2.qwen_bpe;
const FixtureCases = struct {
    draw: []const struct { seed: i64, input: []const u8, file: []const u8 },
    sampling: []const struct {
        phase: []const u8,
        step: u64,
        logits: []const u8,
        history_file: []const u8,
        probabilities: []const u8,
    },
};

test "YuE2 sampler matches all Ruach CFG, probability, and draw fixtures" {
    const f = try fixtures();
    defer f.deinit();
    const cases = try f.loadJson(FixtureCases, "rng_cases.json");
    defer cases.deinit();
    var s = try sampler.Sampler.init(allocator);
    defer s.deinit();
    const vocab = ar.VocabWindow.full.len();
    const branches = try allocator.alloc(f32, 3 * vocab);
    defer allocator.free(branches);
    const probs = try allocator.alloc(f32, vocab);
    defer allocator.free(probs);
    for ([_][]const u8{ "sampling_cfg_C_logits.bin", "sampling_cfg_U_logits.bin", "sampling_cfg_S_logits.bin" }, 0..) |name, i| {
        const file = try f.loadTensor(f32, name);
        defer file.deinit();
        @memcpy(branches[i * vocab ..][0..vocab], file.data);
    }
    const expected_mix = try f.loadTensor(f32, "sampling_cfg_mixed_logits.bin");
    defer expected_mix.deinit();
    try sampler.mix(probs, branches, .three_stream, 2.4, 1.6);
    for (probs, expected_mix.data) |a, b| try testing.expectEqual(b, a);

    for (cases.value.sampling) |case| {
        const phase: sampler.Phase = if (std.mem.eql(u8, case.phase, "abc")) .score else .music;
        const file = try f.loadTensor(f32, case.logits);
        defer file.deinit();
        const logit_data = try allocator.alloc(f32, file.data.len);
        @memcpy(logit_data, file.data);
        defer allocator.free(logit_data);
        const history_file = try f.loadTensor(i32, case.history_file);
        defer history_file.deinit();
        const history = try allocator.alloc(u32, history_file.data.len);
        @memcpy(history, @as([]align(1) const u32, @ptrCast(history_file.data)));
        defer allocator.free(history);
        const expected = try f.loadTensor(f32, case.probabilities);
        defer expected.deinit();
        const candidates = try s.distribution(logit_data, 0, phase.defaults(), history, case.step, phase);
        try s.probabilities(candidates, probs, 0);
        for (probs, expected.data, 0..) |a, b, id| {
            if (a != b) std.debug.print("  {s} ID {d}: expected {d}, got {d}\n", .{ case.probabilities, id, b, a });
            try testing.expectEqual(b, a);
        }
    }

    const Log = fn (f32) callconv(.c) f32;
    const log = try yue2.common.systemMath(Log, "logf");
    for (cases.value.draw) |case| {
        const input = try f.loadTensor(f32, case.input);
        defer input.deinit();
        const expected = try f.loadTensor(f32, case.file);
        defer expected.deinit();
        var candidates: [7]sampler.Candidate = undefined;
        var len: usize = 0;
        var top: usize = 0;
        for (input.data, 0..) |p, i| {
            if (p == 0) continue;
            candidates[len] = .{ .id = @intCast(i), .score = log(p) };
            if (candidates[len].score > candidates[top].score) top = len;
            len += 1;
        }
        std.mem.swap(sampler.Candidate, &candidates[0], &candidates[top]);
        for (expected.data, 0..) |id, step| {
            try testing.expectEqual(@as(u32, @intFromFloat(id)), try yue2.common.Philox4x32.draw(@bitCast(case.seed), step, candidates[0..len]));
        }
    }
}

test "YuE2 score guard warning and failure rules" {
    const inspect = yue2.score_guard.inspect;
    const valid = inspect("X:1\nM:2/4\r\nL:1/16\nQ: 1/4=71\nK: Dm \t\nV:ins\n\"Cadd9\"C2d2|g4|");
    try testing.expect(valid.accepted() and !valid.missing_key_warning and !valid.no_note_warning);
    const missing = inspect("M:C|\nL:1/128\nQ:71\nV:Ins\nc4|");
    try testing.expect(missing.accepted() and missing.missing_key_warning and !missing.no_note_warning);
    const silent = inspect("M:4/4\nL:1/8\nK:CbMix\n\"A\"z8|![K:Dm]!z8|\n% A|");
    try testing.expect(silent.accepted() and silent.no_note_warning);
    const both = inspect("M:4/4\nL:1/8\nz8|");
    try testing.expect(both.accepted() and both.no_note_warning and both.missing_key_warning);
    const malformed = inspect("M:4/4\nL:1/8\nK:garbage\nc8|");
    try testing.expect(!malformed.accepted() and malformed.faults.malformed_key);
    const garbage = inspect("Q: 1/4=9\nM:300/4\nL:2/16\n:::g\n\"a,2 c'4\" d2|");
    try testing.expect(!garbage.accepted() and garbage.faults.missing_key and garbage.faults.malformed_meter and
        garbage.faults.malformed_note_length and garbage.faults.malformed_tempo and garbage.faults.repeated_colons and garbage.faults.swallowed_notes);
    try testing.expect(!inspect("M:4/4\nL:1/8\nK:C\n\"unclosed |d2").accepted());
    try testing.expect(!inspect("K:C\nM:4/4\nL:1/8\n").accepted());
}

fn openEngine(ctx: yue2.metal.MetalCtx) !*ar.Engine {
    const dir = yue2.envYue2Dir() orelse return error.SkipZigTest;
    const path = try std.fs.path.join(allocator, &.{ dir, yue2.common.backbone_file });
    defer allocator.free(path);
    return ar.Engine.init(allocator, ctx, path);
}

fn metalContext() !yue2.metal.MetalCtx {
    if (yue2.envYue2Dir() == null) return error.SkipZigTest;
    return yue2.metal.MetalCtx.init(@import("test_options").metallib ++ "");
}

fn expectCfgEquivalent(engine: *ar.Engine, session: *ar.ArSession) !void {
    const width = ar.VocabWindow.music.len();
    var third = try engine.initStream(256);
    defer third.deinit();
    const prefix = try qwen.buildPrompt(&engine.tokenizer, allocator, .off, .S, session.options.style, "", &.{});
    defer allocator.free(prefix);
    try testing.expectEqualSlices(u32, session.prefixes[0].?, prefix);
    const logits = try engine.prefill(&third, prefix, .music);
    const three = try allocator.alloc(f32, 3 * width);
    defer allocator.free(three);
    @memcpy(three[0 .. 2 * width], session.branch_logits[0 .. 2 * width]);
    @memcpy(three[2 * width ..], logits);
    try testing.expectEqualSlices(f32, three[0..width], three[2 * width ..]);
    const mixed = try allocator.alloc(f32, width);
    defer allocator.free(mixed);
    try sampler.mix(mixed, three, .three_stream, session.options.cfg_audio, session.options.cfg_lyrics);
    try testing.expectEqualSlices(f32, session.mixed[0..width], mixed);
    const settings = session.options.music_sampling;
    const two_id = try session.sampler.draw(session.mixed[0..width], ar.VocabWindow.music.start, settings, &.{}, 42, 0, .music);
    const three_id = try session.sampler.draw(mixed, ar.VocabWindow.music.start, settings, &.{}, 42, 0, .music);
    try testing.expectEqual(two_id, three_id);
}

test "YuE2 sessions lower the floor, seal EOS and caps, and release guidance" {
    try testing.expectEqual(12000, try ar.musicTokenCap(600, 50));
    try testing.expectEqual(100, try ar.musicTokenCap(4.039, 42));
    try testing.expectEqual(9, try ar.musicTokenCap(480, 24554));
    try testing.expectError(error.ArContextFull, ar.musicTokenCap(1, 24574));
    const ctx = try metalContext();
    defer ctx.deinit();
    const engine = try openEngine(ctx);
    defer engine.deinit();

    for ([_]ar.Termination{ .duration_cap, .eos }) |reason| {
        const lyrics = if (reason == .eos) "A line to sing" else "";
        var options: ar.SessionOptions = .{
            .cot = .off,
            .style = "Instrumental, ambient piano, soft cello, 80 BPM",
            .lyrics = lyrics,
            .seconds = if (reason == .eos) 1 else 0.08,
            .cfg_audio = 2.4,
            .cfg_lyrics = 1.6,
            .seed = 4646,
        };
        if (reason == .eos) {
            options.music_sampling.min_tokens = 1;
            options.music_sampling.temperature = 0;
        }
        var session = try ar.ArSession.init(allocator, engine, options);
        defer session.deinit();
        try testing.expectEqual(if (reason == .eos) qwen.CfgMode.three_stream else .two_stream, session.mode);
        try testing.expectEqual(@as(usize, if (reason == .eos) 1 else 2), session.options.music_sampling.min_tokens);
        try testing.expectEqual(256, session.cache.get(.C).?.capacity_rows);
        for (session.mode.branches(), 0..) |_, i| {
            const stage = try session.advance(16);
            try testing.expectEqual(if (i + 1 == session.mode.branches().len) ar.Stage.music else .music_prefill, stage);
        }

        if (reason == .duration_cap) {
            try expectCfgEquivalent(engine, &session);
        } else {
            // Force EOS through the actual sampler once its floor permits it.
            try testing.expectEqual(ar.Stage.music, try session.advance(1));
            session.mixed[qwen.MUSIC_END - ar.VocabWindow.music.start] = std.math.floatMax(f32);
        }
        const before = session.cache.residentBytes();
        if (reason == .duration_cap)
            try testing.expectEqual(ar.Stage.music, try session.advance(1));
        try testing.expectEqual(ar.Stage.sealed, try session.advance(1));
        try testing.expect(session.cache.get(.U) == null and session.cache.get(.S) == null);
        try testing.expectEqual(before / session.mode.branches().len, session.cache.residentBytes());
        var sealed = try session.takeSealed();
        defer sealed.deinit();
        try testing.expectEqual(ar.Stage.taken, session.stage);
        try testing.expectEqual(0, session.cache.residentBytes());
        try testing.expectEqual(reason, sealed.termination);
        try testing.expectEqual(@as(usize, if (reason == .eos) 1 else 2), sealed.tokens.len);
        try testing.expectEqual(sealed.prefix_rows + sealed.tokens.len + 1, sealed.stream.used_rows);
        for (sealed.tokens) |id| try testing.expect(id >= qwen.MUSIC_CODE_BASE and id < ar.VocabWindow.music.end);

        // Independently decode the same sequence with and without its final
        // end token. Verify the transferred cache holds the resulting EOS row.
        var replay = try engine.initStream(256);
        defer replay.deinit();
        _ = try engine.prefill(&replay, session.prefixes[0].?, null);
        for (sealed.tokens) |id| _ = try engine.decode(&.{.{ .stream = &replay, .token = id }}, null);
        try testing.expectEqual(sealed.stream.used_rows - 1, replay.used_rows);
        _ = try engine.decode(&.{.{ .stream = &replay, .token = qwen.MUSIC_END }}, null);
        for (0..replay.num_layers) |layer| {
            const width = replay.rowBytes() / @sizeOf(f16);
            const start = (layer * replay.capacity_rows + replay.used_rows - 1) * width;
            for ([_]yue2.metal.MetalBuf{ replay.k, replay.v }, [_]yue2.metal.MetalBuf{ sealed.stream.k, sealed.stream.v }) |a, b| {
                var cosine: Cosine = .{};
                for (a.asSlice(f16)[start..][0..width], b.asSlice(f16)[start..][0..width]) |x, y| cosine.add(x, y);
                try testing.expect(cosine.value() >= 0.9999);
            }
        }
    }
}

test "YuE2 generated score uses exact ABC IDs and retries a rejected plan" {
    const ctx = try metalContext();
    defer ctx.deinit();
    const engine = try openEngine(ctx);
    defer engine.deinit();
    var options: ar.SessionOptions = .{ .cot = .melody, .seconds = 1, .seed = 10, .plan_retries = 1 };
    options.score_sampling.min_tokens = 0;
    options.score_sampling.temperature = 0;
    var session = try ar.ArSession.init(allocator, engine, options);
    defer session.deinit();
    try testing.expectEqual(ar.Stage.score, try session.advance(1));
    session.mixed[qwen.ABC_END] = std.math.floatMax(f32);
    try testing.expectEqual(ar.Stage.score_prefill, try session.advance(1));
    try testing.expectEqual(1, session.plan_attempt);
    try testing.expectEqual(0, session.cache.get(.C).?.used_rows);
    try testing.expectEqual(ar.Stage.score, try session.advance(1));
    const abc = "M:4/4\nL:1/8\nK:C\nC8|";
    const ids = try engine.tokenizer.encode(allocator, abc);
    defer allocator.free(ids);
    for (ids) |id| {
        session.mixed[id] = std.math.floatMax(f32);
        try testing.expectEqual(ar.Stage.score, try session.advance(1));
    }
    session.mixed[qwen.ABC_END] = std.math.floatMax(f32);
    try testing.expectEqual(ar.Stage.music_prefill, try session.advance(1));
    try testing.expect(session.score_report.?.accepted());
    try testing.expectEqualStrings(abc, session.score_text.?);
    const prefix = session.prefixes[0].?;
    try testing.expectEqualSlices(u32, ids, prefix[prefix.len - ids.len - 2 ..][0..ids.len]);
    try testing.expectEqual(qwen.ABC_START, prefix[prefix.len - ids.len - 3]);
    session.cancel();
    try testing.expectEqual(ar.Stage.cancelled, try session.advance(1));
    try testing.expectEqual(0, session.cache.residentBytes());
}

fn benchmarkDecode(engine: *ar.Engine, inputs: []const ar.DecodeInput, used_rows: usize) !void {
    const repeats = 8;
    var gpu_ms: f64 = 0;
    for (0..2) |_| {
        for (inputs) |input| input.stream.used_rows = used_rows;
        _ = try engine.decode(inputs, .music);
    }
    const start: std.Io.Clock.Timestamp = .now(testing.io, .awake);
    for (0..repeats) |_| {
        for (inputs) |input| input.stream.used_rows = used_rows;
        _ = try engine.decode(inputs, .music);
        gpu_ms += engine.last_gpu_ms;
    }
    const wall_ms = @as(f64, @floatFromInt(start.durationTo(.now(testing.io, .awake)).raw.toNanoseconds())) / (1e6 * repeats);
    std.debug.print("  {d} streams, {d} rows: {d:.3} steps/s, {d:.3} ms/step wall, {d:.3} ms/step GPU\n", .{
        inputs.len, used_rows, 1000 / wall_ms, wall_ms, gpu_ms / repeats,
    });
    for (inputs) |input| input.stream.used_rows = used_rows;
}

test "YuE2 warm sliced-head decode benchmark at 1500 and 6000 rows" {
    const ctx = try metalContext();
    defer ctx.deinit();
    const engine = try openEngine(ctx);
    defer engine.deinit();
    const f = try fixtures();
    defer f.deinit();
    const ids = try f.loadTensor(i32, "ar_sealed_ids.bin");
    defer ids.deinit();
    var cache = try yue2.common.KvCache.init(ctx, .checkpoint, .three_stream, 6144);
    defer cache.deinit();
    const branches = (qwen.CfgMode.three_stream).branches();
    const style = "Instrumental, ambient piano, soft cello, 80 BPM";
    const code = @as(u32, @intCast(ids.data[42]));
    const codec_ids = ids.data[42 .. ids.data.len - 1];
    var batch: [ar.prefill_chunk_rows]u32 = undefined;
    for (branches) |branch| {
        const prefix = try qwen.buildPrompt(&engine.tokenizer, allocator, .off, branch, style, "A line to sing", &.{});
        defer allocator.free(prefix);
        _ = try engine.prefill(cache.get(branch).?, prefix, null);
    }
    for ([_]usize{ 1500, 6000 }) |used_rows| {
        for (branches) |branch| {
            const stream = cache.get(branch).?;
            while (stream.used_rows < used_rows) {
                const len = @min(batch.len, used_rows - stream.used_rows);
                for (batch[0..len], stream.used_rows..) |*id, pos| id.* = @intCast(codec_ids[pos % codec_ids.len]);
                _ = try engine.prefill(stream, batch[0..len], null);
            }
        }
        const vocal_c: ar.DecodeInput = .{ .stream = cache.get(.C).?, .token = code };
        const u: ar.DecodeInput = .{ .stream = cache.get(.U).?, .token = code };
        const instrumental_c: ar.DecodeInput = .{ .stream = cache.get(.S).?, .token = code };
        try benchmarkDecode(engine, &.{ instrumental_c, u }, used_rows);
        try benchmarkDecode(engine, &.{ vocal_c, u, instrumental_c }, used_rows);
    }

    // Exercise unequal branch lengths across different numbers of split-K
    // tiles and compare the batched logits with independent one-row forwards.
    var inputs: [3]ar.DecodeInput = undefined;
    const positions = [_]usize{ 1500, 1717, 5999 };
    for (branches, positions, 0..) |branch, pos, i| {
        const stream = cache.get(branch).?;
        stream.used_rows = pos;
        inputs[i] = .{ .stream = stream, .token = code };
    }
    const batched = try allocator.dupe(f32, try engine.decode(&inputs, .music));
    defer allocator.free(batched);
    for (inputs, positions, 0..) |input, pos, i| {
        try testing.expectEqual(pos + 1, input.stream.used_rows);
        input.stream.used_rows = pos;
        const independent = try engine.decode(&.{input}, .music);
        var cosine: Cosine = .{};
        for (independent, batched[i * independent.len ..][0..independent.len]) |a, b| cosine.add(a, b);
        try testing.expect(cosine.value() >= 0.99999);
    }
}
