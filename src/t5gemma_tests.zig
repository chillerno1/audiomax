const std = @import("std");
const golden = @import("golden.zig");
const metal = @import("metal.zig");
const npz = @import("npz.zig");
const model_weights = @import("model_weights.zig");
const tokenizer = @import("tokenizer.zig");
const t5 = @import("t5gemma.zig");

const testing = std.testing;
const seq = t5.sequence_len;
const hidden = t5.hidden_size;
const synth_prompt = "Warm analog synthwave with punchy drums, 118 BPM";

const TokenRow = struct {
    prompt: []const u8,
    ids: [seq]i32,
    mask: [seq]i32,
};

test "SentencePiece matches all 20 golden prompts and preserves edge cases" {
    const models_dir = model_weights.envModelsDir() orelse return error.SkipZigTest;
    const fixtures_dir = golden.envDir() orelse return error.SkipZigTest;
    const path = try std.fs.path.join(testing.allocator, &.{ models_dir, "t5gemma_f16.npz" });
    defer testing.allocator.free(path);
    var archive = try npz.NpzFile.open(testing.allocator, path);
    defer archive.deinit();
    const model = archive.getEntry("TOKENIZER_MODEL") orelse return error.MissingTokenizerModel;
    var tok = try tokenizer.Tokenizer.init(testing.allocator, model.bytes);
    defer tok.deinit();
    var work: tokenizer.Scratch = .{};
    defer work.deinit(testing.allocator);

    const fixtures = try golden.Fixtures.open(testing.allocator, testing.io, fixtures_dir);
    defer fixtures.deinit();
    const json = try fixtures.readFile("t5gemma_tokens.json");
    defer testing.allocator.free(json);
    const parsed = try std.json.parseFromSlice([]TokenRow, testing.allocator, json, .{});
    defer parsed.deinit();
    try testing.expectEqual(20, parsed.value.len);
    var ids: [seq]i32 = undefined;
    var mask: [seq]i32 = undefined;
    for (parsed.value) |row| {
        try tok.tokenize(&work, &.{row.prompt}, seq, &ids, &mask);
        testing.expectEqualSlices(i32, &row.ids, &ids) catch |err| {
            std.debug.print("Token mismatch for {s}\n", .{row.prompt});
            return err;
        };
        try testing.expectEqualSlices(i32, &row.mask, &mask);
    }
    std.debug.print(" T5Gemma tokenizer: 20/20 prompts, 5120 IDs and 5120 mask entries exact\n", .{});

    const edges = [_]struct { prompt: []const u8, expected: []const i32 }{
        .{ .prompt = "", .expected = &.{} },
        .{ .prompt = "  soft rain  ", .expected = &.{ 139, 22509, 8980, 139 } },
        .{ .prompt = "a\nnew\tline", .expected = &.{ 235250, 108, 1404, 226, 703 } },
        .{ .prompt = "a\u{301}", .expected = &.{ 235250, 236703 } },
        .{ .prompt = "\u{2ffff}\x00", .expected = &.{ 457, 392, 408, 408, 217 } },
        .{ .prompt = "a <start_of_turn>b", .expected = &.{ 235250, 235248, 106, 235268 } },
        .{ .prompt = "<pad>", .expected = &.{ 235322, 8939, 235313 } },
    };
    for (edges) |edge| {
        try tok.tokenize(&work, &.{edge.prompt}, seq, &ids, &mask);
        try testing.expectEqualSlices(i32, edge.expected, ids[0..edge.expected.len]);
        for (edge.expected, mask[0..edge.expected.len]) |_, keep| try testing.expectEqual(1, keep);
        for (ids[edge.expected.len..], mask[edge.expected.len..]) |id, keep| {
            try testing.expectEqual(0, id);
            try testing.expectEqual(0, keep);
        }
    }
    // Each code point requires four byte tokens, including across truncation.
    const codepoint = "\u{40000}";
    var long: [seq + 4]u8 = undefined;
    for (0..long.len / codepoint.len) |i| @memcpy(long[i * codepoint.len ..][0..codepoint.len], codepoint);
    var full_ids: [seq + 4]i32 = undefined;
    var full_mask: [seq + 4]i32 = undefined;
    try tok.tokenize(&work, &.{&long}, seq + 4, &full_ids, &full_mask);
    try tok.tokenize(&work, &.{&long}, seq, &ids, &mask);
    try testing.expectEqualSlices(i32, full_ids[0..seq], &ids);
    try testing.expectEqualSlices(i32, full_mask[0..seq], &mask);
    for (full_ids, full_mask, 0..) |id, keep, i| {
        const bytes = [_]i32{ 458, 345, 345, 345 };
        try testing.expectEqual(bytes[i % bytes.len], id);
        try testing.expectEqual(1, keep);
    }
}

// All lengths in a synthetic piece record fit in a one-byte protobuf varint.
fn addPiece(proto: *std.ArrayList(u8), text: []const u8, score: f32, kind: u8) !void {
    var score_bytes: [4]u8 = undefined;
    std.mem.writeInt(u32, &score_bytes, @bitCast(score), .little);
    try proto.appendSlice(testing.allocator, &.{ 0x0a, @intCast(text.len + 9), 0x0a, @intCast(text.len) });
    try proto.appendSlice(testing.allocator, text);
    try proto.append(testing.allocator, 0x15);
    try proto.appendSlice(testing.allocator, &score_bytes);
    try proto.appendSlice(testing.allocator, &.{ 0x18, kind });
}

test "SentencePiece resolves score ties leftmost, freezes user pieces, and resegments unused merges" {
    var proto: std.ArrayList(u8) = .empty;
    defer proto.deinit(testing.allocator);
    const pieces = [_]struct { text: []const u8, score: f32, kind: u8 }{
        .{ .text = "<pad>", .score = 0, .kind = 3 },
        .{ .text = "</s>", .score = 0, .kind = 3 },
        .{ .text = "<s>", .score = 0, .kind = 3 },
        .{ .text = "<unk>", .score = 0, .kind = 2 },
        .{ .text = "a", .score = -3, .kind = 1 },
        .{ .text = "b", .score = -3, .kind = 1 },
        .{ .text = "c", .score = -3, .kind = 1 },
        .{ .text = "ab", .score = -1, .kind = 1 },
        .{ .text = "bc", .score = -1, .kind = 1 },
        .{ .text = "d", .score = -3, .kind = 1 },
        .{ .text = "cd", .score = 0, .kind = 5 },
        .{ .text = "bcd", .score = -2, .kind = 1 },
        .{ .text = "<u", .score = 0, .kind = 4 },
        .{ .text = "<user>", .score = 0, .kind = 4 },
        .{ .text = "a<user>", .score = 1, .kind = 1 },
    };
    for (pieces) |piece| try addPiece(&proto, piece.text, piece.score, piece.kind);
    const hex = "0123456789ABCDEF";
    for (0..256) |byte| {
        try addPiece(&proto, &.{ '<', '0', 'x', hex[byte >> 4], hex[byte & 15], '>' }, 0, 6);
    }
    // TrainerSpec: BPE, vocab_size=271, byte_fallback, unk/bos/eos/pad.
    try proto.appendSlice(testing.allocator, &.{ 0x12, 20, 0x18, 2, 0x20, 0x8f, 2, 0x98, 2, 1, 0xc0, 2, 3, 0xc8, 2, 2, 0xd0, 2, 1, 0xd8, 2, 0 });
    // NormalizerSpec: identity, no dummy prefix, keep extra spaces.
    try proto.appendSlice(testing.allocator, "\x1a\x0e\x0a\x08identity\x18\x00\x20\x00");

    var tok = try tokenizer.Tokenizer.init(testing.allocator, proto.items);
    defer tok.deinit();
    var work: tokenizer.Scratch = .{};
    defer work.deinit(testing.allocator);
    const prompts = [_][]const u8{ "abc", "cd", "bcd", "a<user><u", "☃" };
    var ids: [prompts.len * 3]i32 = undefined;
    var mask: [prompts.len * 3]i32 = undefined;
    try tok.tokenize(&work, &prompts, 3, &ids, &mask);
    const expected = [_][3]i32{
        .{ 7, 6, 0 }, // ab wins over bc at equal score.
        .{ 6, 9, 0 }, // The final unused cd splits back into c, d.
        .{ 11, 0, 0 }, // The unused merge can participate in a larger piece.
        .{ 4, 13, 12 }, // A user-defined symbol stays intact.
        .{ 15 + 0xe2, 15 + 0x98, 15 + 0x83 },
    };
    for (0..prompts.len) |row| {
        try testing.expectEqualSlices(i32, &expected[row], ids[row * 3 ..][0..3]);
        for (expected[row], mask[row * 3 ..][0..3]) |id, keep|
            try testing.expectEqual(@as(i32, @intFromBool(id != 0)), keep);
    }
}

const Metrics = struct {
    count: usize = 0,
    finite: usize = 0,
    expected_sq: f64 = 0,
    actual_sq: f64 = 0,
    error_sq: f64 = 0,
    dot: f64 = 0,
    max_abs: f64 = 0,

    fn add(self: *Metrics, actual: f16, expected: f16) void {
        self.count += 1;
        if (!std.math.isFinite(actual) or !std.math.isFinite(expected)) return;
        self.finite += 1;
        const a: f64 = actual;
        const e: f64 = expected;
        const diff = a - e;
        self.expected_sq += e * e;
        self.actual_sq += a * a;
        self.error_sq += diff * diff;
        self.dot += a * e;
        self.max_abs = @max(self.max_abs, @abs(diff));
    }

    fn verify(self: Metrics, label: []const u8, region: []const u8) !void {
        if (self.count == 0) {
            std.debug.print(" {s} {s}: 0 elements\n", .{ label, region });
            return;
        }
        const rel_l2 = @sqrt(self.error_sq / self.expected_sq);
        const cosine = self.dot / @sqrt(self.expected_sq * self.actual_sq);
        std.debug.print(" {s} {s}: finite {d}/{d}, rel L2 {d:.7}, max abs {d:.7}, cosine {d:.9}\n", .{
            label, region, self.finite, self.count, rel_l2, self.max_abs, cosine,
        });
        try testing.expectEqual(self.count, self.finite);
        try testing.expect(rel_l2 < 1e-2);
        try testing.expect(self.max_abs < 0.05);
        try testing.expect(cosine > 0.9999);
    }
};

fn compare(
    label: []const u8,
    actual: []const f16,
    expected: []align(1) const f16,
    mask: []const i32,
    expected_mask: []align(1) const i32,
) !void {
    try testing.expectEqual(expected_mask.len, mask.len);
    for (expected_mask, mask) |expected_keep, keep| try testing.expectEqual(expected_keep, keep);
    try testing.expectEqual(expected.len, actual.len);
    var real: Metrics = .{};
    var pad: Metrics = .{};
    for (actual, expected, 0..) |a, e, i| {
        if (mask[i / hidden] == 1) real.add(a, e) else pad.add(a, e);
    }
    try real.verify(label, "real");
    try pad.verify(label, "padded");
}

fn embeds(slice: metal.BufferSlice) []const f16 {
    const bytes: []align(2) const u8 = @alignCast(slice.ptr()[0..slice.byte_len]);
    return std.mem.bytesAsSlice(f16, bytes);
}

test "T5Gemma single and batched FP16 encoder parity" {
    const models_dir = model_weights.envModelsDir() orelse return error.SkipZigTest;
    const fixtures_dir = golden.envDir() orelse return error.SkipZigTest;
    const fixtures = try golden.Fixtures.open(testing.allocator, testing.io, fixtures_dir);
    defer fixtures.deinit();
    const synth_file = try fixtures.loadBinary("t5gemma_embeds_synth.bin");
    defer synth_file.deinit();
    const empty_file = try fixtures.loadBinary("t5gemma_embeds_empty.bin");
    defer empty_file.deinit();
    const synth_mask_file = try fixtures.loadBinary("t5gemma_mask_synth.bin");
    defer synth_mask_file.deinit();
    const empty_mask_file = try fixtures.loadBinary("t5gemma_mask_empty.bin");
    defer empty_mask_file.deinit();

    const synth_tensor = try synth_file.tensor("embeds");
    const empty_tensor = try empty_file.tensor("embeds");
    const synth_mask_tensor = try synth_mask_file.tensor("mask");
    const empty_mask_tensor = try empty_mask_file.tensor("mask");
    for ([_]golden.Tensor{ synth_tensor, empty_tensor }) |tensor|
        try testing.expectEqualSlices(usize, &.{ 1, seq, hidden }, tensor.shape);
    for ([_]golden.Tensor{ synth_mask_tensor, empty_mask_tensor }) |tensor|
        try testing.expectEqualSlices(usize, &.{ 1, seq }, tensor.shape);
    const synth = try synth_tensor.asSlice(f16);
    const empty = try empty_tensor.asSlice(f16);
    const synth_mask = try synth_mask_tensor.asSlice(i32);
    const empty_mask = try empty_mask_tensor.asSlice(i32);

    const ctx = try metal.MetalCtx.init(@import("test_options").metallib ++ "");
    defer ctx.deinit();
    var allocations = testing.FailingAllocator.init(testing.allocator, .{});
    var encoder = try t5.T5Gemma.init(allocations.allocator(), testing.io, ctx, models_dir);
    defer encoder.deinit();

    _ = try encoder.encode(ctx, &.{synth_prompt}, seq);
    _ = try encoder.encode(ctx, &.{ synth_prompt, "" }, seq);
    const alloc_count = allocations.allocations;
    const resize_count = allocations.resize_index;
    const scratch_handle = encoder.scratch.buffer.handle;
    const single = try encoder.encode(ctx, &.{synth_prompt}, seq);
    std.debug.print(" T5Gemma warm B=1 on {s}: {d:.3} ms GPU\n", .{ ctx.deviceName(), single.gpu_ms });
    try compare("synth", embeds(single.embeds_slice), synth, single.mask_i32, synth_mask);

    const blank = try encoder.encode(ctx, &.{""}, seq);
    try compare("empty", embeds(blank.embeds_slice), empty, blank.mask_i32, empty_mask);

    const batched = blk: {
        try ctx.begin(true);
        errdefer ctx.discard();
        const output = try encoder.encodeInto(ctx, &.{ synth_prompt, "" }, seq);
        const ms = try ctx.commitWait();
        std.debug.print(" T5Gemma warm B=2 on {s}: {d:.3} ms GPU\n", .{ ctx.deviceName(), ms });
        break :blk output;
    };
    const batch_embeds = embeds(batched.embeds_slice);
    try compare("B=2 synth", batch_embeds[0 .. seq * hidden], synth, batched.mask_i32[0..seq], synth_mask);
    try compare("B=2 empty", batch_embeds[seq * hidden ..], empty, batched.mask_i32[seq..], empty_mask);
    try testing.expectEqual(alloc_count, allocations.allocations);
    try testing.expectEqual(resize_count, allocations.resize_index);
    try testing.expectEqual(scratch_handle, encoder.scratch.buffer.handle);

    // Grow the arena and exercise both halves of the attention softmax.
    const codepoint = "\u{40000}";
    var full_prompt: [seq]u8 = undefined;
    for (0..full_prompt.len / codepoint.len) |i|
        @memcpy(full_prompt[i * codepoint.len ..][0..codepoint.len], codepoint);
    const grown = try encoder.encode(ctx, &.{ "", &full_prompt, "" }, seq);
    const grown_embeds = embeds(grown.embeds_slice);
    try testing.expectEqual(3 * seq * hidden, grown_embeds.len);
    try compare("B=3 empty", grown_embeds[0 .. seq * hidden], empty, grown.mask_i32[0..seq], empty_mask);
    try testing.expectEqualSlices(i32, grown.mask_i32[0..seq], grown.mask_i32[2 * seq ..]);
    try testing.expectEqualSlices(f16, grown_embeds[0 .. seq * hidden], grown_embeds[2 * seq * hidden ..]);
    for (grown.mask_i32[seq .. 2 * seq]) |keep| try testing.expectEqual(1, keep);
    for (grown_embeds[seq * hidden .. 2 * seq * hidden]) |value| try testing.expect(std.math.isFinite(value));
}
