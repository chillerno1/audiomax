//! Frozen Qwen tokenizer and YuE2 text/ABC/media protocol.
const std = @import("std");
const gguf = @import("gguf.zig");
const unicode = @import("qwen_unicode.zig");
const Allocator = std.mem.Allocator;

pub const EOD: u32 = 151643;
pub const ABC_START: u32 = 151847;
pub const ABC_END: u32 = 151848;
pub const MUSIC_START: u32 = 151851;
pub const MUSIC_END: u32 = 151852;
pub const MUSIC_CODE_BASE: u32 = 151853;
pub const MUSIC_CODE_COUNT: u32 = 32768;
pub const token_count = 151851;
pub const merge_count = 151387;

fn makeByteEncoder() [256]u21 {
    var output: [256]u21 = undefined;
    var extra: u21 = 256;
    for (&output, 0..) |*cp, byte| {
        cp.* = switch (byte) {
            '!'...'~', 0xa1...0xac, 0xae...0xff => @intCast(byte),
            else => blk: {
                defer extra += 1;
                break :blk extra;
            },
        };
    }
    return output;
}

const byte_encoder = makeByteEncoder();
const Merge = struct { rank: u32, token: u32 };

/// Token strings borrow the GGUF mapping, which must outlive this tokenizer.
pub const Tokenizer = struct {
    tokens: [][]const u8,
    merges: std.AutoHashMapUnmanaged([2]u32, Merge) = .empty,
    byte_ids: [256]u32,
    byte_decoder: [324]?u8,
    allocator: Allocator,

    pub fn init(allocator: Allocator, file: *const gguf.GgufFile) !Tokenizer {
        const vocab = file.getValue("tokenizer.ggml.tokens", .array) orelse return error.MissingTokenizer;
        const merge_data = file.getValue("tokenizer.ggml.merges", .array) orelse return error.MissingTokenizer;
        if (vocab.kind != .string or vocab.count != token_count or merge_data.kind != .string or merge_data.count != merge_count)
            return error.InvalidTokenizer;
        var self: Tokenizer = .{
            .tokens = try allocator.alloc([]const u8, vocab.count),
            .byte_ids = undefined,
            .byte_decoder = @splat(null),
            .allocator = allocator,
        };
        errdefer self.deinit();
        var ids: std.StringHashMapUnmanaged(u32) = .empty;
        defer ids.deinit(allocator);
        try ids.ensureTotalCapacity(allocator, token_count);
        var entries = vocab.iterator();
        for (self.tokens, 0..) |*token, i| {
            token.* = entries.next().?.string;
            ids.putAssumeCapacity(token.*, @intCast(i));
        }
        for (byte_encoder, 0..) |cp, i| {
            var buf: [4]u8 = undefined;
            const len = try std.unicode.utf8Encode(cp, &buf);
            self.byte_ids[i] = ids.get(buf[0..len]) orelse return error.InvalidTokenizer;
            self.byte_decoder[cp] = @intCast(i);
        }

        var joined: std.ArrayList(u8) = .empty;
        defer joined.deinit(allocator);
        try self.merges.ensureTotalCapacity(allocator, merge_count);
        entries = merge_data.iterator();
        for (0..merge_data.count) |rank| {
            const pair = entries.next().?.string;
            const split = std.mem.indexOfScalar(u8, pair, ' ') orelse return error.InvalidTokenizer;
            const a = pair[0..split];
            const b = pair[split + 1 ..];
            joined.clearRetainingCapacity();
            try joined.appendSlice(allocator, a);
            try joined.appendSlice(allocator, b);
            const left = ids.get(a) orelse return error.InvalidTokenizer;
            const right = ids.get(b) orelse return error.InvalidTokenizer;
            const token = ids.get(joined.items) orelse return error.InvalidTokenizer;
            self.merges.putAssumeCapacity(.{ left, right }, .{ .rank = @intCast(rank), .token = token });
        }
        return self;
    }

    pub fn deinit(self: *Tokenizer) void {
        self.merges.deinit(self.allocator);
        self.allocator.free(self.tokens);
        self.* = undefined;
    }

    pub fn encode(self: *const Tokenizer, allocator: Allocator, text: []const u8) ![]u32 {
        const ascii = for (text) |byte| {
            if (byte >= 0x80) break false;
        } else true;
        const normalized = if (ascii) null else try unicode.normalize(allocator, text);
        defer if (normalized) |bytes| allocator.free(bytes);
        const input = normalized orelse text;
        var result: std.ArrayList(u32) = .empty;
        errdefer result.deinit(allocator);
        var start: usize = 0;
        while (start < input.len) {
            const end = chunkEnd(input, start);
            const base = result.items.len;
            try result.ensureUnusedCapacity(allocator, end - start);
            for (input[start..end]) |byte| result.appendAssumeCapacity(self.byte_ids[byte]);
            self.mergeChunk(&result, base);
            start = end;
        }
        return result.toOwnedSlice(allocator);
    }

    fn mergeChunk(self: *const Tokenizer, result: *std.ArrayList(u32), base: usize) void {
        while (result.items.len - base > 1) {
            const work = result.items[base..];
            var best: Merge = .{ .rank = std.math.maxInt(u32), .token = 0 };
            var pos: usize = 0;
            for (work[0 .. work.len - 1], work[1..], 0..) |a, b, i| {
                const merge = self.merges.get(.{ a, b }) orelse continue;
                if (merge.rank < best.rank) {
                    best = merge;
                    pos = i;
                }
            }
            if (best.rank == std.math.maxInt(u32)) break;
            work[pos] = best.token;
            _ = result.orderedRemove(base + pos + 1);
        }
    }

    /// Returns the original bytes, which can be incomplete UTF-8 for partial tokens.
    pub fn decode(self: *const Tokenizer, allocator: Allocator, ids: []const u32) ![]u8 {
        var bytes: std.ArrayList(u8) = .empty;
        errdefer bytes.deinit(allocator);
        for (ids) |id| {
            if (id >= self.tokens.len) continue;
            var it = (try std.unicode.Utf8View.init(self.tokens[id])).iterator();
            while (it.nextCodepoint()) |cp| {
                if (cp >= self.byte_decoder.len) continue;
                if (self.byte_decoder[cp]) |byte| try bytes.append(allocator, byte);
            }
        }
        return bytes.toOwnedSlice(allocator);
    }
};

const Rune = struct { cp: u21, end: usize };

fn at(text: []const u8, pos: usize) Rune {
    const len = std.unicode.utf8ByteSequenceLength(text[pos]) catch unreachable;
    return .{ .cp = std.unicode.utf8Decode(text[pos..][0..len]) catch unreachable, .end = pos + len };
}

fn chunkEnd(text: []const u8, start: usize) usize {
    const first = at(text, start);
    if (first.cp == '\'') {
        for ([_][]const u8{ "s", "t", "re", "ve", "m", "ll", "d" }) |suffix| {
            if (text.len - first.end >= suffix.len and std.ascii.eqlIgnoreCase(text[first.end..][0..suffix.len], suffix))
                return first.end + suffix.len;
        }
    }

    const letter = unicode.isLetter(first.cp);
    const number = unicode.isNumber(first.cp);
    const letter_start = if (!letter and !number and !unicode.isNewline(first.cp)) first.end else start;
    var end = letter_start;
    while (end < text.len) {
        const next = at(text, end);
        if (!unicode.isLetter(next.cp)) break;
        end = next.end;
    }
    if (end > letter_start) return end;
    if (number) return first.end;

    const symbol_start = if (first.cp == ' ') first.end else start;
    end = symbol_start;
    while (end < text.len) {
        const next = at(text, end);
        if (unicode.isSpace(next.cp) or unicode.isLetter(next.cp) or unicode.isNumber(next.cp)) break;
        end = next.end;
    }
    if (end > symbol_start) {
        while (end < text.len) {
            const next = at(text, end);
            if (!unicode.isNewline(next.cp)) break;
            end = next.end;
        }
        return end;
    }

    end = start;
    var last = start;
    var last_newline_end: ?usize = null;
    while (end < text.len) {
        const next = at(text, end);
        if (!unicode.isSpace(next.cp)) break;
        if (unicode.isNewline(next.cp)) last_newline_end = next.end;
        last = end;
        end = next.end;
    }
    return last_newline_end orelse if (end < text.len and last > start) last else @max(first.end, end);
}

pub const Cot = enum {
    full,
    melody,
    off,

    pub fn instruction(self: Cot) []const u8 {
        return switch (self) {
            .full => "Generate a chord-annotated ABC transcription, then generate music with codec tokens from the given conditions.",
            .melody => "Generate a melody-only ABC transcription without chord symbols, then generate music with codec tokens from the given conditions.",
            .off => "Generate music with codec tokens from the given conditions.",
        };
    }
};

pub const Branch = enum { C, U, S };
pub const CfgMode = enum {
    none,
    two_stream,
    three_stream,

    pub fn branches(self: CfgMode) []const Branch {
        return switch (self) {
            .none => &.{.C},
            .two_stream => &.{ .C, .U },
            .three_stream => &.{ .C, .U, .S },
        };
    }
};

pub fn activeCfgMode(lyrics: []const u8, cfg_audio: f32, cfg_lyrics: f32) CfgMode {
    if (cfg_audio == 1 and cfg_lyrics == 1) return .none;
    return if (lyrics.len == 0 or cfg_lyrics == cfg_audio) .two_stream else .three_stream;
}

/// Null ABC IDs produce the positive score-planning prefix in full/melody.
/// A non-null empty slice fills the score slot and begins music generation.
pub fn buildPrompt(tokenizer: *const Tokenizer, allocator: Allocator, cot: Cot, branch: Branch, style: []const u8, lyrics: []const u8, abc_ids: ?[]const u32) ![]u32 {
    const positive = if (branch == .U) null else try std.fmt.allocPrint(allocator, "{s}\n[Tags]\n{s}\n[Lyrics]\n{s}\n", .{
        cot.instruction(), style, if (branch == .C) lyrics else "",
    });
    defer if (positive) |text| allocator.free(text);
    const text_ids = try tokenizer.encode(allocator, positive orelse cot.instruction());
    defer allocator.free(text_ids);

    var ids: std.ArrayList(u32) = .empty;
    errdefer ids.deinit(allocator);
    try ids.append(allocator, EOD);
    try ids.appendSlice(allocator, text_ids);
    if (cot == .off and branch == .U) {
        try ids.append(allocator, MUSIC_START);
    } else {
        try ids.append(allocator, ABC_START);
        if (cot == .off or branch == .U or abc_ids != null) {
            if (cot != .off) try ids.appendSlice(allocator, abc_ids orelse &.{});
            try ids.appendSlice(allocator, &.{ ABC_END, MUSIC_START });
        }
    }
    return ids.toOwnedSlice(allocator);
}
