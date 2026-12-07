//! SentencePiece BPE for the identity-normalized, byte-fallback T5Gemma model.
const std = @import("std");
const Allocator = std.mem.Allocator;
const space = "▁";

const Field = struct {
    number: u32,
    wire: u3,
};

const Proto = struct {
    bytes: []const u8,

    fn take(self: *Proto, len: usize) error{InvalidModelProto}![]const u8 {
        if (len > self.bytes.len) return error.InvalidModelProto;
        const bytes = self.bytes[0..len];
        self.bytes = self.bytes[len..];
        return bytes;
    }

    fn varint(self: *Proto) error{InvalidModelProto}!u64 {
        var value: u64 = 0;
        for (0..10) |i| {
            const byte = (try self.take(1))[0];
            if (i == 9 and byte > 1) return error.InvalidModelProto;
            value |= @as(u64, byte & 127) << @as(u6, @intCast(i * 7));
            if (byte < 128) return value;
        }
        return error.InvalidModelProto;
    }

    fn next(self: *Proto) !?Field {
        if (self.bytes.len == 0) return null;
        const key = try self.varint();
        if (key < 8 or key > std.math.maxInt(u32)) return error.InvalidModelProto;
        return .{ .number = @intCast(key >> 3), .wire = @truncate(key) };
    }

    fn integer(self: *Proto, field: Field) !u64 {
        if (field.wire != 0) return error.InvalidModelProto;
        return self.varint();
    }

    fn string(self: *Proto, field: Field) ![]const u8 {
        if (field.wire != 2) return error.InvalidModelProto;
        return self.take(try self.varint());
    }

    fn score(self: *Proto, field: Field) !f32 {
        if (field.wire != 5) return error.InvalidModelProto;
        return @bitCast(std.mem.readInt(u32, (try self.take(4))[0..4], .little));
    }

    fn skip(self: *Proto, field: Field) !void {
        switch (field.wire) {
            0 => _ = try self.varint(),
            1 => _ = try self.take(8),
            2 => _ = try self.string(field),
            5 => _ = try self.take(4),
            else => return error.InvalidModelProto,
        }
    }
};

const Kind = enum(u8) { normal = 1, unknown, control, user_defined, unused, byte };
const Piece = struct {
    id: i32,
    score: f32 = 0,
    kind: Kind = .normal,
};

const Trainer = struct {
    model_type: u64 = 1,
    vocab_size: u64 = 8000,
    byte_fallback: bool = false,
    unk: u64 = 0,
    bos: u64 = 1,
    eos: u64 = 2,
    pad: u64 = std.math.maxInt(u64),

    fn parse(bytes: []const u8) !Trainer {
        var result: Trainer = .{};
        var proto: Proto = .{ .bytes = bytes };
        while (try proto.next()) |field| switch (field.number) {
            3 => result.model_type = try proto.integer(field),
            4 => result.vocab_size = try proto.integer(field),
            35 => result.byte_fallback = try proto.integer(field) != 0,
            40 => result.unk = try proto.integer(field),
            41 => result.bos = try proto.integer(field),
            42 => result.eos = try proto.integer(field),
            43 => result.pad = try proto.integer(field),
            else => try proto.skip(field),
        };
        if (result.model_type != 2 or !result.byte_fallback or result.pad != 0 or
            result.eos != 1 or result.bos != 2 or result.unk != 3)
            return error.UnsupportedTokenizer;
        return result;
    }
};

fn validateNormalizer(bytes: []const u8) !void {
    var proto: Proto = .{ .bytes = bytes };
    var name: []const u8 = "";
    var rules: []const u8 = "";
    var dummy_prefix = true;
    var trim_spaces = true;
    var escape_spaces = true;
    while (try proto.next()) |field| switch (field.number) {
        1 => name = try proto.string(field),
        2 => rules = try proto.string(field),
        3 => dummy_prefix = try proto.integer(field) != 0,
        4 => trim_spaces = try proto.integer(field) != 0,
        5 => escape_spaces = try proto.integer(field) != 0,
        else => try proto.skip(field),
    };
    if (!std.mem.eql(u8, name, "identity") or rules.len != 0 or dummy_prefix or trim_spaces or !escape_spaces)
        return error.UnsupportedTokenizer;
}

const none = std.math.maxInt(usize);
const Symbol = struct {
    start: usize,
    end: usize,
    prev: usize,
    next: usize,
    frozen: bool,
};

const Merge = struct {
    left: usize,
    right: usize,
    end: usize,
    score: f32,

    fn compare(_: void, a: Merge, b: Merge) std.math.Order {
        if (a.score != b.score) return std.math.order(b.score, a.score);
        return std.math.order(a.left, b.left);
    }
};

pub const Scratch = struct {
    normalized: std.ArrayList(u8) = .empty,
    symbols: std.ArrayList(Symbol) = .empty,
    agenda: std.PriorityQueue(Merge, void, Merge.compare) = .empty,
    // SentencePiece permits UNUSED pieces as intermediate merges and saves the
    // latest candidate split for each such piece for final resegmentation.
    splits: std.StringHashMapUnmanaged(usize) = .empty,

    pub fn deinit(self: *Scratch, allocator: Allocator) void {
        self.normalized.deinit(allocator);
        self.symbols.deinit(allocator);
        self.agenda.deinit(allocator);
        self.splits.deinit(allocator);
        self.* = .{};
    }

    pub fn reserve(self: *Scratch, allocator: Allocator, input_bytes: usize) !void {
        try self.normalized.ensureTotalCapacity(allocator, try std.math.mul(usize, input_bytes, 3));
        try self.symbols.ensureTotalCapacity(allocator, input_bytes);
        try self.agenda.ensureTotalCapacity(allocator, try std.math.mul(usize, input_bytes, 3));
    }
};

pub const Tokenizer = struct {
    allocator: Allocator,
    vocab_size: usize = 0,
    pieces: std.StringHashMapUnmanaged(Piece) = .empty,
    users: std.ArrayList([]const u8) = .empty,
    byte_ids: [256]i32 = @splat(-1),

    /// Piece strings borrow model_proto, which must outlive this tokenizer.
    pub fn init(allocator: Allocator, model_proto: []const u8) !Tokenizer {
        var self: Tokenizer = .{ .allocator = allocator };
        errdefer self.deinit();

        var proto: Proto = .{ .bytes = model_proto };
        var trainer: ?Trainer = null;
        var normalizer = false;
        while (try proto.next()) |field| switch (field.number) {
            1 => try self.addPiece(try proto.string(field)),
            2 => trainer = try Trainer.parse(try proto.string(field)),
            3 => {
                try validateNormalizer(try proto.string(field));
                normalizer = true;
            },
            else => try proto.skip(field),
        };
        if (!normalizer or trainer == null or trainer.?.vocab_size != self.vocab_size or self.vocab_size < 4)
            return error.InvalidTokenizer;
        for (self.byte_ids) |id| if (id < 0) return error.InvalidTokenizer;
        return self;
    }

    pub fn deinit(self: *Tokenizer) void {
        self.pieces.deinit(self.allocator);
        self.users.deinit(self.allocator);
        self.* = undefined;
    }

    fn addPiece(self: *Tokenizer, bytes: []const u8) !void {
        var piece: Piece = .{ .id = std.math.cast(i32, self.vocab_size) orelse return error.InvalidTokenizer };
        var name: []const u8 = "";
        var proto: Proto = .{ .bytes = bytes };
        while (try proto.next()) |field| switch (field.number) {
            1 => name = try proto.string(field),
            2 => piece.score = try proto.score(field),
            3 => {
                const kind = try proto.integer(field);
                if (kind < 1 or kind > 6) return error.InvalidTokenizer;
                piece.kind = @fromBackingInt(@intCast(kind));
            },
            else => try proto.skip(field),
        };
        if (name.len == 0 or !std.unicode.utf8ValidateSlice(name) or !std.math.isFinite(piece.score))
            return error.InvalidTokenizer;
        self.vocab_size += 1;
        if (piece.id < 3 and piece.kind != .control or (piece.id == 3) != (piece.kind == .unknown))
            return error.InvalidTokenizer;
        switch (piece.kind) {
            .normal, .unused, .user_defined => {
                const entry = try self.pieces.getOrPut(self.allocator, name);
                if (entry.found_existing) return error.InvalidTokenizer;
                entry.value_ptr.* = piece;
                if (piece.kind == .user_defined) try self.users.append(self.allocator, name);
            },
            .byte => {
                if (name.len != 6 or !std.mem.startsWith(u8, name, "<0x") or name[5] != '>')
                    return error.InvalidTokenizer;
                var byte: [1]u8 = undefined;
                _ = std.fmt.hexToBytes(&byte, name[3..5]) catch return error.InvalidTokenizer;
                if (self.byte_ids[byte[0]] >= 0) return error.InvalidTokenizer;
                self.byte_ids[byte[0]] = piece.id;
            },
            .control, .unknown => {},
        }
    }

    fn enqueue(self: Tokenizer, work: *Scratch, left: usize, right: usize) !void {
        if (left == none or right == none) return;
        const l = work.symbols.items[left];
        const r = work.symbols.items[right];
        if (l.frozen or r.frozen) return;
        const text = work.normalized.items[l.start..r.end];
        const piece = self.pieces.get(text) orelse return;
        try work.agenda.push(self.allocator, .{ .left = left, .right = right, .end = r.end, .score = piece.score });
        if (piece.kind == .unused) try work.splits.put(self.allocator, text, l.end - l.start);
    }

    fn emit(self: Tokenizer, work: *const Scratch, text: []const u8, out: []i32, depth: usize) usize {
        if (out.len == 0) return 0;
        if (self.pieces.get(text)) |piece| {
            if (piece.kind != .unused or depth > 100) {
                out[0] = piece.id;
                return 1;
            }
            if (work.splits.get(text)) |split| {
                const left = self.emit(work, text[0..split], out, depth + 1);
                return left + self.emit(work, text[split..], out[left..], depth + 1);
            }
        }
        const len = @min(text.len, out.len);
        for (out[0..len], text[0..len]) |*id, byte| id.* = self.byte_ids[byte];
        return len;
    }

    fn utf8Len(text: []const u8) ?usize {
        const len = std.unicode.utf8ByteSequenceLength(text[0]) catch return null;
        if (text.len < len) return null;
        _ = std.unicode.utf8Decode(text[0..len]) catch return null;
        return len;
    }

    fn encodeRow(self: Tokenizer, work: *Scratch, prompt: []const u8, out: []i32) !usize {
        if (prompt.len == 0 or out.len == 0) return 0;
        work.normalized.clearRetainingCapacity();
        work.symbols.clearRetainingCapacity();
        work.agenda.items.len = 0;
        work.splits.clearRetainingCapacity();
        try work.reserve(self.allocator, prompt.len);

        var rest = prompt;
        while (rest.len != 0) {
            if (rest[0] == ' ') {
                work.normalized.appendSliceAssumeCapacity(space);
                rest = rest[1..];
            } else if (utf8Len(rest)) |len| {
                work.normalized.appendSliceAssumeCapacity(rest[0..len]);
                rest = rest[len..];
            } else {
                work.normalized.appendSliceAssumeCapacity("�");
                rest = rest[1..];
            }
        }

        rest = work.normalized.items;
        while (rest.len != 0) {
            var user_len: usize = 0;
            for (self.users.items) |piece| {
                if (piece.len > user_len and std.mem.startsWith(u8, rest, piece)) user_len = piece.len;
            }
            const len = if (user_len > 0) user_len else utf8Len(rest).?;
            const start = work.normalized.items.len - rest.len;
            const index = work.symbols.items.len;
            rest = rest[len..];
            work.symbols.appendAssumeCapacity(.{
                .start = start,
                .end = start + len,
                .prev = if (index > 0) index - 1 else none,
                .next = if (rest.len > 0) index + 1 else none,
                .frozen = user_len > 0,
            });
        }

        for (1..work.symbols.items.len) |right| try self.enqueue(work, right - 1, right);
        while (work.agenda.pop()) |merge| {
            const left = &work.symbols.items[merge.left];
            const right = &work.symbols.items[merge.right];
            if (left.next != merge.right or right.end != merge.end) continue;
            left.end = right.end;
            left.next = right.next;
            right.next = none;
            if (left.next != none) work.symbols.items[left.next].prev = merge.left;
            try self.enqueue(work, left.prev, merge.left);
            try self.enqueue(work, merge.left, left.next);
        }

        var filled: usize = 0;
        var index: usize = 0;
        while (index != none and filled < out.len) {
            const symbol = work.symbols.items[index];
            filled += self.emit(work, work.normalized.items[symbol.start..symbol.end], out[filled..], 0);
            index = symbol.next;
        }
        return filled;
    }

    /// Writes row-major [prompts.len, max_len] IDs and mask using reusable scratch.
    pub fn tokenize(self: Tokenizer, work: *Scratch, prompts: []const []const u8, max_len: usize, ids: []i32, mask: []i32) !void {
        const len = try std.math.mul(usize, prompts.len, max_len);
        if (ids.len != len or mask.len != len) return error.InvalidTokenShape;
        for (prompts, 0..) |prompt, row| {
            const row_ids = ids[row * max_len ..][0..max_len];
            const row_mask = mask[row * max_len ..][0..max_len];
            const written = try self.encodeRow(work, prompt, row_ids);
            @memset(row_ids[written..], 0);
            @memset(row_mask[0..written], 1);
            @memset(row_mask[written..], 0);
        }
    }
};
