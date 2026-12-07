//! Unicode 15.1 NFC and character classes used by the frozen Qwen pre-tokenizer.
const std = @import("std");
const tables = @import("qwen_unicode_data.zig");
const Allocator = std.mem.Allocator;

const s_base = 0xac00;
const l_base = 0x1100;
const v_base = 0x1161;
const t_base = 0x11a7;
const l_count = 19;
const v_count = 21;
const t_count = 28;
const n_count = v_count * t_count;
const s_count = l_count * n_count;

fn findRange(comptime N: usize, table: []const [N]u21, cp: u21) ?[N]u21 {
    var lo: usize = 0;
    var hi = table.len;
    while (lo < hi) {
        const mid = lo + (hi - lo) / 2;
        const row = table[mid];
        if (cp < row[0]) {
            hi = mid;
        } else if (cp > row[1]) {
            lo = mid + 1;
        } else return row;
    }
    return null;
}

pub fn isLetter(cp: u21) bool {
    return findRange(2, &tables.letters, cp) != null;
}

pub fn isNumber(cp: u21) bool {
    return findRange(2, &tables.numbers, cp) != null;
}

pub fn isSpace(cp: u21) bool {
    return switch (cp) {
        0x09...0x0d, 0x20, 0x85, 0xa0, 0x1680, 0x2000...0x200a, 0x2028, 0x2029, 0x202f, 0x205f, 0x3000 => true,
        else => false,
    };
}

pub fn isNewline(cp: u21) bool {
    return cp == '\r' or cp == '\n';
}

fn combiningClass(cp: u21) u21 {
    const row = findRange(3, &tables.combining_classes, cp) orelse return 0;
    return row[2];
}

fn decompose(allocator: Allocator, out: *std.ArrayList(u21), cp: u21) Allocator.Error!void {
    if (cp >= s_base and cp < s_base + s_count) {
        const index = cp - s_base;
        try out.append(allocator, l_base + index / n_count);
        try out.append(allocator, v_base + index % n_count / t_count);
        if (index % t_count != 0) try out.append(allocator, t_base + index % t_count);
        return;
    }
    var lo: usize = 0;
    var hi = tables.decompositions.len;
    while (lo < hi) {
        const mid = lo + (hi - lo) / 2;
        const row = tables.decompositions[mid];
        if (cp < row[0]) {
            hi = mid;
        } else if (cp > row[0]) {
            lo = mid + 1;
        } else {
            try decompose(allocator, out, row[1]);
            if (row[2] != 0) try decompose(allocator, out, row[2]);
            return;
        }
    }
    try out.append(allocator, cp);
}

fn compose(a: u21, b: u21) ?u21 {
    if (a >= l_base and a < l_base + l_count and b >= v_base and b < v_base + v_count)
        return s_base + ((a - l_base) * v_count + b - v_base) * t_count;
    if (a >= s_base and a < s_base + s_count and (a - s_base) % t_count == 0 and
        b > t_base and b < t_base + t_count) return a + b - t_base;
    var lo: usize = 0;
    var hi = tables.compositions.len;
    while (lo < hi) {
        const mid = lo + (hi - lo) / 2;
        const row = tables.compositions[mid];
        if (a < row[0] or (a == row[0] and b < row[1])) {
            hi = mid;
        } else if (a > row[0] or (a == row[0] and b > row[1])) {
            lo = mid + 1;
        } else return row[2];
    }
    return null;
}

pub fn normalize(allocator: Allocator, text: []const u8) ![]u8 {
    const view = try std.unicode.Utf8View.init(text);
    var decomposed: std.ArrayList(u21) = .empty;
    defer decomposed.deinit(allocator);
    var it = view.iterator();
    while (it.nextCodepoint()) |cp| try decompose(allocator, &decomposed, cp);

    const seq = decomposed.items;
    for (seq, 0..) |cp, i| {
        const cc = combiningClass(cp);
        if (cc == 0) continue;
        var j = i;
        while (j > 0 and combiningClass(seq[j - 1]) > cc) : (j -= 1) seq[j] = seq[j - 1];
        seq[j] = cp;
    }

    // Compact in place. A mark of equal or higher class blocks composition.
    var count: usize = 0;
    var starter: ?usize = null;
    var last_class: u21 = 0;
    for (seq) |cp| {
        const cc = combiningClass(cp);
        if (starter) |index| {
            if (last_class == 0 or last_class < cc) {
                if (compose(seq[index], cp)) |combined| {
                    seq[index] = combined;
                    continue;
                }
            }
        }
        if (cc == 0) starter = count;
        last_class = cc;
        seq[count] = cp;
        count += 1;
    }

    var result: std.ArrayList(u8) = .empty;
    errdefer result.deinit(allocator);
    try result.ensureTotalCapacity(allocator, text.len);
    for (seq[0..count]) |cp| {
        var bytes: [4]u8 = undefined;
        const len = try std.unicode.utf8Encode(cp, &bytes);
        try result.appendSlice(allocator, bytes[0..len]);
    }
    return result.toOwnedSlice(allocator);
}
