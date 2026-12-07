//! Validate generated ABC using the pinned Ruach score guard rules.
const std = @import("std");
const ascii = std.ascii;
const mem = std.mem;

pub const Faults = packed struct {
    missing_key: bool = false,
    malformed_key: bool = false,
    missing_meter: bool = false,
    malformed_meter: bool = false,
    missing_note_length: bool = false,
    malformed_note_length: bool = false,
    malformed_tempo: bool = false,
    repeated_colons: bool = false,
    swallowed_notes: bool = false,
};

pub const Report = struct {
    faults: Faults,
    missing_key_warning: bool,
    no_note_warning: bool,

    pub fn accepted(self: Report) bool {
        return @as(u9, @bitCast(self.faults)) == 0;
    }
};

const Header = struct {
    meter: ?[]const u8 = null,
    length: ?[]const u8 = null,
    tempo: ?[]const u8 = null,
    key: ?[]const u8 = null,
};

fn parseHeader(abc: []const u8) Header {
    var header: Header = .{};
    var lines = mem.splitScalar(u8, abc, '\n');
    for (0..40) |_| {
        const line = mem.trimEnd(u8, lines.next() orelse break, "\r \t");
        if (line.len < 2 or line[1] != ':') continue;
        const value = mem.trimStart(u8, line[2..], " ");
        switch (line[0]) {
            'M' => if (header.meter == null) {
                header.meter = value;
            },
            'L' => if (header.length == null) {
                header.length = value;
            },
            'Q' => if (header.tempo == null) {
                header.tempo = value;
            },
            'K' => {
                header.key = value;
                break;
            },
            else => {},
        }
    }
    return header;
}

fn digits(s: []const u8, min: usize, max: usize) bool {
    if (s.len < min or s.len > max) return false;
    for (s) |c| if (!ascii.isDigit(c)) return false;
    return true;
}

fn fraction(s: []const u8) bool {
    const slash = mem.indexOfScalar(u8, s, '/') orelse return false;
    return digits(s[0..slash], 1, 2) and digits(s[slash + 1 ..], 1, 2);
}

fn keyValid(s: []const u8) bool {
    if (s.len == 0 or ascii.toLower(s[0]) < 'a' or ascii.toLower(s[0]) > 'g') return false;
    var suffix = s[1..];
    if (suffix.len != 0 and (suffix[0] == '#' or ascii.toLower(suffix[0]) == 'b')) suffix = suffix[1..];
    for ([_][]const u8{ "", "m", "min", "maj", "dor", "phr", "lyd", "mix", "aeo", "loc", "ion" }) |mode|
        if (ascii.eqlIgnoreCase(suffix, mode)) return true;
    return false;
}

fn tempoValid(s: []const u8) bool {
    const equal = mem.indexOfScalar(u8, s, '=') orelse return digits(s, 2, 3);
    return fraction(s[0..equal]) and digits(s[equal + 1 ..], 2, 3);
}

fn fieldLine(s: []const u8) bool {
    return s.len >= 2 and ascii.isAlphabetic(s[0]) and s[1] == ':';
}

fn quoteContainsNotes(s: []const u8) bool {
    if (mem.indexOfScalar(u8, s, '|') != null) return true;
    var notes: usize = 0;
    for (s, 0..) |c, i| {
        if (mem.indexOfScalar(u8, "acdefg", c) == null or (i > 0 and ascii.isAlphabetic(s[i - 1]))) continue;
        var next = i + 1;
        while (next < s.len and (s[next] == '\'' or s[next] == ',')) next += 1;
        if (next < s.len and ascii.isDigit(s[next])) {
            notes += 1;
            if (notes >= 2) return true;
        }
    }
    return false;
}

fn swallowedNotes(abc: []const u8) bool {
    var lines = mem.splitScalar(u8, abc, '\n');
    while (lines.next()) |raw| {
        var line = mem.trimStart(u8, raw, " \t");
        if (line.len == 0 or line[0] == '%' or fieldLine(line)) continue;
        while (mem.indexOfScalar(u8, line, '"')) |open| {
            line = line[open + 1 ..];
            const close = mem.indexOfScalar(u8, line, '"') orelse line.len;
            if (quoteContainsNotes(line[0..close])) return true;
            if (close == line.len) break;
            line = line[close + 1 ..];
        }
    }
    return false;
}

fn hasPlayedNote(abc: []const u8) bool {
    var lines = mem.splitScalar(u8, abc, '\n');
    while (lines.next()) |raw| {
        const line = mem.trim(u8, raw, " \t\r\x0b\x0c");
        if (mem.indexOfScalar(u8, line, '|') == null or line[0] == '%' or mem.startsWith(u8, line, "V:")) continue;
        var bars = mem.splitScalar(u8, line, '|');
        while (bars.next()) |bar| {
            var i: usize = 0;
            while (i < bar.len) : (i += 1) {
                const c = bar[i];
                const closing: ?u8 = switch (c) {
                    '"', '!', '+' => c,
                    '[' => if (fieldLine(bar[i + 1 ..])) ']' else null,
                    else => null,
                };
                if (closing) |end| {
                    i = mem.indexOfScalarPos(u8, bar, i + 1, end) orelse break;
                } else if (mem.indexOfScalar(u8, "ABCDEFGabcdefg", c) != null) {
                    return true;
                }
            }
        }
    }
    return false;
}

pub fn inspect(abc: []const u8) Report {
    const header = parseHeader(abc);
    const faults: Faults = .{
        .missing_key = header.key == null,
        .malformed_key = if (header.key) |key| !keyValid(key) else false,
        .missing_meter = header.meter == null,
        .malformed_meter = if (header.meter) |meter| !(fraction(meter) or mem.eql(u8, meter, "C") or mem.eql(u8, meter, "C|")) else false,
        .missing_note_length = header.length == null,
        .malformed_note_length = if (header.length) |len| !(mem.startsWith(u8, len, "1/") and digits(len[2..], 1, 3)) else false,
        .malformed_tempo = if (header.tempo) |tempo| !tempoValid(tempo) else false,
        .repeated_colons = mem.indexOf(u8, abc, ":::") != null,
        .swallowed_notes = swallowedNotes(abc),
    };
    var other_faults = faults;
    other_faults.missing_key = false;
    const accepted = @as(u9, @bitCast(other_faults)) == 0;
    return .{
        .faults = if (accepted) .{} else faults,
        .missing_key_warning = accepted and faults.missing_key,
        .no_note_warning = accepted and !hasPlayedNote(abc),
    };
}
