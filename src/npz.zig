//! Read-only STORED NPZ archives. Entry names and data borrow the file mapping.
//! ZIP sizes and bounds are validated without a full scan of payload CRCs.
const std = @import("std");
const metal = @import("metal.zig");
const Allocator = std.mem.Allocator;

pub const DType = enum {
    f16,
    f32,
    i32,
    u8,

    fn byteSize(self: DType) usize {
        return switch (self) {
            .f16 => 2,
            .f32, .i32 => 4,
            .u8 => 1,
        };
    }
};

pub const Entry = struct {
    bytes: []const u8,
    dtype: DType,
    ndim: u8,
    shape: [4]usize,

    pub fn dimensions(self: *const Entry) []const usize {
        return self.shape[0..self.ndim];
    }
};

pub const TensorView = struct {
    offset: usize,
    byte_len: usize,
    dtype: DType,
    ndim: u8,
    shape: [4]usize,
};

pub const MetalArena = struct {
    buffer: metal.MetalBuf,
    tensors: std.StringHashMapUnmanaged(TensorView),
    byte_len: usize,
    allocator: Allocator,

    pub fn deinit(self: *MetalArena) void {
        self.tensors.deinit(self.allocator);
        self.buffer.deinit();
        self.* = undefined;
    }

    pub fn get(self: *const MetalArena, name: []const u8) ?TensorView {
        return self.tensors.get(name);
    }

    pub fn getSlice(self: *MetalArena, name: []const u8) ?metal.BufferSlice {
        const view = self.get(name) orelse return null;
        return .{ .buf = &self.buffer, .offset = view.offset, .byte_len = view.byte_len };
    }
};

pub const NpzFile = struct {
    mapping: []align(std.heap.page_size_min) const u8,
    entries: std.StringHashMapUnmanaged(Entry),
    allocator: Allocator,

    pub fn open(allocator: Allocator, path: []const u8) !NpzFile {
        if (std.mem.indexOfScalar(u8, path, 0) != null) return error.InvalidPath;
        const path_z = try allocator.dupeSentinel(u8, path, 0);
        defer allocator.free(path_z);
        const fd = std.c.open(path_z, .{ .ACCMODE = .RDONLY, .CLOEXEC = true });
        if (fd < 0) return error.OpenFailed;
        defer _ = std.c.close(fd);
        var stat: std.c.Stat = undefined;
        if (std.c.fstat(fd, &stat) != 0) return error.StatFailed;
        if (stat.mode & std.c.S.IFMT != std.c.S.IFREG or stat.size < 22) return error.InvalidZip;
        const len = std.math.cast(usize, stat.size) orelse return error.InvalidZip;
        const ptr = std.c.mmap(null, len, .{ .READ = true }, .{ .TYPE = .PRIVATE }, fd, 0);
        if (ptr == std.c.MAP_FAILED) return error.MapFailed;
        const bytes: [*]align(std.heap.page_size_min) const u8 = @ptrCast(@alignCast(ptr));
        const mapping = bytes[0..len];
        errdefer _ = std.c.munmap(mapping.ptr, mapping.len);
        return .{
            .mapping = mapping,
            .entries = try parseZip(allocator, mapping),
            .allocator = allocator,
        };
    }

    pub fn deinit(self: *NpzFile) void {
        self.entries.deinit(self.allocator);
        _ = std.c.munmap(self.mapping.ptr, self.mapping.len);
        self.* = undefined;
    }

    pub fn count(self: *const NpzFile) usize {
        return self.entries.count();
    }

    pub fn getEntry(self: *const NpzFile, name: []const u8) ?Entry {
        return self.entries.get(name);
    }

    /// The arena's keys borrow this file's mapping. Destroy the arena before closing the file.
    /// Byte arrays stay accessible through getEntry, including META and TOKENIZER_MODEL.
    pub fn loadToMetalArena(self: *const NpzFile, allocator: Allocator, ctx: metal.MetalCtx) !MetalArena {
        var tensors: std.StringHashMapUnmanaged(TensorView) = .empty;
        errdefer tensors.deinit(allocator);
        try tensors.ensureTotalCapacity(allocator, self.entries.count());
        var len: usize = 0;
        var iter = self.entries.iterator();
        while (iter.next()) |pair| {
            const entry = pair.value_ptr.*;
            if (entry.dtype == .u8) continue;
            const offset = (try std.math.add(usize, len, 63)) & ~@as(usize, 63);
            len = try std.math.add(usize, offset, entry.bytes.len);
            tensors.putAssumeCapacityNoClobber(pair.key_ptr.*, .{
                .offset = offset,
                .byte_len = entry.bytes.len,
                .dtype = entry.dtype,
                .ndim = entry.ndim,
                .shape = entry.shape,
            });
        }

        const buffer = try ctx.allocShared(@max(len, 64));
        const dst = buffer.bytes();
        iter = self.entries.iterator();
        while (iter.next()) |pair| {
            const view = tensors.get(pair.key_ptr.*) orelse continue;
            @memcpy(dst[view.offset..][0..view.byte_len], pair.value_ptr.bytes);
        }
        return .{ .buffer = buffer, .tensors = tensors, .byte_len = len, .allocator = allocator };
    }
};

fn int(comptime T: type, bytes: []const u8, offset: usize) T {
    return std.mem.readInt(T, bytes[offset..][0..@sizeOf(T)], .little);
}

fn region(bytes: []const u8, offset: u64, len: u64) error{InvalidZip}![]const u8 {
    if (offset > bytes.len or len > bytes.len - offset) return error.InvalidZip;
    return bytes[@intCast(offset)..][0..@intCast(len)];
}

const Directory = struct {
    offset: u64,
    len: u64,
    count: u64,
};

fn findDirectory(bytes: []const u8) !Directory {
    if (bytes.len < 22) return error.InvalidZip;
    const end = bytes.len - 22;
    var eocd = end;
    while (int(u32, bytes, eocd) != 0x06054b50 or int(u16, bytes, eocd + 20) != end - eocd) {
        if (eocd == 0 or end - eocd == std.math.maxInt(u16)) return error.InvalidZip;
        eocd -= 1;
    }
    const end_record = bytes[eocd..][0..22];
    if (int(u16, end_record, 4) != 0 or int(u16, end_record, 6) != 0 or
        int(u16, end_record, 8) != int(u16, end_record, 10)) return error.MultiDiskZip;

    var dir: Directory = .{
        .offset = int(u32, end_record, 16),
        .len = int(u32, end_record, 12),
        .count = int(u16, end_record, 10),
    };
    var boundary: u64 = eocd;
    if (eocd >= 20 and int(u32, bytes, eocd - 20) == 0x07064b50) {
        const locator = bytes[eocd - 20 .. eocd];
        if (int(u32, locator, 4) != 0 or int(u32, locator, 16) != 1) return error.MultiDiskZip;
        boundary = int(u64, locator, 8);
        const record = try region(bytes[0 .. eocd - 20], boundary, 56);
        if (int(u32, record, 0) != 0x06064b50 or int(u64, record, 4) != eocd - 20 - boundary - 12)
            return error.InvalidZip;
        if (int(u32, record, 16) != 0 or int(u32, record, 20) != 0 or
            int(u64, record, 24) != int(u64, record, 32)) return error.MultiDiskZip;
        dir = .{
            .offset = int(u64, record, 48),
            .len = int(u64, record, 40),
            .count = int(u64, record, 32),
        };
    }
    if (dir.offset > boundary or dir.len != boundary - dir.offset or dir.count > dir.len / 46)
        return error.InvalidZip;
    return dir;
}

const Locations = struct {
    raw_size: u64,
    stored_size: u64,
    offset: u64 = 0,
    disk: u32 = 0,

    fn resolveZip64(self: *Locations, extra: []const u8) !void {
        const sentinel = std.math.maxInt(u32);
        if (self.raw_size != sentinel and self.stored_size != sentinel and
            self.offset != sentinel and self.disk != std.math.maxInt(u16)) return;
        var fields = extra;
        while (fields.len >= 4) {
            const len = int(u16, fields, 2);
            const value = try region(fields, 4, len);
            if (int(u16, fields, 0) == 1) {
                var reader = Zip64Reader{ .bytes = value };
                if (self.raw_size == sentinel) self.raw_size = try reader.read(u64);
                if (self.stored_size == sentinel) self.stored_size = try reader.read(u64);
                if (self.offset == sentinel) self.offset = try reader.read(u64);
                if (self.disk == std.math.maxInt(u16)) self.disk = try reader.read(u32);
                return;
            }
            fields = fields[4 + @as(usize, len) ..];
        }
        return error.InvalidZip;
    }
};

const Zip64Reader = struct {
    bytes: []const u8,

    fn read(self: *Zip64Reader, comptime T: type) !T {
        if (self.bytes.len < @sizeOf(T)) return error.InvalidZip;
        const value = int(T, self.bytes, 0);
        self.bytes = self.bytes[@sizeOf(T)..];
        return value;
    }
};

fn parseZip(allocator: Allocator, bytes: []const u8) !std.StringHashMapUnmanaged(Entry) {
    const dir = try findDirectory(bytes);
    var central = try region(bytes, dir.offset, dir.len);
    const locals = bytes[0..@intCast(dir.offset)];
    var entries: std.StringHashMapUnmanaged(Entry) = .empty;
    errdefer entries.deinit(allocator);
    try entries.ensureTotalCapacity(allocator, std.math.cast(u32, dir.count) orelse return error.InvalidZip);
    for (0..@as(usize, @intCast(dir.count))) |_| {
        const header = try region(central, 0, 46);
        if (int(u32, header, 0) != 0x02014b50) return error.InvalidZip;
        const flags = int(u16, header, 8);
        // Accept the data-descriptor and UTF-8 flags.
        if (flags & ~@as(u16, 0x0808) != 0 or int(u16, header, 10) != 0) return error.UnsupportedZip;
        const name_len: usize = int(u16, header, 28);
        const extra_len: usize = int(u16, header, 30);
        const comment_len: usize = int(u16, header, 32);
        const name = try region(central, 46, name_len);
        if (name.len <= 4 or !std.mem.endsWith(u8, name, ".npy")) return error.InvalidZip;
        const extra = try region(central, 46 + name_len, extra_len);
        _ = try region(central, 46 + name_len + extra_len, comment_len);
        central = central[46 + name_len + extra_len + comment_len ..];

        var loc: Locations = .{
            .stored_size = int(u32, header, 20),
            .raw_size = int(u32, header, 24),
            .offset = int(u32, header, 42),
            .disk = int(u16, header, 34),
        };
        try loc.resolveZip64(extra);
        if (loc.disk != 0) return error.MultiDiskZip;
        if (loc.raw_size != loc.stored_size) return error.InvalidZip;

        const entry = try parseNpy(try localData(locals, loc, name, flags, int(u32, header, 16)));
        const result = entries.getOrPutAssumeCapacity(name[0 .. name.len - 4]);
        if (result.found_existing) return error.DuplicateEntry;
        result.value_ptr.* = entry;
    }
    if (central.len != 0) return error.InvalidZip;
    return entries;
}

fn localData(locals: []const u8, loc: Locations, name: []const u8, flags: u16, crc: u32) ![]const u8 {
    const header = try region(locals, loc.offset, 30);
    if (int(u32, header, 0) != 0x04034b50 or int(u16, header, 6) != flags or
        int(u16, header, 8) != 0 or int(u16, header, 26) != name.len) return error.InvalidZip;
    const name_offset = loc.offset + 30;
    if (!std.mem.eql(u8, try region(locals, name_offset, name.len), name)) return error.InvalidZip;
    const extra_offset = name_offset + name.len;
    const extra = try region(locals, extra_offset, int(u16, header, 28));
    if (flags & 8 == 0) {
        var sizes: Locations = .{ .stored_size = int(u32, header, 18), .raw_size = int(u32, header, 22) };
        try sizes.resolveZip64(extra);
        if (sizes.raw_size != loc.raw_size or sizes.stored_size != loc.stored_size or
            int(u32, header, 14) != crc) return error.InvalidZip;
    }
    return region(locals, extra_offset + extra.len, loc.stored_size);
}

pub fn parseNpy(bytes: []const u8) !Entry {
    if (bytes.len < 10 or !std.mem.eql(u8, bytes[0..6], "\x93NUMPY")) return error.InvalidNpy;
    if (bytes[7] != 0) return error.UnsupportedNpyVersion;
    const start: usize, const len: usize = switch (bytes[6]) {
        1 => .{ 10, int(u16, bytes, 8) },
        2, 3 => if (bytes.len >= 12) .{ 12, int(u32, bytes, 8) } else return error.InvalidNpy,
        else => return error.UnsupportedNpyVersion,
    };
    if (len == 0 or len > bytes.len - start or bytes[start + len - 1] != '\n') return error.InvalidNpy;
    var h = Header{ .rest = bytes[start..][0..len] };
    if (!h.take("{")) return error.InvalidNpy;
    var dtype: ?DType = null;
    var fortran: ?bool = null;
    var rank: ?u8 = null;
    var shape: [4]usize = @splat(0);
    while (!h.take("}")) {
        const key = try h.string();
        if (!h.take(":")) return error.InvalidNpy;
        if (std.mem.eql(u8, key, "descr") and dtype == null) {
            const descr = try h.string();
            dtype = std.StaticStringMap(DType).initComptime(.{
                .{ "<f2", .f16 }, .{ "<f4", .f32 }, .{ "<i4", .i32 },
                .{ "|u1", .u8 },  .{ "<u1", .u8 },
            }).get(descr) orelse return error.UnsupportedDType;
        } else if (std.mem.eql(u8, key, "fortran_order") and fortran == null) {
            fortran = if (h.take("False")) false else if (h.take("True")) true else return error.InvalidNpy;
        } else if (std.mem.eql(u8, key, "shape") and rank == null) {
            rank = try h.dimensions(&shape);
        } else return error.InvalidNpy;
        if (!h.take(",")) {
            if (!h.take("}")) return error.InvalidNpy;
            break;
        }
    }
    if (std.mem.trim(u8, h.rest, Header.whitespace).len != 0) return error.InvalidNpy;
    if (fortran orelse return error.InvalidNpy) return error.FortranOrder;
    const ndim = rank orelse return error.InvalidNpy;
    const dt = dtype orelse return error.InvalidNpy;
    const dims = shape[0..ndim];
    var byte_len: usize = dt.byteSize();
    if (std.mem.indexOfScalar(usize, dims, 0) != null) {
        byte_len = 0;
    } else {
        for (dims) |d| byte_len = try std.math.mul(usize, byte_len, d);
    }
    const data = bytes[start + len ..];
    if (data.len != byte_len) return error.InvalidNpy;
    return .{ .bytes = data, .dtype = dt, .shape = shape, .ndim = ndim };
}

const Header = struct {
    rest: []const u8,
    const whitespace = " \t\r\n";

    fn trim(self: *Header) void {
        self.rest = std.mem.trimStart(u8, self.rest, whitespace);
    }

    fn take(self: *Header, token: []const u8) bool {
        self.trim();
        if (!std.mem.startsWith(u8, self.rest, token)) return false;
        self.rest = self.rest[token.len..];
        return true;
    }

    fn string(self: *Header) ![]const u8 {
        self.trim();
        if (self.rest.len == 0 or (self.rest[0] != '\'' and self.rest[0] != '"')) return error.InvalidNpy;
        const end = std.mem.indexOfScalarPos(u8, self.rest, 1, self.rest[0]) orelse return error.InvalidNpy;
        const value = self.rest[1..end];
        self.rest = self.rest[end + 1 ..];
        return value;
    }

    fn dimensions(self: *Header, shape: *[4]usize) !u8 {
        if (!self.take("(")) return error.InvalidNpy;
        var rank: u8 = 0;
        while (!self.take(")")) {
            if (rank == shape.len) return error.UnsupportedRank;
            const end = std.mem.indexOfNone(u8, self.rest, "0123456789") orelse return error.InvalidNpy;
            shape[rank] = std.fmt.parseInt(usize, self.rest[0..end], 10) catch return error.InvalidNpy;
            self.rest = self.rest[end..];
            rank += 1;
            if (!self.take(",")) {
                if (rank < 2 or !self.take(")")) return error.InvalidNpy;
                break;
            }
        }
        return rank;
    }
};
