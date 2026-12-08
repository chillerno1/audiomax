//! File-backed tensor views. Header strings and shapes live in the file's arena.
const std = @import("std");
const Allocator = std.mem.Allocator;
const eq = std.mem.eql;

pub const DType = enum { F16, BF16, F32 };
pub const Tensor = struct {
    dtype: DType,
    shape: []const usize,
    bytes: []const u8,

    pub fn value(t: Tensor, i: usize) f32 {
        return switch (t.dtype) {
            .F32 => @bitCast(std.mem.readInt(u32, t.bytes[4 * i ..][0..4], .little)),
            .F16 => @as(f16, @bitCast(std.mem.readInt(u16, t.bytes[2 * i ..][0..2], .little))),
            .BF16 => @bitCast(@as(u32, std.mem.readInt(u16, t.bytes[2 * i ..][0..2], .little)) << 16),
        };
    }
};

pub const Config = struct {
    rank: usize = 0,
    alpha: ?f32 = null,
    adapter_type: []const u8 = "lora",
    base_model: ?[]const u8 = null,
    step: ?usize = null,
    epoch: ?usize = null,
    include: []const []const u8 = &.{},
    exclude: []const []const u8 = &.{},
};
pub const File = struct {
    mapping: []align(std.heap.page_size_min) const u8,
    arena: std.heap.ArenaAllocator,
    tensors: std.StringHashMapUnmanaged(Tensor) = .empty,
    metadata: std.StringHashMapUnmanaged([]const u8) = .empty,
    config: Config = .{},

    pub fn open(allocator: Allocator, path: []const u8) !File {
        if (std.mem.indexOfScalar(u8, path, 0) != null) return error.InvalidPath;
        const z = try allocator.dupeSentinel(u8, path, 0);
        defer allocator.free(z);
        const fd = std.c.open(z, .{ .ACCMODE = .RDONLY, .CLOEXEC = true, .NONBLOCK = true });
        if (fd < 0) return error.OpenFailed;
        defer _ = std.c.close(fd);
        var stat: std.c.Stat = undefined;
        if (std.c.fstat(fd, &stat) != 0 or stat.mode & std.c.S.IFMT != std.c.S.IFREG or stat.size < 10) return error.InvalidSafetensors;
        const len: usize = @intCast(stat.size);
        const raw = std.c.mmap(null, len, .{ .READ = true }, .{ .TYPE = .PRIVATE }, fd, 0);
        if (raw == std.c.MAP_FAILED) return error.MapFailed;
        const ptr: [*]align(std.heap.page_size_min) const u8 = @ptrCast(@alignCast(raw));
        var file: File = .{ .mapping = ptr[0..len], .arena = .init(allocator) };
        errdefer file.deinit();
        try file.parse();
        return file;
    }
    pub fn deinit(f: *File) void {
        f.arena.deinit();
        _ = std.c.munmap(f.mapping.ptr, f.mapping.len);
    }
    const Record = struct { dtype: DType, shape: []const usize, data_offsets: [2]usize };
    fn less(_: void, a: [2]usize, b: [2]usize) bool {
        return a[0] < b[0] or (a[0] == b[0] and a[1] < b[1]);
    }
    fn parse(f: *File) !void {
        const a = f.arena.allocator();
        const n = std.mem.readInt(u64, f.mapping[0..8], .little);
        if (n == 0 or n > 100_000_000 or n > f.mapping.len - 8 or f.mapping[8] != '{') return error.InvalidSafetensors;
        const data = f.mapping[8 + n ..];
        const root = try std.json.parseFromSliceLeaky(std.json.Value, a, f.mapping[8 .. 8 + n], .{});
        if (root != .object) return error.InvalidSafetensors;
        var ranges: std.ArrayList([2]usize) = .empty;
        var it = root.object.iterator();
        while (it.next()) |p| {
            if (eq(u8, p.key_ptr.*, "__metadata__")) {
                // MLX encodes absent metadata as null.
                if (p.value_ptr.* == .null) continue;
                if (p.value_ptr.* != .object) return error.InvalidSafetensors;
                var meta = p.value_ptr.object.iterator();
                while (meta.next()) |m| {
                    if (m.value_ptr.* != .string) return error.InvalidSafetensors;
                    try f.metadata.put(a, m.key_ptr.*, m.value_ptr.string);
                }
                continue;
            }
            if (p.value_ptr.* != .object) return error.InvalidSafetensors;
            const dtype = p.value_ptr.object.get("dtype") orelse return error.InvalidSafetensors;
            if (dtype != .string or std.meta.stringToEnum(DType, dtype.string) == null) return error.UnsupportedDtype;
            inline for (.{ "shape", "data_offsets" }) |field| {
                const dims = p.value_ptr.object.get(field) orelse return error.InvalidSafetensors;
                if (dims != .array) return error.InvalidSafetensors;
                for (dims.array.items) |v| if (v != .integer or v.integer < 0) return error.InvalidSafetensors;
            }
            const r = try std.json.parseFromValueLeaky(Record, a, p.value_ptr.*, .{});
            const width: usize = if (r.dtype == .F32) 4 else 2;
            var size = width;
            for (r.shape) |dim| size = try std.math.mul(usize, size, dim);
            const start, const end = r.data_offsets;
            if (start > end or end > data.len or end - start != size or start % width != 0) return error.InvalidSafetensors;
            try f.tensors.put(a, p.key_ptr.*, .{ .shape = r.shape, .dtype = r.dtype, .bytes = data[start..end] });
            try ranges.append(a, r.data_offsets);
        }
        std.mem.sort([2]usize, ranges.items, {}, less);
        var end: usize = 0;
        for (ranges.items) |r| {
            if (r[0] != end) return error.InvalidSafetensors;
            end = r[1];
        }
        if (end != data.len) return error.InvalidSafetensors;
        if (f.metadata.get("lora_config")) |s| f.config = try std.json.parseFromSliceLeaky(Config, a, s, .{ .ignore_unknown_fields = true });
        if (f.config.rank == 0) {
            var tensors = f.tensors.iterator();
            while (tensors.next()) |p| if (std.mem.endsWith(u8, p.key_ptr.*, ".parametrizations.weight.0.lora_A") and p.value_ptr.shape.len == 2) {
                f.config.rank = p.value_ptr.shape[0];
                break;
            };
        }
        if (f.config.alpha == null) f.config.alpha = @floatFromInt(f.config.rank);
        if (eq(u8, f.config.adapter_type, "dora")) f.config.adapter_type = "dora-rows";
    }
};
