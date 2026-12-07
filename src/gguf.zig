//! Read-only GGUF v3. Descriptors and metadata borrow the file mapping.
const std = @import("std");
const metal = @import("metal.zig");
const Allocator = std.mem.Allocator;

pub const DType = enum(u32) {
    f32 = 0,
    bf16 = 30,

    pub fn byteSize(self: DType) usize {
        return switch (self) {
            .f32 => 4,
            .bf16 => 2,
        };
    }
};

pub const Kind = enum(u32) { uint8, int8, uint16, int16, uint32, int32, float32, bool, string, array, uint64, int64, float64 };

pub const Value = union(Kind) {
    uint8: u8,
    int8: i8,
    uint16: u16,
    int16: i16,
    uint32: u32,
    int32: i32,
    float32: f32,
    bool: bool,
    string: []const u8,
    array: Array,
    uint64: u64,
    int64: i64,
    float64: f64,
};

pub const Array = struct {
    kind: Kind,
    count: usize,
    /// Serialized elements, excluding the element type and count.
    bytes: []const u8,

    pub fn iterator(self: Array) Iterator {
        return .{ .reader = .{ .rest = self.bytes }, .kind = self.kind, .remaining = self.count };
    }

    pub const Iterator = struct {
        reader: Reader,
        kind: Kind,
        remaining: usize,

        pub fn next(self: *Iterator) ?Value {
            if (self.remaining == 0) return null;
            self.remaining -= 1;
            return self.reader.value(self.kind, 0) catch unreachable;
        }
    };
};

const ParseError = error{InvalidGguf};
const Reader = struct {
    rest: []const u8,

    fn take(self: *Reader, n: u64) ParseError![]const u8 {
        if (n > self.rest.len) return error.InvalidGguf;
        const bytes = self.rest[0..@intCast(n)];
        self.rest = self.rest[bytes.len..];
        return bytes;
    }

    fn int(self: *Reader, comptime T: type) ParseError!T {
        return std.mem.readInt(T, (try self.take(@sizeOf(T)))[0..@sizeOf(T)], .little);
    }

    fn string(self: *Reader) ParseError![]const u8 {
        return self.take(try self.int(u64));
    }

    fn kind(self: *Reader) ParseError!Kind {
        return std.enums.fromInt(Kind, try self.int(u32)) orelse error.InvalidGguf;
    }

    fn value(self: *Reader, tag: Kind, depth: usize) ParseError!Value {
        return switch (tag) {
            .uint8 => .{ .uint8 = try self.int(u8) },
            .int8 => .{ .int8 = try self.int(i8) },
            .uint16 => .{ .uint16 = try self.int(u16) },
            .int16 => .{ .int16 = try self.int(i16) },
            .uint32 => .{ .uint32 = try self.int(u32) },
            .int32 => .{ .int32 = try self.int(i32) },
            .float32 => .{ .float32 = @bitCast(try self.int(u32)) },
            .bool => .{ .bool = switch (try self.int(u8)) {
                0 => false,
                1 => true,
                else => return error.InvalidGguf,
            } },
            .string => .{ .string = try self.string() },
            .uint64 => .{ .uint64 = try self.int(u64) },
            .int64 => .{ .int64 = try self.int(i64) },
            .float64 => .{ .float64 = @bitCast(try self.int(u64)) },
            .array => blk: {
                if (depth == 32) return error.InvalidGguf;
                const element = try self.kind();
                const count = try self.int(u64);
                const start = self.rest;
                const stride: u64 = switch (element) {
                    .uint8, .int8 => 1,
                    .uint16, .int16 => 2,
                    .uint32, .int32, .float32 => 4,
                    .uint64, .int64, .float64 => 8,
                    .bool, .string, .array => 0,
                };
                if (stride != 0) {
                    _ = try self.take(std.math.mul(u64, count, stride) catch return error.InvalidGguf);
                } else {
                    if (count > start.len) return error.InvalidGguf;
                    for (0..@intCast(count)) |_| _ = try self.value(element, depth + 1);
                }
                break :blk .{ .array = .{
                    .kind = element,
                    .count = @intCast(count),
                    .bytes = start[0 .. start.len - self.rest.len],
                } };
            },
        };
    }
};

pub const Tensor = struct {
    offset: usize,
    byte_len: usize,
    dtype: DType,
    ndim: u8,
    shape: [4]usize,

    pub fn dimensions(self: *const Tensor) []const usize {
        return self.shape[0..self.ndim];
    }
};

fn alignForward(offset: usize, alignment: usize) !usize {
    return (try std.math.add(usize, offset, alignment - 1)) & ~(alignment - 1);
}

pub const GgufFile = struct {
    mapping: []align(std.heap.page_size_min) const u8,
    metadata: std.StringArrayHashMapUnmanaged(Value) = .empty,
    tensors: std.StringArrayHashMapUnmanaged(Tensor) = .empty,
    alignment: usize = 32,
    data_start: usize = 0,
    allocator: Allocator,

    pub fn open(allocator: Allocator, path: []const u8) !GgufFile {
        if (std.mem.indexOfScalar(u8, path, 0) != null) return error.InvalidPath;
        const path_z = try allocator.dupeSentinel(u8, path, 0);
        defer allocator.free(path_z);
        const fd = std.c.open(path_z, .{ .ACCMODE = .RDONLY, .CLOEXEC = true });
        if (fd < 0) return error.OpenFailed;
        defer _ = std.c.close(fd);
        var stat: std.c.Stat = undefined;
        if (std.c.fstat(fd, &stat) != 0) return error.StatFailed;
        if (stat.mode & std.c.S.IFMT != std.c.S.IFREG or stat.size < 24) return error.InvalidGguf;
        const len = std.math.cast(usize, stat.size) orelse return error.InvalidGguf;
        const ptr = std.c.mmap(null, len, .{ .READ = true }, .{ .TYPE = .PRIVATE }, fd, 0);
        if (ptr == std.c.MAP_FAILED) return error.MapFailed;
        const bytes: [*]align(std.heap.page_size_min) const u8 = @ptrCast(@alignCast(ptr));
        var self: GgufFile = .{ .mapping = bytes[0..len], .allocator = allocator };
        errdefer self.deinit();
        try self.parse();
        return self;
    }

    pub fn deinit(self: *GgufFile) void {
        self.tensors.deinit(self.allocator);
        self.metadata.deinit(self.allocator);
        _ = std.c.munmap(self.mapping.ptr, self.mapping.len);
        self.* = undefined;
    }

    pub fn get(self: *const GgufFile, name: []const u8) ?Tensor {
        return self.tensors.get(name);
    }

    pub fn getValue(self: *const GgufFile, key: []const u8, comptime tag: Kind) ?@FieldType(Value, @tagName(tag)) {
        const val = self.metadata.get(key) orelse return null;
        return if (val == tag) @field(val, @tagName(tag)) else null;
    }

    pub fn getBytes(self: *const GgufFile, name: []const u8) ?[]const u8 {
        const tensor = self.get(name) orelse return null;
        return self.mapping[self.data_start + tensor.offset ..][0..tensor.byte_len];
    }

    fn parse(self: *GgufFile) !void {
        var r: Reader = .{ .rest = self.mapping };
        if (!std.mem.eql(u8, try r.take(4), "GGUF") or try r.int(u32) != 3)
            return error.InvalidGguf;
        const tensor_count = try r.int(u64);
        const metadata_count = try r.int(u64);
        if (metadata_count > r.rest.len / 13) return error.InvalidGguf;
        for (0..@intCast(metadata_count)) |_| {
            const key = try r.string();
            if (key.len == 0 or self.metadata.contains(key)) return error.InvalidGguf;
            const tag = try r.kind();
            try self.metadata.put(self.allocator, key, try r.value(tag, 0));
        }
        if (self.metadata.contains("general.alignment")) {
            self.alignment = self.getValue("general.alignment", .uint32) orelse return error.InvalidGguf;
            if (!std.math.isPowerOfTwo(self.alignment)) return error.InvalidGguf;
        }
        if (tensor_count > r.rest.len / 32) return error.InvalidGguf;
        for (0..@intCast(tensor_count)) |_| {
            const name = try r.string();
            const ndim = try r.int(u32);
            if (name.len == 0 or self.tensors.contains(name) or ndim == 0 or ndim > 4)
                return error.InvalidGguf;
            var shape: [4]usize = @splat(0);
            var elements: usize = 1;
            var i = ndim;
            while (i > 0) {
                i -= 1;
                shape[i] = std.math.cast(usize, try r.int(u64)) orelse return error.InvalidGguf;
                if (shape[i] == 0) return error.InvalidGguf;
                elements = try std.math.mul(usize, elements, shape[i]);
            }
            const dtype = std.enums.fromInt(DType, try r.int(u32)) orelse return error.UnsupportedGgufTensorType;
            const offset = std.math.cast(usize, try r.int(u64)) orelse return error.InvalidGguf;
            if (offset % self.alignment != 0) return error.InvalidGguf;
            try self.tensors.put(self.allocator, name, .{
                .offset = offset,
                .byte_len = try std.math.mul(usize, elements, dtype.byteSize()),
                .dtype = dtype,
                .ndim = @intCast(ndim),
                .shape = shape,
            });
        }
        const end = self.mapping.len - r.rest.len;
        self.data_start = try alignForward(end, self.alignment);
        // Metadata-only GGUFs need no trailing padding.
        if (tensor_count == 0 and self.data_start > self.mapping.len) self.data_start = end;
        if (self.data_start > self.mapping.len) return error.InvalidGguf;
        const data_len = self.mapping.len - self.data_start;
        const ordered = try self.allocator.dupe(Tensor, self.tensors.values());
        defer self.allocator.free(ordered);
        std.mem.sort(Tensor, ordered, {}, struct {
            fn less(_: void, a: Tensor, b: Tensor) bool {
                return a.offset < b.offset;
            }
        }.less);
        var previous_end: usize = 0;
        for (ordered) |tensor| {
            if (tensor.offset < previous_end or tensor.offset > data_len or
                tensor.byte_len > data_len - tensor.offset) return error.InvalidGguf;
            previous_end = tensor.offset + tensor.byte_len;
        }
    }
};

pub const Filter = *const fn (name: []const u8) bool;

pub const MetalArena = struct {
    buffer: metal.MetalBuf,
    tensors: std.StringArrayHashMapUnmanaged(Tensor),
    allocator: Allocator,

    pub fn getSlice(self: *MetalArena, name: []const u8) ?metal.BufferSlice {
        const tensor = self.tensors.get(name) orelse return null;
        return .{ .buf = &self.buffer, .offset = tensor.offset, .byte_len = tensor.byte_len };
    }

    fn init(file: *const GgufFile, ctx: metal.MetalCtx, filter: ?Filter) !MetalArena {
        const allocator = file.allocator;
        var tensors: std.StringArrayHashMapUnmanaged(Tensor) = .empty;
        errdefer tensors.deinit(allocator);
        var len: usize = 0;
        for (file.tensors.keys(), file.tensors.values()) |name, tensor| {
            if (filter) |accept| if (!accept(name)) continue;
            var packed_tensor = tensor;
            packed_tensor.offset = try alignForward(len, 64);
            len = try std.math.add(usize, packed_tensor.offset, tensor.byte_len);
            try tensors.put(allocator, name, packed_tensor);
        }
        const buffer = try ctx.allocShared(@max(len, 64));
        const dest = buffer.bytes();
        for (tensors.keys(), tensors.values()) |name, tensor|
            @memcpy(dest[tensor.offset..][0..tensor.byte_len], file.getBytes(name).?);
        return .{ .buffer = buffer, .tensors = tensors, .allocator = allocator };
    }

    pub fn deinit(self: *MetalArena) void {
        self.buffer.deinit();
        self.tensors.deinit(self.allocator);
        self.* = undefined;
    }
};

/// Owns the mmap and optionally a packed Metal buffer. Keep the owner at a
/// stable address while borrowing BufferSlices, and wait for GPU use before freeing.
pub const GgufWeightBundle = struct {
    file: GgufFile,
    arena: ?MetalArena = null,

    pub fn open(allocator: Allocator, path: []const u8) !GgufWeightBundle {
        return .{ .file = try GgufFile.open(allocator, path) };
    }

    pub fn upload(self: *GgufWeightBundle, ctx: metal.MetalCtx, filter: ?Filter) !void {
        if (self.arena != null) return error.GgufAlreadyUploaded;
        self.arena = try MetalArena.init(&self.file, ctx, filter);
    }

    pub fn deinit(self: *GgufWeightBundle) void {
        if (self.arena) |*arena| arena.deinit();
        self.file.deinit();
        self.* = undefined;
    }
};
