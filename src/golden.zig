//! Read the shared MLX fixture manifest and its little-endian, C-order tensors.
const std = @import("std");
const builtin = @import("builtin");
const Allocator = std.mem.Allocator;
const Sha256 = std.crypto.hash.sha2.Sha256;

pub const default_dir = "/tmp/audiomax_golden";

pub fn envDir() ?[]const u8 {
    const path = std.mem.span(std.c.getenv("AUDIOMAX_GOLDEN_DIR") orelse return null);
    return if (path.len == 0) null else path;
}

pub const DType = enum {
    @"<f2",
    @"<f4",
    @"<i4",
    @"|u1",

    fn byteSize(self: DType) usize {
        return switch (self) {
            .@"<f2" => 2,
            .@"<f4", .@"<i4" => 4,
            .@"|u1" => 1,
        };
    }
};

pub const TensorInfo = struct {
    offset: usize,
    byte_len: usize,
    dtype: DType,
    shape: []const usize,
};

pub const FileInfo = struct {
    format: enum { raw, json, wav },
    byte_len: usize,
    sha256: []const u8,
    tensors: ?std.json.ArrayHashMap(TensorInfo) = null,
};

pub const Manifest = struct {
    version: u32,
    byte_order: []const u8,
    array_order: []const u8,
    files: std.json.ArrayHashMap(FileInfo),
};

pub const Tensor = struct {
    bytes: []const u8,
    shape: []const usize,
    dtype: DType,

    pub fn asSlice(self: Tensor, comptime T: type) ![]align(1) const T {
        const expected: DType = switch (T) {
            f16 => .@"<f2",
            f32 => .@"<f4",
            i32 => .@"<i4",
            u8 => .@"|u1",
            else => @compileError("Unsupported golden tensor type"),
        };
        if (self.dtype != expected) return error.GoldenDTypeMismatch;
        return std.mem.bytesAsSlice(T, self.bytes);
    }
};

/// Owns file bytes. Metadata borrows the open fixture set.
pub const Binary = struct {
    bytes: []const u8,
    tensors: std.json.ArrayHashMap(TensorInfo),
    allocator: Allocator,

    pub fn deinit(self: Binary) void {
        self.allocator.free(self.bytes);
    }

    pub fn tensor(self: Binary, name: []const u8) !Tensor {
        const info = self.tensors.map.get(name) orelse return error.MissingGoldenTensor;
        if (info.offset > self.bytes.len or info.byte_len > self.bytes.len - info.offset)
            return error.InvalidGoldenTensor;
        var size = info.dtype.byteSize();
        for (info.shape) |dim| {
            size = std.math.mul(usize, size, dim) catch return error.InvalidGoldenTensor;
        }
        if (size != info.byte_len) return error.InvalidGoldenTensor;
        return .{
            .bytes = self.bytes[info.offset..][0..info.byte_len],
            .shape = info.shape,
            .dtype = info.dtype,
        };
    }
};

pub const Fixtures = struct {
    dir: std.Io.Dir,
    io: std.Io,
    allocator: Allocator,
    manifest: std.json.Parsed(Manifest),

    pub fn open(allocator: Allocator, io: std.Io, path: []const u8) !Fixtures {
        const dir = try std.Io.Dir.cwd().openDir(io, path, .{});
        errdefer dir.close(io);
        const json = try dir.readFileAlloc(io, "manifest.json", allocator, .limited(1 << 20));
        defer allocator.free(json);
        const manifest = try std.json.parseFromSlice(Manifest, allocator, json, .{
            .allocate = .alloc_always,
            .ignore_unknown_fields = true,
        });
        errdefer manifest.deinit();
        if (manifest.value.version != 1 or
            !std.mem.eql(u8, manifest.value.byte_order, "little") or
            !std.mem.eql(u8, manifest.value.array_order, "C") or
            builtin.cpu.arch.endian() != .little)
            return error.UnsupportedGoldenManifest;
        return .{ .dir = dir, .io = io, .allocator = allocator, .manifest = manifest };
    }

    pub fn deinit(self: Fixtures) void {
        self.manifest.deinit();
        self.dir.close(self.io);
    }

    pub fn loadBinary(self: Fixtures, name: []const u8) !Binary {
        const info = self.manifest.value.files.map.get(name) orelse return error.MissingGoldenFile;
        if (info.format != .raw) return error.InvalidGoldenFormat;
        const tensors = info.tensors orelse return error.InvalidGoldenFormat;
        return .{
            .bytes = try self.readFile(name),
            .tensors = tensors,
            .allocator = self.allocator,
        };
    }

    /// Caller owns the returned bytes. Supports raw, JSON and WAV fixtures.
    pub fn readFile(self: Fixtures, name: []const u8) ![]u8 {
        if (name.len == 0 or std.mem.indexOfAny(u8, name, "/\\\x00") != null or
            std.mem.eql(u8, name, ".") or std.mem.eql(u8, name, ".."))
            return error.InvalidGoldenFileName;
        const info = self.manifest.value.files.map.get(name) orelse return error.MissingGoldenFile;
        const limit = std.math.add(usize, info.byte_len, 1) catch return error.InvalidGoldenLength;
        const bytes = self.dir.readFileAlloc(self.io, name, self.allocator, .limited(limit)) catch |err|
            switch (err) {
                error.StreamTooLong => return error.InvalidGoldenLength,
                else => return err,
            };
        errdefer self.allocator.free(bytes);
        if (bytes.len != info.byte_len) return error.InvalidGoldenLength;
        var digest: [Sha256.digest_length]u8 = undefined;
        var expected: [Sha256.digest_length]u8 = undefined;
        if (info.sha256.len != expected.len * 2) return error.InvalidGoldenDigest;
        _ = std.fmt.hexToBytes(&expected, info.sha256) catch return error.InvalidGoldenDigest;
        Sha256.hash(bytes, &digest, .{});
        if (!std.mem.eql(u8, &digest, &expected)) return error.InvalidGoldenDigest;
        return bytes;
    }
};
