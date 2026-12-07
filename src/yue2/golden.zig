//! Pinned Ruach fixture manifest and checked little-endian tensor reads.
const std = @import("std");
const builtin = @import("builtin");
const Allocator = std.mem.Allocator;
const Sha256 = std.crypto.hash.sha2.Sha256;

pub const default_dir = "/tmp/audiomax_yue2_golden";

pub fn envDir() []const u8 {
    const path = std.mem.span(std.c.getenv("AUDIOMAX_YUE2_GOLDEN_DIR") orelse return default_dir);
    return if (path.len == 0) default_dir else path;
}

pub const Artifact = struct {
    bytes: usize,
    sha256: []const u8,
    dtype: []const u8,
    shape: ?[]const usize,
    layout: []const u8,
    encoding: []const u8,
    endian: ?[]const u8,
    header_bytes: usize,
};

pub const Manifest = struct {
    schema_version: u32,
    artifacts: std.json.ArrayHashMap(Artifact),
};

pub fn Tensor(comptime T: type) type {
    return struct {
        data: []align(1) const T,
        shape: []const usize,
        allocator: Allocator,

        pub fn deinit(self: @This()) void {
            self.allocator.free(std.mem.sliceAsBytes(self.data));
        }
    };
}

pub const Fixtures = struct {
    dir: std.Io.Dir,
    io: std.Io,
    allocator: Allocator,
    manifest: std.json.Parsed(Manifest),

    pub fn open(allocator: Allocator, io: std.Io, path: []const u8) !Fixtures {
        const dir = try std.Io.Dir.cwd().openDir(io, path, .{});
        errdefer dir.close(io);
        const bytes = try dir.readFileAlloc(io, "manifest.json", allocator, .limited(1 << 20));
        defer allocator.free(bytes);
        const manifest = try std.json.parseFromSlice(Manifest, allocator, bytes, .{
            .allocate = .alloc_always,
            .ignore_unknown_fields = true,
        });
        errdefer manifest.deinit();
        if (manifest.value.schema_version != 1 or builtin.cpu.arch.endian() != .little)
            return error.UnsupportedGoldenManifest;
        return .{ .dir = dir, .io = io, .allocator = allocator, .manifest = manifest };
    }

    pub fn deinit(self: Fixtures) void {
        self.manifest.deinit();
        self.dir.close(self.io);
    }

    pub fn info(self: Fixtures, name: []const u8) !Artifact {
        return self.manifest.value.artifacts.map.get(name) orelse error.MissingGoldenFile;
    }

    /// Caller owns the bytes. Support nested E2E artifact paths in the manifest.
    pub fn readFile(self: Fixtures, name: []const u8) ![]u8 {
        if (std.mem.indexOfAny(u8, name, "\\\x00") != null) return error.InvalidGoldenFileName;
        var parts = std.mem.splitScalar(u8, name, '/');
        while (parts.next()) |part| {
            if (part.len == 0 or std.mem.eql(u8, part, ".") or std.mem.eql(u8, part, ".."))
                return error.InvalidGoldenFileName;
        }
        const entry = try self.info(name);
        const bytes = try self.dir.readFileAlloc(self.io, name, self.allocator, .limited(try std.math.add(usize, entry.bytes, 1)));
        errdefer self.allocator.free(bytes);
        if (bytes.len != entry.bytes) return error.InvalidGoldenLength;
        var digest: [Sha256.digest_length]u8 = undefined;
        var expected: [Sha256.digest_length]u8 = undefined;
        if (entry.sha256.len != expected.len * 2) return error.InvalidGoldenDigest;
        _ = std.fmt.hexToBytes(&expected, entry.sha256) catch return error.InvalidGoldenDigest;
        Sha256.hash(bytes, &digest, .{});
        if (!std.mem.eql(u8, &digest, &expected)) return error.InvalidGoldenDigest;
        return bytes;
    }

    pub fn loadJson(self: Fixtures, comptime T: type, name: []const u8) !std.json.Parsed(T) {
        if (!std.mem.eql(u8, (try self.info(name)).encoding, "json")) return error.InvalidGoldenFormat;
        const bytes = try self.readFile(name);
        defer self.allocator.free(bytes);
        return std.json.parseFromSlice(T, self.allocator, bytes, .{ .allocate = .alloc_always, .ignore_unknown_fields = true });
    }

    /// Data is owned by the result. Its shape borrows this fixture manifest.
    pub fn loadTensor(self: Fixtures, comptime T: type, name: []const u8) !Tensor(T) {
        const entry = try self.info(name);
        const expected = switch (T) {
            f16 => "F16",
            f32 => "F32",
            i32 => "I32",
            else => @compileError("Unsupported YuE2 golden type"),
        };
        if (!std.mem.eql(u8, entry.encoding, "raw") or entry.header_bytes != 0 or
            !std.mem.eql(u8, entry.endian orelse "", "little")) return error.InvalidGoldenFormat;
        if (!std.mem.eql(u8, entry.dtype, expected)) return error.GoldenDTypeMismatch;
        const shape = entry.shape orelse return error.InvalidGoldenShape;
        var size: usize = @sizeOf(T);
        for (shape) |dim| size = try std.math.mul(usize, size, dim);
        if (size != entry.bytes) return error.InvalidGoldenShape;
        return .{ .data = std.mem.bytesAsSlice(T, try self.readFile(name)), .shape = shape, .allocator = self.allocator };
    }
};
