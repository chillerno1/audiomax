const std = @import("std");
const metal = @import("metal.zig");
const npz = @import("npz.zig");

pub const archives = [_]struct { file: []const u8, keys: usize, raw_keys: usize = 0 }{
    .{ .file = "t5gemma_f16.npz", .keys = 137, .raw_keys = 2 },
    .{ .file = "dit_medium_f16.npz", .keys = 525 },
    .{ .file = "same_l_decoder_f32.npz", .keys = 222 },
    .{ .file = "same_l_encoder_f32.npz", .keys = 224 },
};

pub fn envModelsDir() ?[]const u8 {
    const path = std.mem.span(std.c.getenv("AUDIOMAX_MODELS_DIR") orelse return null);
    return if (path.len == 0) null else path;
}

pub fn envYue2Dir() ?[]const u8 {
    const path = std.mem.span(std.c.getenv("AUDIOMAX_YUE2_DIR") orelse return null);
    return if (path.len == 0) null else path;
}

pub const Metrics = struct {
    map_ms: f64,
    pack_ms: f64,
};

/// Owns both storage layers. The arena's names borrow the archive mapping.
pub const WeightBundle = struct {
    archive: npz.NpzFile,
    arena: npz.MetalArena,

    pub fn deinit(self: *WeightBundle) void {
        self.arena.deinit();
        self.archive.deinit();
        self.* = undefined;
    }
};

pub const TensorSpec = struct {
    name: []const u8,
    dtype: npz.DType,
    shape: []const usize,
};

/// A schema can cover one stage's tensors in an archive shared by several stages.
pub fn validateTensors(bundle: *const WeightBundle, specs: []const TensorSpec) !void {
    for (specs) |spec| {
        const entry = bundle.archive.getEntry(spec.name) orelse return error.MissingWeight;
        if (entry.dtype != spec.dtype) return error.InvalidWeightDType;
        if (entry.ndim != spec.shape.len) return error.InvalidWeightRank;
        if (!std.mem.eql(usize, entry.dimensions(), spec.shape)) return error.InvalidWeightShape;
    }
}

pub fn open(allocator: std.mem.Allocator, io: std.Io, ctx: metal.MetalCtx, dir: []const u8, file: []const u8, metrics: *Metrics) !WeightBundle {
    const path = try std.fs.path.join(allocator, &.{ dir, file });
    defer allocator.free(path);
    const start = std.Io.Clock.Timestamp.now(io, .awake);
    var archive = try npz.NpzFile.open(allocator, path);
    errdefer archive.deinit();
    const mapped = std.Io.Clock.Timestamp.now(io, .awake);
    const arena = try archive.loadToMetalArena(allocator, ctx);
    const finished = std.Io.Clock.Timestamp.now(io, .awake);
    metrics.* = .{
        .map_ms = @as(f64, @floatFromInt(start.durationTo(mapped).raw.toNanoseconds())) / 1e6,
        .pack_ms = @as(f64, @floatFromInt(mapped.durationTo(finished).raw.toNanoseconds())) / 1e6,
    };
    return .{ .archive = archive, .arena = arena };
}
