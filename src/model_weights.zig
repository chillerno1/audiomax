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

pub const Metrics = struct {
    map_ms: f64,
    pack_ms: f64,
};

pub fn open(allocator: std.mem.Allocator, io: std.Io, ctx: metal.MetalCtx, dir: []const u8, file: []const u8, metrics: *Metrics) !struct { npz.NpzFile, npz.MetalArena } {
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
    return .{ archive, arena };
}
