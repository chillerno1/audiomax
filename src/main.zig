const std = @import("std");
const MetalCtx = @import("metal.zig").MetalCtx;
const gemm = @import("gemm.zig");
const models = @import("model_weights.zig");

pub fn main(init: std.process.Init) !void {
    const io = init.io;
    const allocator = init.arena.allocator();
    const args = try init.minimal.args.toSlice(allocator);
    var stdout = std.Io.File.stdout().writer(io, &.{});
    const out = &stdout.interface;

    if (args.len < 2 or std.mem.eql(u8, args[1], "--help")) {
        try out.writeAll("Usage: audiomax info [--models-dir DIR]\n");
        return;
    }
    if (!std.mem.eql(u8, args[1], "info") or (args.len != 2 and
        (args.len != 4 or !std.mem.eql(u8, args[2], "--models-dir") or args[3].len == 0)))
    {
        try out.writeAll("Usage: audiomax info [--models-dir DIR]\n");
        return error.InvalidArguments;
    }

    const exe_dir = try std.process.executableDirPathAlloc(io, allocator);
    const path = try std.fs.path.joinZ(allocator, &.{ exe_dir, "audiomax.metallib" });
    const ctx = try MetalCtx.init(path);
    defer ctx.deinit();

    try out.print("{s} · Metal 4 · recommended working set {d:.2} GiB\n", .{
        ctx.deviceName(), @as(f64, @floatFromInt(ctx.workingSetSize())) / (1 << 30),
    });
    const fp16 = try gemm.benchmark(.am_gemm_f16_nax, ctx, .{ .M = 257, .K = 1536, .N = 7680, .flags = 0 });
    const fp32 = try gemm.benchmark(.am_gemm_f32, ctx, .{ .M = 918, .K = 1536, .N = 1536, .flags = 0 });
    try out.print("FP16 NAX 257×7680×1536: {d:.2} TFLOPS\nFP32 918×1536×1536: {d:.2} TFLOPS\n", .{ fp16, fp32 });

    const dir = if (args.len == 4) args[3] else models.envModelsDir() orelse return;
    for (models.archives) |model| {
        var metrics: models.Metrics = undefined;
        var bundle = try models.open(init.gpa, io, ctx, dir, model.file, &metrics);
        defer bundle.deinit();
        const archive = &bundle.archive;
        const arena = &bundle.arena;
        if (archive.count() != model.keys or arena.tensors.count() != model.keys - model.raw_keys) {
            std.debug.print("{s}: unexpected archive or arena key count\n", .{model.file});
            return error.InvalidModelArchive;
        }
        try out.print("{s}: {d} entries, {d} packed tensors, {d} bytes (map {d:.2} ms, pack {d:.2} ms)\n", .{
            model.file, archive.count(), arena.tensors.count(), arena.byte_len, metrics.map_ms, metrics.pack_ms,
        });
    }
}
