const std = @import("std");
const golden = @import("golden.zig");

test "SAME-L FP32 fixtures cover full decode and chunk boundaries" {
    _ = @import("same_l.zig");
    _ = @import("wav.zig");

    const dir = golden.envDir() orelse return error.SkipZigTest;
    const fixtures = try golden.Fixtures.open(std.testing.allocator, std.testing.io, dir);
    defer fixtures.deinit();
    for ([_]usize{ 54, 144, 145, 180, 323 }) |frames| {
        var buf: [64]u8 = undefined;
        const name = try std.fmt.bufPrint(&buf, "same_l_dec_{d}{s}.bin", .{ frames, if (frames == 54) "" else "_chunked" });
        const binary = try fixtures.loadBinary(name);
        defer binary.deinit();
        const latents = try binary.tensor("latents");
        const patches = try binary.tensor("patches");
        const audio = try binary.tensor("audio");
        try std.testing.expectEqualSlices(usize, &.{ 1, 256, frames }, latents.shape);
        try std.testing.expectEqualSlices(usize, &.{ 1, 512, frames * 16 }, patches.shape);
        try std.testing.expectEqualSlices(usize, &.{ 1, 2, frames * 4096 }, audio.shape);
        try std.testing.expectEqual(.@"<f4", latents.dtype);
        try std.testing.expectEqual(.@"<f4", patches.dtype);
        try std.testing.expectEqual(.@"<f4", audio.dtype);
    }
}
