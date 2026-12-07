const std = @import("std");
const golden = @import("golden.zig");

test "DiT strict FP16 and stock CLI fixtures share inputs and sampler noise" {
    _ = @import("conditioner.zig");
    _ = @import("dit.zig");
    _ = @import("sampler.zig");

    const dir = golden.envDir() orelse return error.SkipZigTest;
    const fixtures = try golden.Fixtures.open(std.testing.allocator, std.testing.io, dir);
    defer fixtures.deinit();
    const strict = try fixtures.loadBinary("dit_8step_cfg1.bin");
    defer strict.deinit();
    const stock = try fixtures.loadBinary("dit_8step_stock_cli.bin");
    defer stock.deinit();
    for ([_][]const u8{ "schedule", "x_init", "eps" }) |field| {
        try std.testing.expectEqualSlices(u8, (try strict.tensor(field)).bytes, (try stock.tensor(field)).bytes);
    }
    const strict_final = try strict.tensor("x_final");
    const stock_final = try stock.tensor("x_final");
    try std.testing.expectEqualSlices(usize, &.{ 1, 256, 54 }, strict_final.shape);
    try std.testing.expectEqualSlices(usize, strict_final.shape, stock_final.shape);
    try std.testing.expectEqual(.@"<f2", strict_final.dtype);
    try std.testing.expectEqual(.@"<f4", stock_final.dtype);
}
