const std = @import("std");
const golden = @import("golden.zig");

test "T5Gemma fixtures contain FP16 embeddings and the original I32 mask" {
    _ = @import("tokenizer.zig");
    _ = @import("t5gemma.zig");

    const dir = golden.envDir() orelse return error.SkipZigTest;
    const fixtures = try golden.Fixtures.open(std.testing.allocator, std.testing.io, dir);
    defer fixtures.deinit();
    const embeddings = try fixtures.loadBinary("t5gemma_embeds_synth.bin");
    defer embeddings.deinit();
    const mask = try fixtures.loadBinary("t5gemma_mask_synth.bin");
    defer mask.deinit();
    const e = try embeddings.tensor("embeds");
    const m = try mask.tensor("mask");
    try std.testing.expectEqualSlices(usize, &.{ 1, 256, 768 }, e.shape);
    try std.testing.expectEqualSlices(usize, &.{ 1, 256 }, m.shape);
    try std.testing.expectEqual(@as(usize, 256 * 768), (try e.asSlice(f16)).len);
    try std.testing.expectEqual(@as(usize, 256), (try m.asSlice(i32)).len);
}
