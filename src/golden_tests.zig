const std = @import("std");
const golden = @import("golden.zig");
const testing = std.testing;

test "golden loader validates manifests, byte ranges, dtypes, shapes and digests" {
    const io = testing.io;
    const allocator = testing.allocator;
    var tmp = testing.tmpDir(.{});
    defer tmp.cleanup();
    const payload = "\xff\x00\x00\x80\x3f";
    var digest: [32]u8 = undefined;
    std.crypto.hash.sha2.Sha256.hash(payload, &digest, .{});
    const json = try std.json.Stringify.valueAlloc(allocator, .{
        .version = 1,
        .byte_order = "little",
        .array_order = "C",
        .files = .{
            .@"sample.bin" = .{
                .format = "raw",
                .byte_len = payload.len,
                .sha256 = std.fmt.bytesToHex(digest, .lower),
                .tensors = .{
                    .value = .{ .offset = 1, .byte_len = 4, .dtype = "<f4", .shape = .{1} },
                    .out_of_bounds = .{ .offset = 2, .byte_len = 4, .dtype = "<f4", .shape = .{1} },
                    .bad_shape = .{ .offset = 1, .byte_len = 4, .dtype = "<f4", .shape = .{2} },
                },
            },
        },
    }, .{});
    defer allocator.free(json);
    try tmp.dir.writeFile(io, .{ .sub_path = "manifest.json", .data = json });
    try tmp.dir.writeFile(io, .{ .sub_path = "sample.bin", .data = payload });
    const path = try tmp.dir.realPathFileAlloc(io, ".", allocator);
    defer allocator.free(path);
    const fixtures = try golden.Fixtures.open(allocator, io, path);
    defer fixtures.deinit();
    const fixture = try fixtures.loadBinary("sample.bin");
    defer fixture.deinit();
    const tensor = try fixture.tensor("value");
    try testing.expectEqualSlices(usize, &.{1}, tensor.shape);
    const values = try tensor.asSlice(f32);
    try testing.expectEqual(@as(usize, 1), values.len);
    try testing.expectEqual(@as(f32, 1), values[0]);
    try testing.expectError(error.GoldenDTypeMismatch, tensor.asSlice(i32));
    try testing.expectError(error.InvalidGoldenTensor, fixture.tensor("out_of_bounds"));
    try testing.expectError(error.InvalidGoldenTensor, fixture.tensor("bad_shape"));
    try testing.expectError(error.MissingGoldenTensor, fixture.tensor("missing"));
    try testing.expectError(error.MissingGoldenFile, fixtures.loadBinary("missing.bin"));
    try tmp.dir.writeFile(io, .{ .sub_path = "sample.bin", .data = "too long" });
    try testing.expectError(error.InvalidGoldenLength, fixtures.loadBinary("sample.bin"));
    try tmp.dir.writeFile(io, .{ .sub_path = "sample.bin", .data = "wrong" });
    try testing.expectError(error.InvalidGoldenDigest, fixtures.loadBinary("sample.bin"));
}
