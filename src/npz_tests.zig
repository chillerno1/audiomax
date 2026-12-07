const std = @import("std");
const npz = @import("npz.zig");
const metal = @import("metal.zig");
const models = @import("model_weights.zig");
const testing = std.testing;

fn npy(comptime version: u8, comptime header: []const u8, comptime payload: []const u8) []const u8 {
    const len_size = if (version == 1) 2 else 4;
    const prefix = 8 + len_size;
    const padded_len = std.mem.alignForward(usize, prefix + header.len + 1, 64) - prefix;
    const padding: [padded_len - header.len - 1]u8 = @splat(' ');
    var encoded_len: [len_size]u8 = undefined;
    std.mem.writeInt(if (version == 1) u16 else u32, &encoded_len, padded_len, .little);
    return "\x93NUMPY" ++ .{ version, 0 } ++ encoded_len ++ header ++ padding ++ "\n" ++ payload;
}

const example = npy(1, "{'descr': '<f2', 'fortran_order': False, 'shape': (2, 2), }", "\x00\x3c\x00\x40\x00\x42\x00\x44");

test "NPY versions, dtypes, scalar and four-dimensional shapes" {
    const half = try npz.parseNpy(example);
    try testing.expectEqual(.f16, half.dtype);
    try testing.expectEqualSlices(usize, &.{ 2, 2 }, half.dimensions());
    try testing.expectEqual(@as(f16, 4), @as(f16, @bitCast(std.mem.readInt(u16, half.bytes[6..8], .little))));

    const scalar = try npz.parseNpy(comptime npy(2, "{\"shape\": (),\"descr\": \"<f4\",\"fortran_order\": False}", "\x00\x00\x80\x3f"));
    try testing.expectEqual(.f32, scalar.dtype);
    try testing.expectEqualSlices(usize, &.{}, scalar.dimensions());
    const integral = try npz.parseNpy(comptime npy(3, "{ 'shape': (1, 1, 1, 2), 'descr': '<i4', 'fortran_order': False }", "\x01\x00\x00\x00\xfe\xff\xff\xff"));
    try testing.expectEqual(.i32, integral.dtype);
    try testing.expectEqualSlices(usize, &.{ 1, 1, 1, 2 }, integral.dimensions());
    try testing.expectEqual(@as(i32, -2), std.mem.readInt(i32, integral.bytes[4..8], .little));
    const bytes = try npz.parseNpy(comptime npy(3, "{'descr': '<u1', 'fortran_order': False, 'shape': (2,), }", "ab"));
    try testing.expectEqual(.u8, bytes.dtype);
    try testing.expectEqualStrings("ab", bytes.bytes);
    const empty = try npz.parseNpy(comptime npy(2, "{'descr':'|u1','fortran_order':False,'shape':(3,0,7)}", ""));
    try testing.expectEqual(@as(usize, 0), empty.bytes.len);
}

test "NPY rejects unsupported layouts, ranks and malformed payloads" {
    try testing.expectError(error.FortranOrder, npz.parseNpy(comptime npy(1, "{'descr':'<f2','fortran_order':True,'shape':(0,)}", "")));
    try testing.expectError(error.UnsupportedRank, npz.parseNpy(comptime npy(1, "{'descr':'<f2','fortran_order':False,'shape':(1,2,3,4,5)}", "")));
    try testing.expectError(error.UnsupportedDType, npz.parseNpy(comptime npy(1, "{'descr':'>f2','fortran_order':False,'shape':(2,)}", "")));
    try testing.expectError(error.InvalidNpy, npz.parseNpy(example[0 .. example.len - 1]));
    try testing.expectError(error.InvalidNpy, npz.parseNpy(comptime npy(1, "{'descr':'<f2','fortran_order':False,'shape':(-1,)}", "")));
    try testing.expectError(error.UnsupportedNpyVersion, npz.parseNpy(comptime npy(4, "{'descr':'<f2','fortran_order':False,'shape':(1,)}", "")));
}

const Zip = struct {
    data: std.ArrayList(u8) = .empty,
    zip64: bool,

    const Member = struct {
        name: []const u8,
        data: []const u8,
        offset: u32 = 0,
    };

    fn add(self: *Zip, bytes: []const u8) !void {
        try self.data.appendSlice(testing.allocator, bytes);
    }

    fn put(self: *Zip, comptime T: type, value: T) !void {
        var bytes: [@sizeOf(T)]u8 = undefined;
        std.mem.writeInt(T, &bytes, value, .little);
        try self.add(&bytes);
    }

    fn version(self: Zip) u16 {
        return if (self.zip64) 45 else 20;
    }

    fn size(self: Zip, value: usize) u32 {
        return if (self.zip64) std.math.maxInt(u32) else @intCast(value);
    }

    fn local(self: *Zip, member: *Member) !void {
        member.offset = @intCast(self.data.items.len);
        try self.put(u32, 0x04034b50);
        try self.put(u16, self.version());
        try self.add(&(@as([8]u8, @splat(0))));
        try self.put(u32, std.hash.Crc32.hash(member.data));
        try self.put(u32, self.size(member.data.len));
        try self.put(u32, self.size(member.data.len));
        try self.put(u16, @intCast(member.name.len));
        try self.put(u16, if (self.zip64) 20 else 0);
        try self.add(member.name);
        if (self.zip64) {
            try self.put(u16, 1);
            try self.put(u16, 16);
            try self.put(u64, member.data.len);
            try self.put(u64, member.data.len);
        }
        try self.add(member.data);
    }

    fn central(self: *Zip, member: Member) !void {
        try self.put(u32, 0x02014b50);
        try self.put(u16, self.version());
        try self.put(u16, self.version());
        try self.add(&(@as([8]u8, @splat(0))));
        try self.put(u32, std.hash.Crc32.hash(member.data));
        try self.put(u32, self.size(member.data.len));
        try self.put(u32, self.size(member.data.len));
        try self.put(u16, @intCast(member.name.len));
        try self.put(u16, if (self.zip64) 28 else 0);
        try self.add(&(@as([10]u8, @splat(0))));
        try self.put(u32, self.size(member.offset));
        try self.add(member.name);
        if (self.zip64) {
            try self.put(u16, 1);
            try self.put(u16, 24);
            try self.put(u64, member.data.len);
            try self.put(u64, member.data.len);
            try self.put(u64, member.offset);
        }
    }

    fn finish(self: *Zip, members: []Member) !usize {
        for (members) |*member| try self.local(member);
        const start = self.data.items.len;
        for (members) |member| try self.central(member);
        const end = self.data.items.len;
        const len = end - start;
        if (self.zip64) {
            try self.put(u32, 0x06064b50);
            try self.put(u64, 44);
            try self.put(u16, self.version());
            try self.put(u16, self.version());
            try self.put(u64, 0);
            try self.put(u64, members.len);
            try self.put(u64, members.len);
            try self.put(u64, len);
            try self.put(u64, start);
            try self.put(u32, 0x07064b50);
            try self.put(u32, 0);
            try self.put(u64, end);
            try self.put(u32, 1);
        }
        const count: u16 = if (self.zip64) std.math.maxInt(u16) else @intCast(members.len);
        try self.put(u32, 0x06054b50);
        try self.put(u32, 0);
        try self.put(u16, count);
        try self.put(u16, count);
        try self.put(u32, self.size(len));
        try self.put(u32, self.size(start));
        try self.put(u16, 7);
        try self.add("comment");
        return start;
    }
};

test "mmap ZIP32 and ZIP64 with multiple NPY members and a Metal arena" {
    const io = testing.io;
    var tmp = testing.tmpDir(.{});
    defer tmp.cleanup();
    const allocator = testing.allocator;
    const ctx = try metal.MetalCtx.init(@import("test_options").metallib ++ "");
    defer ctx.deinit();

    for ([_]bool{ false, true }) |zip64| {
        var zip: Zip = .{ .zip64 = zip64 };
        defer zip.data.deinit(allocator);
        var members = [_]Zip.Member{
            .{ .name = "model.weight.npy", .data = example },
            .{ .name = "model.count.npy", .data = comptime npy(2, "{'descr':'<i4','fortran_order':False,'shape':()}", "\x04\x00\x00\x00") },
            .{ .name = "META.npy", .data = comptime npy(3, "{'descr':'|u1','fortran_order':False,'shape':(2,)}", "{}") },
        };
        const central_start = try zip.finish(&members);
        try tmp.dir.writeFile(io, .{ .sub_path = "synthetic.npz", .data = zip.data.items });
        const path = try tmp.dir.realPathFileAlloc(io, "synthetic.npz", allocator);
        defer allocator.free(path);
        {
            var metrics: models.Metrics = undefined;
            const dir = std.fs.path.dirname(path).?;
            var bundle = try models.open(allocator, io, ctx, dir, "synthetic.npz", &metrics);
            defer bundle.deinit();
            const archive = &bundle.archive;
            const arena = &bundle.arena;
            try models.validateTensors(&bundle, &.{
                .{ .name = "model.weight", .dtype = .f16, .shape = &.{ 2, 2 } },
                .{ .name = "model.count", .dtype = .i32, .shape = &.{} },
            });
            try testing.expectError(error.MissingWeight, models.validateTensors(&bundle, &.{
                .{ .name = "model", .dtype = .f16, .shape = &.{ 2, 2 } },
            }));
            try testing.expectError(error.InvalidWeightDType, models.validateTensors(&bundle, &.{
                .{ .name = "model.weight", .dtype = .f32, .shape = &.{ 2, 2 } },
            }));
            try testing.expectError(error.InvalidWeightRank, models.validateTensors(&bundle, &.{
                .{ .name = "model.weight", .dtype = .f16, .shape = &.{4} },
            }));
            try testing.expectError(error.InvalidWeightShape, models.validateTensors(&bundle, &.{
                .{ .name = "model.weight", .dtype = .f16, .shape = &.{ 1, 4 } },
            }));
            try testing.expectEqual(@as(usize, 3), archive.count());
            try testing.expectEqualStrings("{}", archive.getEntry("META").?.bytes);
            try testing.expect(archive.getEntry("missing") == null);
            try testing.expectEqual(@as(usize, 2), arena.tensors.count());
            try testing.expect(arena.get("META") == null);
            for ([_][]const u8{ "model.weight", "model.count" }) |key| {
                const entry = archive.getEntry(key).?;
                const view = arena.get(key).?;
                try testing.expectEqual(@as(usize, 0), view.offset % 64);
                try testing.expectEqual(entry.dtype, view.dtype);
                try testing.expectEqual(entry.shape, view.shape);
                const slice = arena.getSlice(key).?;
                try testing.expectEqualSlices(u8, entry.bytes, slice.ptr()[0..slice.byte_len]);
            }
        }
        zip.data.items[central_start + 10] = 8; // Deflate method
        try tmp.dir.writeFile(io, .{ .sub_path = "synthetic.npz", .data = zip.data.items });
        try testing.expectError(error.UnsupportedZip, npz.NpzFile.open(allocator, path));
        zip.data.items[central_start + 10] = 0;
        zip.data.items[central_start + 30] = 0xff; // Extra-field length
        zip.data.items[central_start + 31] = 0xff;
        try tmp.dir.writeFile(io, .{ .sub_path = "synthetic.npz", .data = zip.data.items });
        try testing.expectError(error.InvalidZip, npz.NpzFile.open(allocator, path));
    }
}

const Sample = struct {
    spec: models.TensorSpec,
    first: []const u8,
    last: []const u8,
};

test "exact key counts, sample values and packed weights from four SA3 archives" {
    const dir = models.envModelsDir() orelse return error.SkipZigTest;
    const ctx = try metal.MetalCtx.init(@import("test_options").metallib ++ "");
    defer ctx.deinit();
    const samples = [_][]const Sample{
        &.{
            .{ .spec = .{ .name = "embed_tokens.weight", .dtype = .f16, .shape = &.{ 256000, 768 } }, .first = "\x38\x39", .last = "\x80\x2d" },
            .{ .spec = .{ .name = "rope_inv_freq", .dtype = .f32, .shape = &.{32} }, .first = "\x00\x00\x80\x3f", .last = "\x72\xd4\x0b\x39" },
            .{ .spec = .{ .name = "META", .dtype = .u8, .shape = &.{387} }, .first = "{", .last = "}" },
            .{ .spec = .{ .name = "TOKENIZER_MODEL", .dtype = .u8, .shape = &.{4241003} }, .first = "\x0a", .last = "\x00" },
        },
        &.{
            .{ .spec = .{ .name = "transformer.memory_tokens", .dtype = .f16, .shape = &.{ 64, 1536 } }, .first = "\xc7\x38", .last = "\x8f\xb9" },
            .{ .spec = .{ .name = "transformer.layers.9.to_local_embed.seq.0.weight", .dtype = .f16, .shape = &.{ 1536, 257 } }, .first = "\x16\xb9", .last = "\xc0\xa6" },
            .{ .spec = .{ .name = "cond.seconds_total_weight", .dtype = .f32, .shape = &.{ 768, 256 } }, .first = "\xec\x25\x73\xbd", .last = "\x38\x08\x3b\xbc" },
        },
        &.{
            .{ .spec = .{ .name = "mapping.weight", .dtype = .f32, .shape = &.{ 512, 1536, 1 } }, .first = "\x8d\xb0\xc3\x3b", .last = "\x3f\xbb\x4a\x3a" },
            .{ .spec = .{ .name = "project_in.weight", .dtype = .f32, .shape = &.{ 1536, 256 } }, .first = "\xfd\x0c\x3b\x3c", .last = "\xc7\xab\xa8\xbc" },
        },
        &.{
            .{ .spec = .{ .name = "mapping.weight", .dtype = .f32, .shape = &.{ 1536, 512 } }, .first = "\x73\xc6\xa3\x3b", .last = "\x55\x5a\x38\x3b" },
            .{ .spec = .{ .name = "project_out.weight", .dtype = .f32, .shape = &.{ 256, 1536 } }, .first = "\xee\x61\x81\x3c", .last = "\xa9\x10\xd9\xbb" },
        },
    };
    for (models.archives, samples) |model, checks| {
        var metrics: models.Metrics = undefined;
        var bundle = try models.open(testing.allocator, testing.io, ctx, dir, model.file, &metrics);
        defer bundle.deinit();
        const archive = &bundle.archive;
        const arena = &bundle.arena;
        try testing.expectEqual(model.keys, archive.count());
        try testing.expectEqual(model.keys - model.raw_keys, arena.tensors.count());
        for (checks) |sample| {
            try models.validateTensors(&bundle, &.{sample.spec});
            const entry = archive.getEntry(sample.spec.name).?;
            try testing.expectEqualSlices(u8, sample.first, entry.bytes[0..sample.first.len]);
            try testing.expectEqualSlices(u8, sample.last, entry.bytes[entry.bytes.len - sample.last.len ..]);
            if (entry.dtype == .u8) {
                try testing.expect(arena.get(sample.spec.name) == null);
            } else {
                const view = arena.get(sample.spec.name) orelse return error.MissingPackedWeight;
                try testing.expectEqual(@as(usize, 0), view.offset % 64);
                try testing.expectEqual(entry.ndim, view.ndim);
                try testing.expectEqual(entry.dtype, view.dtype);
                try testing.expectEqual(entry.shape, view.shape);
                try testing.expectEqualSlices(u8, entry.bytes, arena.buffer.bytes()[view.offset..][0..view.byte_len]);
            }
        }
        std.debug.print("{s}: {d} keys, {d} arena bytes, map {d:.2} ms, pack {d:.2} ms\n", .{
            model.file, model.keys, arena.byte_len, metrics.map_ms, metrics.pack_ms,
        });
    }
}
