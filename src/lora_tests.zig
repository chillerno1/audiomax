const std = @import("std");
const api = @import("backend.zig");
const metal = @import("metal.zig");
const weights = @import("model_weights.zig");
const st = @import("safetensors.zig");
const lora = @import("lora.zig");
const a = std.testing.allocator;
const io = std.testing.io;
const root = "/tmp/audiomax_lora_golden/";

fn upload(ctx: metal.MetalCtx, t: st.Tensor) !metal.MetalBuf {
    const b = try ctx.allocShared(t.bytes.len);
    @memcpy(b.bytes(), t.bytes);
    return b;
}
fn forward(ctx: metal.MetalCtx, m: anytype, x: *metal.MetalBuf, cross: *metal.MetalBuf, g: *metal.MetalBuf, out: *metal.MetalBuf) !void {
    const M = @TypeOf(m.*);
    var prep: M.Context = .{};
    defer prep.deinit();
    const shape = @import("dit.zig").Shape{ .batch = 1, .latent = @intCast(x.len() / (2 * 256)) };
    try m.reserve(ctx, shape);
    try prep.reserve(ctx, shape, false);
    try ctx.begin(true);
    errdefer ctx.discard();
    const S = metal.BufferSlice;
    try m.prepareContextInto(ctx, S.whole(cross), S.whole(g), null, &prep);
    try m.forwardStepInto(ctx, S.whole(x), &.{0.984}, &prep, S.whole(out));
    _ = try ctx.commitWait();
}
fn metrics(actual: []const f16, expected: st.Tensor) !struct { cos: f64, max: f64 } {
    try std.testing.expectEqual(actual.len * 2, expected.bytes.len);
    var dot: f64 = 0;
    var xx: f64 = 0;
    var yy: f64 = 0;
    var max: f64 = 0;
    for (actual, 0..) |v, i| {
        const x: f64 = v;
        const y: f64 = expected.value(i);
        max = @max(max, @abs(x - y));
        dot += x * y;
        xx += x * x;
        yy += y * y;
    }
    return .{ .cos = dot / @sqrt(xx * yy), .max = max };
}
fn parity(comptime mod: type, comptime model: []const u8) !void {
    const dir = weights.envModelsDir() orelse return error.SkipZigTest;
    std.Io.Dir.cwd().access(io, root, .{}) catch return error.SkipZigTest;
    const ctx = try metal.MetalCtx.init(@import("test_options").metallib ++ "");
    defer ctx.deinit();
    var load_metrics: weights.Metrics = undefined;
    var m = try mod.DiT.load(a, io, ctx, dir, &load_metrics);
    defer m.deinit();
    var state: lora.State = .{};
    defer state.clear(a);
    inline for (.{ "lora", "dora-rows", "dora-cols" }) |kind| {
        const tag = model ++ "-" ++ kind;
        var f = try st.File.open(a, root ++ tag ++ ".expected.safetensors");
        defer f.deinit();
        var x = try upload(ctx, f.tensors.get("x").?);
        defer x.deinit();
        var g = try upload(ctx, f.tensors.get("g").?);
        defer g.deinit();
        var cross = try upload(ctx, f.tensors.get("cross").?);
        defer cross.deinit();
        var out = try ctx.allocShared(x.len());
        defer out.deinit();
        try forward(ctx, &m, &x, &cross, &g, &out);
        const clean = try a.dupe(u8, out.bytes());
        defer a.free(clean);
        const start = std.Io.Clock.Timestamp.now(io, .awake);
        const specs = &[_]api.LoraSpec{.{ .name = root ++ tag ++ ".safetensors", .strength = 0.75 }};
        try state.apply(a, &m.bundle, "stable-audio-3-" ++ model, specs);
        const ms = api.elapsedMs(start, io);
        const key = if (comptime std.mem.eql(u8, kind, "dora-cols")) "transformer.project_out.weight" else "postprocess_conv.weight";
        const view = m.bundle.arena.get(key).?;
        const h: []const f16 = @alignCast(std.mem.bytesAsSlice(f16, m.bundle.arena.buffer.bytes()[view.offset..][0..view.byte_len]));
        const w = try metrics(h, f.tensors.get("w").?);
        try state.apply(a, &m.bundle, "stable-audio-3-" ++ model, specs);
        try forward(ctx, &m, &x, &cross, &g, &out);
        const v = try metrics(out.asSlice(f16), f.tensors.get("v").?);
        std.debug.print("\n{s}: merge_ms={d:.3} weight_max={d:.7} weight_cos={d:.9} forward_cos={d:.9}\n", .{ tag, ms, w.max, w.cos, v.cos });
        try std.testing.expect(w.max <= 1e-3 and w.cos >= 0.999999 and v.cos >= 0.9995);
        try std.testing.expect(!std.mem.eql(u8, clean, out.bytes()));
        // Equal and opposite strengths on the same target must cancel against
        // the pristine FP32 base, including for nonlinear DoRA transforms.
        const stack = [_]api.LoraSpec{ specs[0], .{ .name = specs[0].name, .strength = -specs[0].strength } };
        try state.apply(a, &m.bundle, "stable-audio-3-" ++ model, &stack);
        try std.testing.expectEqualSlices(u8, m.bundle.archive.getEntry(key).?.bytes, std.mem.sliceAsBytes(h));
        try state.apply(a, &m.bundle, "stable-audio-3-" ++ model, specs);
        try state.apply(a, &m.bundle, "stable-audio-3-" ++ model, &.{});
        try forward(ctx, &m, &x, &cross, &g, &out);
        try std.testing.expectEqualSlices(u8, clean, out.bytes());
    }
}
test "medium merged weights, forward and restoration" {
    try parity(@import("dit.zig"), "medium");
}
test "small merged weights, forward and restoration" {
    try parity(@import("dit_small.zig"), "sm-music");
}

test "safetensors dtype conversion and malformed layouts" {
    var tmp = std.testing.tmpDir(.{});
    defer tmp.cleanup();
    const path = try std.fs.path.join(a, &.{ ".zig-cache", "tmp", &tmp.sub_path, "adapter.safetensors" });
    defer a.free(path);
    inline for (.{
        .{ "{\"a\":{\"dtype\":\"F32\",\"shape\":[1],\"data_offsets\":[0,4]},\"b\":{\"dtype\":\"BF16\",\"shape\":[1],\"data_offsets\":[4,6]}}", true },
        .{ "{\"a\":{\"dtype\":\"F32\",\"shape\":[1],\"data_offsets\":[2,6]}}", false },
        .{ "{\"a\":{\"dtype\":\"F32\",\"shape\":[2],\"data_offsets\":[0,8]}}", false },
        .{ "{\"a\":{\"dtype\":\"F32\",\"shape\":[1],\"data_offsets\":[0,4]},\"b\":{\"dtype\":\"BF16\",\"shape\":[2],\"data_offsets\":[2,6]}}", false },
        .{ "{\"a\":{\"dtype\":\"U16\",\"shape\":[3],\"data_offsets\":[0,6]}}", false },
        .{ "{\"a\":{\"dtype\":\"F16\",\"shape\":[-1],\"data_offsets\":[0,6]}}", false },
    }) |case| {
        const header = case[0];
        var bytes: [8 + header.len + 6]u8 = undefined;
        std.mem.writeInt(u64, bytes[0..8], header.len, .little);
        @memcpy(bytes[8..][0..header.len], header);
        @memcpy(bytes[8 + header.len ..], &[_]u8{ 0, 0, 128, 63, 0, 64 });
        try tmp.dir.writeFile(io, .{ .sub_path = "adapter.safetensors", .data = &bytes });
        if (st.File.open(a, path)) |opened| {
            var f = opened;
            defer f.deinit();
            try std.testing.expect(case[1]);
            try std.testing.expectEqual(@as(f32, 1), f.tensors.get("a").?.value(0));
            try std.testing.expectEqual(@as(f32, 2), f.tensors.get("b").?.value(0));
        } else |_| try std.testing.expect(!case[1]);
    }
}
