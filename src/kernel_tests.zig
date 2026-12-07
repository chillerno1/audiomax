const std = @import("std");
const metal = @import("metal.zig");
const gemm = @import("gemm.zig");
const testing = std.testing;

extern "c" fn cblas_dgemm(
    layout: c_int,
    trans_a: c_int,
    trans_b: c_int,
    m: c_int,
    n: c_int,
    k: c_int,
    alpha: f64,
    a: [*]const f64,
    lda: c_int,
    b: [*]const f64,
    ldb: c_int,
    beta: f64,
    c: [*]f64,
    ldc: c_int,
) void;

const Shape = struct { m: u32, n: u32, k: u32 };

const Options = struct {
    bias: bool = true,
    residual: bool = false,
};

fn measure(
    ctx: metal.MetalCtx,
    comptime In: type,
    comptime Out: type,
    comptime Bias: type,
    name: [:0]const u8,
    shape: Shape,
    options: Options,
) !void {
    const kernel = try ctx.getKernel(name);
    try testing.expectEqual(kernel, try ctx.getKernel(name));
    const allocator = testing.allocator;
    const m = shape.m;
    const n = shape.n;
    const k = shape.k;
    const a_len = @as(usize, m) * k;
    const b_len = @as(usize, n) * k;
    const c_len = @as(usize, m) * n;
    const guard = 64;
    const a = try ctx.allocShared((a_len + guard) * @sizeOf(In));
    defer a.deinit();
    const b = try ctx.allocShared((b_len + guard) * @sizeOf(In));
    defer b.deinit();
    const c = try ctx.allocShared((c_len + guard) * @sizeOf(Out));
    defer c.deinit();
    const bias = try ctx.allocShared((n + guard) * @sizeOf(Bias));
    defer bias.deinit();

    var prng = std.Random.DefaultPrng.init(42);
    const rng = prng.random();
    for (a.asSlice(In)[0..a_len]) |*x| x.* = @floatCast(rng.float(f32) * 0.5 - 0.25);
    for (b.asSlice(In)[0..b_len]) |*x| x.* = @floatCast(rng.float(f32) * 0.5 - 0.25);
    for (bias.asSlice(Bias)[0..n]) |*x| x.* = @floatCast(rng.float(f32) - 0.5);
    @memset(a.asSlice(In)[a_len..], std.math.nan(In));
    @memset(b.asSlice(In)[b_len..], std.math.nan(In));
    @memset(bias.asSlice(Bias)[n..], std.math.nan(Bias));
    @memset(c.asSlice(Out), std.math.nan(Out));
    const initial: Out = 0.125;
    if (options.residual) @memset(c.asSlice(Out)[0..c_len], initial);

    const p: gemm.Params = .{ .M = m, .N = n, .K = k, .flags = if (options.bias)
        gemm.bias | (if (Bias == f32) gemm.bias_f32 else @as(u32, 0))
    else
        0 };
    try ctx.begin(true);
    gemm.dispatch(ctx, kernel, p, a, b, c, if (options.bias) bias else null);
    ctx.barrier();
    try ctx.commitAsync();
    const ms = try ctx.waitAsync();
    try testing.expect(ms > 0.0);

    const out = c.asSlice(Out);
    for (out[c_len..]) |value| try testing.expect(std.math.isNan(value));
    const a_ref = try allocator.alloc(f64, a_len);
    defer allocator.free(a_ref);
    const b_ref = try allocator.alloc(f64, b_len);
    defer allocator.free(b_ref);
    const reference = try allocator.alloc(f64, c_len);
    defer allocator.free(reference);
    for (a_ref, a.asSlice(In)[0..a_len]) |*dst, src| dst.* = src;
    for (b_ref, b.asSlice(In)[0..b_len]) |*dst, src| dst.* = src;
    if (k == 0) {
        @memset(reference, 0);
    } else {
        const row_major = 101;
        const no_transpose = 111;
        const transpose = 112;
        cblas_dgemm(row_major, no_transpose, transpose, @intCast(m), @intCast(n), @intCast(k), 1, a_ref.ptr, @intCast(k), b_ref.ptr, @intCast(k), 0, reference.ptr, @intCast(n));
    }

    var max_error: f64 = 0.0;
    for (out[0..c_len], reference, 0..) |gpu, product, i| {
        if (!std.math.isFinite(gpu)) {
            std.debug.print("{s} {d}x{d}x{d} non-finite at ({d},{d})\n", .{ name, m, n, k, i / n, i % n });
            return error.NonFiniteResult;
        }
        const bias_value: f64 = if (options.bias) bias.asSlice(Bias)[i % n] else 0;
        const expected = product + bias_value + if (options.residual) @as(f64, initial) else 0;
        max_error = @max(max_error, @abs(@as(f64, gpu) - expected));
    }
    std.debug.print("{s} {d}x{d}x{d} {d:.3} TFLOPS max abs err {e:.4}\n", .{ name, m, n, k, gemm.tflops(p, ms), max_error });
    try testing.expect(max_error < if (Out == f16) @as(f64, 1e-2) else @as(f64, 1e-4));
}

test "FP16 NAX GEMM with aligned, ragged and SA3 projection shapes" {
    const ctx = try metal.MetalCtx.init(@import("test_options").metallib ++ "");
    defer ctx.deinit();
    for ([_]Shape{
        .{ .m = 1, .n = 256, .k = 257 },
        .{ .m = 17, .n = 1536, .k = 768 },
        .{ .m = 54, .n = 7680, .k = 1536 },
        .{ .m = 256, .n = 512, .k = 256 },
        .{ .m = 257, .n = 7680, .k = 1536 },
        .{ .m = 387, .n = 1536, .k = 257 },
        .{ .m = 646, .n = 3072, .k = 2048 },
        .{ .m = 1292, .n = 768, .k = 4608 },
        .{ .m = 4156, .n = 256, .k = 256 },
        .{ .m = 65, .n = 4608, .k = 6144 },
        .{ .m = 33, .n = 9216, .k = 768 },
        .{ .m = 17, .n = 12288, .k = 1536 },
        .{ .m = 35, .n = 67, .k = 17 },
        .{ .m = 3, .n = 7, .k = 0 },
    }) |shape| try measure(ctx, f16, f16, f16, "am_gemm_f16_nax", shape, .{});
    try measure(ctx, f16, f16, f16, "am_gemm_f16_nax", .{ .m = 64, .n = 64, .k = 72 }, .{ .bias = false });
    try measure(ctx, f16, f16, f32, "am_gemm_f16_nax_residual", .{ .m = 17, .n = 257, .k = 257 }, .{ .residual = true });
    try measure(ctx, f16, f32, f32, "am_gemm_f16_f32_nax", .{ .m = 54, .n = 1536, .k = 768 }, .{});
}

test "FP32 GEMM against FP64 reference" {
    const ctx = try metal.MetalCtx.init(@import("test_options").metallib ++ "");
    defer ctx.deinit();
    for ([_]Shape{
        .{ .m = 1, .n = 256, .k = 257 },
        .{ .m = 17, .n = 1536, .k = 768 },
        .{ .m = 54, .n = 7680, .k = 1536 },
        .{ .m = 256, .n = 512, .k = 256 },
        .{ .m = 257, .n = 7680, .k = 1536 },
        .{ .m = 387, .n = 1536, .k = 257 },
        .{ .m = 918, .n = 1536, .k = 1536 },
        .{ .m = 2176, .n = 512, .k = 4608 },
        .{ .m = 73, .n = 9216, .k = 512 },
        .{ .m = 67, .n = 25, .k = 17 },
    }) |shape| try measure(ctx, f32, f32, f32, "am_gemm_f32", shape, .{});
    try measure(ctx, f32, f32, f32, "am_gemm_f32", .{ .m = 9, .n = 11, .k = 48 }, .{ .bias = false });
    try measure(ctx, f32, f32, f32, "am_gemm_f32", .{ .m = 3, .n = 7, .k = 0 }, .{});
}

test "Metal wraps aligned caller memory in place" {
    const ctx = try metal.MetalCtx.init(@import("test_options").metallib ++ "");
    defer ctx.deinit();
    const page_size = std.heap.page_size_min;
    const mem = try std.heap.page_allocator.alignedAlloc(u8, .fromByteUnits(page_size), page_size);
    defer std.heap.page_allocator.free(mem);
    const wrapped = try ctx.wrapNoCopy(mem);
    defer wrapped.deinit();
    mem[17] = 42;
    try testing.expect(wrapped.bytes().ptr == mem.ptr);
    try testing.expectEqual(@as(u8, 42), wrapped.bytes()[17]);
    try testing.expectError(error.MetalWrapFailed, ctx.wrapNoCopy(mem[1..]));
}
