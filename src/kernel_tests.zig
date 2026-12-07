const std = @import("std");
const metal = @import("metal.zig");
const gemm = @import("gemm.zig");
const testing = std.testing;
const BufferSlice = metal.BufferSlice;
const MetalArena = @import("npz.zig").MetalArena;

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
    variant: gemm.Variant,
    shape: Shape,
    options: Options,
) !void {
    const name = @tagName(variant);
    const kernel = try gemm.Kernel.load(ctx, variant);
    try testing.expectEqual(kernel.id, try ctx.getKernel(name));
    const allocator = testing.allocator;
    const m = shape.m;
    const n = shape.n;
    const k = shape.k;
    const a_len = @as(usize, m) * k;
    const b_len = @as(usize, n) * k;
    const c_len = @as(usize, m) * n;
    const guard = 64;
    var a = try ctx.allocShared((a_len + guard) * @sizeOf(In));
    defer a.deinit();
    var b = try ctx.allocShared((b_len + guard) * @sizeOf(In));
    defer b.deinit();
    var c = try ctx.allocShared((c_len + guard) * @sizeOf(Out));
    defer c.deinit();
    var bias = try ctx.allocShared((n + guard) * @sizeOf(Bias));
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

    var p: gemm.Params = .{ .M = m, .N = n, .K = k, .flags = if (options.bias)
        gemm.bias | (if (Bias == f32) gemm.bias_f32 else @as(u32, 0))
    else
        0 };
    if (options.residual and variant != .am_gemm_f16_nax_residual) p.flags |= gemm.residual;
    try ctx.begin(true);
    errdefer ctx.discard();
    try gemm.dispatch(ctx, kernel, p, BufferSlice.whole(&a), BufferSlice.whole(&b), BufferSlice.whole(&c), if (options.bias) BufferSlice.whole(&bias) else null);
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
    }) |shape| try measure(ctx, f16, f16, f16, .am_gemm_f16_nax, shape, .{});
    try measure(ctx, f16, f16, f16, .am_gemm_f16_nax, .{ .m = 64, .n = 64, .k = 72 }, .{ .bias = false });
    try measure(ctx, f16, f16, f32, .am_gemm_f16_nax_residual, .{ .m = 17, .n = 257, .k = 257 }, .{ .residual = true });
    try measure(ctx, f16, f32, f32, .am_gemm_f16_f32_nax, .{ .m = 54, .n = 1536, .k = 768 }, .{});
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
    }) |shape| try measure(ctx, f32, f32, f32, .am_gemm_f32, shape, .{});
    try measure(ctx, f32, f32, f32, .am_gemm_f32, .{ .m = 9, .n = 11, .k = 48 }, .{ .bias = false });
    try measure(ctx, f32, f32, f32, .am_gemm_f32, .{ .m = 3, .n = 7, .k = 0 }, .{});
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

fn elements(comptime T: type, slice: BufferSlice) []T {
    return std.mem.bytesAsSlice(T, @as([]align(@alignOf(T)) u8, @alignCast(slice.ptr()[0..slice.byte_len])));
}

fn chainedArenaGemm(comptime T: type, variant: gemm.Variant, concurrent: bool) !void {
    const ctx = try metal.MetalCtx.init(@import("test_options").metallib ++ "");
    defer ctx.deinit();
    const m = 65;
    const n = 67;
    const k = 257;
    const next_n = 5;
    const names = [_][]const u8{ "a", "b", "c", "bias", "next_b", "next_c" };
    const lengths = [_]usize{ m * k, n * k, m * n, n, next_n * n, m * next_n };
    const dtype = if (T == f16) .f16 else .f32;
    const sentinel = 0xa5;
    var offsets: [names.len]usize = undefined;
    var end: usize = 0;
    for (lengths, &offsets) |len, *offset| {
        offset.* = std.mem.alignForward(usize, end + 64, 64);
        end = offset.* + len * @sizeOf(T);
    }
    var arena: MetalArena = .{
        .buffer = try ctx.allocShared(end + 64),
        .tensors = .empty,
        .byte_len = end + 64,
        .allocator = testing.allocator,
    };
    defer arena.deinit();
    const storage = arena.buffer.bytes();
    @memset(storage, sentinel);
    for (names, lengths, offsets) |name, len, offset| {
        try arena.tensors.put(testing.allocator, name, .{
            .offset = offset,
            .byte_len = len * @sizeOf(T),
            .dtype = dtype,
            .ndim = 1,
            .shape = .{ len, 0, 0, 0 },
        });
    }

    const a = elements(T, arena.getSlice("a").?);
    const b = elements(T, arena.getSlice("b").?);
    const c = elements(T, arena.getSlice("c").?);
    const bias_values = elements(T, arena.getSlice("bias").?);
    const next_b = elements(T, arena.getSlice("next_b").?);
    const next_c = elements(T, arena.getSlice("next_c").?);
    for (a, 0..) |*value, i| value.* = if (i % 7 < 3) 0.125 else -0.125;
    for (b, 0..) |*value, i| value.* = if (i % 17 < 4) -0.125 else 0.125;
    for (bias_values, 0..) |*value, i| value.* = if (i % 2 == 0) 0.25 else -0.25;
    const initial = 0.125;
    @memset(c, initial);
    @memset(next_b, 0);
    @memset(next_c, std.math.nan(T));
    for (0..next_n) |i| {
        next_b[i * n + i] = 1;
        next_b[i * n + n - 1 - i] = -1;
    }

    const kernel = try gemm.Kernel.load(ctx, variant);
    try ctx.begin(concurrent);
    errdefer ctx.discard();
    // Providing a slice enables bias even when the caller omits the bias flag.
    const flags = if (variant == .am_gemm_f16_nax_residual) 0 else gemm.residual;
    try gemm.dispatch(ctx, kernel, .{ .M = m, .N = n, .K = k, .flags = flags }, arena.getSlice("a").?, arena.getSlice("b").?, arena.getSlice("c").?, arena.getSlice("bias"));
    ctx.barrier();
    const next_kernel = if (variant == .am_gemm_f16_nax_residual)
        try gemm.Kernel.load(ctx, .am_gemm_f16_nax)
    else
        kernel;
    try gemm.dispatch(ctx, next_kernel, .{ .M = m, .N = next_n, .K = n, .flags = 0 }, arena.getSlice("c").?, arena.getSlice("next_b").?, arena.getSlice("next_c").?, null);
    if (concurrent) {
        try ctx.commitAsync();
        try testing.expectError(error.MetalBeginFailed, ctx.begin(false));
        try testing.expectError(error.MetalSubmitFailed, ctx.commitAsync());
        try testing.expectError(error.MetalCommandFailed, ctx.commitWait());
        ctx.discard(); // Pending work must remain available to waitAsync.
        _ = try ctx.waitAsync();
    } else {
        _ = try ctx.commitWait();
    }

    for (0..m) |row| {
        var expected_row: [n]f64 = undefined;
        for (&expected_row, 0..) |*expected, col| {
            expected.* = @as(f64, bias_values[col]) + initial;
            for (a[row * k ..][0..k], b[col * k ..][0..k]) |lhs, rhs| {
                expected.* += @as(f64, lhs) * @as(f64, rhs);
            }
            try testing.expectEqual(expected.*, @as(f64, c[row * n + col]));
        }
        for (0..next_n) |col| {
            var expected: f64 = 0;
            for (expected_row, next_b[col * n ..][0..n]) |lhs, rhs| expected += lhs * @as(f64, rhs);
            try testing.expectEqual(expected, @as(f64, next_c[row * next_n + col]));
        }
    }

    end = 0;
    for (lengths, offsets) |len, offset| {
        for (storage[end..offset]) |value| try testing.expectEqual(@as(u8, sentinel), value);
        end = offset + len * @sizeOf(T);
    }
    for (storage[end..]) |value| try testing.expectEqual(@as(u8, sentinel), value);
}

test "FP16 arena slices preserve ragged guards and chain in concurrent mode" {
    try chainedArenaGemm(f16, .am_gemm_f16_nax, true);
}

test "FP32 arena slices preserve ragged guards and chain in serial mode" {
    try chainedArenaGemm(f32, .am_gemm_f32, false);
}

test "FP16 dedicated residual kernel preserves ragged arena guards" {
    try chainedArenaGemm(f16, .am_gemm_f16_nax_residual, false);
}

test "GEMM rejects invalid slices and Metal recovers after discarding encoded work" {
    const ctx = try metal.MetalCtx.init(@import("test_options").metallib ++ "");
    defer ctx.deinit();
    var buf = try ctx.allocShared(64);
    defer buf.deinit();
    @memset(buf.bytes(), 0);
    const whole = BufferSlice.whole(&buf);
    const a = try whole.subslice(0, 4);
    const b = try whole.subslice(4, 4);
    const c = try whole.subslice(8, 4);
    const bias = try whole.subslice(12, 4);
    elements(f32, a)[0] = 2;
    elements(f32, b)[0] = 3;
    const kernel = try gemm.Kernel.load(ctx, .am_gemm_f32);
    const p: gemm.Params = .{ .M = 1, .N = 1, .K = 1, .flags = 0 };
    var biased = p;
    biased.flags = gemm.bias;
    const short = try whole.subslice(16, 3);

    try testing.expectError(error.BufferSliceOutOfBounds, a.subslice(4, 1));
    try testing.expectError(error.MetalCommandFailed, ctx.waitAsync());
    try testing.expectError(error.MetalSubmitFailed, ctx.commitAsync());
    try ctx.begin(false);
    errdefer ctx.discard();
    try testing.expectError(error.MetalBeginFailed, ctx.begin(true));
    try testing.expectError(error.MetalCommandFailed, ctx.waitAsync());
    try gemm.dispatch(ctx, kernel, p, a, b, c, null);
    try testing.expectError(error.MissingGemmBias, gemm.dispatch(ctx, kernel, biased, a, b, c, null));
    biased.flags = gemm.bias_f32;
    try testing.expectError(error.MissingGemmBias, gemm.dispatch(ctx, kernel, biased, a, b, c, null));
    try testing.expectError(error.MisalignedGemmSlice, gemm.dispatch(ctx, kernel, p, try whole.subslice(2, 4), b, c, null));
    try testing.expectError(error.GemmSliceOutOfBounds, gemm.dispatch(ctx, kernel, p, short, b, c, null));
    try testing.expectError(error.GemmSliceOutOfBounds, gemm.dispatch(ctx, kernel, p, a, short, c, null));
    try testing.expectError(error.GemmSliceOutOfBounds, gemm.dispatch(ctx, kernel, p, a, b, short, null));
    try testing.expectError(error.GemmSliceOutOfBounds, gemm.dispatch(ctx, kernel, p, a, b, c, short));
    const outside: BufferSlice = .{ .buf = &buf, .offset = 60, .byte_len = 8 };
    try testing.expectError(error.GemmSliceOutOfBounds, gemm.dispatch(ctx, kernel, p, a, b, c, outside));
    ctx.discard();

    try ctx.begin(false);
    // The first GEMM would have written 6 here had discard submitted it.
    try gemm.dispatch(ctx, kernel, p, c, b, bias, null);
    try gemm.dispatch(ctx, kernel, p, a, b, c, null);
    _ = try ctx.commitWait();
    try testing.expectEqual(@as(f32, 0), elements(f32, bias)[0]);
    try testing.expectEqual(@as(f32, 6), elements(f32, c)[0]);
}
