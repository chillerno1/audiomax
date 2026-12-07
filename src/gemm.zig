const std = @import("std");
const metal = @import("metal.zig");
const abi = @import("kernel_abi");

pub const Params = abi.AMGemmParams;
pub const bias = abi.AM_GEMM_BIAS;
pub const bias_f32 = abi.AM_GEMM_BIAS_F32;
pub const residual = abi.AM_GEMM_RESIDUAL;

pub const Variant = enum {
    am_gemm_f16_nax,
    am_gemm_f16_nax_short,
    am_gemm_f16_nax_step128,
    am_gemm_f16_nax_residual,
    am_gemm_f16_f32_nax,
    am_gemm_f32,

    fn inputSize(self: Variant) usize {
        return if (self == .am_gemm_f32) @sizeOf(f32) else @sizeOf(f16);
    }

    fn outputSize(self: Variant) usize {
        return if (self == .am_gemm_f16_f32_nax) @sizeOf(f32) else self.inputSize();
    }
};

pub const Kernel = struct {
    id: metal.KernelId,
    variant: Variant,

    pub fn load(ctx: metal.MetalCtx, variant: Variant) !Kernel {
        return .{ .id = try ctx.getKernel(@tagName(variant)), .variant = variant };
    }
};

fn span(rows: u32, cols: u32, elem_size: usize) !usize {
    const elements = try std.math.mul(usize, rows, cols);
    return std.math.mul(usize, elements, elem_size);
}

fn validate(slice: metal.BufferSlice, required: usize, elem_size: usize) !void {
    if (slice.offset % @max(4, elem_size) != 0) return error.MisalignedGemmSlice;
    if (!slice.inBounds() or required > slice.byte_len or slice.offset == slice.buf.len())
        return error.GemmSliceOutOfBounds;
}

/// Encodes a GEMM into the caller's active command buffer.
pub fn dispatch(ctx: metal.MetalCtx, kernel: Kernel, p: Params, a: metal.BufferSlice, b: metal.BufferSlice, c: metal.BufferSlice, bias_buf: ?metal.BufferSlice) !void {
    if (p.flags & ~(bias | bias_f32 | residual) != 0) return error.InvalidGemmFlags;
    if (bias_buf == null and p.flags & (bias | bias_f32) != 0) return error.MissingGemmBias;

    // The shader uses signed 32-bit tensor extents.
    const max_extent = std.math.maxInt(i32);
    if (p.M > max_extent or p.N > max_extent or p.K > max_extent) return error.InvalidGemmShape;

    const input_size = kernel.variant.inputSize();
    const output_size = kernel.variant.outputSize();
    try validate(a, try span(p.M, p.K, input_size), input_size);
    try validate(b, try span(p.N, p.K, input_size), input_size);
    try validate(c, try span(p.M, p.N, output_size), output_size);
    var params = p;
    if (bias_buf) |slice| {
        const bias_size = if (p.flags & bias_f32 != 0) @sizeOf(f32) else input_size;
        try validate(slice, try span(1, p.N, bias_size), bias_size);
        params.flags |= bias;
    }
    if (p.M == 0 or p.N == 0) return;

    a.setOn(ctx, 0);
    b.setOn(ctx, 1);
    c.setOn(ctx, 2);
    // Metal requires a valid buffer here even when the shader skips bias.
    (bias_buf orelse a).setOn(ctx, 3);
    ctx.setBytes(std.mem.asBytes(&params), 4);
    const tile_m: u32 = if (kernel.variant == .am_gemm_f16_nax_short) 32 else 64;
    ctx.dispatchThreadgroups(kernel.id, .{ std.math.divCeil(u32, p.N, 64) catch unreachable, std.math.divCeil(u32, p.M, tile_m) catch unreachable, 1 }, .{ 128, 1, 1 });
}

pub fn tflops(p: Params, gpu_ms: f64) f64 {
    return 2.0 * @as(f64, @floatFromInt(p.M)) * @as(f64, @floatFromInt(p.N)) *
        @as(f64, @floatFromInt(p.K)) / (gpu_ms * 1e9);
}

pub fn benchmark(comptime variant: Variant, ctx: metal.MetalCtx, p: Params) !f64 {
    const kernel = try Kernel.load(ctx, variant);
    const In = if (comptime variant.inputSize() == @sizeOf(f16)) f16 else f32;
    var a = try ctx.allocShared(@max(4, try span(p.M, p.K, @sizeOf(In))));
    defer a.deinit();
    var b = try ctx.allocShared(@max(4, try span(p.N, p.K, @sizeOf(In))));
    defer b.deinit();
    var c = try ctx.allocShared(@max(4, try span(p.M, p.N, variant.outputSize())));
    defer c.deinit();

    var prng = std.Random.DefaultPrng.init(42);
    const rng = prng.random();
    for (a.asSlice(In)) |*x| x.* = @floatCast(rng.float(f32) - 0.5);
    for (b.asSlice(In)) |*x| x.* = @floatCast(rng.float(f32) - 0.5);

    try ctx.begin(false);
    errdefer ctx.discard();
    try dispatch(ctx, kernel, p, metal.BufferSlice.whole(&a), metal.BufferSlice.whole(&b), metal.BufferSlice.whole(&c), null);
    _ = try ctx.commitWait();

    const repeats = 8;
    try ctx.begin(false);
    for (0..repeats) |_| try dispatch(ctx, kernel, p, metal.BufferSlice.whole(&a), metal.BufferSlice.whole(&b), metal.BufferSlice.whole(&c), null);
    const ms = try ctx.commitWait();
    if (ms <= 0) return error.MetalTimingUnavailable;
    return tflops(p, ms / repeats);
}
