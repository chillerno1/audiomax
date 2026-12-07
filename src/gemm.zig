const std = @import("std");
const metal = @import("metal.zig");
const abi = @import("kernel_abi");

pub const Params = abi.AMGemmParams;
pub const bias = abi.AM_GEMM_BIAS;
pub const bias_f32 = abi.AM_GEMM_BIAS_F32;
pub const residual = abi.AM_GEMM_RESIDUAL;

pub fn dispatch(ctx: metal.MetalCtx, kernel: metal.KernelId, p: Params, a: metal.MetalBuf, b: metal.MetalBuf, c: metal.MetalBuf, bias_buf: ?metal.MetalBuf) void {
    ctx.setBuf(a, 0, 0);
    ctx.setBuf(b, 0, 1);
    ctx.setBuf(c, 0, 2);
    // Bind a valid placeholder when the shader's bias slot is unused.
    ctx.setBuf(bias_buf orelse c, 0, 3);
    ctx.setBytes(std.mem.asBytes(&p), 4);
    ctx.dispatchThreadgroups(kernel, .{ std.math.divCeil(u32, p.N, 64) catch unreachable, std.math.divCeil(u32, p.M, 64) catch unreachable, 1 }, .{ 128, 1, 1 });
}

pub fn tflops(p: Params, gpu_ms: f64) f64 {
    return 2.0 * @as(f64, @floatFromInt(p.M)) * @as(f64, @floatFromInt(p.N)) *
        @as(f64, @floatFromInt(p.K)) / (gpu_ms * 1e9);
}

pub fn benchmark(comptime T: type, ctx: metal.MetalCtx, name: [:0]const u8, p: Params) !f64 {
    const kernel = try ctx.getKernel(name);
    const a = try ctx.allocShared(@as(usize, p.M) * p.K * @sizeOf(T));
    defer a.deinit();
    const b = try ctx.allocShared(@as(usize, p.N) * p.K * @sizeOf(T));
    defer b.deinit();
    const c = try ctx.allocShared(@as(usize, p.M) * p.N * @sizeOf(T));
    defer c.deinit();

    var prng = std.Random.DefaultPrng.init(42);
    const rng = prng.random();
    for (a.asSlice(T)) |*x| x.* = @floatCast(rng.float(f32) - 0.5);
    for (b.asSlice(T)) |*x| x.* = @floatCast(rng.float(f32) - 0.5);

    try ctx.begin(false);
    dispatch(ctx, kernel, p, a, b, c, null);
    _ = try ctx.commitWait();

    const repeats = 8;
    try ctx.begin(false);
    for (0..repeats) |_| dispatch(ctx, kernel, p, a, b, c, null);
    const ms = try ctx.commitWait();
    if (ms <= 0) return error.MetalTimingUnavailable;
    return tflops(p, ms / repeats);
}
