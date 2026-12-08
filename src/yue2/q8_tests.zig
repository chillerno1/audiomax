const std = @import("std");
const yue2 = @import("yue2");
const gemm = yue2.gemm;
const metal = yue2.metal;
const testing = std.testing;

fn dequant(bytes: []const u8, i: usize) f32 {
    const block = bytes[i / 32 * 34 ..][0..34];
    const d: f16 = @bitCast(std.mem.readInt(u16, block[0..2], .little));
    const q: i8 = @bitCast(block[2 + i % 32]);
    return @as(f32, d) * @as(f32, @floatFromInt(q));
}

const Matrix = struct {
    raw: metal.MetalBuf,
    split: metal.MetalBuf,
    k: u32,

    fn init(ctx: metal.MetalCtx, n: u32, k: u32, seed: u64) !Matrix {
        const blocks = n * (k / 32);
        const raw = try ctx.allocShared(blocks * 34);
        errdefer raw.deinit();
        const split = try ctx.allocShared(raw.len());
        errdefer split.deinit();
        var prng = std.Random.DefaultPrng.init(seed);
        const rand = prng.random();
        rand.bytes(raw.bytes());
        for (0..blocks) |i| {
            const scale: f16 = @floatCast((rand.float(f32) - 0.5) * 0.001);
            std.mem.writeInt(u16, raw.bytes()[34 * i ..][0..2], @bitCast(scale), .little);
        }
        const kernel = try ctx.getKernel("am_q8_split");
        try ctx.begin(false);
        errdefer ctx.discard();
        ctx.setBuf(&raw, 0, 0);
        ctx.setBuf(&split, 0, 1);
        ctx.setBuf(&split, blocks * 32, 3);
        ctx.setBytes(std.mem.asBytes(&blocks), 2);
        ctx.dispatchThreadgroups(kernel, .{ (blocks + 127) / 128, 1, 1 }, .{ 128, 1, 1 });
        _ = try ctx.commitWait();
        return .{ .raw = raw, .split = split, .k = k };
    }

    fn deinit(self: Matrix) void {
        self.raw.deinit();
        self.split.deinit();
    }

    fn dot(self: Matrix, x: []const u16, row: usize, col: usize) f32 {
        var acc: f32 = 0;
        const raw = self.raw.bytes();
        for (x[row * self.k ..][0..self.k], 0..) |a, j|
            acc += gemm.bf16Float(a) * dequant(raw, col * self.k + j);
        return acc;
    }
};

const ErrorNorm = struct {
    squared: f64 = 0,
    reference: f64 = 0,

    fn add(self: *ErrorNorm, actual: f32, expected: f32) void {
        const delta = @as(f64, actual) - expected;
        self.squared += delta * delta;
        self.reference += @as(f64, expected) * expected;
    }

    fn relative(self: ErrorNorm) f64 {
        return @sqrt(self.squared / self.reference);
    }

    fn check(self: ErrorNorm, name: []const u8) !void {
        const rel = self.relative();
        std.debug.print("  {s} relative L2 {e:.4}\n", .{ name, rel });
        try testing.expect(rel < 1e-3);
    }
};

fn fillInput(input: metal.MetalBuf) void {
    var prng = std.Random.DefaultPrng.init(217);
    for (input.asSlice(u16)) |*v| v.* = gemm.bf16Bits(prng.random().float(f32) - 0.5);
}

test "Q8 projection residuals, sliced heads and ragged prompt tiles match GGML block dots" {
    const ctx = try metal.MetalCtx.init(@import("test_options").metallib ++ "");
    defer ctx.deinit();
    var kernels = try gemm.Q8Projections.load(ctx);
    for ([_]u32{ 2048, 6144 }) |k| {
        var w = try Matrix.init(ctx, 67, k, 91);
        defer w.deinit();
        var x = try ctx.allocShared(33 * k * 2);
        defer x.deinit();
        fillInput(x);
        var out = try ctx.allocShared(33 * 64 * 4);
        defer out.deinit();
        kernels.temp = try ctx.allocShared((64 + 33) * k * 2);
        defer kernels.temp.?.deinit();
        for ([_]u32{ 1, 2, 3, 4, 7, 32, 33 }) |rows| {
            @memset(out.asSlice(f32), 0.25);
            try ctx.begin(false);
            errdefer ctx.discard();
            try kernels.dispatch(ctx, rows, 64, k, &x, .whole(&w.split), &out, gemm.residual, 3, false);
            _ = try ctx.commitWait();
            var err: ErrorNorm = .{};
            for (0..rows) |r| for (0..64) |c| {
                err.add(out.asSlice(f32)[r * 64 + c], 0.25 + w.dot(x.asSlice(u16), r, 3 + c));
            };
            try err.check("Q8 linear");
        }
    }
}

test "fused Q8 QKV and SwiGLU match independent CPU projections at the BF16 output boundary" {
    const ctx = try metal.MetalCtx.init(@import("test_options").metallib ++ "");
    defer ctx.deinit();
    const qkv = try ctx.getKernel("am_yue2_ar_q8_qkv");
    const gate_up = try ctx.getKernel("am_yue2_ar_q8_gate_up");
    const k = 2048;
    var x = try ctx.allocShared(3 * k * 2);
    defer x.deinit();
    fillInput(x);
    for ([_]bool{ false, true }) |gated| {
        const widths: [3]u32 = if (gated) .{ 6144, 6144, 0 } else .{ 2048, 1024, 1024 };
        const count: usize = if (gated) 2 else 3;
        var matrices: [3]Matrix = undefined;
        var outputs: [3]metal.MetalBuf = undefined;
        var initialized: usize = 0;
        defer for (0..initialized) |i| {
            outputs[i].deinit();
            matrices[i].deinit();
        };
        for (widths[0..count], 0..) |n, i| {
            matrices[i] = try Matrix.init(ctx, n, k, 42 + i);
            errdefer matrices[i].deinit();
            outputs[i] = try ctx.allocShared(3 * n * 2);
            initialized += 1;
        }
        for ([_]u32{ 1, 2, 3 }) |rows| {
            try ctx.begin(false);
            errdefer ctx.discard();
            ctx.setBuf(&x, 0, 0);
            for (0..count) |i| ctx.setBuf(&matrices[i].split, 0, @intCast(i + 1));
            const outs: usize = if (gated) 1 else 3;
            for (0..outs) |i| ctx.setBuf(&outputs[i], 0, @intCast(i + count + 1));
            ctx.setBytes(std.mem.asBytes(&rows), @intCast(count + outs + 1));
            ctx.dispatchThreadgroups(if (gated) gate_up else qkv, .{ if (gated) 6144 / 4 else 4096 / 4, 1, 1 }, .{ 128, 1, 1 });
            _ = try ctx.commitWait();
            var err: ErrorNorm = .{};
            var unrounded: ErrorNorm = .{};
            for (0..outs) |i| for (0..rows) |r| {
                var c: usize = 0;
                while (c < widths[i]) : (c += 7) {
                    var v = matrices[i].dot(x.asSlice(u16), r, c);
                    if (gated) v = v / (1 + @exp(-v)) * matrices[1].dot(x.asSlice(u16), r, c);
                    const actual = gemm.bf16Float(outputs[i].asSlice(u16)[r * widths[i] + c]);
                    err.add(actual, gemm.bf16Float(gemm.bf16Bits(v)));
                    unrounded.add(actual, v);
                }
            };
            std.debug.print("  {s} against unrounded FP32 {e:.6}\n", .{ if (gated) "SwiGLU" else "QKV", unrounded.relative() });
            try err.check(if (gated) "Q8 SwiGLU" else "Q8 QKV");
        }
    }
}

test "Q8 Flow init populates every selected tensor in the BF16 arena" {
    const dir = yue2.envYue2Dir() orelse return error.SkipZigTest;
    const path = try std.fs.path.join(testing.allocator, &.{ dir, yue2.common.q8_file });
    defer testing.allocator.free(path);
    _ = std.Io.Dir.cwd().statFile(testing.io, path, .{}) catch |err| switch (err) {
        error.FileNotFound => return error.SkipZigTest,
        else => return err,
    };
    const ctx = try metal.MetalCtx.init(@import("test_options").metallib ++ "");
    defer ctx.deinit();
    const engine = try yue2.flow.Engine.init(testing.allocator, ctx, path);
    defer engine.deinit();
    const arena = &engine.weights.arena.?;
    try testing.expectEqual(3835513984, arena.buffer.len());
    var unrounded: ErrorNorm = .{};
    for (arena.tensors.keys(), arena.tensors.values()) |name, dst| {
        const source = engine.weights.file.get(name).?;
        const bytes = engine.weights.file.getBytes(name).?;
        const out = std.mem.bytesAsSlice(u16, arena.buffer.bytes()[dst.offset..][0..dst.byte_len]);
        if (source.dtype == .f32) {
            for (std.mem.bytesAsSlice(f32, bytes), out) |a, b| try testing.expectEqual(gemm.bf16Bits(a), b);
        } else {
            for (0..97) |sample| {
                const i = (out.len - 1) * sample / 96;
                const reference = dequant(bytes, i);
                try testing.expectEqual(gemm.bf16Bits(reference), out[i]);
                unrounded.add(gemm.bf16Float(out[i]), reference);
            }
        }
    }
    std.debug.print("  Flow matrix samples against unrounded FP32 {e:.6}\n", .{unrounded.relative()});
}

test "Q8 embedding rows preserve block scales and signed lanes" {
    const ctx = try metal.MetalCtx.init(@import("test_options").metallib ++ "");
    defer ctx.deinit();
    const k = 2048;
    var table = try Matrix.init(ctx, 5, k, 12);
    defer table.deinit();
    const kernel = try ctx.getKernel("am_yue2_ar_q8_embed");
    const ids = try ctx.allocShared(3 * 4);
    defer ids.deinit();
    const tokens = [_]u32{ 4, 0, 2 };
    @memcpy(ids.asSlice(u32), &tokens);
    const out = try ctx.allocShared(3 * k * 4);
    defer out.deinit();
    try ctx.begin(false);
    errdefer ctx.discard();
    ctx.setBuf(&ids, 0, 0);
    ctx.setBuf(&table.split, 0, 1);
    ctx.setBuf(&out, 0, 2);
    ctx.setBuf(&table.split, 5 * k, 3);
    ctx.dispatchThreadgroups(kernel, .{ 3, 1, 1 }, .{ 128, 1, 1 });
    _ = try ctx.commitWait();
    for (tokens, 0..) |id, row| for (0..k) |i| {
        try testing.expectEqual(dequant(table.raw.bytes(), id * k + i), out.asSlice(f32)[row * k + i]);
    };
}
