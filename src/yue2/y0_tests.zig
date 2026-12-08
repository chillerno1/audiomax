const std = @import("std");
const yue2 = @import("yue2");
const common = yue2.common;
const gguf = yue2.gguf;
const qwen = yue2.qwen_bpe;
const golden = yue2.golden;
const metal = yue2.metal;
const gemm = yue2.gemm;
const testing = std.testing;
const allocator = testing.allocator;

fn openBundle(file: []const u8) !gguf.GgufWeightBundle {
    const dir = yue2.envYue2Dir() orelse return error.SkipZigTest;
    const path = try std.fs.path.join(allocator, &.{ dir, file });
    defer allocator.free(path);
    return gguf.GgufWeightBundle.open(allocator, path);
}

fn fixtures() !golden.Fixtures {
    return golden.Fixtures.open(allocator, testing.io, golden.envDir()) catch |err| {
        if (err == error.FileNotFound and std.c.getenv("AUDIOMAX_YUE2_GOLDEN_DIR") == null)
            return error.SkipZigTest;
        return err;
    };
}

fn metalContext() !metal.MetalCtx {
    return metal.MetalCtx.init(@import("test_options").metallib ++ "");
}

fn expectDigest(bytes: []const u8, hex: []const u8) !void {
    var digest: [32]u8 = undefined;
    std.crypto.hash.sha2.Sha256.hash(bytes, &digest, .{});
    var expected: [32]u8 = undefined;
    _ = try std.fmt.hexToBytes(&expected, hex);
    try testing.expectEqualSlices(u8, &expected, &digest);
}

test "YuE2 GGUF metadata, full tensor schemas, and tokenizer digests" {
    var backbone = try openBundle(common.backbone_file);
    defer backbone.deinit();
    var vae = try openBundle(common.vae_file);
    defer vae.deinit();

    try testing.expectEqual(9179529344, backbone.file.mapping.len);
    try testing.expectEqual(803056768, vae.file.mapping.len);
    try testing.expectEqual(5384192, backbone.file.data_start);
    try testing.expectEqual(32608, vae.file.data_start);
    try testing.expectEqual(6, backbone.file.metadata.count());
    try testing.expectEqual(12, vae.file.metadata.count());
    const config = try common.YuE2Config.parse(allocator, &backbone.file);
    const vae_config = try common.VaeConfig.parse(&vae.file);
    try common.validateBackbone(&backbone.file, config);
    try common.validateVae(&vae.file, vae_config);
    try testing.expectEqualDeep(common.YuE2Config.checkpoint, config);
    try testing.expectEqualDeep(common.VaeConfig.checkpoint, vae_config);
    try testing.expectEqualStrings("gpt2", backbone.file.getValue("tokenizer.ggml.model", .string).?);
    try testing.expectEqual(@as(?u32, 161953), vae.file.getValue("yue2-vae.train_step", .uint32));

    const tokens = backbone.file.getValue("tokenizer.ggml.tokens", .array).?;
    const merges = backbone.file.getValue("tokenizer.ggml.merges", .array).?;
    try testing.expectEqual(qwen.token_count, tokens.count);
    try testing.expectEqual(qwen.merge_count, merges.count);
    try expectDigest(tokens.bytes, "8e454178aba9fe2b50e16dc424f1e742b844f2d95646b051ca7173d16a86fb36");
    try expectDigest(merges.bytes, "907981a313a6e78ef2223229042674a39cd4995ee4c4ed40a31b58754e82c26c");
    const tensor = vae.file.get("decoder.conv1.weight_v").?;
    const payload = vae.file.getBytes("decoder.conv1.weight_v").?;
    try testing.expectEqual(@intFromPtr(vae.file.mapping.ptr) + vae.file.data_start + tensor.offset, @intFromPtr(payload.ptr));
    try testing.expect(vae.arena == null);
}

test "YuE2 selective packed Metal arena sizes and bytes" {
    const ctx = try metalContext();
    defer ctx.deinit();
    const cases = .{
        .{ common.arWeight, 421, 5338635264, "model.embed_tokens.weight", "vae2llm.weight" },
        .{ common.flowWeight, 427, 3835513984, "vae2llm.weight", "model.embed_tokens.weight" },
    };
    inline for (cases) |case| {
        var bundle = try openBundle(common.backbone_file);
        defer bundle.deinit();
        try bundle.upload(ctx, case[0]);
        const arena = &bundle.arena.?;
        try testing.expectEqual(case[1], arena.tensors.count());
        try testing.expectEqual(case[2], arena.buffer.len());
        try testing.expect(arena.getSlice(case[4]) == null);
        try testing.expect(arena.getSlice("model.norm.weight") != null);
        const selected = arena.getSlice(case[3]).?;
        const original = bundle.file.getBytes(case[3]).?;
        try testing.expectEqual(original.len, selected.byte_len);
        try testing.expectEqualSlices(u8, original, selected.ptr()[0..selected.byte_len]);
        for (arena.tensors.values()) |tensor| try testing.expect(tensor.offset % 64 == 0);
        try testing.expectError(error.GgufAlreadyUploaded, bundle.upload(ctx, case[0]));
    }
}

const BpeCases = struct {
    const Text = struct { text: []const u8, ids: []const u32 };
    const Mode = struct { C: []const u32, U: []const u32, S: []const u32, plan_prefix: ?[]const u32 };
    const Prompt = struct {
        style: []const u8,
        lyrics: []const u8,
        modes: struct { full: Mode, melody: Mode, off: Mode },
    };

    test_bpe: std.json.ArrayHashMap(Text),
    fixed_abc_text: []const u8,
    fixed_abc_ids: []const u32,
    prompts: std.json.ArrayHashMap(Prompt),
};

test "Qwen NFC/BPE and all YuE2 prompt branch and planning fixtures" {
    var bundle = try openBundle(common.backbone_file);
    defer bundle.deinit();
    var tokenizer = try qwen.Tokenizer.init(allocator, &bundle.file);
    defer tokenizer.deinit();
    const fixture = try fixtures();
    defer fixture.deinit();
    const parsed = try fixture.loadJson(BpeCases, "bpe_cases.json");
    defer parsed.deinit();
    const cases = parsed.value;

    try testing.expectEqual(14, cases.test_bpe.map.count());
    for (cases.test_bpe.map.keys(), cases.test_bpe.map.values()) |name, input| {
        const actual = try tokenizer.encode(allocator, input.text);
        defer allocator.free(actual);
        errdefer std.debug.print("BPE case {s}\n", .{name});
        try testing.expectEqualSlices(u32, input.ids, actual);
    }
    const abc = try tokenizer.decode(allocator, cases.fixed_abc_ids);
    defer allocator.free(abc);
    try testing.expectEqualStrings(cases.fixed_abc_text, abc);
    try testing.expectEqual(2, cases.prompts.map.count());
    for (cases.prompts.map.values()) |input| {
        inline for (std.enums.values(qwen.Cot)) |cot| {
            const expected = @field(input.modes, @tagName(cot));
            inline for (std.enums.values(qwen.Branch)) |branch| {
                const actual = try qwen.buildPrompt(&tokenizer, allocator, cot, branch, input.style, input.lyrics, cases.fixed_abc_ids);
                defer allocator.free(actual);
                try testing.expectEqualSlices(u32, @field(expected, @tagName(branch)), actual);
            }
            if (expected.plan_prefix) |planned| {
                const actual = try qwen.buildPrompt(&tokenizer, allocator, cot, .C, input.style, input.lyrics, null);
                defer allocator.free(actual);
                try testing.expectEqualSlices(u32, planned, actual);
            }
            if (input.lyrics.len == 0) try testing.expectEqualSlices(u32, expected.C, expected.S);
        }
    }
    try testing.expectEqual(qwen.CfgMode.none, qwen.activeCfgMode("", 1, 1));
    try testing.expectEqual(qwen.CfgMode.none, qwen.activeCfgMode("lyrics", 1, 1));
    try testing.expectEqual(qwen.CfgMode.two_stream, qwen.activeCfgMode("", 2.4, 1.6));
    try testing.expectEqual(qwen.CfgMode.two_stream, qwen.activeCfgMode("lyrics", 1.6, 1.6));
    try testing.expectEqual(qwen.CfgMode.three_stream, qwen.activeCfgMode("lyrics", 2.4, 1.6));
}

const RngCases = struct {
    rng: []const struct {
        seed: u64,
        distribution: enum { normal, uniform },
        count: usize,
        file: []const u8,
    },
    draw: []const struct {
        seed: i64,
        steps: [2]u64,
        probabilities: []const f32,
        input: []const u8,
        file: []const u8,
        ids: []const u32,
    },
};

extern "c" fn logf(f32) f32;

test "Philox4x32 and Torch CPU MT19937 match the Ruach fixture draws and noise" {
    const fixture = try fixtures();
    defer fixture.deinit();
    const parsed = try fixture.loadJson(RngCases, "rng_cases.json");
    defer parsed.deinit();
    var max_abs: f32 = 0;
    var differing_bits: usize = 0;
    var count: usize = 0;
    try testing.expectEqual(6, parsed.value.rng.len);
    for (parsed.value.rng) |input| {
        const original = try fixture.loadTensor(f32, input.file);
        defer original.deinit();
        try testing.expectEqual(input.count, original.data.len);
        const actual = try allocator.alloc(f32, input.count);
        defer allocator.free(actual);
        var generator = common.TorchCpuRandn.init(input.seed);
        switch (input.distribution) {
            .normal => try generator.fill(actual),
            .uniform => for (actual) |*value| {
                value.* = generator.uniform();
            },
        }
        for (actual, original.data) |x, y| {
            differing_bits += @intFromBool(@as(u32, @bitCast(x)) != @as(u32, @bitCast(y)));
            max_abs = @max(max_abs, @abs(x - y));
        }
        count += actual.len;
    }
    std.debug.print("Torch CPU RNG {d} values, {d} different bit patterns, max abs diff {e}\n", .{ count, differing_bits, max_abs });
    try testing.expectEqual(@as(f32, 0), max_abs);
    try testing.expectEqual(0, differing_bits);

    try testing.expectEqual([4]u32{ 0x6627e8d5, 0xe169c58d, 0xbc57ac4c, 0x9b00dbd8 }, common.Philox4x32.words(0, 0, 0));
    try testing.expectEqual(8, parsed.value.draw.len);
    for (parsed.value.draw) |input| {
        const probs = try fixture.loadTensor(f32, input.input);
        defer probs.deinit();
        try testing.expectEqualSlices(u8, std.mem.sliceAsBytes(input.probabilities), std.mem.sliceAsBytes(probs.data));
        const ids = try fixture.loadTensor(f32, input.file);
        defer ids.deinit();
        var candidates: std.ArrayList(common.Philox4x32.Candidate) = .empty;
        defer candidates.deinit(allocator);
        var top: usize = 0;
        for (probs.data, 0..) |p, id| {
            if (p <= 0) continue;
            const score = logf(p);
            if (candidates.items.len == 0 or score > candidates.items[top].score) top = candidates.items.len;
            try candidates.append(allocator, .{ .id = @intCast(id), .score = score });
        }
        std.mem.swap(common.Philox4x32.Candidate, &candidates.items[0], &candidates.items[top]);
        try testing.expectEqual(input.ids.len, ids.data.len);
        try testing.expectEqual(input.ids.len, input.steps[1] + 1 - input.steps[0]);
        for (input.ids, ids.data, input.steps[0]..) |expected, raw_id, step| {
            try testing.expectEqual(expected, @as(u32, @intFromFloat(raw_id)));
            try testing.expectEqual(expected, try common.Philox4x32.draw(@bitCast(input.seed), step, candidates.items));
        }
    }
}

test "Ruach sealed AR, Sound Flow velocity and VAE PCM fixture shape and digest" {
    const fixture = try fixtures();
    defer fixture.deinit();
    const ids = try fixture.loadTensor(i32, "ar_sealed_ids.bin");
    defer ids.deinit();
    try testing.expectEqualSlices(usize, &.{59}, ids.shape);
    try testing.expectEqual(@as(i32, qwen.EOD), ids.data[0]);
    try testing.expectEqual(@as(i32, qwen.MUSIC_END), ids.data[ids.data.len - 1]);
    const keys = try fixture.loadTensor(f16, "ar_sealed_kv_k.bin");
    defer keys.deinit();
    try testing.expectEqualSlices(usize, &.{ 38, 59, 8, 128 }, keys.shape);
    const vel = try fixture.loadTensor(f32, "nar_vel_t0_cpu.bin");
    defer vel.deinit();
    try testing.expectEqualSlices(usize, &.{ 16, 64 }, vel.shape);
    const pcm = try fixture.loadTensor(f32, "vae_t65_full_cpu.bin");
    defer pcm.deinit();
    try testing.expectEqualSlices(usize, &.{ 2, 65 * common.vae_hop_samples - common.vae_end_crop }, pcm.shape);
}

test "independent KV stream allocation and zero-copy C handoff" {
    const ctx = try metalContext();
    defer ctx.deinit();
    const config = common.YuE2Config.checkpoint;
    const rows = 59;
    const single_buffer = 38 * rows * 8 * 128 * @sizeOf(f16);
    var cache = try common.KvCache.init(ctx, config, .three_stream, rows);
    defer cache.deinit();
    try testing.expectEqual(6 * single_buffer, cache.residentBytes());
    const conditioned = cache.get(.C).?;
    conditioned.used_rows = rows;
    const k_handle = conditioned.k.handle;
    const v_handle = conditioned.v.handle;
    try testing.expect(k_handle != cache.get(.U).?.k.handle);
    try testing.expect(v_handle != cache.get(.S).?.v.handle);
    cache.drop(.U);
    cache.drop(.S);
    try testing.expectEqual(2 * single_buffer, cache.residentBytes());
    var sealed = cache.take(.C).?;
    defer sealed.deinit();
    try testing.expectEqual(0, cache.residentBytes());
    try testing.expectEqual(k_handle, sealed.k.handle);
    try testing.expectEqual(v_handle, sealed.v.handle);
    try testing.expectEqual(rows, sealed.used_rows);
    try testing.expectEqual(rows, sealed.capacity_rows);
    try testing.expectEqual(2048, sealed.rowBytes());
    var data: [3 * 64]f32 = @splat(0);
    try testing.expectEqual(3, (try common.Latents.init(&data)).frames());
    try testing.expectError(error.InvalidLatentShape, common.Latents.init(data[1..]));
}

fn gemmParity(ctx: metal.MetalCtx, comptime variant: gemm.Variant, m: u32, n: u32, k: u32, f32_bias: bool, offset: usize, flags: u32) !f64 {
    const Out = if (variant == .am_gemm_bf16_f32_nax or variant == .am_gemm_bf16_f32_decode) f32 else u16;
    const in_offset = offset;
    const out_offset = if (Out == f32) offset * 2 else offset;
    const bias_offset = if (f32_bias) offset * 2 else offset;
    const a_count = @as(usize, m) * k;
    const b_count = @as(usize, n) * k;
    const c_count = @as(usize, m) * n;
    var a = try ctx.allocShared(in_offset + @max(2, 2 * a_count) + 64);
    defer a.deinit();
    var b = try ctx.allocShared(in_offset + @max(2, 2 * b_count) + 64);
    defer b.deinit();
    var c = try ctx.allocShared(out_offset + @sizeOf(Out) * c_count + 64);
    defer c.deinit();
    const bias_size: usize = if (f32_bias) 4 else 2;
    var bias = try ctx.allocShared(bias_offset + bias_size * n + 64);
    defer bias.deinit();
    const as = try metal.BufferSlice.whole(&a).subslice(in_offset, 2 * a_count);
    const bs = try metal.BufferSlice.whole(&b).subslice(in_offset, 2 * b_count);
    const cs = try metal.BufferSlice.whole(&c).subslice(out_offset, @sizeOf(Out) * c_count);
    const ds = try metal.BufferSlice.whole(&bias).subslice(bias_offset, bias_size * n);
    const a_values = std.mem.bytesAsSlice(u16, a.bytes()[in_offset..][0..as.byte_len]);
    const b_values = std.mem.bytesAsSlice(u16, b.bytes()[in_offset..][0..bs.byte_len]);
    const c_values = std.mem.bytesAsSlice(Out, c.bytes()[out_offset..][0..cs.byte_len]);
    const bias_values = try allocator.alloc(f32, n);
    defer allocator.free(bias_values);
    @memset(a.bytes(), 0xff);
    @memset(b.bytes(), 0xff);
    @memset(c.bytes(), 0x7f);
    @memset(bias.bytes(), 0xff);
    var prng = std.Random.DefaultPrng.init(42);
    const rng = prng.random();
    for (a_values) |*x| x.* = gemm.bf16Bits(rng.float(f32) - 0.5);
    for (b_values) |*x| x.* = gemm.bf16Bits(rng.float(f32) - 0.5);
    for (bias_values, 0..) |*value, i| {
        const v = rng.float(f32) - 0.5;
        if (f32_bias) {
            std.mem.bytesAsSlice(f32, bias.bytes()[bias_offset..][0..ds.byte_len])[i] = v;
            value.* = v;
        } else {
            const bits = gemm.bf16Bits(v);
            std.mem.bytesAsSlice(u16, bias.bytes()[bias_offset..][0..ds.byte_len])[i] = bits;
            value.* = gemm.bf16Float(bits);
        }
    }
    const residual: f32 = 0.125;
    if (flags & gemm.residual != 0) {
        for (c_values) |*v| v.* = if (Out == f32) residual else gemm.bf16Bits(residual);
    }

    const kernel = try gemm.Kernel.load(ctx, variant);
    const p: gemm.Params = .{ .M = m, .N = n, .K = k, .flags = flags | if (f32_bias and flags & gemm.bias != 0) gemm.bias_f32 else 0 };
    try ctx.begin(false);
    errdefer ctx.discard();
    try gemm.dispatch(ctx, kernel, p, as, bs, cs, if (flags & gemm.bias != 0) ds else null);
    _ = try ctx.commitWait();

    for (c.bytes()[0..out_offset]) |v| try testing.expectEqual(@as(u8, 0x7f), v);
    for (c.bytes()[out_offset + cs.byte_len ..]) |v| try testing.expectEqual(@as(u8, 0x7f), v);
    var max_error: f64 = 0;
    for (c_values, 0..) |gpu, i| {
        const row = i / n;
        const col = i % n;
        var product: f64 = 0;
        for (a_values[row * k ..][0..k], b_values[col * k ..][0..k]) |x, y|
            product += @as(f64, gemm.bf16Float(x)) * @as(f64, gemm.bf16Float(y));
        const expected = product + (if (flags & gemm.bias != 0) @as(f64, bias_values[col]) else 0) +
            (if (flags & gemm.residual != 0) residual else 0);
        const actual = if (Out == f32) gpu else gemm.bf16Float(gpu);
        const abs_error = @abs(actual - expected);
        if (!std.math.isFinite(actual) or abs_error > (if (Out == f32) 3e-5 else 0.004 * @abs(expected) + 2e-6)) {
            std.debug.print("{t} M={d} N={d} K={d} offset={d} row={d} col={d} expected {d} got {d}\n", .{
                variant, m, n, k, offset, row, col, expected, actual,
            });
            return error.GemmParity;
        }
        max_error = @max(max_error, abs_error);
    }
    return max_error;
}

test "BF16 NAX and skinny GEMMs match CPU with bias, residual, tails, and slice offsets" {
    const ctx = try metalContext();
    defer ctx.deinit();
    inline for ([_]gemm.Variant{ .am_gemm_bf16_nax, .am_gemm_bf16_f32_nax, .am_gemm_bf16_decode, .am_gemm_bf16_f32_decode }) |variant| {
        const rows = if (variant.isDecode()) &[_]u32{ 1, 2, 3, 4 } else &[_]u32{ 1, 2, 3, 17, 64, 257 };
        var worst: f64 = 0;
        for (rows) |m| {
            for ([_]bool{ false, true }) |f32_bias| {
                const flags = gemm.bias | gemm.residual;
                worst = @max(worst, try gemmParity(ctx, variant, m, 69, 133, f32_bias, 2, flags));
                worst = @max(worst, try gemmParity(ctx, variant, m, 64, 128, f32_bias, 8, flags));
            }
        }
        worst = @max(worst, try gemmParity(ctx, variant, 1, 13, 0, false, 2, gemm.residual));
        worst = @max(worst, try gemmParity(ctx, variant, 4, 7, 1, false, 2, 0));
        std.debug.print("{t} max abs diff {e}\n", .{ variant, worst });
    }
}

test "BF16 GEMM dispatch rejects invalid shapes, bias and slices" {
    const ctx = try metalContext();
    defer ctx.deinit();
    const kernel = try gemm.Kernel.load(ctx, .am_gemm_bf16_decode);
    var buffer = try ctx.allocShared(64);
    defer buffer.deinit();
    const whole = metal.BufferSlice.whole(&buffer);
    const odd = try whole.subslice(1, 62);
    const short = try whole.subslice(2, 2);
    const p: gemm.Params = .{ .M = 3, .N = 3, .K = 3, .flags = 0 };
    try testing.expectError(error.InvalidGemmShape, gemm.dispatch(ctx, kernel, .{ .M = 5, .N = 1, .K = 1, .flags = 0 }, whole, whole, whole, null));
    try testing.expectError(error.MissingGemmBias, gemm.dispatch(ctx, kernel, .{ .M = 1, .N = 1, .K = 1, .flags = gemm.bias }, whole, whole, whole, null));
    try testing.expectError(error.MisalignedGemmSlice, gemm.dispatch(ctx, kernel, p, odd, whole, whole, null));
    try testing.expectError(error.GemmSliceOutOfBounds, gemm.dispatch(ctx, kernel, p, whole, short, whole, null));
}

test "warm BF16 NAX throughput and skinny weight bandwidth" {
    const ctx = try metalContext();
    defer ctx.deinit();
    for ([_]u32{ 2048, 257 }) |m| {
        const p: gemm.Params = .{ .M = m, .N = 6144, .K = 2048, .flags = 0 };
        std.debug.print("NAX M={d} N={d} K={d} {d:.3} TFLOP/s\n", .{ p.M, p.N, p.K, try gemm.benchmark(.am_gemm_bf16_nax, ctx, p) });
    }
    for ([_]u32{ 6144, 32769 }) |n| {
        for (1..4) |m| {
            const p: gemm.Params = .{ .M = @intCast(m), .N = n, .K = 2048, .flags = 0 };
            const ms = try gemm.benchmarkMilliseconds(.am_gemm_bf16_f32_decode, ctx, p);
            const bandwidth = @as(f64, @floatFromInt(2 * p.N * p.K)) / (ms * 1e6);
            std.debug.print("skinny M={d} N={d} K={d} {d:.3} GB/s\n", .{ p.M, p.N, p.K, bandwidth });
        }
    }
}

const TestGguf = struct {
    bytes: std.ArrayList(u8) = .empty,

    fn int(self: *TestGguf, comptime T: type, value: T) !void {
        var bytes: [@sizeOf(T)]u8 = undefined;
        std.mem.writeInt(T, &bytes, value, .little);
        try self.bytes.appendSlice(allocator, &bytes);
    }

    fn string(self: *TestGguf, value: []const u8) !void {
        try self.int(u64, value.len);
        try self.bytes.appendSlice(allocator, value);
    }

    fn key(self: *TestGguf, name: []const u8, kind: gguf.Kind) !void {
        try self.string(name);
        try self.int(u32, @backingInt(kind));
    }

    fn tensor(self: *TestGguf, name: []const u8, dtype: gguf.DType, ggml_shape: []const u64, offset: u64) !void {
        try self.string(name);
        try self.int(u32, @intCast(ggml_shape.len));
        for (ggml_shape) |dim| try self.int(u64, dim);
        try self.int(u32, @backingInt(dtype));
        try self.int(u64, offset);
    }
};

test "GGUF v3 alignment, scalar widths, arrays, and malformed regions" {
    var sample: TestGguf = .{};
    defer sample.bytes.deinit(allocator);
    try sample.bytes.appendSlice(allocator, "GGUF");
    try sample.int(u32, 3);
    try sample.int(u64, 2);
    try sample.int(u64, 14);
    try sample.key("general.alignment", .uint32);
    try sample.int(u32, 64);
    try sample.key("uint8", .uint8);
    try sample.int(u8, 253);
    try sample.key("int8", .int8);
    try sample.int(i8, -12);
    try sample.key("uint16", .uint16);
    try sample.int(u16, 65200);
    try sample.key("int16", .int16);
    try sample.int(i16, -31000);
    try sample.key("int32", .int32);
    try sample.int(i32, -1234567);
    try sample.key("float32", .float32);
    try sample.int(u32, @bitCast(@as(f32, 0.625)));
    try sample.key("bool", .bool);
    const bool_offset = sample.bytes.items.len;
    try sample.int(u8, 1);
    try sample.key("string", .string);
    try sample.string("café");
    try sample.key("uint64", .uint64);
    try sample.int(u64, 0xf000000012345678);
    try sample.key("int64", .int64);
    try sample.int(i64, -0x1234567890123);
    try sample.key("float64", .float64);
    try sample.int(u64, @bitCast(@as(f64, -0.03125)));
    try sample.key("strings", .array);
    try sample.int(u32, @backingInt(gguf.Kind.string));
    const array_count_offset = sample.bytes.items.len;
    try sample.int(u64, 2);
    try sample.string("");
    try sample.string("🎸");
    try sample.key("ints", .array);
    try sample.int(u32, @backingInt(gguf.Kind.int32));
    try sample.int(u64, 2);
    try sample.int(i32, -22);
    try sample.int(i32, 900);

    // Out-of-order tensor descriptors still resolve offsets relative to data_start.
    try sample.tensor("out", .f32, &.{ 3, 2 }, 64);
    const out_offset = sample.bytes.items.len - 8;
    const dim_offset = sample.bytes.items.len - 20;
    try sample.tensor("in", .bf16, &.{4}, 0);
    const alignment: std.mem.Alignment = .@"64";
    const data_start = alignment.forward(sample.bytes.items.len);
    try sample.bytes.appendNTimes(allocator, 0, data_start - sample.bytes.items.len + 64 + 24);
    sample.bytes.items[data_start] = 0xbf;
    sample.bytes.items[data_start + 64] = 0x12;

    var tmp = testing.tmpDir(.{});
    defer tmp.cleanup();
    const io = testing.io;
    try tmp.dir.writeFile(io, .{ .sub_path = "test.gguf", .data = sample.bytes.items });
    const path = try tmp.dir.realPathFileAlloc(io, "test.gguf", allocator);
    defer allocator.free(path);
    {
        var file = try gguf.GgufFile.open(allocator, path);
        defer file.deinit();
        try testing.expectEqual(data_start, file.data_start);
        try testing.expectEqual(64, file.alignment);
        try testing.expectEqual(@as(?u8, 253), file.getValue("uint8", .uint8));
        try testing.expectEqual(@as(?i8, -12), file.getValue("int8", .int8));
        try testing.expectEqual(@as(?u16, 65200), file.getValue("uint16", .uint16));
        try testing.expectEqual(@as(?i16, -31000), file.getValue("int16", .int16));
        try testing.expectEqual(@as(?i32, -1234567), file.getValue("int32", .int32));
        try testing.expectEqual(@as(?f32, 0.625), file.getValue("float32", .float32));
        try testing.expectEqual(@as(?bool, true), file.getValue("bool", .bool));
        try testing.expectEqualStrings("café", file.getValue("string", .string).?);
        try testing.expectEqual(@as(?u64, 0xf000000012345678), file.getValue("uint64", .uint64));
        try testing.expectEqual(@as(?i64, -0x1234567890123), file.getValue("int64", .int64));
        try testing.expectEqual(@as(?f64, -0.03125), file.getValue("float64", .float64));
        var strings = file.getValue("strings", .array).?.iterator();
        try testing.expectEqualStrings("", strings.next().?.string);
        try testing.expectEqualStrings("🎸", strings.next().?.string);
        try testing.expect(strings.next() == null);
        var ints = file.getValue("ints", .array).?.iterator();
        try testing.expectEqual(-22, ints.next().?.int32);
        try testing.expectEqual(900, ints.next().?.int32);
        try testing.expect(ints.next() == null);
        const out = file.get("out").?;
        try testing.expectEqualSlices(usize, &.{ 2, 3 }, out.dimensions());
        try testing.expectEqual(@as(u8, 0x12), file.getBytes("out").?[0]);
        try testing.expectEqual(@as(u8, 0xbf), file.getBytes("in").?[0]);
    }

    const Mutation = struct { offset: usize, value: u8, expected: anyerror };
    for ([_]Mutation{
        .{ .offset = 4, .value = 2, .expected = error.InvalidGguf },
        .{ .offset = bool_offset, .value = 2, .expected = error.InvalidGguf },
        .{ .offset = array_count_offset + 7, .value = 0x80, .expected = error.InvalidGguf },
        .{ .offset = out_offset, .value = 0, .expected = error.InvalidGguf },
        .{ .offset = out_offset, .value = 65, .expected = error.InvalidGguf },
        .{ .offset = dim_offset + 7, .value = 0x80, .expected = error.Overflow },
    }) |mutation| {
        const original = sample.bytes.items[mutation.offset];
        sample.bytes.items[mutation.offset] = mutation.value;
        try tmp.dir.writeFile(io, .{ .sub_path = "test.gguf", .data = sample.bytes.items });
        try testing.expectError(mutation.expected, gguf.GgufFile.open(allocator, path));
        sample.bytes.items[mutation.offset] = original;
    }
    for ([_]usize{ 23, bool_offset, array_count_offset + 2, data_start - 1, sample.bytes.items.len - 1 }) |len| {
        try tmp.dir.writeFile(io, .{ .sub_path = "test.gguf", .data = sample.bytes.items[0..len] });
        try testing.expectError(error.InvalidGguf, gguf.GgufFile.open(allocator, path));
    }
}

test "Q8 GGUF sizes each 32-element block and rejects partial rows" {
    var tmp = testing.tmpDir(.{});
    defer tmp.cleanup();
    for ([_]u64{ 32, 16 }) |k| {
        var sample: TestGguf = .{};
        defer sample.bytes.deinit(allocator);
        try sample.bytes.appendSlice(allocator, "GGUF");
        try sample.int(u32, 3);
        try sample.int(u64, 1);
        try sample.int(u64, 0);
        try sample.tensor("matrix", .q8_0, &.{ k, 2 }, 0);
        const end = std.mem.alignForward(usize, sample.bytes.items.len, 32) + 68;
        try sample.bytes.appendNTimes(allocator, 0, end - sample.bytes.items.len);
        try tmp.dir.writeFile(testing.io, .{ .sub_path = "q.gguf", .data = sample.bytes.items });
        const path = try tmp.dir.realPathFileAlloc(testing.io, "q.gguf", allocator);
        defer allocator.free(path);
        if (k == 32) {
            var file = try gguf.GgufFile.open(allocator, path);
            try testing.expectEqual(68, file.get("matrix").?.byte_len);
            file.deinit();
            try tmp.dir.writeFile(testing.io, .{ .sub_path = "q.gguf", .data = sample.bytes.items[0 .. end - 1] });
        }
        try testing.expectError(error.InvalidGguf, gguf.GgufFile.open(allocator, path));
    }
}
