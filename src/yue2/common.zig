//! Shared YuE2 checkpoint, cache, latent, and RNG contracts.
const std = @import("std");
const gguf = @import("../gguf.zig");
const metal = @import("../metal.zig");
const prompt = @import("../qwen_bpe.zig");

pub const q8_file = "YuE2-RS-FTW-4.6B-Q8_0.gguf";
pub const backbone_file = "YuE2-RS-FTW-4.6B-BF16.gguf";
pub const vae_file = "YuE2-VAE-RS-x3_v1-F32.gguf";
pub const latent_channels = 64;
pub const vae_hop_samples = 1920;
pub const vae_end_crop = 64;

pub const YuE2Config = struct {
    hidden_size: usize,
    num_hidden_layers: usize,
    num_attention_heads: usize,
    num_key_value_heads: usize,
    head_dim: usize,
    intermediate_size: usize,
    vocab_size: usize,
    rms_norm_eps: f32,
    rope_theta: f32,
    max_position_embeddings: usize,
    latent_dim: usize,
    timestep_shift: f32,

    pub const checkpoint: YuE2Config = .{
        .hidden_size = 2048,
        .num_hidden_layers = 38,
        .num_attention_heads = 16,
        .num_key_value_heads = 8,
        .head_dim = 128,
        .intermediate_size = 6144,
        .vocab_size = 184704,
        .rms_norm_eps = 1e-6,
        .rope_theta = 1000000,
        .max_position_embeddings = 24576,
        .latent_dim = latent_channels,
        .timestep_shift = 1,
    };

    pub fn parse(allocator: std.mem.Allocator, file: *const gguf.GgufFile) !YuE2Config {
        try requireArchitecture(file, "yue2");
        const json = file.getValue("yue2.config_json", .string) orelse return error.MissingYue2Config;
        const parsed = try std.json.parseFromSlice(YuE2Config, allocator, json, .{ .ignore_unknown_fields = true });
        defer parsed.deinit();
        return parsed.value;
    }
};

pub const VaeConfig = struct {
    latent_channels: u32,
    sampling_rate: u32,
    upsampling_ratios: [6]u32,
    decoder_pre_units: u32,
    decoder_extra_units: u32,
    halo_frames: u32,

    pub const checkpoint: VaeConfig = .{
        .latent_channels = 64,
        .sampling_rate = 48000,
        .upsampling_ratios = .{ 6, 5, 4, 4, 2, 2 },
        .decoder_pre_units = 3,
        .decoder_extra_units = 3,
        .halo_frames = 60,
    };

    pub fn parse(file: *const gguf.GgufFile) !VaeConfig {
        try requireArchitecture(file, "yue2-vae");
        const strides = file.getValue("yue2-vae.upsampling_ratios", .array) orelse return error.MissingYue2Config;
        if (strides.kind != .int32 or strides.count != checkpoint.upsampling_ratios.len or
            !(file.getValue("yue2-vae.weights_f32", .bool) orelse false)) return error.InvalidYue2Config;
        var iter = strides.iterator();
        var ratios: [6]u32 = undefined;
        for (&ratios) |*value| {
            const stride = iter.next().?.int32;
            if (stride <= 0) return error.InvalidYue2Config;
            value.* = @intCast(stride);
        }
        return .{
            .latent_channels = file.getValue("yue2-vae.latent_channels", .uint32) orelse return error.MissingYue2Config,
            .sampling_rate = file.getValue("yue2-vae.sampling_rate", .uint32) orelse return error.MissingYue2Config,
            .upsampling_ratios = ratios,
            .decoder_pre_units = file.getValue("yue2-vae.decoder_pre_units", .uint32) orelse return error.MissingYue2Config,
            .decoder_extra_units = file.getValue("yue2-vae.decoder_extra_units", .uint32) orelse return error.MissingYue2Config,
            .halo_frames = file.getValue("yue2-vae.halo_frames", .uint32) orelse return error.MissingYue2Config,
        };
    }
};

fn requireArchitecture(file: *const gguf.GgufFile, expected: []const u8) !void {
    const actual = file.getValue("general.architecture", .string) orelse return error.MissingYue2Config;
    if (!std.mem.eql(u8, actual, expected)) return error.InvalidYue2Config;
}

pub fn arWeight(name: []const u8) bool {
    const eql = std.mem.eql;
    const startsWith = std.mem.startsWith;
    return eql(u8, name, "model.embed_tokens.weight") or eql(u8, name, "lm_head.weight") or
        eql(u8, name, "model.norm.weight") or
        (startsWith(u8, name, "model.layers.") and std.mem.indexOf(u8, name, ".nar_") == null);
}

pub fn flowWeight(name: []const u8) bool {
    const startsWith = std.mem.startsWith;
    return std.mem.eql(u8, name, "model.norm.weight") or startsWith(u8, name, "vae2llm.") or
        startsWith(u8, name, "llm2vae.") or startsWith(u8, name, "time_embedder.") or
        (startsWith(u8, name, "model.layers.") and std.mem.indexOf(u8, name, ".nar_") != null);
}

fn requireTensor(file: *const gguf.GgufFile, name: []const u8, dtype: gguf.DType, shape: []const usize) !void {
    const tensor = file.get(name) orelse return error.MissingYue2Weight;
    if (tensor.dtype != dtype) return error.InvalidYue2WeightType;
    if (!std.mem.eql(usize, tensor.dimensions(), shape)) return error.InvalidYue2WeightShape;
}

pub fn validateBackbone(file: *const gguf.GgufFile, config: YuE2Config) !void {
    try requireArchitecture(file, "yue2");
    if (!std.meta.eql(config, YuE2Config.checkpoint)) return error.InvalidYue2Config;
    if (file.tensors.count() != 847) return error.InvalidYue2WeightCount;
    const matrix = (file.get("lm_head.weight") orelse return error.MissingYue2Weight).dtype;
    if (matrix != .bf16 and matrix != .q8_0) return error.InvalidYue2WeightType;
    const vector: gguf.DType = if (matrix == .q8_0) .f32 else .bf16;
    const h = config.hidden_size;
    const q = config.num_attention_heads * config.head_dim;
    const kv = config.num_key_value_heads * config.head_dim;
    const ff = config.intermediate_size;
    const z = config.latent_dim;
    const LayerWeight = struct { []const u8, []const usize };
    const head_dim = config.head_dim;
    const shared_layer_specs = [_]LayerWeight{
        .{ "mlp.down_proj.weight", &.{ h, ff } },
        .{ "mlp.gate_proj.weight", &.{ ff, h } },
        .{ "mlp.up_proj.weight", &.{ ff, h } },
        .{ "self_attn.k_norm.weight", &.{head_dim} },
        .{ "self_attn.q_norm.weight", &.{head_dim} },
        .{ "self_attn.k_proj.weight", &.{ kv, h } },
        .{ "self_attn.v_proj.weight", &.{ kv, h } },
        .{ "self_attn.q_proj.weight", &.{ q, h } },
        .{ "self_attn.o_proj.weight", &.{ h, q } },
        .{ "input_layernorm.weight", &.{h} },
    };
    var name_buf: [128]u8 = undefined;
    for (0..config.num_hidden_layers) |layer| {
        for (shared_layer_specs) |spec| {
            for ([_][]const u8{ "", "nar_" }) |prefix| {
                const name = try std.fmt.bufPrint(&name_buf, "model.layers.{d}.{s}{s}", .{ layer, prefix, spec[0] });
                try requireTensor(file, name, if (spec[1].len == 1) vector else matrix, spec[1]);
            }
        }
        for ([_][]const u8{ "post_attention_layernorm.weight", "nar_pre_mlp_layernorm.weight" }) |suffix| {
            const name = try std.fmt.bufPrint(&name_buf, "model.layers.{d}.{s}", .{ layer, suffix });
            try requireTensor(file, name, vector, &.{h});
        }
    }
    const top_specs = [_]LayerWeight{
        .{ "lm_head.weight", &.{ config.vocab_size, h } },
        .{ "model.embed_tokens.weight", &.{ config.vocab_size, h } },
        .{ "model.norm.weight", &.{h} },
        .{ "vae2llm.weight", &.{ h, z } },
        .{ "vae2llm.bias", &.{h} },
        .{ "llm2vae.weight", &.{ z, h } },
        .{ "llm2vae.bias", &.{z} },
        .{ "time_embedder.mlp.0.weight", &.{ h, 256 } },
        .{ "time_embedder.mlp.0.bias", &.{h} },
        .{ "time_embedder.mlp.2.weight", &.{ h, h } },
        .{ "time_embedder.mlp.2.bias", &.{h} },
    };
    for (top_specs) |spec| try requireTensor(file, spec[0], if (spec[1].len == 1) vector else matrix, spec[1]);
}

fn vaeConv(file: *const gguf.GgufFile, prefix: []const u8, shape: [3]usize, bias_channels: ?usize) !void {
    var buf: [128]u8 = undefined;
    try requireTensor(file, try std.fmt.bufPrint(&buf, "{s}.weight_v", .{prefix}), .f32, &shape);
    try requireTensor(file, try std.fmt.bufPrint(&buf, "{s}.weight_g", .{prefix}), .f32, &.{ shape[0], 1, 1 });
    if (bias_channels) |channels|
        try requireTensor(file, try std.fmt.bufPrint(&buf, "{s}.bias", .{prefix}), .f32, &.{channels});
}

fn vaeSnake(file: *const gguf.GgufFile, prefix: []const u8, channels: usize) !void {
    var buf: [128]u8 = undefined;
    for ([_][]const u8{ "alpha", "beta" }) |suffix|
        try requireTensor(file, try std.fmt.bufPrint(&buf, "{s}.{s}", .{ prefix, suffix }), .f32, &.{channels});
}

fn vaeResidual(file: *const gguf.GgufFile, prefix: []const u8, channels: usize) !void {
    var buf: [128]u8 = undefined;
    try vaeConv(file, try std.fmt.bufPrint(&buf, "{s}.conv1", .{prefix}), .{ channels, channels, 7 }, channels);
    try vaeConv(file, try std.fmt.bufPrint(&buf, "{s}.conv2", .{prefix}), .{ channels, channels, 1 }, channels);
    try vaeSnake(file, try std.fmt.bufPrint(&buf, "{s}.snake1", .{prefix}), channels);
    try vaeSnake(file, try std.fmt.bufPrint(&buf, "{s}.snake2", .{prefix}), channels);
}

pub fn validateVae(file: *const gguf.GgufFile, config: VaeConfig) !void {
    try requireArchitecture(file, "yue2-vae");
    if (!std.meta.eql(config, VaeConfig.checkpoint)) return error.InvalidYue2Config;
    if (file.tensors.count() != 427) return error.InvalidYue2WeightCount;
    var width: usize = 2048;
    var buf: [128]u8 = undefined;
    try vaeConv(file, "decoder.conv1", .{ width, config.latent_channels, 7 }, width);
    for (0..config.decoder_pre_units) |unit|
        try vaeResidual(file, try std.fmt.bufPrint(&buf, "decoder.pre.{d}", .{unit}), width);
    const widths = [_]usize{ 1024, 512, 256, 128, 64, 64 };
    for (config.upsampling_ratios, widths, 0..) |stride, next, block| {
        try vaeSnake(file, try std.fmt.bufPrint(&buf, "decoder.block.{d}.snake1", .{block}), width);
        try vaeConv(file, try std.fmt.bufPrint(&buf, "decoder.block.{d}.conv_t1", .{block}), .{ width, next, 2 * stride }, next);
        for (1..4 + config.decoder_extra_units) |unit|
            try vaeResidual(file, try std.fmt.bufPrint(&buf, "decoder.block.{d}.res_unit{d}", .{ block, unit }), next);
        width = next;
    }
    try vaeSnake(file, "decoder.snake1", width);
    try vaeConv(file, "decoder.conv2", .{ 2, width, 7 }, null);
}

/// Independent F16 K and V buffers, with `[layer, capacity row, KV head, head dim]` layout.
pub const KvStream = struct {
    k: metal.MetalBuf,
    v: metal.MetalBuf,
    num_layers: usize,
    capacity_rows: usize,
    num_kv_heads: usize,
    head_dim: usize,
    used_rows: usize = 0,

    pub fn init(ctx: metal.MetalCtx, config: YuE2Config, capacity_rows: usize) !KvStream {
        if (capacity_rows == 0 or capacity_rows > config.max_position_embeddings or
            config.num_hidden_layers == 0 or config.num_key_value_heads == 0 or config.head_dim == 0)
            return error.InvalidKvShape;
        var bytes: usize = @sizeOf(f16);
        for ([_]usize{ config.num_hidden_layers, capacity_rows, config.num_key_value_heads, config.head_dim }) |dim|
            bytes = try std.math.mul(usize, bytes, dim);
        _ = try std.math.mul(usize, bytes, 2);
        const k = try ctx.allocShared(bytes);
        errdefer k.deinit();
        return .{
            .k = k,
            .v = try ctx.allocShared(bytes),
            .num_layers = config.num_hidden_layers,
            .capacity_rows = capacity_rows,
            .num_kv_heads = config.num_key_value_heads,
            .head_dim = config.head_dim,
        };
    }

    pub fn rowBytes(self: KvStream) usize {
        return self.num_kv_heads * self.head_dim * @sizeOf(f16);
    }

    pub fn residentBytes(self: KvStream) usize {
        return self.k.len() + self.v.len();
    }

    pub fn deinit(self: *KvStream) void {
        self.k.deinit();
        self.v.deinit();
        self.* = undefined;
    }
};

/// Owns the active branches. Wait for outstanding GPU work before releasing a
/// stream or moving it out, and recreate borrowed slices after moving it.
pub const KvCache = struct {
    streams: [3]?KvStream = @splat(null),

    pub fn init(ctx: metal.MetalCtx, config: YuE2Config, mode: prompt.CfgMode, capacity_rows: usize) !KvCache {
        var self: KvCache = .{};
        errdefer self.deinit();
        for (mode.branches()) |branch| self.streams[@backingInt(branch)] = try KvStream.init(ctx, config, capacity_rows);
        return self;
    }

    pub fn get(self: *KvCache, branch: prompt.Branch) ?*KvStream {
        return if (self.streams[@backingInt(branch)]) |*stream| stream else null;
    }

    /// Transfers ownership of both buffers with no data copy.
    pub fn take(self: *KvCache, branch: prompt.Branch) ?KvStream {
        const slot = &self.streams[@backingInt(branch)];
        const stream = slot.*;
        slot.* = null;
        return stream;
    }

    pub fn drop(self: *KvCache, branch: prompt.Branch) void {
        if (self.take(branch)) |owned| {
            var stream = owned;
            stream.deinit();
        }
    }

    pub fn residentBytes(self: KvCache) usize {
        var bytes: usize = 0;
        for (self.streams) |slot| if (slot) |stream| {
            bytes += stream.residentBytes();
        };
        return bytes;
    }

    pub fn deinit(self: *KvCache) void {
        for (&self.streams) |*slot| {
            if (slot.*) |*stream| stream.deinit();
            slot.* = null;
        }
    }
};

/// Borrowed contiguous F32 latent values, time-major `[T, 64]`.
pub const Latents = struct {
    values: []f32,

    pub fn init(values: []f32) !Latents {
        if (values.len % latent_channels != 0) return error.InvalidLatentShape;
        return .{ .values = values };
    }

    pub fn frames(self: Latents) usize {
        return self.values.len / latent_channels;
    }
};

// Resolve Darwin libm past the executable, where Zig can provide compiler-rt
// implementations of the same symbols with different rounding.
pub fn systemMath(comptime F: type, symbol: [:0]const u8) !*const F {
    const rtld_next: *anyopaque = @ptrFromInt(std.math.maxInt(usize));
    return @ptrCast(@alignCast(std.c.dlsym(rtld_next, symbol) orelse return error.SystemMathUnavailable));
}

const LogF32 = fn (f32) callconv(.c) f32;
const ExpF64 = fn (f64) callconv(.c) f64;

// Apple Clang fuses the reference's sinf/cosf pair into this libSystem call.
const SinCos = extern struct { sin: f32, cos: f32 };
extern "c" fn __sincosf_stret(f32) SinCos;

pub const Philox4x32 = struct {
    pub const Candidate = extern struct { id: u32, score: f32 };

    pub fn words(seed: u64, step: u64, token_id: u32) [4]u32 {
        var key: [2]u32 = .{ @truncate(seed), @truncate(seed >> 32) };
        var ctr: [4]u32 = .{ @truncate(step), @truncate(step >> 32), token_id, 0 };
        for (0..10) |_| {
            const a = @as(u64, ctr[0]) * 0xd2511f53;
            const b = @as(u64, ctr[2]) * 0xcd9e8d57;
            ctr = .{
                @as(u32, @truncate(b >> 32)) ^ ctr[1] ^ key[0], @truncate(b),
                @as(u32, @truncate(a >> 32)) ^ ctr[3] ^ key[1], @truncate(a),
            };
            key[0] +%= 0x9e3779b9;
            key[1] +%= 0xbb67ae85;
        }
        return ctr;
    }

    pub fn uniform(word: u32) f32 {
        @setFloatMode(.strict);
        return @as(f32, @floatFromInt(word)) * 0x1p-32 + 0x1p-33;
    }

    /// Candidates have finite scores with the maximum first, in traversal
    /// order. A strict comparison preserves the first winning candidate.
    pub fn draw(seed: u64, step: u64, candidates: []const Candidate) !u32 {
        @setFloatMode(.strict);
        if (candidates.len == 0) return error.EmptyDistribution;
        const log = try systemMath(LogF32, "logf");
        const exp = try systemMath(ExpF64, "exp");
        const top = candidates[0].score;
        var sum: f64 = 0;
        for (candidates) |candidate| {
            const delta: f32 = candidate.score - top;
            sum += exp(delta);
        }
        var best = candidates[0].id;
        var best_ratio: f32 = -1;
        for (candidates) |candidate| {
            const delta: f32 = candidate.score - top;
            const p: f32 = @floatCast(exp(delta) / sum);
            const ratio = p / -log(uniform(words(seed, step, candidate.id)[0]));
            if (ratio > best_ratio) {
                best_ratio = ratio;
                best = candidate.id;
            }
        }
        return best;
    }
};

pub const TorchCpuRandn = struct {
    state: [624]u32,
    index: usize = 624,

    pub fn init(seed: u64) TorchCpuRandn {
        var self: TorchCpuRandn = .{ .state = undefined };
        self.state[0] = @truncate(seed);
        for (1..self.state.len) |i| {
            const prev = self.state[i - 1];
            self.state[i] = 1812433253 *% (prev ^ (prev >> 30)) +% @as(u32, @intCast(i));
        }
        return self;
    }

    fn next(self: *TorchCpuRandn) u32 {
        if (self.index == self.state.len) {
            for (0..self.state.len) |i| {
                const mix = (self.state[i] & 0x80000000) | (self.state[(i + 1) % 624] & 0x7fffffff);
                const twist: u32 = if (mix & 1 != 0) 0x9908b0df else 0;
                self.state[i] = self.state[(i + 397) % 624] ^ (mix >> 1) ^ twist;
            }
            self.index = 0;
        }
        var word = self.state[self.index];
        self.index += 1;
        word ^= word >> 11;
        word ^= (word << 7) & 0x9d2c5680;
        word ^= (word << 15) & 0xefc60000;
        return word ^ (word >> 18);
    }

    pub fn uniform(self: *TorchCpuRandn) f32 {
        return @as(f32, @floatFromInt(self.next() & 0xffffff)) * 0x1p-24;
    }

    fn normalBlock(data: *[16]f32, log: *const LogF32) void {
        @setFloatMode(.strict);
        for (0..8) |i| {
            const radius = @sqrt(-2 * log(1 - data[i]));
            const theta: f32 = @floatCast(2 * std.math.pi * @as(f64, data[i + 8]));
            const trig = __sincosf_stret(theta);
            data[i] = radius * trig.cos;
            data[i + 8] = radius * trig.sin;
        }
    }

    pub fn fill(self: *TorchCpuRandn, out: []f32) !void {
        if (out.len < 16) return error.InvalidNoiseLength;
        const log = try systemMath(LogF32, "logf");
        for (out) |*value| value.* = self.uniform();
        const bulk = out.len - out.len % 16;
        var offset: usize = 0;
        while (offset < bulk) : (offset += 16) normalBlock(out[offset..][0..16], log);
        if (bulk != out.len) {
            const tail = out[out.len - 16 ..][0..16];
            for (tail) |*value| value.* = self.uniform();
            normalBlock(tail, log);
        }
    }
};
