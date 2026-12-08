//! YuE2 score and music causal tower. A successful call leaves Metal idle and
//! advances each input stream by its own committed token count.
const std = @import("std");
const metal = @import("../metal.zig");
const gguf = @import("../gguf.zig");
const gemm = @import("../gemm.zig");
const abi = @import("kernel_abi");
const common = @import("common.zig");
const prompt = @import("../qwen_bpe.zig");

const config = common.YuE2Config.checkpoint;
const hidden = abi.AM_YUE2_AR_HIDDEN;
const head_dim = abi.AM_YUE2_AR_HEAD_DIM;
const q_heads = abi.AM_YUE2_AR_Q_HEADS;
const kv_heads = abi.AM_YUE2_AR_KV_HEADS;
const kv_width = kv_heads * head_dim;
const ff_width = abi.AM_YUE2_AR_FF;
const thread_count = 128;
const split_rows: usize = abi.AM_YUE2_AR_SPLIT_ROWS;
const max_splits = config.max_position_embeddings / split_rows;
const partial_bytes = q_heads * max_splits * abi.AM_YUE2_AR_PARTIAL_WIDTH * @sizeOf(f32);

pub const VocabWindow = struct {
    start: u32,
    end: u32,

    pub const full: VocabWindow = .{ .start = 0, .end = config.vocab_size };
    pub const score: VocabWindow = .{ .start = 0, .end = prompt.ABC_END + 1 };
    pub const music: VocabWindow = .{ .start = prompt.MUSIC_END, .end = prompt.MUSIC_CODE_BASE + prompt.MUSIC_CODE_COUNT };

    pub fn len(self: VocabWindow) u32 {
        return self.end - self.start;
    }
};

pub const DecodeInput = struct {
    stream: *common.KvStream,
    token: u32,
};

const Layer = struct {
    input_norm: metal.BufferSlice,
    q: metal.BufferSlice,
    k: metal.BufferSlice,
    v: metal.BufferSlice,
    q_norm: metal.BufferSlice,
    k_norm: metal.BufferSlice,
    o: metal.BufferSlice,
    post_norm: metal.BufferSlice,
    gate: metal.BufferSlice,
    up: metal.BufferSlice,
    down: metal.BufferSlice,

    fn load(arena: *gguf.MetalArena, layer: usize) !Layer {
        const suffixes = .{
            "input_layernorm",  "self_attn.q_proj", "self_attn.k_proj", "self_attn.v_proj",
            "self_attn.q_norm", "self_attn.k_norm", "self_attn.o_proj", "post_attention_layernorm",
            "mlp.gate_proj",    "mlp.up_proj",      "mlp.down_proj",
        };
        var result: Layer = undefined;
        var name: [128]u8 = undefined;
        inline for (comptime std.meta.fieldNames(Layer), suffixes) |field, suffix| {
            const key = try std.fmt.bufPrint(&name, "model.layers.{d}.{s}.weight", .{ layer, suffix });
            @field(result, field) = arena.getSlice(key) orelse return error.MissingYue2Weight;
        }
        return result;
    }
};

const Kernels = struct {
    qkv: metal.KernelId,
    embed: metal.KernelId,
    norm: metal.KernelId,
    rope_cache: metal.KernelId,
    prefill_attention: metal.KernelId,
    split_attention: metal.KernelId,
    merge_attention: metal.KernelId,
    swiglu: metal.KernelId,
    gate_up: metal.KernelId,

    fn load(ctx: metal.MetalCtx, quantized: bool) !Kernels {
        var self: Kernels = undefined;
        inline for (comptime std.meta.fieldNames(Kernels)) |field| {
            const has_q8 = comptime std.mem.eql(u8, field, "embed") or std.mem.eql(u8, field, "qkv") or std.mem.eql(u8, field, "gate_up");
            @field(self, field) = try ctx.getKernel(if (has_q8 and quantized) "am_yue2_ar_q8_" ++ field else "am_yue2_ar_" ++ field);
        }
        return self;
    }
};

const Scratch = struct {
    rows: usize,
    ids: metal.MetalBuf,
    state: metal.MetalBuf,
    input_bf16: metal.MetalBuf,
    q: metal.MetalBuf,
    k: metal.MetalBuf,
    v: metal.MetalBuf,
    q_rot: metal.MetalBuf,
    gate: metal.MetalBuf,
    up: metal.MetalBuf,
    ff: metal.MetalBuf,

    fn init(ctx: metal.MetalCtx, rows: usize) !Scratch {
        const row_bytes = .{
            .ids = @sizeOf(u32),
            .state = hidden * @sizeOf(f32),
            .input_bf16 = hidden * @sizeOf(u16),
            .q = hidden * @sizeOf(u16),
            .k = kv_width * @sizeOf(u16),
            .v = kv_width * @sizeOf(u16),
            .q_rot = hidden * @sizeOf(f32),
            .gate = ff_width * @sizeOf(f32),
            .up = ff_width * @sizeOf(f32),
            .ff = ff_width * @sizeOf(u16),
        };
        var self: Scratch = undefined;
        self.rows = rows;
        var initialized: usize = 0;
        errdefer self.release(initialized);
        inline for (comptime std.meta.fieldNames(Scratch)[1..]) |field| {
            @field(self, field) = try ctx.allocShared(rows * @field(row_bytes, field));
            initialized += 1;
        }
        return self;
    }

    fn release(self: Scratch, initialized: usize) void {
        inline for (comptime std.meta.fieldNames(Scratch)[1..], 0..) |field, i|
            if (i < initialized) @field(self, field).deinit();
    }

    fn deinit(self: Scratch) void {
        self.release(comptime std.meta.fieldNames(Scratch).len - 1);
    }
};

/// Owns the AR weight arena and reusable scratch. Use one operation at a time
/// on this engine and its Metal context. The tokenizer borrows the GGUF map.
pub const Engine = struct {
    allocator: std.mem.Allocator,
    ctx: metal.MetalCtx,
    weights: gguf.GgufWeightBundle,
    tokenizer: prompt.Tokenizer,
    owns_tokenizer: bool,
    layers: [config.num_hidden_layers]Layer,
    embed_weight: metal.BufferSlice,
    norm_weight: metal.BufferSlice,
    head_weight: metal.BufferSlice,
    kernels: Kernels,
    q8: ?gemm.Q8Projections,
    nax: gemm.Kernel,
    skinny: gemm.Kernel,
    qkv_nax: gemm.Kernel,
    partial: metal.MetalBuf,
    logits: metal.MetalBuf,
    scratch: Scratch,
    last_gpu_ms: f64 = 0,
    gpu_ms: f64 = 0,
    forwards: u64 = 0,

    pub fn init(allocator: std.mem.Allocator, ctx: metal.MetalCtx, path: []const u8) !*Engine {
        return initWithTokenizer(allocator, ctx, path, null);
    }

    /// The caller keeps the tokenizer and its backing GGUF alive.
    pub fn initWithTokenizer(allocator: std.mem.Allocator, ctx: metal.MetalCtx, path: []const u8, tokenizer: ?*const prompt.Tokenizer) !*Engine {
        const self = try allocator.create(Engine);
        errdefer allocator.destroy(self);
        self.allocator = allocator;
        self.ctx = ctx;
        self.weights = try gguf.GgufWeightBundle.open(allocator, path);
        errdefer self.weights.deinit();
        try common.validateBackbone(&self.weights.file, try common.YuE2Config.parse(allocator, &self.weights.file));
        self.owns_tokenizer = tokenizer == null;
        self.tokenizer = if (tokenizer) |borrowed| borrowed.* else try prompt.Tokenizer.init(allocator, &self.weights.file);
        errdefer if (self.owns_tokenizer) self.tokenizer.deinit();
        const quantized = self.weights.file.get("lm_head.weight").?.dtype == .q8_0;
        try self.weights.uploadLayout(ctx, common.arWeight, if (quantized) .q8_split else .native);
        self.q8 = if (quantized) try gemm.Q8Projections.load(ctx) else null;
        const arena = &self.weights.arena.?;
        self.embed_weight = arena.getSlice("model.embed_tokens.weight").?;
        self.norm_weight = arena.getSlice("model.norm.weight").?;
        self.head_weight = arena.getSlice("lm_head.weight").?;
        for (&self.layers, 0..) |*layer, index| layer.* = try Layer.load(arena, index);
        self.kernels = try .load(ctx, quantized);
        self.nax = try .load(ctx, .am_gemm_bf16_f32_nax);
        self.skinny = try .load(ctx, .am_gemm_bf16_f32_decode);
        self.qkv_nax = try .load(ctx, .am_gemm_bf16_nax);
        self.partial = try ctx.allocShared(3 * partial_bytes);
        errdefer self.partial.deinit();
        self.logits = try ctx.allocShared(3 * config.vocab_size * @sizeOf(f32));
        errdefer self.logits.deinit();
        self.scratch = try .init(ctx, 3);
        self.last_gpu_ms = 0;
        self.gpu_ms = 0;
        self.forwards = 0;
        return self;
    }

    pub fn deinit(self: *Engine) void {
        if (self.q8) |q8| if (q8.temp) |b| b.deinit();
        self.scratch.deinit();
        self.logits.deinit();
        self.partial.deinit();
        if (self.owns_tokenizer) self.tokenizer.deinit();
        self.weights.deinit();
        self.allocator.destroy(self);
    }

    pub fn residentBytes(self: *const Engine) usize {
        var bytes = self.weights.arena.?.buffer.len() + self.logits.len() + self.partial.len();
        inline for (comptime std.meta.fieldNames(Scratch)[1..]) |field| bytes += @field(self.scratch, field).len();
        if (self.q8) |q8| if (q8.temp) |b| {
            bytes += b.len();
        };
        return bytes;
    }

    pub fn initStream(self: *Engine, capacity_rows: usize) !common.KvStream {
        return .init(self.ctx, config, capacity_rows);
    }

    /// Append a causal chunk and optionally return the last row's logits.
    /// Returned logits borrow the engine until its next operation.
    pub fn prefill(self: *Engine, stream: *common.KvStream, ids: []const u32, window: ?VocabWindow) ![]const f32 {
        const streams = [_]*common.KvStream{stream};
        return self.forward(&streams, ids, true, window);
    }

    /// Append one token per independent stream. Logits are branch-major in
    /// the order supplied. A null window skips the head (e.g. while sealing).
    pub fn decode(self: *Engine, inputs: []const DecodeInput, window: ?VocabWindow) ![]const f32 {
        if (inputs.len == 0 or inputs.len > 3) return error.InvalidArBatch;
        var streams: [3]*common.KvStream = undefined;
        var ids: [3]u32 = undefined;
        for (inputs, 0..) |input, i| {
            for (streams[0..i]) |other|
                if (input.stream.k.handle == other.k.handle or input.stream.v.handle == other.v.handle)
                    return error.DuplicateArStream;
            streams[i] = input.stream;
            ids[i] = input.token;
        }
        return self.forward(streams[0..inputs.len], ids[0..inputs.len], false, window);
    }

    fn forward(self: *Engine, streams: []const *common.KvStream, ids: []const u32, is_prefill: bool, window: ?VocabWindow) ![]const f32 {
        if (ids.len == 0 or ids.len > config.max_position_embeddings) return error.InvalidArBatch;
        for (ids) |id| if (id >= config.vocab_size) return error.InvalidArToken;
        if (window) |w| if (w.end > config.vocab_size or w.start >= w.end) return error.InvalidVocabWindow;
        const advance = if (is_prefill) ids.len else 1;
        for (streams) |stream| {
            if (stream.num_layers != config.num_hidden_layers or stream.num_kv_heads != kv_heads or stream.head_dim != head_dim or
                stream.capacity_rows > config.max_position_embeddings or stream.k.len() < stream.capacity_rows * stream.rowBytes() * config.num_hidden_layers or
                stream.v.len() < stream.capacity_rows * stream.rowBytes() * config.num_hidden_layers) return error.InvalidKvShape;
            if (stream.used_rows > stream.capacity_rows or advance > stream.capacity_rows - stream.used_rows) return error.ArContextFull;
        }

        if (self.scratch.rows < ids.len) {
            const next = try Scratch.init(self.ctx, ids.len);
            self.scratch.deinit();
            self.scratch = next;
        }
        if (ids.len > gemm.Q8Projections.direct_rows) if (self.q8) |*q8| {
            const needed = (hidden + ids.len) * ff_width * 2;
            if (q8.temp == null or q8.temp.?.len() < needed) {
                const next = try self.ctx.allocShared(needed);
                if (q8.temp) |prev| prev.deinit();
                q8.temp = next;
            }
        };
        const s = &self.scratch;
        @memcpy(s.ids.asSlice(u32)[0..ids.len], ids);
        const m: u32 = @intCast(ids.len);
        const kernel = if (m < 4) self.skinny else self.nax;

        const ctx = self.ctx;
        try ctx.begin(false);
        errdefer ctx.discard();
        ctx.setBuf(&s.ids, 0, 0);
        self.embed_weight.setOn(ctx, 1);
        if (self.q8 != null) ctx.setBuf(self.embed_weight.buf, self.embed_weight.offset + config.vocab_size * hidden, 3);
        ctx.setBuf(&s.state, 0, 2);
        ctx.dispatchThreadgroups(self.kernels.embed, .{ m, 1, 1 }, .{ thread_count, 1, 1 });

        for (self.layers, 0..) |layer, l| {
            self.norm(0, m, layer.input_norm);
            if (m < 4) {
                ctx.setBuf(&s.input_bf16, 0, 0);
                layer.q.setOn(ctx, 1);
                layer.k.setOn(ctx, 2);
                layer.v.setOn(ctx, 3);
                ctx.setBuf(&s.q, 0, 4);
                ctx.setBuf(&s.k, 0, 5);
                ctx.setBuf(&s.v, 0, 6);
                ctx.setBytes(std.mem.asBytes(&m), 7);
                ctx.dispatchThreadgroups(self.kernels.qkv, .{ (hidden + 2 * kv_width) / 4, 1, 1 }, .{ 128, 1, 1 });
            } else {
                try self.linear(self.qkv_nax, m, hidden, hidden, &s.input_bf16, layer.q, &s.q, 0);
                try self.linear(self.qkv_nax, m, kv_width, hidden, &s.input_bf16, layer.k, &s.k, 0);
                try self.linear(self.qkv_nax, m, kv_width, hidden, &s.input_bf16, layer.v, &s.v, 0);
            }
            self.attention(streams, layer, l, @intCast(advance));
            try self.linear(kernel, m, hidden, hidden, &s.input_bf16, layer.o, &s.state, gemm.residual);
            self.norm(0, m, layer.post_norm);
            if (m < 4) {
                ctx.setBuf(&s.input_bf16, 0, 0);
                layer.gate.setOn(ctx, 1);
                layer.up.setOn(ctx, 2);
                ctx.setBuf(&s.ff, 0, 3);
                ctx.setBytes(std.mem.asBytes(&m), 4);
                ctx.dispatchThreadgroups(self.kernels.gate_up, .{ ff_width / 4, 1, 1 }, .{ 128, 1, 1 });
            } else {
                try self.linear(kernel, m, ff_width, hidden, &s.input_bf16, layer.gate, &s.gate, 0);
                try self.linear(kernel, m, ff_width, hidden, &s.input_bf16, layer.up, &s.up, 0);
                ctx.setBuf(&s.gate, 0, 0);
                ctx.setBuf(&s.up, 0, 1);
                ctx.setBuf(&s.ff, 0, 2);
                ctx.dispatchThreadgroups(self.kernels.swiglu, .{ m, 1, 1 }, .{ thread_count, 1, 1 });
            }
            try self.linear(kernel, m, hidden, ff_width, &s.ff, layer.down, &s.state, gemm.residual);
        }

        var output_len: usize = 0;
        if (window) |w| {
            const output_rows: u32 = if (is_prefill) 1 else m;
            self.norm(m - output_rows, output_rows, self.norm_weight);
            if (self.q8 != null) {
                try self.q8.?.dispatch(self.ctx, output_rows, w.len(), hidden, &s.input_bf16, self.head_weight, &self.logits, 0, w.start, false);
            } else {
                const weight = try self.head_weight.subslice(@as(usize, w.start) * hidden * 2, @as(usize, w.len()) * hidden * 2);
                try self.linear(kernel, output_rows, w.len(), hidden, &s.input_bf16, weight, &self.logits, 0);
            }
            output_len = @as(usize, output_rows) * w.len();
        }
        self.last_gpu_ms = try ctx.commitWait();
        self.gpu_ms += self.last_gpu_ms;
        self.forwards += 1;
        for (streams) |stream| stream.used_rows += advance;
        return self.logits.asSlice(f32)[0..output_len];
    }

    fn linear(self: *Engine, kernel: gemm.Kernel, m: u32, n: u32, k: u32, input: *metal.MetalBuf, weight: metal.BufferSlice, out: *metal.MetalBuf, flags: u32) !void {
        if (self.q8 != null)
            return self.q8.?.dispatch(self.ctx, m, n, k, input, weight, out, flags, 0, kernel.variant == .am_gemm_bf16_nax);
        try gemm.dispatch(self.ctx, kernel, .{ .M = m, .N = n, .K = k, .flags = flags }, .whole(input), weight, .whole(out), null);
    }

    fn norm(self: *Engine, first: u32, rows: u32, weight: metal.BufferSlice) void {
        const ctx = self.ctx;
        ctx.setBuf(&self.scratch.state, @as(usize, first) * hidden * @sizeOf(f32), 0);
        weight.setOn(ctx, 1);
        ctx.setBuf(&self.scratch.input_bf16, 0, 2);
        ctx.dispatchThreadgroups(self.kernels.norm, .{ rows, 1, 1 }, .{ thread_count, 1, 1 });
    }

    fn attention(self: *Engine, streams: []const *common.KvStream, weight: Layer, layer: usize, rows: u32) void {
        const ctx = self.ctx;
        const s = &self.scratch;
        var params: [3]abi.AMYue2ArAttention = undefined;
        var splits: u32 = 0;
        // Each stream can have a different position and cache capacity. Bind
        // a valid cache in unused slots too, as required by Metal validation.
        for (0..3) |i| {
            const stream = streams[if (i < streams.len) i else 0];
            const offset = layer * stream.capacity_rows * stream.rowBytes();
            ctx.setBuf(&stream.k, offset, @intCast(5 + i));
            ctx.setBuf(&stream.v, offset, @intCast(8 + i));
            params[i] = .{
                .position = @intCast(stream.used_rows),
                .splits = @intCast((stream.used_rows + split_rows) / split_rows),
                .partial_offset = @intCast(i * partial_bytes / @sizeOf(f32)),
            };
            splits = @max(splits, params[i].splits);
        }
        const branches: u32 = @intCast(streams.len);
        ctx.setBuf(&s.q, 0, 0);
        ctx.setBuf(&s.k, 0, 1);
        ctx.setBuf(&s.v, 0, 2);
        weight.q_norm.setOn(ctx, 3);
        weight.k_norm.setOn(ctx, 4);
        ctx.setBytes(std.mem.asBytes(&params), 11);
        ctx.setBuf(&s.q_rot, 0, 12);
        ctx.setBuf(&s.input_bf16, 0, 13);
        ctx.dispatchThreadgroups(self.kernels.rope_cache, .{ q_heads + kv_heads, rows, branches }, .{ 32, 1, 1 });
        if (rows > 1) {
            ctx.dispatchThreadgroups(self.kernels.prefill_attention, .{ q_heads, rows, 1 }, .{ thread_count, 1, 1 });
        } else {
            ctx.setBuf(&self.partial, 0, 14);
            ctx.dispatchThreadgroups(self.kernels.split_attention, .{ q_heads, splits, branches }, .{ thread_count, 1, 1 });
            ctx.dispatchThreadgroups(self.kernels.merge_attention, .{ q_heads, 1, branches }, .{ 32, 1, 1 });
        }
    }
};

const sampling = @import("sampler.zig");
const score_guard = @import("score_guard.zig");

pub const SessionOptions = struct {
    style: []const u8 = "",
    lyrics: []const u8 = "",
    cot: prompt.Cot = .full,
    abc: ?[]const u8 = null,
    seconds: f64,
    cfg_audio: f32 = 1,
    cfg_lyrics: f32 = 1,
    seed: u64,
    score_seed: ?u64 = null,
    plan_retries: u8 = 0,
    score_sampling: sampling.Settings = sampling.Phase.score.defaults(),
    music_sampling: sampling.Settings = sampling.Phase.music.defaults(),
};

pub const music_max_tokens = 12000;
pub const prefill_chunk_rows = 128;
pub const decode_steps_per_tick = 16;

pub fn musicTokenCap(seconds: f64, prefix_rows: usize) !usize {
    if (!std.math.isFinite(seconds) or seconds < 0) return error.InvalidMusicDuration;
    if (prefix_rows > config.max_position_embeddings - 3) return error.ArContextFull;
    const requested: usize = @intFromFloat(@min(seconds, music_max_tokens / 25) * 25);
    return @min(music_max_tokens, requested, (config.max_position_embeddings - prefix_rows - 3) / 2);
}

fn stageCapacity(prefix_rows: usize, budget: usize) usize {
    return @min(config.max_position_embeddings, std.mem.alignForward(usize, prefix_rows + budget + 1, 256));
}

pub const Termination = enum { eos, duration_cap };
pub const Stage = enum { score_prefill, score, music_prefill, music, sealed, taken, cancelled, failed };

/// Owns the conditional AR cache and absolute semantic IDs (MUSIC_END is
/// cached once, after all IDs, and is excluded from tokens).
pub const Sealed = struct {
    allocator: std.mem.Allocator,
    stream: common.KvStream,
    prefix_rows: usize,
    tokens: []u32,
    termination: Termination,

    pub fn deinit(self: *Sealed) void {
        self.stream.deinit();
        self.allocator.free(self.tokens);
        self.* = undefined;
    }
};

/// Single-song, resumable generation. The engine must outlive this session.
/// Each advance waits for Metal before returning. A terminal error leaves the
/// score report and text available for inspection and releases the KV cache.
pub const ArSession = struct {
    allocator: std.mem.Allocator,
    engine: *Engine,
    options: SessionOptions,
    stage: Stage = .score_prefill,
    mode: prompt.CfgMode = .none,
    cache: common.KvCache = .{},
    prefixes: [3]?[]u32 = @splat(null),
    prefill_branch: usize = 0,
    prefix_rows: usize = 0,
    sampler: sampling.Sampler,
    mixed: []f32,
    branch_logits: []f32,
    score_tokens: std.ArrayList(u32) = .empty,
    music_tokens: std.ArrayList(u32) = .empty,
    score_text: ?[]u8 = null,
    score_report: ?score_guard.Report = null,
    plan_attempt: u8 = 0,
    termination: Termination = .duration_cap,

    pub fn init(allocator: std.mem.Allocator, engine: *Engine, options: SessionOptions) !ArSession {
        try options.score_sampling.validate();
        try options.music_sampling.validate();
        _ = try musicTokenCap(options.seconds, 0);
        if (!std.math.isFinite(options.cfg_audio) or !std.math.isFinite(options.cfg_lyrics) or
            options.cfg_audio < 0 or options.cfg_lyrics < 0) return error.InvalidArGuidance;

        const style = try allocator.dupe(u8, options.style);
        errdefer allocator.free(style);
        const lyrics = try allocator.dupe(u8, options.lyrics);
        errdefer allocator.free(lyrics);
        const mixed = try allocator.alloc(f32, VocabWindow.score.len());
        errdefer allocator.free(mixed);
        const branch_logits = try allocator.alloc(f32, 3 * VocabWindow.music.len());
        errdefer allocator.free(branch_logits);
        var self: ArSession = .{
            .allocator = allocator,
            .engine = engine,
            .options = options,
            .sampler = try .init(allocator),
            .mixed = mixed,
            .branch_logits = branch_logits,
        };
        self.options.style = style;
        self.options.lyrics = lyrics;
        self.options.abc = null;
        errdefer {
            self.releaseStage();
            self.sampler.deinit();
            self.score_tokens.deinit(allocator);
            self.music_tokens.deinit(allocator);
            if (self.score_text) |score| allocator.free(score);
        }

        if (options.cot != .off and options.abc == null) {
            const prefix = try prompt.buildPrompt(&engine.tokenizer, allocator, options.cot, .C, style, lyrics, null);
            self.prefixes[0] = prefix;
            if (prefix.len >= config.max_position_embeddings - 1) return error.ArContextFull;
            self.options.score_sampling.max_tokens = @min(options.score_sampling.max_tokens, config.max_position_embeddings - prefix.len - 1);
            self.options.score_sampling.min_tokens = @min(options.score_sampling.min_tokens, self.options.score_sampling.max_tokens);
            try self.score_tokens.ensureTotalCapacity(allocator, self.options.score_sampling.max_tokens);
            self.cache = try common.KvCache.init(engine.ctx, config, .none, stageCapacity(prefix.len, self.options.score_sampling.max_tokens));
        } else {
            if (options.cot != .off) {
                const abc = options.abc.?;
                self.score_text = try allocator.dupe(u8, abc);
                self.score_tokens = .fromOwnedSlice(try engine.tokenizer.encode(allocator, abc));
            }
            try self.startMusic();
        }
        return self;
    }

    pub fn deinit(self: *ArSession) void {
        self.releaseStage();
        self.sampler.deinit();
        self.score_tokens.deinit(self.allocator);
        self.music_tokens.deinit(self.allocator);
        if (self.score_text) |score| self.allocator.free(score);
        self.allocator.free(self.options.style);
        self.allocator.free(self.options.lyrics);
        self.allocator.free(self.mixed);
        self.allocator.free(self.branch_logits);
        self.* = undefined;
    }

    pub fn residentBytes(self: *const ArSession) usize {
        var bytes = self.cache.residentBytes() + self.options.style.len + self.options.lyrics.len +
            (self.mixed.len + self.branch_logits.len) * @sizeOf(f32) +
            self.sampler.storage.capacity * @sizeOf(sampling.Candidate) +
            (self.score_tokens.capacity + self.music_tokens.capacity) * @sizeOf(u32);
        for (self.prefixes) |prefix| if (prefix) |ids| {
            bytes += ids.len * @sizeOf(u32);
        };
        if (self.score_text) |score| bytes += score.len;
        return bytes;
    }

    pub fn cancel(self: *ArSession) void {
        switch (self.stage) {
            .sealed, .taken, .cancelled, .failed => {},
            else => {
                self.releaseStage();
                self.stage = .cancelled;
            },
        }
    }

    /// Do at most one prefill chunk or the requested number of generation
    /// steps (up to decode_steps_per_tick). Zero is a status-only call.
    pub fn advance(self: *ArSession, max_steps: usize) !Stage {
        if (max_steps == 0) return self.stage;
        errdefer {
            self.releaseStage();
            self.stage = .failed;
        }
        switch (self.stage) {
            .score_prefill, .music_prefill => try self.prefillTick(),
            .score => for (0..@min(max_steps, decode_steps_per_tick)) |_| {
                try self.scoreStep();
                if (self.stage != .score) break;
            },
            .music => for (0..@min(max_steps, decode_steps_per_tick)) |_| {
                try self.musicStep();
                if (self.stage != .music) break;
            },
            else => {},
        }
        return self.stage;
    }

    /// Transfer the sealed cache and codes. The session can then be destroyed
    /// independently of the handoff.
    pub fn takeSealed(self: *ArSession) !Sealed {
        if (self.stage != .sealed) return error.ArHandoffUnavailable;
        const tokens = try self.music_tokens.toOwnedSlice(self.allocator);
        self.stage = .taken;
        return .{
            .allocator = self.allocator,
            .stream = self.cache.take(.C).?,
            .prefix_rows = self.prefix_rows,
            .tokens = tokens,
            .termination = self.termination,
        };
    }

    fn releaseStage(self: *ArSession) void {
        self.cache.deinit();
        for (&self.prefixes) |*prefix| {
            if (prefix.*) |ids| self.allocator.free(ids);
            prefix.* = null;
        }
    }

    fn startMusic(self: *ArSession) !void {
        const options = self.options;
        self.releaseStage();
        self.mode = prompt.activeCfgMode(options.lyrics, options.cfg_audio, options.cfg_lyrics);
        var longest: usize = 0;
        for (self.mode.branches(), 0..) |branch, i| {
            const ids = try prompt.buildPrompt(&self.engine.tokenizer, self.allocator, options.cot, branch, options.style, options.lyrics, self.score_tokens.items);
            self.prefixes[i] = ids;
            longest = @max(longest, ids.len);
        }
        self.prefix_rows = self.prefixes[0].?.len;
        const cap = try musicTokenCap(options.seconds, self.prefix_rows);
        if (cap == 0) return error.ArContextFull;
        self.options.music_sampling.max_tokens = @min(options.music_sampling.max_tokens, cap);
        self.options.music_sampling.min_tokens = @min(options.music_sampling.min_tokens, self.options.music_sampling.max_tokens);
        try self.music_tokens.ensureTotalCapacity(self.allocator, self.options.music_sampling.max_tokens);
        self.cache = try common.KvCache.init(self.engine.ctx, config, self.mode, stageCapacity(longest, self.options.music_sampling.max_tokens));
        self.prefill_branch = 0;
        self.stage = .music_prefill;
    }

    fn prefillTick(self: *ArSession) !void {
        const is_score = self.stage == .score_prefill;
        const window: VocabWindow = if (is_score) .score else .music;
        const branch = self.prefill_branch;
        const ids = self.prefixes[branch].?;
        const stream = self.cache.get(self.mode.branches()[branch]).?;
        const end = @min(stream.used_rows + prefill_chunk_rows, ids.len);
        const complete = end == ids.len;
        const logits = try self.engine.prefill(stream, ids[stream.used_rows..end], if (complete) window else null);
        if (!complete) return;
        if (is_score) {
            @memcpy(self.mixed[0..logits.len], logits);
            self.stage = .score;
            return;
        }
        @memcpy(self.branch_logits[branch * logits.len ..][0..logits.len], logits);
        self.prefill_branch += 1;
        if (self.prefill_branch == self.mode.branches().len) {
            try self.mixMusic(self.branch_logits[0 .. self.prefill_branch * logits.len]);
            self.stage = .music;
        }
    }

    fn scoreStep(self: *ArSession) !void {
        const settings = self.options.score_sampling;
        const history = self.score_tokens.items;
        const seed = (self.options.score_seed orelse self.options.seed) +% self.plan_attempt;
        const window = VocabWindow.score;
        const id = try self.sampler.draw(self.mixed[0..window.len()], window.start, settings, history, seed, history.len, .score);
        if (id != prompt.ABC_END) self.score_tokens.appendAssumeCapacity(id);
        if (id == prompt.ABC_END or self.score_tokens.items.len == settings.max_tokens) {
            const text = try self.engine.tokenizer.decode(self.allocator, self.score_tokens.items);
            if (self.score_text) |previous| self.allocator.free(previous);
            self.score_text = text;
            const report = score_guard.inspect(text);
            self.score_report = report;
            if (report.accepted()) return self.startMusic();
            if (self.plan_attempt >= @min(self.options.plan_retries, 8)) return error.BrokenArScore;
            self.plan_attempt += 1;
            self.score_tokens.clearRetainingCapacity();
            self.cache.get(.C).?.used_rows = 0;
            self.stage = .score_prefill;
            return;
        }
        const logits = try self.engine.decode(&.{.{ .stream = self.cache.get(.C).?, .token = id }}, window);
        @memcpy(self.mixed[0..logits.len], logits);
    }

    fn mixMusic(self: *ArSession, logits: []const f32) !void {
        try sampling.mix(self.mixed[0..VocabWindow.music.len()], logits, self.mode, self.options.cfg_audio, self.options.cfg_lyrics);
    }

    fn musicStep(self: *ArSession) !void {
        const settings = self.options.music_sampling;
        const window = VocabWindow.music;
        const history = self.music_tokens.items;
        if (history.len == settings.max_tokens) return self.seal(.duration_cap);
        const id = try self.sampler.draw(self.mixed[0..window.len()], window.start, settings, history, self.options.seed, history.len, .music);
        if (id == prompt.MUSIC_END) return self.seal(.eos);

        var inputs: [3]DecodeInput = undefined;
        const branches = self.mode.branches();
        for (branches, 0..) |branch, i| inputs[i] = .{ .stream = self.cache.get(branch).?, .token = id };
        const final = history.len + 1 == settings.max_tokens;
        const logits = try self.engine.decode(inputs[0..branches.len], if (final) null else window);
        self.music_tokens.appendAssumeCapacity(id);
        if (final) return self.seal(.duration_cap);
        try self.mixMusic(logits);
    }

    fn seal(self: *ArSession, reason: Termination) !void {
        _ = try self.engine.decode(&.{.{ .stream = self.cache.get(.C).?, .token = prompt.MUSIC_END }}, null);
        self.cache.drop(.U);
        self.cache.drop(.S);
        self.termination = reason;
        self.stage = .sealed;
    }
};
