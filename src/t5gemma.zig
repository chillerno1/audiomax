//! FP16 T5Gemma encoder. Outputs borrow instance scratch through the next encode.
const std = @import("std");
const metal = @import("metal.zig");
const gemm = @import("gemm.zig");
const model_weights = @import("model_weights.zig");
const tokenizer = @import("tokenizer.zig");
const abi = @import("kernel_abi");
const BufferSlice = metal.BufferSlice;
const MetalCtx = metal.MetalCtx;
const Allocator = std.mem.Allocator;

pub const sequence_len = @as(comptime_int, abi.AM_T5_SEQUENCE);
pub const hidden_size = @as(comptime_int, abi.AM_T5_HIDDEN);
const head_dim = @as(comptime_int, abi.AM_T5_HEAD_DIM);
const heads = @as(comptime_int, abi.AM_T5_HEADS);
const intermediate = @as(comptime_int, abi.AM_T5_INTERMEDIATE);
const layer_count = 12;
const vocab_size = 256000;
const archive_name = "t5gemma_f16.npz";

const Config = struct {
    hidden_size: usize,
    num_hidden_layers: usize,
    num_attention_heads: usize,
    num_key_value_heads: usize,
    head_dim: usize,
    intermediate_size: usize,
    vocab_size: usize,
    rope_theta: f32,
    rms_norm_eps: f32,
    attn_logit_softcapping: f32,
    query_pre_attn_scalar: usize,
    pad_token_id: i32,
};

const LayerWeight = enum {
    q,
    k,
    v,
    o,
    pre_attention,
    post_attention,
    gate,
    up,
    down,
    pre_ffn,
    post_ffn,

    fn suffix(comptime weight: LayerWeight) []const u8 {
        return switch (weight) {
            .q => "self_attn.q_proj.weight",
            .k => "self_attn.k_proj.weight",
            .v => "self_attn.v_proj.weight",
            .o => "self_attn.o_proj.weight",
            .pre_attention => "pre_self_attn_layernorm.weight",
            .post_attention => "post_self_attn_layernorm.weight",
            .gate => "mlp.gate_proj.weight",
            .up => "mlp.up_proj.weight",
            .down => "mlp.down_proj.weight",
            .pre_ffn => "pre_feedforward_layernorm.weight",
            .post_ffn => "post_feedforward_layernorm.weight",
        };
    }

    fn shape(comptime weight: LayerWeight) []const usize {
        return switch (weight) {
            .q, .k, .v, .o => &.{ hidden_size, hidden_size },
            .gate, .up => &.{ intermediate, hidden_size },
            .down => &.{ hidden_size, intermediate },
            .pre_attention, .post_attention, .pre_ffn, .post_ffn => &.{hidden_size},
        };
    }
};

const fields = std.enums.values(LayerWeight);
const tensor_specs = specs: {
    @setEvalBranchQuota(100000);
    var specs: [3 + fields.len * layer_count]model_weights.TensorSpec = undefined;
    specs[0] = .{ .name = "embed_tokens.weight", .dtype = .f16, .shape = &.{ vocab_size, hidden_size } };
    specs[1] = .{ .name = "norm.weight", .dtype = .f16, .shape = &.{hidden_size} };
    specs[2] = .{ .name = "rope_inv_freq", .dtype = .f32, .shape = &.{head_dim / 2} };
    for (0..layer_count) |layer| {
        for (fields) |weight| {
            specs[weightIndex(layer, weight)] = .{
                .name = std.fmt.comptimePrint("layers.{d}.{s}", .{ layer, weight.suffix() }),
                .dtype = .f16,
                .shape = weight.shape(),
            };
        }
    }
    break :specs specs;
};

fn weightIndex(layer: usize, weight: LayerWeight) usize {
    return 3 + layer * fields.len + @backingInt(weight);
}

const Kernels = struct {
    linear: gemm.Kernel,
    embed: metal.KernelId,
    rms: metal.KernelId,
    rope: metal.KernelId,
    attention: metal.KernelId,
    geglu: metal.KernelId,

    fn load(ctx: MetalCtx) !Kernels {
        return .{
            .linear = try gemm.Kernel.load(ctx, .am_gemm_f16_nax),
            .embed = try ctx.getKernel("am_t5_embed"),
            .rms = try ctx.getKernel("am_t5_rms"),
            .rope = try ctx.getKernel("am_t5_rope"),
            .attention = try ctx.getKernel("am_t5_attention"),
            .geglu = try ctx.getKernel("am_t5_geglu"),
        };
    }
};

const Region = enum {
    ids,
    visible,
    x,
    h,
    q,
    k,
    v,
    attention,
    projected,
    gate,
    up,

    fn byteLen(region: Region, batch: usize) usize {
        const per_item: usize = switch (region) {
            .ids => sequence_len * @sizeOf(i32),
            .visible => @sizeOf(u32),
            .gate, .up => sequence_len * intermediate * @sizeOf(f16),
            else => sequence_len * hidden_size * @sizeOf(f16),
        };
        return batch * per_item;
    }
};

const Scratch = struct {
    allocator: Allocator,
    buffer: metal.MetalBuf,
    mask: []i32,
    offsets: [std.enums.values(Region).len]usize,
    capacity: usize,

    fn init(allocator: Allocator, ctx: MetalCtx, capacity: usize) !Scratch {
        var len: usize = 0;
        var offsets: [std.enums.values(Region).len]usize = undefined;
        for (std.enums.values(Region), &offsets) |region, *offset| {
            len = std.mem.alignForward(usize, len, 256);
            offset.* = len;
            len += region.byteLen(capacity);
        }
        const buffer = try ctx.allocShared(len);
        errdefer buffer.deinit();
        return .{
            .allocator = allocator,
            .buffer = buffer,
            .mask = try allocator.alloc(i32, capacity * sequence_len),
            .offsets = offsets,
            .capacity = capacity,
        };
    }

    fn deinit(self: *Scratch) void {
        self.allocator.free(self.mask);
        self.buffer.deinit();
    }

    fn slice(self: *Scratch, region: Region, batch: usize) BufferSlice {
        return .{
            .buf = &self.buffer,
            .offset = self.offsets[@backingInt(region)],
            .byte_len = region.byteLen(batch),
        };
    }
};

pub const Output = struct {
    embeds_slice: BufferSlice,
    mask_i32: []const i32,
};

pub const TimedOutput = struct {
    embeds_slice: BufferSlice,
    mask_i32: []const i32,
    gpu_ms: f64,
};

pub const T5Gemma = struct {
    allocator: Allocator,
    weights: model_weights.WeightBundle,
    weight_views: [tensor_specs.len]struct { offset: usize, len: usize },
    tokenizer: tokenizer.Tokenizer,
    token_work: tokenizer.Scratch,
    scratch: Scratch,
    rope: metal.MetalBuf,
    kernels: Kernels,

    pub fn init(allocator: Allocator, io: std.Io, ctx: MetalCtx, dir: []const u8) !T5Gemma {
        var metrics: model_weights.Metrics = undefined;
        var weights = try model_weights.open(allocator, io, ctx, dir, archive_name, &metrics);
        errdefer weights.deinit();
        try model_weights.validateTensors(&weights, &tensor_specs);

        const meta = weights.archive.getEntry("META") orelse return error.MissingWeight;
        const proto = weights.archive.getEntry("TOKENIZER_MODEL") orelse return error.MissingWeight;
        if (meta.dtype != .u8 or proto.dtype != .u8 or meta.ndim != 1 or proto.ndim != 1)
            return error.InvalidTokenizerMetadata;
        const parsed = try std.json.parseFromSlice(Config, allocator, meta.bytes, .{ .ignore_unknown_fields = true });
        defer parsed.deinit();
        const cfg = parsed.value;
        if (cfg.hidden_size != hidden_size or cfg.num_hidden_layers != layer_count or
            cfg.num_attention_heads != heads or cfg.num_key_value_heads != heads or cfg.head_dim != head_dim or
            cfg.intermediate_size != intermediate or cfg.vocab_size != vocab_size or cfg.rope_theta != 10000.0 or
            cfg.rms_norm_eps != abi.AM_T5_RMS_EPS or cfg.attn_logit_softcapping != abi.AM_T5_SOFTCAP or
            cfg.query_pre_attn_scalar != head_dim or cfg.pad_token_id != 0)
            return error.UnsupportedT5GemmaConfig;

        var tok = try tokenizer.Tokenizer.init(allocator, proto.bytes);
        errdefer tok.deinit();
        if (tok.vocab_size != cfg.vocab_size) return error.InvalidTokenizerVocabulary;

        const kernels = try Kernels.load(ctx);
        const rope = try ctx.allocShared(2 * sequence_len * head_dim * @sizeOf(f32));
        errdefer rope.deinit();
        const trig = rope.asSlice(f32);
        const inv = weights.archive.getEntry("rope_inv_freq").?.bytes;
        for (0..sequence_len) |pos| {
            for (0..head_dim) |d| {
                const offset = (d % (head_dim / 2)) * @sizeOf(f32);
                const frequency: f32 = @bitCast(std.mem.readInt(u32, inv[offset..][0..4], .little));
                const angle = @as(f32, @floatFromInt(pos)) * frequency;
                trig[pos * head_dim + d] = @cos(angle);
                trig[sequence_len * head_dim + pos * head_dim + d] = @sin(angle);
            }
        }

        var token_work: tokenizer.Scratch = .{};
        errdefer token_work.deinit(allocator);
        try token_work.reserve(allocator, 4096);
        const scratch = try Scratch.init(allocator, ctx, 2);

        var self: T5Gemma = .{
            .allocator = allocator,
            .weights = weights,
            .weight_views = undefined,
            .tokenizer = tok,
            .token_work = token_work,
            .scratch = scratch,
            .rope = rope,
            .kernels = kernels,
        };
        for (tensor_specs, &self.weight_views) |spec, *view| {
            const tensor = weights.arena.get(spec.name).?;
            view.* = .{ .offset = tensor.offset, .len = tensor.byte_len };
        }
        return self;
    }

    pub fn deinit(self: *T5Gemma) void {
        self.scratch.deinit();
        self.token_work.deinit(self.allocator);
        self.rope.deinit();
        self.tokenizer.deinit();
        self.weights.deinit();
        self.* = undefined;
    }

    fn weight(self: *T5Gemma, index: usize) BufferSlice {
        const view = self.weight_views[index];
        return .{ .buf = &self.weights.arena.buffer, .offset = view.offset, .byte_len = view.len };
    }

    fn linear(
        self: *T5Gemma,
        ctx: MetalCtx,
        rows: u32,
        layer: usize,
        comptime which: LayerWeight,
        input: BufferSlice,
        output: BufferSlice,
    ) !void {
        const shape = which.shape();
        try gemm.dispatch(ctx, self.kernels.linear, .{ .M = rows, .N = @intCast(shape[0]), .K = @intCast(shape[1]), .flags = 0 }, input, self.weight(weightIndex(layer, which)), output, null);
    }

    fn rms(self: T5Gemma, ctx: MetalCtx, rows: u32, input: BufferSlice, w: BufferSlice, output: BufferSlice, residual: bool) void {
        input.setOn(ctx, 0);
        w.setOn(ctx, 1);
        output.setOn(ctx, 2);
        const add: u32 = @intFromBool(residual);
        ctx.setBytes(std.mem.asBytes(&add), 3);
        ctx.dispatchThreadgroups(self.kernels.rms, .{ rows, 1, 1 }, .{ 32, 1, 1 });
        ctx.barrier();
    }

    /// Encodes into the caller's active command buffer. Use one call per
    /// instance in flight and keep the instance at a stable address until
    /// completion. The returned embeddings can be bound directly by later
    /// dispatches. CPU reads of embeddings must wait for GPU completion.
    pub fn encodeInto(self: *T5Gemma, ctx: MetalCtx, prompts: []const []const u8, max_len: usize) !Output {
        if (max_len != sequence_len or prompts.len == 0) return error.InvalidT5GemmaShape;
        const batch = prompts.len;
        // All shader element indices and grid dimensions fit in 32 bits.
        if (batch > std.math.maxInt(u32) / (sequence_len * intermediate)) return error.InvalidT5GemmaShape;
        if (batch > self.scratch.capacity) {
            const scratch = try Scratch.init(self.allocator, ctx, batch);
            self.scratch.deinit();
            self.scratch = scratch;
        }
        const rows: u32 = @intCast(batch * sequence_len);
        const ids = self.scratch.slice(.ids, batch);
        const visible = self.scratch.slice(.visible, batch);
        const mask = self.scratch.mask[0..rows];
        try self.tokenizer.tokenize(&self.token_work, prompts, max_len, sliceAs(i32, ids), mask);
        for (sliceAs(u32, visible), 0..) |*count, row| {
            const row_mask = mask[row * sequence_len ..][0..sequence_len];
            count.* = @intCast(@max(1, std.mem.indexOfScalar(i32, row_mask, 0) orelse sequence_len));
        }

        const x = self.scratch.slice(.x, batch);
        const h = self.scratch.slice(.h, batch);
        const q = self.scratch.slice(.q, batch);
        const k = self.scratch.slice(.k, batch);
        const v = self.scratch.slice(.v, batch);
        const attn = self.scratch.slice(.attention, batch);
        const projected = self.scratch.slice(.projected, batch);
        const gate = self.scratch.slice(.gate, batch);
        const up = self.scratch.slice(.up, batch);

        ids.setOn(ctx, 0);
        self.weight(0).setOn(ctx, 1);
        x.setOn(ctx, 2);
        ctx.dispatchThreadgroups(self.kernels.embed, .{ hidden_size / 128, rows, 1 }, .{ 128, 1, 1 });
        ctx.barrier();

        for (0..layer_count) |layer| {
            self.rms(ctx, rows, x, self.weight(weightIndex(layer, .pre_attention)), h, false);
            try self.linear(ctx, rows, layer, .q, h, q);
            try self.linear(ctx, rows, layer, .k, h, k);
            try self.linear(ctx, rows, layer, .v, h, v);
            ctx.barrier();

            q.setOn(ctx, 0);
            k.setOn(ctx, 1);
            ctx.setBuf(&self.rope, 0, 2);
            ctx.dispatchThreadgroups(self.kernels.rope, .{ hidden_size / 256, rows, 1 }, .{ 128, 1, 1 });
            ctx.barrier();

            q.setOn(ctx, 0);
            k.setOn(ctx, 1);
            v.setOn(ctx, 2);
            visible.setOn(ctx, 3);
            attn.setOn(ctx, 4);
            ctx.dispatchThreadgroups(self.kernels.attention, .{ heads, rows, 1 }, .{ 128, 1, 1 });
            ctx.barrier();

            try self.linear(ctx, rows, layer, .o, attn, projected);
            ctx.barrier();
            self.rms(ctx, rows, projected, self.weight(weightIndex(layer, .post_attention)), x, true);
            self.rms(ctx, rows, x, self.weight(weightIndex(layer, .pre_ffn)), h, false);

            try self.linear(ctx, rows, layer, .gate, h, gate);
            try self.linear(ctx, rows, layer, .up, h, up);
            ctx.barrier();
            gate.setOn(ctx, 0);
            up.setOn(ctx, 1);
            ctx.dispatchThreadgroups(self.kernels.geglu, .{ rows * (intermediate / 128), 1, 1 }, .{ 128, 1, 1 });
            ctx.barrier();

            try self.linear(ctx, rows, layer, .down, gate, projected);
            ctx.barrier();
            self.rms(ctx, rows, projected, self.weight(weightIndex(layer, .post_ffn)), x, true);
        }
        self.rms(ctx, rows, x, self.weight(1), h, false);
        return .{ .embeds_slice = h, .mask_i32 = mask };
    }

    pub fn encode(self: *T5Gemma, ctx: MetalCtx, prompts: []const []const u8, max_len: usize) !TimedOutput {
        // encodeInto fences dependent passes and can overlap Q/K/V and gate/up.
        try ctx.begin(true);
        errdefer ctx.discard();
        const output = try self.encodeInto(ctx, prompts, max_len);
        return .{
            .embeds_slice = output.embeds_slice,
            .mask_i32 = output.mask_i32,
            .gpu_ms = try ctx.commitWait(),
        };
    }
};

fn sliceAs(comptime T: type, slice: BufferSlice) []T {
    const bytes: []align(@alignOf(T)) u8 = @alignCast(slice.ptr()[0..slice.byte_len]);
    return std.mem.bytesAsSlice(T, bytes);
}
