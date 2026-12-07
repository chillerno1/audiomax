//! SA3 prompt padding and seconds-total conditioning.
const std = @import("std");
const metal = @import("metal.zig");
const weights = @import("model_weights.zig");

pub const prompt_tokens = 256;
pub const channels = 768;
pub const cross_tokens = prompt_tokens + 1;
pub const feature_dim = 256;

const specs: []const weights.TensorSpec = &.{
    .{ .name = "cond.padding_embedding", .dtype = .f32, .shape = &.{channels} },
    .{ .name = "cond.seconds_total_weight", .dtype = .f32, .shape = &.{ channels, feature_dim } },
    .{ .name = "cond.seconds_total_bias", .dtype = .f32, .shape = &.{channels} },
};

// Use Metal's FP32 exp for the shared frequency grid. A difference of one
// ULP in a high frequency can change the rounded features at large timesteps.
pub fn fourierFrequencies(ctx: metal.MetalCtx) ![feature_dim / 2]f32 {
    const kernel = try ctx.getKernel("am_dit_frequencies");
    var buf = try ctx.allocShared(feature_dim / 2 * @sizeOf(f32));
    defer buf.deinit();
    try ctx.begin(false);
    errdefer ctx.discard();
    ctx.setBuf(&buf, 0, 0);
    ctx.dispatchThreadgroups(kernel, .{ 1, 1, 1 }, .{ feature_dim / 2, 1, 1 });
    _ = try ctx.commitWait();
    return buf.asSlice(f32)[0 .. feature_dim / 2].*;
}

pub fn applyPromptPadding(prompt: Prompt, padding: *const [channels]f16, out: []f16) !void {
    if (prompt.embeddings.len != out.len or out.len != prompt.mask.len * channels)
        return error.InvalidPromptShape;
    for (prompt.mask, 0..) |visible, i| {
        const row = out[i * channels ..][0..channels];
        @memcpy(row, if (visible == 0) padding else prompt.embeddings[i * channels ..][0..channels]);
    }
}

pub const Prompt = struct {
    embeddings: []align(1) const f16,
    mask: []align(1) const i32,
};

/// Borrows the FP32 weights from the DiT bundle.
pub const SecondsTotalEmbedder = struct {
    weight: []const f32,
    bias: []const f32,
    frequencies: [feature_dim / 2]f32,

    pub fn embed(self: SecondsTotalEmbedder, seconds: f32, out: *[channels]f16) void {
        @setFloatMode(.strict);
        const norm = std.math.clamp(seconds, 0, 384) / 384.0;
        var features: [feature_dim]f32 = undefined;
        for (self.frequencies, 0..) |f, i| {
            const radians = (norm * f * 2.0) * std.math.pi;
            features[i] = @cos(radians);
            features[i + feature_dim / 2] = @sin(radians);
        }
        for (out, self.bias, 0..) |*value, b, i| {
            const row = self.weight[i * feature_dim ..][0..feature_dim];
            var sum: f32 = 0;
            for (row, features) |w, x| sum += w * x;
            value.* = @floatCast(sum + b);
        }
    }
};

pub const Conditioner = struct {
    padding: [channels]f16,
    seconds_total: SecondsTotalEmbedder,

    pub fn init(bundle: *weights.WeightBundle, frequencies: [feature_dim / 2]f32) !Conditioner {
        try weights.validateTensors(bundle, specs);
        var padding: [channels]f16 = undefined;
        for (&padding, floatWeight(bundle, specs[0])) |*p, f| p.* = @floatCast(f);
        return .{
            .padding = padding,
            .seconds_total = .{
                .weight = floatWeight(bundle, specs[1]),
                .bias = floatWeight(bundle, specs[2]),
                .frequencies = frequencies,
            },
        };
    }

    fn floatWeight(bundle: *weights.WeightBundle, spec: weights.TensorSpec) []const f32 {
        const slice = bundle.arena.getSlice(spec.name).?;
        return std.mem.bytesAsSlice(f32, @as([]align(4) const u8, @alignCast(slice.ptr()[0..slice.byte_len])));
    }

    /// One seconds value per prompt. Cross and global outputs are batch-major.
    pub fn buildInto(self: *const Conditioner, prompt: Prompt, seconds: []const f32, cross: []f16, global: []f16) !void {
        if (prompt.mask.len != seconds.len * prompt_tokens or prompt.embeddings.len != prompt.mask.len * channels or
            cross.len != seconds.len * cross_tokens * channels or global.len != seconds.len * channels)
            return error.InvalidConditioningShape;
        for (seconds, 0..) |s, b| {
            const row = cross[b * cross_tokens * channels ..][0 .. cross_tokens * channels];
            try applyPromptPadding(.{
                .embeddings = prompt.embeddings[b * prompt_tokens * channels ..][0 .. prompt_tokens * channels],
                .mask = prompt.mask[b * prompt_tokens ..][0..prompt_tokens],
            }, &self.padding, row[0 .. prompt_tokens * channels]);
            const token = global[b * channels ..][0..channels];
            self.seconds_total.embed(s, token);
            @memcpy(row[prompt_tokens * channels ..], token);
        }
    }

    /// One prompt, with an optional second branch for classifier-free guidance.
    pub fn buildCfgInto(self: *const Conditioner, prompt: Prompt, negative: ?Prompt, seconds: f32, cfg: f32, cross: []f16, global: []f16) !void {
        const batch: usize = if (cfg == 1) 1 else 2;
        const cross_size = cross_tokens * channels;
        if (cross.len != batch * cross_size or global.len != batch * channels)
            return error.InvalidConditioningShape;
        try self.buildInto(prompt, &.{seconds}, cross[0..cross_size], global[0..channels]);
        if (batch == 2) {
            const null_cross = cross[cross_size..];
            const time_token = global[0..channels];
            if (negative) |neg| {
                if (neg.mask.len != prompt_tokens) return error.InvalidPromptShape;
                try applyPromptPadding(neg, &self.padding, null_cross[0 .. prompt_tokens * channels]);
                @memcpy(null_cross[prompt_tokens * channels ..], time_token);
            } else @memset(null_cross, 0);
            @memcpy(global[channels..], time_token);
        }
    }
};
