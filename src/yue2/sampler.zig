//! Ruach's request-local score and music distributions.
const std = @import("std");
const common = @import("common.zig");
const prompt = @import("../qwen_bpe.zig");

pub const Candidate = common.Philox4x32.Candidate;

pub const Phase = enum {
    score,
    music,

    pub fn range(self: Phase) Range {
        return switch (self) {
            .score => .{ .lo = 0, .hi = prompt.EOD, .eos = prompt.ABC_END },
            .music => .{ .lo = prompt.MUSIC_CODE_BASE, .hi = prompt.MUSIC_CODE_BASE + prompt.MUSIC_CODE_COUNT, .eos = prompt.MUSIC_END },
        };
    }

    pub fn defaults(self: Phase) Settings {
        return switch (self) {
            .score => .{ .temperature = 0.98, .top_p = 0.95, .top_k = 50, .repetition_penalty = 1.005, .penalty_window = 100, .min_tokens = 200, .max_tokens = 6144 },
            .music => .{ .temperature = 0.92, .top_p = 0.95, .top_k = 100, .repetition_penalty = 1.3, .penalty_window = 100, .min_tokens = 750, .max_tokens = 12000 },
        };
    }
};

pub const Range = struct {
    lo: u32,
    hi: u32,
    eos: u32,

    pub fn start(self: Range) u32 {
        return @min(self.lo, self.eos);
    }

    pub fn end(self: Range) u32 {
        return @max(self.hi, self.eos + 1);
    }
};

pub const Settings = struct {
    temperature: f32,
    top_p: f32,
    top_k: usize,
    repetition_penalty: f32,
    penalty_window: usize,
    min_tokens: usize,
    max_tokens: usize,

    pub fn validate(self: Settings) !void {
        if (!(self.temperature >= 0 and self.temperature <= 5 and self.top_p > 0 and self.top_p <= 1 and
            self.top_k > 0 and self.repetition_penalty > 0 and std.math.isFinite(self.repetition_penalty) and
            self.penalty_window > 0 and self.penalty_window <= 100 and self.min_tokens <= self.max_tokens and self.max_tokens > 0))
            return error.InvalidArSamplingSettings;
    }
};

/// Branches are contiguous C, U, S rows for the same vocabulary window.
pub fn mix(out: []f32, logits: []const f32, mode: prompt.CfgMode, cfg_audio: f32, cfg_lyrics: f32) !void {
    @setFloatMode(.strict);
    const n = out.len;
    if (n == 0 or logits.len != n * mode.branches().len) return error.InvalidCfgLogits;
    const c = logits[0..n];
    switch (mode) {
        .none => @memcpy(out, c),
        .two_stream => for (out, c, logits[n..][0..n]) |*result, cc, u| {
            result.* = u + cfg_audio * (cc - u);
        },
        .three_stream => for (out, c, logits[n..][0..n], logits[2 * n ..][0..n]) |*result, cc, u, s| {
            result.* = u + cfg_audio * (s - u) + cfg_lyrics * (cc - s);
        },
    }
}

const Pow = fn (f32, f32) callconv(.c) f32;
const Exp = fn (f64) callconv(.c) f64;
extern "c" fn am_yue2_sampling_order([*]Candidate, usize, usize) usize;

pub const Sampler = struct {
    allocator: std.mem.Allocator,
    storage: std.ArrayList(Candidate) = .empty,
    pow: *const Pow,
    exp: *const Exp,

    pub fn init(allocator: std.mem.Allocator) !Sampler {
        return .{
            .allocator = allocator,
            .pow = try common.systemMath(Pow, "powf"),
            .exp = try common.systemMath(Exp, "exp"),
        };
    }

    pub fn deinit(self: *Sampler) void {
        self.storage.deinit(self.allocator);
    }

    /// Logits can start at phase.range().start() or any earlier absolute ID.
    /// The result borrows the sampler and is invalidated by its next draw.
    pub fn distribution(self: *Sampler, logits: []const f32, start: u32, settings: Settings, history: []const u32, step: u64, phase: Phase) ![]const Candidate {
        @setFloatMode(.strict);
        try settings.validate();
        const r = phase.range();
        if (start > r.start() or logits.len < r.end() - start) return error.InvalidSamplingLogits;
        const len = r.hi - r.lo + @as(u32, @intFromBool(step >= settings.min_tokens));
        try self.storage.resize(self.allocator, len);
        const scores = self.storage.items;
        // Scale the dense vocabulary in one pass. Recompute the small number
        // of penalized entries below from their original, unscaled logits.
        const divisor = if (settings.temperature == 0) 1 else settings.temperature;
        var max_magnitude: u32 = 0;
        for (scores[0 .. r.hi - r.lo], r.lo..r.hi) |*candidate, id| {
            const raw = logits[id - start];
            max_magnitude = @max(max_magnitude, @as(u32, @bitCast(raw)) & 0x7fffffff);
            candidate.* = .{ .id = @intCast(id), .score = raw / divisor };
        }
        if (max_magnitude >= 0x7f800000) return error.NonfiniteArLogit;
        if (step >= settings.min_tokens) {
            const raw = logits[r.eos - start];
            if (!std.math.isFinite(raw)) return error.NonfiniteArLogit;
            scores[len - 1] = .{ .id = r.eos, .score = raw / divisor };
        }

        if (settings.repetition_penalty != 1) {
            const tail = history[history.len -| settings.penalty_window..];
            for (tail, 0..) |id, i| {
                if (id < r.lo or id >= r.hi or std.mem.indexOfScalar(u32, tail[0..i], id) != null) continue;
                const count = 1 + std.mem.countScalar(u32, tail[i + 1 ..], id);
                const alpha = self.pow(settings.repetition_penalty, @floatFromInt(count));
                const raw = logits[id - start];
                const penalized = if (raw < 0) raw * alpha else raw / alpha;
                scores[id - r.lo].score = penalized / divisor;
            }
        }
        if (settings.temperature == 0) {
            var best: usize = 0;
            for (scores[1..], 1..) |candidate, i| {
                if (candidate.score > scores[best].score) best = i;
            }
            scores[0] = scores[best];
            return scores[0..1];
        }

        const kept = scores[0..am_yue2_sampling_order(scores.ptr, scores.len, @min(settings.top_k, scores.len))];
        if (settings.top_p >= 1) return kept;
        const top = kept[0].score;
        const sum = self.normalizer(kept);
        var cumulative: f64 = 0;
        for (kept, 0..) |candidate, i| {
            if (i > 0 and cumulative > settings.top_p) return kept[0..i];
            cumulative += self.exp(candidate.score - top) / sum;
        }
        return kept;
    }

    pub fn draw(self: *Sampler, logits: []const f32, start: u32, settings: Settings, history: []const u32, seed: u64, step: u64, phase: Phase) !u32 {
        const candidates = try self.distribution(logits, start, settings, history, step, phase);
        if (settings.temperature == 0) return candidates[0].id;
        return common.Philox4x32.draw(seed, step, candidates);
    }

    /// Dense probabilities with the same F32 rounding as the draw.
    pub fn probabilities(self: Sampler, candidates: []const Candidate, out: []f32, start: u32) !void {
        @setFloatMode(.strict);
        @memset(out, 0);
        if (candidates.len == 0) return;
        const top = candidates[0].score;
        const sum = self.normalizer(candidates);
        for (candidates) |candidate| {
            if (candidate.id < start or candidate.id - start >= out.len) return error.InvalidSamplingLogits;
            out[candidate.id - start] = @floatCast(self.exp(candidate.score - top) / sum);
        }
    }

    fn normalizer(self: Sampler, candidates: []const Candidate) f64 {
        @setFloatMode(.strict);
        var sum: f64 = 0;
        const top = candidates[0].score;
        for (candidates) |candidate| sum += self.exp(candidate.score - top);
        return sum;
    }
};
