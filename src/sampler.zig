//! Pingpong rectified-flow sampling. A session owns one generation's GPU state.
const std = @import("std");
const abi = @import("kernel_abi");
const dit = @import("dit.zig");
const metal = @import("metal.zig");
const Allocator = std.mem.Allocator;
const Slice = metal.BufferSlice;
const MetalCtx = metal.MetalCtx;
const C = dit.IO_CHANNELS;

pub fn buildPingpongSchedule(out: []f32, sigma_max: f32, use_logsnr_shift: bool) !void {
    @setFloatMode(.strict);
    if (out.len < 2 or !std.math.isFinite(sigma_max) or sigma_max <= 0 or sigma_max > 1)
        return error.InvalidSchedule;
    const steps = out.len - 1;
    const delta = -sigma_max / @as(f32, @floatFromInt(steps));
    out[0] = sigma_max;
    for (out[1..steps], 1..) |*t, i| {
        const linear = sigma_max + @as(f32, @floatFromInt(i)) * delta;
        const logsnr: f32 = 2.0 - linear * 8.2;
        t.* = if (use_logsnr_shift) 1.0 / (1.0 + @exp(logsnr)) else linear;
    }
    out[steps] = 0;
}

const Gaussian = struct {
    state: u64,

    fn uniform(self: *Gaussian) f32 {
        self.state +%= 0x9e3779b97f4a7c15;
        var z = self.state;
        z = (z ^ (z >> 30)) *% 0xbf58476d1ce4e5b9;
        z = (z ^ (z >> 27)) *% 0x94d049bb133111eb;
        z ^= z >> 31;
        return (@as(f32, @floatFromInt(z >> 40)) + 1.0) * 0x1p-24;
    }

    fn fill(self: *Gaussian, out: []f16) void {
        for (0..out.len / 2) |i| {
            const radius = @sqrt(-2.0 * @log(self.uniform()));
            const angle = 2.0 * std.math.pi * self.uniform();
            out[2 * i] = @floatCast(radius * @cos(angle));
            out[2 * i + 1] = @floatCast(radius * @sin(angle));
        }
    }
};

pub const Mode = union(enum) {
    text_to_audio,
    audio_to_audio: []align(1) const f16,
    /// Binary mask [T]. One retains original audio, zero regenerates it.
    inpaint: struct { latents: []align(1) const f16, mask: []const u8 },
};

pub const Options = struct {
    latent: u32,
    steps: usize = 8,
    sigma_max: f32 = 1,
    use_logsnr_shift: bool = true,
    cfg: f32 = 1,
    apg: f32 = 0,
    seed: u64 = 42,
    mode: Mode = .text_to_audio,
};

pub const Replay = struct {
    /// Overrides the starting state (after A2A mixing, if enabled).
    x_init: ?[]align(1) const f16 = null,
    /// Packed [steps-1, C, T], borrowed through the last sampling step.
    eps: ?[]align(1) const f16 = null,
    schedule: ?[]align(1) const f32 = null,
};

const Slot = enum { x0, x1, batch_x, velocity, noise, projection, init, mask, local };
const slot_count = @typeInfo(Slot).@"enum".field_names.len;

pub const SamplerSession = Session(dit.DiT);

pub fn Session(comptime DiT: type) type {
    return struct {
        const Self = @This();
        allocator: Allocator,
        model: *DiT,
        prepared: DiT.Context = .{},
        buffers: [slot_count]?metal.MetalBuf = @splat(null),
        schedule: std.ArrayList(f32) = .empty,
        latent: u32 = 0,
        cfg: f32 = 1,
        apg: f32 = 0,
        eps: ?[]align(1) const f16 = null,
        rng: Gaussian = undefined,
        batch_kernel: metal.KernelId,
        apg_kernel: metal.KernelId,
        sample_kernel: metal.KernelId,
        index: usize = 0,
        prepare_gpu_ms: f64 = 0,
        ready: bool = false,
        paste_back: bool = false,

        pub fn init(allocator: Allocator, model: *DiT, ctx: MetalCtx) !Self {
            return .{
                .allocator = allocator,
                .model = model,
                .batch_kernel = try ctx.getKernel("am_dit_cfg_batch"),
                .apg_kernel = try ctx.getKernel("am_dit_apg"),
                .sample_kernel = try ctx.getKernel("am_dit_sample"),
            };
        }

        pub fn deinit(self: *Self) void {
            self.prepared.deinit();
            for (self.buffers) |slot| if (slot) |b| b.deinit();
            self.schedule.deinit(self.allocator);
            self.* = undefined;
        }

        fn reserve(self: *Self, ctx: MetalCtx, slot: Slot, bytes: usize) !void {
            const buffer = &self.buffers[@backingInt(slot)];
            if (buffer.*) |old| if (old.len() >= bytes) return;
            const replacement = try ctx.allocShared(bytes);
            if (buffer.*) |old| old.deinit();
            buffer.* = replacement;
        }

        fn get(self: *Self, slot: Slot) Slice {
            return Slice.whole(&self.buffers[@backingInt(slot)].?);
        }

        fn half(self: *Self, slot: Slot) []f16 {
            return self.get(slot).buf.asSlice(f16);
        }

        fn stateSlot(index: usize) Slot {
            return if (index % 2 == 0) .x0 else .x1;
        }

        /// Builds and submits the step-invariant caches. Raw cross and global
        /// inputs are already in CFG batch order (positive, then null/negative).
        pub fn prepare(self: *Self, ctx: MetalCtx, options: Options, cross_raw: Slice, global_raw: Slice, replay: Replay) !void {
            const batch: u32 = if (options.cfg == 1) 1 else 2;
            const shape: dit.Shape = .{ .batch = batch, .latent = options.latent };
            try shape.validate();
            if (!std.math.isFinite(options.cfg) or !std.math.isFinite(options.apg) or options.apg < 0 or options.apg > 1)
                return error.InvalidGuidance;
            if (options.steps == 0 or options.steps == std.math.maxInt(usize)) return error.InvalidSchedule;
            const count = options.latent * C;
            const length = options.latent;
            if (replay.x_init) |x| if (x.len != count) return error.InvalidReplayShape;
            if (replay.eps) |eps| {
                if (eps.len != try std.math.mul(usize, options.steps - 1, count)) return error.InvalidReplayShape;
            }
            switch (options.mode) {
                .text_to_audio => {},
                .audio_to_audio => |latents| {
                    if (options.sigma_max < 0.01) return error.InvalidAudioSigma;
                    if (latents.len != count) return error.InvalidAudioShape;
                },
                .inpaint => |paint| {
                    if (paint.latents.len != count or paint.mask.len != length) return error.InvalidAudioShape;
                    for (paint.mask) |m| if (m > 1) return error.InvalidInpaintMask;
                },
            }
            self.ready = false;
            try self.schedule.resize(self.allocator, options.steps + 1);
            try buildPingpongSchedule(self.schedule.items, options.sigma_max, options.use_logsnr_shift);
            if (replay.schedule) |schedule| {
                if (schedule.len != options.steps + 1 or schedule[0] != options.sigma_max or schedule[options.steps] != 0)
                    return error.InvalidSchedule;
                for (schedule[0..options.steps]) |t| {
                    if (!std.math.isFinite(t) or t <= 0 or t > 1) return error.InvalidSchedule;
                }
                @memcpy(self.schedule.items, schedule);
            }

            const bytes = count * @sizeOf(f16);
            for ([_]Slot{ .x0, .x1, .noise }) |slot| try self.reserve(ctx, slot, bytes);
            try self.reserve(ctx, .velocity, batch * bytes);
            if (batch == 2) try self.reserve(ctx, .batch_x, 2 * bytes);
            try self.reserve(ctx, .projection, @sizeOf(f32));

            var rng: Gaussian = .{ .state = options.seed };
            const x = self.half(.x0)[0..count];
            if (replay.x_init) |initial| {
                @memcpy(x, initial);
            } else {
                rng.fill(x);
                if (options.mode == .audio_to_audio) {
                    const keep: f16 = @floatCast(1.0 - options.sigma_max);
                    const sigma: f16 = @floatCast(options.sigma_max);
                    for (x, options.mode.audio_to_audio) |*dest, init_latent| {
                        dest.* = @as(f16, init_latent * keep) + @as(f16, dest.* * sigma);
                    }
                }
            }
            var local: ?Slice = null;
            if (options.mode == .inpaint) {
                try self.reserve(ctx, .init, bytes);
                try self.reserve(ctx, .mask, length * @sizeOf(f16));
                try self.reserve(ctx, .local, batch * length * dit.LOCAL_ADD_COND_DIM * @sizeOf(f16));
                const paint = options.mode.inpaint;
                @memcpy(self.half(.init)[0..count], paint.latents);
                const mask = self.half(.mask)[0..length];
                for (mask, paint.mask) |*out, m| out.* = @floatFromInt(m);
                const rows = self.half(.local);
                for (mask, 0..) |m, t| {
                    const row = rows[t * dit.LOCAL_ADD_COND_DIM ..][0..dit.LOCAL_ADD_COND_DIM];
                    row[0] = m;
                    for (row[1..], 0..) |*v, c| v.* = if (m == 1) paint.latents[c * length + t] else 0;
                }
                const local_count = length * dit.LOCAL_ADD_COND_DIM;
                if (batch == 2) @memcpy(rows[local_count..][0..local_count], rows[0..local_count]);
                local = self.get(.local);
            }

            try self.model.reserve(ctx, shape);
            try self.prepared.reserve(ctx, shape, local != null);
            try ctx.begin(false);
            errdefer ctx.discard();
            try self.model.prepareContextInto(ctx, cross_raw, global_raw, local, &self.prepared);
            self.prepare_gpu_ms = try ctx.commitWait();
            self.latent = length;
            self.cfg = options.cfg;
            self.apg = options.apg;
            self.paste_back = local != null;
            self.eps = replay.eps;
            self.rng = rng;
            self.index = 0;
            self.ready = true;
        }

        pub fn totalSteps(self: *const Self) usize {
            return if (self.ready) self.schedule.items.len - 1 else 0;
        }

        pub fn done(self: *const Self) bool {
            return self.ready and self.index == self.totalSteps();
        }

        /// Current [1,C,T] state, available after prepare or a completed step.
        /// The slice may be overwritten by a later sampling step or prepare.
        pub fn state(self: *Self) !Slice {
            if (!self.ready) return error.UnpreparedSampler;
            return self.get(stateSlot(self.index)).subslice(0, self.latent * C * @sizeOf(f16));
        }

        /// Executes exactly one sampling step and returns its GPU duration in ms.
        pub fn step(self: *Self, ctx: MetalCtx) !f64 {
            if (!self.ready) return error.UnpreparedSampler;
            if (self.done()) return error.SamplingComplete;
            const i = self.index;
            const count = self.latent * C;
            const current = self.schedule.items[i];
            const next = self.schedule.items[i + 1];
            const mix = i + 1 < self.totalSteps() and next > 0;
            const paste = self.paste_back and i + 1 == self.totalSteps();
            const guided = self.cfg != 1;
            const params: abi.AMDitSample = .{
                .count = count,
                .latent = self.latent,
                .flags = (if (mix) @as(u32, abi.AM_DIT_SAMPLE_NOISE) else 0) |
                    (if (paste) @as(u32, abi.AM_DIT_SAMPLE_PASTE) else 0),
                .current = current,
                .next = next,
                .cfg = self.cfg,
                .apg = self.apg,
            };
            var rng = self.rng;
            if (mix) {
                const noise = self.half(.noise)[0..count];
                if (self.eps) |eps| @memcpy(noise, eps[i * count ..][0..count]) else rng.fill(noise);
            }

            try ctx.begin(false);
            errdefer ctx.discard();
            const x = try self.state();
            const velocity = self.get(.velocity);
            const noise = self.get(.noise);
            const projection = self.get(.projection);
            const output = self.get(stateSlot(i + 1));
            const grid: metal.Grid = .{ count / 128, 1, 1 };
            if (guided) {
                const batch_x = self.get(.batch_x);
                x.setOn(ctx, 0);
                batch_x.setOn(ctx, 1);
                ctx.dispatchThreadgroups(self.batch_kernel, grid, .{ 128, 1, 1 });
                try self.model.forwardStepInto(ctx, batch_x, &.{ current, current }, &self.prepared, velocity);
                if (params.apg > 0) {
                    x.setOn(ctx, 0);
                    velocity.setOn(ctx, 1);
                    projection.setOn(ctx, 2);
                    ctx.setBytes(std.mem.asBytes(&params), 3);
                    ctx.dispatchThreadgroups(self.apg_kernel, .{ 1, 1, 1 }, .{ 256, 1, 1 });
                }
            } else try self.model.forwardStepInto(ctx, x, &.{current}, &self.prepared, velocity);

            const init_audio = if (paste) self.get(.init) else x;
            const mask = if (paste) self.get(.mask) else x;
            for ([_]Slice{ x, velocity, noise, projection, init_audio, mask, output }, 0..) |buf, slot| {
                buf.setOn(ctx, @intCast(slot));
            }
            ctx.setBytes(std.mem.asBytes(&params), 7);
            ctx.dispatchThreadgroups(self.sample_kernel, grid, .{ 128, 1, 1 });
            const ms = try ctx.commitWait();
            self.index += 1;
            self.rng = rng;
            return ms;
        }

        /// Returns total GPU duration of the remaining steps, excluding prepare.
        pub fn runAll(self: *Self, ctx: MetalCtx) !f64 {
            if (!self.ready) return error.UnpreparedSampler;
            var ms: f64 = 0;
            while (!self.done()) ms += try self.step(ctx);
            return ms;
        }
    };
}
