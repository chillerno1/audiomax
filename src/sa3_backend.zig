//! Shared Stable Audio 3 generation pipeline and Medium backend.
const std = @import("std");
const api = @import("backend.zig");
const metal = @import("metal.zig");
const T5Gemma = @import("t5gemma.zig").T5Gemma;
const cond = @import("conditioner.zig");
const sampler = @import("sampler.zig");
const wav = @import("wav.zig");
const weights = @import("model_weights.zig");
const Allocator = std.mem.Allocator;
const Slice = metal.BufferSlice;

const Medium = Implementation(@import("dit.zig"), @import("same_l.zig"), api.default_model, weights.archives, true);
pub const Backend = Medium.BackendImpl;
pub const Job = Medium.JobImpl;

pub fn Implementation(
    comptime dit: type,
    comptime codec: type,
    comptime id: []const u8,
    comptime archives: anytype,
    comptime audio_input: bool,
) type {
    return struct {
        const defaults: api.Defaults = .{ .seconds = 30, .steps = 8, .cfg = 1, .apg = 1, .sigma_max = 1, .init_noise_level = if (audio_input) 0.65 else null };
        const Session = sampler.Session(dit.DiT);

        pub const BackendImpl = struct {
            dir: []const u8,
            precision: codec.Precision,
            missing: [archives.len][]const u8 = undefined,
            missing_count: usize = 0,
            weight_bytes: u64 = 0,
            loaded: ?Resident = null,

            pub fn discover(allocator: Allocator, io: std.Io, dir: []const u8, precision: codec.Precision) !BackendImpl {
                var self: BackendImpl = .{ .dir = dir, .precision = precision };
                inline for (archives) |archive| {
                    const path = try std.fs.path.join(allocator, &.{ dir, archive.file });
                    defer allocator.free(path);
                    const stat = std.Io.Dir.cwd().statFile(io, path, .{}) catch null;
                    if (dir.len > 0 and stat != null and stat.?.kind == .file and stat.?.size > 0) {
                        self.weight_bytes += stat.?.size + 64 * archive.keys;
                        if (!audio_input and std.mem.eql(u8, archive.file, codec.filename))
                            self.weight_bytes += codec.packed_mapping_bytes;
                    } else {
                        self.missing[self.missing_count] = archive.file;
                        self.missing_count += 1;
                    }
                }
                return self;
            }

            pub fn backend(self: *BackendImpl) api.AudioBackend {
                return .{ .ptr = self, .vtable = &.{
                    .describe = describe,
                    .estimate = estimate,
                    .load = load,
                    .isLoaded = isLoaded,
                    .residentBytes = residentBytes,
                    .unload = unload,
                    .startJob = startJob,
                } };
            }

            fn describe(ptr: *const anyopaque) api.ModelDescriptor {
                const self: *const BackendImpl = @ptrCast(@alignCast(ptr));
                return .{
                    .id = id,
                    .family = .diffusion,
                    .version = "3",
                    .available = self.missing_count == 0,
                    .missing_components = self.missing[0..self.missing_count],
                    .sample_rate = wav.sample_rate,
                    .channels = wav.channels,
                    .max_seconds = 380,
                    .duration_semantics = .exact,
                    .accepted_input_roles = if (audio_input) &.{ .prompt, .negative_prompt, .init_audio, .inpaint_audio } else &.{ .prompt, .negative_prompt },
                    .supports = .{ .loras = true, .negative_prompt = true, .steps = true, .cfg = true, .apg = true, .audio_to_audio = audio_input, .inpainting = audio_input },
                    .defaults = defaults,
                };
            }

            fn estimate(ptr: *const anyopaque, request: api.Request) !api.ResourceEstimate {
                const self: *const BackendImpl = @ptrCast(@alignCast(ptr));
                if (!audio_input) try request.validate(describe(ptr));
                const config = try Config.init(request);
                const length: u64 = config.latents;
                const batch: u64 = if (config.cfg == 1) 1 else 2;
                const rows = batch * (length + dit.NUM_MEMORY_TOKENS);
                const same_length = if (audio_input) (if (config.pcm != null) length else @min(length, codec.kernel_size)) else codec.kernel_size + 2;
                const same_bytes = same_length * 4 * (codec.SUB_CHUNK_SIZE *
                    (7 * codec.DIM + codec.FF_INNER + codec.ROPE_DIMS) + codec.STRIDE * codec.OUT_CHANNELS);
                const dit_bytes = 2 * (rows * (2 * dit.IO_CHANNELS + 13 * dit.EMBED_DIM + dit.FF_INNER) +
                    dit.DEPTH * batch * (3 * cond.cross_tokens + if (config.paint != null) length else 1) * dit.EMBED_DIM);
                return .{
                    .weight_bytes = self.weight_bytes,
                    .scratch_bytes = (128 << 20) + dit_bytes + same_bytes + length * 112_000,
                    .estimated_units = config.totalUnits(),
                };
            }

            fn load(ptr: *anyopaque, ctx: api.Context) !void {
                const self: *BackendImpl = @ptrCast(@alignCast(ptr));
                if (self.loaded != null) return;
                if (self.missing_count != 0) return error.ModelUnavailable;
                var t5 = try T5Gemma.init(ctx.allocator, ctx.io, ctx.metal, self.dir);
                errdefer t5.deinit();
                var metrics: weights.Metrics = undefined;
                var diffusion = try dit.DiT.load(ctx.allocator, ctx.io, ctx.metal, self.dir, &metrics);
                errdefer diffusion.deinit();
                var decoder = try codec.Decoder.loadWithPrecision(ctx.allocator, ctx.io, ctx.metal, self.dir, self.precision);
                errdefer decoder.deinit();
                const encoder = if (audio_input) try codec.Encoder.loadWithPrecision(ctx.allocator, ctx.io, ctx.metal, self.dir, self.precision) else {};
                self.loaded = .{ .t5 = t5, .diffusion = diffusion, .decoder = decoder, .encoder = encoder };
                errdefer {
                    if (audio_input) self.loaded.?.encoder.deinit();
                    self.loaded = null;
                }
                const resident = &self.loaded.?;
                resident.session = try Session.init(ctx.allocator, &resident.diffusion, ctx.metal);
            }

            fn isLoaded(ptr: *const anyopaque) bool {
                const self: *const BackendImpl = @ptrCast(@alignCast(ptr));
                return self.loaded != null;
            }

            fn residentBytes(ptr: *const anyopaque) u64 {
                const self: *const BackendImpl = @ptrCast(@alignCast(ptr));
                const r = if (self.loaded) |*loaded| loaded else return 0;
                var bytes: u64 = r.t5.weights.arena.byte_len + r.diffusion.bundle.arena.byte_len +
                    if (audio_input) r.decoder.model.bundle.arena.byte_len + r.encoder.model.bundle.arena.byte_len else r.decoder.residentBytes();
                bytes += r.t5.scratch.buffer.len() + r.t5.rope.len();
                if (r.diffusion.scratch.storage.buffer) |b| bytes += b.len();
                if (r.session.prepared.storage.buffer) |b| bytes += b.len();
                for (r.session.buffers) |slot| if (slot) |b| {
                    bytes += b.len();
                };
                if (r.codec_scratch) |*scratch| for (scratch.buffers) |b| {
                    bytes += b.len();
                };
                return bytes;
            }

            fn unload(ptr: *anyopaque) void {
                const self: *BackendImpl = @ptrCast(@alignCast(ptr));
                if (self.loaded) |*r| {
                    r.adapters.clear(r.diffusion.bundle.arena.allocator);
                    r.session.deinit();
                    if (r.codec_scratch) |*s| s.deinit();
                    if (audio_input) r.encoder.deinit();
                    r.decoder.deinit();
                    r.diffusion.deinit();
                    r.t5.deinit();
                    self.loaded = null;
                }
            }

            fn startJob(ptr: *anyopaque, ctx: api.Context, request: api.Request) !api.AudioJob {
                const self: *BackendImpl = @ptrCast(@alignCast(ptr));
                const job = try self.start(ctx, request);
                return .{ .ptr = job, .vtable = &.{ .advance = JobImpl.tick, .deinit = JobImpl.destroy, .cancel = JobImpl.cancel } };
            }

            pub fn decodeFixture(self: *BackendImpl, ctx: api.Context, input: Slice, output: Slice, latents: u32) !void {
                const resident = if (self.loaded) |*r| r else return error.ModelNotLoaded;
                _ = try resident.decoder.decodeChunked(ctx.metal, try resident.scratch(ctx.metal, @min(latents, codec.kernel_size)), input, output, latents);
            }

            pub fn start(self: *BackendImpl, ctx: api.Context, request: api.Request) !*JobImpl {
                try request.validate(describe(self));
                const config = try Config.init(request);
                const resident = if (self.loaded) |*r| r else return error.ModelNotLoaded;
                if (resident.active_job) return error.ModelBusy;
                try resident.adapters.apply(ctx.allocator, &resident.diffusion.bundle, id, request.options.loras);
                const job = try ctx.allocator.create(JobImpl);
                resident.active_job = true;
                job.* = .{
                    .resident = resident,
                    .allocator = ctx.allocator,
                    .request = request,
                    .config = config,
                    .started = .now(ctx.io, .awake),
                    .timings = .{
                        .seed = request.seed orelse randomSeed(ctx.io),
                        .frames = config.frames,
                        .sample_rate = wav.sample_rate,
                        .channels = wav.channels,
                    },
                };
                return job;
            }
        };

        const Resident = struct {
            t5: T5Gemma,
            diffusion: dit.DiT,
            decoder: codec.Decoder,
            encoder: if (audio_input) codec.Encoder else void,
            session: Session = undefined,
            codec_scratch: ?codec.Scratch = null,
            active_job: bool = false,
            adapters: @import("lora.zig").State = .{},

            fn scratch(self: *Resident, ctx: metal.MetalCtx, length: u32) !*codec.Scratch {
                if (audio_input) {
                    if (self.codec_scratch) |*s| {
                        try s.reserve(ctx, length);
                    } else self.codec_scratch = try codec.Scratch.initSized(ctx, length);
                } else if (self.codec_scratch == null) self.codec_scratch = try codec.Scratch.init(ctx);
                return &self.codec_scratch.?;
            }
        };

        const Span = struct { start: usize, end: usize };
        const Config = struct {
            seconds: f64,
            frames: usize,
            latents: u32,
            steps: u32,
            cfg: f32,
            apg: f32,
            sigma: f32,
            pcm: ?wav.Pcm,
            paint: ?Span,

            fn init(request: api.Request) !Config {
                @setFloatMode(.strict);
                const o = request.options;
                const seconds = o.seconds orelse defaults.seconds;
                const steps = o.steps orelse defaults.steps.?;
                const cfg = o.cfg orelse defaults.cfg.?;
                const apg = o.apg orelse defaults.apg.?;
                if (!std.unicode.utf8ValidateSlice(request.prompt) or request.prompt.len > 64 << 10)
                    return error.InvalidPrompt;
                if (o.negative_prompt) |p| if (!std.unicode.utf8ValidateSlice(p) or p.len > 64 << 10)
                    return error.InvalidNegativePrompt;
                if (steps < 1 or steps > 16) return error.InvalidSteps;
                if (!std.math.isFinite(cfg) or cfg < 0) return error.InvalidCfg;
                if (!std.math.isFinite(apg) or apg < 0 or apg > 1) return error.InvalidApg;
                if (o.sigma_max) |sigma| if (!std.math.isFinite(sigma) or sigma <= 0 or sigma > 1)
                    return error.InvalidSigmaMax;
                if (o.init_noise_level) |noise| if (!std.math.isFinite(noise) or noise < 0.01 or noise > 1)
                    return error.InvalidInitNoiseLevel;
                if (o.init_audio != null and o.inpaint_audio != null) return error.AmbiguousAudioInput;
                const audio = if (audio_input) o.inpaint_audio orelse o.init_audio else null;
                const pcm = if (audio) |bytes| blk: {
                    if (bytes.len > api.max_audio_bytes) return error.AudioTooLong;
                    const decoded = try wav.inspectPcm(bytes);
                    if (decoded.frames() == 0) return error.EmptyAudio;
                    break :blk decoded;
                } else null;
                const paint: ?Span = if (audio_input and o.inpainting()) blk: {
                    if (pcm == null) return error.MissingInpaintAudio;
                    if (o.init_noise_level != null) return error.UnexpectedInitNoiseLevel;
                    const start = o.inpaint_start orelse return error.MissingInpaintStart;
                    const end = o.inpaint_end orelse return error.MissingInpaintEnd;
                    if (!std.math.isFinite(start) or !std.math.isFinite(end) or start < 0 or end <= start or end > seconds)
                        return error.InvalidInpaintRange;
                    const first = try wav.samplesForSeconds(start);
                    const last = try wav.samplesForSeconds(end);
                    if (first == last) return error.InvalidInpaintRange;
                    break :blk .{ .start = first, .end = last };
                } else null;
                if (o.init_noise_level != null and pcm == null) return error.MissingInitAudio;
                const a2a = audio_input and pcm != null and paint == null;
                if (a2a and o.init_noise_level != null and o.sigma_max != null) return error.AmbiguousAudioSigma;
                const sigma = if (a2a) o.init_noise_level orelse o.sigma_max orelse defaults.init_noise_level.? else o.sigma_max orelse defaults.sigma_max.?;
                if (a2a and sigma < 0.01) return error.InvalidInitNoiseLevel;
                return .{
                    .seconds = seconds,
                    .frames = try wav.samplesForSeconds(seconds),
                    .latents = @intCast(try wav.latentsForSeconds(seconds)),
                    .steps = steps,
                    .cfg = cfg,
                    .apg = apg,
                    .sigma = sigma,
                    .pcm = pcm,
                    .paint = paint,
                };
            }

            fn totalUnits(self: Config) u64 {
                const chunks = if (!audio_input) codec.chunkCount(self.latents) else if (self.latents <= codec.kernel_size) 1 else 1 + (self.latents - codec.overlap - 1) / codec.chunk_size;
                return 3 + @as(u64, @intFromBool(self.pcm != null)) + self.steps + chunks;
            }
        };

        pub const JobImpl = struct {
            const Stage = enum { t5, encode, prep, sample, decode, wav, done };

            resident: *Resident,
            allocator: Allocator,
            request: api.Request,
            config: Config,
            started: std.Io.Clock.Timestamp,
            timings: api.Timings,
            stage: Stage = .t5,
            units: u64 = 0,
            cancelled: bool = false,
            cross: ?metal.MetalBuf = null,
            global: ?metal.MetalBuf = null,
            encoded: ?[]f16 = null,
            latents_f32: ?metal.MetalBuf = null,
            patches: ?metal.MetalBuf = null,
            decode: ?codec.DecodeSession = null,

            // Fixture replay only, referenced for the lifetime of the job.
            replay: sampler.Replay = .{},
            float_audio: ?[]f32 = null,
            capture_float: bool = false,

            fn tick(ptr: *anyopaque, ctx: api.Context) !api.StepResult {
                const self: *JobImpl = @ptrCast(@alignCast(ptr));
                return self.advance(ctx);
            }

            pub fn destroy(ptr: *anyopaque) void {
                const self: *JobImpl = @ptrCast(@alignCast(ptr));
                for ([_]?metal.MetalBuf{ self.cross, self.global, self.latents_f32, self.patches }) |buf| if (buf) |b| b.deinit();
                if (self.encoded) |samples| self.allocator.free(samples);
                if (self.float_audio) |samples| self.allocator.free(samples);
                self.resident.session.eps = null;
                self.resident.active_job = false;
                self.allocator.destroy(self);
            }

            fn cancel(ptr: *anyopaque) void {
                const self: *JobImpl = @ptrCast(@alignCast(ptr));
                self.cancelled = true;
            }

            pub fn advance(self: *JobImpl, ctx: api.Context) !api.StepResult {
                if (self.cancelled) return .cancelled;
                const stage = self.stage;
                const start: std.Io.Clock.Timestamp = .now(ctx.io, .awake);
                const gpu = switch (stage) {
                    .t5 => try self.text(ctx),
                    .encode => if (audio_input) try self.encode(ctx) else unreachable,
                    .prep => try self.prepare(ctx),
                    .sample => try self.sample(ctx),
                    .decode => try self.decodeChunk(ctx),
                    .wav => {
                        const bytes = try self.finalize();
                        self.stage = .done;
                        self.timings.wav_ms = api.elapsedMs(start, ctx.io);
                        self.timings.wall_ms = api.elapsedMs(self.started, ctx.io);
                        self.timings.realtime_x = self.config.seconds * 1000.0 / self.timings.wall_ms;
                        return .{ .completed = .{ .wav = bytes, .timings = self.timings, .completed_units = self.units + 1, .final_stage = "wav" } };
                    },
                    .done => return error.JobComplete,
                };
                const elapsed = api.elapsedMs(start, ctx.io);
                switch (stage) {
                    .t5 => self.timings.t5_ms += elapsed,
                    .encode => self.timings.encode_ms += elapsed,
                    .prep => self.timings.prep_ms += elapsed,
                    .sample => self.timings.sample_ms += elapsed,
                    .decode => self.timings.decode_ms += elapsed,
                    else => unreachable,
                }
                self.timings.gpu_ms += gpu;
                self.timings.wall_ms = api.elapsedMs(self.started, ctx.io);
                self.units += 1;
                return .{ .working = .{
                    .stage = @tagName(stage),
                    .completed_units = self.units,
                    .total_units = self.config.totalUnits(),
                    .timings = self.timings,
                } };
            }

            fn text(self: *JobImpl, ctx: api.Context) !f64 {
                const batch: usize = if (self.config.cfg == 1) 1 else 2;
                const negative = if (batch == 2) self.request.options.negative_prompt else null;
                const prompts = [_][]const u8{ self.request.prompt, negative orelse "" };
                const result = try self.resident.t5.encode(ctx.metal, prompts[0..if (negative != null) @as(usize, 2) else 1], cond.prompt_tokens);
                const mask = result.mask_i32;
                const embeds = half(result.embeds_slice);
                const n = cond.prompt_tokens * cond.channels;
                if (self.cross == null) self.cross = try ctx.metal.allocShared(batch * cond.cross_tokens * cond.channels * 2);
                if (self.global == null) self.global = try ctx.metal.allocShared(batch * cond.channels * 2);
                try self.resident.diffusion.conditioner.buildCfgInto(
                    .{ .embeddings = embeds[0..n], .mask = mask[0..cond.prompt_tokens] },
                    if (negative != null) .{ .embeddings = embeds[n..][0..n], .mask = mask[cond.prompt_tokens..][0..cond.prompt_tokens] } else null,
                    @floatCast(self.config.seconds),
                    self.config.cfg,
                    self.cross.?.asSlice(f16),
                    self.global.?.asSlice(f16),
                );
                self.stage = if (audio_input and self.config.pcm != null) .encode else .prep;
                return result.gpu_ms;
            }

            fn source(pcm: wav.Pcm, frame: usize, channel: usize) f32 {
                const coordinate = frame * @as(u64, pcm.sample_rate);
                const index = coordinate / wav.sample_rate;
                if (index >= pcm.frames()) return 0;
                const fraction: f32 = @as(f32, @floatFromInt(coordinate % wav.sample_rate)) / wav.sample_rate;
                const left = pcm.sample(index, channel);
                return left + fraction * (pcm.sample(@min(index + 1, pcm.frames() - 1), channel) - left);
            }

            fn encode(self: *JobImpl, ctx: api.Context) !f64 {
                const length = self.config.latents;
                const patch_count = length * codec.STRIDE;
                const pcm = self.config.pcm.?;
                var input = try ctx.metal.allocShared(patch_count * codec.OUT_CHANNELS * 4);
                defer input.deinit();
                const data = input.asSlice(f32);
                for (0..wav.channels) |channel| {
                    for (0..wav.patch_size) |offset| {
                        const row = data[(channel * wav.patch_size + offset) * patch_count ..][0..patch_count];
                        for (row, 0..) |*value, p| value.* = source(pcm, p * wav.patch_size + offset, channel);
                    }
                }
                const count = length * codec.LATENT_DIM;
                var output = try ctx.metal.allocShared(count * 4);
                defer output.deinit();
                const scratch = try self.resident.scratch(ctx.metal, length);
                const gpu = try self.resident.encoder.encode(ctx.metal, scratch, .whole(&input), .whole(&output), length);
                const encoded = try self.allocator.alloc(f16, count);
                self.encoded = encoded;
                for (encoded, output.asSlice(f32)) |*out, value| out.* = @floatCast(value);
                self.stage = .prep;
                return gpu;
            }

            fn prepare(self: *JobImpl, ctx: api.Context) !f64 {
                var mask: [@import("dit.zig").MAX_LATENTS]u8 = undefined;
                const mode: sampler.Mode = if (self.config.paint) |span| blk: {
                    const used = mask[0..self.config.latents];
                    @memset(used, 1);
                    const first = span.start / wav.samples_per_latent;
                    const last = @min(used.len, (span.end + wav.samples_per_latent - 1) / wav.samples_per_latent);
                    @memset(used[first..last], 0);
                    break :blk .{ .inpaint = .{ .latents = self.encoded.?, .mask = used } };
                } else if (self.encoded) |encoded| .{ .audio_to_audio = encoded } else .text_to_audio;
                const session = &self.resident.session;
                try session.prepare(ctx.metal, .{
                    .latent = self.config.latents,
                    .steps = self.config.steps,
                    .sigma_max = self.config.sigma,
                    .cfg = self.config.cfg,
                    .apg = self.config.apg,
                    .seed = self.timings.seed,
                    .mode = mode,
                }, .whole(&self.cross.?), .whole(&self.global.?), self.replay);
                self.stage = .sample;
                return session.prepare_gpu_ms;
            }

            fn sample(self: *JobImpl, ctx: api.Context) !f64 {
                const session = &self.resident.session;
                const gpu = try session.step(ctx.metal);
                if (session.done()) self.stage = .decode;
                return gpu;
            }

            fn decodeChunk(self: *JobImpl, ctx: api.Context) !f64 {
                if (self.decode == null) {
                    const length = self.config.latents;
                    if (self.latents_f32 == null) self.latents_f32 = try ctx.metal.allocShared(length * codec.LATENT_DIM * 4);
                    if (self.patches == null) self.patches = try ctx.metal.allocShared(length * codec.OUT_CHANNELS * codec.STRIDE * 4);
                    for (self.latents_f32.?.asSlice(f32), half(try self.resident.session.state())) |*out, value| out.* = value;
                    const scratch = try self.resident.scratch(ctx.metal, @min(length, codec.kernel_size));
                    self.decode = try codec.DecodeSession.init(&self.resident.decoder, scratch, .whole(&self.latents_f32.?), .whole(&self.patches.?), length);
                }
                const chunk = (try self.decode.?.nextChunk(ctx.metal)).?;
                if (chunk.latents_completed == self.config.latents) self.stage = .wav;
                return chunk.gpu_ms;
            }

            fn finalize(self: *JobImpl) ![]u8 {
                const audio = try wav.patchedDecode(self.allocator, self.patches.?.asSlice(f32));
                errdefer self.allocator.free(audio);
                const trimmed = try wav.trimAudio(audio, self.config.seconds);
                if (self.config.paint) |span| {
                    const pcm = self.config.pcm.?;
                    const frames = self.config.frames;
                    for (0..wav.channels) |channel| {
                        const row = trimmed[channel * frames ..][0..frames];
                        for (row[0..span.start], 0..) |*x, i| x.* = source(pcm, i, channel);
                        for (row[span.end..], span.end..) |*x, i| x.* = source(pcm, i, channel);
                    }
                }
                const bytes = try wav.encodeWavBytes(self.allocator, trimmed, .{});
                if (self.config.paint) |span| {
                    const pcm = self.config.pcm.?;
                    if (pcm.sample_rate == wav.sample_rate) {
                        const end = @min(pcm.frames(), self.config.frames);
                        pastePcm(bytes, pcm, 0, @min(span.start, end));
                        pastePcm(bytes, pcm, span.end, end);
                    }
                }
                if (self.capture_float) self.float_audio = audio else self.allocator.free(audio);
                return bytes;
            }

            fn pastePcm(output: []u8, pcm: wav.Pcm, start: usize, end: usize) void {
                if (start >= end) return;
                for (start..end) |i| {
                    const dest = output[44 + i * 4 ..][0..4];
                    if (pcm.channels == 2) {
                        @memcpy(dest, pcm.bytes[i * 4 ..][0..4]);
                    } else {
                        const value = pcm.bytes[i * 2 ..][0..2];
                        @memcpy(dest[0..2], value);
                        @memcpy(dest[2..4], value);
                    }
                }
            }

            pub fn conditioning(self: *JobImpl) []const f16 {
                return self.cross.?.asSlice(f16);
            }

            pub fn state(self: *JobImpl) ![]const f16 {
                return half(try self.resident.session.state());
            }
        };
    };
}

fn half(slice: Slice) []align(2) f16 {
    return std.mem.bytesAsSlice(f16, @as([]align(2) u8, @alignCast(slice.ptr()[0..slice.byte_len])));
}

fn randomSeed(io: std.Io) u64 {
    var value: u64 = undefined;
    io.random(std.mem.asBytes(&value));
    return value;
}
