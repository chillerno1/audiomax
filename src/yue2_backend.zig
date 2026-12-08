//! Resumable YuE2 generation with budget-aware tower residency.
const std = @import("std");
const api = @import("backend.zig");
const gguf = @import("gguf.zig");
const prompt = @import("qwen_bpe.zig");
const wav = @import("wav.zig");
const ar = @import("yue2/ar.zig");
const common = @import("yue2/common.zig");
const flow = @import("yue2/flow.zig");
const sampling = @import("yue2/sampler.zig");
const vae = @import("yue2/vae.zig");

pub const Quant = enum { auto, bf16, q8_0 };
pub const Cot = prompt.Cot;
pub const id = "yue2-rs-ftw-4.6b";
const checkpoint_dir = "YuE2-RS-FTW-4.6B";
const components = [_][]const u8{ common.backbone_file, common.vae_file };
const defaults: api.Defaults = .{
    .seconds = 180,
    .steps = 48,
    .dual_cfg = .{ .audio = 2.4, .lyrics = 1.6 },
};
const max_text_bytes = 64 << 10;
const plan_retries = 2;
const config = common.YuE2Config.checkpoint;
const context_rows = config.max_position_embeddings;
const max_score = sampling.Phase.score.defaults().max_tokens;
const tokenizer_budget = 32 << 20;

const Location = struct {
    dir: []const u8,
    nested: bool = false,

    fn path(self: Location, allocator: std.mem.Allocator, file: []const u8) ![]u8 {
        return if (self.nested)
            std.fs.path.join(allocator, &.{ self.dir, checkpoint_dir, file })
        else
            std.fs.path.join(allocator, &.{ self.dir, file });
    }
};

const Resident = struct {
    paths: [components.len][]u8,
    backbone: gguf.GgufFile,
    tokenizer: prompt.Tokenizer,

    ar_engine: ?*ar.Engine = null,
    flow_engine: ?*flow.Engine = null,
    vae_engine: ?vae.Engine = null,

    fn releaseTower(self: *Resident, comptime name: []const u8) void {
        if (@field(self, name)) |*engine| engine.*.deinit();
        @field(self, name) = null;
    }

    fn releaseTowers(self: *Resident) void {
        self.releaseTower("ar_engine");
        self.releaseTower("flow_engine");
        self.releaseTower("vae_engine");
    }

    fn bytes(self: *const Resident) u64 {
        // Includes the mapped tokenizer metadata and a rounded hash table footprint.
        var towers: u64 = 0;
        if (self.ar_engine) |engine| towers += engine.residentBytes();
        if (self.flow_engine) |engine| towers += engine.residentBytes();
        if (self.vae_engine) |*engine| towers += engine.residentBytes();
        return towers + self.backbone.data_start + self.tokenizer.tokens.len * @sizeOf([]const u8) +
            16 * @as(u64, self.tokenizer.merges.capacity());
    }
};

pub const Backend = struct {
    location: Location,
    precision: vae.Precision,
    quant: Quant = .bf16,
    cot: Cot = .full,
    missing: [components.len][]const u8 = undefined,
    missing_count: usize = 0,
    loaded: ?Resident = null,
    active: ?*Job = null,
    cache_enabled: bool = true,

    pub fn discover(allocator: std.mem.Allocator, io: std.Io, models_dir: []const u8, yue2_dir: []const u8, precision: vae.Precision) !Backend {
        return discoverQuant(allocator, io, models_dir, yue2_dir, precision, .auto);
    }

    pub fn discoverQuant(allocator: std.mem.Allocator, io: std.Io, models_dir: []const u8, yue2_dir: []const u8, precision: vae.Precision, quant: Quant) !Backend {
        if (quant != .auto) return discoverSelected(allocator, io, models_dir, yue2_dir, precision, quant);
        const bf = try discoverSelected(allocator, io, models_dir, yue2_dir, precision, .bf16);
        if (bf.missing_count == 0) return bf;
        const q8 = try discoverSelected(allocator, io, models_dir, yue2_dir, precision, .q8_0);
        return if (q8.missing_count < bf.missing_count) q8 else bf;
    }

    fn discoverSelected(allocator: std.mem.Allocator, io: std.Io, models_dir: []const u8, yue2_dir: []const u8, precision: vae.Precision, quant: Quant) !Backend {
        if (yue2_dir.len != 0) return probe(allocator, io, precision, quant, .{ .dir = yue2_dir });
        const nested = try probe(allocator, io, precision, quant, .{ .dir = models_dir, .nested = true });
        if (nested.missing_count == 0) return nested;
        const direct = try probe(allocator, io, precision, quant, .{ .dir = models_dir });
        if (direct.missing_count < nested.missing_count) return direct;
        return nested;
    }

    fn probe(allocator: std.mem.Allocator, io: std.Io, precision: vae.Precision, quant: Quant, location: Location) !Backend {
        var self: Backend = .{ .location = location, .precision = precision, .quant = quant };
        for ([_][]const u8{ self.backboneFile(), common.vae_file }) |name| {
            if (location.dir.len != 0) {
                const path = try location.path(allocator, name);
                defer allocator.free(path);
                if (std.Io.Dir.cwd().statFile(io, path, .{})) |stat| {
                    if (stat.kind == .file and stat.size > 0) continue;
                } else |_| {}
            }
            self.missing[self.missing_count] = name;
            self.missing_count += 1;
        }
        return self;
    }

    fn backboneFile(self: *const Backend) []const u8 {
        return if (self.quant == .q8_0) common.q8_file else common.backbone_file;
    }

    pub fn backend(self: *Backend) api.AudioBackend {
        return .{ .ptr = self, .vtable = &.{
            .describe = describe,
            .estimate = estimate,
            .load = load,
            .isLoaded = isLoaded,
            .residentBytes = residentBytes,
            .setCacheEnabled = setCacheEnabled,
            .unload = unload,
            .startJob = startJob,
        } };
    }

    fn describe(ptr: *const anyopaque) api.ModelDescriptor {
        const self: *const Backend = @ptrCast(@alignCast(ptr));
        return .{
            .id = id,
            .family = .autoregressive,
            .version = "4.6B",
            .sample_rate = vae.sample_rate,
            .channels = vae.channels,
            .max_seconds = 480,
            .duration_semantics = .max_eos,
            .accepted_input_roles = &.{ .prompt, .lyrics },
            .supports = .{ .lyrics = true, .steps = true, .cfg = true, .dual_cfg = true, .cot = true },
            .defaults = defaults,
            .available = self.missing_count == 0,
            .missing_components = self.missing[0..self.missing_count],
        };
    }

    fn estimate(ptr: *const anyopaque, request: api.Request) !api.ResourceEstimate {
        const self: *const Backend = @ptrCast(@alignCast(ptr));
        const options = try Options.init(request, describe(ptr), self.cot);
        return options.resources(self.quant);
    }

    fn load(ptr: *anyopaque, ctx: api.Context) !void {
        const self: *Backend = @ptrCast(@alignCast(ptr));
        if (self.loaded != null) return;
        if (self.missing_count != 0) return error.ModelUnavailable;
        const backbone_path = try self.location.path(ctx.allocator, self.backboneFile());
        errdefer ctx.allocator.free(backbone_path);
        const vae_path = try self.location.path(ctx.allocator, common.vae_file);
        errdefer ctx.allocator.free(vae_path);
        var backbone = try gguf.GgufFile.open(ctx.allocator, backbone_path);
        errdefer backbone.deinit();
        try common.validateBackbone(&backbone, try common.YuE2Config.parse(ctx.allocator, &backbone));
        if ((backbone.get("lm_head.weight").?.dtype == .q8_0) != (self.quant == .q8_0))
            return error.InvalidYue2WeightType;
        var decoder = try gguf.GgufFile.open(ctx.allocator, vae_path);
        defer decoder.deinit();
        try common.validateVae(&decoder, try common.VaeConfig.parse(&decoder));
        const tokenizer = try prompt.Tokenizer.init(ctx.allocator, &backbone);
        self.loaded = .{ .paths = .{ backbone_path, vae_path }, .backbone = backbone, .tokenizer = tokenizer };
    }

    fn isLoaded(ptr: *const anyopaque) bool {
        const self: *const Backend = @ptrCast(@alignCast(ptr));
        return self.loaded != null;
    }

    fn residentBytes(ptr: *const anyopaque) u64 {
        const self: *const Backend = @ptrCast(@alignCast(ptr));
        const idle = if (self.loaded) |*resident| resident.bytes() else 0;
        return idle + if (self.active) |job| job.bytes() else 0;
    }

    fn setCacheEnabled(ptr: *anyopaque, enabled: bool) void {
        const self: *Backend = @ptrCast(@alignCast(ptr));
        std.debug.assert(self.active == null);
        self.cache_enabled = enabled;
        if (!enabled) if (self.loaded) |*resident| resident.releaseTowers();
    }

    fn unload(ptr: *anyopaque) void {
        const self: *Backend = @ptrCast(@alignCast(ptr));
        if (self.active) |job| Job.cancel(job);
        if (self.loaded) |*resident| {
            const allocator = resident.backbone.allocator;
            resident.releaseTowers();
            resident.tokenizer.deinit();
            resident.backbone.deinit();
            for (resident.paths) |path| allocator.free(path);
            self.loaded = null;
        }
    }

    fn startJob(ptr: *anyopaque, ctx: api.Context, request: api.Request) !api.AudioJob {
        const self: *Backend = @ptrCast(@alignCast(ptr));
        if (self.loaded == null) return error.ModelUnavailable;
        if (self.active != null) return error.ModelBusy;
        const options = try Options.init(request, describe(ptr), self.cot);
        var seed = request.seed orelse 0;
        if (request.seed == null) ctx.io.random(std.mem.asBytes(&seed));

        const resources = try options.resources(self.quant);
        const keep_towers = self.cache_enabled and resources.cached_peak_bytes.? <= ctx.metal.workingSetSize();
        if (!keep_towers) self.loaded.?.releaseTowers();
        const job = try ctx.allocator.create(Job);
        job.* = .{
            .owner = self,
            .keep_towers = keep_towers,
            .ctx = ctx,
            .options = options,
            .total_units = resources.estimated_units,
            .stage = if (options.cot == .off) .music else .score,
            .started = .now(ctx.io, .awake),
            .timings = .{ .seed = seed, .sample_rate = vae.sample_rate, .channels = vae.channels },
        };
        self.active = job;
        return .{ .ptr = job, .vtable = &.{ .advance = Job.advance, .cancel = Job.cancel, .deinit = Job.deinit } };
    }
};

const Options = struct {
    style: []const u8,
    cot: Cot,
    lyrics: []const u8,
    seconds: f64,
    steps: u32,
    cfg: api.DualCfg,

    fn init(request: api.Request, descriptor: api.ModelDescriptor, cot: Cot) !Options {
        @setFloatMode(.strict);
        try request.validate(descriptor);
        const o = request.options;
        const lyrics = o.lyrics orelse "";
        if (request.prompt.len > max_text_bytes) return error.PromptTooLong;
        if (!std.unicode.utf8ValidateSlice(request.prompt)) return error.InvalidPromptUtf8;
        if (!std.unicode.utf8ValidateSlice(lyrics)) return error.InvalidLyricsUtf8;
        const steps = o.steps orelse defaults.steps.?;
        if (steps < 1 or steps > 128) return error.InvalidSteps;
        if (o.dual_cfg != null and o.cfg != null) return error.AmbiguousCfg;
        const cfg = o.dual_cfg orelse if (o.cfg) |scalar| api.DualCfg{ .audio = scalar, .lyrics = scalar } else defaults.dual_cfg.?;
        if (!std.math.isFinite(cfg.audio) or !std.math.isFinite(cfg.lyrics) or cfg.audio < 0 or cfg.lyrics < 0)
            return error.InvalidArGuidance;
        return .{ .style = request.prompt, .cot = o.cot orelse cot, .lyrics = lyrics, .seconds = o.seconds orelse defaults.seconds, .steps = steps, .cfg = cfg };
    }

    fn resources(self: Options, quant: Quant) !api.ResourceEstimate {
        const tokens = try ar.musicTokenCap(self.seconds, 0);
        const branches = prompt.activeCfgMode(self.lyrics, self.cfg.audio, self.cfg.lyrics).branches().len;
        // One token per ASCII byte bounds BPE. For normalized Unicode use the
        // checkpoint's context limit, which also caps successful allocations.
        const text_rows = if (ascii(self.style) and ascii(self.lyrics))
            @min(context_rows, self.style.len +| self.lyrics.len +| (self.cot.instruction().len + 32))
        else
            context_rows;
        const score_tokens = if (self.cot == .off) 0 else max_score;
        const prefix_rows = @min(context_rows, text_rows + score_tokens);
        const score_rows = if (self.cot == .off) 0 else capacity(prefix_rows);
        const music_rows = capacity(prefix_rows + tokens);
        const kv_row_bytes = 2 * @sizeOf(f16) * config.num_hidden_layers * config.num_key_value_heads * config.head_dim;

        // Rounded tower sizes for the validated checkpoint schemas. AR scratch
        // includes overlapping prefill buffers during growth. Flow retains C.
        const ar_weights: u64 = if (quant == .q8_0) 2720 << 20 else 5120 << 20;
        const flow_weights: u64 = 3700 << 20;
        const vae_weights: u64 = 800 << 20;
        const ar_peak = ar_weights + (64 << 20) + kv_row_bytes * @max(score_rows, branches * music_rows);
        const flow_peak = flow_weights + kv_row_bytes * music_rows + (tokens + 2) * (80 << 10);
        const frames = try vae.audioFrames(tokens);
        const tile_rows: usize = @min(tokens, vae.default_core + 2 * common.VaeConfig.checkpoint.halo_frames);
        // Both activations, bounded column workspace, latent copy, planar PCM
        // and the encoded WAV while the decoder session is still alive.
        const vae_peak = vae_weights + tile_rows * common.vae_hop_samples * 64 * 2 * @sizeOf(f32) +
            (80 << 20) + tokens * common.latent_channels * @sizeOf(f32) +
            frames * vae.channels * (@sizeOf(f32) + @sizeOf(i16)) + 44;

        const score_prefills = std.math.divCeil(usize, @min(text_rows, context_rows), ar.prefill_chunk_rows) catch unreachable;
        const score_units = if (self.cot == .off) 0 else (plan_retries + 1) * (score_tokens + score_prefills);
        const music_units = branches * (std.math.divCeil(usize, prefix_rows, ar.prefill_chunk_rows) catch unreachable) + tokens + 1;
        const tiles = std.math.divCeil(usize, tokens, vae.default_core) catch unreachable;
        return .{
            // Minimum admission uses one tower at a time. The optional peak
            // includes all towers plus the largest per-stage working set.
            .weight_bytes = tokenizer_budget,
            .scratch_bytes = @max(ar_peak, flow_peak, vae_peak),
            .cached_peak_bytes = tokenizer_budget + ar_weights + flow_weights + vae_weights +
                @max(ar_peak - ar_weights, flow_peak - flow_weights, vae_peak - vae_weights),
            .estimated_units = score_units + music_units + self.steps + tiles + 1,
        };
    }

    fn ascii(text: []const u8) bool {
        for (text) |byte| if (byte >= 0x80) return false;
        return true;
    }

    fn capacity(rows: usize) usize {
        return @min(context_rows, std.mem.alignForward(usize, rows + 1, 256));
    }
};

const Job = struct {
    owner: *Backend,
    keep_towers: bool,
    ctx: api.Context,
    options: Options,
    stage: enum { score, music, flow, vae, wav, terminal } = .score,
    ar_session: ?ar.ArSession = null,
    sealed: ?ar.Sealed = null,
    flow_session: ?flow.FlowSession = null,
    latents: ?[]f32 = null,
    vae_session: ?vae.VaeSession = null,
    completed_units: u64 = 0,
    total_units: u64,
    started: std.Io.Clock.Timestamp,
    timings: api.Timings,

    fn advance(ptr: *anyopaque, _: api.Context) !api.StepResult {
        const self: *Job = @ptrCast(@alignCast(ptr));
        const stage = self.stage;
        if (stage == .terminal) return .cancelled;
        errdefer self.stop();

        const start: std.Io.Clock.Timestamp = .now(self.ctx.io, .awake);
        switch (stage) {
            .score, .music => try self.advanceAr(),
            .flow => try self.advanceFlow(),
            .vae => try self.advanceVae(),
            .wav => return self.encode(start),
            .terminal => unreachable,
        }
        const elapsed = api.elapsedMs(start, self.ctx.io);
        switch (stage) {
            .score => self.timings.score_ms += elapsed,
            .music => self.timings.music_ms += elapsed,
            .flow => self.timings.sample_ms += elapsed,
            .vae => self.timings.decode_ms += elapsed,
            else => unreachable,
        }
        self.timings.wall_ms = api.elapsedMs(self.started, self.ctx.io);
        return .{ .working = .{
            .stage = @tagName(stage),
            .completed_units = self.completed_units,
            .total_units = self.total_units,
            .timings = self.timings,
        } };
    }

    fn initAr(self: *Job, cot: Cot) !ar.ArSession {
        return .init(self.ctx.allocator, self.owner.loaded.?.ar_engine.?, .{
            .style = self.options.style,
            .lyrics = self.options.lyrics,
            .cot = cot,
            .seconds = self.options.seconds,
            .cfg_audio = self.options.cfg.audio,
            .cfg_lyrics = self.options.cfg.lyrics,
            .seed = self.timings.seed,
            .plan_retries = plan_retries,
        });
    }

    fn advanceAr(self: *Job) !void {
        if (self.ar_session == null) {
            const resident = &self.owner.loaded.?;
            if (resident.ar_engine == null) {
                const start: std.Io.Clock.Timestamp = .now(self.ctx.io, .awake);
                resident.ar_engine = try ar.Engine.initWithTokenizer(self.ctx.allocator, self.ctx.metal, resident.paths[0], &resident.tokenizer);
                self.timings.tower_load_ms += api.elapsedMs(start, self.ctx.io);
            }
            self.ar_session = self.initAr(self.options.cot) catch |err| {
                if (err != error.ArContextFull or self.options.cot == .off) return err;
                return self.startWithoutScore();
            };
            return;
        }

        const engine = self.owner.loaded.?.ar_engine.?;
        const session = &self.ar_session.?;
        const before_gpu = engine.gpu_ms;
        const before_forwards = engine.forwards;
        {
            defer {
                self.timings.gpu_ms += engine.gpu_ms - before_gpu;
                self.completed_units += engine.forwards - before_forwards;
            }
            const next = session.advance(ar.decode_steps_per_tick) catch |err| switch (err) {
                error.BrokenArScore, error.ArContextFull => {
                    if (self.stage != .score) return err;
                    return self.startWithoutScore();
                },
                else => return err,
            };
            switch (next) {
                .score_prefill, .score => {},
                .music_prefill, .music => self.stage = .music,
                .sealed => self.sealed = try session.takeSealed(),
                else => unreachable,
            }
        }
        if (self.sealed != null) {
            self.releaseAr();
            self.stage = .flow;
        }
    }

    fn startWithoutScore(self: *Job) !void {
        if (self.ar_session) |*session| session.deinit();
        self.ar_session = null;
        self.ar_session = try self.initAr(.off);
        self.stage = .music;
    }

    fn advanceFlow(self: *Job) !void {
        if (self.flow_session == null) {
            const resident = &self.owner.loaded.?;
            if (resident.flow_engine == null) {
                const start: std.Io.Clock.Timestamp = .now(self.ctx.io, .awake);
                resident.flow_engine = try flow.Engine.init(self.ctx.allocator, self.ctx.metal, resident.paths[0]);
                self.timings.tower_load_ms += api.elapsedMs(start, self.ctx.io);
            }
            self.flow_session = try .init(resident.flow_engine.?, &self.sealed.?.stream, .{
                .frames = self.sealed.?.tokens.len,
                .steps = self.options.steps,
                .seed = self.timings.seed,
            });
            self.timings.gpu_ms += self.flow_session.?.last_gpu_ms;
            return;
        }

        const session = &self.flow_session.?;
        try session.advance();
        self.completed_units += 1;
        self.timings.gpu_ms += session.last_gpu_ms;
        if (session.done()) {
            self.latents = try self.ctx.allocator.dupe(f32, session.latents());
            self.releaseFlow();
            self.stage = .vae;
        }
    }

    fn advanceVae(self: *Job) !void {
        if (self.vae_session == null) {
            const resident = &self.owner.loaded.?;
            if (resident.vae_engine == null) {
                const start: std.Io.Clock.Timestamp = .now(self.ctx.io, .awake);
                resident.vae_engine = try vae.Engine.init(self.ctx.allocator, self.ctx.metal, resident.paths[1], self.owner.precision);
                self.timings.tower_load_ms += api.elapsedMs(start, self.ctx.io);
            }
            self.vae_session = try .init(&resident.vae_engine.?, self.latents.?, .{});
            return;
        }
        const session = &self.vae_session.?;
        try session.advance();
        self.completed_units += 1;
        self.timings.gpu_ms += session.last_gpu_ms;
        if (session.done()) self.stage = .wav;
    }

    fn encode(self: *Job, start: std.Io.Clock.Timestamp) !api.StepResult {
        const session = &self.vae_session.?;
        const pcm = session.output;
        const frames = pcm.len / vae.channels;
        const fade = @min(frames, vae.sample_rate / 100);
        for (0..fade) |frame| {
            const fraction = @as(f32, @floatFromInt(frame)) / @as(f32, @floatFromInt(fade - 1));
            const gain = 0.5 * (1 - @cos(std.math.pi * fraction));
            for (0..vae.channels) |channel| pcm[channel * frames + frame] *= gain;
        }
        const bytes_out = try wav.encodeWavBytes(self.ctx.allocator, pcm, .{ .sample_rate = vae.sample_rate, .channels = vae.channels });
        self.completed_units += 1;
        self.release();
        self.timings.frames = frames;
        self.timings.wav_ms = api.elapsedMs(start, self.ctx.io);
        self.timings.wall_ms = api.elapsedMs(self.started, self.ctx.io);
        const seconds = @as(f64, @floatFromInt(frames)) / vae.sample_rate;
        self.timings.realtime_x = seconds * 1000 / self.timings.wall_ms;
        return .{ .completed = .{
            .wav = bytes_out,
            .timings = self.timings,
            .completed_units = self.completed_units,
            .final_stage = "wav",
        } };
    }

    fn bytes(self: *const Job) u64 {
        var total: u64 = 0;
        if (self.ar_session) |*session| total += session.residentBytes();
        if (self.sealed) |*sealed| total += sealed.stream.residentBytes() + sealed.tokens.len * @sizeOf(u32);
        if (self.flow_session) |*session| total += session.scratchBytes();
        if (self.latents) |latent| total += latent.len * @sizeOf(f32);
        if (self.vae_session) |*session| total += session.scratchBytes() + session.output.len * @sizeOf(f32);
        return total;
    }

    fn releaseAr(self: *Job) void {
        if (self.ar_session) |*session| session.deinit();
        self.ar_session = null;
        if (!self.keep_towers) self.owner.loaded.?.releaseTower("ar_engine");
    }

    fn releaseFlow(self: *Job) void {
        if (self.flow_session) |*session| session.deinit();
        self.flow_session = null;
        if (!self.keep_towers) self.owner.loaded.?.releaseTower("flow_engine");
        if (self.sealed) |*sealed| sealed.deinit();
        self.sealed = null;
    }

    fn release(self: *Job) void {
        self.releaseAr();
        self.releaseFlow();
        if (self.vae_session) |*session| session.deinit();
        if (!self.keep_towers) self.owner.loaded.?.releaseTower("vae_engine");
        if (self.latents) |latent| self.ctx.allocator.free(latent);
        self.vae_session = null;
        self.latents = null;
        self.owner.active = null;
        self.stage = .terminal;
    }

    fn stop(self: *Job) void {
        if (self.stage == .terminal) return;
        self.ctx.metal.discard();
        _ = self.ctx.metal.waitAsync() catch {};
        self.release();
    }

    fn cancel(ptr: *anyopaque) void {
        const self: *Job = @ptrCast(@alignCast(ptr));
        self.stop();
    }

    fn deinit(ptr: *anyopaque) void {
        const self: *Job = @ptrCast(@alignCast(ptr));
        self.stop();
        self.ctx.allocator.destroy(self);
    }
};
