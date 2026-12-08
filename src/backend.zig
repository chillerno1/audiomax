//! Model and job contracts. A job borrows its request until deinit and transfers
//! ownership of completed bytes to the caller (using the Context allocator).
const std = @import("std");
const MetalCtx = @import("metal.zig").MetalCtx;

pub const default_model = "stable-audio-3-medium";
pub const Cot = @import("qwen_bpe.zig").Cot;
pub const max_audio_bytes = 64 << 20;

pub const Capabilities = struct {
    loras: bool = false,
    lyrics: bool = false,
    cot: bool = false,
    negative_prompt: bool = false,
    steps: bool = false,
    cfg: bool = false,
    apg: bool = false,
    dual_cfg: bool = false,
    audio_to_audio: bool = false,
    inpainting: bool = false,
    progress_events: bool = true,
    progressive_pcm: bool = false,
};

pub const Defaults = struct {
    seconds: f64,
    steps: ?u32 = null,
    cfg: ?f32 = null,
    apg: ?f32 = null,
    sigma_max: ?f32 = null,
    init_noise_level: ?f32 = null,
    dual_cfg: ?DualCfg = null,
};

pub const ModelDescriptor = struct {
    id: []const u8,
    family: enum { diffusion, autoregressive },
    version: []const u8,
    available: bool = true,
    missing_components: []const []const u8 = &.{},
    sample_rate: u32,
    channels: u16,
    max_seconds: f64,
    duration_semantics: enum { exact, max_eos },
    accepted_input_roles: []const InputRole = &.{.prompt},
    supports: Capabilities = .{},
    defaults: Defaults,
};

pub const InputRole = enum { prompt, negative_prompt, lyrics, init_audio, inpaint_audio };
pub const DualCfg = struct { lyrics: f32, audio: f32 };

pub const LoraSpec = struct { name: []const u8, strength: f32 = 1 };

pub const Options = struct {
    loras: []const LoraSpec = &.{},
    lyrics: ?[]const u8 = null,
    cot: ?Cot = null,
    negative_prompt: ?[]const u8 = null,
    seconds: ?f64 = null,
    steps: ?u32 = null,
    cfg: ?f32 = null,
    apg: ?f32 = null,
    sigma_max: ?f32 = null,
    dual_cfg: ?DualCfg = null,
    init_audio: ?[]const u8 = null,
    init_noise_level: ?f32 = null,
    inpaint_audio: ?[]const u8 = null,
    inpaint_start: ?f64 = null,
    inpaint_end: ?f64 = null,

    pub fn inpainting(self: Options) bool {
        return self.inpaint_audio != null or self.inpaint_start != null or self.inpaint_end != null;
    }
};

pub const Request = struct {
    model: []const u8 = default_model,
    prompt: []const u8,
    seed: ?u64 = null,
    output_format: enum { wav } = .wav,
    options: Options = .{},

    pub fn clone(self: Request, allocator: std.mem.Allocator) !Request {
        var request = self;
        request.model = try allocator.dupe(u8, self.model);
        request.prompt = try allocator.dupe(u8, self.prompt);
        inline for (.{ "lyrics", "negative_prompt", "init_audio", "inpaint_audio" }) |name| {
            if (@field(self.options, name)) |value| @field(request.options, name) = try allocator.dupe(u8, value);
        }
        const specs = try allocator.dupe(LoraSpec, self.options.loras);
        for (specs) |*s| s.name = try allocator.dupe(u8, s.name);
        request.options.loras = specs;
        return request;
    }

    pub fn validate(self: Request, model: ModelDescriptor) !void {
        @setFloatMode(.strict);
        const o = self.options;
        const s = model.supports;
        if (o.loras.len > 0 and !s.loras) return error.UnsupportedLoras;
        if (o.loras.len > 4) return error.TooManyLoras;
        for (o.loras) |spec| if (!std.math.isFinite(spec.strength) or spec.strength < -2 or spec.strength > 4) return error.InvalidLoraStrength;
        const seconds = o.seconds orelse model.defaults.seconds;
        if (!std.math.isFinite(seconds) or seconds < 1 or seconds > model.max_seconds) return error.InvalidDuration;
        if (o.cot != null and !s.cot) return error.UnsupportedCot;
        if (o.lyrics != null and !s.lyrics) return error.UnsupportedLyrics;
        if (o.negative_prompt != null and !s.negative_prompt) return error.UnsupportedNegativePrompt;
        if (o.steps != null and !s.steps) return error.UnsupportedSteps;
        if (o.cfg != null and !s.cfg) return error.UnsupportedCfg;
        if (o.apg != null and !s.apg) return error.UnsupportedApg;
        if (o.dual_cfg != null and !s.dual_cfg) return error.UnsupportedDualCfg;
        if (o.sigma_max != null and model.defaults.sigma_max == null) return error.UnsupportedSigmaMax;
        if (o.inpainting() and !s.inpainting) return error.UnsupportedInpainting;
        if ((!o.inpainting() and o.init_audio != null or o.init_noise_level != null) and !s.audio_to_audio)
            return error.UnsupportedAudioToAudio;
    }
};

pub const ResourceEstimate = struct {
    weight_bytes: u64,
    scratch_bytes: u64,
    estimated_units: u64,
    /// Optional peak including all retained weights and the largest active stage.
    cached_peak_bytes: ?u64 = null,
};

pub const Timings = struct {
    /// YuE2 tower initialization within the score, music, sample and decode timings.
    tower_load_ms: f64 = 0,
    score_ms: f64 = 0,
    music_ms: f64 = 0,
    t5_ms: f64 = 0,
    encode_ms: f64 = 0,
    prep_ms: f64 = 0,
    sample_ms: f64 = 0,
    decode_ms: f64 = 0,
    wav_ms: f64 = 0,
    gpu_ms: f64 = 0,
    wall_ms: f64 = 0,
    realtime_x: f64 = 0,
    seed: u64 = 0,
    frames: u64 = 0,
    sample_rate: u32 = 0,
    channels: u16 = 0,
};

pub const Progress = struct {
    // Static, backend-defined stage name.
    stage: []const u8,
    completed_units: u64,
    total_units: u64,
    timings: Timings,
};

pub const Artifact = struct {
    wav: []const u8,
    timings: Timings,
    /// Autoregressive jobs may finish at EOS before using their estimated units.
    completed_units: ?u64 = null,
    final_stage: ?[]const u8 = null,
};

pub const StepResult = union(enum) {
    working: Progress,
    completed: Artifact,
    cancelled,
};

pub const Context = struct {
    metal: MetalCtx,
    allocator: std.mem.Allocator,
    io: std.Io,
};

// All lifecycle and execution calls happen on the GPU owner thread.
// describe and estimate read immutable configuration and can run concurrently.
// Each successful tick returns with Metal idle. On failure, discard recording
// and drain any submitted commands before freeing job buffers.
pub const AudioBackend = struct {
    ptr: *anyopaque,
    vtable: *const VTable,

    pub const VTable = struct {
        describe: *const fn (*const anyopaque) ModelDescriptor,
        estimate: *const fn (*const anyopaque, Request) anyerror!ResourceEstimate,
        load: *const fn (*anyopaque, Context) anyerror!void,
        /// Required for backends advertising cached_peak_bytes. Called while idle.
        setCacheEnabled: ?*const fn (*anyopaque, bool) void = null,
        isLoaded: *const fn (*const anyopaque) bool,
        residentBytes: *const fn (*const anyopaque) u64,
        unload: *const fn (*anyopaque) void,
        startJob: *const fn (*anyopaque, Context, Request) anyerror!AudioJob,
    };

    pub fn describe(self: AudioBackend) ModelDescriptor {
        return self.vtable.describe(self.ptr);
    }

    pub fn estimate(self: AudioBackend, request: Request) !ResourceEstimate {
        try request.validate(self.describe());
        return self.vtable.estimate(self.ptr, request);
    }

    pub fn load(self: AudioBackend, ctx: Context) !void {
        return self.vtable.load(self.ptr, ctx);
    }

    pub fn isLoaded(self: AudioBackend) bool {
        return self.vtable.isLoaded(self.ptr);
    }

    pub fn residentBytes(self: AudioBackend) u64 {
        return self.vtable.residentBytes(self.ptr);
    }

    pub fn unload(self: AudioBackend) void {
        self.vtable.unload(self.ptr);
    }

    pub fn startJob(self: AudioBackend, ctx: Context, request: Request) !AudioJob {
        return self.vtable.startJob(self.ptr, ctx, request);
    }
};

pub const AudioJob = struct {
    ptr: *anyopaque,
    vtable: *const VTable,

    pub const VTable = struct {
        advance: *const fn (*anyopaque, Context) anyerror!StepResult,
        cancel: *const fn (*anyopaque) void,
        deinit: *const fn (*anyopaque) void,
    };

    pub fn advance(self: AudioJob, ctx: Context) !StepResult {
        return self.vtable.advance(self.ptr, ctx);
    }

    pub fn cancel(self: AudioJob) void {
        self.vtable.cancel(self.ptr);
    }

    pub fn deinit(self: AudioJob) void {
        self.vtable.deinit(self.ptr);
    }
};

pub fn elapsedMs(start: std.Io.Clock.Timestamp, io: std.Io) f64 {
    return @as(f64, @floatFromInt(start.durationTo(.now(io, .awake)).raw.toNanoseconds())) / 1e6;
}
