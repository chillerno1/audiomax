const std = @import("std");
const api = @import("backend.zig");
const cli = @import("cli_tools.zig");
const models = @import("model_weights.zig");
const registry_mod = @import("registry.zig");
const JobRunner = @import("job_runner.zig").JobRunner;
const MetalCtx = @import("metal.zig").MetalCtx;
const Precision = @import("same_l.zig").Precision;
const server = @import("server.zig");

const Command = enum { info, generate, verify, bench, serve };

const help =
    \\Usage: audiomax <info|generate|verify|bench|serve> [options]
    \\  info       [--models-dir DIR] [--yue2-dir DIR]
    \\  generate   [--models-dir DIR] [--yue2-dir DIR] --prompt TEXT -o OUT.wav [--model MODEL_ID]
    \\             [--negative-prompt TEXT] [--seconds S] [--steps N]
    \\             [--cfg F] [--apg F] [--seed N] [--sigma-max F]
    \\             [--lyrics TEXT] [--dual-cfg-audio F --dual-cfg-lyrics F] [--cot full|melody|off]
    \\             [--init-audio IN.wav --init-noise-level 0.65]
    \\             [--inpaint-audio IN.wav --inpaint-start S --inpaint-end E]
    \\  verify     --models-dir DIR [--golden-dir DIR]
    \\  bench      --models-dir DIR [--runs 5] [--ledger FILE.jsonl]
    \\  serve      [--models-dir DIR] [--yue2-dir DIR] [--host 127.0.0.1] [--port 8082] [--memory-cap-mib N]
    \\  info, serve, generate accept --loras-dir DIR (AUDIOMAX_LORAS_DIR).
    \\  generate accepts up to four --lora ID_OR_PATH[:STRENGTH] flags.
    \\  Directories can also be set with AUDIOMAX_MODELS_DIR and AUDIOMAX_YUE2_DIR.
    \\  generate defaults to stable-audio-3-medium. Run info for model defaults.
    \\  info, generate, serve accept --yue2-quant auto|bf16|q8_0 (auto prefers BF16).
    \\  generate, verify, bench, serve accept --codec-precision fp32|fast (default fp32).
    \\
;

const Flag = enum {
    @"models-dir",
    @"loras-dir",
    lora,
    @"yue2-dir",
    @"yue2-quant",
    lyrics,
    cot,
    @"dual-cfg-audio",
    @"dual-cfg-lyrics",
    prompt,
    model,
    @"negative-prompt",
    seconds,
    steps,
    cfg,
    apg,
    seed,
    @"sigma-max",
    @"init-audio",
    @"init-noise-level",
    @"inpaint-audio",
    @"inpaint-start",
    @"inpaint-end",
    @"codec-precision",
    o,
    @"golden-dir",
    runs,
    ledger,
    host,
    port,
    @"memory-cap-mib",

    fn allowed(self: Flag, command: Command) bool {
        return switch (self) {
            .@"models-dir" => true,
            .@"loras-dir", .@"yue2-dir", .@"yue2-quant" => command == .info or command == .generate or command == .serve,
            .@"codec-precision" => command != .info,
            .@"golden-dir" => command == .verify,
            .runs, .ledger => command == .bench,
            .host, .port, .@"memory-cap-mib" => command == .serve,
            else => command == .generate,
        };
    }
};

const Args = struct {
    loras: [4]api.LoraSpec = undefined,
    num_loras: usize = 0,
    values: std.EnumArray(Flag, ?[]const u8) = .initFill(null),

    fn parse(command: Command, args: []const [:0]const u8) !Args {
        var self: Args = .{};
        var index: usize = 0;
        while (index < args.len) : (index += 2) {
            const name = args[index];
            if (index + 1 == args.len) return error.MissingFlagValue;
            const flag = if (std.mem.eql(u8, name, "-o")) .o else blk: {
                if (!std.mem.startsWith(u8, name, "--")) return error.UnknownFlag;
                break :blk std.meta.stringToEnum(Flag, name[2..]) orelse return error.UnknownFlag;
            };
            if (!flag.allowed(command)) return error.UnknownFlag;
            if (flag == .lora) {
                if (self.num_loras == 4) return error.TooManyLoras;
                const value = args[index + 1];
                const sep = std.mem.lastIndexOfScalar(u8, value, ':');
                self.loras[self.num_loras] = .{ .name = if (sep) |i| value[0..i] else value, .strength = if (sep) |i| try std.fmt.parseFloat(f32, value[i + 1 ..]) else 1 };
                self.num_loras += 1;
                continue;
            }
            if (self.get(flag) != null) return error.DuplicateFlag;
            self.values.set(flag, args[index + 1]);
        }
        return self;
    }

    fn get(self: Args, flag: Flag) ?[]const u8 {
        return self.values.get(flag);
    }

    fn int(self: Args, comptime T: type, flag: Flag) !?T {
        return if (self.get(flag)) |value| try std.fmt.parseInt(T, value, 10) else null;
    }

    fn float(self: Args, comptime T: type, flag: Flag) !?T {
        return if (self.get(flag)) |value| try std.fmt.parseFloat(T, value) else null;
    }
};

pub fn main(init: std.process.Init) void {
    execute(init) catch |err| {
        std.debug.print("audiomax: {s}\n", .{@errorName(err)});
        std.process.exit(1);
    };
}

fn execute(init: std.process.Init) !void {
    const io = init.io;
    const allocator = init.gpa;
    const args = try init.minimal.args.toSlice(init.arena.allocator());
    var buffer: [4096]u8 = undefined;
    var stdout = std.Io.File.stdout().writer(io, &buffer);
    const out = &stdout.interface;
    if (args.len < 2 or isHelp(args[1]) or (args.len == 3 and isHelp(args[2]))) {
        try out.writeAll(help);
        return out.flush();
    }
    const command = std.meta.stringToEnum(Command, args[1]) orelse return error.UnknownCommand;
    const params = try Args.parse(command, args[2..]);
    const precision: Precision = blk: {
        const value = params.get(.@"codec-precision") orelse break :blk .fp32;
        if (std.mem.eql(u8, value, "fp32")) break :blk .fp32;
        if (std.mem.eql(u8, value, "fast")) break :blk .mlx_gpu_fixture;
        return error.InvalidCodecPrecision;
    };
    const dir = params.get(.@"models-dir") orelse models.envModelsDir() orelse "";
    const quant = std.meta.stringToEnum(@import("yue2_backend.zig").Quant, params.get(.@"yue2-quant") orelse "auto") orelse return error.InvalidYue2Quant;
    const yue2_dir = params.get(.@"yue2-dir") orelse models.envYue2Dir() orelse "";
    if (dir.len == 0 and (command == .bench or command == .verify)) return error.MissingModelsDirectory;
    if (dir.len == 0 and yue2_dir.len == 0 and command != .info) return error.MissingModelsDirectory;
    const exe_dir = try std.process.executableDirPathAlloc(io, init.arena.allocator());
    const path = try std.fs.path.joinZ(init.arena.allocator(), &.{ exe_dir, "audiomax.metallib" });
    const loras_dir = params.get(.@"loras-dir") orelse if (std.c.getenv("AUDIOMAX_LORAS_DIR")) |s| std.mem.span(s) else "";
    var registry: registry_mod.ModelRegistry = .{ .loras_dir = loras_dir };
    var bundles: registry_mod.Bundles = .{};
    try bundles.discover(&registry, allocator, io, .{ .models_dir = dir, .yue2_dir = yue2_dir, .yue2_quant = quant, .precision = precision });

    if (command == .serve) {
        const cap_mib = try params.int(u64, .@"memory-cap-mib");
        var runner: JobRunner = .{
            .allocator = allocator,
            .io = io,
            .registry = &registry,
            .metallib = path,
            .config = .{ .memory_cap = if (cap_mib) |cap| try std.math.mul(u64, cap, 1 << 20) else null },
        };
        try runner.start();
        defer runner.deinit();
        const address = try std.Io.net.IpAddress.parse(params.get(.host) orelse "127.0.0.1", (try params.int(u16, .port)) orelse 8082);
        return server.serve(&runner, address);
    }
    const model = params.get(.model) orelse api.default_model;
    const backend = registry.storage[registry.find(model) orelse return error.UnknownModel].backend;
    const metal = try MetalCtx.init(path);
    defer metal.deinit();
    if (command == .info) {
        try out.print("{s} · Metal 4 · recommended working set {d:.2} GiB\n", .{
            metal.deviceName(), @as(f64, @floatFromInt(metal.workingSetSize())) / (1 << 30),
        });
        for (registry.storage[0..registry.count]) |entry| {
            try std.json.Stringify.value(entry.backend.describe(), .{ .whitespace = .indent_2 }, out);
            try out.writeByte('\n');
        }
        try std.json.Stringify.value(.{ .loras = try @import("lora.zig").list(init.arena.allocator(), io, loras_dir) }, .{}, out);
        try out.writeByte('\n');
        return out.flush();
    }
    const ctx: api.Context = .{ .metal = metal, .allocator = allocator, .io = io };
    const count = (try params.int(usize, .runs)) orelse 5;
    if (count < 1 or count > 1000) return error.InvalidRunCount;
    if (command == .generate) return generate(ctx, backend, params, loras_dir, out);
    try backend.load(ctx);
    defer backend.unload();
    if (command == .verify) {
        const golden = @import("golden.zig");
        return cli.verify(ctx, &bundles.storage[0], params.get(.@"golden-dir") orelse golden.envDir() orelse golden.default_dir, out);
    }
    return cli.bench(ctx, backend, precision, count, params.get(.ledger), out);
}

fn generate(ctx: api.Context, backend: api.AudioBackend, args: Args, loras_dir: []const u8, out: *std.Io.Writer) !void {
    const path = args.get(.o) orelse return error.MissingOutputPath;
    const prompt = args.get(.prompt) orelse return error.MissingPrompt;
    const cwd = std.Io.Dir.cwd();
    const limit: std.Io.Limit = .limited(api.max_audio_bytes);
    const init_audio = if (args.get(.@"init-audio")) |p| try cwd.readFileAlloc(ctx.io, p, ctx.allocator, limit) else null;
    defer if (init_audio) |data| ctx.allocator.free(data);
    const inpaint_audio = if (args.get(.@"inpaint-audio")) |p| try cwd.readFileAlloc(ctx.io, p, ctx.allocator, limit) else null;
    defer if (inpaint_audio) |data| ctx.allocator.free(data);
    const dual_audio = try args.float(f32, .@"dual-cfg-audio");
    const dual_lyrics = try args.float(f32, .@"dual-cfg-lyrics");
    if ((dual_audio == null) != (dual_lyrics == null)) return error.IncompleteDualCfg;
    var request: api.Request = .{
        .model = backend.describe().id,
        .prompt = prompt,
        .seed = try args.int(u64, .seed),
        .options = .{
            .loras = args.loras[0..args.num_loras],
            .lyrics = args.get(.lyrics),
            .cot = if (args.get(.cot)) |cot| std.meta.stringToEnum(api.Cot, cot) orelse return error.InvalidCot else null,
            .dual_cfg = if (dual_audio) |audio| .{ .audio = audio, .lyrics = dual_lyrics.? } else null,
            .negative_prompt = args.get(.@"negative-prompt"),
            .seconds = try args.float(f64, .seconds),
            .steps = try args.int(u32, .steps),
            .cfg = try args.float(f32, .cfg),
            .apg = try args.float(f32, .apg),
            .sigma_max = try args.float(f32, .@"sigma-max"),
            .init_audio = init_audio,
            .init_noise_level = try args.float(f32, .@"init-noise-level"),
            .inpaint_audio = inpaint_audio,
            .inpaint_start = try args.float(f64, .@"inpaint-start"),
            .inpaint_end = try args.float(f64, .@"inpaint-end"),
        },
    };
    var arena: std.heap.ArenaAllocator = .init(ctx.allocator);
    defer arena.deinit();
    try request.validate(backend.describe());
    try @import("lora.zig").resolve(arena.allocator(), ctx.io, loras_dir, &request, true);
    _ = try backend.estimate(request);
    try backend.load(ctx);
    defer backend.unload();
    const artifact = try cli.run(ctx, backend, request);
    defer ctx.allocator.free(artifact.wav);
    try cwd.writeFile(ctx.io, .{ .sub_path = path, .data = artifact.wav });
    try std.json.Stringify.value(artifact.timings, .{}, out);
    try out.writeByte('\n');
    try out.flush();
}

fn isHelp(arg: []const u8) bool {
    return std.mem.eql(u8, arg, "--help") or std.mem.eql(u8, arg, "-h");
}
