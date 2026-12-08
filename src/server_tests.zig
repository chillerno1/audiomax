const std = @import("std");
const testing = std.testing;
const api = @import("backend.zig");
const wav = @import("wav.zig");
const weights = @import("model_weights.zig");
const yue2 = @import("yue2_backend.zig");
const yue2_common = @import("yue2/common.zig");
const registry_mod = @import("registry.zig");
const jobs = @import("job_runner.zig");
const server = @import("server.zig");
const net = std.Io.net;
const io = testing.io;
const allocator = testing.allocator;
const metallib: [:0]const u8 = @import("test_options").metallib ++ "";

const Mock = struct {
    ar: bool = false,
    loaded: bool = false,
    stream_gate: std.Io.Event = .unset,
    cancel_gate: std.Io.Event = .unset,
    canceled: std.atomic.Value(bool) = .init(false),

    fn backend(self: *Mock) api.AudioBackend {
        return .{ .ptr = self, .vtable = &.{
            .describe = describe,
            .estimate = estimate,
            .load = load,
            .unload = unload,
            .isLoaded = isLoaded,
            .residentBytes = residentBytes,
            .startJob = startJob,
        } };
    }

    fn describe(ptr: *const anyopaque) api.ModelDescriptor {
        const self: *const Mock = @ptrCast(@alignCast(ptr));
        return .{
            .id = if (self.ar) "mock-lyrics" else api.default_model,
            .family = if (self.ar) .autoregressive else .diffusion,
            .version = "test",
            .sample_rate = if (self.ar) 48000 else 44100,
            .channels = 2,
            .max_seconds = 300,
            .duration_semantics = if (self.ar) .max_eos else .exact,
            .accepted_input_roles = if (self.ar) &.{ .prompt, .lyrics } else &.{ .prompt, .init_audio },
            .supports = .{ .lyrics = self.ar, .dual_cfg = self.ar, .cot = self.ar, .audio_to_audio = !self.ar },
            .defaults = .{ .seconds = 1 },
        };
    }

    fn estimate(ptr: *const anyopaque, request: api.Request) !api.ResourceEstimate {
        const model = describe(ptr);
        if (model.supports.lyrics and request.options.lyrics == null) return error.LyricsRequired;
        if (request.options.init_audio) |bytes| _ = try wav.inspectPcm(bytes);
        return .{ .weight_bytes = 64, .scratch_bytes = 8, .estimated_units = if (model.family == .autoregressive) 5 else 3 };
    }

    fn load(ptr: *anyopaque, _: api.Context) !void {
        const self: *Mock = @ptrCast(@alignCast(ptr));
        self.loaded = true;
    }

    fn unload(ptr: *anyopaque) void {
        const self: *Mock = @ptrCast(@alignCast(ptr));
        self.loaded = false;
    }

    fn isLoaded(ptr: *const anyopaque) bool {
        const self: *const Mock = @ptrCast(@alignCast(ptr));
        return self.loaded;
    }

    fn residentBytes(ptr: *const anyopaque) u64 {
        return if (isLoaded(ptr)) 64 else 0;
    }

    fn startJob(ptr: *anyopaque, ctx: api.Context, request: api.Request) !api.AudioJob {
        const self: *Mock = @ptrCast(@alignCast(ptr));
        if (self.ar and eql(request.prompt, "song")) try testing.expectEqual(@as(?api.Cot, .melody), request.options.cot);
        if (self.ar and eql(request.prompt, "hold")) try testing.expectEqual(@as(?api.Cot, .off), request.options.cot);
        const job = try ctx.allocator.create(MockJob);
        job.* = .{ .model = self, .request = request, .allocator = ctx.allocator };
        return .{ .ptr = job, .vtable = &.{ .advance = MockJob.advance, .cancel = MockJob.cancel, .deinit = MockJob.deinit } };
    }
};

const MockJob = struct {
    model: *Mock,
    request: api.Request,
    allocator: std.mem.Allocator,
    units: u64 = 0,

    fn advance(ptr: *anyopaque, ctx: api.Context) !api.StepResult {
        const self: *MockJob = @ptrCast(@alignCast(ptr));
        const descriptor = Mock.describe(self.model);
        if (self.units == 1) {
            if (eql(self.request.prompt, "stream")) self.model.stream_gate.waitUncancelable(ctx.io);
            if (eql(self.request.prompt, "hold")) self.model.cancel_gate.waitUncancelable(ctx.io);
        }
        if (eql(self.request.prompt, "fail")) return error.MockFailure;
        self.units += 1;
        const timings: api.Timings = .{
            .seed = self.request.seed.?,
            .sample_rate = descriptor.sample_rate,
            .channels = descriptor.channels,
            .frames = 2,
            .wall_ms = 1,
            .sample_ms = 0.5,
            .realtime_x = 1.5,
        };
        if (self.units == 3) return .{ .completed = .{
            .timings = timings,
            .completed_units = self.units,
            .final_stage = "wav",
            .wav = try wav.encodeWavBytes(self.allocator, &.{ 0.1, 0.2, 0.3, 0.4 }, .{ .sample_rate = descriptor.sample_rate }),
        } };
        return .{ .working = .{
            .stage = if (self.model.ar) "tokens" else "sample",
            .completed_units = self.units,
            .total_units = if (self.model.ar) 5 else 3,
            .timings = timings,
        } };
    }

    fn cancel(ptr: *anyopaque) void {
        const self: *MockJob = @ptrCast(@alignCast(ptr));
        self.model.canceled.store(true, .release);
    }

    fn deinit(ptr: *anyopaque) void {
        const self: *MockJob = @ptrCast(@alignCast(ptr));
        self.allocator.destroy(self);
    }
};

const Client = struct {
    stream: net.Stream,
    thread: std.Thread,

    fn open(listener: *net.Server, runner: *jobs.JobRunner, method: []const u8, path: []const u8, body: []const u8, extra: []const u8) !Client {
        const stream = try listener.socket.address.connect(io, .{ .mode = .stream });
        errdefer stream.close(io);
        const peer = try listener.accept(io);
        const thread = std.Thread.spawn(.{}, server.handleConnection, .{ runner, peer }) catch |err| {
            peer.close(io);
            return err;
        };
        errdefer {
            stream.shutdown(io, .both) catch {};
            thread.join();
        }
        var buffer: [1024]u8 = undefined;
        var writer = stream.writer(io, &buffer);
        try writer.interface.print("{s} {s} HTTP/1.1\r\nHost: localhost\r\n{s}", .{ method, path, extra });
        if (body.len > 0 and std.mem.find(u8, extra, "Transfer-Encoding:") == null)
            try writer.interface.print("Content-Length: {d}\r\nContent-Type: application/json\r\n", .{body.len});
        try writer.interface.writeAll("\r\n");
        try writer.interface.writeAll(body);
        try writer.interface.flush();
        return .{ .stream = stream, .thread = thread };
    }

    fn close(self: Client) void {
        self.stream.close(io);
        self.thread.join();
    }
};

const Reply = struct {
    bytes: []u8,

    fn deinit(self: Reply) void {
        allocator.free(self.bytes);
    }

    fn header(self: Reply) []const u8 {
        return self.bytes[0..std.mem.find(u8, self.bytes, "\r\n\r\n").?];
    }

    fn body(self: Reply) []const u8 {
        return self.bytes[self.header().len + 4 ..];
    }
};

fn exchange(listener: *net.Server, runner: *jobs.JobRunner, method: []const u8, path: []const u8, body: []const u8, extra: []const u8) !Reply {
    const client = try Client.open(listener, runner, method, path, body, extra);
    defer client.close();
    var buf: [4096]u8 = undefined;
    var reader = client.stream.reader(io, &buf);
    return .{ .bytes = try reader.interface.allocRemaining(allocator, .limited(4 << 20)) };
}

fn check(reply: Reply, status: []const u8, needle: []const u8) !void {
    try testing.expectStringStartsWith(reply.header(), status);
    try testing.expect(std.mem.find(u8, reply.body(), needle) != null);
}

fn eql(a: []const u8, b: []const u8) bool {
    return std.mem.eql(u8, a, b);
}

fn checkWav(reply: Reply, rate: u32, model: []const u8) !void {
    try check(reply, "HTTP/1.1 200", "RIFF");
    try testing.expect(std.mem.find(u8, reply.header(), "Content-Type: audio/wav") != null);
    try testing.expect(std.mem.find(u8, reply.header(), model) != null);
    for ([_][]const u8{ "Job-Id", "Seed", "Seconds", "Wall-Ms", "T5-Ms", "Encode-Ms", "Sample-Ms", "Decode-Ms", "Realtime" }) |name| {
        var key: [64]u8 = undefined;
        try testing.expect(std.mem.find(u8, reply.header(), try std.fmt.bufPrint(&key, "X-AudioMax-{s}: ", .{name})) != null);
    }
    const pcm = try wav.inspectPcm(reply.body());
    try testing.expectEqual(rate, pcm.sample_rate);
    try testing.expectEqual(@as(usize, 2), pcm.frames());
}

fn post(listener: *net.Server, runner: *jobs.JobRunner, body: []const u8) !Reply {
    return exchange(listener, runner, "POST", "/v1/audio/generate", body, "");
}

test "HTTP jobs serve diffusion and autoregressive backends with SSE, cancellation and result retention" {
    var diffusion: Mock = .{};
    var ar: Mock = .{ .ar = true };
    var registry: registry_mod.ModelRegistry = .{};
    try registry.add(diffusion.backend());
    try registry.add(ar.backend());
    var runner: jobs.JobRunner = .{
        .allocator = allocator,
        .io = io,
        .registry = &registry,
        .metallib = metallib,
        .config = .{ .memory_cap = 100, .artifact_count = 1 },
    };
    try runner.start();
    defer runner.deinit();
    defer diffusion.stream_gate.set(io);
    defer ar.cancel_gate.set(io);

    const loopback: net.IpAddress = .{ .ip4 = .loopback(0) };
    var listener = try loopback.listen(io, .{});
    defer listener.deinit(io);

    {
        const reply = try exchange(&listener, &runner, "GET", "/health", "", "");
        defer reply.deinit();
        try check(reply, "HTTP/1.1 200", "\"engine\":\"audiomax\"");
    }
    {
        const reply = try exchange(&listener, &runner, "GET", "/v1/models", "", "");
        defer reply.deinit();
        try check(reply, "HTTP/1.1 200", "\"family\":\"autoregressive\"");
        try testing.expect(std.mem.find(u8, reply.body(), "\"family\":\"diffusion\"") != null);
        try testing.expect(std.mem.find(u8, reply.body(), "\"duration_semantics\":\"max_eos\"") != null);
        try testing.expect(std.mem.find(u8, reply.body(), "\"sample_rate\":48000") != null);
        try testing.expect(std.mem.find(u8, reply.body(), "\"lyrics\":true") != null);
        try testing.expect(std.mem.find(u8, reply.body(), "\"cot\":true") != null);
    }
    {
        const reply = try post(&listener, &runner, "{\"prompt\":\"music\",\"options\":{\"lyrics\":\"test\"}}");
        defer reply.deinit();
        try check(reply, "HTTP/1.1 400", "UnsupportedLyrics");
    }
    for ([_]struct { body: []const u8, reason: []const u8 }{
        .{ .body = "{\"prompt\":\"music\",\"options\":{\"cot\":\"off\"}}", .reason = "UnsupportedCot" },
        .{ .body = "{\"prompt\":\"music\",\"cot\":\"unknown\"}", .reason = "InvalidCot" },
        .{ .body = "{\"prompt\":\"music\",\"cot\":\"full\",\"options\":{\"cot\":\"off\"}}", .reason = "DuplicateOption" },
    }) |case| {
        const reply = try exchange(&listener, &runner, "POST", "/v1/jobs", case.body, "");
        defer reply.deinit();
        try check(reply, "HTTP/1.1 400", case.reason);
    }
    {
        const reply = try post(&listener, &runner, "{\"prompt\":\"music\",\"options\":{\"unknown\":true}}");
        defer reply.deinit();
        try check(reply, "HTTP/1.1 400", "UnknownField");
    }
    {
        const reply = try post(&listener, &runner, "{\"prompt\":\"stream\",\"seed\":42}");
        defer reply.deinit();
        try check(reply, "HTTP/1.1 202", "\"events_url\":\"/v1/audio/jobs/1/events\"");
        try testing.expect(std.mem.find(u8, reply.body(), "\"status\":\"queued\"") != null);
    }
    {
        const reply = try exchange(&listener, &runner, "GET", "/v1/audio/jobs/1/result", "", "");
        defer reply.deinit();
        try check(reply, "HTTP/1.1 409", "ResultNotReady");
    }
    {
        const client = try Client.open(&listener, &runner, "GET", "/v1/audio/jobs/1/events", "", "");
        defer client.close();
        defer diffusion.stream_gate.set(io);
        var buffer: [4096]u8 = undefined;
        var reader = client.stream.reader(io, &buffer);
        const status = try reader.interface.takeDelimiterInclusive('\n');
        try testing.expectStringStartsWith(status, "HTTP/1.1 200");
        var has_event_stream = false;
        while (true) {
            const line = try reader.interface.takeDelimiterInclusive('\n');
            if (eql(line, "\r\n")) break;
            has_event_stream = has_event_stream or std.mem.find(u8, line, "text/event-stream") != null;
        }
        try testing.expect(has_event_stream);
        diffusion.stream_gate.set(io);
        const body = try reader.interface.allocRemaining(allocator, .limited(4 << 20));
        defer allocator.free(body);
        try testing.expect(std.mem.find(u8, body, "event: progress") != null);
        try testing.expect(std.mem.find(u8, body, "event: completed") != null);
    }
    {
        const reply = try exchange(&listener, &runner, "GET", "/v1/audio/jobs/1", "", "");
        defer reply.deinit();
        try check(reply, "HTTP/1.1 200", "\"status\":\"completed\"");
        try testing.expect(std.mem.find(u8, reply.body(), "\"completed_units\":3") != null);
        try testing.expect(std.mem.find(u8, reply.body(), "\"result_url\":\"/v1/audio/jobs/1/result\"") != null);
    }
    {
        const reply = try exchange(&listener, &runner, "GET", "/v1/audio/jobs/1/result", "", "");
        defer reply.deinit();
        try checkWav(reply, 44100, api.default_model);
        try testing.expect(std.mem.find(u8, reply.header(), "X-AudioMax-Seed: 42") != null);
    }
    {
        const reply = try exchange(&listener, &runner, "POST", "/v1/jobs?sync=true", "{\"model\":\"mock-lyrics\",\"prompt\":\"song\",\"lyrics\":\"hello\",\"cot\":\"melody\"}", "");
        defer reply.deinit();
        try checkWav(reply, 48000, "mock-lyrics");
    }
    {
        const reply = try exchange(&listener, &runner, "GET", "/v1/audio/jobs/2", "", "");
        defer reply.deinit();
        try check(reply, "HTTP/1.1 200", "\"completed_units\":3,\"total_units\":3");
        try testing.expect(std.mem.find(u8, reply.body(), "\"stage\":\"tokens\"") != null);
    }
    {
        const reply = try exchange(&listener, &runner, "GET", "/v1/audio/jobs/1/result", "", "");
        defer reply.deinit();
        try check(reply, "HTTP/1.1 404", "ResultNotFound");
    }
    {
        const reply = try post(&listener, &runner, "{\"model\":\"mock-lyrics\",\"prompt\":\"hold\",\"options\":{\"cot\":\"off\",\"lyrics\":\"test\",\"dual_cfg\":{\"lyrics\":2,\"audio\":3}}}");
        defer reply.deinit();
        try check(reply, "HTTP/1.1 202", "\"job_id\":\"3\"");
        var state = runner.get(3).?;
        while (state.completed_units < 1 and !state.status.terminal()) state = runner.wait(3, state.revision).?;
        try testing.expectEqual(jobs.Status.running, state.status);
    }
    {
        const reply = try exchange(&listener, &runner, "GET", "/v1/audio/status", "", "");
        defer reply.deinit();
        try check(reply, "HTTP/1.1 200", "\"ready\":true");
        try testing.expect(std.mem.find(u8, reply.body(), "\"active_job\":\"3\"") != null);
        try testing.expect(std.mem.find(u8, reply.body(), "\"resident_models\":[{\"id\":\"mock-lyrics\",\"bytes\":64,\"pins\":1}]") != null);
        try testing.expect(std.mem.find(u8, reply.body(), "\"memory_budget\":100") != null);
    }
    {
        const reply = try exchange(&listener, &runner, "DELETE", "/v1/audio/jobs/3", "", "");
        defer reply.deinit();
        try check(reply, "HTTP/1.1 200", "\"status\":\"cancelling\"");
        ar.cancel_gate.set(io);
    }
    {
        const reply = try exchange(&listener, &runner, "GET", "/v1/audio/jobs/3/events", "", "");
        defer reply.deinit();
        try check(reply, "HTTP/1.1 200", "event: cancelled");
        try testing.expect(ar.canceled.load(.acquire));
    }
    {
        const reply = try exchange(&listener, &runner, "DELETE", "/v1/audio/jobs/3", "", "");
        defer reply.deinit();
        try check(reply, "HTTP/1.1 200", "\"status\":\"cancelled\"");
    }
    {
        const reply = try exchange(&listener, &runner, "GET", "/v1/audio/jobs/3/result", "", "");
        defer reply.deinit();
        try check(reply, "HTTP/1.1 404", "ResultNotFound");
    }
    {
        const reply = try post(&listener, &runner, "{\"prompt\":\"fail\"}");
        defer reply.deinit();
        try check(reply, "HTTP/1.1 202", "\"job_id\":\"4\"");
        const events = try exchange(&listener, &runner, "GET", "/v1/audio/jobs/4/events", "", "");
        defer events.deinit();
        try check(events, "HTTP/1.1 200", "event: failed");
        try testing.expect(std.mem.find(u8, events.body(), "MockFailure") != null);
    }
}

test "HTTP caps JSON bodies at 96 MiB and decoded WAVs at 64 MiB" {
    var diffusion: Mock = .{};
    var registry: registry_mod.ModelRegistry = .{};
    try registry.add(diffusion.backend());
    var runner: jobs.JobRunner = .{ .allocator = allocator, .io = io, .registry = &registry, .metallib = metallib };
    try runner.start();
    defer runner.deinit();

    const loopback: net.IpAddress = .{ .ip4 = .loopback(0) };
    var listener = try loopback.listen(io, .{});
    defer listener.deinit(io);
    const encoder = std.base64.standard.Encoder;
    const prefix = "{\"prompt\":\"music\",\"init_audio_b64\":\"";
    const suffix = "\"}";
    const valid_wav_size = (49 << 20) + 8; // Complete stereo frames and base64 triples.
    const oversized_wav_size = 66 << 20;
    const encoded_len = encoder.calcSize(valid_wav_size);
    const body = try allocator.alloc(u8, prefix.len + encoder.calcSize(oversized_wav_size) + suffix.len);
    defer allocator.free(body);
    @memcpy(body[0..prefix.len], prefix);
    @memset(body[prefix.len..], 'A'); // Zero PCM.
    const wav_header = try wav.encodeWavBytes(allocator, &.{ 0, 0 }, .{});
    defer allocator.free(wav_header);
    std.mem.writeInt(u32, wav_header[4..8], valid_wav_size - 8, .little);
    std.mem.writeInt(u32, wav_header[40..44], valid_wav_size - 44, .little);
    _ = encoder.encode(body[prefix.len..][0..encoder.calcSize(wav_header.len)], wav_header);
    const end = prefix.len + encoded_len;
    @memcpy(body[end..][0..suffix.len], suffix);
    {
        const reply = try exchange(&listener, &runner, "POST", "/v1/audio/generate", body[0 .. end + suffix.len], "Accept: audio/wav\r\n");
        defer reply.deinit();
        try checkWav(reply, 44100, api.default_model);
    }
    {
        @memset(body[end..][0..suffix.len], 'A');
        @memcpy(body[body.len - suffix.len ..], suffix);
        const reply = try post(&listener, &runner, body);
        defer reply.deinit();
        try check(reply, "HTTP/1.1 400", "AudioTooLong");
    }
    {
        const data = "{\"prompt\":\"chunked\"}";
        const chunked = try std.fmt.allocPrint(allocator, "{x}\r\n{s}\r\n0\r\n\r\n", .{ data.len, data });
        defer allocator.free(chunked);
        const reply = try exchange(&listener, &runner, "POST", "/v1/audio/generate?sync=true", chunked, "Transfer-Encoding: chunked\r\n");
        defer reply.deinit();
        try checkWav(reply, 44100, api.default_model);
    }
    {
        const reply = try exchange(&listener, &runner, "POST", "/v1/audio/generate", "", "Content-Length: 100663297\r\nExpect: 100-continue\r\n");
        defer reply.deinit();
        try check(reply, "HTTP/1.1 413", "RequestBodyTooLarge");
    }
    {
        const length = (96 << 20) + 1;
        const end_chunk = "\r\n0\r\n\r\n";
        var header: [32]u8 = undefined;
        const start_chunk = try std.fmt.bufPrint(&header, "{x}\r\n", .{length});
        const chunked = try allocator.alloc(u8, start_chunk.len + length + end_chunk.len);
        defer allocator.free(chunked);
        @memcpy(chunked[0..start_chunk.len], start_chunk);
        @memset(chunked[start_chunk.len..][0..length], ' ');
        @memcpy(chunked[chunked.len - end_chunk.len ..], end_chunk);
        const reply = try exchange(&listener, &runner, "POST", "/v1/audio/generate", chunked, "Transfer-Encoding: chunked\r\n");
        defer reply.deinit();
        try check(reply, "HTTP/1.1 413", "RequestBodyTooLarge");
    }
}

test "YuE2 discovery probes nested and direct directories and validates component file types" {
    var tmp = testing.tmpDir(.{});
    defer tmp.cleanup();
    const root = try std.fs.path.join(allocator, &.{ ".zig-cache", "tmp", &tmp.sub_path });
    defer allocator.free(root);
    var nested = try tmp.dir.createDirPathOpen(io, "YuE2-RS-FTW-4.6B", .{});
    defer nested.close(io);

    try nested.writeFile(io, .{ .sub_path = yue2_common.backbone_file, .data = "fixture" });
    try nested.writeFile(io, .{ .sub_path = yue2_common.vae_file, .data = "" });
    var probe = try yue2.Backend.discover(allocator, io, root, "", .fp32);
    try testing.expect(!probe.backend().describe().available);
    try testing.expectEqual(@as(usize, 1), probe.backend().describe().missing_components.len);
    try testing.expectEqualStrings(yue2_common.vae_file, probe.backend().describe().missing_components[0]);

    try nested.writeFile(io, .{ .sub_path = yue2_common.vae_file, .data = "fixture" });
    probe = try yue2.Backend.discover(allocator, io, root, "", .fp32);
    try testing.expect(probe.backend().describe().available);
    const direct = try std.fs.path.join(allocator, &.{ root, "YuE2-RS-FTW-4.6B" });
    defer allocator.free(direct);
    probe = try yue2.Backend.discover(allocator, io, direct, "", .fp32);
    try testing.expect(probe.backend().describe().available);

    try nested.writeFile(io, .{ .sub_path = yue2_common.q8_file, .data = "fixture" });
    probe = try yue2.Backend.discover(allocator, io, root, "", .fp32);
    try testing.expectEqual(yue2.Quant.bf16, probe.quant);
    probe = try yue2.Backend.discoverQuant(allocator, io, root, "", .fp32, .q8_0);
    try testing.expect(probe.backend().describe().available);
    try testing.expectEqual(yue2.Quant.q8_0, probe.quant);
    try nested.deleteFile(io, yue2_common.backbone_file);
    probe = try yue2.Backend.discover(allocator, io, root, "", .fp32);
    try testing.expect(probe.backend().describe().available);
    try testing.expectEqual(yue2.Quant.q8_0, probe.quant);
    probe = try yue2.Backend.discoverQuant(allocator, io, root, "", .fp32, .bf16);
    try testing.expect(!probe.backend().describe().available);
    try testing.expectEqualStrings(yue2_common.backbone_file, probe.backend().describe().missing_components[0]);

    try tmp.dir.createDir(io, yue2_common.backbone_file, .default_dir);
    probe = try yue2.Backend.discover(allocator, io, root, root, .fp32);
    const descriptor = probe.backend().describe();
    try testing.expect(!descriptor.available);
    try testing.expectEqual(@as(usize, 2), descriptor.missing_components.len);
    try testing.expectEqualStrings(yue2_common.backbone_file, descriptor.missing_components[0]);
    try testing.expectEqualStrings(yue2_common.vae_file, descriptor.missing_components[1]);
}

test "YuE2 estimates validate request limits and account for text and guidance" {
    var model = try yue2.Backend.discover(allocator, io, "", "", .fp32);
    const backend = model.backend();
    var request: api.Request = .{ .model = yue2.id, .prompt = "Instrumental piano" };
    const base = try backend.estimate(request);
    model.cot = .off;
    const without_score = try backend.estimate(request);
    try testing.expect(without_score.estimated_units < base.estimated_units);
    try testing.expect(without_score.scratch_bytes < base.scratch_bytes);
    request.options.cot = .full;
    try testing.expectEqual(base, try backend.estimate(request));
    model.cot = .full;
    request.options.cot = .off;
    try testing.expectEqual(without_score, try backend.estimate(request));
    request.options.cot = null;
    request.options.lyrics = "";
    try testing.expectEqual(base, try backend.estimate(request));
    request.options.lyrics = "This is a song.";
    const dual = try backend.estimate(request);
    try testing.expect(dual.scratch_bytes > base.scratch_bytes);
    request.options.cfg = 1.75;
    try testing.expect((try backend.estimate(request)).scratch_bytes < dual.scratch_bytes);
    request.options.dual_cfg = .{ .audio = 2, .lyrics = 1 };
    try testing.expectError(error.AmbiguousCfg, backend.estimate(request));
    request.options.cfg = null;
    request.options.dual_cfg.?.audio = std.math.inf(f32);
    try testing.expectError(error.InvalidArGuidance, backend.estimate(request));
    request.options.dual_cfg = null;
    request.options.steps = 129;
    try testing.expectError(error.InvalidSteps, backend.estimate(request));
    request.options.steps = 1;
    request.options.seconds = 481;
    try testing.expectError(error.InvalidDuration, backend.estimate(request));
    request.options.seconds = 480;
    const long_style = try allocator.alloc(u8, (64 << 10) + 1);
    defer allocator.free(long_style);
    @memset(long_style, 'a');
    request.prompt = long_style[1..];
    try testing.expect((try backend.estimate(request)).scratch_bytes > base.scratch_bytes);
    request.prompt = long_style;
    try testing.expectError(error.PromptTooLong, backend.estimate(request));
    request.prompt = "\xff";
    try testing.expectError(error.InvalidPromptUtf8, backend.estimate(request));
}

const small_id = "stable-audio-3-sm-music";
const instrumental = "{\"model\":\"" ++ yue2.id ++ "\",\"prompt\":\"Instrumental, warm ambient piano and soft cello, 84 BPM\",\"seconds\":8,\"steps\":8,\"seed\":4646}";
const small_request = "{\"model\":\"" ++ small_id ++ "\",\"prompt\":\"Ambient piano\",\"seconds\":1,\"steps\":1,\"seed\":4646}";
const medium_request = "{\"prompt\":\"Ambient piano\",\"seconds\":1,\"steps\":1,\"seed\":4646}";

fn resident(runner: *jobs.JobRunner, model: []const u8) ?registry_mod.ModelRegistry.Residency {
    const status = runner.status();
    for (status.resident_models[0..status.resident_count]) |entry| {
        if (eql(model, entry.id)) return entry;
    }
    return null;
}

fn syncPost(listener: *net.Server, runner: *jobs.JobRunner, body: []const u8, rate: u32) !void {
    const reply = try exchange(listener, runner, "POST", "/v1/audio/generate?sync=true", body, "");
    defer reply.deinit();
    try check(reply, "HTTP/1.1 200", "RIFF");
    try testing.expectEqual(rate, (try wav.inspectPcm(reply.body())).sample_rate);
}

test "live registry discovers all three models and reports missing YuE2 assets independently" {
    const dir = weights.envModelsDir() orelse return error.SkipZigTest;
    const yue2_dir = weights.envYue2Dir() orelse return error.SkipZigTest;
    var registry: registry_mod.ModelRegistry = .{};
    var bundles: registry_mod.Bundles = .{};
    try bundles.discover(&registry, allocator, io, .{ .models_dir = dir, .yue2_dir = yue2_dir });
    try testing.expectEqual(@as(usize, 3), registry.count);
    for ([_][]const u8{ api.default_model, small_id, yue2.id }, 0..) |id, i| {
        try testing.expectEqual(@as(?usize, i), registry.find(id));
        try testing.expect(registry.storage[i].backend.describe().available);
    }
    registry = .{};
    try bundles.discover(&registry, allocator, io, .{ .models_dir = dir });
    try testing.expect(registry.storage[0].backend.describe().available);
    try testing.expect(registry.storage[1].backend.describe().available);
    const unavailable = registry.storage[2].backend.describe();
    try testing.expect(!unavailable.available);
    try testing.expectEqual(@as(usize, 2), unavailable.missing_components.len);
    try testing.expectEqualStrings(yue2_common.backbone_file, unavailable.missing_components[0]);
    try testing.expectEqualStrings(yue2_common.vae_file, unavailable.missing_components[1]);
    registry = .{};
    try bundles.discover(&registry, allocator, io, .{ .yue2_dir = yue2_dir });
    try testing.expect(!registry.storage[0].backend.describe().available);
    try testing.expect(!registry.storage[1].backend.describe().available);
    try testing.expect(registry.storage[2].backend.describe().available);
}

test "live YuE2 reuses towers and returns to sequential execution under a smaller cap" {
    const dir = weights.envYue2Dir() orelse return error.SkipZigTest;
    const metal = try @import("metal.zig").MetalCtx.init(metallib);
    defer metal.deinit();
    const ctx: api.Context = .{ .allocator = allocator, .io = io, .metal = metal };
    var model = try yue2.Backend.discover(allocator, io, "", dir, .fp32);
    model.cot = .off;
    var registry: registry_mod.ModelRegistry = .{};
    try registry.add(model.backend());
    defer registry.unloadAll();
    const request: api.Request = .{ .model = yue2.id, .prompt = "piano", .seed = 42, .options = .{ .seconds = 1, .steps = 1 } };
    const estimate = try model.backend().estimate(request);
    const cached = estimate.cached_peak_bytes.?;
    const sequential = estimate.weight_bytes + estimate.scratch_bytes;
    try testing.expect(cached > sequential);
    if (metal.workingSetSize() < cached) return error.SkipZigTest;

    var idle: u64 = 0;
    var pcm_hash: u64 = 0;
    for ([_]u64{ cached, cached, sequential }, 0..) |cap, run| {
        registry.configureBudget(metal.workingSetSize(), cap);
        const backend = try registry.acquire(0, ctx, estimate);
        defer registry.release(0);
        if (run == 1) try testing.expectEqual(idle, backend.residentBytes());
        if (run == 2) try testing.expect(backend.residentBytes() <= estimate.weight_bytes);
        const job = try backend.startJob(ctx, request);
        defer job.deinit();
        while (true) switch (try job.advance(ctx)) {
            .working => try testing.expect(registry.bytes() <= cap),
            .cancelled => return error.UnexpectedCancellation,
            .completed => |artifact| {
                defer allocator.free(artifact.wav);
                const hash = std.hash.Wyhash.hash(0, artifact.wav);
                if (run == 0) pcm_hash = hash else try testing.expectEqual(pcm_hash, hash);
                try testing.expectEqual(run == 1, artifact.timings.tower_load_ms == 0);
                break;
            },
        };
        if (run == 0) {
            idle = registry.bytes();
            try testing.expect(idle > sequential);
        } else if (run == 1) {
            try testing.expectEqual(idle, registry.bytes());
        } else try testing.expect(registry.bytes() <= estimate.weight_bytes);
    }
    registry.unloadAll();
    try testing.expectEqual(0, registry.bytes());
}

test "live HTTP YuE2 renders, cancels and shares the working-set budget with both SA3 models" {
    const dir = weights.envModelsDir() orelse return error.SkipZigTest;
    const yue2_dir = weights.envYue2Dir() orelse return error.SkipZigTest;
    var bundles: registry_mod.Bundles = .{};
    var registry: registry_mod.ModelRegistry = .{};
    try bundles.discover(&registry, allocator, io, .{ .models_dir = dir, .yue2_dir = yue2_dir });
    var cap: u64 = 0;
    for (registry.storage[0..registry.count], 0..) |entry, i| {
        const estimate = try entry.backend.estimate(.{
            .prompt = "Instrumental, warm ambient piano and soft cello, 84 BPM",
            .options = .{ .seconds = if (i == 2) 8 else 1, .steps = if (i == 2) 8 else 1 },
        });
        cap = @max(cap, estimate.weight_bytes + estimate.scratch_bytes);
    }
    var runner: jobs.JobRunner = .{
        .allocator = allocator,
        .io = io,
        .registry = &registry,
        .metallib = metallib,
        .config = .{ .memory_cap = cap + (16 << 20) },
    };
    try runner.start();
    defer runner.deinit();
    const loopback: net.IpAddress = .{ .ip4 = .loopback(0) };
    var listener = try loopback.listen(io, .{});
    defer listener.deinit(io);

    for ([_][]const u8{ api.default_model, small_id }) |id| {
        const body = try std.fmt.allocPrint(allocator, "{{\"model\":\"{s}\",\"prompt\":\"piano\",\"options\":{{\"cot\":\"off\"}}}}", .{id});
        defer allocator.free(body);
        const reply = try post(&listener, &runner, body);
        defer reply.deinit();
        try check(reply, "HTTP/1.1 400", "UnsupportedCot");
    }
    {
        const too_large = "{\"model\":\"" ++ yue2.id ++ "\",\"prompt\":\"ambient\",\"seconds\":480,\"lyrics\":\"a song\"}";
        const reply = try post(&listener, &runner, too_large);
        defer reply.deinit();
        try check(reply, "HTTP/1.1 503", "MemoryBudgetExceeded");
    }
    try syncPost(&listener, &runner, small_request, 44100);
    try testing.expect(resident(&runner, small_id) != null);
    {
        const accepted = try post(&listener, &runner, instrumental);
        defer accepted.deinit();
        try check(accepted, "HTTP/1.1 202", "\"job_id\":\"2\"");
        const events = try exchange(&listener, &runner, "GET", "/v1/audio/jobs/2/events", "", "");
        defer events.deinit();
        try check(events, "HTTP/1.1 200", "event: completed");
        const state = runner.get(2).?;
        try testing.expectEqual(state.completed_units, state.total_units);
        try testing.expect(state.completed_units > 8 and state.completed_units < 18_000);
        for ([_][]const u8{ "load", "score", "music", "flow", "vae", "wav" }) |stage| {
            var found = false;
            for (state.stage_timings[0..state.stages]) |timing| {
                if (eql(timing.stage, stage) and timing.wall_ms > 0) found = true;
            }
            try testing.expect(found);
        }
        const reply = try exchange(&listener, &runner, "GET", "/v1/audio/jobs/2/result", "", "");
        defer reply.deinit();
        try check(reply, "HTTP/1.1 200", "RIFF");
        const pcm = try wav.inspectPcm(reply.body());
        try testing.expectEqual(@as(u32, 48000), pcm.sample_rate);
        try testing.expectEqual(@as(u16, 2), pcm.channels);
        try testing.expectEqual(@as(usize, 1920 * 200 - 64), pcm.frames());
        try testing.expectEqual(pcm.frames(), state.timings.frames);
        try testing.expect(std.mem.indexOf(u8, reply.header(), "X-AudioMax-Seconds: 7.998667") != null);
        try testing.expect(std.mem.indexOf(u8, reply.header(), "X-AudioMax-Seed: 4646") != null);
        try testing.expect(std.mem.indexOf(u8, reply.header(), "X-AudioMax-Model: " ++ yue2.id) != null);
        var peak: f32 = 0;
        for (0..pcm.frames()) |frame| {
            for (0..2) |channel| peak = @max(peak, @abs(pcm.sample(frame, channel)));
        }
        try testing.expect(std.math.isFinite(peak) and peak > 0);
    }
    try testing.expect(resident(&runner, small_id) == null);
    const idle_yue2 = resident(&runner, yue2.id).?.bytes;
    try testing.expect(idle_yue2 > 0 and idle_yue2 < (32 << 20));
    try syncPost(&listener, &runner, small_request, 44100);
    {
        const accepted = try post(&listener, &runner, instrumental);
        defer accepted.deinit();
        try check(accepted, "HTTP/1.1 202", "\"job_id\":\"4\"");
        var state = runner.get(4).?;
        while (!state.status.terminal() and !(eql(state.stage, "music") and state.completed_units > 0))
            state = runner.wait(4, state.revision).?;
        try testing.expectEqual(.running, state.status);
        try testing.expect(resident(&runner, yue2.id).?.bytes > idle_yue2);
        try testing.expect(resident(&runner, small_id) == null);
        const cancelled = try exchange(&listener, &runner, "DELETE", "/v1/audio/jobs/4", "", "");
        defer cancelled.deinit();
        try check(cancelled, "HTTP/1.1 200", "cancel");
        while (!state.status.terminal()) state = runner.wait(4, state.revision).?;
        try testing.expectEqual(.cancelled, state.status);
        try testing.expectEqual(idle_yue2, resident(&runner, yue2.id).?.bytes);
        const no_result = try exchange(&listener, &runner, "GET", "/v1/audio/jobs/4/result", "", "");
        defer no_result.deinit();
        try check(no_result, "HTTP/1.1 404", "ResultNotFound");
    }
    try syncPost(&listener, &runner, small_request, 44100);
    try syncPost(&listener, &runner, medium_request, 44100);
    try testing.expect(resident(&runner, api.default_model) != null);
    try testing.expect(resident(&runner, small_id) == null);
    try testing.expect(resident(&runner, yue2.id) == null);
}

test "live HTTP discovers new adapters and validates request selections" {
    const dir = weights.envModelsDir() orelse return error.SkipZigTest;
    var tmp = testing.tmpDir(.{});
    defer tmp.cleanup();
    const root = try std.fs.path.join(allocator, &.{ ".zig-cache", "tmp", &tmp.sub_path });
    defer allocator.free(root);
    var registry: registry_mod.ModelRegistry = .{ .loras_dir = root };
    var bundles: registry_mod.Bundles = .{};
    try bundles.discover(&registry, allocator, io, .{ .models_dir = dir });
    var runner: jobs.JobRunner = .{ .allocator = allocator, .io = io, .registry = &registry, .metallib = metallib };
    try runner.start();
    defer runner.deinit();
    const loopback: net.IpAddress = .{ .ip4 = .loopback(0) };
    var listener = try loopback.listen(io, .{});
    defer listener.deinit(io);
    const before = try exchange(&listener, &runner, "GET", "/v1/loras", "", "");
    defer before.deinit();
    try check(before, "HTTP/1.1 200", "\"loras\":[]");
    var nested = try tmp.dir.createDirPathOpen(io, "trained", .{});
    defer nested.close(io);
    inline for (.{ api.default_model, small_id }) |id| {
        const header = "{\"__metadata__\":{\"lora_config\":\"{\\\"base_model\\\":\\\"" ++ id ++ "\\\"}\"}," ++
            "\"model.postprocess_conv.parametrizations.weight.0.lora_A\":{\"dtype\":\"F16\",\"shape\":[1,256],\"data_offsets\":[0,512]}," ++
            "\"model.postprocess_conv.parametrizations.weight.0.lora_B\":{\"dtype\":\"F16\",\"shape\":[256,1],\"data_offsets\":[512,1024]}}";
        var bytes: [8 + header.len + 1024]u8 = @splat(0);
        std.mem.writeInt(u64, bytes[0..8], header.len, .little);
        @memcpy(bytes[8..][0..header.len], header);
        try nested.writeFile(io, .{ .sub_path = id ++ ".safetensors", .data = &bytes });
        const listing = try exchange(&listener, &runner, "GET", "/v1/loras", "", "");
        defer listing.deinit();
        try check(listing, "HTTP/1.1 200", id ++ ".safetensors");
        try syncPost(&listener, &runner, "{\"model\":\"" ++ id ++ "\",\"prompt\":\"piano\",\"options\":{\"seconds\":1,\"steps\":1,\"loras\":[{\"name\":\"" ++ id ++ "\"}]}}", 44100);
    }
    inline for (.{ .{ yue2.id, small_id, "UnsupportedLoras" }, .{ api.default_model, small_id, "IncompatibleLoraBaseModel" }, .{ small_id, "../test", "InvalidLoraName" }, .{ small_id, "absent", "UnknownLora" } }) |case| {
        const reply = try post(&listener, &runner, "{\"model\":\"" ++ case[0] ++ "\",\"prompt\":\"piano\",\"options\":{\"loras\":[{\"name\":\"" ++ case[1] ++ "\"}]}}");
        defer reply.deinit();
        try check(reply, "HTTP/1.1 400", case[2]);
    }
}
