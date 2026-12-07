const std = @import("std");
const testing = std.testing;
const api = @import("backend.zig");
const wav = @import("wav.zig");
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
            .supports = .{ .lyrics = self.ar, .dual_cfg = self.ar, .audio_to_audio = !self.ar },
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
    return .{ .bytes = try reader.interface.allocRemaining(allocator, .limited(1 << 20)) };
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
    }
    {
        const reply = try post(&listener, &runner, "{\"prompt\":\"music\",\"options\":{\"lyrics\":\"test\"}}");
        defer reply.deinit();
        try check(reply, "HTTP/1.1 400", "UnsupportedLyrics");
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
        const body = try reader.interface.allocRemaining(allocator, .limited(1 << 20));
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
        const reply = try exchange(&listener, &runner, "POST", "/v1/audio/generate?sync=true", "{\"model\":\"mock-lyrics\",\"prompt\":\"song\",\"lyrics\":\"hello\"}", "");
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
        const reply = try post(&listener, &runner, "{\"model\":\"mock-lyrics\",\"prompt\":\"hold\",\"options\":{\"lyrics\":\"test\",\"dual_cfg\":{\"lyrics\":2,\"audio\":3}}}");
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

test "HTTP accepts large base64 WAV requests and enforces the 64 MiB body limit" {
    var diffusion: Mock = .{};
    var registry: registry_mod.ModelRegistry = .{};
    try registry.add(diffusion.backend());
    var runner: jobs.JobRunner = .{ .allocator = allocator, .io = io, .registry = &registry, .metallib = metallib };
    try runner.start();
    defer runner.deinit();

    const loopback: net.IpAddress = .{ .ip4 = .loopback(0) };
    var listener = try loopback.listen(io, .{});
    defer listener.deinit(io);
    const samples = try allocator.alloc(f32, 1 << 20);
    defer allocator.free(samples);
    @memset(samples, 0.3);
    const audio = try wav.encodeWavBytes(allocator, samples, .{});
    defer allocator.free(audio);
    const encoder = std.base64.standard.Encoder;
    const prefix = "{\"prompt\":\"music\",\"init_audio_b64\":\"";
    const suffix = "\"}";
    const encoded_len = encoder.calcSize(audio.len);
    const body = try allocator.alloc(u8, api.max_audio_bytes);
    defer allocator.free(body);
    @memcpy(body[0..prefix.len], prefix);
    _ = encoder.encode(body[prefix.len..][0..encoded_len], audio);
    const end = prefix.len + encoded_len;
    @memcpy(body[end..][0..suffix.len], suffix);
    @memset(body[end + suffix.len ..], ' ');
    {
        const reply = try exchange(&listener, &runner, "POST", "/v1/audio/generate", body, "Accept: audio/wav\r\n");
        defer reply.deinit();
        try checkWav(reply, 44100, api.default_model);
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
        const reply = try exchange(&listener, &runner, "POST", "/v1/audio/generate", "", "Content-Length: 67108865\r\nExpect: 100-continue\r\n");
        defer reply.deinit();
        try check(reply, "HTTP/1.1 413", "RequestBodyTooLarge");
    }
}
