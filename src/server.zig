//! HTTP/1.1 connections run independently. Only the JobRunner touches Metal.
const std = @import("std");
const api = @import("backend.zig");
const jobs = @import("job_runner.zig");
const registry = @import("registry.zig");
const JobRunner = jobs.JobRunner;
const Request = std.http.Server.Request;
const Allocator = std.mem.Allocator;
const net = std.Io.net;
const eql = std.mem.eql;

const max_connections = 64;
const max_request_body_bytes = 96 << 20;
const job_prefix = "/v1/audio/jobs/";

pub fn serve(runner: *JobRunner, address: net.IpAddress) !void {
    var listener = try address.listen(runner.io, .{ .reuse_address = true });
    defer listener.deinit(runner.io);
    var connections: Connections = .{ .runner = runner };
    defer connections.drain();
    std.debug.print("audiomax listening on {f}\n", .{listener.socket.address});
    while (true) {
        const stream = listener.accept(runner.io) catch |err| switch (err) {
            error.ConnectionAborted => continue,
            else => return err,
        };
        if (!connections.acquire()) {
            defer stream.close(runner.io);
            var out = stream.writer(runner.io, &.{});
            out.interface.writeAll("HTTP/1.1 503 Service Unavailable\r\nConnection: close\r\nContent-Length: 0\r\n\r\n") catch {};
            continue;
        }
        const thread = std.Thread.spawn(.{}, Connections.handle, .{ &connections, stream }) catch {
            stream.close(runner.io);
            connections.release();
            continue;
        };
        thread.detach();
    }
}

const Connections = struct {
    runner: *JobRunner,
    mutex: std.Io.Mutex = .init,
    condition: std.Io.Condition = .init,
    count: usize = 0,

    fn acquire(self: *Connections) bool {
        const io = self.runner.io;
        self.mutex.lockUncancelable(io);
        defer self.mutex.unlock(io);
        if (self.count == max_connections) return false;
        self.count += 1;
        return true;
    }

    fn release(self: *Connections) void {
        const io = self.runner.io;
        self.mutex.lockUncancelable(io);
        defer self.mutex.unlock(io);
        self.count -= 1;
        self.condition.signal(io);
    }

    fn drain(self: *Connections) void {
        const io = self.runner.io;
        self.mutex.lockUncancelable(io);
        defer self.mutex.unlock(io);
        while (self.count != 0) self.condition.waitUncancelable(io, &self.mutex);
    }

    fn handle(self: *Connections, stream: net.Stream) void {
        defer self.release();
        handleConnection(self.runner, stream);
    }
};

pub fn handleConnection(runner: *JobRunner, stream: net.Stream) void {
    defer stream.close(runner.io);
    var read_buffer: [16 << 10]u8 = undefined;
    var write_buffer: [4096]u8 = undefined;
    var input = stream.reader(runner.io, &read_buffer);
    var output = stream.writer(runner.io, &write_buffer);
    var http = std.http.Server.init(&input.interface, &output.interface);
    var request = http.receiveHead() catch |err| {
        if (err == error.HttpHeadersInvalid or err == error.HttpHeadersOversize) {
            output.interface.writeAll("HTTP/1.1 400 Bad Request\r\nConnection: close\r\nContent-Length: 0\r\n\r\n") catch return;
            output.interface.flush() catch {};
        }
        return;
    };
    if (request.head.expect) |expect| {
        if (!eql(u8, expect, "100-continue")) {
            fail(runner.allocator, &request, .expectation_failed, "UnsupportedExpectation") catch {};
            return;
        }
    }
    route(runner, &request) catch |err| switch (err) {
        error.WriteFailed => {},
        else => std.debug.print("audiomax HTTP: {s}\n", .{@errorName(err)}),
    };
}

fn route(runner: *JobRunner, request: *Request) !void {
    const allocator = runner.allocator;
    var uri = std.mem.splitScalar(u8, request.head.target, '?');
    const path = uri.first();
    const query = uri.next() orelse "";
    if (request.head.method == .GET) {
        if (eql(u8, path, "/v1/loras")) {
            var arena: std.heap.ArenaAllocator = .init(allocator);
            defer arena.deinit();
            return json(allocator, request, .ok, .{ .loras = try @import("lora.zig").list(arena.allocator(), runner.io, runner.registry.loras_dir) });
        }
        if (eql(u8, path, "/health")) return json(allocator, request, .ok, .{ .status = "ok", .engine = "audiomax", .version = "0.1.0" });
        if (eql(u8, path, "/v1/models")) {
            var descriptors: [registry.max_models]api.ModelDescriptor = undefined;
            return json(allocator, request, .ok, .{ .models = runner.describeModels(&descriptors) });
        }
        if (eql(u8, path, "/v1/audio/status")) {
            const status = runner.status();
            var id_buf: [20]u8 = undefined;
            const active = if (status.active_job) |id| try std.fmt.bufPrint(&id_buf, "{d}", .{id}) else null;
            return json(allocator, request, .ok, .{
                .ready = status.ready,
                .device_name = status.device_name[0..status.device_name_len],
                .active_job = active,
                .queue_depth = status.queue_depth,
                .resident_models = status.resident_models[0..status.resident_count],
                .memory_bytes = status.memory_bytes,
                .memory_budget = status.memory_budget,
                .recommended_working_set = status.recommended_working_set,
            });
        }
    }
    if (request.head.method == .POST and (eql(u8, path, "/v1/audio/generate") or eql(u8, path, "/v1/jobs")))
        return generate(runner, request, syncRequested(request, query));
    if (std.mem.startsWith(u8, path, job_prefix)) {
        var parts = std.mem.splitScalar(u8, path[job_prefix.len..], '/');
        const id = std.fmt.parseInt(u64, parts.first(), 10) catch return fail(allocator, request, .not_found, "UnknownJob");
        const suffix = parts.next();
        if (parts.next() != null) return fail(allocator, request, .not_found, "UnknownRoute");
        if (request.head.method == .DELETE and suffix == null) {
            const state = runner.cancel(id) orelse return fail(allocator, request, .not_found, "UnknownJob");
            return jobJson(allocator, request, state);
        }
        if (request.head.method == .GET) {
            const state = runner.get(id) orelse return fail(allocator, request, .not_found, "UnknownJob");
            const tail = suffix orelse return jobJson(allocator, request, state);
            if (eql(u8, tail, "result")) return result(runner, request, state);
            if (eql(u8, tail, "events")) return events(runner, request, state);
        }
    }
    return fail(allocator, request, .not_found, "UnknownRoute");
}

fn syncRequested(request: *Request, query: []const u8) bool {
    var params = std.mem.splitScalar(u8, query, '&');
    while (params.next()) |param| if (eql(u8, param, "sync=true")) return true;
    var headers = request.iterateHeaders();
    while (headers.next()) |header| {
        if (!std.ascii.eqlIgnoreCase(header.name, "accept")) continue;
        var types = std.mem.splitScalar(u8, header.value, ',');
        while (types.next()) |media| {
            const kind = media[0 .. std.mem.findScalar(u8, media, ';') orelse media.len];
            if (std.ascii.eqlIgnoreCase(std.mem.trim(u8, kind, " \t"), "audio/wav")) return true;
        }
    }
    return false;
}

const JsonOptions = struct {
    negative_prompt: ?[]const u8 = null,
    seconds: ?f64 = null,
    steps: ?u32 = null,
    cfg: ?f32 = null,
    apg: ?f32 = null,
    sigma_max: ?f32 = null,
    init_audio_b64: ?[]const u8 = null,
    init_noise_level: ?f32 = null,
    inpaint_audio_b64: ?[]const u8 = null,
    inpaint_start: ?f64 = null,
    inpaint_end: ?f64 = null,
    lyrics: ?[]const u8 = null,
    cot: ?[]const u8 = null,
    dual_cfg: ?api.DualCfg = null,
    loras: ?[]const api.LoraSpec = null,
};

const JsonRequest = struct {
    model: []const u8 = api.default_model,
    prompt: []const u8,
    seed: ?u64 = null,
    output_format: @FieldType(api.Request, "output_format") = .wav,
    options: JsonOptions = .{},

    negative_prompt: ?[]const u8 = null,
    seconds: ?f64 = null,
    steps: ?u32 = null,
    cfg: ?f32 = null,
    apg: ?f32 = null,
    sigma_max: ?f32 = null,
    init_audio_b64: ?[]const u8 = null,
    init_noise_level: ?f32 = null,
    inpaint_audio_b64: ?[]const u8 = null,
    inpaint_start: ?f64 = null,
    inpaint_end: ?f64 = null,
    lyrics: ?[]const u8 = null,
    cot: ?[]const u8 = null,
    dual_cfg: ?api.DualCfg = null,
    loras: ?[]const api.LoraSpec = null,
};

fn decodeAudio(allocator: Allocator, text: ?[]const u8) !?[]const u8 {
    const encoded = text orelse return null;
    const decoder = std.base64.standard.Decoder;
    const len = try decoder.calcSizeForSlice(encoded);
    if (len > api.max_audio_bytes) return error.AudioTooLong;
    const binary = try allocator.alloc(u8, len);
    try decoder.decode(binary, encoded);
    return binary;
}

fn decodeRequest(allocator: Allocator, body: []const u8) !api.Request {
    var input = try std.json.parseFromSliceLeaky(JsonRequest, allocator, body, .{ .max_value_len = max_request_body_bytes });
    inline for (@typeInfo(JsonOptions).@"struct".field_names) |field| {
        if (@field(input, field)) |value| {
            if (@field(input.options, field) != null) return error.DuplicateOption;
            @field(input.options, field) = value;
        }
    }
    var request: api.Request = .{ .model = input.model, .prompt = input.prompt, .seed = input.seed, .output_format = input.output_format };
    inline for (@typeInfo(api.Options).@"struct".field_names) |field| {
        @field(request.options, field) = if (comptime eql(u8, field, "init_audio") or eql(u8, field, "inpaint_audio"))
            try decodeAudio(allocator, @field(input.options, field ++ "_b64"))
        else if (comptime eql(u8, field, "cot"))
            if (input.options.cot) |cot| std.meta.stringToEnum(api.Cot, cot) orelse return error.InvalidCot else null
        else if (comptime eql(u8, field, "loras")) input.options.loras orelse &.{} else @field(input.options, field);
    }
    return request;
}

fn generate(runner: *JobRunner, request: *Request, sync: bool) !void {
    const allocator = runner.allocator;
    if (request.head.transfer_encoding != .none and request.head.content_length != null)
        return fail(allocator, request, .bad_request, "AmbiguousBodyLength");
    if (request.head.transfer_compression != .identity)
        return fail(allocator, request, .unsupported_media_type, "UnsupportedContentEncoding");
    if ((request.head.content_length orelse 0) > max_request_body_bytes)
        return fail(allocator, request, .payload_too_large, "RequestBodyTooLarge");

    const accepted = accepted: {
        var arena: std.heap.ArenaAllocator = .init(allocator);
        defer arena.deinit();
        const a = arena.allocator();
        var buffer: [4096]u8 = undefined;
        const reader = try request.readerExpectContinue(&buffer);
        const body: []const u8 = if (request.head.content_length) |length| body: {
            const bytes = try a.alloc(u8, @intCast(length));
            reader.readSliceAll(bytes) catch return fail(allocator, request, .bad_request, "IncompleteBody");
            break :body bytes;
        } else reader.allocRemaining(a, .limited(max_request_body_bytes + 1)) catch |err| {
            const oversized = err == error.StreamTooLong;
            return fail(allocator, request, if (oversized) .payload_too_large else .bad_request, if (oversized) "RequestBodyTooLarge" else "InvalidBody");
        };
        if (body.len > max_request_body_bytes) return fail(allocator, request, .payload_too_large, "RequestBodyTooLarge");
        const generation = decodeRequest(a, body) catch |err| return fail(allocator, request, .bad_request, @errorName(err));
        break :accepted runner.submit(generation) catch |err| {
            const status: std.http.Status = switch (err) {
                error.RunnerUnavailable, error.ModelUnavailable, error.MemoryBudgetExceeded => .service_unavailable,
                error.QueueFull => .too_many_requests,
                error.OutOfMemory => .internal_server_error,
                else => .bad_request,
            };
            return fail(allocator, request, status, @errorName(err));
        };
    };

    if (sync) {
        var state = accepted;
        while (!state.status.terminal()) {
            state = runner.wait(state.id, state.revision) orelse return fail(allocator, request, .not_found, "UnknownJob");
        }
        if (state.status == .failed) return fail(allocator, request, .internal_server_error, state.failure orelse "JobFailed");
        return result(runner, request, state);
    }
    const urls = JobUrls.init(accepted.id);
    return json(allocator, request, .accepted, .{
        .job_id = urls.id(),
        .status = accepted.status,
        .status_url = urls.status(),
        .events_url = urls.events(),
        .result_url = urls.result(),
    });
}

const JobUrls = struct {
    const path_len = job_prefix.len + 20;
    result_buf: [path_len + "/result".len]u8 = undefined,
    events_buf: [path_len + "/events".len]u8 = undefined,
    status_len: usize,

    fn init(id_value: u64) JobUrls {
        var urls: JobUrls = undefined;
        urls.status_len = (std.fmt.bufPrint(&urls.result_buf, job_prefix ++ "{d}", .{id_value}) catch unreachable).len;
        @memcpy(urls.events_buf[0..urls.status_len], urls.result_buf[0..urls.status_len]);
        @memcpy(urls.result_buf[urls.status_len..][0.."/result".len], "/result");
        @memcpy(urls.events_buf[urls.status_len..][0.."/events".len], "/events");
        return urls;
    }

    fn id(self: *const JobUrls) []const u8 {
        return self.result_buf[job_prefix.len..self.status_len];
    }

    fn status(self: *const JobUrls) []const u8 {
        return self.result_buf[0..self.status_len];
    }

    fn result(self: *const JobUrls) []const u8 {
        return self.result_buf[0 .. self.status_len + "/result".len];
    }

    fn events(self: *const JobUrls) []const u8 {
        return self.events_buf[0 .. self.status_len + "/events".len];
    }
};

const JobView = struct {
    job_id: []const u8,
    model: []const u8,
    status: jobs.Status,
    stage: []const u8,
    completed_units: u64,
    total_units: u64,
    seed: u64,
    timings: api.Timings,
    stage_timings: []const jobs.StageTiming,
    @"error": ?[]const u8,
    result_url: ?[]const u8,

    fn init(state: *const jobs.Snapshot, urls: *const JobUrls) JobView {
        return .{
            .job_id = urls.id(),
            .model = state.model,
            .status = state.status,
            .stage = state.stage,
            .completed_units = state.completed_units,
            .total_units = state.total_units,
            .seed = state.seed,
            .timings = state.timings,
            .stage_timings = state.stage_timings[0..state.stages],
            .@"error" = state.failure,
            .result_url = if (state.has_result or !state.status.terminal()) urls.result() else null,
        };
    }
};

fn jobJson(allocator: Allocator, request: *Request, state: jobs.Snapshot) !void {
    const urls = JobUrls.init(state.id);
    return json(allocator, request, .ok, JobView.init(&state, &urls));
}

fn events(runner: *JobRunner, request: *Request, initial: jobs.Snapshot) !void {
    var buffer: [4096]u8 = undefined;
    var body = try request.respondStreaming(&buffer, .{ .respond_options = .{
        .keep_alive = false,
        .extra_headers = &.{ .{ .name = "Content-Type", .value = "text/event-stream" }, .{ .name = "Cache-Control", .value = "no-cache" } },
    } });
    const urls = JobUrls.init(initial.id);
    var state = initial;
    while (true) {
        const terminal = state.status.terminal();
        try body.writer.print("event: {s}\ndata: ", .{if (terminal) @tagName(state.status) else "progress"});
        try std.json.Stringify.value(JobView.init(&state, &urls), .{}, &body.writer);
        try body.writer.writeAll("\n\n");
        try body.flush();
        if (terminal) break;
        state = runner.wait(state.id, state.revision) orelse break;
    }
    try body.end();
}

fn result(runner: *JobRunner, request: *Request, state: jobs.Snapshot) !void {
    const lease = runner.result(state.id) catch |err| return fail(
        runner.allocator,
        request,
        if (err == error.NotReady) .conflict else .not_found,
        if (err == error.NotReady) "ResultNotReady" else "ResultNotFound",
    );
    defer runner.releaseResult(lease);
    const a = lease.artifact;
    const t = a.timings;
    const seconds = @as(f64, @floatFromInt(t.frames)) / @as(f64, @floatFromInt(t.sample_rate));
    const urls = JobUrls.init(state.id);
    var buffers: [9][64]u8 = undefined;
    return request.respond(a.wav, .{ .keep_alive = false, .extra_headers = &.{
        .{ .name = "Content-Type", .value = "audio/wav" },
        .{ .name = "X-AudioMax-Job-Id", .value = urls.id() },
        .{ .name = "X-AudioMax-Model", .value = state.model },
        .{ .name = "X-AudioMax-Seed", .value = try std.fmt.bufPrint(&buffers[0], "{d}", .{t.seed}) },
        .{ .name = "X-AudioMax-Seconds", .value = try number(&buffers[1], seconds) },
        .{ .name = "X-AudioMax-Wall-Ms", .value = try number(&buffers[2], t.wall_ms) },
        .{ .name = "X-AudioMax-T5-Ms", .value = try number(&buffers[3], t.t5_ms) },
        .{ .name = "X-AudioMax-Encode-Ms", .value = try number(&buffers[4], t.encode_ms) },
        .{ .name = "X-AudioMax-Sample-Ms", .value = try number(&buffers[5], t.sample_ms) },
        .{ .name = "X-AudioMax-Decode-Ms", .value = try number(&buffers[6], t.decode_ms) },
        .{ .name = "X-AudioMax-Realtime", .value = try number(&buffers[7], t.realtime_x) },
        .{ .name = "X-AudioMax-Prep-Ms", .value = try number(&buffers[8], t.prep_ms) },
    } });
}

fn number(buffer: []u8, value: f64) ![]const u8 {
    return std.fmt.bufPrint(buffer, "{d:.6}", .{value});
}

fn json(allocator: Allocator, request: *Request, status: std.http.Status, value: anytype) !void {
    const body = try std.json.Stringify.valueAlloc(allocator, value, .{});
    defer allocator.free(body);
    // A final response must not emit a pending 100 Continue.
    request.head.expect = null;
    return request.respond(body, .{ .status = status, .keep_alive = false, .extra_headers = &.{.{ .name = "Content-Type", .value = "application/json" }} });
}

fn fail(allocator: Allocator, request: *Request, status: std.http.Status, message: []const u8) !void {
    return json(allocator, request, status, .{ .@"error" = message });
}
