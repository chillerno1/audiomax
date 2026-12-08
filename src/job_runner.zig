//! One Metal owner, FIFO pending jobs, and bounded completed result retention.
const std = @import("std");
const api = @import("backend.zig");
const registry_mod = @import("registry.zig");
const MetalCtx = @import("metal.zig").MetalCtx;

pub const Status = enum {
    queued,
    running,
    cancelling,
    completed,
    failed,
    cancelled,

    pub fn terminal(self: Status) bool {
        return switch (self) {
            .completed, .failed, .cancelled => true,
            else => false,
        };
    }
};

pub const StageTiming = struct {
    stage: []const u8,
    wall_ms: f64,
};

pub const Snapshot = struct {
    id: u64,
    model: []const u8,
    status: Status = .queued,
    stage: []const u8 = "queued",
    completed_units: u64 = 0,
    total_units: u64,
    seed: u64,
    timings: api.Timings = .{},
    stage_timings: [16]StageTiming = undefined,
    stages: usize = 0,
    failure: ?[]const u8 = null,
    revision: u64 = 1,
    has_result: bool = false,
};

const Input = struct {
    arena: std.heap.ArenaAllocator,
    request: api.Request,
    estimate: api.ResourceEstimate,
    model_index: usize,
    bytes: usize,
};

const Record = struct {
    state: Snapshot,
    input: ?Input,
    result: ?*Result = null,
    touched: u64 = 0,
};

pub const Result = struct {
    artifact: api.Artifact,
    refs: usize = 1,
};

pub const ServiceStatus = struct {
    ready: bool = false,
    device_name: [128]u8 = undefined,
    device_name_len: usize = 0,
    recommended_working_set: u64 = 0,
    memory_budget: u64 = 0,
    memory_bytes: u64 = 0,
    active_job: ?u64 = null,
    queue_depth: usize = 0,
    resident_models: [registry_mod.max_models]registry_mod.ModelRegistry.Residency = undefined,
    resident_count: usize = 0,
};

pub const max_jobs = 128;
pub const JobRunner = struct {
    pub const Config = struct {
        memory_cap: ?u64 = null,
        artifact_count: usize = 32,
        artifact_bytes: usize = 512 << 20,
        pending_bytes: usize = 256 << 20,
    };

    allocator: std.mem.Allocator,
    io: std.Io,
    registry: *registry_mod.ModelRegistry,
    metallib: [:0]const u8,
    config: Config = .{},
    thread: ?std.Thread = null,
    mutex: std.Io.Mutex = .init,
    changed: std.Io.Condition = .init,
    service: ServiceStatus = .{},
    init_error: ?anyerror = null,
    stopping: bool = false,
    next_id: u64 = 1,
    clock: u64 = 0,
    pending_bytes: usize = 0,
    cached_bytes: usize = 0,
    cached_count: usize = 0,
    records: [max_jobs]?Record = @splat(null),

    pub fn start(self: *JobRunner) !void {
        self.thread = try std.Thread.spawn(.{}, worker, .{self});
        self.lock();
        defer self.unlock();
        while (!self.service.ready and self.init_error == null) self.waitChanged();
        if (self.init_error) |err| {
            self.thread.?.join();
            self.thread = null;
            return err;
        }
    }

    pub fn deinit(self: *JobRunner) void {
        self.lock();
        self.stopping = true;
        self.notify();
        self.unlock();
        if (self.thread) |thread| thread.join();
        for (&self.records) |*slot| if (slot.*) |*record| {
            if (record.input) |*input| input.arena.deinit();
            self.dropResult(record);
        };
    }

    pub fn describeModels(self: *const JobRunner, out: *[registry_mod.max_models]api.ModelDescriptor) []const api.ModelDescriptor {
        const models = self.registry.storage[0..self.registry.count];
        for (models, 0..) |*entry, i| out[i] = entry.backend.describe();
        return out[0..models.len];
    }

    pub fn status(self: *JobRunner) ServiceStatus {
        self.lock();
        defer self.unlock();
        return self.service;
    }

    pub fn submit(self: *JobRunner, request: api.Request) !Snapshot {
        const index = self.registry.find(request.model) orelse return error.UnknownModel;
        const backend = self.registry.storage[index].backend;
        const model = backend.describe();
        const estimate = try backend.estimate(request);
        if (!model.available) return error.ModelUnavailable;
        var resolution: std.heap.ArenaAllocator = .init(self.allocator);
        defer resolution.deinit();
        var resolved = request;
        try @import("lora.zig").resolve(resolution.allocator(), self.io, self.registry.loras_dir, &resolved, false);
        const o = resolved.options;
        var bytes = request.prompt.len + length(o.lyrics) + length(o.negative_prompt) +
            length(o.init_audio) + length(o.inpaint_audio);
        for (o.loras) |spec| bytes += spec.name.len;
        self.lock();
        defer self.unlock();
        if (self.stopping or !self.service.ready) return error.RunnerUnavailable;
        if (estimate.weight_bytes +| estimate.scratch_bytes > self.service.memory_budget) return error.MemoryBudgetExceeded;
        if (bytes > self.config.pending_bytes - self.pending_bytes) return error.QueueFull;
        const slot = self.freeSlot() orelse return error.QueueFull;
        var arena: std.heap.ArenaAllocator = .init(self.allocator);
        errdefer arena.deinit();
        var copy = try resolved.clone(arena.allocator());
        copy.model = model.id;
        var seed: u64 = undefined;
        if (request.seed) |value| seed = value else self.io.random(std.mem.asBytes(&seed));
        copy.seed = seed;
        const snapshot: Snapshot = .{
            .id = self.next_id,
            .model = model.id,
            .total_units = estimate.estimated_units,
            .seed = seed,
            .timings = .{ .seed = seed },
        };
        self.next_id += 1;
        if (slot.*) |*record| self.dropResult(record);
        slot.* = .{ .state = snapshot, .input = .{
            .arena = arena,
            .request = copy,
            .estimate = estimate,
            .model_index = index,
            .bytes = bytes,
        } };
        self.pending_bytes += bytes;
        self.service.queue_depth += 1;
        self.notify();
        return snapshot;
    }

    pub fn get(self: *JobRunner, id: u64) ?Snapshot {
        self.lock();
        defer self.unlock();
        const record = self.lookup(id) orelse return null;
        return record.state;
    }

    /// Waits for a revision newer than the one already sent to the caller.
    pub fn wait(self: *JobRunner, id: u64, after: u64) ?Snapshot {
        self.lock();
        defer self.unlock();
        while (true) {
            const record = self.lookup(id) orelse return null;
            if (record.state.status.terminal() or record.state.revision > after) return record.state;
            if (self.stopping) return null;
            self.waitChanged();
        }
    }

    pub fn cancel(self: *JobRunner, id: u64) ?Snapshot {
        self.lock();
        defer self.unlock();
        const record = self.lookup(id) orelse return null;
        switch (record.state.status) {
            .queued => {
                self.service.queue_depth -= 1;
                self.releaseInput(record);
                record.state.status = .cancelled;
                record.state.stage = "cancelled";
                self.publish(record);
            },
            .running => {
                record.state.status = .cancelling;
                self.publish(record);
            },
            else => {},
        }
        return record.state;
    }

    /// Borrow a result across a network write without holding the runner lock.
    pub fn result(self: *JobRunner, id: u64) error{ NotReady, NotFound }!*Result {
        self.lock();
        defer self.unlock();
        const record = self.lookup(id) orelse return error.NotFound;
        if (!record.state.status.terminal()) return error.NotReady;
        const artifact = record.result orelse return error.NotFound;
        artifact.refs += 1;
        self.touch(record);
        return artifact;
    }

    pub fn releaseResult(self: *JobRunner, artifact: *Result) void {
        self.lock();
        defer self.unlock();
        self.releaseRef(artifact);
    }

    fn lock(self: *JobRunner) void {
        self.mutex.lockUncancelable(self.io);
    }

    fn unlock(self: *JobRunner) void {
        self.mutex.unlock(self.io);
    }

    fn notify(self: *JobRunner) void {
        self.changed.broadcast(self.io);
    }

    fn waitChanged(self: *JobRunner) void {
        self.changed.waitUncancelable(self.io, &self.mutex);
    }

    fn touch(self: *JobRunner, record: *Record) void {
        self.clock += 1;
        record.touched = self.clock;
    }

    fn publish(self: *JobRunner, record: *Record) void {
        record.state.revision += 1;
        self.notify();
    }

    fn lookup(self: *JobRunner, id: u64) ?*Record {
        for (&self.records) |*slot| if (slot.*) |*record| {
            if (record.state.id == id) return record;
        };
        return null;
    }

    fn freeSlot(self: *JobRunner) ?*?Record {
        var oldest: ?*?Record = null;
        for (&self.records) |*slot| {
            const record = slot.* orelse return slot;
            if (!record.state.status.terminal()) continue;
            if (oldest == null or record.touched < oldest.?.*.?.touched) oldest = slot;
        }
        return oldest;
    }

    fn nextQueued(self: *JobRunner) ?*Record {
        var next: ?*Record = null;
        for (&self.records) |*slot| if (slot.*) |*record| {
            if (record.state.status == .queued and (next == null or record.state.id < next.?.state.id)) next = record;
        };
        return next;
    }

    fn releaseInput(self: *JobRunner, record: *Record) void {
        const input = &record.input.?;
        self.pending_bytes -= input.bytes;
        input.arena.deinit();
        record.input = null;
    }

    fn releaseRef(self: *JobRunner, result_ref: *Result) void {
        result_ref.refs -= 1;
        if (result_ref.refs == 0) {
            self.allocator.free(result_ref.artifact.wav);
            self.allocator.destroy(result_ref);
        }
    }

    fn dropResult(self: *JobRunner, record: *Record) void {
        if (record.result) |artifact| {
            self.cached_bytes -= artifact.artifact.wav.len;
            self.cached_count -= 1;
            self.releaseRef(artifact);
            record.result = null;
            record.state.has_result = false;
        }
    }

    fn cacheResult(self: *JobRunner, record: *Record, artifact: api.Artifact) !void {
        if (self.config.artifact_count == 0 or artifact.wav.len > self.config.artifact_bytes) return error.ArtifactTooLarge;
        const owned = try self.allocator.create(Result);
        while (self.cached_count >= self.config.artifact_count or
            artifact.wav.len > self.config.artifact_bytes - self.cached_bytes)
        {
            var oldest: ?*Record = null;
            for (&self.records) |*slot| if (slot.*) |*candidate| {
                if (candidate.result != null and (oldest == null or candidate.touched < oldest.?.touched)) oldest = candidate;
            };
            self.dropResult(oldest.?);
        }
        owned.* = .{ .artifact = artifact };
        record.result = owned;
        record.state.has_result = true;
        self.cached_count += 1;
        self.cached_bytes += artifact.wav.len;
    }

    fn accumulateStage(record: *Record, stage: []const u8, elapsed: f64) void {
        const state = &record.state;
        for (state.stage_timings[0..state.stages]) |*entry| {
            if (std.mem.eql(u8, entry.stage, stage)) {
                entry.wall_ms += elapsed;
                return;
            }
        }
        if (state.stages == state.stage_timings.len) return;
        state.stage_timings[state.stages] = .{ .stage = stage, .wall_ms = elapsed };
        state.stages += 1;
    }

    fn updateResidency(self: *JobRunner) void {
        self.service.resident_count = self.registry.residency(&self.service.resident_models);
        self.service.memory_bytes = self.registry.bytes();
    }

    fn worker(self: *JobRunner) void {
        const metal = MetalCtx.init(self.metallib) catch |err| {
            self.lock();
            self.init_error = err;
            self.notify();
            self.unlock();
            return;
        };
        defer metal.deinit();
        defer self.registry.unloadAll();
        const ctx: api.Context = .{ .metal = metal, .allocator = self.allocator, .io = self.io };

        self.lock();
        defer self.unlock();
        const name = metal.deviceName();
        const len = @min(name.len, self.service.device_name.len);
        @memcpy(self.service.device_name[0..len], name[0..len]);
        self.service.device_name_len = len;
        self.service.recommended_working_set = metal.workingSetSize();
        self.registry.configureBudget(self.service.recommended_working_set, self.config.memory_cap);
        self.service.memory_budget = self.registry.budget;
        self.service.ready = true;
        self.notify();

        while (!self.stopping) {
            const record = self.nextQueued() orelse {
                self.waitChanged();
                continue;
            };
            self.service.queue_depth -= 1;
            self.service.active_job = record.state.id;
            record.state.status = .running;
            record.state.stage = "load";
            self.publish(record);
            self.unlock();
            const artifact = self.execute(ctx, record);
            self.lock();
            self.updateResidency();
            self.service.active_job = null;
            self.releaseInput(record);
            self.finish(record, artifact);
        }
        self.service.ready = false;
    }

    fn execute(self: *JobRunner, ctx: api.Context, record: *Record) !?api.Artifact {
        errdefer {
            ctx.metal.discard();
            _ = ctx.metal.waitAsync() catch {};
        }
        const input = record.input.?;
        const loading: std.Io.Clock.Timestamp = .now(ctx.io, .awake);
        const backend = try self.registry.acquire(input.model_index, ctx, input.estimate);
        defer self.registry.release(input.model_index);

        self.lock();
        self.updateResidency();
        accumulateStage(record, "load", api.elapsedMs(loading, ctx.io));
        const cancelled = self.stopping or record.state.status == .cancelling;
        self.unlock();
        if (cancelled) return null;

        const job = try backend.startJob(ctx, input.request);
        defer job.deinit();
        while (true) {
            self.lock();
            const stop = self.stopping or record.state.status == .cancelling;
            self.unlock();
            if (stop) {
                job.cancel();
                return null;
            }
            const tick_start: std.Io.Clock.Timestamp = .now(ctx.io, .awake);
            // Recover Metal before job.deinit can release its buffers.
            const step = job.advance(ctx) catch |err| {
                ctx.metal.discard();
                _ = ctx.metal.waitAsync() catch {};
                return err;
            };
            const elapsed = api.elapsedMs(tick_start, ctx.io);
            switch (step) {
                .working => |progress| {
                    self.lock();
                    self.updateResidency();
                    accumulateStage(record, progress.stage, elapsed);
                    record.state.stage = progress.stage;
                    record.state.completed_units = progress.completed_units;
                    record.state.total_units = progress.total_units;
                    record.state.timings = progress.timings;
                    self.publish(record);
                    self.unlock();
                },
                .completed => |artifact| {
                    if (artifact.final_stage) |stage| {
                        self.lock();
                        accumulateStage(record, stage, elapsed);
                        self.unlock();
                    }
                    return artifact;
                },
                .cancelled => return null,
            }
        }
    }

    fn finish(self: *JobRunner, record: *Record, outcome: anyerror!?api.Artifact) void {
        const cancelling = self.stopping or record.state.status == .cancelling;
        record.state.status = .cancelled;
        if (outcome) |maybe_artifact| {
            if (maybe_artifact) |artifact| {
                if (cancelling) {
                    self.allocator.free(artifact.wav);
                } else {
                    record.state.timings = artifact.timings;
                    if (self.cacheResult(record, artifact)) |_| {
                        record.state.status = .completed;
                        record.state.completed_units = artifact.completed_units orelse record.state.total_units;
                        if (artifact.completed_units) |units| record.state.total_units = units;
                    } else |err| {
                        self.allocator.free(artifact.wav);
                        record.state.status = .failed;
                        record.state.failure = @errorName(err);
                    }
                }
            }
        } else |err| {
            if (!cancelling) {
                record.state.status = .failed;
                record.state.failure = @errorName(err);
            }
        }
        record.state.stage = @tagName(record.state.status);
        self.touch(record);
        self.publish(record);
    }
};

fn length(bytes: ?[]const u8) usize {
    return if (bytes) |data| data.len else 0;
}
