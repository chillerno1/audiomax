//! The registry and its residency accounting are driven by the GPU owner.
const std = @import("std");
const api = @import("backend.zig");
const sa3 = @import("sa3_backend.zig");
const sa3_small = @import("sa3_small_backend.zig");
const yue2 = @import("yue2_backend.zig");
const Precision = @import("same_l.zig").Precision;

pub const max_models = 16;

pub const ModelRegistry = struct {
    const Entry = struct {
        backend: api.AudioBackend,
        pins: usize = 0,
        last_use: u64 = 0,
    };

    pub const Residency = struct {
        id: []const u8,
        bytes: u64,
        pins: usize,
    };

    loras_dir: []const u8 = "",
    storage: [max_models]Entry = undefined,
    count: usize = 0,
    budget: u64 = 0,
    clock: u64 = 0,

    pub fn add(self: *ModelRegistry, backend: api.AudioBackend) !void {
        if (self.find(backend.describe().id) != null) return error.DuplicateModel;
        if (self.count == max_models) return error.TooManyModels;
        self.storage[self.count] = .{ .backend = backend };
        self.count += 1;
    }

    pub fn find(self: *const ModelRegistry, id: []const u8) ?usize {
        for (self.storage[0..self.count], 0..) |*entry, i| {
            if (std.mem.eql(u8, entry.backend.describe().id, id)) return i;
        }
        return null;
    }

    pub fn configureBudget(self: *ModelRegistry, recommended: u64, cap: ?u64) void {
        self.budget = if (cap) |limit| @min(limit, recommended) else recommended;
    }

    pub fn bytes(self: *const ModelRegistry) u64 {
        var total: u64 = 0;
        for (self.storage[0..self.count]) |entry| total +|= entry.backend.residentBytes();
        return total;
    }

    pub fn residency(self: *const ModelRegistry, out: *[max_models]Residency) usize {
        var count: usize = 0;
        for (self.storage[0..self.count]) |entry| {
            if (!entry.backend.isLoaded()) continue;
            out[count] = .{ .id = entry.backend.describe().id, .bytes = entry.backend.residentBytes(), .pins = entry.pins };
            count += 1;
        }
        return count;
    }

    pub fn acquire(self: *ModelRegistry, index: usize, ctx: api.Context, estimate: api.ResourceEstimate) !api.AudioBackend {
        const target = &self.storage[0..self.count][index];
        if (!target.backend.describe().available) return error.ModelUnavailable;
        if (estimate.weight_bytes +| estimate.scratch_bytes > self.budget) return error.MemoryBudgetExceeded;
        if (estimate.cached_peak_bytes != null and target.pins != 0) return error.ModelBusy;
        var cached = false;
        while (true) {
            // Only retain optional weights if the whole request fits alongside
            // the other residents. Evict for the minimum working set only.
            if (estimate.cached_peak_bytes) |peak| {
                const other_bytes = self.bytes() - target.backend.residentBytes();
                cached = other_bytes +| peak <= self.budget;
                target.backend.vtable.setCacheEnabled.?(target.backend.ptr, cached);
                if (cached) break;
            }
            const extra = if (target.backend.isLoaded()) estimate.scratch_bytes else estimate.weight_bytes +| estimate.scratch_bytes;
            if (self.bytes() +| extra <= self.budget) break;
            if (!self.evict(index) and !self.evict(null)) return error.MemoryBudgetExceeded;
        }
        const was_loaded = target.backend.isLoaded();
        if (!was_loaded) {
            try target.backend.load(ctx);
            errdefer target.backend.unload();
            if (!cached and self.bytes() +| estimate.scratch_bytes > self.budget) return error.MemoryBudgetExceeded;
        }
        self.clock += 1;
        target.last_use = self.clock;
        target.pins += 1;
        return target.backend;
    }

    pub fn release(self: *ModelRegistry, index: usize) void {
        self.storage[0..self.count][index].pins -= 1;
        while (self.bytes() > self.budget and self.evict(null)) {}
    }

    fn evict(self: *ModelRegistry, except: ?usize) bool {
        var oldest: ?*Entry = null;
        for (self.storage[0..self.count], 0..) |*entry, index| {
            if (index == except or entry.pins > 0 or !entry.backend.isLoaded()) continue;
            if (oldest == null or entry.last_use < oldest.?.last_use) oldest = entry;
        }
        const entry = oldest orelse return false;
        entry.backend.unload();
        return true;
    }

    pub fn unloadAll(self: *ModelRegistry) void {
        for (self.storage[0..self.count]) |entry| if (entry.backend.isLoaded()) entry.backend.unload();
    }
};

pub const DiscoveryConfig = struct {
    models_dir: []const u8 = "",
    yue2_quant: yue2.Quant = .auto,
    yue2_dir: []const u8 = "",
    precision: Precision = .fp32,
};

/// Storage for compiled-in model factories. Keep at a stable address while
/// the registry is in use, including while HTTP clients read descriptors.
pub const Bundles = struct {
    storage: struct { sa3.Backend, sa3_small.Backend, yue2.Backend } = undefined,

    pub fn discover(self: *Bundles, registry: *ModelRegistry, allocator: std.mem.Allocator, io: std.Io, config: DiscoveryConfig) !void {
        self.storage = .{
            try sa3.Backend.discover(allocator, io, config.models_dir, config.precision),
            try sa3_small.Backend.discover(allocator, io, config.models_dir, config.precision),
            try yue2.Backend.discoverQuant(allocator, io, config.models_dir, config.yue2_dir, config.precision, config.yue2_quant),
        };
        inline for (&self.storage) |*model| try registry.add(model.backend());
    }
};
