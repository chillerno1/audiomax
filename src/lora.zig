const std = @import("std");
const st = @import("safetensors.zig");
const api = @import("backend.zig");
const Bundle = @import("model_weights.zig").WeightBundle;
const Allocator = std.mem.Allocator;
const eql = std.mem.eql;
const marker = ".parametrizations.weight.0.";
const small = "stable-audio-3-sm-music";
const medium = "stable-audio-3-medium";

pub fn model(f: *const st.File) ?[]const u8 {
    if (f.config.base_model) |s| {
        for ([_][]const u8{ medium, "medium", "sa3-medium" }) |alias| if (eql(u8, alias, s)) return medium;
        for ([_][]const u8{ small, "sm-music", "sa3-sm-music" }) |alias| if (eql(u8, alias, s)) return small;
        return s;
    }
    var it = f.tensors.iterator();
    var inferred: ?[]const u8 = null;
    while (it.next()) |p| {
        const shape = p.value_ptr.shape;
        if (shape.len != 2) continue;
        const key = p.key_ptr.*;
        // Ignore the rank axis. Among supported DiT targets these two
        // feature widths uniquely distinguish the model families.
        const dim = if (std.mem.endsWith(u8, key, marker ++ "lora_A")) shape[1] else if (std.mem.endsWith(u8, key, marker ++ "lora_B")) shape[0] else continue;
        const id: []const u8 = switch (dim) {
            1024 => small,
            1536 => medium,
            else => continue,
        };
        if (inferred) |old| if (!eql(u8, id, old)) return null;
        inferred = id;
    }
    return inferred;
}

fn check(f: *const st.File, id: []const u8) !void {
    if (model(f)) |m| if (!eql(u8, m, id)) return error.IncompatibleLoraBaseModel;
    const t = f.config.adapter_type;
    if (!eql(u8, t, "lora") and !eql(u8, t, "dora-rows") and !eql(u8, t, "dora-cols")) return error.UnsupportedAdapterType;
    if (f.config.rank == 0 or !std.math.isFinite(f.config.alpha.?)) return error.InvalidLora;
}

pub const Info = struct {
    id: []const u8,
    filename: []const u8,
    base_model: ?[]const u8,
    adapter_type: []const u8,
    rank: usize,
    alpha: f32,
    step: ?usize,
    size_bytes: usize,
    tensor_count: usize,
    trigger: ?[]const u8 = null,
};
const Item = struct { path: []const u8, info: Info };
fn scanDir(a: Allocator, io: std.Io, path: []const u8, nested: bool, items: *std.ArrayList(Item)) !void {
    var d = try std.Io.Dir.cwd().openDir(io, path, .{ .iterate = true });
    defer d.close(io);
    var iter = d.iterate();
    while (try iter.next(io)) |e| {
        const kind = if (e.kind == .sym_link) (d.statFile(io, e.name, .{}) catch continue).kind else e.kind;
        const full = try std.fs.path.join(a, &.{ path, e.name });
        if (kind == .directory and !nested) {
            try scanDir(a, io, full, true, items);
            continue;
        }
        if (kind != .file or !std.mem.endsWith(u8, e.name, ".safetensors")) continue;
        var f = st.File.open(a, full) catch continue;
        defer f.deinit();
        if (f.config.rank == 0) continue;
        const name = try a.dupe(u8, e.name);
        try items.append(a, .{ .path = full, .info = .{
            .id = name[0 .. name.len - ".safetensors".len],
            .filename = name,
            .base_model = if (model(&f)) |m| try a.dupe(u8, m) else null,
            .adapter_type = try a.dupe(u8, f.config.adapter_type),
            .rank = f.config.rank,
            .alpha = f.config.alpha.?,
            .step = f.config.step,
            .size_bytes = f.mapping.len,
            .tensor_count = f.tensors.count(),
        } });
    }
}
fn catalog(a: Allocator, io: std.Io, dir: []const u8) ![]Item {
    var items: std.ArrayList(Item) = .empty;
    if (dir.len > 0) scanDir(a, io, dir, false, &items) catch |err| switch (err) {
        error.FileNotFound => {},
        else => return err,
    };
    return items.items;
}
pub fn list(a: Allocator, io: std.Io, dir: []const u8) ![]Info {
    const items = try catalog(a, io, dir);
    const infos = try a.alloc(Info, items.len);
    for (items, infos) |item, *info| info.* = item.info;
    return infos;
}
pub fn resolve(a: Allocator, io: std.Io, dir: []const u8, req: *api.Request, cli: bool) !void {
    if (req.options.loras.len == 0) return;
    const specs = try a.dupe(api.LoraSpec, req.options.loras);
    var entries: ?[]Item = null;
    for (specs) |*spec| {
        const name = spec.name;
        if (name.len == 0 or std.mem.indexOfScalar(u8, name, 0) != null) return error.InvalidLoraName;
        const explicit_file = cli and std.mem.endsWith(u8, name, ".safetensors") and
            (if (std.Io.Dir.cwd().statFile(io, name, .{})) |stat| stat.kind == .file else |_| false);
        if (!explicit_file) {
            if (std.mem.indexOf(u8, name, "..") != null or std.mem.indexOfAny(u8, name, "/\\") != null) return error.InvalidLoraName;
            if (entries == null) entries = try catalog(a, io, dir);
            var found: ?[]const u8 = null;
            for (entries.?) |e| if (eql(u8, name, e.info.id) or eql(u8, name, e.info.filename)) {
                if (found != null) return error.AmbiguousLora;
                found = e.path;
            };
            spec.name = found orelse return error.UnknownLora;
        }
        if (!std.mem.endsWith(u8, spec.name, ".safetensors")) return error.InvalidLora;
        var f = try st.File.open(a, spec.name);
        defer f.deinit();
        try check(&f, req.model);
    }
    req.options.loras = specs;
}

const Part = struct { a: st.Tensor, b: st.Tensor, mag: ?st.Tensor, cols: bool, scale: f32, strength: f32 };
fn target(a: Allocator, layer: []const u8) ![]const u8 {
    if (eql(u8, layer, "conditioners.seconds_total.embedder.embedding.1")) return "cond.seconds_total_weight";
    var s = if (std.mem.startsWith(u8, layer, "model.")) layer[6..] else layer;
    inline for (.{ "0", "2" }) |n| s = try std.mem.replaceOwned(u8, a, s, ".to_local_embed." ++ n, ".to_local_embed.seq." ++ n);
    return std.fmt.allocPrint(a, "{s}.weight", .{s});
}
const Patch = struct { dst: []u8, base: []const u8 };
pub const State = struct {
    fingerprint: ?u64 = null,
    patches: std.ArrayList(Patch) = .empty,
    pub fn clear(self: *State, a: Allocator) void {
        for (self.patches.items) |p| @memcpy(p.dst, p.base);
        self.patches.deinit(a);
        self.* = .{};
    }
    // Called on the GPU owner thread between jobs. All cached slices borrow the
    // resident bundle. Build groups before restoring or modifying any weights.
    pub fn apply(self: *State, alloc: Allocator, bundle: *Bundle, id: []const u8, specs: []const api.LoraSpec) !void {
        if (specs.len == 0) {
            self.clear(alloc);
            return;
        }
        if (specs.len > 4) return error.TooManyLoras;
        var arena: std.heap.ArenaAllocator = .init(alloc);
        defer arena.deinit();
        const a = arena.allocator();
        var files: [4]st.File = undefined;
        var count: usize = 0;
        defer for (files[0..count]) |*f| f.deinit();
        var hash = std.hash.Wyhash.init(0);
        for (specs, 0..) |s, i| {
            files[i] = try st.File.open(alloc, s.name);
            count += 1;
            const f = &files[i];
            try check(f, id);
            hash.update(std.mem.asBytes(&s.strength));
            const digest = std.hash.Wyhash.hash(0, f.mapping);
            hash.update(std.mem.asBytes(&digest));
        }
        const fp = hash.final();
        if (self.fingerprint == fp) return;
        var groups: std.StringHashMapUnmanaged(std.ArrayList(Part)) = .empty;
        for (files[0..count], specs) |*f, s| {
            var it = f.tensors.iterator();
            var matched = false;
            while (it.next()) |pair| {
                const key = pair.key_ptr.*;
                const idx = std.mem.indexOf(u8, key, marker) orelse continue;
                const prefix = key[0 .. idx + marker.len];
                const name = try target(a, key[0..idx]);
                const entry = bundle.archive.getEntry(name) orelse continue;
                const field = key[prefix.len..];
                if (!eql(u8, field, "lora_A")) {
                    if (!f.tensors.contains(try std.mem.concat(a, u8, &.{ prefix, "lora_A" }))) return error.InvalidLora;
                    continue;
                }
                const A = pair.value_ptr.*;
                const B = f.tensors.get(try std.mem.concat(a, u8, &.{ prefix, "lora_B" })) orelse return error.InvalidLora;
                if (entry.dtype != .f16 and entry.dtype != .f32 or !(entry.ndim == 2 or entry.ndim == 3 and entry.shape[1] == 1)) return error.InvalidLoraTarget;
                const rows = entry.shape[0];
                const cols = entry.shape[entry.ndim - 1];
                if (A.shape.len != 2 or B.shape.len != 2 or A.shape[1] != cols or B.shape[0] != rows or A.shape[0] != B.shape[1] or A.shape[0] != f.config.rank) return error.IncompatibleLoraBaseModel;
                const columns = eql(u8, f.config.adapter_type, "dora-cols");
                var mag: ?st.Tensor = null;
                if (!eql(u8, f.config.adapter_type, "lora")) {
                    mag = f.tensors.get(try std.mem.concat(a, u8, &.{ prefix, "magnitude" })) orelse return error.InvalidLora;
                    var elements: usize = 1;
                    for (mag.?.shape) |d| elements = try std.math.mul(usize, elements, d);
                    if (elements != if (columns) cols else rows) return error.InvalidLora;
                }
                const p = try groups.getOrPut(a, name);
                if (!p.found_existing) p.value_ptr.* = .empty;
                try p.value_ptr.append(a, .{ .a = A, .b = B, .mag = mag, .cols = columns, .strength = s.strength, .scale = f.config.alpha.? / @as(f32, @floatFromInt(f.config.rank)) });
                matched = true;
            }
            if (!matched) return error.InvalidLoraTarget;
        }
        self.clear(alloc);
        errdefer self.clear(alloc);
        var it = groups.iterator();
        while (it.next()) |group| {
            const name = group.key_ptr.*;
            const e = bundle.archive.getEntry(name).?;
            const view = bundle.arena.get(name).?;
            const dst = bundle.arena.buffer.bytes()[view.offset..][0..view.byte_len];
            try self.patches.append(alloc, .{ .dst = dst, .base = e.bytes });
            const base: st.Tensor = .{ .bytes = e.bytes, .dtype = if (e.dtype == .f16) .F16 else .F32, .shape = e.dimensions() };
            try merge(alloc, base, dst, group.value_ptr.items);
        }
        self.fingerprint = fp;
    }
};

// All adapters contribute deltas against the same pristine NPZ tensor. Only
// the final sum is cast to the destination precision.
fn merge(a: Allocator, base: st.Tensor, dst: []u8, parts: []const Part) !void {
    const rows = base.shape[0];
    const cols = base.shape[base.shape.len - 1];
    const delta = try a.alloc(f32, rows * cols);
    defer a.free(delta);
    @memset(delta, 0);
    const v = try a.alloc(f32, delta.len);
    defer a.free(v);
    for (parts) |p| {
        if (p.strength == 0) continue;
        const norms = try a.alloc(f32, if (p.cols) cols else rows);
        defer a.free(norms);
        @memset(norms, 0);
        const A = try a.alloc(f32, p.a.shape[0] * cols);
        defer a.free(A);
        for (A, 0..) |*x, i| x.* = p.a.value(i);
        @memset(v, 0);
        for (0..rows) |r| {
            const row = v[r * cols ..][0..cols];
            for (0..p.a.shape[0]) |k| {
                const b = p.b.value(r * p.a.shape[0] + k);
                for (row, A[k * cols ..][0..cols]) |*x, y| x.* += b * y;
            }
            for (row, 0..) |*x, c| {
                x.* = base.value(r * cols + c) + p.scale * x.*;
                if (p.mag != null) norms[if (p.cols) c else r] += x.* * x.*;
            }
        }
        if (p.mag != null) for (norms) |*n| {
            n.* = @sqrt(n.*) + 1e-12;
        };
        for (v, 0..) |x, i| {
            const j = if (p.cols) i % cols else i / cols;
            const full = if (p.mag) |mag| x / norms[j] * mag.value(j) else x;
            delta[i] += p.strength * (full - base.value(i));
        }
    }
    for (delta, 0..) |d, i| {
        if (d == 0) continue;
        const value = base.value(i) + d;
        if (!std.math.isFinite(value)) return error.InvalidLora;
        if (base.dtype == .F16) {
            const h: f16 = @floatCast(value);
            if (!std.math.isFinite(h)) return error.InvalidLora;
            std.mem.writeInt(u16, dst[2 * i ..][0..2], @bitCast(h), .little);
        } else std.mem.writeInt(u32, dst[4 * i ..][0..4], @bitCast(value), .little);
    }
}
