const std = @import("std");

const ContextHandle = opaque {};
const BufferHandle = opaque {};
pub const KernelId = enum(c_int) { _ };
pub const Grid = [3]u32;

pub const MetalBuf = struct {
    handle: *BufferHandle,

    pub fn deinit(self: MetalBuf) void {
        am_metal_buf_free(self.handle);
    }

    pub fn bytes(self: MetalBuf) []align(64) u8 {
        const ptr: [*]align(64) u8 = @ptrCast(@alignCast(am_metal_buf_ptr(self.handle)));
        return ptr[0..self.len()];
    }

    pub fn len(self: MetalBuf) usize {
        return am_metal_buf_len(self.handle);
    }

    pub fn asSlice(self: MetalBuf, comptime T: type) []T {
        return std.mem.bytesAsSlice(T, self.bytes());
    }
};

/// Borrows the buffer owner, which must stay at a stable address and live
/// through GPU completion. Offsets and lengths are measured in bytes.
pub const BufferSlice = struct {
    buf: *MetalBuf,
    offset: usize = 0,
    byte_len: usize,

    pub fn whole(buf: *MetalBuf) BufferSlice {
        return .{ .buf = buf, .byte_len = buf.len() };
    }

    pub fn subslice(self: BufferSlice, offset: usize, byte_len: usize) error{BufferSliceOutOfBounds}!BufferSlice {
        if (!self.inBounds() or offset > self.byte_len or byte_len > self.byte_len - offset)
            return error.BufferSliceOutOfBounds;
        return .{ .buf = self.buf, .offset = self.offset + offset, .byte_len = byte_len };
    }

    pub fn inBounds(self: BufferSlice) bool {
        const size = self.buf.len();
        return self.offset <= size and self.byte_len <= size - self.offset;
    }

    pub fn ptr(self: BufferSlice) [*]u8 {
        return self.buf.bytes()[self.offset..][0..self.byte_len].ptr;
    }

    pub fn setOn(self: BufferSlice, ctx: MetalCtx, index: u32) void {
        ctx.setBuf(self.buf, self.offset, index);
    }
};

/// Model stages only encode into the caller-owned active command buffer. The
/// runner or test harness calls begin, commits and waits, and should install
/// errdefer ctx.discard() after begin to recover from encoding errors.
/// Insert a barrier between dependent dispatches in concurrent mode.
pub const MetalCtx = struct {
    handle: *ContextHandle,

    pub fn init(path: [:0]const u8) !MetalCtx {
        return .{ .handle = am_metal_init(path) orelse return error.MetalInitFailed };
    }

    pub fn deinit(self: MetalCtx) void {
        am_metal_free(self.handle);
    }

    pub fn deviceName(self: MetalCtx) []const u8 {
        return std.mem.span(am_metal_device_name(self.handle));
    }

    pub fn workingSetSize(self: MetalCtx) u64 {
        return am_metal_working_set_size(self.handle);
    }

    pub fn getKernel(self: MetalCtx, name: [:0]const u8) !KernelId {
        const id = am_metal_get_kernel(self.handle, name);
        if (id < 0) return error.MetalPipelineFailed;
        return @fromBackingInt(@intCast(id));
    }

    pub fn allocShared(self: MetalCtx, len: usize) !MetalBuf {
        return .{ .handle = am_metal_alloc_shared(self.handle, len) orelse return error.MetalAllocationFailed };
    }

    /// The caller owns the page-aligned memory and keeps it live through buffer release and GPU completion.
    pub fn wrapNoCopy(self: MetalCtx, memory: []u8) !MetalBuf {
        return .{ .handle = am_metal_wrap_nocopy(self.handle, memory.ptr, memory.len) orelse
            return error.MetalWrapFailed };
    }

    pub fn begin(self: MetalCtx, concurrent: bool) !void {
        if (!am_metal_begin(self.handle, concurrent)) return error.MetalBeginFailed;
    }

    /// Abandon recording without submitting. Safe after a failed encode or commit.
    pub fn discard(self: MetalCtx) void {
        am_metal_discard(self.handle);
    }

    pub fn barrier(self: MetalCtx) void {
        am_metal_barrier(self.handle);
    }

    pub fn setBuf(self: MetalCtx, buf: ?*const MetalBuf, offset: usize, slot: u32) void {
        am_metal_set_buf(self.handle, if (buf) |b| b.handle else null, offset, slot);
    }

    pub fn setBytes(self: MetalCtx, data: []const u8, slot: u32) void {
        std.debug.assert(data.len > 0 and data.len <= 4096);
        am_metal_set_bytes(self.handle, data.ptr, data.len, slot);
    }

    pub fn dispatchThreadgroups(self: MetalCtx, kernel: KernelId, groups: Grid, threads: Grid) void {
        am_metal_dispatch_threadgroups(self.handle, @backingInt(kernel), groups[0], groups[1], groups[2], threads[0], threads[1], threads[2]);
    }

    pub fn commitWait(self: MetalCtx) !f64 {
        const ms = am_metal_commit_wait(self.handle);
        return if (ms < 0) error.MetalCommandFailed else ms;
    }

    pub fn commitAsync(self: MetalCtx) !void {
        if (!am_metal_commit_async(self.handle)) return error.MetalSubmitFailed;
    }

    pub fn waitAsync(self: MetalCtx) !f64 {
        const ms = am_metal_wait_async(self.handle);
        return if (ms < 0) error.MetalCommandFailed else ms;
    }
};

extern "c" fn am_metal_init([*:0]const u8) ?*ContextHandle;
extern "c" fn am_metal_free(*ContextHandle) void;
extern "c" fn am_metal_device_name(*ContextHandle) [*:0]const u8;
extern "c" fn am_metal_working_set_size(*ContextHandle) u64;
extern "c" fn am_metal_get_kernel(*ContextHandle, [*:0]const u8) c_int;
extern "c" fn am_metal_alloc_shared(*ContextHandle, usize) ?*BufferHandle;
extern "c" fn am_metal_wrap_nocopy(*ContextHandle, *anyopaque, usize) ?*BufferHandle;
extern "c" fn am_metal_buf_ptr(*BufferHandle) *anyopaque;
extern "c" fn am_metal_buf_len(*BufferHandle) usize;
extern "c" fn am_metal_buf_free(*BufferHandle) void;
extern "c" fn am_metal_begin(*ContextHandle, bool) bool;
extern "c" fn am_metal_discard(*ContextHandle) void;
extern "c" fn am_metal_barrier(*ContextHandle) void;
extern "c" fn am_metal_set_buf(*ContextHandle, ?*BufferHandle, usize, u32) void;
extern "c" fn am_metal_set_bytes(*ContextHandle, *const anyopaque, usize, u32) void;
extern "c" fn am_metal_dispatch_threadgroups(*ContextHandle, c_int, u32, u32, u32, u32, u32, u32) void;
extern "c" fn am_metal_commit_wait(*ContextHandle) f64;
extern "c" fn am_metal_commit_async(*ContextHandle) bool;
extern "c" fn am_metal_wait_async(*ContextHandle) f64;
