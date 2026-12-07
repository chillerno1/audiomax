#import <Foundation/Foundation.h>
#import <Metal/Metal.h>
#include <stdio.h>
#include <unistd.h>

#include "metal_bridge.h"

typedef enum { IDLE, RECORDING, PENDING } AMCommandState;

@interface AMContext : NSObject {
@public
    id<MTLDevice> device;
    id<MTLLibrary> library;
    id<MTLCommandQueue> queue;
    NSMutableArray<id<MTLComputePipelineState>> *pipelines;
    NSMutableDictionary<NSString *, NSNumber *> *kernelIds;
    id<MTLCommandBuffer> command;
    id<MTLComputeCommandEncoder> encoder;
    AMCommandState state;
    bool concurrent;
    int lastKernel;
    char deviceName[256];
}
@end

@implementation AMContext
@end

static AMContext *context(AMMetalCtx *handle) {
    return (__bridge AMContext *)handle;
}

static id<MTLBuffer> buffer(AMMetalBuf *handle) {
    return (__bridge id<MTLBuffer>)handle;
}

AMMetalCtx *am_metal_init(const char *path) {
    @autoreleasepool {
        AMContext *ctx = [AMContext new];
        ctx->device = MTLCreateSystemDefaultDevice();
        ctx->queue = [ctx->device newCommandQueue];
        if (!ctx->queue || ![ctx->device supportsFamily:MTLGPUFamilyMetal4]) return NULL;
        NSString *name = [NSString stringWithUTF8String:path];
        if (!name) return NULL;
        NSError *error = nil;
        ctx->library = [ctx->device newLibraryWithURL:[NSURL fileURLWithPath:name] error:&error];
        if (!ctx->library) {
            fprintf(stderr, "Metal library %s: %s\n", path, error.localizedDescription.UTF8String);
            return NULL;
        }
        ctx->pipelines = [NSMutableArray new];
        ctx->kernelIds = [NSMutableDictionary new];
        snprintf(ctx->deviceName, sizeof(ctx->deviceName), "%s", ctx->device.name.UTF8String);
        return (__bridge_retained AMMetalCtx *)ctx;
    }
}

void am_metal_free(AMMetalCtx *handle) {
    @autoreleasepool {
        AMContext *ctx = (__bridge_transfer AMContext *)handle;
        [ctx->encoder endEncoding];
        if (ctx->state == PENDING) [ctx->command waitUntilCompleted];
    }
}

const char *am_metal_device_name(AMMetalCtx *handle) {
    return context(handle)->deviceName;
}

uint64_t am_metal_working_set_size(AMMetalCtx *handle) {
    return context(handle)->device.recommendedMaxWorkingSetSize;
}

int am_metal_get_kernel(AMMetalCtx *handle, const char *name) {
    @autoreleasepool {
        AMContext *ctx = context(handle);
        NSString *key = [NSString stringWithUTF8String:name];
        if (!key) return -1;
        NSNumber *cached = ctx->kernelIds[key];
        if (cached) return cached.intValue;
        id<MTLFunction> function = [ctx->library newFunctionWithName:key];
        if (!function) {
            fprintf(stderr, "Metal function %s was not found\n", name);
            return -1;
        }
        NSError *error = nil;
        id<MTLComputePipelineState> pipeline = [ctx->device newComputePipelineStateWithFunction:function error:&error];
        if (!pipeline) {
            fprintf(stderr, "Metal pipeline %s: %s\n", name, error.localizedDescription.UTF8String);
            return -1;
        }
        int index = (int)ctx->pipelines.count;
        [ctx->pipelines addObject:pipeline];
        ctx->kernelIds[key] = @(index);
        return index;
    }
}

AMMetalBuf *am_metal_alloc_shared(AMMetalCtx *handle, size_t len) {
    @autoreleasepool {
        id<MTLDevice> device = context(handle)->device;
        if (!len || len > device.maxBufferLength) return NULL;
        return (__bridge_retained AMMetalBuf *)[device newBufferWithLength:len options:MTLResourceStorageModeShared];
    }
}

AMMetalBuf *am_metal_wrap_nocopy(AMMetalCtx *handle, void *ptr, size_t len) {
    @autoreleasepool {
        const size_t page = (size_t)getpagesize();
        id<MTLDevice> device = context(handle)->device;
        if (!ptr || !len || len > device.maxBufferLength || (uintptr_t)ptr % page || len % page) return NULL;
        return (__bridge_retained AMMetalBuf *)[device newBufferWithBytesNoCopy:ptr
            length:len options:MTLResourceStorageModeShared deallocator:nil];
    }
}

void *am_metal_buf_ptr(AMMetalBuf *buf) { return buffer(buf).contents; }
size_t am_metal_buf_len(AMMetalBuf *buf) { return buffer(buf).length; }

void am_metal_buf_free(AMMetalBuf *buf) {
    CFRelease(buf);
}

bool am_metal_begin(AMMetalCtx *handle, bool concurrent) {
    @autoreleasepool {
        AMContext *ctx = context(handle);
        if (ctx->state != IDLE) return false;
        id<MTLCommandBuffer> command = [ctx->queue commandBuffer];
        id<MTLComputeCommandEncoder> encoder = concurrent
            ? [command computeCommandEncoderWithDispatchType:MTLDispatchTypeConcurrent]
            : [command computeCommandEncoder];
        if (!encoder) return false;
        ctx->command = command;
        ctx->encoder = encoder;
        ctx->concurrent = concurrent;
        ctx->lastKernel = -1;
        ctx->state = RECORDING;
        return true;
    }
}

void am_metal_discard(AMMetalCtx *handle) {
    @autoreleasepool {
        AMContext *ctx = context(handle);
        if (ctx->state != RECORDING) return;
        [ctx->encoder endEncoding];
        ctx->encoder = nil;
        ctx->command = nil;
        ctx->state = IDLE;
    }
}

void am_metal_barrier(AMMetalCtx *handle) {
    AMContext *ctx = context(handle);
    if (ctx->state == RECORDING && ctx->concurrent) [ctx->encoder memoryBarrierWithScope:MTLBarrierScopeBuffers];
}

void am_metal_set_buf(AMMetalCtx *handle, AMMetalBuf *buf, size_t offset, uint32_t slot) {
    [context(handle)->encoder setBuffer:buffer(buf) offset:offset atIndex:slot];
}

void am_metal_set_bytes(AMMetalCtx *handle, const void *data, size_t len, uint32_t slot) {
    [context(handle)->encoder setBytes:data length:len atIndex:slot];
}

void am_metal_dispatch_threadgroups(AMMetalCtx *handle, int kernel,
    uint32_t gx, uint32_t gy, uint32_t gz, uint32_t tx, uint32_t ty, uint32_t tz) {
    AMContext *ctx = context(handle);
    if (ctx->state != RECORDING || !gx || !gy || !gz) return;
    if (ctx->lastKernel != kernel) {
        [ctx->encoder setComputePipelineState:ctx->pipelines[(NSUInteger)kernel]];
        ctx->lastKernel = kernel;
    }
    [ctx->encoder dispatchThreadgroups:MTLSizeMake(gx, gy, gz)
                threadsPerThreadgroup:MTLSizeMake(tx, ty, tz)];
}

static bool submit(AMContext *ctx) {
    if (ctx->state != RECORDING) return false;
    [ctx->encoder endEncoding];
    ctx->encoder = nil;
    [ctx->command commit];
    ctx->state = PENDING;
    return true;
}

static double complete(id<MTLCommandBuffer> command) {
    if (!command) return -1.0;
    [command waitUntilCompleted];
    if (command.status != MTLCommandBufferStatusCompleted) {
        fprintf(stderr, "Metal command: %s\n", command.error.localizedDescription.UTF8String);
        return -1.0;
    }
    return (command.GPUEndTime - command.GPUStartTime) * 1000.0;
}

static double wait_pending(AMContext *ctx) {
    if (ctx->state != PENDING) return -1.0;
    double ms = complete(ctx->command);
    ctx->command = nil;
    ctx->state = IDLE;
    return ms;
}

double am_metal_commit_wait(AMMetalCtx *handle) {
    @autoreleasepool {
        AMContext *ctx = context(handle);
        if (!submit(ctx)) return -1.0;
        return wait_pending(ctx);
    }
}

bool am_metal_commit_async(AMMetalCtx *handle) {
    @autoreleasepool {
        return submit(context(handle));
    }
}

double am_metal_wait_async(AMMetalCtx *handle) {
    @autoreleasepool {
        return wait_pending(context(handle));
    }
}
