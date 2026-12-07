#ifndef AM_METAL_BRIDGE_H
#define AM_METAL_BRIDGE_H

#include <stdbool.h>
#include <stddef.h>
#include <stdint.h>

typedef struct AMMetalCtx AMMetalCtx;
typedef struct AMMetalBuf AMMetalBuf;

AMMetalCtx *am_metal_init(const char *metallib_path);
void am_metal_free(AMMetalCtx *ctx);
const char *am_metal_device_name(AMMetalCtx *ctx);
uint64_t am_metal_working_set_size(AMMetalCtx *ctx);
int am_metal_get_kernel(AMMetalCtx *ctx, const char *name);

AMMetalBuf *am_metal_alloc_shared(AMMetalCtx *ctx, size_t len);
// Keep the supplied page-aligned region alive through GPU completion and buffer release.
AMMetalBuf *am_metal_wrap_nocopy(AMMetalCtx *ctx, void *ptr, size_t len);
void *am_metal_buf_ptr(AMMetalBuf *buf);
size_t am_metal_buf_len(AMMetalBuf *buf);
void am_metal_buf_free(AMMetalBuf *buf);

// Contexts are single-threaded with one encoder and one async submission in flight.
// Begin requires idle. Discard abandons recording and has no effect on a pending submission.
bool am_metal_begin(AMMetalCtx *ctx, bool concurrent);
void am_metal_discard(AMMetalCtx *ctx);
void am_metal_barrier(AMMetalCtx *ctx);
void am_metal_set_buf(AMMetalCtx *ctx, AMMetalBuf *buf, size_t offset, uint32_t slot);
void am_metal_set_bytes(AMMetalCtx *ctx, const void *data, size_t len, uint32_t slot);
void am_metal_dispatch_threadgroups(AMMetalCtx *ctx, int kernel,
    uint32_t gx, uint32_t gy, uint32_t gz, uint32_t tx, uint32_t ty, uint32_t tz);
// Completion calls return GPU milliseconds, or -1 on failure.
double am_metal_commit_wait(AMMetalCtx *ctx);
bool am_metal_commit_async(AMMetalCtx *ctx);
double am_metal_wait_async(AMMetalCtx *ctx);

#endif
