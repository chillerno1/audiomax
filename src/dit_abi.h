#ifndef AM_DIT_ABI_H
#define AM_DIT_ABI_H


#define AM_DIT_IO_CHANNELS 256
#define AM_DIT_EMBED_DIM 1536
#define AM_DIT_DEPTH 24
#define AM_DIT_NUM_HEADS 24
#define AM_DIT_HEAD_DIM 64
#define AM_DIT_ROPE_DIMS 32
#define AM_DIT_COND_TOKEN_DIM 768
#define AM_DIT_GLOBAL_COND_DIM 768
#define AM_DIT_LOCAL_ADD_COND_DIM 257
#define AM_DIT_NUM_MEMORY_TOKENS 64
#define AM_DIT_FF_INNER 6144
#define AM_DIT_TIMESTEP_FEAT_DIM 256
#define AM_DIT_NORM_EPS 1e-5f
#define AM_DIT_QK_NORM_EPS 1e-6f
#define AM_DIT_CROSS_TOKENS 257
#define AM_DIT_MAX_LATENTS 4092
#define AM_DIT_ATTN_QUERIES_PER_SIMDGROUP 16u
#define AM_DIT_PACK_HEADS_PER_GROUP 4u
#define AM_DIT_NORM_MODE_MASK 3u
#define AM_DIT_NORM_DENSE_LOCAL 4u

typedef struct {
    unsigned int length;
    unsigned int mode;
} AMDitPack;

typedef struct {
    unsigned int queries;
    unsigned int keys;
    unsigned int cross;
} AMDitAttention;

typedef struct {
    unsigned int latent;
    unsigned int mode;
} AMDitRows;

typedef struct {
    unsigned int count;
    unsigned int latent;
    unsigned int flags;
    float current;
    float next;
    float cfg;
    float apg;
} AMDitSample;

#define AM_DIT_SAMPLE_NOISE 1
#define AM_DIT_SAMPLE_PASTE 2

#endif
