#ifndef AM_SAME_L_ABI_H
#define AM_SAME_L_ABI_H

#define AM_SAME_L_LATENT_DIM 256
#define AM_SAME_L_OUT_CHANNELS 512
#define AM_SAME_L_DIM 1536
#define AM_SAME_L_NUM_HEADS 24
#define AM_SAME_L_HEAD_DIM 64
#define AM_SAME_L_ROPE_DIMS 32
#define AM_SAME_L_NUM_BLOCKS 12
#define AM_SAME_L_FF_INNER 4608
#define AM_SAME_L_STRIDE 16
#define AM_SAME_L_SUB_CHUNK_SIZE 17
#define AM_SAME_L_SIN_START_BLOCK 5

typedef struct {
    unsigned int rows;
    unsigned int channels;
    unsigned int channel_stride;
    unsigned int start;
    unsigned int keep_from;
    unsigned int keep_rows;
} AMSameLLayout;

#endif
