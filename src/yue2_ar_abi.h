#ifndef AM_YUE2_AR_ABI_H
#define AM_YUE2_AR_ABI_H

#define AM_YUE2_AR_HIDDEN 2048
#define AM_YUE2_AR_HEAD_DIM 128
#define AM_YUE2_AR_Q_HEADS 16
#define AM_YUE2_AR_KV_HEADS 8
#define AM_YUE2_AR_FF 6144
#define AM_YUE2_AR_SPLIT_ROWS 256
#define AM_YUE2_AR_PARTIAL_WIDTH 130

typedef struct {
    unsigned int position;
    unsigned int partial_offset;
    unsigned int splits;
} AMYue2ArAttention;

#endif
