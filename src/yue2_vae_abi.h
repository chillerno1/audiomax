#ifndef AM_YUE2_VAE_ABI_H
#define AM_YUE2_VAE_ABI_H

typedef struct AMVaeRows {
    unsigned int rows;
    unsigned int width;
} AMVaeRows;

typedef struct AMVaeUnfold {
    unsigned int input_rows;
    unsigned int width;
    unsigned int start;
    unsigned int rows;
    unsigned int dilation;
} AMVaeUnfold;

typedef struct AMVaeOverlap {
    unsigned int first_col;
    unsigned int col_rows;
    unsigned int output_start;
    unsigned int output_rows;
    unsigned int width;
    unsigned int stride;
    unsigned int padding;
} AMVaeOverlap;

#endif
