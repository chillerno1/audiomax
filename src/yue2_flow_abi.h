#ifndef AM_YUE2_FLOW_ABI_H
#define AM_YUE2_FLOW_ABI_H

#include "yue2_ar_abi.h"

#define AM_YUE2_FLOW_TIME_FEATURES 256u
#define AM_YUE2_FLOW_QUERIES_PER_SIMD 16u

typedef struct {
    unsigned int rows;
    unsigned int prefix_rows;
} AMYue2FlowAttention;

#endif
