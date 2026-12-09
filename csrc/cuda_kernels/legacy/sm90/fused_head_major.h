// SPDX-License-Identifier: Apache-2.0
#pragma once

#include <cstdint>

namespace legacy::sm90 {

struct HeadMajorFp8Args {
    const int64_t* positions;
    const float* cos_sin;
    uint8_t* out;
    float* scales;
    int scale_group_stride, scale_block_stride;
};

}  // namespace legacy::sm90
