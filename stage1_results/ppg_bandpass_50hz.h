#pragma once
#include "arm_math.h"
#define PPG_BP_STAGES 4
/* b0,b1,b2,-a1,-a2; allocate 2*PPG_BP_STAGES float32_t states per stream. */
static const float32_t ppg_bp[5*PPG_BP_STAGES] = {
    1.856300980e-02f, 3.712601960e-02f, 1.856300980e-02f, 7.047806978e-01f, -1.639199406e-01f,
    1.000000000e+00f, 2.000000000e+00f, 1.000000000e+00f, 8.462567925e-01f, -5.509046316e-01f,
    1.000000000e+00f, -2.000000000e+00f, 1.000000000e+00f, 1.877176166e+00f, -8.817426562e-01f,
    1.000000000e+00f, -2.000000000e+00f, 1.000000000e+00f, 1.952977419e+00f, -9.569476843e-01f
};
