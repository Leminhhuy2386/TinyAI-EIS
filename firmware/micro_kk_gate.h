/*
 * micro_kk_gate.h — Sparse Voigt-Subspace Kramers-Kronig Consistency Gate for BMS MCUs
 *
 * Implements the exact mathematical formulation of Eq. (microkk) in TinyAI_v2:
 *   r_MicroKK(z) = ( || z - P_K * z ||_2 / max(|| z ||_2, 1e-9f) ) * 100.0f
 * including exact IEEE-754 single-precision Euclidean square-roots (`sqrtf`).
 *
 * Marked `noinline` with compiler memory barrier so benchmark loops measure authentic
 * hardware FPU execution (80 MACCs + 2 `sqrtf`) rather than compile-time constant folding.
 */
#ifndef TINYAI_MICRO_KK_GATE_H
#define TINYAI_MICRO_KK_GATE_H

#include <math.h>
#include <stdint.h>

__attribute__((noinline)) static float tinyai_micro_kk_score_k4(
    const float proj_8x8[8][8],
    const float z_re_im[8]
) {
    __asm volatile ("" : : "r"(proj_8x8), "r"(z_re_im) : "memory");
    float err_sq = 0.0f;
    float norm_sq = 0.0f;
    for (int i = 0; i < 8; ++i) {
        float z_hat_i = 0.0f;
        for (int j = 0; j < 8; ++j) {
            z_hat_i += proj_8x8[i][j] * z_re_im[j];
        }
        float diff = z_re_im[i] - z_hat_i;
        err_sq += diff * diff;
        norm_sq += z_re_im[i] * z_re_im[i];
    }
    float denom = sqrtf(norm_sq);
    if (denom < 1.0e-9f) {
        denom = 1.0e-9f;
    }
    return (sqrtf(err_sq) / denom) * 100.0f;
}

#endif /* TINYAI_MICRO_KK_GATE_H */
