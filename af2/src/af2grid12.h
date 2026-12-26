// af2grid12.h - Blackwell (sm_120 / sm_121) fused pair-attention input + gated output kernels for AlphaFold 2 (cf-af2).
// Separate translation unit (af2grid12_tu.cu) so af2.cu's unit is untouched and -DLF_AF2_GRID12=0 restores stock SASS bit-exact.
//   - af2Grid12InK<Q8>:  2 CTAs/SM (32 KB SMEM, 8 warps, 0 B spills), Q8 + NOGATE + 16-byte coalesced uint4 vt8 (L >= 256)
//                        or FP16 QKV + NOGATE (L < 256). Reuses f8m::weight's existing [512][128] E4M3 weights (0 B extra VRAM).
//   - af2Grid12OutGK:    Resident 32 KB FP16 Wout + 16 KB E4M3 Wg8 (85 KB SMEM, 8 warps, 0 B spills). Computes E4M3 gate
//                        hidden behind pair + gathered loads (0 extra DRAM), applies sigmoid(half(gate)) in registers, exact FP16 Wout.
// Set -DLF_AF2_GRID12=0 for 0-diff opt-out.
#pragma once
#ifndef LF_AF2_GRID12
#define LF_AF2_GRID12 1
#endif
// The queries as e4m3 too (sm_120, 8-bit mode); 0 keeps them f16, as a DGX Spark has them. Scored on an RTX PRO 6000, AlphaFold 2 on 81
// complexes, two seeds pooled: acceptable interfaces +0.28 points [-0.65, +1.26], mean DockQ +0.0019 [-0.0049, +0.0087]
#ifndef LF_AF2_GRID12_Q8
#define LF_AF2_GRID12_Q8 1
#endif
#include <cuda_runtime.h>
#include <cuda_fp16.h>
#include <cuda_fp8.h>
#include <cstddef>
#include <cstdint>

namespace af2grid12 {
constexpr size_t IN_SMEM  = 32768;  // 2 * 8192 (W stages) + 8 * 2048 (per-warp Xw) -> 2 CTAs/SM + 34 KB L1
constexpr size_t OUT_SMEM = 84992;  // 32768 (Wout FP16) + 16384 (Wg8 E4M3) + 1024 (LN sc/of) + 8 * 4352 (Xw)

#if LF_AF2_GRID12
bool ready();

void launchIn(bool f8, bool q8, const void* pairBf16, const float* lnScale, const float* lnOffset,
              const __nv_fp8_e4m3* W8, float alpha, half* out, int n, int row0, int nRows, bool tr,
              const __nv_fp8_e4m3* Wb8, float alphaB, half* bias, int heads, int stride, bool swap,
              uint8_t* kv8, uint8_t* vt8, float q8s, cudaStream_t stream);

void launchOutG(const half* gathered, const half* Wout, const __nv_fp8_e4m3* Wg8, float alphaG,
                const float* lnScale, const float* lnOffset, const float* qb, const float* ob,
                void* pairBf16, int n, size_t q0, size_t rows, bool tr, cudaStream_t stream);
#endif
}  // namespace af2grid12
