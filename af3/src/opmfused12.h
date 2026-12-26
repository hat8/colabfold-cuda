// opmfused12.h - GeForce Blackwell (sm_120 / sm_120a) Single-Kernel Fused Outer Product Mean (OPM, O=32, C=128).
// Separate translation unit (opmfused12_tu.cu) so af3.cu's unit is untouched and --define=LF_OPM_FUSED_SM12=0 restores
// stock feba8afa SASS 100% bit-exact.
//
// Compile-time knob (-DLF_OPM_FUSED_SM12=<mode>, default 1 since FoldBench passed it on an RTX PRO 6000):
//   0 : compiled out (pure-SASS SHA-256 bit-exact opt-out)
//   1 : MXFP8 fused OPM in `default` & `--fp8 --approx`; HMMA.F16 fused OPM in `--no-fp8 --approx`
//       (leaves `--no-fp8`, `--f32`, and Chai-1 grouped OPM 100% bit-exact untouched)
//   2 : `--approx` only (MXFP8 in `--fp8 --approx`, HMMA.F16 in `--no-fp8 --approx`; `default` untouched)
#pragma once
#ifndef LF_OPM_FUSED_SM12
#define LF_OPM_FUSED_SM12 1
#endif
#ifndef LF_OPM_H16_SM12   // its 16-bit form (--no-fp8 --approx): slower than what it replaces at 1,000 tokens and above
#define LF_OPM_H16_SM12 0
#endif
#ifndef LF_OPM_CB2_SM12   // two c blocks of the left operand in a tile on a card under 114 SMs (same bytes); 0: one
#define LF_OPM_CB2_SM12 1
#endif
#if LF_OPM_FUSED_SM12
#include <cstdint>
#include <cstddef>
#include <cuda_runtime.h>
#include <cuda_fp16.h>

namespace opm12 {
// Dynamic shared-memory budgets (<= 101,376 B sm_120 per-block cap; includes +64 B/slab bank-conflict stagger on sP
// and 512 B alignment on all TMA SWIZZLE_64B buffers).
inline constexpr size_t MX_SMEM  = 84048;
inline constexpr size_t H16_SMEM = 99920;

// Runtime capability probes (never called during CUDA graph capture):
//   readyMx8() verifies sm_120a SASS via 32-thread launch-bound probe, raises MX_SMEM, and resolves TMA encoder.
//   readyH16() verifies sm_90+ TMA SASS via 32-thread launch-bound probe, raises H16_SMEM, and resolves TMA encoder.
bool readyMx8();
bool readyH16();

// One-time W_out [1024][128] f16 packers (pre-baking the 32-element e-block permutation bijection for zero-shuffle sP).
void packWOutMx8(const half* wOut, uint8_t* w8, uint32_t* sfW, cudaStream_t stream);
void packWOutH16(const half* wOut, half* w16, cudaStream_t stream);

// Single-kernel fused MXFP8 OPM (`opmPackLRMx8K` + `opmFusedMx8K`):
//   Eliminates intermediate P[bi][32][n][32] GDDR7 traffic and runs contraction + output projection on sm_120a
//   kind::mxf8f6f4 (native f32 accum, per-32 UE8M0) with pre-quant and epilogue non-finite traps into *ovf.
void runMx8(bool pair16, const half* L, const half* R, uint8_t* lrBuf, uint32_t* sfBuf,
            const uint8_t* w8, const uint32_t* sfW, const float* bias, const float* norm,
            float* pair, float* keep, int n, int S, bool after, unsigned* ovf, cudaStream_t stream);

// Single-kernel fused HMMA.F16 OPM (`opmPackLRH16K` + `opmFusedH16K`, for `--no-fp8 --approx`):
//   Pow2-prescaled HMMA.F16 contraction (0x7C00 trap -> *ovf) + exact f16.f32 output projection + norm/bias/pair RMW.
void runH16(bool pair16, const half* L, const half* R, half* lrBuf, const half* w16,
            const float* bias, const float* norm, float* pair, float* keep,
            int n, int S, float scL, float scR, float up, bool after, unsigned* ovf, cudaStream_t stream);
}  // namespace opm12
#endif
