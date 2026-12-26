// mx8diff2_12.h - Blackwell (sm_120a / sm_121a) Multi-CTA <= 49.7 KB MXFP8 Diffusion Suite.
// Replaces single-CTA 99.4 KB mx8diff12 kernels with 2-CTA/SM (<= 49.7 KB, 0 spills, 216/148 regs)
// TMA MXFP8 GEMMs (128x128 ST3 + 64x128 ST3 when tiles128 < SMs), 2-CTA Fused 2-way Up+SwiGLU+Quant
// (U2_128x128_ST3), and 128-bit vectorized quantizer across 6 non-up-gated diffusion models (OpenBind-0,
// RosettaFold-3 incl. noResidual, OpenDDE/OpenDDE-v2, Mol-1, Protenix-2, IntelliFold-2) on both
// sm_120a (RTX 5090 / PRO 6000 / PRO 4000) and sm_121a (Spark GB10).
//
// Strictly excludes Chai-1 (!DENOISER16), HelixFold-3 (!seqIndexRope && !confidence.hf3), Boltz-2
// (!anyUp — stays bit-exact on stock FoldBench-cleared mx8diff12 for affinity-head precision),
// --fp8 --approx, --no-fp8, --no-fp8 --approx, --f32, and Q+K MXFP8 quantization (Q+K stay exact
// FP16-F32 via Hybrid QKV).
//
// Compile-time scope bitmask (-DLF_MXFP8_DIFF2_SM12=<mask>):
//   0 : compiled out
//   Under 114 SMs only bit 1 runs: on an RTX PRO 4000 (70 SMs) bit 0 is level with #476's kernels and bit 2 slower (POKO).
//   bit 0 (1): 2-CTA Fused 2-way FFW (Up+SwiGLU+Quant + Down, !up, incl. RF3 noResidual)
//   bit 1 (2): 2-CTA Attention OutProj (Transition2)
//   bit 2 (4): 2-CTA Hybrid QKVg (exact FP16-F32 Q+K + MXFP8 V+G)
//   7 (1|2|4): full suite (SwiGLU2 FFW + OutProj + Hybrid QKVg)
#pragma once
#ifndef LF_MXFP8_DIFF2_SM12
#define LF_MXFP8_DIFF2_SM12 7      // (FoldBench, all six models: FASTER.md)
#endif
#if LF_MXFP8_DIFF2_SM12
#include <cstddef>
#include <cstdint>
#include <cuda_fp16.h>
#include <cuda_runtime.h>

namespace mx8df2 {

// Set once per loaded model in af3.cu without modifying MXFP8_MODEL (opmfused12 stays untouched).
#if defined(LF_AF3_MAIN_TU)
inline LF_TLS bool MODEL_ON = false;
#endif

// Returns true iff this binary carries sm_120a or sm_121a SASS (runtime probe launch-bound == 32),
// resolves cuTensorMapEncodeTiled via cudaGetDriverEntryPointByVersion (zero -lcuda), and raises
// dynamic shared memory for all TMA MXFP8 kernels (capture-safe via RelaxedCaptureGuard).
bool ready();

// Quantizes row-major f16 [rows, K] (K%128==0) -> e4m3 [rows, K] + sf [K/128][rows_pad] uint32
// (padding rows [rows, rows_pad) -> 0x7F7F7F7F). Uses 128-bit vectorized loads when K%256==0 and
// 16B/8B aligned. Bitwise non-finite trap (0x7C00) sets *ovf = 1 before FMNMX/SATFINITE.
void quantF16(const half* src, uint8_t* q8, uint32_t* sf, int rows, int rows_pad, int K,
              unsigned* ovf, cudaStream_t stream);

// One-time strided KITE-safe weight packer: W [inK][ldw] f16 cols [colOff .. colOff+outN) ->
// w8 [outN][inK] e4m3 + sfW [inK/128][Np]. Non-finite weights set *ovf = 1 AND encode 0x7Fu (E4M3
// NaN) + 0xFFu (UE8M0 NaN scale) so every cached reuse propagates NaN even with zero activations.
void quantWeightKM(const half* wInOut, uint8_t* w8, uint32_t* sfW, int inK, int outN, int Np,
                   int ldw, int colOff, unsigned* ovf, cudaStream_t stream);

// One-time KITE-safe paired 2-way Up weight packer: W1 [inK][2*I] -> 64-row paired blocks [32 a, 32 b].
void quantUpSwiglu2W(const half* w1, uint8_t* w8, uint32_t* sfW, int inK, int I, int Np,
                     unsigned* ovf, cudaStream_t stream);

// Multi-CTA <= 49.7 KB MXFP8 2D-TMA GEMM (128x128 ST3, or 64x128 ST3 when tiles128 < SMs):
//   Y[M, N] (stride ldy, f16) = alpha * X8[M, K] @ W8[N, K]^T (K%128==0, N%16==0, ldy%8==0, M>=1).
// Traps any non-finite post-cast f16 output (0x7C00, incl. 65520.f tie-to-Inf) into *ovf.
bool launchGemm(const uint8_t* x8, const uint32_t* sfX, const uint8_t* w8, const uint32_t* sfW,
                half* Y, int M, int N, int K, int Mp, int Np, int ldy, float alpha,
                unsigned* ovf, cudaStream_t stream);

// Multi-CTA 49.7 KB Fused 2-way Up + FP32 SwiGLU + Per-32 UE8M0 MXFP8 Quantizer (U2_128x128_ST3):
//   X8[M, K] + sfX -> G8[M, I] e4m3 + sfG[I/128][Mp] uint32 (I%128==0, Mp=(M+127)&~127).
bool launchUpSwiglu2(const uint8_t* x8, const uint32_t* sfX, const uint8_t* w8, const uint32_t* sfW,
                     uint8_t* G8, uint32_t* sfG, int M, int I, int K, int Mp, int Np,
                     unsigned* ovf, cudaStream_t stream);

}  // namespace mx8df2
#endif
