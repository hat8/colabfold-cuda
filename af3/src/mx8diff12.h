// mx8diff12.h - GeForce Blackwell (sm_120a) Hybrid MXFP8 Denoiser & Fused Up+SwiGLU+MXFP8-Quant (C=768, I=1536).
// Separate translation unit (mx8diff12_tu.cu; diffusion.cuh's adaptive LayerNorm writes its input, LF_ADA_MX12); --define=LF_MXFP8_DIFF_SM12=0 restores
// stock feba8afa SASS 100% bit-exact.
//
// Compile-time scope bitmask (-DLF_MXFP8_DIFF_SM12=<mask>, default 1 since FoldBench passed it on an RTX PRO 6000):
//   0 : compiled out (pure-SASS SHA-256 bit-exact opt-out)
//   bit 0 (1): Fused FFW Up+SwiGLU+MXFP8-Quant (`mx8UpSwigluK`) + FFW Down (`mx8DiffGemmK`), plus Boltz-2 up==true FFW
//   bit 1 (2, opt-in) : Attention OutProj (`mx8DiffGemmK`)
//   bit 2 (4, opt-in) : Hybrid QKVg — keeps Q+K in exact FP16 (CUBLAS_COMPUTE_32F, mirroring Hopper AF3_QKV_HYB) and runs V+G on MXFP8
// Active ONLY in `default` mode (fp8Tensor() && !allowApprox() && !DENOISER16 && ccOf() == 120), leaving --fp8 --approx,
// --no-fp8, --no-fp8 --approx, --f32, and Chai-1 untouched, but for LF_DT_QKV12's and LF_DT_OUT12's f16 products below (cuBLAS's bytes).
#pragma once
#ifndef LF_MXFP8_DIFF_SM12
#define LF_MXFP8_DIFF_SM12 1
#endif
#if LF_MXFP8_DIFF_SM12
#include <cstdint>
#include <cstddef>
#include <cstring>
#include <cuda_runtime.h>
#include <cuda_fp16.h>

namespace mx8df12 {
// The UE8M0 code of a 32-channel block from its largest magnitude, and what its values are multiplied by before they are cast to e4m3.
__device__ __forceinline__ uint32_t ue8m0Of(float amax) {
  uint32_t u; memcpy(&u, &amax, 4);
  const int code = (int)((u >> 23) & 0xFFu) - 8 + ((u & 0x7FFFFFu) > 0x600000u);
  return (uint32_t)(code < 1 ? 1 : code > 253 ? 253 : code);
}
__device__ __forceinline__ float ue8m0Inv(uint32_t code) {
  const uint32_t b = (254u - code) << 23; float f; memcpy(&f, &b, 4); return f;
}

// Returns true iff this binary carries sm_120a SASS (verified via runtime probe launch-bound == 32), raises dynamic SMEM
// for all TMA MXFP8 kernels, and resolves cuTensorMapEncodeTiled. Never called during graph capture.
bool ready();

// Quantizes row-major f16 [rows, K] (K%128==0) -> e4m3 [rows, K] + sf [K/128][rows_pad] uint32 (padding rows -> 0x7F7F7F7F).
// Pre-quant isfinite() trap sets *ovf = 1 before SATFINITE clamp.
void quantF16(const half* src, uint8_t* q8, uint32_t* sf, int rows, int rows_pad, int K, unsigned* ovf, cudaStream_t stream);

// One-time strided weight packer: W [inK][ldw] f16 cols [colOff .. colOff+outN) -> w8 [outN][inK] e4m3 + sfW [inK/128][Np].
void quantWeightKM(const half* wInOut, uint8_t* w8, uint32_t* sfW, int inK, int outN, int Np, int ldw, int colOff, cudaStream_t stream);

// One-time paired Up weight packer for mx8UpSwigluK: W1 [inK][2*I] -> 64-row paired blocks [32 Wa, 32 Wb] + sfW [inK/128][Np].
void quantUpSwigluW(const half* w1, uint8_t* w8, uint32_t* sfW, int inK, int I, int Np, cudaStream_t stream);

// Launches MXFP8 2D-TMA GEMM: Y[M, N] (stride ldy, f16) = alpha * X8[M, K] @ W8[N, K]^T (K%128==0, N%16==0, M>=1).
// Traps any non-finite f32 or f16 output (0x7C00) into *ovf.
bool launchGemm(const uint8_t* x8, const uint32_t* sfX, const uint8_t* w8, const uint32_t* sfW,
                half* Y, int M, int N, int K, int Mp, int Np, int ldy, float alpha, unsigned* ovf, cudaStream_t stream);

// Launches Fused MXFP8 Up + FP32 SwiGLU + Per-32 UE8M0 MXFP8 Quantizer:
//   X8[M, K] + sfX -> G8[M, I] e4m3 + sfG[I/128][Mp] uint32 (Mp = (M+127)&~127; the last tile's padding rows -> 0x7F7F7F7F).
// Eliminates wide[M, 2*I], gated[M, I], swigluK, and quantF16K(gated). Traps non-finite SwiGLU into *ovf.
bool launchUpSwiglu(const uint8_t* x8, const uint32_t* sfX, const uint8_t* w8, const uint32_t* sfW,
                    uint8_t* G8, uint32_t* sfG, int M, int I, int K, int Mp, int Np, unsigned* ovf, cudaStream_t stream);

// The token attention's q/k/v/gate product, 768 -> 3,072, in exact f16 (f32 sums, cuBLAS's bytes) on tiles that fill a 70-SM card's waves
// (RTX PRO 4000): 4% less at 1,000 rows (200 tokens, five samples), 9% at 1,500 to 1,664, 1 to 6% from 2,800. takesQkv16 has the rule.
// wt: ptc::kMajor's. takesQkv16 false: linear() takes the call.
#ifndef LF_DT_QKV12
#define LF_DT_QKV12 1        // 0: linear()
#endif
// ...and its output product, 768 -> 768: 705 to 1,056 rows in one wave of 96 x 128 tiles, 7 to 11% less than cuBLAS's (141 to 211 tokens,
// five samples). Under those rows cuBLAS's smaller tiles are ahead. 0: cuBLAS's
#ifndef LF_DT_OUT12
#define LF_DT_OUT12 1
#endif
#if LF_DT_QKV12
bool takesQkv16(int M, int N, int K);
bool launchQkv16(const half* x, const half* wt, half* y, int M, int N, int K, cudaStream_t stream);
#endif
}  // namespace mx8df12
#endif
