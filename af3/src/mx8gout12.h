// mx8gout12.h - GeForce/Workstation/Spark Blackwell (sm_120a / sm_121a) zero-scratch single-pass MXFP8
// (kind::mxf8f6f4, e4m3 + ue8m0/32, native FP32 accum) contiguous wide gridOut (pair += g16 * Wout):
// Wd in {256, 320, 384, 448, 512}, C >= 256 with C % 64 == 0, P16 pair (BF16 or FP16).
// Separate translation unit (mx8gout12_tu.cu) so af3.cu stays clean and -DLF_MXFP8_GOUT_SM12=0 gives 0-diff SASS.
//
// Scope control:
//   -DLF_MXFP8_GOUT_SM12=0 : compiled out (0-diff pure-SASS opt-out)
//   -DLF_MXFP8_GOUT_SM12=1 : active on sm_120a / sm_121a in `default` (--fp8) and `--fp8 --approx`
//                            for MXFP8_WIDE_MODEL with Wd in {256..512} and C >= LF_MXFP8_GOUT_MIN_C (default 256);
//                            excludes confidence.*, ddeConfidence.*, affinity.*, C=128, --no-fp8*, --f32.
//   -DLF_MXFP8_GOUT_SM12=2 : active ONLY in `--fp8 --approx` (keeps `default` bit-exact)
#pragma once
// (off until FoldBench has scored it: the column path's product alone is, with #401)
#ifndef LF_MXFP8_GOUT_SM12
#define LF_MXFP8_GOUT_SM12 0
#endif
#ifndef LF_MXFP8_GOUT_MIN_C
#define LF_MXFP8_GOUT_MIN_C 256
#endif
#if LF_MXFP8_GOUT_SM12
#include <cuda.h>
#include <cuda_runtime.h>
#include <cstddef>
#include <cstdint>

namespace mx8go12 {

constexpr int NW = 4;
constexpr int MINB = 2;
constexpr int R_TILE = NW * 16;          // 64 rows per CTA
constexpr int NST = 3;
constexpr size_t W_STG = 64u * 64u;      // 4,096 B TMA SWIZZLE_64B weight stage

// Dynamic SMEM per CTA (includes 512 B runtime alignment slack for SWIZZLE_64B):
//   K=256: 30,272 B | K=320: 34,624 B | K=384: 38,976 B | K=448: 43,328 B | K=512: 47,680 B (<= 49,152 B -> 2 CTAs/SM!)
inline constexpr size_t smemBytes(int K) {
  return 512u + (size_t)NST * W_STG + 64u + (size_t)R_TILE * (size_t)K + (size_t)NW * (size_t)(K >> 6) * 32u * sizeof(uint16_t);
}

// Runtime readiness check (sm_120a / sm_121a SASS probe + dynamic cuTensorMapEncodeTiled + SMEM attr setup).
// Call under relaxed capture mode; returns false cleanly on non-sm_120a/121a GPUs.
bool ready();

// Encodes 2D TMA descriptor for packed W8[N, K] (CU_TENSOR_MAP_SWIZZLE_64B, 64x64 box). Zero -lcuda linkage.
bool encodeWeightMap(CUtensorMap* out, uint8_t* w8, int K, int N);

// One-time direct-FP32 weight packer: row-major float W[K, N] -> W8[N, K] (kperm32 + nperm32) + sfW[N/64 * K/64 * 8] uint4.
// Checks !isfinite strictly before fmaxf; poisons non-finite entries with 0x7Fu / 0xFFu for sticky cached NaN propagation.
void packWeightsF32(const float* W, uint8_t* w8, uint16_t* sfW16, int K, int N, unsigned* ovf, cudaStream_t stream);

// Launches single-pass zero-scratch TMA MXFP8 contiguous gridOut: pair[r, :] += g16[r, :] * Wout (r in [0, prs)).
bool launchContig(int K, const CUtensorMap* tmW, const uint4* sfW,
                  const void* g16, void* pairDst, size_t prs, int C, unsigned* ovf, cudaStream_t stream);

}  // namespace mx8go12
#endif
