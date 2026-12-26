// mx8diff12_tu.cu - GeForce Blackwell (sm_120a) Hybrid MXFP8 Denoiser GEMMs & Fused Up+SwiGLU+MXFP8-Quant kernel.
// Guarded strictly by #if defined(__CUDA_ARCH_FEAT_SM120_ALL) so 7-arch builds (sm_75..121) stay 100% clean.
// Zero stack frame / zero register spills / zero CALL.ABS on every kernel.
#include "mx8diff12.h"
#if LF_MXFP8_DIFF_SM12
#include <cuda.h>
#include <cuda_fp8.h>
#include <algorithm>
#include <cmath>
#include <cstring>
#include "tu_common.cuh"

namespace mx8df12 {
#if defined(__CUDA_ARCH_FEAT_SM120_ALL)
#define MX8DF12_DEV 1
static __global__ void __launch_bounds__(32) mx8df12ProbeK() {}
#else
#define MX8DF12_DEV 0
static __global__ void mx8df12ProbeK() {}
#endif

#if MX8DF12_DEV
__device__ __forceinline__ uint32_t e4x4(float a, float b, float c, float d) {
  const uint32_t lo = __nv_cvt_float2_to_fp8x2(make_float2(a, b), __NV_SATFINITE, __NV_E4M3);
  const uint32_t hi = __nv_cvt_float2_to_fp8x2(make_float2(c, d), __NV_SATFINITE, __NV_E4M3);
  return lo | (hi << 16);
}
__device__ __forceinline__ uint32_t e4x2(float a, float b) {
  return (uint32_t)__nv_cvt_float2_to_fp8x2(make_float2(a, b), __NV_SATFINITE, __NV_E4M3);
}
__device__ __forceinline__ float siluT(float x) {
  float t; asm("tanh.approx.f32 %0, %1;" : "=f"(t) : "f"(0.5f * x));
  return x * fmaf(0.5f, t, 0.5f);
}
__device__ __forceinline__ uint32_t su(const void* p) { return (uint32_t)__cvta_generic_to_shared(p); }
__device__ __forceinline__ void mb_init(uint32_t b, int c) {
  asm volatile("mbarrier.init.shared::cta.b64 [%0], %1;\n" :: "r"(b), "r"(c) : "memory");
}
__device__ __forceinline__ void mb_expect(uint32_t b, uint32_t bytes) {
  asm volatile("mbarrier.arrive.expect_tx.shared::cta.b64 _, [%0], %1;\n" :: "r"(b), "r"(bytes) : "memory");
}
__device__ __forceinline__ void mb_arrive(uint32_t b) {
  asm volatile("mbarrier.arrive.shared::cta.b64 _, [%0];\n" :: "r"(b) : "memory");
}
__device__ __forceinline__ void mb_wait(uint32_t b, uint32_t par) {
  asm volatile("{\n .reg .pred P1;\n L:\n mbarrier.try_wait.parity.shared::cta.b64 P1, [%0], %1;\n @P1 bra D;\n bra L;\n D:\n }\n"
               :: "r"(b), "r"(par) : "memory");
}
__device__ __forceinline__ void tma2(uint32_t dst, const CUtensorMap* m, uint32_t bar, int c0, int c1) {
  asm volatile("cp.async.bulk.tensor.2d.shared::cta.global.mbarrier::complete_tx::bytes [%0], [%1, {%3, %4}], [%2];\n"
               :: "r"(dst), "l"(m), "r"(bar), "r"(c0), "r"(c1) : "memory");
}
__device__ __forceinline__ void fence_async_smem() { asm volatile("fence.proxy.async.shared::cta;\n" ::: "memory"); }
__device__ __forceinline__ void ldsm4(uint32_t* r, uint32_t a) {
  asm volatile("ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0,%1,%2,%3}, [%4];\n"
               : "=r"(r[0]), "=r"(r[1]), "=r"(r[2]), "=r"(r[3]) : "r"(a) : "memory");
}
__device__ __forceinline__ void stsm4(uint32_t a, uint32_t r0, uint32_t r1, uint32_t r2, uint32_t r3) {
  asm volatile("stmatrix.sync.aligned.m8n8.x4.shared.b16 [%0], {%1,%2,%3,%4};\n"
               :: "r"(a), "r"(r0), "r"(r1), "r"(r2), "r"(r3) : "memory");
}
template <int BID>
__device__ __forceinline__ void mx8(float* c, const uint32_t* a, uint32_t b0, uint32_t b1, uint32_t sfa, uint32_t sfb) {
  asm("mma.sync.aligned.m16n8k32.row.col.kind::mxf8f6f4.block_scale.scale_vec::1X.f32.e4m3.e4m3.f32.ue8m0 "
      "{%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3}, %10, {%11,0}, %12, {%11,0};\n"
      : "+f"(c[0]), "+f"(c[1]), "+f"(c[2]), "+f"(c[3])
      : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "r"(b0), "r"(b1), "r"(sfa), "n"(BID), "r"(sfb));
}
__device__ __forceinline__ void mf16(float* c, const uint32_t* a, uint32_t b0, uint32_t b1) {
  asm("mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32 {%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};\n"
      : "+f"(c[0]), "+f"(c[1]), "+f"(c[2]), "+f"(c[3]) : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "r"(b0), "r"(b1));
}
#endif

__global__ void __launch_bounds__(256)
quantF16K(const half* __restrict__ src, uint8_t* __restrict__ q8, uint32_t* __restrict__ sf,
          int rows, int rows_pad, int K, unsigned* __restrict__ ovf) {
#if MX8DF12_DEV
  const int nk128 = K >> 7;
  const int w = (int)((blockIdx.x * blockDim.x + threadIdx.x) >> 5);
  const int lane = (int)(threadIdx.x & 31);
  if (w >= rows_pad * nk128) return;
  const int r = w / nk128, kb = w - r * nk128;
  if (r >= rows) {
    if (lane == 0) sf[(size_t)kb * rows_pad + r] = 0x7F7F7F7Fu;
    return;
  }
  const uint2 h4 = *reinterpret_cast<const uint2*>(src + (size_t)r * K + kb * 128 + lane * 4);
  const float2 f0 = __half22float2(*reinterpret_cast<const __half2*>(&h4.x));
  const float2 f1 = __half22float2(*reinterpret_cast<const __half2*>(&h4.y));
  const bool bad = !(isfinite(f0.x) && isfinite(f0.y) && isfinite(f1.x) && isfinite(f1.y));
  float m = fmaxf(fmaxf(fabsf(f0.x), fabsf(f0.y)), fmaxf(fabsf(f1.x), fabsf(f1.y)));
  m = fmaxf(m, __shfl_xor_sync(~0u, m, 1));
  m = fmaxf(m, __shfl_xor_sync(~0u, m, 2));
  m = fmaxf(m, __shfl_xor_sync(~0u, m, 4));
  if (__any_sync(~0u, bad) && lane == 0 && ovf) atomicExch(ovf, 1u);
  const uint32_t code = ue8m0Of(m);
  const float inv = ue8m0Inv(code);
  const uint32_t q = e4x4(f0.x * inv, f0.y * inv, f1.x * inv, f1.y * inv);
  *reinterpret_cast<uint32_t*>(q8 + (size_t)r * K + kb * 128 + lane * 4) = q;
  const uint32_t c0 = __shfl_sync(~0u, code, 0), c1 = __shfl_sync(~0u, code, 8);
  const uint32_t c2 = __shfl_sync(~0u, code, 16), c3 = __shfl_sync(~0u, code, 24);
  if (lane == 0) sf[(size_t)kb * rows_pad + r] = c0 | (c1 << 8) | (c2 << 16) | (c3 << 24);
#else
  (void)src; (void)q8; (void)sf; (void)rows; (void)rows_pad; (void)K; (void)ovf;
#endif
}

__global__ void __launch_bounds__(256)
quantWeightKMK(const half* __restrict__ wInOut, uint8_t* __restrict__ w8, uint32_t* __restrict__ sfW,
               int inK, int outN, int Np, int ldw, int colOff) {
#if MX8DF12_DEV
  const int nk128 = inK >> 7;
  const int idx = (int)(blockIdx.x * blockDim.x + threadIdx.x);
  if (idx >= Np * nk128) return;
  const int n = idx / nk128, kb = idx - n * nk128;
  if (n >= outN) {
    sfW[(size_t)kb * Np + n] = 0x7F7F7F7Fu;
    return;
  }
  uint32_t word = 0u;
  for (int sub = 0; sub < 4; ++sub) {
    const int k0 = kb * 128 + sub * 32;
    float am = 0.f;
    for (int i = 0; i < 32; ++i) am = fmaxf(am, fabsf(__half2float(wInOut[(size_t)(k0 + i) * ldw + colOff + n])));
    const uint32_t code = ue8m0Of(am);
    const float inv = ue8m0Inv(code);
    for (int i = 0; i < 32; ++i)
      w8[(size_t)n * inK + k0 + i] =
          (uint8_t)__nv_cvt_float_to_fp8(__half2float(wInOut[(size_t)(k0 + i) * ldw + colOff + n]) * inv, __NV_SATFINITE, __NV_E4M3);
    word |= code << (8 * sub);
  }
  sfW[(size_t)kb * Np + n] = word;
#else
  (void)wInOut; (void)w8; (void)sfW; (void)inK; (void)outN; (void)Np; (void)ldw; (void)colOff;
#endif
}

__global__ void __launch_bounds__(256)
quantUpSwigluWK(const half* __restrict__ w1, uint8_t* __restrict__ w8, uint32_t* __restrict__ sfW,
                int inK, int I, int Np) {
#if MX8DF12_DEV
  const int outN = 2 * I;
  const int nk128 = inK >> 7;
  const int idx = (int)(blockIdx.x * blockDim.x + threadIdx.x);
  if (idx >= Np * nk128) return;
  const int n = idx / nk128, kb = idx - n * nk128;
  if (n >= outN) {
    sfW[(size_t)kb * Np + n] = 0x7F7F7F7Fu;
    return;
  }
  const int ob = n >> 6, isB = (n >> 5) & 1, r32 = n & 31;
  const int srcCol = isB * I + ob * 32 + r32;
  uint32_t word = 0u;
  for (int sub = 0; sub < 4; ++sub) {
    const int k0 = kb * 128 + sub * 32;
    float am = 0.f;
    for (int i = 0; i < 32; ++i) am = fmaxf(am, fabsf(__half2float(w1[(size_t)(k0 + i) * outN + srcCol])));
    const uint32_t code = ue8m0Of(am);
    const float inv = ue8m0Inv(code);
    for (int i = 0; i < 32; ++i)
      w8[(size_t)n * inK + k0 + i] =
          (uint8_t)__nv_cvt_float_to_fp8(__half2float(w1[(size_t)(k0 + i) * outN + srcCol]) * inv, __NV_SATFINITE, __NV_E4M3);
    word |= code << (8 * sub);
  }
  sfW[(size_t)kb * Np + n] = word;
#else
  (void)w1; (void)w8; (void)sfW; (void)inK; (void)I; (void)Np;
#endif
}

// The K loop of the 64-wide tiles goes 128 at a time, a scale's word: its four byte selectors are constants, and 28 to 38 registers fewer
#ifndef LF_MX8_LOOP128
#define LF_MX8_LOOP128 1     // 0: 64 at a time
#endif
template <int BM, int BN, int BK, int ST>
constexpr size_t gemmSmem() { return (size_t)(8 * BK) + (size_t)ST * (BM + BN) * BK + 2 * ST * 8; }

// F16: the same tiles on f16 operands, K and BK in bytes, f32 sums in K order (cuBLAS's f16 GEMM to the bit); no scales, ovf not read
template <int BM, int BN, int BK, int WM_W, int WN_W, int ST, int MINB, int GRP, bool F16 = false>
__global__ void __launch_bounds__(WM_W * WN_W * 32, MINB)
mx8DiffGemmK(const __grid_constant__ CUtensorMap tmA, const __grid_constant__ CUtensorMap tmB,
             const uint32_t* __restrict__ sfA, const uint32_t* __restrict__ sfB,
             half* __restrict__ Y, int M, int N, int K, int Mp, int Np, int ldy, float alpha, unsigned* __restrict__ ovf) {
#if MX8DF12_DEV
  static_assert(BK == 64 || BK == 128, "BK 64 or 128");
  constexpr int NW = WM_W * WN_W, WM = BM / WM_W, WN = BN / WN_W, MT = WM / 16, NT = WN / 8, KS = BK / 32;
  constexpr int A_BYTES = BM * BK, B_BYTES = BN * BK, STG = A_BYTES + B_BYTES;
  constexpr int PITCH = WN * 2 + 16;
  constexpr uint32_t ALIGN = (uint32_t)(8 * BK);
  static_assert(NT % 2 == 0 && WM % 16 == 0 && NW * WM * PITCH <= ST * STG, "tile/epilogue layout");
  extern __shared__ __align__(1024) uint8_t smraw[];
  const uint32_t s0 = su(smraw);
  const uint32_t pad = (ALIGN - (s0 & (ALIGN - 1u))) & (ALIGN - 1u);
  const uint32_t sbase = s0 + pad;
  uint8_t* sg = smraw + pad;
  const uint32_t bars = sbase + (uint32_t)(ST * STG);
  const int tid = (int)threadIdx.x, warp = tid >> 5, lane = tid & 31, g = lane >> 2;
  const int wm = warp / WN_W, wn = warp % WN_W;
  const int gridM = (M + BM - 1) / BM, gridN = (N + BN - 1) / BN;
  const int lin = (int)blockIdx.x;
  const int grpTiles = GRP * gridN;
  const int grpId = lin / grpTiles, grpRem = lin - grpId * grpTiles;
  const int mStart = grpId * GRP, mSpan = min(GRP, gridM - mStart);
  const int bm = mStart + (grpRem % mSpan), bn = grpRem / mSpan;
  const int m0 = bm * BM, n0 = bn * BN;
  const int nk = K / BK;
  if (tid == 0) {
    for (int s = 0; s < ST; ++s) { mb_init(bars + 8 * s, 1); mb_init(bars + 8 * (ST + s), NW); }
    asm volatile("fence.mbarrier_init.release.cluster;\n" ::: "memory");
  }
  __syncthreads();
  auto issue = [&](int kt) {
    const int s = kt % ST;
    const uint32_t st = sbase + (uint32_t)(s * STG), fb = bars + (uint32_t)(8 * s);
    mb_expect(fb, STG);
    tma2(st, &tmA, fb, kt * BK, m0);
    tma2(st + A_BYTES, &tmB, fb, kt * BK, n0);
  };
  if (tid == 0) {
#pragma unroll
    for (int kt = 0; kt < ST; ++kt) if (kt < nk) issue(kt);
  }
  uint32_t sA[MT], sB[NT], sA_next[MT], sB_next[NT];
  const int rA_base = m0 + wm * WM + g + ((lane & 1) << 3);
  const int rB_base = n0 + wn * WN + g;
  auto loadSF = [&](int kb, uint32_t* dstA, uint32_t* dstB) {
    const uint32_t* pA = sfA + (size_t)kb * Mp + rA_base;
    const uint32_t* pB = sfB + (size_t)kb * Np + rB_base;
#pragma unroll
    for (int mt = 0; mt < MT; ++mt) dstA[mt] = __ldg(pA + mt * 16);
#pragma unroll
    for (int nt = 0; nt < NT; ++nt) dstB[nt] = __ldg(pB + nt * 8);
  };
  if constexpr (!F16) loadSF(0, sA, sB);
  const int nk128 = K >> 7;
  if constexpr (!F16) if (1 < nk128) loadSF(1, sA_next, sB_next);

  float af[MT][NT][4];
#pragma unroll
  for (int i = 0; i < MT; ++i)
#pragma unroll
    for (int j = 0; j < NT; ++j) af[i][j][0] = af[i][j][1] = af[i][j][2] = af[i][j][3] = 0.f;

  auto offA = [&](int mt, int kk) -> uint32_t {
    const int row = wm * WM + mt * 16 + ((lane >> 3) & 1) * 8 + (lane & 7);
    const int ch = kk * 2 + (lane >> 4);
    if constexpr (BK == 128) return (uint32_t)(row * 128 + ((ch ^ (row & 7)) << 4));
    else                     return (uint32_t)(row * 64  + ((ch ^ ((row >> 1) & 3)) << 4));
  };
  auto offB = [&](int np, int kk) -> uint32_t {
    const int row = wn * WN + np * 8 + (lane >> 4) * 8 + (lane & 7);
    const int ch = kk * 2 + ((lane >> 3) & 1);
    if constexpr (BK == 128) return (uint32_t)(row * 128 + ((ch ^ (row & 7)) << 4));
    else                     return (uint32_t)(row * 64  + ((ch ^ ((row >> 1) & 3)) << 4));
  };

  auto step = [&](int kt, bool upper) {      // (upper, BK 64: the second 64 of a scale's 128)
    const int s = kt % ST;
    if (tid == 0 && kt >= 1 && kt - 1 + ST < nk) {
      mb_wait(bars + 8 * (ST + (kt - 1) % ST), (uint32_t)(((kt - 1) / ST) & 1));
      issue(kt - 1 + ST);
    }
    __syncwarp();
    mb_wait(bars + 8 * s, (uint32_t)((kt / ST) & 1));
    const uint32_t aT = sbase + (uint32_t)(s * STG), bT = aT + A_BYTES;

    uint32_t aReg[2][MT][4], bReg[2][NT][2];
#pragma unroll
    for (int np = 0; np < NT; np += 2) {
      uint32_t r[4]; ldsm4(r, bT + offB(np, 0));
      bReg[0][np][0] = r[0]; bReg[0][np][1] = r[1]; bReg[0][np + 1][0] = r[2]; bReg[0][np + 1][1] = r[3];
    }
#pragma unroll
    for (int mt = 0; mt < MT; ++mt) ldsm4(aReg[0][mt], aT + offA(mt, 0));

#pragma unroll
    for (int kk = 0; kk < KS; ++kk) {
      const int cur = kk & 1, nxt = cur ^ 1;
      if (kk + 1 < KS) {
#pragma unroll
        for (int np = 0; np < NT; np += 2) {
          uint32_t r[4]; ldsm4(r, bT + offB(np, kk + 1));
          bReg[nxt][np][0] = r[0]; bReg[nxt][np][1] = r[1]; bReg[nxt][np + 1][0] = r[2]; bReg[nxt][np + 1][1] = r[3];
        }
#pragma unroll
        for (int mt = 0; mt < MT; ++mt) ldsm4(aReg[nxt][mt], aT + offA(mt, kk + 1));
      }
      if constexpr (F16) {
#pragma unroll
        for (int mt = 0; mt < MT; ++mt)
#pragma unroll
          for (int nt = 0; nt < NT; ++nt) mf16(af[mt][nt], aReg[cur][mt], bReg[cur][nt][0], bReg[cur][nt][1]);
      } else if constexpr (BK == 64) {
        if (!upper) {
#pragma unroll
          for (int mt = 0; mt < MT; ++mt)
#pragma unroll
            for (int nt = 0; nt < NT; ++nt) {
              if (kk == 0) mx8<0>(af[mt][nt], aReg[cur][mt], bReg[cur][nt][0], bReg[cur][nt][1], sA[mt], sB[nt]);
              else         mx8<1>(af[mt][nt], aReg[cur][mt], bReg[cur][nt][0], bReg[cur][nt][1], sA[mt], sB[nt]);
            }
        } else {
#pragma unroll
          for (int mt = 0; mt < MT; ++mt)
#pragma unroll
            for (int nt = 0; nt < NT; ++nt) {
              if (kk == 0) mx8<2>(af[mt][nt], aReg[cur][mt], bReg[cur][nt][0], bReg[cur][nt][1], sA[mt], sB[nt]);
              else         mx8<3>(af[mt][nt], aReg[cur][mt], bReg[cur][nt][0], bReg[cur][nt][1], sA[mt], sB[nt]);
            }
        }
      } else {
#pragma unroll
        for (int mt = 0; mt < MT; ++mt)
#pragma unroll
          for (int nt = 0; nt < NT; ++nt) {
            if      (kk == 0) mx8<0>(af[mt][nt], aReg[cur][mt], bReg[cur][nt][0], bReg[cur][nt][1], sA[mt], sB[nt]);
            else if (kk == 1) mx8<1>(af[mt][nt], aReg[cur][mt], bReg[cur][nt][0], bReg[cur][nt][1], sA[mt], sB[nt]);
            else if (kk == 2) mx8<2>(af[mt][nt], aReg[cur][mt], bReg[cur][nt][0], bReg[cur][nt][1], sA[mt], sB[nt]);
            else              mx8<3>(af[mt][nt], aReg[cur][mt], bReg[cur][nt][0], bReg[cur][nt][1], sA[mt], sB[nt]);
          }
      }
    }
    fence_async_smem();
    __syncwarp();
    if (lane == 0) mb_arrive(bars + 8 * (ST + s));
    const bool advanceSF = BK == 128 || upper;
    if constexpr (!F16) if (advanceSF) {
      const int nextKb = (BK == 128) ? (kt + 1) : ((kt >> 1) + 1);
      if (nextKb < nk128) {
#pragma unroll
        for (int mt = 0; mt < MT; ++mt) sA[mt] = sA_next[mt];
#pragma unroll
        for (int nt = 0; nt < NT; ++nt) sB[nt] = sB_next[nt];
        if (nextKb + 1 < nk128) loadSF(nextKb + 1, sA_next, sB_next);
      }
    }
  };
#if LF_MX8_LOOP128
  for (int kt = 0; kt < nk; kt += BK == 64 ? 2 : 1) {
    step(kt, false);
    if constexpr (BK == 64) step(kt + 1, true);
  }
#else
  for (int kt = 0; kt < nk; ++kt) step(kt, BK == 64 && (kt & 1));
#endif
  uint32_t pk[MT][NT][2];
  bool bad = false;
#pragma unroll
  for (int mt = 0; mt < MT; ++mt) {
    const int r0 = m0 + wm * WM + mt * 16 + g, r1 = r0 + 8;
#pragma unroll
    for (int nt = 0; nt < NT; ++nt) {
      const int c0 = n0 + wn * WN + nt * 8;
      const bool ok0 = (r0 < M && c0 < N), ok1 = (r1 < M && c0 < N);
      const float x0 = af[mt][nt][0] * alpha, y0 = af[mt][nt][1] * alpha;
      const float x1 = af[mt][nt][2] * alpha, y1 = af[mt][nt][3] * alpha;
      const __half2 h0 = __floats2half2_rn(x0, y0), h1 = __floats2half2_rn(x1, y1);
      uint32_t u0, u1; memcpy(&u0, &h0, 4); memcpy(&u1, &h1, 4);
      if (ok0) bad |= ((u0 & 0x7C00u) == 0x7C00u) || ((u0 & 0x7C000000u) == 0x7C000000u);
      if (ok1) bad |= ((u1 & 0x7C00u) == 0x7C00u) || ((u1 & 0x7C000000u) == 0x7C000000u);
      pk[mt][nt][0] = u0; pk[mt][nt][1] = u1;
    }
  }
  if constexpr (!F16) if (__any_sync(~0u, bad) && lane == 0 && ovf) atomicExch(ovf, 1u);
  __syncthreads();
  const uint32_t sw = sbase + (uint32_t)(warp * WM * PITCH);
#pragma unroll
  for (int mt = 0; mt < MT; ++mt)
#pragma unroll
    for (int np = 0; np < NT; np += 2) {
      const int mi = lane >> 3, row = mt * 16 + (mi & 1) * 8 + (lane & 7), cb = (np * 8 + (mi >> 1) * 8) * 2;
      stsm4(sw + (uint32_t)(row * PITCH + cb), pk[mt][np][0], pk[mt][np][1], pk[mt][np + 1][0], pk[mt][np + 1][1]);
    }
  __syncwarp();
  constexpr int CPR = WN / 8;
  for (int i = lane; i < WM * CPR; i += 32) {
    const int r = i / CPR, c = i % CPR, m = m0 + wm * WM + r, n = n0 + wn * WN + c * 8;
    if (m < M && n < N) {
      const uint4 v = *reinterpret_cast<const uint4*>(sg + warp * WM * PITCH + r * PITCH + c * 16);
      *reinterpret_cast<uint4*>(Y + (size_t)m * ldy + n) = v;
    }
  }
#else
  (void)tmA; (void)tmB; (void)sfA; (void)sfB; (void)Y; (void)M; (void)N; (void)K; (void)Mp; (void)Np; (void)ldy; (void)alpha; (void)ovf;
#endif
}

template <int BM, int BK, int WM_W, int ST, int MINB, int GRP>
__global__ void __launch_bounds__(WM_W * 2 * 32, MINB)
mx8UpSwigluK(const __grid_constant__ CUtensorMap tmA, const __grid_constant__ CUtensorMap tmB,
             const uint32_t* __restrict__ sfA, const uint32_t* __restrict__ sfB,
             uint8_t* __restrict__ G8, uint32_t* __restrict__ sfG,
             int M, int I, int K, int Mp, int Np, unsigned* __restrict__ ovf) {
#if MX8DF12_DEV
  static_assert(BK == 64 || BK == 128, "BK 64 or 128");
  constexpr int BN = 128, WN_W = 2, NW = WM_W * WN_W, WM = BM / WM_W, WN = 64, MT = WM / 16, NT = 8, KS = BK / 32;
  constexpr int A_BYTES = BM * BK, B_BYTES = BN * BK, STG = A_BYTES + B_BYTES;
  constexpr int EPITCH = 48;
  constexpr uint32_t ALIGN = (uint32_t)(8 * BK);
  static_assert(WM % 16 == 0 && NW * WM * EPITCH + BM * 2 <= ST * STG, "epilogue fits in SMEM");
  extern __shared__ __align__(1024) uint8_t smraw[];
  const uint32_t s0 = su(smraw);
  const uint32_t pad = (ALIGN - (s0 & (ALIGN - 1u))) & (ALIGN - 1u);
  const uint32_t sbase = s0 + pad;
  uint8_t* sg = smraw + pad;
  const uint32_t bars = sbase + (uint32_t)(ST * STG);
  const int tid = (int)threadIdx.x, warp = tid >> 5, lane = tid & 31, g = lane >> 2, t = lane & 3;
  const int wm = warp >> 1, wn = warp & 1;
  constexpr bool RAG = 128 % BM != 0;      // (a tile of 96 rows: the last may end past Mp, the end of the scales)
  const int gridM = RAG ? (M + BM - 1) / BM : Mp / BM, gridN = I / 64;
  const int lin = (int)blockIdx.x;
  const int grpTiles = GRP * gridN;
  const int grpId = lin / grpTiles, grpRem = lin - grpId * grpTiles;
  const int mStart = grpId * GRP, mSpan = min(GRP, gridM - mStart);
  const int bm = mStart + (grpRem % mSpan), bn = grpRem / mSpan;
  const int m0 = bm * BM, n0 = bn * BN;
  const int nk = K / BK;
  if (tid == 0) {
    for (int s = 0; s < ST; ++s) { mb_init(bars + 8 * s, 1); mb_init(bars + 8 * (ST + s), NW); }
    asm volatile("fence.mbarrier_init.release.cluster;\n" ::: "memory");
  }
  __syncthreads();
  auto issue = [&](int kt) {
    const int s = kt % ST;
    const uint32_t st = sbase + (uint32_t)(s * STG), fb = bars + (uint32_t)(8 * s);
    mb_expect(fb, STG);
    tma2(st, &tmA, fb, kt * BK, m0);
    tma2(st + A_BYTES, &tmB, fb, kt * BK, n0);
  };
  if (tid == 0) {
#pragma unroll
    for (int kt = 0; kt < ST; ++kt) if (kt < nk) issue(kt);
  }
  uint32_t sA[MT], sB[NT], sA_next[MT], sB_next[NT];
  const int rA_base = m0 + wm * WM + g + ((lane & 1) << 3);
  const int rB_base = n0 + wn * WN + g;
  auto loadSF = [&](int kb, uint32_t* dstA, uint32_t* dstB) {
    const uint32_t* pA = sfA + (size_t)kb * Mp;
    const uint32_t* pB = sfB + (size_t)kb * Np + rB_base;
#pragma unroll
    for (int mt = 0; mt < MT; ++mt) dstA[mt] = __ldg(pA + (RAG ? min(rA_base + mt * 16, Mp - 1) : rA_base + mt * 16));
#pragma unroll
    for (int nt = 0; nt < NT; ++nt) dstB[nt] = __ldg(pB + nt * 8);
  };
  loadSF(0, sA, sB);
  const int nk128 = K >> 7;
  if (1 < nk128) loadSF(1, sA_next, sB_next);

  float af[MT][NT][4];
#pragma unroll
  for (int i = 0; i < MT; ++i)
#pragma unroll
    for (int j = 0; j < NT; ++j) af[i][j][0] = af[i][j][1] = af[i][j][2] = af[i][j][3] = 0.f;

  auto offA = [&](int mt, int kk) -> uint32_t {
    const int row = wm * WM + mt * 16 + ((lane >> 3) & 1) * 8 + (lane & 7);
    const int ch = kk * 2 + (lane >> 4);
    if constexpr (BK == 128) return (uint32_t)(row * 128 + ((ch ^ (row & 7)) << 4));
    else                     return (uint32_t)(row * 64  + ((ch ^ ((row >> 1) & 3)) << 4));
  };
  auto offB = [&](int np, int kk) -> uint32_t {
    const int row = wn * WN + np * 8 + (lane >> 4) * 8 + (lane & 7);
    const int ch = kk * 2 + ((lane >> 3) & 1);
    if constexpr (BK == 128) return (uint32_t)(row * 128 + ((ch ^ (row & 7)) << 4));
    else                     return (uint32_t)(row * 64  + ((ch ^ ((row >> 1) & 3)) << 4));
  };

  auto step = [&](int kt, bool upper) {      // (upper, BK 64: the second 64 of a scale's 128)
    const int s = kt % ST;
    if (tid == 0 && kt >= 1 && kt - 1 + ST < nk) {
      mb_wait(bars + 8 * (ST + (kt - 1) % ST), (uint32_t)(((kt - 1) / ST) & 1));
      issue(kt - 1 + ST);
    }
    __syncwarp();
    mb_wait(bars + 8 * s, (uint32_t)((kt / ST) & 1));
    const uint32_t aT = sbase + (uint32_t)(s * STG), bT = aT + A_BYTES;

    uint32_t aReg[2][MT][4], bReg[2][NT][2];
#pragma unroll
    for (int np = 0; np < NT; np += 2) {
      uint32_t r[4]; ldsm4(r, bT + offB(np, 0));
      bReg[0][np][0] = r[0]; bReg[0][np][1] = r[1]; bReg[0][np + 1][0] = r[2]; bReg[0][np + 1][1] = r[3];
    }
#pragma unroll
    for (int mt = 0; mt < MT; ++mt) ldsm4(aReg[0][mt], aT + offA(mt, 0));

#pragma unroll
    for (int kk = 0; kk < KS; ++kk) {
      const int cur = kk & 1, nxt = cur ^ 1;
      if (kk + 1 < KS) {
#pragma unroll
        for (int np = 0; np < NT; np += 2) {
          uint32_t r[4]; ldsm4(r, bT + offB(np, kk + 1));
          bReg[nxt][np][0] = r[0]; bReg[nxt][np][1] = r[1]; bReg[nxt][np + 1][0] = r[2]; bReg[nxt][np + 1][1] = r[3];
        }
#pragma unroll
        for (int mt = 0; mt < MT; ++mt) ldsm4(aReg[nxt][mt], aT + offA(mt, kk + 1));
      }
      if constexpr (BK == 64) {
        if (!upper) {
#pragma unroll
          for (int mt = 0; mt < MT; ++mt)
#pragma unroll
            for (int nt = 0; nt < NT; ++nt) {
              if (kk == 0) mx8<0>(af[mt][nt], aReg[cur][mt], bReg[cur][nt][0], bReg[cur][nt][1], sA[mt], sB[nt]);
              else         mx8<1>(af[mt][nt], aReg[cur][mt], bReg[cur][nt][0], bReg[cur][nt][1], sA[mt], sB[nt]);
            }
        } else {
#pragma unroll
          for (int mt = 0; mt < MT; ++mt)
#pragma unroll
            for (int nt = 0; nt < NT; ++nt) {
              if (kk == 0) mx8<2>(af[mt][nt], aReg[cur][mt], bReg[cur][nt][0], bReg[cur][nt][1], sA[mt], sB[nt]);
              else         mx8<3>(af[mt][nt], aReg[cur][mt], bReg[cur][nt][0], bReg[cur][nt][1], sA[mt], sB[nt]);
            }
        }
      } else {
#pragma unroll
        for (int mt = 0; mt < MT; ++mt)
#pragma unroll
          for (int nt = 0; nt < NT; ++nt) {
            if      (kk == 0) mx8<0>(af[mt][nt], aReg[cur][mt], bReg[cur][nt][0], bReg[cur][nt][1], sA[mt], sB[nt]);
            else if (kk == 1) mx8<1>(af[mt][nt], aReg[cur][mt], bReg[cur][nt][0], bReg[cur][nt][1], sA[mt], sB[nt]);
            else if (kk == 2) mx8<2>(af[mt][nt], aReg[cur][mt], bReg[cur][nt][0], bReg[cur][nt][1], sA[mt], sB[nt]);
            else              mx8<3>(af[mt][nt], aReg[cur][mt], bReg[cur][nt][0], bReg[cur][nt][1], sA[mt], sB[nt]);
          }
      }
    }
    fence_async_smem();
    __syncwarp();
    if (lane == 0) mb_arrive(bars + 8 * (ST + s));
    const bool advanceSF = BK == 128 || upper;
    if (advanceSF) {
      const int nextKb = (BK == 128) ? (kt + 1) : ((kt >> 1) + 1);
      if (nextKb < nk128) {
#pragma unroll
        for (int mt = 0; mt < MT; ++mt) sA[mt] = sA_next[mt];
#pragma unroll
        for (int nt = 0; nt < NT; ++nt) sB[nt] = sB_next[nt];
        if (nextKb + 1 < nk128) loadSF(nextKb + 1, sA_next, sB_next);
      }
    }
  };
#if LF_MX8_LOOP128
  for (int kt = 0; kt < nk; kt += BK == 64 ? 2 : 1) {
    step(kt, false);
    if constexpr (BK == 64) step(kt + 1, true);
  }
#else
  for (int kt = 0; kt < nk; ++kt) step(kt, BK == 64 && (kt & 1));
#endif

  __syncthreads();
  uint8_t* ew = sg + warp * WM * EPITCH;
  uint8_t* sScale = sg + NW * WM * EPITCH;
  const int colBase0 = ((t & 1) << 3) | ((t & 2) << 1);
  bool bad = false;

#pragma unroll
  for (int mt = 0; mt < MT; ++mt) {
    float mlo = 0.f, mhi = 0.f;
    bool nfLo = false, nfHi = false;
#pragma unroll
    for (int k = 0; k < 4; ++k) {
      const float v0 = siluT(af[mt][k][0]) * af[mt][k + 4][0];
      const float v1 = siluT(af[mt][k][1]) * af[mt][k + 4][1];
      const float v2 = siluT(af[mt][k][2]) * af[mt][k + 4][2];
      const float v3 = siluT(af[mt][k][3]) * af[mt][k + 4][3];
      af[mt][k][0] = v0; af[mt][k][1] = v1; af[mt][k][2] = v2; af[mt][k][3] = v3;
      nfLo |= !(isfinite(v0) && isfinite(v1));
      nfHi |= !(isfinite(v2) && isfinite(v3));
      mlo = fmaxf(mlo, fmaxf(fabsf(v0), fabsf(v1)));
      mhi = fmaxf(mhi, fmaxf(fabsf(v2), fabsf(v3)));
    }
    mlo = fmaxf(mlo, __shfl_xor_sync(~0u, mlo, 1));
    mlo = fmaxf(mlo, __shfl_xor_sync(~0u, mlo, 2));
    mhi = fmaxf(mhi, __shfl_xor_sync(~0u, mhi, 1));
    mhi = fmaxf(mhi, __shfl_xor_sync(~0u, mhi, 2));
    const int rl0 = mt * 16 + g, rl1 = rl0 + 8;
    const int gr0 = m0 + wm * WM + rl0, gr1 = m0 + wm * WM + rl1;
    if (gr0 < M) bad |= nfLo;
    if (gr1 < M) bad |= nfHi;
    const uint32_t clo = (gr0 < M) ? ue8m0Of(mlo) : 127u;
    const uint32_t chi = (gr1 < M) ? ue8m0Of(mhi) : 127u;
    const float ilo = ue8m0Inv(clo), ihi = ue8m0Inv(chi);
    if (t == 0) {
      sScale[(wm * WM + rl0) * 2 + wn] = (uint8_t)clo;
      sScale[(wm * WM + rl1) * 2 + wn] = (uint8_t)chi;
    }
    auto storeRow = [&](int rl, int sub, float inv) {
      const uint32_t q0 = e4x2(af[mt][0][sub] * inv, af[mt][0][sub + 1] * inv);
      const uint32_t q1 = e4x2(af[mt][1][sub] * inv, af[mt][1][sub + 1] * inv);
      const uint32_t q2 = e4x2(af[mt][2][sub] * inv, af[mt][2][sub + 1] * inv);
      const uint32_t q3 = e4x2(af[mt][3][sub] * inv, af[mt][3][sub + 1] * inv);
      const uint32_t p01 = __shfl_xor_sync(~0u, (t & 1) ? q0 : q1, 1);
      const uint32_t p23 = __shfl_xor_sync(~0u, (t & 1) ? q2 : q3, 1);
      const uint32_t w0 = (t & 1) ? (p01 | (q1 << 16)) : (q0 | (p01 << 16));
      const uint32_t w1 = (t & 1) ? (p23 | (q3 << 16)) : (q2 | (p23 << 16));
      *reinterpret_cast<uint32_t*>(ew + rl * EPITCH + colBase0)      = w0;
      *reinterpret_cast<uint32_t*>(ew + rl * EPITCH + colBase0 + 16) = w1;
    };
    storeRow(rl0, 0, ilo);
    storeRow(rl1, 2, ihi);
  }
  if (__any_sync(~0u, bad) && lane == 0 && ovf) atomicExch(ovf, 1u);
  __syncwarp();
  const int outCol0 = bn * 64 + wn * 32;
  for (int i = lane; i < WM * 2; i += 32) {
    const int r = i >> 1, c16 = i & 1;
    const int m = m0 + wm * WM + r;
    if (m < M) {
      const uint4 v = *reinterpret_cast<const uint4*>(ew + r * EPITCH + c16 * 16);
      *reinterpret_cast<uint4*>(G8 + (size_t)m * I + outCol0 + c16 * 16) = v;
    }
  }
  __syncthreads();
  uint16_t* sfG16 = reinterpret_cast<uint16_t*>(sfG + (size_t)(bn >> 1) * Mp);
  const int nr = RAG && m0 + BM >= M ? Mp - m0 : BM;      // (the last tile: up to the padded row count, neutral past its own rows)
  for (int r = tid; r < nr; r += NW * 32) {
    const uint16_t pair = r >= BM ? (uint16_t)0x7F7Fu : (uint16_t)((uint16_t)sScale[r * 2] | ((uint16_t)sScale[r * 2 + 1] << 8));
    sfG16[(size_t)(m0 + r) * 2 + (bn & 1)] = pair;
  }
#else
  (void)tmA; (void)tmB; (void)sfA; (void)sfB; (void)G8; (void)sfG; (void)M; (void)I; (void)K; (void)Mp; (void)Np; (void)ovf;
#endif
}

static constexpr size_t SM_2CTA = gemmSmem<128, 128, 64, 3>();           // 49,712 B <= 50,176 B (2 CTAs/SM)
static constexpr size_t SM_BK128 = gemmSmem<128, 128, 128, 3>();         // 99,376 B <= 101,376 B (1 CTA/SM)
static_assert(SM_2CTA <= 50176 && SM_BK128 <= 101376, "sm_120 smem budget");

// Blocks fill the SMs in waves, so a product whose last wave is mostly empty takes the tile that fits. Measured on 70 SMs (RTX PRO 4000).
#ifndef LF_MX8_DOWN12
#define LF_MX8_DOWN12 1      // 0: launchGemm's 128 x 128 tiles alone
#endif
#ifndef LF_MX8_UP12
#define LF_MX8_UP12 1        // 0: launchUpSwiglu's 128 x 128 tiles alone
#endif
static bool sms70() {
  static const bool on = [] { int d = 0, n = 0; return cudaGetDevice(&d) == cudaSuccess && cudaDeviceGetAttribute(&n, cudaDevAttrMultiProcessorCount, d) == cudaSuccess && n == 70; }();
  return on;
}
// a product's cost on 70 SMs: `one` a wave of a block an SM; with two blocks an SM `two` a full wave of 140 and `half` a last one of 70 or fewer
static int waveCost(int tiles, int one) { return (tiles + 69) / 70 * one; }
static int pairCost(int tiles, int two, int half) { const int w = (tiles + 69) / 70; return w / 2 * two + w % 2 * half; }

static bool encode2D(CUtensorMap* m, const void* p, int K, int rows, uint32_t boxK, uint32_t boxR) {
  auto fn = lf_tu::tmaEncoder();
  if (!fn) return false;
  const cuuint64_t dim[2] = {(uint64_t)K, (uint64_t)rows}, st[1] = {(uint64_t)K};
  const cuuint32_t box[2] = {boxK, boxR}, es[2] = {1, 1};
  const CUtensorMapSwizzle sw = (boxK == 128) ? CU_TENSOR_MAP_SWIZZLE_128B : CU_TENSOR_MAP_SWIZZLE_64B;
  return fn(m, CU_TENSOR_MAP_DATA_TYPE_UINT8, 2, const_cast<void*>(p), dim, st, box, es,
            CU_TENSOR_MAP_INTERLEAVE_NONE, sw, CU_TENSOR_MAP_L2_PROMOTION_L2_128B, CU_TENSOR_MAP_FLOAT_OOB_FILL_NONE) == CUDA_SUCCESS;
}

bool ready() {
  cudaFuncAttributes p{}, a{};
  if (cudaFuncGetAttributes(&p, mx8df12ProbeK) != cudaSuccess || p.maxThreadsPerBlock != 32) {
    (void)cudaGetLastError();
    return false;
  }
  if (!lf_tu::tmaEncoder()) return false;
  auto g2 = mx8DiffGemmK<128, 128, 64, 2, 2, 3, 2, 4>;
  auto g1 = mx8DiffGemmK<128, 128, 128, 2, 4, 3, 1, 4>;
#if LF_MX8_DOWN12
  if (cudaFuncSetAttribute(mx8DiffGemmK<128, 96, 128, 4, 2, 3, 1, 4>, cudaFuncAttributeMaxDynamicSharedMemorySize, (int)gemmSmem<128, 96, 128, 3>()) != cudaSuccess ||
      cudaFuncSetAttribute(mx8DiffGemmK<128, 96, 64, 2, 2, 3, 2, 4>, cudaFuncAttributeMaxDynamicSharedMemorySize, (int)gemmSmem<128, 96, 64, 3>()) != cudaSuccess) {
    (void)cudaGetLastError();
    return false;
  }
#endif
#if LF_MX8_UP12
  if (cudaFuncSetAttribute(mx8UpSwigluK<96, 64, 2, 3, 2, 4>, cudaFuncAttributeMaxDynamicSharedMemorySize, (int)gemmSmem<96, 128, 64, 3>()) != cudaSuccess) {
    (void)cudaGetLastError();
    return false;
  }
#endif
  auto u2 = mx8UpSwigluK<128, 64, 2, 3, 2, 4>;
  auto u1 = mx8UpSwigluK<128, 128, 4, 3, 1, 4>;
  if (cudaFuncGetAttributes(&a, g2) != cudaSuccess || cudaFuncGetAttributes(&a, g1) != cudaSuccess ||
      cudaFuncGetAttributes(&a, u2) != cudaSuccess || cudaFuncGetAttributes(&a, u1) != cudaSuccess) {
    (void)cudaGetLastError();
    return false;
  }
  if (cudaFuncSetAttribute(g2, cudaFuncAttributeMaxDynamicSharedMemorySize, (int)SM_2CTA) != cudaSuccess ||
      cudaFuncSetAttribute(g1, cudaFuncAttributeMaxDynamicSharedMemorySize, (int)SM_BK128) != cudaSuccess ||
      cudaFuncSetAttribute(u2, cudaFuncAttributeMaxDynamicSharedMemorySize, (int)SM_2CTA) != cudaSuccess ||
      cudaFuncSetAttribute(u1, cudaFuncAttributeMaxDynamicSharedMemorySize, (int)SM_BK128) != cudaSuccess) {
    (void)cudaGetLastError();
    return false;
  }
  return true;
}

void quantF16(const half* src, uint8_t* q8, uint32_t* sf, int rows, int rows_pad, int K, unsigned* ovf, cudaStream_t stream) {
  const int totalW = rows_pad * (K >> 7);
  if (totalW <= 0) return;
  quantF16K<<<(unsigned)((totalW + 7) / 8), 256, 0, stream>>>(src, q8, sf, rows, rows_pad, K, ovf);
}

void quantWeightKM(const half* wInOut, uint8_t* w8, uint32_t* sfW, int inK, int outN, int Np, int ldw, int colOff, cudaStream_t stream) {
  const int total = Np * (inK >> 7);
  if (total <= 0) return;
  quantWeightKMK<<<(unsigned)((total + 255) / 256), 256, 0, stream>>>(wInOut, w8, sfW, inK, outN, Np, ldw, colOff);
}

void quantUpSwigluW(const half* w1, uint8_t* w8, uint32_t* sfW, int inK, int I, int Np, cudaStream_t stream) {
  const int total = Np * (inK >> 7);
  if (total <= 0) return;
  quantUpSwigluWK<<<(unsigned)((total + 255) / 256), 256, 0, stream>>>(w1, w8, sfW, inK, I, Np);
}

bool launchGemm(const uint8_t* x8, const uint32_t* sfX, const uint8_t* w8, const uint32_t* sfW,
                half* Y, int M, int N, int K, int Mp, int Np, int ldy, float alpha, unsigned* ovf, cudaStream_t stream) {
  // Microbench-proven optimal split (Job 6874): 2-CTA BK64 for large grids (tiles >= 256: 584 TF @ L=1400),
  // 8-warp BK128 for small grids (L=400 Down/Out/VG: 335 TF beats 64x128 & 2-CTA!).
  const int tiles = ((M + 127) / 128) * ((N + 127) / 128);
  bool use2cta = tiles >= 256;
  CUtensorMap tmA, tmB;
#if LF_MX8_DOWN12
  // The transition's down product, 1,536 -> 768, 236 to 7,000 rows: 9 to 20% less where the rule leaves today's tile, never more. 96
  // columns for 128 where that saves a wave: one block an SM (200 tokens: 64 of them for 48) or two (400 tokens: 128 in one wave of 140)
  if (N == 768 && K == 1536 && sms70()) {
    const int t96 = (M + 127) / 128 * (N / 96), one128 = waveCost(tiles, 22), two128 = pairCost(tiles, 42, 25);
    const int one96 = waveCost(t96, 19), two96 = pairCost(t96, 32, 26), best = std::min({one128, two128, one96, two96});
    if (best == one96 || best == two96) {
      const bool two = best != one96;
      const uint32_t k = two ? 64u : 128u;
      if (!encode2D(&tmA, x8, K, M, k, 128u) || !encode2D(&tmB, w8, K, N, k, 96u)) return false;
      if (two) mx8DiffGemmK<128, 96, 64, 2, 2, 3, 2, 4><<<(unsigned)t96, 128, gemmSmem<128, 96, 64, 3>(), stream>>>(
          tmA, tmB, sfX, sfW, Y, M, N, K, Mp, Np, ldy, alpha, ovf);
      else mx8DiffGemmK<128, 96, 128, 4, 2, 3, 1, 4><<<(unsigned)t96, 256, gemmSmem<128, 96, 128, 3>(), stream>>>(
          tmA, tmB, sfX, sfW, Y, M, N, K, Mp, Np, ldy, alpha, ovf);
      return true;
    }
    use2cta = best == two128;
  }
#endif
  const uint32_t boxK = use2cta ? 64u : 128u;
  if (!encode2D(&tmA, x8, K, M, boxK, 128u) || !encode2D(&tmB, w8, K, N, boxK, 128u)) return false;
  if (use2cta) {
    mx8DiffGemmK<128, 128, 64, 2, 2, 3, 2, 4><<<(unsigned)tiles, 128, SM_2CTA, stream>>>(
        tmA, tmB, sfX, sfW, Y, M, N, K, Mp, Np, ldy, alpha, ovf);
  } else {
    mx8DiffGemmK<128, 128, 128, 2, 4, 3, 1, 4><<<(unsigned)tiles, 256, SM_BK128, stream>>>(
        tmA, tmB, sfX, sfW, Y, M, N, K, Mp, Np, ldy, alpha, ovf);
  }
  return true;
}

#if LF_DT_QKV12
// 0: cuBLASLt's tile. Tiles of 128 x 192 (costs of a wave: 147 for cuBLASLt's 100 at 128 x 128 and 180 at 256 x 128) or, from 2,800 rows, 128 x 256
static int qkv16Cols(int M, int N, int K) {
  if (N != 3072 || K != 768 || M < 256 || M > 7100 || !sms70()) return 0;
  const int m = (M + 127) / 128, own = std::min(waveCost(m * 24, 100), waveCost(m * 12, 180));
  if (M > 2800) return waveCost(m * 12, 177) <= waveCost(m * 24, 100) ? 256 : 0;
  return waveCost(m * 16, 147) < own ? 192 : 0;
}
static bool out16(int M, int N, int K) { return LF_DT_OUT12 && N == 768 && K == 768 && M > 704 && M <= 1056 && sms70(); }
bool takesQkv16(int M, int N, int K) {
  if (!out16(M, N, K) && !qkv16Cols(M, N, K)) return false;
  static const bool ok = ready() &&
#if LF_DT_OUT12
      cudaFuncSetAttribute(mx8DiffGemmK<96, 128, 128, 2, 4, 3, 1, 4, true>, cudaFuncAttributeMaxDynamicSharedMemorySize, (int)gemmSmem<96, 128, 128, 3>()) == cudaSuccess &&
#endif
      cudaFuncSetAttribute(mx8DiffGemmK<128, 192, 128, 2, 4, 2, 1, 4, true>, cudaFuncAttributeMaxDynamicSharedMemorySize, (int)gemmSmem<128, 192, 128, 2>()) == cudaSuccess &&
      cudaFuncSetAttribute(mx8DiffGemmK<128, 256, 128, 2, 4, 2, 1, 4, true>, cudaFuncAttributeMaxDynamicSharedMemorySize, (int)gemmSmem<128, 256, 128, 2>()) == cudaSuccess;
  return ok;
}
bool launchQkv16(const half* x, const half* wt, half* y, int M, int N, int K, cudaStream_t stream) {
  CUtensorMap tmA, tmB;
#if LF_DT_OUT12
  if (out16(M, N, K)) {
    if (!encode2D(&tmA, x, 2 * K, M, 128u, 96u) || !encode2D(&tmB, wt, 2 * K, N, 128u, 128u)) return false;
    mx8DiffGemmK<96, 128, 128, 2, 4, 3, 1, 4, true><<<(unsigned)((M + 95) / 96 * (N / 128)), 256, gemmSmem<96, 128, 128, 3>(), stream>>>(
        tmA, tmB, nullptr, nullptr, y, M, N, 2 * K, 0, 0, N, 1.f, nullptr);
    return true;
  }
#endif
  const int bn = qkv16Cols(M, N, K), tiles = bn ? (M + 127) / 128 * (N / bn) : 0;
  if (!bn || !encode2D(&tmA, x, 2 * K, M, 128u, 128u) || !encode2D(&tmB, wt, 2 * K, N, 128u, (uint32_t)bn)) return false;
  if (bn == 192) mx8DiffGemmK<128, 192, 128, 2, 4, 2, 1, 4, true><<<(unsigned)tiles, 256, gemmSmem<128, 192, 128, 2>(), stream>>>(
      tmA, tmB, nullptr, nullptr, y, M, N, 2 * K, 0, 0, N, 1.f, nullptr);
  else mx8DiffGemmK<128, 256, 128, 2, 4, 2, 1, 4, true><<<(unsigned)tiles, 256, gemmSmem<128, 256, 128, 2>(), stream>>>(
      tmA, tmB, nullptr, nullptr, y, M, N, 2 * K, 0, 0, N, 1.f, nullptr);
  return true;
}
#endif

bool launchUpSwiglu(const uint8_t* x8, const uint32_t* sfX, const uint8_t* w8, const uint32_t* sfW,
                    uint8_t* G8, uint32_t* sfG, int M, int I, int K, int Mp, int Np, unsigned* ovf, cudaStream_t stream) {
  // Microbench-proven optimal split (Job 6874): 2-CTA BK64 wins BOTH L=400 (384 tiles, 404 TF) & L=1400 (1320 tiles, 581 TF)!
  const int tiles = (Mp / 128) * (I / 64);
  bool use2cta = tiles >= 256;
  CUtensorMap tmA, tmB;
#if LF_MX8_UP12
  // The transition's 768 -> 2 x 1,536, 236 to 7,000 rows: 5% less at 200 tokens (96 rows a tile, two blocks an SM), 12% at 1,200 rows
  // (the chain of two samples at 600: two blocks an SM below 256 tiles too), today's tile where that is the faster one
  if (I == 1536 && K == 768 && sms70()) {
    const int t96 = (M + 95) / 96 * (I / 64), one = waveCost(tiles, 13), two = pairCost(tiles, 22, 17);
    // (96 rows to 1,100 only: at 1,452 to 1,600 they gain 4 to 9% alone, but lose beside another chain of samples)
    if (M <= 1100 && pairCost(t96, 18, 15) < std::min(one, two)) {
      if (!encode2D(&tmA, x8, K, M, 64u, 96u) || !encode2D(&tmB, w8, K, 2 * I, 64u, 128u)) return false;
      mx8UpSwigluK<96, 64, 2, 3, 2, 4><<<(unsigned)t96, 128, gemmSmem<96, 128, 64, 3>(), stream>>>(
          tmA, tmB, sfX, sfW, G8, sfG, M, I, K, Mp, Np, ovf);
      return true;
    }
    use2cta = two < one;
  }
#endif
  const uint32_t boxK = use2cta ? 64u : 128u;
  if (!encode2D(&tmA, x8, K, M, boxK, 128u) || !encode2D(&tmB, w8, K, 2 * I, boxK, 128u)) return false;
  if (use2cta) {
    mx8UpSwigluK<128, 64, 2, 3, 2, 4><<<(unsigned)tiles, 128, SM_2CTA, stream>>>(
        tmA, tmB, sfX, sfW, G8, sfG, M, I, K, Mp, Np, ovf);
  } else {
    mx8UpSwigluK<128, 128, 4, 3, 1, 4><<<(unsigned)tiles, 256, SM_BK128, stream>>>(
        tmA, tmB, sfX, sfW, G8, sfG, M, I, K, Mp, Np, ovf);
  }
  return true;
}
}  // namespace mx8df12
#endif
