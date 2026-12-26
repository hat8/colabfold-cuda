#pragma once
// Separate translation unit for Hopper 4-row x 4-query (4x4) PV_HACC triangle attention kernels.
#include <cuda_fp16.h>
#include <cstdint>
static __device__ __forceinline__ __half2 asH2(uint32_t u) { return *reinterpret_cast<const __half2*>(&u); }
static __device__ __forceinline__ uint32_t asU32(__half2 h) { return *reinterpret_cast<const uint32_t*>(&h); }
static __device__ __forceinline__ uint32_t ex2h2(uint32_t x) {
  uint32_t r; asm("ex2.approx.f16x2 %0, %1;\n" : "=r"(r) : "r"(x)); return r;
}
#include "flash90_kern.cuh"
#include "flash90_long.h"
#include "q16bytes.h"
#include <algorithm>
#include <cstdio>
#include <cstdlib>
#include <map>
#include <tuple>

namespace fl90 {

#if LF_FL90
FL90_DEVI void mmaOL_H4(uint32_t (&l)[2], uint32_t (&d)[8], const uint32_t* a, uint64_t b) {
  asm volatile("wgmma.mma_async.sync.aligned.m64n40k16.f16.f16.f16 "
               "{%0,%1,%2,%3,%4,%5,%6,%7,%8,%9}, {%10,%11,%12,%13}, %14, 1, 1, 1, 1;\n"
               : "+r"(d[0]), "+r"(d[1]), "+r"(d[2]), "+r"(d[3]), "+r"(d[4]), "+r"(d[5]), "+r"(d[6]), "+r"(d[7]),
                 "+r"(l[0]), "+r"(l[1])
               : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "l"(b));
}
FL90_DEVI uint32_t foldBpv8(uint32_t c) {
  uint32_t b;
  asm("fma.rn.f16x2 %0, %1, %2, %3;" : "=r"(b) : "r"(c), "r"(0x80088008u), "r"(0x00400040u));
  return b;
}
FL90_DEVI uint32_t pv8Code(uint32_t s, uint32_t b) {
  uint32_t r;
  asm("fma.rn.relu.f16x2 %0, %1, %2, %3;" : "=r"(r) : "r"(s), "r"(0x00080008u), "r"(b));
  return r;
}
FL90_DEVI uint32_t prmt6420(uint32_t a, uint32_t b) {
  uint32_t r;
  asm("prmt.b32 %0, %1, %2, 0x6420;" : "=r"(r) : "r"(a), "r"(b));
  return r;
}
FL90_DEVI void mmaOL_H8(uint32_t (&l)[2], uint32_t (&d)[8], const uint32_t* a, uint64_t b) {
  asm volatile("wgmma.mma_async.sync.aligned.m64n40k32.f16.e4m3.e4m3 "
               "{%0,%1,%2,%3,%4,%5,%6,%7,%8,%9}, {%10,%11,%12,%13}, %14, 1, 1, 1;\n"
               : "+r"(d[0]), "+r"(d[1]), "+r"(d[2]), "+r"(d[3]), "+r"(d[4]), "+r"(d[5]), "+r"(d[6]), "+r"(d[7]),
                 "+r"(l[0]), "+r"(l[1])
               : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "l"(b));
}
#endif

template <class K>
static void setSmemOnce4(K kernel, bool& ready, size_t bytes) {
  if (!ready) {
    cudaError_t e = cudaFuncSetAttribute(kernel, cudaFuncAttributeMaxDynamicSharedMemorySize, (int)bytes);
    if (e != cudaSuccess) { fprintf(stderr, "flash90_4x4: cudaFuncSetAttribute(%zu) failed: %s\n", bytes, cudaGetErrorString(e)); exit(1); }
    ready = true;
  }
}

struct BalSched {
  int on = 0, P = 0, E = 0, d = 1, L = 1, dPow2 = 0, HA = 0, HB = 0, totS = 0, kvFirst = 1;
};

#ifndef LF_FL_PAIR8_R1
#define LF_FL_PAIR8_R1 1
#endif
#ifndef LF_FL16_HP
#define LF_FL16_HP 1
#endif
#ifndef LF_FL_DIVFREE
#define LF_FL_DIVFREE 1
#endif
#ifndef LF_FL8_4X4_OPT
#define LF_FL8_4X4_OPT 1
#endif
#ifndef LF_FL16_4X4_OPT
#define LF_FL16_4X4_OPT 1
#endif

struct SplitTail {
  int on = 0, K = 0, qHeavy = 0, X = 0, S = 0, unsplitQ = 0, qtp = 0, groups = 0, kvFirst = 1, headPair = 0;
};

static inline SplitTail computeSplitTail(int n, int rows, int heads, int G) {
  SplitTail st{};
  const int qt1 = (n + BQ - 1) / BQ;
  if (qt1 < 16 || (qt1 & 3) != 0 || G <= 0) return st;
  const int qtp = qt1 >> 2, rg4 = (rows + 3) >> 2, groups = rg4 * heads;
  const int items = groups * qtp;
  const int K = items / G, r = items % G;
  if (r <= 0 || 2 * r > G) return st;
  const int j = (4 * r + G - 1) / G;  // 1 (r <= G/4) or 2 (G/4 < r <= G/2)
  const int S = (j == 1) ? (3 * r) : r;
  const int X = r + S;
  const int qHeavy = K + j - 3;
  if (X > G || S > groups || qHeavy < 0) return st;
  st.on = 1; st.K = K; st.qHeavy = qHeavy; st.X = X; st.S = S;
  st.unsplitQ = (groups - S) * qtp; st.qtp = qtp; st.groups = groups;
  return st;
}

static inline int gcdHost(int a, int b) { while (b) { int t = a % b; a = b; b = t; } return a; }

static inline BalSched computeBalSchedGS(int items, int G, int h, int s) {
  static thread_local std::map<std::tuple<int, int, int, int>, BalSched> cache;
  auto key = std::make_tuple(items, G, h, s);
  auto itC = cache.find(key);
  if (itC != cache.end()) return itC->second;
  BalSched bs{};
  const int q = h + s;
  constexpr int w = 3;
  if (h <= 0 || s <= 0 || G <= 0 || items <= G) return cache[key] = bs;
  const int K = items / G, E = items % G;
  if (E <= 0) return cache[key] = bs;
  const int totW = (items / q) * (w * q + h);
  const int W = totW / G, R = totW % G;
  const int Hmin = W - w * (K + 1) + (R >= E ? 1 : 0);
  const int Smin = (w + 1) * K - W - (R > E ? 1 : 0);
  if (Hmin < 0 || Smin < 0) return cache[key] = bs;
  const int cycles = std::min(Hmin / h, Smin / s);
  const int P = q * cycles;
  const int d = gcdHost(G, q);
  const int L = q / d;
  const int rot = (d == 1) ? 0 : (gcdHost(G + 1, q) == 1) ? 1 : (gcdHost(G + 3, q) == 1) ? 3 : 5;
  int oldMax = 0;
  for (int c = 0; c < G; ++c) {
    int ld = 0;
    for (int k = 0;; ++k) {
      const int b = (rot == 0) ? c : ((c + k * rot) % G);
      const int it = b + k * G;
      if (it >= items) break;
      ld += w + ((it % q) < h ? 1 : 0);
    }
    if (ld > oldMax) oldMax = ld;
  }
  const int optMax = W + (R > 0 ? 1 : 0);
  if (oldMax <= optMax) return cache[key] = bs;
  const int J = K - P;
  const int U = W - (w * q + h) * cycles;
  bs.on = 1; bs.P = P; bs.E = E; bs.d = d; bs.L = L; bs.dPow2 = ((d & (d - 1)) == 0) ? 1 : 0;
  bs.HA = (U - w * (J + 1)) * E + std::min(E, R);
  bs.HB = (U - w * J) * (G - E) + std::max(0, R - E);
  bs.totS = items - P * G - bs.HA - bs.HB;
  return cache[key] = bs;
}

static inline BalSched computeBalSched(int n, int items, int G) {
  const int qTiles = (n + BQ - 1) / BQ;
  const int s = (4 - (qTiles & 3)) & 3;
  const int h = (qTiles - 3 * s) / 4;
  return computeBalSchedGS(items, G, h, s);
}

template <class K>
static void launchPdl4(K kernel, dim3 grid, dim3 block, size_t smem, const Params& p, cudaStream_t stream, bool usePdl) {
  if (usePdl) {
    cudaLaunchConfig_t cfg = {};
    cfg.gridDim = grid; cfg.blockDim = block; cfg.dynamicSmemBytes = smem; cfg.stream = stream;
    cudaLaunchAttribute at[1];
    at[0].id = cudaLaunchAttributeProgrammaticStreamSerialization;
    at[0].val.programmaticStreamSerializationAllowed = 1;
    cfg.attrs = at; cfg.numAttrs = 1;
    cudaError_t e = cudaLaunchKernelEx(&cfg, kernel, p);
    if (e != cudaSuccess) { fprintf(stderr, "flash90_4x4: cudaLaunchKernelEx failed: %s\n", cudaGetErrorString(e)); exit(1); }
  } else {
    kernel<<<grid, block, smem, stream>>>(p);
  }
}

template <class K>
static void launchPdl4Split(K kernel, dim3 grid, dim3 block, size_t smem, const Params& p, const SplitTail& st, cudaStream_t stream, bool usePdl) {
  if (usePdl) {
    cudaLaunchConfig_t cfg = {};
    cfg.gridDim = grid; cfg.blockDim = block; cfg.dynamicSmemBytes = smem; cfg.stream = stream;
    cudaLaunchAttribute at[1];
    at[0].id = cudaLaunchAttributeProgrammaticStreamSerialization;
    at[0].val.programmaticStreamSerializationAllowed = 1;
    cfg.attrs = at; cfg.numAttrs = 1;
    cudaError_t e = cudaLaunchKernelEx(&cfg, kernel, p, st);
    if (e != cudaSuccess) { fprintf(stderr, "flash90_4x4: cudaLaunchKernelEx failed: %s\n", cudaGetErrorString(e)); exit(1); }
  } else {
    kernel<<<grid, block, smem, stream>>>(p, st);
  }
}

template <class K>
static void launchPdl4Bal(K kernel, dim3 grid, dim3 block, size_t smem, const Params& p, const BalSched& bal, const SplitTail& st, cudaStream_t stream, bool usePdl) {
  if (usePdl) {
    cudaLaunchConfig_t cfg = {};
    cfg.gridDim = grid; cfg.blockDim = block; cfg.dynamicSmemBytes = smem; cfg.stream = stream;
    cudaLaunchAttribute at[1];
    at[0].id = cudaLaunchAttributeProgrammaticStreamSerialization;
    at[0].val.programmaticStreamSerializationAllowed = 1;
    cfg.attrs = at; cfg.numAttrs = 1;
    cudaError_t e = cudaLaunchKernelEx(&cfg, kernel, p, bal, st);
    if (e != cudaSuccess) { fprintf(stderr, "flash90_4x4: cudaLaunchKernelEx failed: %s\n", cudaGetErrorString(e)); exit(1); }
  } else {
    kernel<<<grid, block, smem, stream>>>(p, bal, st);
  }
}

FL90_DEVI uint32_t expCarry2_4(uint32_t h2) { return (h2 & 0x7c007c00u) + 0x04000400u; }

struct PVAcc4x4 {
  uint32_t o[8] = {}, l[2] = {};
#if LF_FL90
  FL90_DEVI uint32_t sideMax(const uint32_t* r, int side) const {
    return h2MaxNanAbs(h2MaxNanAbs(h2MaxNanAbs(r[0], r[1]), h2MaxNanAbs(r[2], r[3])), l[side]);
  }
#endif
  FL90_DEVI void scaleH2(uint32_t c0u, uint32_t c1u) {
    const __half2 c0h = asH2(c0u), c1h = asH2(c1u);
#pragma unroll
    for (int et = 0; et < 4; ++et) {
      o[2 * et]     = asU32(__hmul2(asH2(o[2 * et]), c0h));
      o[2 * et + 1] = asU32(__hmul2(asH2(o[2 * et + 1]), c1h));
    }
    l[0] = asU32(__hmul2(asH2(l[0]), c0h));
    l[1] = asU32(__hmul2(asH2(l[1]), c1h));
  }
  FL90_DEVI void scale(float c0, float c1) {
    scaleH2(asU32(__float2half2_rn(c0)), asU32(__float2half2_rn(c1)));
  }
#if LF_FL90
  FL90_DEVI void fence() { fenceR(o); fenceR(l); }
  FL90_DEVI void mma(const uint32_t* a, uint64_t b) { mmaOL_H4(l, o, a, b); }
#else
  FL90_DEVI void fence() {}
#endif
  FL90_DEVI float inv(int side, float num = 1.f) const { return num / __low2float(asH2(side ? l[1] : l[0])); }
  FL90_DEVI uint32_t packOut(int et, int side, float iv) const {
    const float2 fv = __half22float2(asH2(o[2 * et + side]));
    return asU32(__floats2half2_rn(fv.x * iv, fv.y * iv));
  }
  FL90_DEVI uint32_t packOutSub(int et, int side, float iv, float vSub) const {
    const float2 fv = __half22float2(asH2(o[2 * et + side]));
    return asU32(__floats2half2_rn(fmaf(fv.x, iv, -vSub), fmaf(fv.y, iv, -vSub)));
  }
#if LF_FL90
  FL90_DEVI uint16_t packOutE8(int et, int side, float iv) const {
    const float2 fv = __half22float2(asH2(o[2 * et + side]));
    uint16_t e;
    asm("cvt.rn.satfinite.e4m3x2.f32 %0, %2, %1;\n" : "=h"(e) : "f"(fv.x * iv), "f"(fv.y * iv));
    return e;
  }
  FL90_DEVI uint16_t packOutSubE8(int et, int side, float iv, float vSub) const {
    const float2 fv = __half22float2(asH2(o[2 * et + side]));
    uint16_t e;
    asm("cvt.rn.satfinite.e4m3x2.f32 %0, %2, %1;\n" : "=h"(e) : "f"(fmaf(fv.x, iv, -vSub)), "f"(fmaf(fv.y, iv, -vSub)));
    return e;
  }
#endif
};

#if LF_FL90
FL90_DEVI uint32_t ex2h2FoldA64_4(uint32_t s, uint32_t b) {
  uint32_t r, q;
  asm("fma.rn.relu.f16x2 %0, %1, %2, %3;" : "=r"(r) : "r"(s), "r"(0x00400040u), "r"(b));
  asm("shf.l.clamp.b32 %0, 0, %1, 4;" : "=r"(q) : "r"(r));
  return q;
}
// Tuned FP16x2 cubic exp2 on HFMA2+ALU pipes to offload saturated SFU in 16d/8d:
// maxUlp=1, gt1=0, 95.3% IEEE-exact across [-21.0, +8.5] (vs 62.4% exact, maxUlp=1 for hw ex2.approx.f16x2),
// exact 0x0000 at -inf, maxAbsErr 2.5e-7 on subnormals < -21.0, 0 cross-lane errors on all 50,242 valid inputs.
FL90_DEVI uint32_t ex2h2MidExact(uint32_t x) {
  const __half2 hx = __hmax2(asH2(x), __float2half2_rn(-22.0f));
  const __half2 magic = __float2half2_rn(1046.0f);
  const __half2 z = __hadd2(hx, magic);
  const __half2 n = __hsub2(z, magic);
  const __half2 f = __hsub2(hx, n);
  __half2 p = __hfma2(f, __float2half2_rn(0.05541992188f), __float2half2_rn(0.2408447266f));
  p = __hfma2(f, p, __float2half2_rn(0.6928710938f));
  p = __hfma2(f, p, __float2half2_rn(1.0f));
  return asU32(__hmul2(asH2(asU32(p) + (asU32(z) << 10) - 0x3D903C00u), __float2half2_rn(0.0078125f)));
}
template <int N, int STG, bool BIAS_T = false>
FL90_DEVI void loadBias4x4(int tq, int s, uint32_t bBase0, uint32_t bBase1, uint32_t bBase2, uint32_t bBase3, uint32_t (&S)[16]) {
  const uint32_t bStg = (uint32_t)s * STG + (uint32_t)tq * BIAS_B;
  uint32_t r4[4];
  auto ld = [&](uint32_t a) { if constexpr (BIAS_T) ldsm4x_t(r4, a); else ldsm4x(r4, a); };
  ld(bBase0 + bStg); S[0] = r4[0]; S[1] = r4[1]; S[2] = r4[2]; S[3] = r4[3];
  if constexpr (N >= 32) { ld(bBase1 + bStg); S[4] = r4[0]; S[5] = r4[1]; S[6] = r4[2]; S[7] = r4[3]; }
  if constexpr (N >= 48) { ld(bBase2 + bStg); S[8] = r4[0]; S[9] = r4[1]; S[10] = r4[2]; S[11] = r4[3]; }
  if constexpr (N >= 64) { ld(bBase3 + bStg); S[12] = r4[0]; S[13] = r4[1]; S[14] = r4[2]; S[15] = r4[3]; }
}
template <int N, bool IS_FIRST, bool APPROX, int FENCE_MODE = 0, int PRE_TQ = 0, int STG = 0, bool BIAS_T = false>
FL90_DEVI void softmaxPV_4x4_vd(int s, uint64_t vdLast,
                                uint32_t (&S)[16], PVAcc4x4& acc, __half2& peaks, __half2& threshold,
                                uint32_t& bFold, uint32_t& ovfMask, uint32_t ovfBitLo,
                                uint32_t (&nextS)[16], uint32_t bBase0 = 0u, uint32_t bBase1 = 0u, uint32_t bBase2 = 0u, uint32_t bBase3 = 0u,
                                int preTq = PRE_TQ) {
  __half2 x0 = asH2(S[0]), x1 = asH2(S[1]);
#pragma unroll
  for (int nb = 1; nb < N / 8; ++nb) {
    if constexpr (APPROX) { x0 = __hmax2_nan(x0, asH2(S[2 * nb])); x1 = __hmax2_nan(x1, asH2(S[2 * nb + 1])); }
    else                  { x0 = __hmax2(x0, asH2(S[2 * nb]));     x1 = __hmax2(x1, asH2(S[2 * nb + 1])); }
  }
  if constexpr (APPROX) {
    if (IS_FIRST || __any_sync(~0u, __hgtu2_mask(x0, __low2half2(threshold)) | __hgtu2_mask(x1, __high2half2(threshold)))) {
      __half2 both = __hmax2_nan(__lows2half2(x0, x1), __highs2half2(x0, x1));
      both = __hmax2_nan(both, __shfl_xor_sync(~0u, both, 1));
      both = __hmax2_nan(both, __shfl_xor_sync(~0u, both, 2));
      both = __hadd2(__halves2half2(hceil(__low2half(both)), hceil(__high2half(both))), __float2half2_rn(7.f));
      if constexpr (!IS_FIRST) both = __hmax2_nan(both, threshold);
      const uint32_t bU = asU32(both), lo = bU & 0xffffu, hi = bU >> 16;
      if ((lo & 0x7fffu) > 0x67e8u && lo != 0xfc00u) ovfMask |= ovfBitLo;
      if ((hi & 0x7fffu) > 0x67e8u && hi != 0xfc00u) ovfMask |= (ovfBitLo << 1);
      if constexpr (!IS_FIRST) {
        const uint32_t oldU = asU32(threshold);
        uint32_t sc;
        asm("fma.rn.relu.f16x2 %0, %1, %2, %3;" : "=r"(sc) : "r"(asU32(__hsub2(threshold, both))), "r"(0x00200020u), "r"(0x03200320u));
        asm("shf.l.clamp.b32 %0, 0, %1, 5;" : "=r"(sc) : "r"(sc));
        asm("mul.rn.f16x2 %0, %1, %2;" : "=r"(sc) : "r"(sc), "r"(0x14001400u));
        if ((oldU & 0xffffu) == 0xfc00u) sc &= 0xffff0000u;
        if ((oldU >> 16) == 0xfc00u)     sc &= 0x0000ffffu;
        acc.scaleH2(asU32(__low2half2(asH2(sc))), asU32(__high2half2(asH2(sc))));
      }
      threshold = both;
      uint32_t nb;
      asm("fma.rn.f16x2 %0, %1, %2, %3;" : "=r"(nb) : "r"(bU), "r"(0x80408040u), "r"(0x06000600u));
      if (lo == 0xfc00u) nb &= 0xffff0000u;
      if (hi == 0xfc00u) nb &= 0x0000ffffu;
      bFold = nb;
    }
    const uint32_t b0 = asU32(__low2half2(asH2(bFold)));
    const uint32_t b1 = asU32(__high2half2(asH2(bFold)));
    if constexpr (PRE_TQ > 0) {
      loadBias4x4<N, STG, BIAS_T>(preTq, s, bBase0, bBase1, bBase2, bBase3, nextS);
    }
    acc.fence();
    if constexpr (FENCE_MODE == 1) {
#pragma unroll
      for (int kk = 0; kk < N / 16; ++kk) {
        S[4 * kk + 0] = ex2h2FoldA64_4(S[4 * kk + 0], b0);
        S[4 * kk + 2] = ex2h2FoldA64_4(S[4 * kk + 2], b0);
        S[4 * kk + 1] = ex2h2FoldA64_4(S[4 * kk + 1], b1);
        S[4 * kk + 3] = ex2h2FoldA64_4(S[4 * kk + 3], b1);
        asm volatile("" : "+r"(S[4 * kk + 0]), "+r"(S[4 * kk + 1]), "+r"(S[4 * kk + 2]), "+r"(S[4 * kk + 3]) :: "memory");
      }
      wgFence();
#pragma unroll
      for (int kk = 0; kk < N / 16; ++kk) {
        acc.mma(S + 4 * kk, vdLast + (uint64_t)(N / 16 - 1 - kk) * 0x003fffc0ull);
      }
    } else if constexpr (FENCE_MODE == 2) {
#pragma unroll
      for (int kk = 0; kk < N / 16; kk += 2) {
        S[4 * kk + 0] = ex2h2FoldA64_4(S[4 * kk + 0], b0);
        S[4 * kk + 2] = ex2h2FoldA64_4(S[4 * kk + 2], b0);
        S[4 * kk + 1] = ex2h2FoldA64_4(S[4 * kk + 1], b1);
        S[4 * kk + 3] = ex2h2FoldA64_4(S[4 * kk + 3], b1);
        asm volatile("" : "+r"(S[4 * kk + 0]), "+r"(S[4 * kk + 1]), "+r"(S[4 * kk + 2]), "+r"(S[4 * kk + 3]) :: "memory");
        if (kk + 1 < N / 16) {
          const int k1 = kk + 1;
          S[4 * k1 + 0] = ex2h2FoldA64_4(S[4 * k1 + 0], b0);
          S[4 * k1 + 2] = ex2h2FoldA64_4(S[4 * k1 + 2], b0);
          S[4 * k1 + 1] = ex2h2FoldA64_4(S[4 * k1 + 1], b1);
          S[4 * k1 + 3] = ex2h2FoldA64_4(S[4 * k1 + 3], b1);
          asm volatile("" : "+r"(S[4 * k1 + 0]), "+r"(S[4 * k1 + 1]), "+r"(S[4 * k1 + 2]), "+r"(S[4 * k1 + 3]) :: "memory");
        }
        wgFence();
        acc.mma(S + 4 * kk, vdLast + (uint64_t)(N / 16 - 1 - kk) * 0x003fffc0ull);
        if (kk + 1 < N / 16) {
          acc.mma(S + 4 * (kk + 1), vdLast + (uint64_t)(N / 16 - 2 - kk) * 0x003fffc0ull);
        }
      }
    } else {
#pragma unroll
      for (int kk = 0; kk < N / 16; ++kk) {
        S[4 * kk + 0] = ex2h2FoldA64_4(S[4 * kk + 0], b0);
        S[4 * kk + 2] = ex2h2FoldA64_4(S[4 * kk + 2], b0);
        S[4 * kk + 1] = ex2h2FoldA64_4(S[4 * kk + 1], b1);
        S[4 * kk + 3] = ex2h2FoldA64_4(S[4 * kk + 3], b1);
        asm volatile("" : "+r"(S[4 * kk + 0]), "+r"(S[4 * kk + 1]), "+r"(S[4 * kk + 2]), "+r"(S[4 * kk + 3]) :: "memory");
        wgFence();
        acc.mma(S + 4 * kk, vdLast + (uint64_t)(N / 16 - 1 - kk) * 0x003fffc0ull);
      }
    }
    wgCommit();
    return;
  }
  const uint32_t over = __hgt2_mask(x0, __low2half2(threshold)) | __hgt2_mask(x1, __high2half2(threshold));
  if (IS_FIRST || __any_sync(~0u, over)) {
    __half2 both = __hmax2(__lows2half2(x0, x1), __highs2half2(x0, x1));
    both = __hmax2(both, __shfl_xor_sync(~0u, both, 1));
    both = __hmax2(both, __shfl_xor_sync(~0u, both, 2));
    both = __hmax2(both, peaks);
    const float2 nf = __half22float2(both);
    if constexpr (!IS_FIRST) {
      const float2 of = __half22float2(peaks);
      acc.scale(exp2f(of.x - nf.x), exp2f(of.y - nf.y));
    }
    threshold = __halves2half2(__float2half_rd(nf.x + 8.5f), __float2half_rd(nf.y + 8.5f));
    peaks = both;
  }
  const __half2 p0 = __low2half2(peaks), p1 = __high2half2(peaks);
  if constexpr (PRE_TQ > 0) {
    loadBias4x4<N, STG, BIAS_T>(preTq, s, bBase0, bBase1, bBase2, bBase3, nextS);
  }
  acc.fence();
  if constexpr (FENCE_MODE == 2) {
#pragma unroll
    for (int kk = 0; kk < N / 16; kk += 2) {
      auto doK = [&](int k) __attribute__((always_inline)) {
        const uint32_t d0 = asU32(__hsub2(asH2(S[4 * k + 0]), p0));
        const uint32_t d1 = asU32(__hsub2(asH2(S[4 * k + 1]), p1));
        const uint32_t d2 = asU32(__hsub2(asH2(S[4 * k + 2]), p0));
        const uint32_t d3 = asU32(__hsub2(asH2(S[4 * k + 3]), p1));
        S[4 * k + 0] = ex2h2(d0);
        S[4 * k + 2] = ex2h2MidExact(d2);
        S[4 * k + 1] = (k != 0) ? ex2h2MidExact(d1) : ex2h2(d1);
        S[4 * k + 3] = ex2h2(d3);
        asm volatile("" : "+r"(S[4 * k + 0]), "+r"(S[4 * k + 1]), "+r"(S[4 * k + 2]), "+r"(S[4 * k + 3]) :: "memory");
      };
      doK(kk);
      if (kk + 1 < N / 16) doK(kk + 1);
      wgFence();
      acc.mma(S + 4 * kk, vdLast + (uint64_t)(N / 16 - 1 - kk) * 0x003fffc0ull);
      if (kk + 1 < N / 16) acc.mma(S + 4 * (kk + 1), vdLast + (uint64_t)(N / 16 - 2 - kk) * 0x003fffc0ull);
    }
  } else {
#pragma unroll
    for (int kk = 0; kk < N / 16; ++kk) {
      const uint32_t d0 = asU32(__hsub2(asH2(S[4 * kk + 0]), p0));
      const uint32_t d1 = asU32(__hsub2(asH2(S[4 * kk + 1]), p1));
      const uint32_t d2 = asU32(__hsub2(asH2(S[4 * kk + 2]), p0));
      const uint32_t d3 = asU32(__hsub2(asH2(S[4 * kk + 3]), p1));
      S[4 * kk + 0] = ex2h2(d0);
      S[4 * kk + 2] = ex2h2MidExact(d2);
      S[4 * kk + 1] = (kk != 0) ? ex2h2MidExact(d1) : ex2h2(d1);
      S[4 * kk + 3] = ex2h2(d3);
      asm volatile("" : "+r"(S[4 * kk + 0]), "+r"(S[4 * kk + 1]), "+r"(S[4 * kk + 2]), "+r"(S[4 * kk + 3]) :: "memory");
    }
    wgFence();
#pragma unroll
    for (int kk = 0; kk < N / 16; ++kk) {
      acc.mma(S + 4 * kk, vdLast + (uint64_t)(N / 16 - 1 - kk) * 0x003fffc0ull);
    }
  }
  wgCommit();
}
template <int N, bool IS_FIRST, bool APPROX, bool ONE_FENCE = false, int PRE_TQ = 0, int STG = 0, bool BIAS_T = false>
FL90_DEVI void softmaxPV_4x4(int s, uint32_t startBaseS, uint32_t startStepS,
                             uint32_t (&S)[16], PVAcc4x4& acc, __half2& peaks, __half2& threshold,
                             uint32_t& bFold, uint32_t& ovfMask, uint32_t ovfBitLo,
                             uint32_t (&nextS)[16], uint32_t bBase0 = 0u, uint32_t bBase1 = 0u, uint32_t bBase2 = 0u, uint32_t bBase3 = 0u,
                             int preTq = PRE_TQ) {
  const uint32_t startLast = startBaseS + (uint32_t)s * startStepS + (uint32_t)(N / 16 - 1) * (64u - (64u << 16));
  const uint64_t vdLast = ((2ull << 62) | (32ull << 32)) | (uint64_t)startLast;
  softmaxPV_4x4_vd<N, IS_FIRST, APPROX, ONE_FENCE, PRE_TQ, STG, BIAS_T>(
      s, vdLast, S, acc, peaks, threshold, bFold, ovfMask, ovfBitLo, nextS, bBase0, bBase1, bBase2, bBase3, preTq);
}

template <int N, bool IS_FIRST, bool PACK = false, int PRE_TQ = 0, int STG = 0, bool NO_COMMIT = false, bool BIAS_T = false>
FL90_DEVI void softmaxPV8_4x4(uint32_t (&S)[16], PVAcc4x4& acc, __half2& threshold,
                              uint32_t& bFold, uint32_t& ovfMask, uint32_t ovfBitLo, uint64_t vd0,
                              uint32_t (&nextS)[16], int curS = 0,
                              uint32_t bBase0 = 0, uint32_t bBase1 = 0, uint32_t bBase2 = 0, uint32_t bBase3 = 0) {
  constexpr float thOff = 4.5f;
  __half2 x0 = asH2(S[0]), x1 = asH2(S[1]);
#pragma unroll
  for (int nb = 1; nb < N / 8; ++nb) {
    x0 = __hmax2_nan(x0, asH2(S[2 * nb]));
    x1 = __hmax2_nan(x1, asH2(S[2 * nb + 1]));
  }
  if (IS_FIRST || __any_sync(~0u, __hgtu2_mask(x0, __low2half2(threshold)) | __hgtu2_mask(x1, __high2half2(threshold)))) {
    __half2 both = __hmax2_nan(__lows2half2(x0, x1), __highs2half2(x0, x1));
    both = __hmax2_nan(both, __shfl_xor_sync(~0u, both, 1));
    both = __hmax2_nan(both, __shfl_xor_sync(~0u, both, 2));
    const __half2 kLow = __float2half2_rn(-1025.f);
    __half2 cOld = kLow;
    if constexpr (!IS_FIRST) {
      cOld = h2floor(__hsub2(threshold, __float2half2_rn(5.f)));
      both = __hmax2_nan(both, cOld);
    }
    const float2 nf = __half22float2(both);
    if ((nf.x != -INFINITY) && !(nf.x >= -1024.f && nf.x <= 2038.f)) ovfMask |= ovfBitLo;
    if ((nf.y != -INFINITY) && !(nf.y >= -1024.f && nf.y <= 2038.f)) ovfMask |= (ovfBitLo << 1);
    const __half2 cNew = __floats2half2_rn(
        (nf.x <= 1024.f) ? ceilf(nf.x) : (2.f * ceilf(0.5f * nf.x)),
        (nf.y <= 1024.f) ? ceilf(nf.y) : (2.f * ceilf(0.5f * nf.y)));
    if constexpr (!IS_FIRST) {
      uint32_t sc;
      asm("fma.rn.relu.f16x2 %0, %1, %2, %3;" : "=r"(sc)
          : "r"(asU32(__hsub2(__hmax2(cOld, kLow), __hmax2(cNew, kLow)))), "r"(0x00400040u), "r"(0x06400640u));
      asm("shf.l.clamp.b32 %0, 0, %1, 4;" : "=r"(sc) : "r"(sc));
      const __half2 sch = __hmul2(asH2(sc), asH2(0x14001400u));
      acc.scaleH2(asU32(__low2half2(sch)), asU32(__high2half2(sch)));
    }
    const __half2 th5 = __hadd2(cNew, __float2half2_rn(5.f));
    threshold = __hfma2(__hlt2(th5, __float2half2_rn(1024.f)), __float2half2_rn(0.5f), th5);
    bFold = foldBpv8(asU32(__hmax2(cNew, kLow)));
  }
  const uint32_t b0 = asU32(__low2half2(asH2(bFold)));
  const uint32_t b1 = asU32(__high2half2(asH2(bFold)));
  acc.fence();
  if constexpr (PRE_TQ > 0) {
    loadBias4x4<N, STG, BIAS_T>(PRE_TQ, curS, bBase0, bBase1, bBase2, bBase3, nextS);
  }
#pragma unroll
  for (int i = 0; i < 2 * (N / 8); ++i) S[i] = pv8Code(S[i], (i & 1) ? b1 : b0);
  {
    uint32_t w[8];
    w[0] = prmt6420(S[0], S[2]); w[1] = prmt6420(S[1], S[3]);
    w[2] = (N >= 32) ? prmt6420(S[4], S[6]) : 0u; w[3] = (N >= 32) ? prmt6420(S[5], S[7]) : 0u;
    w[4] = (N >= 48) ? prmt6420(S[8], S[10]) : 0u; w[5] = (N >= 48) ? prmt6420(S[9], S[11]) : 0u;
    w[6] = (N >= 64) ? prmt6420(S[12], S[14]) : 0u; w[7] = (N >= 64) ? prmt6420(S[13], S[15]) : 0u;
#pragma unroll
    for (int i = 0; i < 8; ++i) S[i] = w[i];
  }
  fenceR(S);
  if constexpr (NO_COMMIT) fenceR(nextS);
  wgFence();
  mmaOL_H8(acc.l, acc.o, S, vd0);
  if constexpr (N >= 48) mmaOL_H8(acc.l, acc.o, S + 4, vd0 + 2ull);
  if constexpr (!NO_COMMIT) wgCommit();
}

template <int N, bool IS_LAST, int STG, bool BIAS_T = false>
FL90_DEVI void loadBiasMaskXor4x4(int t, int tq, int s, int n, int tig, uint32_t bBase0, uint32_t (&B)[16]) {
  const uint32_t b0 = bBase0 + (uint32_t)s * STG + (uint32_t)tq * BIAS_B;
  uint32_t r4[4];
  if constexpr (BIAS_T) {
    ldsm4x_t(r4, b0); B[0] = r4[0]; B[1] = r4[1]; B[2] = r4[2]; B[3] = r4[3];
    if constexpr (N >= 32) { ldsm4x_t(r4, b0 + 2048u); B[4] = r4[0]; B[5] = r4[1]; B[6] = r4[2]; B[7] = r4[3]; }
    if constexpr (N >= 48) { ldsm4x_t(r4, b0 + 4096u); B[8] = r4[0]; B[9] = r4[1]; B[10] = r4[2]; B[11] = r4[3]; }
    if constexpr (N >= 64) { ldsm4x_t(r4, b0 + 6144u); B[12] = r4[0]; B[13] = r4[1]; B[14] = r4[2]; B[15] = r4[3]; }
  } else {
    ldsm4x(r4, b0); B[0] = r4[0]; B[1] = r4[1]; B[2] = r4[2]; B[3] = r4[3];
    if constexpr (N >= 32) { uint32_t a; asm volatile("xor.b32 %0, %1, 32;" : "=r"(a) : "r"(b0)); ldsm4x(r4, a); B[4] = r4[0]; B[5] = r4[1]; B[6] = r4[2]; B[7] = r4[3]; }
    if constexpr (N >= 48) { uint32_t a; asm volatile("xor.b32 %0, %1, 64;" : "=r"(a) : "r"(b0)); ldsm4x(r4, a); B[8] = r4[0]; B[9] = r4[1]; B[10] = r4[2]; B[11] = r4[3]; }
    if constexpr (N >= 64) { uint32_t a; asm volatile("xor.b32 %0, %1, 96;" : "=r"(a) : "r"(b0)); ldsm4x(r4, a); B[12] = r4[0]; B[13] = r4[1]; B[14] = r4[2]; B[15] = r4[3]; }
  }
  if constexpr (IS_LAST) {
    const int baseJ = t * BK + 2 * tig;
#pragma unroll
    for (int nb = N / 8 - 2; nb < N / 8; ++nb) {
      const int j = baseJ + nb * 8;
      if (j + 1 >= n) {
        if (j >= n) { B[2 * nb] = 0xfc00fc00u; B[2 * nb + 1] = 0xfc00fc00u; }
        else { B[2 * nb] = (B[2 * nb] & 0xffffu) | 0xfc000000u; B[2 * nb + 1] = (B[2 * nb + 1] & 0xffffu) | 0xfc000000u; }
      }
    }
  }
}

template <int N, bool IS_LAST, int STG, bool BIAS_T = false>
FL90_DEVI void loadBiasMask4x4(int t, int tq, int s, int n, int tig,
                               uint32_t bBase0, uint32_t bBase1, uint32_t bBase2, uint32_t bBase3,
                               uint32_t (&B)[16]) {
  loadBias4x4<N, STG, BIAS_T>(tq, s, bBase0, bBase1, bBase2, bBase3, B);
  if constexpr (IS_LAST) {
    const int baseJ = t * BK + 2 * tig;
#pragma unroll
    for (int nb = N / 8 - 2; nb < N / 8; ++nb) {
      const int j = baseJ + nb * 8;
      if (j + 1 >= n) {
        if (j >= n) { B[2 * nb] = 0xfc00fc00u; B[2 * nb + 1] = 0xfc00fc00u; }
        else { B[2 * nb] = (B[2 * nb] & 0xffffu) | 0xfc000000u; B[2 * nb + 1] = (B[2 * nb + 1] & 0xffffu) | 0xfc000000u; }
      }
    }
  }
}

template <int N>
FL90_DEVI void copyBias4x4(const uint32_t (&B)[16], uint32_t (&S)[16]) {
#pragma unroll
  for (int i = 0; i < N / 4; ++i) asm volatile("mov.b32 %0, %1;" : "=r"(S[i]) : "r"(B[i]));
}

template <int N, int STG>
FL90_DEVI void issueQK16_4x4(int s, uint32_t kdRowLo, uint32_t qRowAddr, uint32_t (&S)[16]) {
  fenceR(S); wgFence();
  constexpr uint64_t KD_HI = ((uint64_t)(512 >> 4) << 32) | ((uint64_t)2 << 62);
  const uint32_t kdLo = kdRowLo + (uint32_t)s * (STG >> 4);
  const uint64_t kd0 = KD_HI | (uint64_t)kdLo, kd1 = kd0 + 2ull;
  const uint64_t qa0 = desc64(qRowAddr), qa1 = qa0 + 2ull;
  if constexpr (N == 16)      { mmaSTail_SS(S, qa0, kd0); mmaSTail_SS(S, qa1, kd1); }
  else if constexpr (N == 32) { mmaSHalf_SS(S, qa0, kd0); mmaSHalf_SS(S, qa1, kd1); }
  else if constexpr (N == 48) { mmaS48_SS(S, qa0, kd0);   mmaS48_SS(S, qa1, kd1); }
  else                        { mmaS_SS(S, qa0, kd0);     mmaS_SS(S, qa1, kd1); }
  wgCommit();
}

template <int N, bool IS_LAST, int STG, bool BIAS_T = false>
FL90_DEVI void loadBiasLo8_4x4(int t, int tq, int s, int n, int tig,
                               uint32_t bBase0, uint32_t bBase1, uint32_t (&B8)[8]) {
  const uint32_t bStg = (uint32_t)s * STG + (uint32_t)tq * BIAS_B;
  uint32_t r4[4];
  auto ld = [&](uint32_t a) { if constexpr (BIAS_T) ldsm4x_t(r4, a); else ldsm4x(r4, a); };
  ld(bBase0 + bStg); B8[0] = r4[0]; B8[1] = r4[1]; B8[2] = r4[2]; B8[3] = r4[3];
  if constexpr (N >= 32) { ld(bBase1 + bStg); B8[4] = r4[0]; B8[5] = r4[1]; B8[6] = r4[2]; B8[7] = r4[3]; }
  if constexpr (IS_LAST && N <= 32) {
    const int baseJ = t * BK + 2 * tig;
#pragma unroll
    for (int nb = N / 8 - 2; nb < N / 8; ++nb) {
      const int j = baseJ + nb * 8;
      if (j + 1 >= n) {
        if (j >= n) { B8[2 * nb] = 0xfc00fc00u; B8[2 * nb + 1] = 0xfc00fc00u; }
        else { B8[2 * nb] = (B8[2 * nb] & 0xffffu) | 0xfc000000u; B8[2 * nb + 1] = (B8[2 * nb + 1] & 0xffffu) | 0xfc000000u; }
      }
    }
  }
}

template <int N, bool IS_LAST, int STG, bool BIAS_T = false>
FL90_DEVI void loadBiasHi8_4x4(int t, int tq, int s, int n, int tig,
                               uint32_t bBase2, uint32_t bBase3, uint32_t (&S)[16]) {
  if constexpr (N >= 48) {
    const uint32_t bStg = (uint32_t)s * STG + (uint32_t)tq * BIAS_B;
    uint32_t r4[4];
    auto ld = [&](uint32_t a) { if constexpr (BIAS_T) ldsm4x_t(r4, a); else ldsm4x(r4, a); };
    ld(bBase2 + bStg); S[8] = r4[0]; S[9] = r4[1]; S[10] = r4[2]; S[11] = r4[3];
    if constexpr (N >= 64) { ld(bBase3 + bStg); S[12] = r4[0]; S[13] = r4[1]; S[14] = r4[2]; S[15] = r4[3]; }
    if constexpr (IS_LAST) {
      const int baseJ = t * BK + 2 * tig;
#pragma unroll
      for (int nb = N / 8 - 2; nb < N / 8; ++nb) {
        const int j = baseJ + nb * 8;
        if (j + 1 >= n) {
          if (j >= n) { S[2 * nb] = 0xfc00fc00u; S[2 * nb + 1] = 0xfc00fc00u; }
          else { S[2 * nb] = (S[2 * nb] & 0xffffu) | 0xfc000000u; S[2 * nb + 1] = (S[2 * nb + 1] & 0xffffu) | 0xfc000000u; }
        }
      }
    }
  }
}

template <int N>
FL90_DEVI void copyBiasLo8_4x4(const uint32_t (&B8)[8], uint32_t (&S)[16]) {
  constexpr int NL = (N < 32) ? (N / 4) : 8;
#pragma unroll
  for (int i = 0; i < NL; ++i) asm volatile("mov.b32 %0, %1;" : "=r"(S[i]) : "r"(B8[i]));
}

template <int N, bool IS_LAST, int STG, bool BIAS_T = false>
FL90_DEVI void seedBiasHi8_4x4(int t, int tq, int s, int n, int tig,
                               uint32_t bBase2, uint32_t bBase3,
                               const uint32_t (&B8)[8], uint32_t (&S)[16]) {
  copyBiasLo8_4x4<N>(B8, S);
  loadBiasHi8_4x4<N, IS_LAST, STG, BIAS_T>(t, tq, s, n, tig, bBase2, bBase3, S);
}

template <int N, bool IS_FIRST, bool CLAST, bool PACK, int STG, bool NO_COMMIT, bool BIAS_T = false, bool USE_B8 = true>
FL90_DEVI void softmaxPV8_4x4_qwg(int t, int tq, int curS, int n, int tig,
                                  uint32_t bBase2, uint32_t bBase3, const uint32_t (&B8)[8],
                                  uint32_t (&S)[16], PVAcc4x4& acc, __half2& threshold,
                                  uint32_t& bFold, uint32_t& ovfMask, uint32_t ovfBitLo, uint64_t vd0,
                                  uint32_t (&nextS)[16], uint32_t bBase0 = 0u, uint32_t bBase1 = 0u) {
  constexpr float thOff = 4.5f;
  __half2 x0 = asH2(S[0]), x1 = asH2(S[1]);
#pragma unroll
  for (int nb = 1; nb < N / 8; ++nb) {
    x0 = __hmax2_nan(x0, asH2(S[2 * nb]));
    x1 = __hmax2_nan(x1, asH2(S[2 * nb + 1]));
  }
  if (IS_FIRST || __any_sync(~0u, __hgtu2_mask(x0, __low2half2(threshold)) | __hgtu2_mask(x1, __high2half2(threshold)))) {
    __half2 both = __hmax2_nan(__lows2half2(x0, x1), __highs2half2(x0, x1));
    both = __hmax2_nan(both, __shfl_xor_sync(~0u, both, 1));
    both = __hmax2_nan(both, __shfl_xor_sync(~0u, both, 2));
    const __half2 kLow = __float2half2_rn(-1025.f);
    __half2 cOld = kLow;
    if constexpr (!IS_FIRST) {
      cOld = h2floor(__hsub2(threshold, __float2half2_rn(5.f)));
      both = __hmax2_nan(both, cOld);
    }
    const float2 nf = __half22float2(both);
    if ((nf.x != -INFINITY) && !(nf.x >= -1024.f && nf.x <= 2038.f)) ovfMask |= ovfBitLo;
    if ((nf.y != -INFINITY) && !(nf.y >= -1024.f && nf.y <= 2038.f)) ovfMask |= (ovfBitLo << 1);
    const __half2 cNew = __floats2half2_rn(
        (nf.x <= 1024.f) ? ceilf(nf.x) : (2.f * ceilf(0.5f * nf.x)),
        (nf.y <= 1024.f) ? ceilf(nf.y) : (2.f * ceilf(0.5f * nf.y)));
    if constexpr (!IS_FIRST) {
      uint32_t sc;
      asm("fma.rn.relu.f16x2 %0, %1, %2, %3;" : "=r"(sc)
          : "r"(asU32(__hsub2(__hmax2(cOld, kLow), __hmax2(cNew, kLow)))), "r"(0x00400040u), "r"(0x06400640u));
      asm("shf.l.clamp.b32 %0, 0, %1, 4;" : "=r"(sc) : "r"(sc));
      const __half2 sch = __hmul2(asH2(sc), asH2(0x14001400u));
      acc.scaleH2(asU32(__low2half2(sch)), asU32(__high2half2(sch)));
    }
    const __half2 th5 = __hadd2(cNew, __float2half2_rn(5.f));
    threshold = __hfma2(__hlt2(th5, __float2half2_rn(1024.f)), __float2half2_rn(0.5f), th5);
    bFold = foldBpv8(asU32(__hmax2(cNew, kLow)));
  }
#if LF_FL8_4X4_OPT
  if constexpr (NO_COMMIT) {
    if constexpr (USE_B8) {
      loadBiasHi8_4x4<N, CLAST, STG, BIAS_T>(t, tq, curS, n, tig, bBase2, bBase3, nextS);
    } else {
      loadBiasMask4x4<N, CLAST, STG, BIAS_T>(t, tq, curS, n, tig, bBase0, bBase1, bBase2, bBase3, nextS);
    }
    __syncwarp();
    fenceR(S);
  }
#endif
  const uint32_t b0 = asU32(__low2half2(asH2(bFold)));
  const uint32_t b1 = asU32(__high2half2(asH2(bFold)));
  acc.fence();
#pragma unroll
  for (int i = 0; i < 2 * (N / 8); ++i) S[i] = pv8Code(S[i], (i & 1) ? b1 : b0);
  {
    uint32_t w[8];
    w[0] = prmt6420(S[0], S[2]); w[1] = prmt6420(S[1], S[3]);
    w[2] = (N >= 32) ? prmt6420(S[4], S[6]) : 0u; w[3] = (N >= 32) ? prmt6420(S[5], S[7]) : 0u;
    w[4] = (N >= 48) ? prmt6420(S[8], S[10]) : 0u; w[5] = (N >= 48) ? prmt6420(S[9], S[11]) : 0u;
    w[6] = (N >= 64) ? prmt6420(S[12], S[14]) : 0u; w[7] = (N >= 64) ? prmt6420(S[13], S[15]) : 0u;
#pragma unroll
    for (int i = 0; i < 8; ++i) S[i] = w[i];
  }
  if constexpr (NO_COMMIT) {
#if LF_FL8_4X4_OPT
    if constexpr (USE_B8) copyBiasLo8_4x4<N>(B8, nextS);
#else
    seedBiasHi8_4x4<N, CLAST, STG, BIAS_T>(t, tq, curS, n, tig, bBase2, bBase3, B8, nextS);
#endif
    fenceR(S);
    fenceR(nextS);
    wgFence();
    mmaOL_H8(acc.l, acc.o, S, vd0);
    if constexpr (N >= 48) mmaOL_H8(acc.l, acc.o, S + 4, vd0 + 2ull);
  } else {
    fenceR(S);
    wgFence();
    mmaOL_H8(acc.l, acc.o, S, vd0);
    if constexpr (N >= 48) mmaOL_H8(acc.l, acc.o, S + 4, vd0 + 2ull);
    wgCommit();
    seedBiasHi8_4x4<N, CLAST, STG, BIAS_T>(t, tq, curS, n, tig, bBase2, bBase3, B8, nextS);
  }
}

template <int N, int NW, bool IS_FIRST, bool NLAST, bool PACK, int STG, bool BIAS_T = false>
FL90_DEVI void softmaxPV8_4x4_qwg_next(int tNext, int tq, int nxtS, uint32_t nxtPh, uint64_t* full,
                                       int n, int tig, uint32_t bBase0, uint32_t bBase1, uint32_t bBase2, uint32_t bBase3,
                                       uint32_t (&B8)[8], uint32_t (&S)[16], PVAcc4x4& acc, __half2& threshold,
                                       uint32_t& bFold, uint32_t& ovfMask, uint32_t ovfBitLo, uint64_t vd0,
                                       uint32_t (&nextS)[16]) {
  __half2 x0 = asH2(S[0]), x1 = asH2(S[1]);
#pragma unroll
  for (int nb = 1; nb < N / 8; ++nb) {
    x0 = __hmax2_nan(x0, asH2(S[2 * nb]));
    x1 = __hmax2_nan(x1, asH2(S[2 * nb + 1]));
  }
  if (IS_FIRST || __any_sync(~0u, __hgtu2_mask(x0, __low2half2(threshold)) | __hgtu2_mask(x1, __high2half2(threshold)))) {
    __half2 both = __hmax2_nan(__lows2half2(x0, x1), __highs2half2(x0, x1));
    both = __hmax2_nan(both, __shfl_xor_sync(~0u, both, 1));
    both = __hmax2_nan(both, __shfl_xor_sync(~0u, both, 2));
    const __half2 kLow = __float2half2_rn(-1025.f);
    __half2 cOld = kLow;
    if constexpr (!IS_FIRST) {
      cOld = h2floor(__hsub2(threshold, __float2half2_rn(5.f)));
      both = __hmax2_nan(both, cOld);
    }
    const float2 nf = __half22float2(both);
    if ((nf.x != -INFINITY) && !(nf.x >= -1024.f && nf.x <= 2038.f)) ovfMask |= ovfBitLo;
    if ((nf.y != -INFINITY) && !(nf.y >= -1024.f && nf.y <= 2038.f)) ovfMask |= (ovfBitLo << 1);
    const __half2 cNew = __floats2half2_rn(
        (nf.x <= 1024.f) ? ceilf(nf.x) : (2.f * ceilf(0.5f * nf.x)),
        (nf.y <= 1024.f) ? ceilf(nf.y) : (2.f * ceilf(0.5f * nf.y)));
    if constexpr (!IS_FIRST) {
      uint32_t sc;
      asm("fma.rn.relu.f16x2 %0, %1, %2, %3;" : "=r"(sc)
          : "r"(asU32(__hsub2(__hmax2(cOld, kLow), __hmax2(cNew, kLow)))), "r"(0x00400040u), "r"(0x06400640u));
      asm("shf.l.clamp.b32 %0, 0, %1, 4;" : "=r"(sc) : "r"(sc));
      const __half2 sch = __hmul2(asH2(sc), asH2(0x14001400u));
      acc.scaleH2(asU32(__low2half2(sch)), asU32(__high2half2(sch)));
    }
    const __half2 th5 = __hadd2(cNew, __float2half2_rn(5.f));
    threshold = __hfma2(__hlt2(th5, __float2half2_rn(1024.f)), __float2half2_rn(0.5f), th5);
    bFold = foldBpv8(asU32(__hmax2(cNew, kLow)));
  }
  barWait(full + nxtS, nxtPh);
  loadBiasLo8_4x4<NW, NLAST, STG, BIAS_T>(tNext, tq, nxtS, n, tig, bBase0, bBase1, B8);
#if LF_FL8_4X4_OPT
  loadBiasHi8_4x4<NW, NLAST, STG, BIAS_T>(tNext, tq, nxtS, n, tig, bBase2, bBase3, nextS);
  __syncwarp();
  fenceR(S);
#else
  seedBiasHi8_4x4<NW, NLAST, STG, BIAS_T>(tNext, tq, nxtS, n, tig, bBase2, bBase3, B8, nextS);
#endif
  const uint32_t b0 = asU32(__low2half2(asH2(bFold)));
  const uint32_t b1 = asU32(__high2half2(asH2(bFold)));
  acc.fence();
#pragma unroll
  for (int i = 0; i < 2 * (N / 8); ++i) S[i] = pv8Code(S[i], (i & 1) ? b1 : b0);
  {
    uint32_t w[8];
    w[0] = prmt6420(S[0], S[2]); w[1] = prmt6420(S[1], S[3]);
    w[2] = (N >= 32) ? prmt6420(S[4], S[6]) : 0u; w[3] = (N >= 32) ? prmt6420(S[5], S[7]) : 0u;
    w[4] = (N >= 48) ? prmt6420(S[8], S[10]) : 0u; w[5] = (N >= 48) ? prmt6420(S[9], S[11]) : 0u;
    w[6] = (N >= 64) ? prmt6420(S[12], S[14]) : 0u; w[7] = (N >= 64) ? prmt6420(S[13], S[15]) : 0u;
#pragma unroll
    for (int i = 0; i < 8; ++i) S[i] = w[i];
  }
#if LF_FL8_4X4_OPT
  copyBiasLo8_4x4<NW>(B8, nextS);
#endif
  fenceR(S);
  fenceR(nextS);
  wgFence();
  mmaOL_H8(acc.l, acc.o, S, vd0);
  if constexpr (N >= 48) mmaOL_H8(acc.l, acc.o, S + 4, vd0 + 2ull);
}

template <int N, int STG, bool NO_FENCE = false>
FL90_DEVI void issueQK8_4x4(int s, uint32_t kdRowLo, uint32_t qRowAddr, uint32_t (&S)[16]) {
  if constexpr (!NO_FENCE) { fenceR(S); wgFence(); }
  constexpr uint64_t KD32_HI = ((uint64_t)(256 >> 4) << 32) | ((uint64_t)3 << 62);
  const uint64_t kd = KD32_HI | (uint64_t)(kdRowLo + (uint32_t)s * (STG >> 4));
  const uint64_t qa = desc32(qRowAddr);
  if constexpr (N == 16) mmaS8Tail_SS(S, qa, kd);
  else if constexpr (N == 32) mmaS8Half_SS(S, qa, kd);
  else if constexpr (N == 48) mmaS8_48_SS(S, qa, kd);
  else mmaS8_SS(S, qa, kd);
  wgCommit();
}

template <bool IS_FIRST, bool APPROX, int STG, bool BIAS_T = false>
FL90_DEVI void softmaxPV16_T1F(int tIdx, int s, int n, int tig, uint32_t bBase0,
                               uint64_t vdLast, uint32_t kdRowLo, uint32_t qBAddr,
                               uint32_t (&S)[16], uint32_t (&C)[16], PVAcc4x4& accPrev, PVAcc4x4& acc,
                               __half2& peaks, __half2& threshold, uint32_t& bFold, uint32_t& ovfMask, uint32_t ovfBitLo) {
  constexpr int N = 64;
  __half2 x0 = asH2(S[0]), x1 = asH2(S[1]);
#pragma unroll
  for (int nb = 1; nb < N / 8; ++nb) {
    if constexpr (APPROX) { x0 = __hmax2_nan(x0, asH2(S[2 * nb])); x1 = __hmax2_nan(x1, asH2(S[2 * nb + 1])); }
    else                  { x0 = __hmax2(x0, asH2(S[2 * nb]));     x1 = __hmax2(x1, asH2(S[2 * nb + 1])); }
  }
  if constexpr (APPROX) {
    if (IS_FIRST || __any_sync(~0u, __hgtu2_mask(x0, __low2half2(threshold)) | __hgtu2_mask(x1, __high2half2(threshold)))) {
      __half2 both = __hmax2_nan(__lows2half2(x0, x1), __highs2half2(x0, x1));
      both = __hmax2_nan(both, __shfl_xor_sync(~0u, both, 1));
      both = __hmax2_nan(both, __shfl_xor_sync(~0u, both, 2));
      both = __hadd2(__halves2half2(hceil(__low2half(both)), hceil(__high2half(both))), __float2half2_rn(7.f));
      if constexpr (!IS_FIRST) both = __hmax2_nan(both, threshold);
      const uint32_t bU = asU32(both), lo = bU & 0xffffu, hi = bU >> 16;
      if ((lo & 0x7fffu) > 0x67e8u && lo != 0xfc00u) ovfMask |= ovfBitLo;
      if ((hi & 0x7fffu) > 0x67e8u && hi != 0xfc00u) ovfMask |= (ovfBitLo << 1);
      if constexpr (!IS_FIRST) {
        const uint32_t oldU = asU32(threshold);
        uint32_t sc;
        asm("fma.rn.relu.f16x2 %0, %1, %2, %3;" : "=r"(sc) : "r"(asU32(__hsub2(threshold, both))), "r"(0x00200020u), "r"(0x03200320u));
        asm("shf.l.clamp.b32 %0, 0, %1, 5;" : "=r"(sc) : "r"(sc));
        asm("mul.rn.f16x2 %0, %1, %2;" : "=r"(sc) : "r"(sc), "r"(0x14001400u));
        if ((oldU & 0xffffu) == 0xfc00u) sc &= 0xffff0000u;
        if ((oldU >> 16) == 0xfc00u)     sc &= 0x0000ffffu;
        acc.scaleH2(asU32(__low2half2(asH2(sc))), asU32(__high2half2(asH2(sc))));
      }
      threshold = both;
      uint32_t nb;
      asm("fma.rn.f16x2 %0, %1, %2, %3;" : "=r"(nb) : "r"(bU), "r"(0x80408040u), "r"(0x06000600u));
      if (lo == 0xfc00u) nb &= 0xffff0000u;
      if (hi == 0xfc00u) nb &= 0x0000ffffu;
      bFold = nb;
    }
    wgWait0(); fenceR(C); accPrev.fence();
    loadBiasMaskXor4x4<64, false, STG, BIAS_T>(tIdx, 1, s, n, tig, bBase0, C);
    const uint32_t b0 = asU32(__low2half2(asH2(bFold)));
    const uint32_t b1 = asU32(__high2half2(asH2(bFold)));
    acc.fence();
    auto doKA = [&](int kk) __attribute__((always_inline)) {
      S[4 * kk + 0] = ex2h2FoldA64_4(S[4 * kk + 0], b0);
      S[4 * kk + 2] = ex2h2FoldA64_4(S[4 * kk + 2], b0);
      S[4 * kk + 1] = ex2h2FoldA64_4(S[4 * kk + 1], b1);
      S[4 * kk + 3] = ex2h2FoldA64_4(S[4 * kk + 3], b1);
      asm volatile("" : "+r"(S[4 * kk + 0]), "+r"(S[4 * kk + 1]), "+r"(S[4 * kk + 2]), "+r"(S[4 * kk + 3]) :: "memory");
    };
    doKA(0); doKA(1);
    wgFence();
    acc.mma(S + 0, vdLast + 3ull * 0x003fffc0ull);
    acc.mma(S + 4, vdLast + 2ull * 0x003fffc0ull);
    doKA(2); doKA(3);
  } else {
    const uint32_t over = __hgt2_mask(x0, __low2half2(threshold)) | __hgt2_mask(x1, __high2half2(threshold));
    if (IS_FIRST || __any_sync(~0u, over)) {
      __half2 both = __hmax2(__lows2half2(x0, x1), __highs2half2(x0, x1));
      both = __hmax2(both, __shfl_xor_sync(~0u, both, 1));
      both = __hmax2(both, __shfl_xor_sync(~0u, both, 2));
      both = __hmax2(both, peaks);
      const float2 nf = __half22float2(both);
      if constexpr (!IS_FIRST) {
        const float2 of = __half22float2(peaks);
        acc.scale(exp2f(of.x - nf.x), exp2f(of.y - nf.y));
      }
      threshold = __halves2half2(__float2half_rd(nf.x + 8.5f), __float2half_rd(nf.y + 8.5f));
      peaks = both;
    }
    wgWait0(); fenceR(C); accPrev.fence();
    loadBiasMaskXor4x4<64, false, STG, BIAS_T>(tIdx, 1, s, n, tig, bBase0, C);
    const __half2 p0 = __low2half2(peaks), p1 = __high2half2(peaks);
    acc.fence();
    auto doKE = [&](int kk) __attribute__((always_inline)) {
      const uint32_t d0 = asU32(__hsub2(asH2(S[4 * kk + 0]), p0));
      const uint32_t d1 = asU32(__hsub2(asH2(S[4 * kk + 1]), p1));
      const uint32_t d2 = asU32(__hsub2(asH2(S[4 * kk + 2]), p0));
      const uint32_t d3 = asU32(__hsub2(asH2(S[4 * kk + 3]), p1));
      S[4 * kk + 0] = ex2h2(d0);
      S[4 * kk + 2] = ex2h2MidExact(d2);
      S[4 * kk + 1] = (kk != 0) ? ex2h2MidExact(d1) : ex2h2(d1);
      S[4 * kk + 3] = ex2h2(d3);
      asm volatile("" : "+r"(S[4 * kk + 0]), "+r"(S[4 * kk + 1]), "+r"(S[4 * kk + 2]), "+r"(S[4 * kk + 3]) :: "memory");
    };
    doKE(0); doKE(1);
    wgFence();
    acc.mma(S + 0, vdLast + 3ull * 0x003fffc0ull);
    acc.mma(S + 4, vdLast + 2ull * 0x003fffc0ull);
    doKE(2); doKE(3);
  }
  fenceR(C); wgFence();
  acc.mma(S + 8,  vdLast + 1ull * 0x003fffc0ull);
  acc.mma(S + 12, vdLast);
  constexpr uint64_t KD_HI = ((uint64_t)(512 >> 4) << 32) | ((uint64_t)2 << 62);
  const uint32_t kdLo = kdRowLo + (uint32_t)s * (STG >> 4);
  const uint64_t kd0 = KD_HI | (uint64_t)kdLo, kd1 = kd0 + 2ull;
  const uint64_t qa0 = desc64(qBAddr), qa1 = qa0 + 2ull;
  mmaS_SS(C, qa0, kd0); mmaS_SS(C, qa1, kd1);
  wgCommit();
}

template <int N, bool IS_LAST, int STG, bool BIAS_PRE = false, bool BIAS_T = false>
FL90_DEVI void loadQK16_4x4(int tq, int t, int s, uint32_t ph, int n, int tig,
                            uint64_t* full, uint32_t bBase0, uint32_t bBase1, uint32_t bBase2, uint32_t bBase3,
                            uint32_t kd0Lo, uint64_t qa0, uint64_t qa1, uint32_t (&S)[16]) {
  if constexpr (!BIAS_PRE) {
    if (tq == 0) barWait(full + s, ph);
    loadBias4x4<N, STG, BIAS_T>(tq, s, bBase0, bBase1, bBase2, bBase3, S);
  }
  if constexpr (IS_LAST) {
    const int baseJ = t * BK + 2 * tig;
#pragma unroll
    for (int nb = N / 8 - 2; nb < N / 8; ++nb) {
      const int j = baseJ + nb * 8;
      if (j + 1 >= n) {
        if (j >= n) { S[2 * nb] = 0xfc00fc00u; S[2 * nb + 1] = 0xfc00fc00u; }
        else { S[2 * nb] = (S[2 * nb] & 0xffffu) | 0xfc000000u; S[2 * nb + 1] = (S[2 * nb + 1] & 0xffffu) | 0xfc000000u; }
      }
    }
  }
  fenceR(S); wgFence();
  constexpr uint64_t KD_HI = ((uint64_t)(512 >> 4) << 32) | ((uint64_t)2 << 62);
  const uint32_t kdLo = kd0Lo + (uint32_t)s * (STG >> 4);
  const uint64_t kd0 = KD_HI | (uint64_t)kdLo, kd1 = kd0 + 2ull;
  if constexpr (N == 16) { mmaSTail_SS(S, qa0, kd0); mmaSTail_SS(S, qa1, kd1); }
  else if constexpr (N == 32) { mmaSHalf_SS(S, qa0, kd0); mmaSHalf_SS(S, qa1, kd1); }
  else if constexpr (N == 48) { mmaS48_SS(S, qa0, kd0); mmaS48_SS(S, qa1, kd1); }
  else { mmaS_SS(S, qa0, kd0); mmaS_SS(S, qa1, kd1); }
  wgCommit();
}

template <int N, bool IS_LAST, int STG, bool SKIP_BIAS = false, bool NO_FENCE = false, bool BIAS_T = false>
FL90_DEVI void loadQK8_4x4(int tq, int t, int s, uint32_t ph, int n, int tig,
                           uint64_t* full, uint32_t bBase0, uint32_t bBase1, uint32_t bBase2, uint32_t bBase3,
                           uint32_t kd0Lo, uint64_t qa, uint32_t (&S)[16]) {
  if constexpr (!SKIP_BIAS) {
    if (tq == 0) barWait(full + s, ph);
    loadBias4x4<N, STG, BIAS_T>(tq, s, bBase0, bBase1, bBase2, bBase3, S);
  }
  if constexpr (IS_LAST) {
    const int baseJ = t * BK + 2 * tig;
#pragma unroll
    for (int nb = N / 8 - 2; nb < N / 8; ++nb) {
      const int j = baseJ + nb * 8;
      if (j + 1 >= n) {
        if (j >= n) { S[2 * nb] = 0xfc00fc00u; S[2 * nb + 1] = 0xfc00fc00u; }
        else { S[2 * nb] = (S[2 * nb] & 0xffffu) | 0xfc000000u; S[2 * nb + 1] = (S[2 * nb + 1] & 0xffffu) | 0xfc000000u; }
      }
    }
  }
  if constexpr (!NO_FENCE) { fenceR(S); wgFence(); }
  constexpr uint64_t KD32_HI = ((uint64_t)(256 >> 4) << 32) | ((uint64_t)3 << 62);
  const uint64_t kd = KD32_HI | (uint64_t)(kd0Lo + (uint32_t)s * (STG >> 4));
  if constexpr (N == 16) mmaS8Tail_SS(S, qa, kd);
  else if constexpr (N == 32) mmaS8Half_SS(S, qa, kd);
  else if constexpr (N == 48) mmaS8_48_SS(S, qa, kd);
  else mmaS8_SS(S, qa, kd);
  wgCommit();
}

// Four lanes' 2-byte pairs of four 8-element groups to one group a lane, and back (a transpose is its own inverse).
FL90_DEVI uint2 lanes4x4(int tig, uint32_t w0, uint32_t w1) {
  const uint32_t r = __shfl_xor_sync(0xffffffffu, (tig & 2) ? w0 : w1, 2);
  const uint32_t a = (tig & 2) ? r : w0, b = (tig & 2) ? w1 : r;
  const uint32_t s = __shfl_xor_sync(0xffffffffu, (tig & 1) ? ((a & 0xffffu) | (b << 16)) : ((a >> 16) | (b & 0xffff0000u)), 1);
  return (tig & 1) ? make_uint2((s & 0xffffu) | (a & 0xffff0000u), (s >> 16) | (b & 0xffff0000u))
                   : make_uint2((a & 0xffffu) | (s << 16), (b & 0xffffu) | (s & 0xffff0000u));
}
// (the same for 4-byte pairs)
FL90_DEVI void lanes4x4w(int tig, uint32_t (&r)[4]) {
  const uint32_t s01 = __shfl_xor_sync(0xffffffffu, (tig & 1) ? r[0] : r[1], 1), s23 = __shfl_xor_sync(0xffffffffu, (tig & 1) ? r[2] : r[3], 1);
  const uint32_t p0 = (tig & 1) ? s01 : r[0], p1 = (tig & 1) ? r[1] : s01, q0 = (tig & 1) ? s23 : r[2], q1 = (tig & 1) ? r[3] : s23;
  const uint32_t u0 = __shfl_xor_sync(0xffffffffu, (tig & 2) ? p0 : q0, 2), u1 = __shfl_xor_sync(0xffffffffu, (tig & 2) ? p1 : q1, 2);
  if (tig & 2) { r[0] = u0; r[1] = u1; r[2] = q0; r[3] = q1; } else { r[0] = p0; r[1] = p1; r[2] = u0; r[3] = u1; }
}
FL90_DEVI float gateF(float v) { float th; asm("tanh.approx.f32 %0, %1;\n" : "=f"(th) : "f"(0.5f * v)); return fmaf(0.5f, th, 0.5f); }
FL90_DEVI float gate16(float v) { float th; asm("tanh.approx.f32 %0, %1;\n" : "=f"(th) : "f"(0.03125f * v)); return fmaf(0.5f, th, 0.5f); }
FL90_DEVI float2 e4x2f(uint32_t u16) {
  uint32_t h2;
  asm("cvt.rn.f16x2.e4m3x2 %0, %1;\n" : "=r"(h2) : "h"((uint16_t)u16));
  return __half22float2(asH2(h2));
}

template <bool APPROX, bool VSUB = false, bool GATHER_E8 = false, int GATED = 0, bool PIN_OVF = false>   // (GATED: 1 e4m3 out and gates, 2 bf16 out and f16 gates)
FL90_DEVI void writeOut4x4(const Params& p, int row0, int wg, int h, int qOff,
                           int warp, int g, int tig, const PVAcc4x4& acc, uint32_t ovfMask, uint32_t ovfBitLo) {
  const bool live = row0 + wg < p.rows;
  const float inv0 = acc.inv(0, 1.f), inv1 = acc.inv(1, 1.f);
  uint32_t bad = 0u;
#pragma unroll
  for (int side = 0; side < 2; ++side) {
    const float inv = side ? inv1 : inv0;
    const int i = qOff + warp * 16 + side * 8 + g;
    if constexpr (GATED == 2) {
      const bool on = live && i < p.n;
      const size_t W2 = (size_t)p.heads * 32;
      uint32_t r[4];
      if constexpr (LF_Q16_BYTES != 0 && APPROX) {
        if (p.qBytes) {
          uint2 gw = make_uint2(0u, 0u);
          if (on) gw = *reinterpret_cast<const uint2*>(p.gate8 + ((size_t)(row0 + wg) * p.n + i) * 8 * W2 + 6 * W2 + h * 32 + tig * 8);
          gw = lanes4x4(tig, gw.x, gw.y);
#pragma unroll
          for (int et = 0; et < 4; ++et) {
            const float2 fv = __half22float2(asH2(acc.o[2 * et + side]));
            const uint32_t gh = (et & 2) ? gw.y : gw.x;
            const float2 gv = e4x2f((et & 1) ? (gh >> 16) : (gh & 0xffffu));
            const __nv_bfloat162 b = __floats2bfloat162_rn(fv.x * inv * gate16(gv.x), fv.y * inv * gate16(gv.y));
            r[et] = *reinterpret_cast<const uint32_t*>(&b);
          }
        } else {
          uint32_t gw[4] = {0u, 0u, 0u, 0u};
          if (on) {
            const uint4 v = *reinterpret_cast<const uint4*>(reinterpret_cast<const half*>(p.gate8) + ((size_t)(row0 + wg) * p.n + i) * 4 * W2 + 3 * W2 + h * 32 + tig * 8);
            gw[0] = v.x; gw[1] = v.y; gw[2] = v.z; gw[3] = v.w;
          }
          lanes4x4w(tig, gw);
#pragma unroll
          for (int et = 0; et < 4; ++et) {
            const float2 fv = __half22float2(asH2(acc.o[2 * et + side])), gv = __half22float2(asH2(gw[et]));
            const __nv_bfloat162 b = __floats2bfloat162_rn(fv.x * inv * gateF(gv.x), fv.y * inv * gateF(gv.y));
            r[et] = *reinterpret_cast<const uint32_t*>(&b);
          }
        }
      } else {
        uint32_t gw[4] = {0u, 0u, 0u, 0u};
        if (on) {
          const uint4 v = *reinterpret_cast<const uint4*>(reinterpret_cast<const half*>(p.gate8) + ((size_t)(row0 + wg) * p.n + i) * 4 * W2 + 3 * W2 + h * 32 + tig * 8);
          gw[0] = v.x; gw[1] = v.y; gw[2] = v.z; gw[3] = v.w;
        }
        lanes4x4w(tig, gw);
#pragma unroll
        for (int et = 0; et < 4; ++et) {
          const float2 fv = __half22float2(asH2(acc.o[2 * et + side])), gv = __half22float2(asH2(gw[et]));
          const __nv_bfloat162 b = __floats2bfloat162_rn(fv.x * inv * gateF(gv.x), fv.y * inv * gateF(gv.y));
          r[et] = *reinterpret_cast<const uint32_t*>(&b);
        }
      }
      lanes4x4w(tig, r);
      if (on) {
        *reinterpret_cast<uint4*>(reinterpret_cast<half*>(p.out) + (size_t)(row0 + wg) * p.outRowStride
                                  + (size_t)i * p.outPosStride + h * 32 + tig * 8) = make_uint4(r[0], r[1], r[2], r[3]);
        const uint32_t ao[4] = { acc.o[side], acc.o[2 + side], acc.o[4 + side], acc.o[6 + side] };
        bad |= expCarry2_4(acc.sideMax(ao, side));
        if (!isfinite(inv)) bad |= 0x80008000u;
        if constexpr (APPROX) {
          if (ovfMask & (side ? (ovfBitLo << 1) : ovfBitLo)) { bad |= 0x80008000u; }
        }
        if constexpr (PIN_OVF) bad |= (ovfMask & 0x80008000u);
      }
    } else if constexpr (GATED == 1) {
      // (e4m3 out in the elements' own order, through the gates: x16 e4m3 of the row's own query tile)
      const bool on = live && i < p.n;
      const size_t W8 = (size_t)p.heads * 32;
      uint2 gw = make_uint2(0u, 0u);
      if (on) gw = *reinterpret_cast<const uint2*>(p.gate8 + ((size_t)(row0 + wg) * p.n + i) * (VSUB ? 2 : 8) * W8 + (VSUB ? 1 : 6) * W8 + h * 32 + tig * 8);
      gw = lanes4x4(tig, gw.x, gw.y);
      const float num = inv * p.e8Sc;
      uint32_t e[4];
#pragma unroll
      for (int et = 0; et < 4; ++et) {
        const float2 fv = __half22float2(asH2(acc.o[2 * et + side]));
        const uint32_t gh = (et & 2) ? gw.y : gw.x;
        const float2 gv = e4x2f((et & 1) ? (gh >> 16) : (gh & 0xffffu));
        uint16_t q;
        asm("cvt.rn.satfinite.e4m3x2.f32 %0, %2, %1;\n" : "=h"(q) : "f"(fv.x * num * gate16(gv.x)), "f"(fv.y * num * gate16(gv.y)));
        e[et] = q;
      }
      const uint2 out2 = lanes4x4(tig, e[0] | (e[1] << 16), e[2] | (e[3] << 16));
      if (on) {
        *reinterpret_cast<uint2*>(reinterpret_cast<uint8_t*>(p.out) + (size_t)(row0 + wg) * p.outRowStride
                                  + (size_t)i * p.outPosStride + h * 32 + tig * 8) = out2;
        const uint32_t ao[4] = { acc.o[side], acc.o[2 + side], acc.o[4 + side], acc.o[6 + side] };
        bad |= expCarry2_4(acc.sideMax(ao, side));
        if (!isfinite(inv)) bad |= 0x80008000u;
        if constexpr (APPROX) {
          if (ovfMask & (side ? (ovfBitLo << 1) : ovfBitLo)) { bad |= 0x80008000u; }
        }
        if constexpr (PIN_OVF) bad |= (ovfMask & 0x80008000u);
      }
    } else if constexpr (GATHER_E8) {
      uint32_t e0, e1, e2, e3;
      if constexpr (VSUB) {
        e0 = acc.packOutSubE8(0, side, inv, p.vShift);
        e1 = acc.packOutSubE8(1, side, inv, p.vShift);
        e2 = acc.packOutSubE8(2, side, inv, p.vShift);
        e3 = acc.packOutSubE8(3, side, inv, p.vShift);
      } else {
        e0 = acc.packOutE8(0, side, inv);
        e1 = acc.packOutE8(1, side, inv);
        e2 = acc.packOutE8(2, side, inv);
        e3 = acc.packOutE8(3, side, inv);
      }
      const uint32_t w0 = e0 | (e1 << 16), w1 = e2 | (e3 << 16);
      const uint32_t s = __shfl_xor_sync(0xffffffffu, (tig & 1) ? w0 : w1, 1);
      if (live && i < p.n) {
        const uint2 out2 = (tig & 1) ? make_uint2(s, w1) : make_uint2(w0, s);
        const int byteOff = ((tig >> 1) << 3) + ((tig & 1) << 4);
        *reinterpret_cast<uint2*>(reinterpret_cast<uint8_t*>(p.out) + (size_t)(row0 + wg) * p.outRowStride
                                  + (size_t)i * p.outPosStride + h * 32 + byteOff) = out2;
        const uint32_t ao[4] = { acc.o[side], acc.o[2 + side], acc.o[4 + side], acc.o[6 + side] };
        bad |= expCarry2_4(acc.sideMax(ao, side));
        if constexpr (APPROX) {
          if (!isfinite(inv) || (ovfMask & (side ? (ovfBitLo << 1) : ovfBitLo))) { bad |= 0x80008000u; }
        }
      }
    } else {
#if defined(LF_FL16_4X4_TU) && LF_O16_BYTES != 0
      if constexpr (APPROX) {
        if (p.out8) {
          uint32_t e0, e1, e2, e3;
          if constexpr (VSUB) {
            e0 = acc.packOutSubE8(0, side, inv, p.vShift);
            e1 = acc.packOutSubE8(1, side, inv, p.vShift);
            e2 = acc.packOutSubE8(2, side, inv, p.vShift);
            e3 = acc.packOutSubE8(3, side, inv, p.vShift);
          } else {
            e0 = acc.packOutE8(0, side, inv);
            e1 = acc.packOutE8(1, side, inv);
            e2 = acc.packOutE8(2, side, inv);
            e3 = acc.packOutE8(3, side, inv);
          }
          const uint32_t w0 = e0 | (e1 << 16), w1 = e2 | (e3 << 16);
          const uint32_t s = __shfl_xor_sync(0xffffffffu, (tig & 1) ? w0 : w1, 1);
          if (live && i < p.n) {
            const uint2 out2 = (tig & 1) ? make_uint2(s, w1) : make_uint2(w0, s);
            const int byteOff = ((tig >> 1) << 3) + ((tig & 1) << 4);
            *reinterpret_cast<uint2*>(reinterpret_cast<uint8_t*>(p.out) + (size_t)(row0 + wg) * p.outRowStride
                                      + (size_t)i * p.outPosStride + h * 32 + byteOff) = out2;
            const uint32_t ao[4] = { acc.o[side], acc.o[2 + side], acc.o[4 + side], acc.o[6 + side] };
            bad |= expCarry2_4(acc.sideMax(ao, side));
            if (!isfinite(inv) || (ovfMask & (side ? (ovfBitLo << 1) : ovfBitLo))) { bad |= 0x80008000u; }
            if constexpr (PIN_OVF) bad |= (ovfMask & 0x80008000u);
          }
          continue;
        }
      }
#endif
      uint32_t r[4];
#pragma unroll
      for (int et = 0; et < 4; ++et) {
        if constexpr (VSUB) r[et] = acc.packOutSub(et, side, inv, p.vShift);
        else                r[et] = acc.packOut(et, side, inv);
      }
      const uint32_t s01 = __shfl_xor_sync(0xffffffffu, (tig & 1) ? r[0] : r[1], 1);
      const uint32_t s23 = __shfl_xor_sync(0xffffffffu, (tig & 1) ? r[2] : r[3], 1);
      const uint32_t p0 = (tig & 1) ? s01 : r[0], p1 = (tig & 1) ? r[1] : s01;
      const uint32_t q0v = (tig & 1) ? s23 : r[2], q1v = (tig & 1) ? r[3] : s23;
      const uint32_t u0 = __shfl_xor_sync(0xffffffffu, (tig & 2) ? p0 : q0v, 2);
      const uint32_t u1 = __shfl_xor_sync(0xffffffffu, (tig & 2) ? p1 : q1v, 2);
      if (live && i < p.n) {
        const uint4 out4 = (tig & 2) ? make_uint4(u0, u1, q0v, q1v) : make_uint4(p0, p1, u0, u1);
        *reinterpret_cast<uint4*>(reinterpret_cast<half*>(p.out) + (size_t)(row0 + wg) * p.outRowStride
                                  + (size_t)i * p.outPosStride + h * 32 + tig * 8) = out4;
        bad |= expCarry2_4(acc.sideMax(r, side));
        if constexpr (APPROX) {
          if (!isfinite(inv) || (ovfMask & (side ? (ovfBitLo << 1) : ovfBitLo))) { bad |= 0x80008000u; }
        }
        if constexpr (PIN_OVF) bad |= (ovfMask & 0x80008000u);
      }
    }
  }
  if ((bad & 0x80008000u) && p.pvOvf) { atomicExch(p.pvOvf, 1u); }
}
#endif


}  // namespace fl90
