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

static SplitTail computeSplitTail(int n, int rows, int heads, int G) {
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

static BalSched computeBalSchedGS(int items, int G, int h, int s) {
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

static BalSched computeBalSched(int n, int items, int G) {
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
      uint32_t gw[4] = {0u, 0u, 0u, 0u};
      if (on) {
        const uint4 v = *reinterpret_cast<const uint4*>(reinterpret_cast<const half*>(p.gate8) + ((size_t)(row0 + wg) * p.n + i) * 4 * W2 + 3 * W2 + h * 32 + tig * 8);
        gw[0] = v.x; gw[1] = v.y; gw[2] = v.z; gw[3] = v.w;
      }
      lanes4x4w(tig, gw);
      uint32_t r[4];
#pragma unroll
      for (int et = 0; et < 4; ++et) {
        const float2 fv = __half22float2(asH2(acc.o[2 * et + side])), gv = __half22float2(asH2(gw[et]));
        const __nv_bfloat162 b = __floats2bfloat162_rn(fv.x * inv * gateF(gv.x), fv.y * inv * gateF(gv.y));
        r[et] = *reinterpret_cast<const uint32_t*>(&b);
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

// X85/X120: 16-bit R=4 rows x TQ=4 query tiles (PV_HACC EF16, NST=2, QSLOTS=1, 198,704 B SMEM).
// When QWG=true, quads assign 1 query tile per consumer WG across 4 rows (4x fewer bias ldmatrix loads,
// 16-word S + 16-word held bias, interleaved ex2 + PV MMA), while triplets keep row-per-WG (all 4 WGs active).
template <int LAST, bool ROW_HEADS, bool APPROX, bool SPLIT, bool QWG = false, bool BS3 = false, bool BIAS_T = false, int PAIR8 = 0, bool GATED = false>
__global__ void __launch_bounds__(640, 1) streamRows16_4x4K(const __grid_constant__ Params p, const __grid_constant__ SplitTail st) {
#if LF_FL90
  constexpr bool IS_P8 = (PAIR8 > 0);
  static_assert(!IS_P8 || (!SPLIT && ((QWG && BS3) || (!APPROX && !QWG))), "PAIR8 requires (!SPLIT && (QWG+BS3 or !APPROX))");
  constexpr int D = 32, NST = 2, QSLOTS = 1;
  constexpr int KV_ROW = BK * D * 4;
  constexpr int KV0_OFF = IS_P8 ? (6 * BIAS_B) : (4 * BIAS_B);
  constexpr int KV1_OFF = 2 * BIAS_B;
  constexpr int STG = KV0_OFF + 4 * KV_ROW;
  constexpr int Q_TILE = 4 * BQ * D * 2;
  constexpr int Q_QUAD = 4 * Q_TILE;
  constexpr int O_ONES = NST * STG;
  constexpr int O_Q = O_ONES + 2048;
  constexpr int O_BARS = O_Q + QSLOTS * Q_QUAD;
  constexpr int TOTAL_B = O_BARS + (2 * NST + 2 * QSLOTS) * 8;
  static_assert(TOTAL_B <= 232448, "streamRows16_4x4K smem");
  extern __shared__ __align__(1024) uint8_t smem[];
  uint64_t* full   = reinterpret_cast<uint64_t*>(smem + O_BARS);
  uint64_t* empty  = full + NST;
  uint64_t* qFull  = empty + NST;
  uint64_t* qEmpty = qFull + QSLOTS;
  const int tid = threadIdx.x, wg = LF_FL16_4X4_OPT ? __shfl_sync(~0u, tid >> 7, 0) : (tid >> 7), lane = tid & 31;
  const int n = p.n, heads = p.heads, tiles = (n + BK - 1) / BK;
  const int qt1 = (n + BQ - 1) / BQ, rg4 = (p.rows + 3) / 4;
  const int qtp = (qt1 + 3) / 4;
  const int nQuad = qt1 - 3 * qtp;
  const int nTrip = qtp - nQuad;
  const bool p8Rem1 = (PAIR8 == 2) && ((qt1 & 3) == 1);
  const int qFullP8 = p8Rem1 ? ((qt1 - 5) >> 2) : ((qt1 - 2) >> 2);
  const int perRowP8 = qFullP8 + (p8Rem1 ? 1 : 0);
  const int perSgP8 = 2 * perRowP8 + 1, rg8 = rg4 >> 1;
  const int totalItemsP8 = rg8 * heads * perSgP8;
  const bool use3w = (st.kvFirst == 3);
  if (tid == 0) {
    for (int s = 0; s < NST; ++s) { barInit(full + s, use3w ? 2 : 1); barInit(empty + s, 16); }
    barInit(qFull, 1); barInit(qEmpty, 16);
    asm volatile("fence.mbarrier_init.release.cluster;\n" ::: "memory");
  }
  const uint32_t onesH2 = asU32(__float2half2_rn(1.f / p.outSc));
  if (tid < 512) reinterpret_cast<uint32_t*>(smem + O_ONES)[tid] = onesH2;
  asm volatile("fence.proxy.async.shared::cta;\n" ::: "memory");
  __syncthreads();
  PDL_WAIT();
  PDL_TRIGGER();
  auto gcdInt = [](int a, int b) { while (b) { int t = a % b; a = b; b = t; } return a; };
  const int G = (int)gridDim.x;
  const int rotMode = (IS_P8 || nTrip == 0 || gcdInt(G, qtp) == 1) ? 0
                    : (gcdInt(G + 1, qtp) == 1) ? 1
                    : (gcdInt(G + 3, qtp) == 1) ? 3 : 5;
  auto itemAt = [&](int k, int& q0, int& row0, int& h, bool& isTrip, bool& isPair) -> bool {
    if constexpr (IS_P8) {
      const int item = (int)blockIdx.x + k * G;
      if (item >= totalItemsP8) return false;
      int sg, qi;
      if constexpr (ROW_HEADS) {
        const int hp = heads * perSgP8;
        sg = item / hp; const int rem = item - sg * hp;
        h = rem / perSgP8; qi = rem - h * perSgP8;
      } else {
        const int sp = rg8 * perSgP8;
        h = item / sp; const int rem = item - h * sp;
        sg = rem / perSgP8; qi = rem - sg * perSgP8;
      }
      if (qi < perRowP8) {
        isPair = false; isTrip = p8Rem1 && (qi == qFullP8); row0 = (sg << 3); q0 = (qi << 2) * BQ;
      } else if (qi < 2 * perRowP8) {
        const int lq = qi - perRowP8;
        isPair = false; isTrip = p8Rem1 && (lq == qFullP8); row0 = (sg << 3) + 4; q0 = (lq << 2) * BQ;
      } else {
        isPair = true; isTrip = false; row0 = (sg << 3); q0 = (qt1 - 2) * BQ;
      }
      return true;
    } else if constexpr (SPLIT) {
      isPair = false;
      const int c = (int)blockIdx.x;
      int grp, qTile0;
      if (k < st.qHeavy) {
        const int qIdx = k * G + c;
        if (qIdx < st.unsplitQ) { grp = qIdx / st.qtp; qTile0 = (qIdx - grp * st.qtp) * 4; }
        else {
          const int rem = qIdx - st.unsplitQ, qRem = st.qtp - 3;
          const int sg = rem / qRem;
          grp = (st.groups - st.S) + sg;
          qTile0 = (rem - sg * qRem) * 4;
        }
        isTrip = false;
      } else if (c < st.X) {
        if (k > st.K) return false;
        const int tIdx = (k - st.qHeavy) * st.X + c;
        grp = (st.groups - st.S) + (tIdx >> 2);
        qTile0 = 4 * (st.qtp - 3) + 3 * (tIdx & 3);
        isTrip = true;
      } else {
        if (k >= st.K) return false;
        const int qIdx = st.qHeavy * G + (k - st.qHeavy) * (G - st.X) + (c - st.X);
        if (qIdx < st.unsplitQ) { grp = qIdx / st.qtp; qTile0 = (qIdx - grp * st.qtp) * 4; }
        else {
          const int rem = qIdx - st.unsplitQ, qRem = st.qtp - 3;
          const int sg = rem / qRem;
          grp = (st.groups - st.S) + sg;
          qTile0 = (rem - sg * qRem) * 4;
        }
        isTrip = false;
      }
      if constexpr (ROW_HEADS) {
        const int rg = grp / heads; h = grp - rg * heads; row0 = rg * 4;
      } else {
        h = grp / rg4; const int rg = grp - h * rg4; row0 = rg * 4;
      }
      q0 = qTile0 * BQ;
      return true;
    } else {
      isPair = false;
      const int b = (rotMode == 0) ? (int)blockIdx.x : (((int)blockIdx.x + k * rotMode) % G);
      const int item = b + k * G;
      if (item >= p.items) return false;
      int qi;
      if constexpr (ROW_HEADS) {
        const int g = item / qtp;
        qi = item - g * qtp;
        if (st.headPair && heads == 4) {
          const int hi = (g >= 2 * rg4), x = g - hi * (2 * rg4);
          row0 = 4 * (x >> 1); h = (hi << 1) + (x & 1);
        } else {
          const int rg = g / heads; h = g - rg * heads; row0 = rg * 4;
        }
      } else {
        const int hq = rg4 * qtp;
        h = item / hq; const int rem = item - h * hq, rg = rem / qtp;
        qi = rem - rg * qtp; row0 = rg * 4;
      }
      isTrip = (qi >= nQuad);
      q0 = (isTrip ? (nQuad * 4 + (qi - nQuad) * 3) : (qi * 4)) * BQ;
      return true;
    }
  };
  if (wg == 4) {
    asm volatile("setmaxnreg.dec.sync.aligned.u32 32;\n" ::: "memory");
    const int pTid = tid & 127;
    const bool hintB = p.bHint != 0;
    uint64_t polB = 0;
    if (hintB) asm("createpolicy.fractional.L2::evict_last.b64 %0, 1.0;\n" : "=l"(polB));
    auto tma3B = [&](uint32_t dst, const CUtensorMap* m, uint64_t* bar, int c0, int c1, int c2) {
      tma3H(hintB, polB, dst, m, bar, c0, c1, c2);
    };
    if (use3w) {
      if (pTid == 0) {
        uint32_t u = 0;
        int q0, row0, h; bool isTrip, isPair;
        for (int k = 0; itemAt(k, q0, row0, h, isTrip, isPair); ++k) {
          const uint32_t bBytes = isPair ? (uint32_t)(2 * BIAS_B) : (isTrip ? (uint32_t)(3 * BIAS_B) : (uint32_t)(4 * BIAS_B));
#pragma unroll 1
          for (int t = 0; t < tiles; ++t, ++u) {
            const int s = (int)(u & 1u);
            if (u >= NST) {
              barWait(empty + s, ((u >> 1) - 1u) & 1u);
              if constexpr (LF_FL16_4X4_OPT) asm volatile("fence.proxy.async.shared::cta;\n" ::: "memory");
            }
            const uint32_t stgAddr = su(smem) + (uint32_t)s * STG;
            barExpect(full + s, bBytes);
            auto tmaB = [&](uint32_t d, int qc) { if constexpr (BIAS_T) tma3B(d, &p.mb, full + s, qc, t * BK, h); else tma3B(d, &p.mb, full + s, t * BK, qc, h); };
            tmaB(stgAddr,              q0);
            tmaB(stgAddr + BIAS_B,     q0 + BQ);
            if (!isPair) {
              tmaB(stgAddr + 2 * BIAS_B, q0 + 2 * BQ);
              if (!isTrip) tmaB(stgAddr + 3 * BIAS_B, q0 + 3 * BQ);
            }
          }
        }
      } else if (pTid == 32) {
        uint32_t u = 0;
        int q0, row0, h; bool isTrip, isPair;
        constexpr uint32_t kv1Bytes = (uint32_t)(4 * KV_ROW);
        for (int k = 0; itemAt(k, q0, row0, h, isTrip, isPair); ++k) {
          const uint32_t kvBytes = isPair ? (2u * kv1Bytes) : kv1Bytes;
#pragma unroll 1
          for (int t = 0; t < tiles; ++t, ++u) {
            const int s = (int)(u & 1u);
            if (u >= NST) {
              barWait(empty + s, ((u >> 1) - 1u) & 1u);
              if constexpr (LF_FL16_4X4_OPT) asm volatile("fence.proxy.async.shared::cta;\n" ::: "memory");
            }
            const uint32_t stgAddr = su(smem) + (uint32_t)s * STG;
            barExpect(full + s, kvBytes);
            auto tmaKv = [&](uint32_t dst, int rBase) {
              if (p.pv8tPack) {
                tma3(dst, &p.mk8, full + s, 0, (t * 4 + h) * 256, rBase >> 2);
              } else {
                asm volatile("cp.async.bulk.tensor.4d.shared::cluster.global.mbarrier::complete_tx::bytes "
                             "[%0], [%1, {%3, %4, %5, %6}], [%2];\n"
                             :: "r"(dst), "l"(&p.mk8), "r"(su(full + s)),
                                "r"(h * D), "r"(t * BK), "r"(1), "r"(rBase) : "memory");
              }
            };
            tmaKv(stgAddr + KV0_OFF, row0);
            if constexpr (PAIR8) { if (isPair) tmaKv(stgAddr + KV1_OFF, row0 + 4); }
          }
        }
      } else if (pTid == 64) {
        int q0, row0, h; bool isTrip, isPair;
        const uint32_t qDst = su(smem) + O_Q;
        for (int k = 0; itemAt(k, q0, row0, h, isTrip, isPair); ++k) {
          if (k > 0) barWait(qEmpty, (uint32_t)((k - 1) & 1));
          const int qC0 = p.qHp ? 0 : (h * D), qR0 = row0 + h * p.qHp;
          barExpect(qFull, isTrip ? (uint32_t)(3 * Q_TILE) : (uint32_t)Q_QUAD);
          tma3(qDst,              &p.mq8, qFull, qC0, q0,          qR0);
          tma3(qDst + Q_TILE,     &p.mq8, qFull, qC0, q0 + BQ,     qR0);
          if constexpr (PAIR8) {
            if (isPair) {
              tma3(qDst + 2 * Q_TILE, &p.mq8, qFull, qC0, q0,      qR0 + 4);
              tma3(qDst + 3 * Q_TILE, &p.mq8, qFull, qC0, q0 + BQ, qR0 + 4);
            } else {
              tma3(qDst + 2 * Q_TILE, &p.mq8, qFull, qC0, q0 + 2 * BQ, qR0);
              if (!isTrip) tma3(qDst + 3 * Q_TILE, &p.mq8, qFull, qC0, q0 + 3 * BQ, qR0);
            }
          } else {
            tma3(qDst + 2 * Q_TILE, &p.mq8, qFull, qC0, q0 + 2 * BQ, qR0);
            if (!isTrip) tma3(qDst + 3 * Q_TILE, &p.mq8, qFull, qC0, q0 + 3 * BQ, qR0);
          }
        }
      }
    } else if (pTid == 0) {
      uint32_t u = 0;
      int q0, row0, h; bool isTrip, isPair;
      const uint32_t qDst = su(smem) + O_Q;
      for (int k = 0; itemAt(k, q0, row0, h, isTrip, isPair); ++k) {
        const uint32_t stgBytes = IS_P8 ? (isPair ? (uint32_t)(2 * BIAS_B + 8 * KV_ROW) : (uint32_t)((isTrip ? 3 : 4) * BIAS_B + 4 * KV_ROW))
                                        : (isTrip ? (uint32_t)(STG - BIAS_B) : (uint32_t)STG);
        auto issueKV = [&](int t) {
          const int s = (int)(u & 1u);
          if (u >= NST) {
            barWait(empty + s, ((u >> 1) - 1u) & 1u);
            if constexpr (LF_FL16_4X4_OPT) asm volatile("fence.proxy.async.shared::cta;\n" ::: "memory");
          }
          const uint32_t stgAddr = su(smem) + (uint32_t)s * STG;
          barExpect(full + s, stgBytes);
          auto tmaKv = [&](uint32_t dst, int rBase) {
            if (p.pv8tPack) {
              tma3(dst, &p.mk8, full + s, 0, (t * 4 + h) * 256, rBase >> 2);
            } else {
              asm volatile("cp.async.bulk.tensor.4d.shared::cluster.global.mbarrier::complete_tx::bytes "
                           "[%0], [%1, {%3, %4, %5, %6}], [%2];\n"
                           :: "r"(dst), "l"(&p.mk8), "r"(su(full + s)),
                              "r"(h * D), "r"(t * BK), "r"(1), "r"(rBase) : "memory");
            }
          };
          tmaKv(stgAddr + KV0_OFF, row0);
          if constexpr (PAIR8) { if (isPair) tmaKv(stgAddr + KV1_OFF, row0 + 4); }
          auto tmaB = [&](uint32_t d, int qc) { if constexpr (BIAS_T) tma3B(d, &p.mb, full + s, qc, t * BK, h); else tma3B(d, &p.mb, full + s, t * BK, qc, h); };
          tmaB(stgAddr,              q0);
          tmaB(stgAddr + BIAS_B,     q0 + BQ);
          if (!isPair) {
            tmaB(stgAddr + 2 * BIAS_B, q0 + 2 * BQ);
            if (!isTrip) tmaB(stgAddr + 3 * BIAS_B, q0 + 3 * BQ);
          }
          ++u;
        };
        const int tStart = (k > 0 && st.kvFirst) ? 1 : 0;
        for (int t = 0; t < tStart; ++t) issueKV(t);
        if (k > 0) barWait(qEmpty, (uint32_t)((k - 1) & 1));
        const int qC0 = p.qHp ? 0 : (h * D), qR0 = row0 + h * p.qHp;
        barExpect(qFull, isTrip ? (uint32_t)(3 * Q_TILE) : (uint32_t)Q_QUAD);
        tma3(qDst,              &p.mq8, qFull, qC0, q0,          qR0);
        tma3(qDst + Q_TILE,     &p.mq8, qFull, qC0, q0 + BQ,     qR0);
        if constexpr (PAIR8) {
          if (isPair) {
            tma3(qDst + 2 * Q_TILE, &p.mq8, qFull, qC0, q0,      qR0 + 4);
            tma3(qDst + 3 * Q_TILE, &p.mq8, qFull, qC0, q0 + BQ, qR0 + 4);
          } else {
            tma3(qDst + 2 * Q_TILE, &p.mq8, qFull, qC0, q0 + 2 * BQ, qR0);
            if (!isTrip) tma3(qDst + 3 * Q_TILE, &p.mq8, qFull, qC0, q0 + 3 * BQ, qR0);
          }
        } else {
          tma3(qDst + 2 * Q_TILE, &p.mq8, qFull, qC0, q0 + 2 * BQ, qR0);
          if (!isTrip) tma3(qDst + 3 * Q_TILE, &p.mq8, qFull, qC0, q0 + 3 * BQ, qR0);
        }
#pragma unroll 1
        for (int t = tStart; t < tiles; ++t) {
          issueKV(t);
        }
      }
    }
    return;
  }
  asm volatile("setmaxnreg.inc.sync.aligned.u32 112;\n" ::: "memory");
  const int warp = (tid >> 5) & 3, g = lane >> 2, tig = lane & 3;
  const float qs = p.scale * LOG2E;
  const uint32_t smBase = su(smem);
  uint32_t bBase0, bBase1, bBase2, bBase3;
  if constexpr (BIAS_T) {
    const int trow = ((lane & 16) >> 1) + (lane & 7);
    const int tcol = warp * 2 + ((lane >> 3) & 1);
    bBase0 = smBase + ((uint32_t)trow * 128u + (((uint32_t)tcol ^ ((uint32_t)lane & 7u)) << 4));
    bBase1 = BS3 ? 0u : (bBase0 + 2048u);
    bBase2 = BS3 ? 0u : (bBase0 + 4096u);
    bBase3 = BS3 ? 0u : (bBase0 + 6144u);
  } else {
    const int brow = warp * 16 + (lane & 15), bkb = lane >> 4;
    bBase0 = smBase + ((uint32_t)brow * 128u + (((uint32_t)(0 + bkb) ^ ((uint32_t)brow & 7u)) << 4));
    bBase1 = BS3 ? 0u : (smBase + ((uint32_t)brow * 128u + (((uint32_t)(2 + bkb) ^ ((uint32_t)brow & 7u)) << 4)));
    bBase2 = BS3 ? 0u : (smBase + ((uint32_t)brow * 128u + (((uint32_t)(4 + bkb) ^ ((uint32_t)brow & 7u)) << 4)));
    bBase3 = BS3 ? 0u : (smBase + ((uint32_t)brow * 128u + (((uint32_t)(6 + bkb) ^ ((uint32_t)brow & 7u)) << 4)));
  }
  const uint32_t q0Off = BS3 ? 0u : (O_Q + (uint32_t)wg * 4096u);
  const uint32_t startStepS = ((uint32_t)STG >> 4) - ((uint32_t)STG << 12);
  uint32_t u = 0;
  int q0, row0, h; bool isTrip, isPair;
  for (int k = 0; itemAt(k, q0, row0, h, isTrip, isPair); ++k) {
    barWait(qFull, (uint32_t)(k & 1));
    auto scaleQTile = [&](uint32_t byteOff) __attribute__((always_inline)) {
      half* qp = reinterpret_cast<half*>(smem + byteOff);
#pragma unroll
      for (int rr = 0; rr < 2; ++rr) {
        const int r = warp * 16 + g + rr * 8;
        const int col = (tig ^ ((r >> 1) & 3)) * 8;
        uint4 v = *reinterpret_cast<const uint4*>(qp + r * D + tig * 8);
        uint32_t* u4 = reinterpret_cast<uint32_t*>(&v);
#pragma unroll
        for (int j = 0; j < 4; ++j) {
          float2 f = __half22float2(asH2(u4[j]));
          if (p.qBias) { f.x += p.qBias[h * D + col + 2 * j]; f.y += p.qBias[h * D + col + 2 * j + 1]; }
          u4[j] = asU32(__floats2half2_rn(f.x * qs, f.y * qs));
        }
        *reinterpret_cast<uint4*>(qp + r * D + tig * 8) = v;
      }
    };
    if (!p.qPre) {
      if constexpr (QWG) {
        if (PAIR8 != 1 && isTrip) {
          if constexpr (BS3) {
            const int wgU = __shfl_sync(~0u, wg, 0);
            const uint32_t tqA = (wgU < 2) ? 0u : 2u, rA0 = (uint32_t)((wgU & 1) * 2);
            scaleQTile(O_Q + tqA * Q_TILE + rA0 * 4096u);
            scaleQTile(O_Q + tqA * Q_TILE + (rA0 + 1u) * 4096u);
            scaleQTile(O_Q + Q_TILE + (uint32_t)wgU * 4096u);
          } else {
            scaleQTile(q0Off);
            scaleQTile(q0Off + Q_TILE);
            scaleQTile(q0Off + 2u * Q_TILE);
          }
        } else {
          const uint32_t qWgOff = O_Q + (uint32_t)wg * Q_TILE;
          scaleQTile(qWgOff);
          scaleQTile(qWgOff + 4096u);
          scaleQTile(qWgOff + 8192u);
          scaleQTile(qWgOff + 12288u);
        }
      } else {
        scaleQTile(q0Off);
        scaleQTile(q0Off + Q_TILE);
        scaleQTile(q0Off + 2u * Q_TILE);
        if (!isTrip) scaleQTile(q0Off + 3u * Q_TILE);
      }
      asm volatile("fence.proxy.async.shared::cta;\n" ::: "memory");
      asm volatile("barrier.cta.sync %0, 128;\n" :: "r"(wg + 1) : "memory");
    }
    if (PAIR8 != 1 && isTrip) {
      if constexpr (QWG && BS3) {
        const int wgU = __shfl_sync(~0u, wg, 0);
        const int tqA = (wgU < 2) ? 0 : 2, rA0 = (wgU & 1) * 2;
        const uint32_t qA0Addr = __shfl_sync(~0u, smBase + O_Q + (uint32_t)tqA * Q_TILE + (uint32_t)rA0 * 4096u, 0);
        const uint32_t qBAddr  = __shfl_sync(~0u, smBase + O_Q + Q_TILE + (uint32_t)wgU * 4096u, 0);
        const uint32_t kBase0  = __shfl_sync(~0u, smBase + (uint32_t)KV0_OFF, 0);
        const uint32_t kdBase0 = (uint32_t)desc64(kBase0);
        constexpr uint32_t KD_RSTEP = KV_ROW >> 4;
        const uint32_t vBase3  = kBase0 + 4096u + 3u * KV_ROW;
        const uint32_t vStart3 = __shfl_sync(~0u, (vBase3 >> 4) + ((su(smem + O_ONES) - vBase3) << 12), 0);
        constexpr uint64_t V_RPOS = 0x01fffe00ull;
        PVAcc4x4 a0{}, a1{}, a2{};
        __half2 peaks0 = __float2half2_rn(-65504.f), peaks1 = __float2half2_rn(-65504.f), peaks2 = __float2half2_rn(-65504.f);
        __half2 thresh0 = __float2half2_rn(-65504.f), thresh1 = __float2half2_rn(-65504.f), thresh2 = __float2half2_rn(-65504.f);
        uint32_t bFold0 = 0u, bFold1 = 0u, bFold2 = 0u, ovfMask = 0u;
        uint32_t biasA[16], carry[16];
        int curS = (int)(u & 1u); uint32_t curPh = (u >> 1) & 1u;
        barWait(full + curS, curPh);
        loadBiasMaskXor4x4<64, false, STG, BIAS_T>(0, tqA, curS, n, tig, bBase0, biasA);
#define STEP3_16_BS(T_IDX, FIRST, CW, CLAST, HASNXT, NW, NLAST) do { \
          const uint64_t vdTile3 = ((2ull << 62) | (32ull << 32)) | (uint64_t)(vStart3 + (uint32_t)curS * startStepS + (uint32_t)(CW / 16 - 1) * (64u - (64u << 16))); \
          copyBias4x4<CW>(biasA, carry); \
          issueQK16_4x4<CW, STG>(curS, kdBase0 + (uint32_t)rA0 * KD_RSTEP, qA0Addr, carry); \
          issueQK16_4x4<CW, STG>(curS, kdBase0 + (uint32_t)(rA0 + 1) * KD_RSTEP, qA0Addr + 4096u, biasA); \
          asm volatile("wgmma.wait_group.sync.aligned 1;\n" ::: "memory"); \
          fenceR(carry); \
          softmaxPV_4x4_vd<CW, FIRST, APPROX, (LF_FL16_4X4_OPT ? 2 : 1), 0, STG, BIAS_T>(curS, vdTile3 + (uint64_t)(3 - rA0) * V_RPOS, carry, a0, peaks0, thresh0, bFold0, ovfMask, 1u, biasA); \
          asm volatile("wgmma.wait_group.sync.aligned 1;\n" ::: "memory"); \
          fenceR(biasA); \
          if constexpr (LF_FL16_4X4_OPT && CW == 64 && !(CLAST)) { \
            softmaxPV16_T1F<FIRST, APPROX, STG, BIAS_T>(T_IDX, curS, n, tig, bBase0, vdTile3 + (uint64_t)(2 - rA0) * V_RPOS, kdBase0 + (uint32_t)wgU * KD_RSTEP, qBAddr, biasA, carry, a0, a1, peaks1, thresh1, bFold1, ovfMask, 4u); \
          } else { \
            softmaxPV_4x4_vd<CW, FIRST, APPROX, (LF_FL16_4X4_OPT ? 2 : 1), 0, STG, BIAS_T>(curS, vdTile3 + (uint64_t)(2 - rA0) * V_RPOS, biasA, a1, peaks1, thresh1, bFold1, ovfMask, 4u, carry); \
            asm volatile("wgmma.wait_group.sync.aligned 1;\n" ::: "memory"); \
            fenceR(carry); a0.fence(); \
            loadBiasMaskXor4x4<CW, CLAST, STG, BIAS_T>(T_IDX, 1, curS, n, tig, bBase0, carry); \
            issueQK16_4x4<CW, STG>(curS, kdBase0 + (uint32_t)wgU * KD_RSTEP, qBAddr, carry); \
          } \
          wgWait0(); fenceR(biasA); a1.fence(); fenceR(carry); \
          if constexpr (!(HASNXT)) { __syncwarp(); if (lane == 0) barArrive(qEmpty); } \
          softmaxPV_4x4_vd<CW, FIRST, APPROX, (LF_FL16_4X4_OPT ? 2 : 1), 0, STG, BIAS_T>(curS, vdTile3 + (uint64_t)(3 - wgU) * V_RPOS, carry, a2, peaks2, thresh2, bFold2, ovfMask, 16u, biasA); \
          if constexpr (HASNXT) { \
            int nxtS = curS ^ 1; uint32_t nxtPh = curPh ^ (uint32_t)(nxtS == 0); \
            if constexpr (LF_FL16_4X4_OPT && (APPROX || GATED)) { \
              wgWait0(); fenceR(carry); a2.fence(); \
              __syncwarp(); if (lane == 0) barArrive(empty + curS); \
              barWait(full + nxtS, nxtPh); \
              loadBiasMaskXor4x4<NW, NLAST, STG, BIAS_T>((T_IDX) + 1, tqA, nxtS, n, tig, bBase0, biasA); \
            } else { \
              barWait(full + nxtS, nxtPh); \
              loadBiasMaskXor4x4<NW, NLAST, STG, BIAS_T>((T_IDX) + 1, tqA, nxtS, n, tig, bBase0, biasA); \
              wgWait0(); fenceR(carry); a2.fence(); \
              if constexpr (!LF_FL16_4X4_OPT) asm volatile("fence.proxy.async.shared::cta;\n" ::: "memory"); \
              __syncwarp(); if (lane == 0) barArrive(empty + curS); \
            } \
            curS = nxtS; curPh = nxtPh; \
          } else { \
            wgWait0(); fenceR(carry); a2.fence(); \
            if constexpr (LF_FL16_4X4_OPT) ovfMask |= (carry[CW / 4 - 1] & 0x80008000u); \
            if constexpr (!LF_FL16_4X4_OPT) asm volatile("fence.proxy.async.shared::cta;\n" ::: "memory"); \
            __syncwarp(); if (lane == 0) barArrive(empty + curS); \
          } \
        } while (0)
        STEP3_16_BS(0, true, 64, false, true, 64, false); ++u;
#pragma unroll 1
        for (int t = 1; t < tiles - 2; ++t, ++u) {
          STEP3_16_BS(t, false, 64, false, true, 64, false);
        }
        STEP3_16_BS(tiles - 2, false, 64, false, true, LAST, true); ++u;
        STEP3_16_BS(tiles - 1, false, LAST, true, false, LAST, true); ++u;
#undef STEP3_16_BS
        writeOut4x4<APPROX, APPROX, false, GATED ? 2 : 0>(p, row0, rA0,     h, q0 + tqA * BQ, warp, g, tig, a0, ovfMask, 1u);
        writeOut4x4<APPROX, APPROX, false, GATED ? 2 : 0>(p, row0, rA0 + 1, h, q0 + tqA * BQ, warp, g, tig, a1, ovfMask, 4u);
        writeOut4x4<APPROX, APPROX, false, GATED ? 2 : 0, (LF_FL16_4X4_OPT != 0)>(p, row0, wgU,     h, q0 + BQ,       warp, g, tig, a2, ovfMask, 16u);
      } else {
      const uint32_t q0Addr = __shfl_sync(~0u, smBase + q0Off, 0);
      const uint32_t q1Addr = q0Addr + Q_TILE, q2Addr = q0Addr + 2u * Q_TILE;
      const uint32_t k0Stage = __shfl_sync(~0u, smBase + (uint32_t)(KV0_OFF + wg * KV_ROW), 0);
      const uint32_t v0Stage = k0Stage + 4096u;
      const uint32_t kd0Lo = (uint32_t)desc64(k0Stage);
      const uint32_t startBaseS = __shfl_sync(~0u, (v0Stage >> 4) + ((su(smem + O_ONES) - v0Stage) << 12), 0);
      const uint64_t qd0_0 = desc64(q0Addr), qd0_1 = qd0_0 + 2ull;
      const uint64_t qd1_0 = desc64(q1Addr), qd1_1 = qd1_0 + 2ull;
      const uint64_t qd2_0 = desc64(q2Addr), qd2_1 = qd2_0 + 2ull;
      PVAcc4x4 a0{}, a1{}, a2{};
      __half2 peaks0 = __float2half2_rn(-65504.f), thresh0 = __float2half2_rn(-65504.f);
      __half2 peaks1 = __float2half2_rn(-65504.f), thresh1 = __float2half2_rn(-65504.f);
      __half2 peaks2 = __float2half2_rn(-65504.f), thresh2 = __float2half2_rn(-65504.f);
      uint32_t bFold0 = 0u, bFold1 = 0u, bFold2 = 0u, ovfMask = 0u;
      uint32_t carry[16], next[16];
      int curS = (int)(u & 1u); uint32_t curPh = (u >> 1) & 1u;
      loadQK16_4x4<64, false, STG, false, BIAS_T>(0, 0, curS, curPh, n, tig, full, bBase0, bBase1, bBase2, bBase3, kd0Lo, qd0_0, qd0_1, carry);
      wgWait0(); fenceR(carry);
#define STEP3_16(T_IDX, FIRST, CW, CLAST, HASNXT, NW, NLAST) do { \
        softmaxPV_4x4<CW, FIRST, APPROX, true, 1, STG, BIAS_T>(curS, startBaseS, startStepS, carry, a0, peaks0, thresh0, bFold0, ovfMask, 1u, next, bBase0, bBase1, bBase2, bBase3); \
        loadQK16_4x4<CW, CLAST, STG, true, BIAS_T>(1, T_IDX, curS, curPh, n, tig, full, bBase0, bBase1, bBase2, bBase3, kd0Lo, qd1_0, qd1_1, next); \
        wgWait0(); fenceR(carry); fenceR(next); a0.fence(); \
        softmaxPV_4x4<CW, FIRST, APPROX, true, 2, STG, BIAS_T>(curS, startBaseS, startStepS, next, a1, peaks1, thresh1, bFold1, ovfMask, 4u, carry, bBase0, bBase1, bBase2, bBase3); \
        loadQK16_4x4<CW, CLAST, STG, true, BIAS_T>(2, T_IDX, curS, curPh, n, tig, full, bBase0, bBase1, bBase2, bBase3, kd0Lo, qd2_0, qd2_1, carry); \
        wgWait0(); fenceR(next); fenceR(carry); a1.fence(); \
        if constexpr (!(HASNXT)) { __syncwarp(); if (lane == 0) barArrive(qEmpty); } \
        softmaxPV_4x4<CW, FIRST, APPROX, true, 0, STG, BIAS_T>(curS, startBaseS, startStepS, carry, a2, peaks2, thresh2, bFold2, ovfMask, 16u, next); \
        if constexpr (HASNXT) { \
          int nxtS = curS ^ 1; uint32_t nxtPh = curPh ^ (uint32_t)(nxtS == 0); \
          loadQK16_4x4<NW, NLAST, STG, false, BIAS_T>(0, (T_IDX) + 1, nxtS, nxtPh, n, tig, full, bBase0, bBase1, bBase2, bBase3, kd0Lo, qd0_0, qd0_1, next); \
          asm volatile("wgmma.wait_group.sync.aligned 1;\n" ::: "memory"); \
          fenceR(carry); a2.fence(); \
          if constexpr (!LF_FL16_4X4_OPT) asm volatile("fence.proxy.async.shared::cta;\n" ::: "memory"); \
          __syncwarp(); if (lane == 0) barArrive(empty + curS); \
          wgWait0(); fenceR(next); \
          for (int i = 0; i < 16; ++i) { carry[i] = next[i]; } \
          curS = nxtS; curPh = nxtPh; \
        } else { \
          wgWait0(); fenceR(carry); a2.fence(); \
          if constexpr (!LF_FL16_4X4_OPT) asm volatile("fence.proxy.async.shared::cta;\n" ::: "memory"); \
          __syncwarp(); if (lane == 0) barArrive(empty + curS); \
        } \
      } while (0)
      STEP3_16(0, true, 64, false, true, 64, false); ++u;
#pragma unroll 1
      for (int t = 1; t < tiles - 2; ++t, ++u) {
        STEP3_16(t, false, 64, false, true, 64, false);
      }
      STEP3_16(tiles - 2, false, 64, false, true, LAST, true); ++u;
      STEP3_16(tiles - 1, false, LAST, true, false, LAST, true); ++u;
#undef STEP3_16
      writeOut4x4<APPROX, APPROX, false, GATED ? 2 : 0>(p, row0, wg, h, q0, warp, g, tig, a0, ovfMask, 1u);
      writeOut4x4<APPROX, APPROX, false, GATED ? 2 : 0>(p, row0, wg, h, q0 + BQ, warp, g, tig, a1, ovfMask, 4u);
      writeOut4x4<APPROX, APPROX, false, GATED ? 2 : 0>(p, row0, wg, h, q0 + 2 * BQ, warp, g, tig, a2, ovfMask, 16u);
      }
    } else if constexpr (QWG) {
      const int wgU = __shfl_sync(~0u, wg, 0);
      const int bSlot = (PAIR8 && isPair) ? (wgU & 1) : wgU;
      const uint32_t kvOff = (PAIR8 && isPair && wgU >= 2) ? (uint32_t)KV1_OFF : (uint32_t)KV0_OFF;
      const uint32_t qWgAddr = __shfl_sync(~0u, smBase + O_Q + (uint32_t)wgU * Q_TILE, 0);
      const uint32_t kBase0 = __shfl_sync(~0u, smBase + kvOff, 0);
      const uint32_t kdBase0 = (uint32_t)desc64(kBase0);
      constexpr uint32_t KD_RSTEP = KV_ROW >> 4;
      const uint32_t vBase3 = kBase0 + 4096u + 3u * KV_ROW;
      const uint32_t vStart3 = __shfl_sync(~0u, (vBase3 >> 4) + ((su(smem + O_ONES) - vBase3) << 12), 0);
      constexpr uint64_t V_RPOS = 0x01fffe00ull;
      PVAcc4x4 a0{}, a1{}, a2{}, a3{};
      __half2 peaks0 = __float2half2_rn(-65504.f), peaks1 = __float2half2_rn(-65504.f);
      __half2 peaks2 = __float2half2_rn(-65504.f), peaks3 = __float2half2_rn(-65504.f);
      __half2 thresh0 = __float2half2_rn(-65504.f), thresh1 = __float2half2_rn(-65504.f);
      __half2 thresh2 = __float2half2_rn(-65504.f), thresh3 = __float2half2_rn(-65504.f);
      uint32_t bFold0 = 0u, bFold1 = 0u, bFold2 = 0u, bFold3 = 0u, ovfMask = 0u;
      uint32_t bias[16], carry[16];
      int curS = (int)(u & 1u); uint32_t curPh = (u >> 1) & 1u;
      barWait(full + curS, curPh);
      constexpr bool USE_PAIR_OV = LF_FL16_4X4_OPT ? true : ((PAIR8 == 1) && (LAST == 64));
      constexpr bool USE_PAIR_G2 = (!SPLIT && PAIR8 == 0 && (LAST == 48 || LAST == 32)) || (PAIR8 == 2);
      if constexpr (USE_PAIR_OV || USE_PAIR_G2) {
        if constexpr (BS3) loadBiasMaskXor4x4<64, false, STG, BIAS_T>(0, bSlot, curS, n, tig, bBase0, carry);
        else               loadBiasMask4x4<64, false, STG, BIAS_T>(0, bSlot, curS, n, tig, bBase0, bBase1, bBase2, bBase3, carry);
      } else {
        if constexpr (BS3) loadBiasMaskXor4x4<64, false, STG, BIAS_T>(0, bSlot, curS, n, tig, bBase0, bias);
        else               loadBiasMask4x4<64, false, STG, BIAS_T>(0, bSlot, curS, n, tig, bBase0, bBase1, bBase2, bBase3, bias);
        copyBias4x4<64>(bias, carry);
        issueQK16_4x4<64, STG>(curS, kdBase0, qWgAddr, carry);
        wgWait0(); fenceR(carry);
      }
#define STEP4_16_QWG(T_IDX, FIRST, CW, CLAST, HASNXT, NW, NLAST) do { \
        const uint64_t vdTile3 = ((2ull << 62) | (32ull << 32)) | (uint64_t)(vStart3 + (uint32_t)curS * startStepS + (uint32_t)(CW / 16 - 1) * (64u - (64u << 16))); \
        if constexpr (USE_PAIR_OV) { \
          copyBias4x4<CW>(carry, bias); \
          issueQK16_4x4<CW, STG>(curS, kdBase0,            qWgAddr,          carry); \
          issueQK16_4x4<CW, STG>(curS, kdBase0 + KD_RSTEP, qWgAddr + 4096u,  bias); \
          asm volatile("wgmma.wait_group.sync.aligned 1;\n" ::: "memory"); \
          fenceR(carry); \
          softmaxPV_4x4_vd<CW, FIRST, APPROX, (LF_FL16_4X4_OPT ? 2 : 1), 0, STG, BIAS_T>(curS, vdTile3 + 3ull * V_RPOS, carry, a0, peaks0, thresh0, bFold0, ovfMask, 1u, bias); \
          asm volatile("wgmma.wait_group.sync.aligned 1;\n" ::: "memory"); \
          fenceR(bias); \
          softmaxPV_4x4_vd<CW, FIRST, APPROX, (LF_FL16_4X4_OPT ? 2 : 1), 0, STG, BIAS_T>(curS, vdTile3 + 2ull * V_RPOS, bias, a1, peaks1, thresh1, bFold1, ovfMask, 4u, carry); \
          asm volatile("wgmma.wait_group.sync.aligned 1;\n" ::: "memory"); \
          fenceR(carry); a0.fence(); \
          if constexpr (BS3) loadBiasMaskXor4x4<CW, CLAST, STG, BIAS_T>(T_IDX, bSlot, curS, n, tig, bBase0, carry); \
          else               loadBiasMask4x4<CW, CLAST, STG, BIAS_T>(T_IDX, bSlot, curS, n, tig, bBase0, bBase1, bBase2, bBase3, carry); \
          wgWait0(); fenceR(bias); a1.fence(); \
          copyBias4x4<CW>(carry, bias); \
          issueQK16_4x4<CW, STG>(curS, kdBase0 + 2u * KD_RSTEP, qWgAddr + 8192u,  carry); \
          issueQK16_4x4<CW, STG>(curS, kdBase0 + 3u * KD_RSTEP, qWgAddr + 12288u, bias); \
          asm volatile("wgmma.wait_group.sync.aligned 1;\n" ::: "memory"); \
          fenceR(carry); \
          softmaxPV_4x4_vd<CW, FIRST, APPROX, (LF_FL16_4X4_OPT ? 2 : 1), 0, STG, BIAS_T>(curS, vdTile3 + V_RPOS, carry, a2, peaks2, thresh2, bFold2, ovfMask, 16u, bias); \
          asm volatile("wgmma.wait_group.sync.aligned 1;\n" ::: "memory"); \
          fenceR(bias); \
          if constexpr (!(HASNXT)) { __syncwarp(); if (lane == 0) barArrive(qEmpty); } \
          softmaxPV_4x4_vd<CW, FIRST, APPROX, (LF_FL16_4X4_OPT ? 2 : 1), 0, STG, BIAS_T>(curS, vdTile3, bias, a3, peaks3, thresh3, bFold3, ovfMask, 64u, carry); \
          if constexpr (HASNXT) { \
            int nxtS = curS ^ 1; uint32_t nxtPh = curPh ^ (uint32_t)(nxtS == 0); \
            if constexpr (LF_FL16_4X4_OPT && (APPROX || GATED)) { \
              wgWait0(); fenceR(carry); a2.fence(); fenceR(bias); a3.fence(); \
              __syncwarp(); if (lane == 0) barArrive(empty + curS); \
              barWait(full + nxtS, nxtPh); \
              if constexpr (BS3) loadBiasMaskXor4x4<NW, NLAST, STG, BIAS_T>((T_IDX) + 1, bSlot, nxtS, n, tig, bBase0, carry); \
              else               loadBiasMask4x4<NW, NLAST, STG, BIAS_T>((T_IDX) + 1, bSlot, nxtS, n, tig, bBase0, bBase1, bBase2, bBase3, carry); \
            } else { \
              asm volatile("wgmma.wait_group.sync.aligned 1;\n" ::: "memory"); \
              fenceR(carry); a2.fence(); \
              barWait(full + nxtS, nxtPh); \
              if constexpr (BS3) loadBiasMaskXor4x4<NW, NLAST, STG, BIAS_T>((T_IDX) + 1, bSlot, nxtS, n, tig, bBase0, carry); \
              else               loadBiasMask4x4<NW, NLAST, STG, BIAS_T>((T_IDX) + 1, bSlot, nxtS, n, tig, bBase0, bBase1, bBase2, bBase3, carry); \
              wgWait0(); fenceR(bias); a3.fence(); \
              if constexpr (!LF_FL16_4X4_OPT) asm volatile("fence.proxy.async.shared::cta;\n" ::: "memory"); \
              __syncwarp(); if (lane == 0) barArrive(empty + curS); \
            } \
            curS = nxtS; curPh = nxtPh; \
          } else { \
            wgWait0(); fenceR(carry); a2.fence(); fenceR(bias); a3.fence(); \
            if constexpr (LF_FL16_4X4_OPT) ovfMask |= ((bias[CW / 4 - 1] | carry[CW / 4 - 1]) & 0x80008000u); \
            if constexpr (!LF_FL16_4X4_OPT) asm volatile("fence.proxy.async.shared::cta;\n" ::: "memory"); \
            __syncwarp(); if (lane == 0) barArrive(empty + curS); \
          } \
        } else if constexpr (USE_PAIR_G2) { \
          copyBias4x4<CW>(carry, bias); \
          issueQK16_4x4<CW, STG>(curS, kdBase0,            qWgAddr,          carry); \
          issueQK16_4x4<CW, STG>(curS, kdBase0 + KD_RSTEP, qWgAddr + 4096u,  bias); \
          asm volatile("wgmma.wait_group.sync.aligned 1;\n" ::: "memory"); \
          fenceR(carry); \
          softmaxPV_4x4_vd<CW, FIRST, APPROX, 2, 0, STG, BIAS_T>(curS, vdTile3 + 3ull * V_RPOS, carry, a0, peaks0, thresh0, bFold0, ovfMask, 1u, bias); \
          asm volatile("wgmma.wait_group.sync.aligned 1;\n" ::: "memory"); \
          fenceR(bias); \
          softmaxPV_4x4_vd<CW, FIRST, APPROX, 2, 0, STG, BIAS_T>(curS, vdTile3 + 2ull * V_RPOS, bias, a1, peaks1, thresh1, bFold1, ovfMask, 4u, carry); \
          wgWait0(); fenceR(carry); a0.fence(); fenceR(bias); a1.fence(); \
          if constexpr (BS3) loadBiasMaskXor4x4<CW, CLAST, STG, BIAS_T>(T_IDX, bSlot, curS, n, tig, bBase0, carry); \
          else               loadBiasMask4x4<CW, CLAST, STG, BIAS_T>(T_IDX, bSlot, curS, n, tig, bBase0, bBase1, bBase2, bBase3, carry); \
          copyBias4x4<CW>(carry, bias); \
          issueQK16_4x4<CW, STG>(curS, kdBase0 + 2u * KD_RSTEP, qWgAddr + 8192u,  carry); \
          issueQK16_4x4<CW, STG>(curS, kdBase0 + 3u * KD_RSTEP, qWgAddr + 12288u, bias); \
          asm volatile("wgmma.wait_group.sync.aligned 1;\n" ::: "memory"); \
          fenceR(carry); \
          softmaxPV_4x4_vd<CW, FIRST, APPROX, 2, 0, STG, BIAS_T>(curS, vdTile3 + V_RPOS, carry, a2, peaks2, thresh2, bFold2, ovfMask, 16u, bias); \
          asm volatile("wgmma.wait_group.sync.aligned 1;\n" ::: "memory"); \
          fenceR(bias); \
          if constexpr (!(HASNXT)) { __syncwarp(); if (lane == 0) barArrive(qEmpty); } \
          softmaxPV_4x4_vd<CW, FIRST, APPROX, 2, 0, STG, BIAS_T>(curS, vdTile3, bias, a3, peaks3, thresh3, bFold3, ovfMask, 64u, carry); \
          wgWait0(); fenceR(carry); a2.fence(); fenceR(bias); a3.fence(); \
          readsDone(); if (lane == 0) barArrive(empty + curS); \
          if constexpr (HASNXT) { \
            int nxtS = curS ^ 1; uint32_t nxtPh = curPh ^ (uint32_t)(nxtS == 0); \
            barWait(full + nxtS, nxtPh); \
            if constexpr (BS3) loadBiasMaskXor4x4<NW, NLAST, STG, BIAS_T>((T_IDX) + 1, bSlot, nxtS, n, tig, bBase0, carry); \
            else               loadBiasMask4x4<NW, NLAST, STG, BIAS_T>((T_IDX) + 1, bSlot, nxtS, n, tig, bBase0, bBase1, bBase2, bBase3, carry); \
            curS = nxtS; curPh = nxtPh; \
          } \
        } else { \
          softmaxPV_4x4_vd<CW, FIRST, APPROX, false, 0, STG, BIAS_T>(curS, vdTile3 + 3ull * V_RPOS, carry, a0, peaks0, thresh0, bFold0, ovfMask, 1u, bias); \
          wgWait0(); fenceR(carry); a0.fence(); \
          copyBias4x4<CW>(bias, carry); \
          issueQK16_4x4<CW, STG>(curS, kdBase0 + KD_RSTEP, qWgAddr + 4096u, carry); \
          wgWait0(); fenceR(carry); \
          softmaxPV_4x4_vd<CW, FIRST, APPROX, false, 0, STG, BIAS_T>(curS, vdTile3 + 2ull * V_RPOS, carry, a1, peaks1, thresh1, bFold1, ovfMask, 4u, bias); \
          wgWait0(); fenceR(carry); a1.fence(); \
          copyBias4x4<CW>(bias, carry); \
          issueQK16_4x4<CW, STG>(curS, kdBase0 + 2u * KD_RSTEP, qWgAddr + 8192u, carry); \
          wgWait0(); fenceR(carry); \
          softmaxPV_4x4_vd<CW, FIRST, APPROX, false, 0, STG, BIAS_T>(curS, vdTile3 + V_RPOS, carry, a2, peaks2, thresh2, bFold2, ovfMask, 16u, bias); \
          wgWait0(); fenceR(carry); a2.fence(); \
          copyBias4x4<CW>(bias, carry); \
          issueQK16_4x4<CW, STG>(curS, kdBase0 + 3u * KD_RSTEP, qWgAddr + 12288u, carry); \
          wgWait0(); fenceR(carry); \
          if constexpr (!(HASNXT)) { __syncwarp(); if (lane == 0) barArrive(qEmpty); } \
          softmaxPV_4x4_vd<CW, FIRST, APPROX, false, 0, STG, BIAS_T>(curS, vdTile3, carry, a3, peaks3, thresh3, bFold3, ovfMask, 64u, bias); \
          if constexpr (HASNXT) { \
            int nxtS = curS ^ 1; uint32_t nxtPh = curPh ^ (uint32_t)(nxtS == 0); \
            if constexpr (NLAST) { \
              wgWait0(); fenceR(carry); a3.fence(); \
              asm volatile("fence.proxy.async.shared::cta;\n" ::: "memory"); __syncwarp(); if (lane == 0) barArrive(empty + curS); \
              barWait(full + nxtS, nxtPh); \
              if constexpr (BS3) loadBiasMaskXor4x4<NW, NLAST, STG, BIAS_T>((T_IDX) + 1, bSlot, nxtS, n, tig, bBase0, bias); \
              else               loadBiasMask4x4<NW, NLAST, STG, BIAS_T>((T_IDX) + 1, bSlot, nxtS, n, tig, bBase0, bBase1, bBase2, bBase3, bias); \
            } else { \
              barWait(full + nxtS, nxtPh); \
              if constexpr (BS3) loadBiasMaskXor4x4<NW, NLAST, STG, BIAS_T>((T_IDX) + 1, bSlot, nxtS, n, tig, bBase0, bias); \
              else               loadBiasMask4x4<NW, NLAST, STG, BIAS_T>((T_IDX) + 1, bSlot, nxtS, n, tig, bBase0, bBase1, bBase2, bBase3, bias); \
              wgWait0(); fenceR(carry); a3.fence(); \
              asm volatile("fence.proxy.async.shared::cta;\n" ::: "memory"); __syncwarp(); if (lane == 0) barArrive(empty + curS); \
            } \
            copyBias4x4<NW>(bias, carry); \
            issueQK16_4x4<NW, STG>(nxtS, kdBase0, qWgAddr, carry); \
            wgWait0(); fenceR(carry); \
            curS = nxtS; curPh = nxtPh; \
          } else { \
            wgWait0(); fenceR(carry); a3.fence(); \
            asm volatile("fence.proxy.async.shared::cta;\n" ::: "memory"); __syncwarp(); if (lane == 0) barArrive(empty + curS); \
          } \
        } \
      } while (0)
      STEP4_16_QWG(0, true, 64, false, true, 64, false); ++u;
#pragma unroll 1
      for (int t = 1; t < tiles - 2; ++t, ++u) {
        STEP4_16_QWG(t, false, 64, false, true, 64, false);
      }
      STEP4_16_QWG(tiles - 2, false, 64, false, true, LAST, true); ++u;
      STEP4_16_QWG(tiles - 1, false, LAST, true, false, LAST, true); ++u;
#undef STEP4_16_QWG
      const int outRow0 = row0 + ((PAIR8 && isPair && wgU >= 2) ? 4 : 0);
      const int qOff = q0 + bSlot * BQ;
      writeOut4x4<APPROX, APPROX, false, GATED ? 2 : 0>(p, outRow0, 0, h, qOff, warp, g, tig, a0, ovfMask, 1u);
      writeOut4x4<APPROX, APPROX, false, GATED ? 2 : 0>(p, outRow0, 1, h, qOff, warp, g, tig, a1, ovfMask, 4u);
      writeOut4x4<APPROX, APPROX, false, GATED ? 2 : 0>(p, outRow0, 2, h, qOff, warp, g, tig, a2, ovfMask, 16u);
      writeOut4x4<APPROX, APPROX, false, GATED ? 2 : 0, (LF_FL16_4X4_OPT != 0)>(p, outRow0, 3, h, qOff, warp, g, tig, a3, ovfMask, 64u);
    } else {
      const uint32_t q0Addr = __shfl_sync(~0u, smBase + q0Off, 0);
      const uint32_t q1Addr = q0Addr + Q_TILE, q2Addr = q0Addr + 2u * Q_TILE, q3Addr = q0Addr + 3u * Q_TILE;
      const uint32_t k0Stage = __shfl_sync(~0u, smBase + (uint32_t)(KV0_OFF + wg * KV_ROW), 0);
      const uint32_t v0Stage = k0Stage + 4096u;
      const uint32_t kd0Lo = (uint32_t)desc64(k0Stage);
      const uint32_t startBaseS = __shfl_sync(~0u, (v0Stage >> 4) + ((su(smem + O_ONES) - v0Stage) << 12), 0);
      const uint32_t k1Stage = __shfl_sync(~0u, smBase + (uint32_t)(KV1_OFF + wg * KV_ROW), 0);
      const uint32_t v1Stage = k1Stage + 4096u;
      const uint32_t kdLoB = (PAIR8 && isPair) ? (uint32_t)desc64(k1Stage) : kd0Lo;
      const uint32_t startBaseSB = (PAIR8 && isPair) ? __shfl_sync(~0u, (v1Stage >> 4) + ((su(smem + O_ONES) - v1Stage) << 12), 0) : startBaseS;
      const int tq2 = (PAIR8 && isPair) ? 0 : 2;
      const int tq3 = (PAIR8 && isPair) ? 1 : 3;
      const uint64_t qd0_0 = desc64(q0Addr), qd0_1 = qd0_0 + 2ull;
      const uint64_t qd1_0 = desc64(q1Addr), qd1_1 = qd1_0 + 2ull;
      const uint64_t qd2_0 = desc64(q2Addr), qd2_1 = qd2_0 + 2ull;
      const uint64_t qd3_0 = desc64(q3Addr), qd3_1 = qd3_0 + 2ull;
      PVAcc4x4 a0{}, a1{}, a2{}, a3{};
      __half2 peaks0 = __float2half2_rn(-65504.f), thresh0 = __float2half2_rn(-65504.f);
      __half2 peaks1 = __float2half2_rn(-65504.f), thresh1 = __float2half2_rn(-65504.f);
      __half2 peaks2 = __float2half2_rn(-65504.f), thresh2 = __float2half2_rn(-65504.f);
      __half2 peaks3 = __float2half2_rn(-65504.f), thresh3 = __float2half2_rn(-65504.f);
      uint32_t bFold0 = 0u, bFold1 = 0u, bFold2 = 0u, bFold3 = 0u, ovfMask = 0u;
      uint32_t carry[16], next[16];
      int curS = (int)(u & 1u); uint32_t curPh = (u >> 1) & 1u;
      loadQK16_4x4<64, false, STG, false, BIAS_T>(0, 0, curS, curPh, n, tig, full, bBase0, bBase1, bBase2, bBase3, kd0Lo, qd0_0, qd0_1, carry);
      wgWait0(); fenceR(carry);
#define STEP4_16(T_IDX, FIRST, CW, CLAST, HASNXT, NW, NLAST) do { \
        softmaxPV_4x4<CW, FIRST, APPROX, true, 1, STG, BIAS_T>(curS, startBaseS, startStepS, carry, a0, peaks0, thresh0, bFold0, ovfMask, 1u, next, bBase0, bBase1, bBase2, bBase3, 1); \
        loadQK16_4x4<CW, CLAST, STG, true, BIAS_T>(1, T_IDX, curS, curPh, n, tig, full, bBase0, bBase1, bBase2, bBase3, kd0Lo, qd1_0, qd1_1, next); \
        wgWait0(); fenceR(carry); fenceR(next); a0.fence(); \
        softmaxPV_4x4<CW, FIRST, APPROX, true, 2, STG, BIAS_T>(curS, startBaseS, startStepS, next, a1, peaks1, thresh1, bFold1, ovfMask, 4u, carry, bBase0, bBase1, bBase2, bBase3, tq2); \
        loadQK16_4x4<CW, CLAST, STG, true, BIAS_T>(tq2, T_IDX, curS, curPh, n, tig, full, bBase0, bBase1, bBase2, bBase3, kdLoB, qd2_0, qd2_1, carry); \
        wgWait0(); fenceR(next); fenceR(carry); a1.fence(); \
        softmaxPV_4x4<CW, FIRST, APPROX, true, 3, STG, BIAS_T>(curS, startBaseSB, startStepS, carry, a2, peaks2, thresh2, bFold2, ovfMask, 16u, next, bBase0, bBase1, bBase2, bBase3, tq3); \
        loadQK16_4x4<CW, CLAST, STG, true, BIAS_T>(tq3, T_IDX, curS, curPh, n, tig, full, bBase0, bBase1, bBase2, bBase3, kdLoB, qd3_0, qd3_1, next); \
        wgWait0(); fenceR(carry); fenceR(next); a2.fence(); \
        if constexpr (!(HASNXT)) { __syncwarp(); if (lane == 0) barArrive(qEmpty); } \
        softmaxPV_4x4<CW, FIRST, APPROX, true, 0, STG, BIAS_T>(curS, startBaseSB, startStepS, next, a3, peaks3, thresh3, bFold3, ovfMask, 64u, carry); \
        if constexpr (HASNXT) { \
          int nxtS = curS ^ 1; uint32_t nxtPh = curPh ^ (uint32_t)(nxtS == 0); \
          loadQK16_4x4<NW, NLAST, STG, false, BIAS_T>(0, (T_IDX) + 1, nxtS, nxtPh, n, tig, full, bBase0, bBase1, bBase2, bBase3, kd0Lo, qd0_0, qd0_1, carry); \
          asm volatile("wgmma.wait_group.sync.aligned 1;\n" ::: "memory"); \
          fenceR(next); a3.fence(); \
          if constexpr (!LF_FL16_4X4_OPT) asm volatile("fence.proxy.async.shared::cta;\n" ::: "memory"); \
          __syncwarp(); if (lane == 0) barArrive(empty + curS); \
          wgWait0(); fenceR(carry); \
          curS = nxtS; curPh = nxtPh; \
        } else { \
          wgWait0(); fenceR(next); a3.fence(); \
          if constexpr (!LF_FL16_4X4_OPT) asm volatile("fence.proxy.async.shared::cta;\n" ::: "memory"); \
          __syncwarp(); if (lane == 0) barArrive(empty + curS); \
        } \
      } while (0)
      STEP4_16(0, true, 64, false, true, 64, false); ++u;
#pragma unroll 1
      for (int t = 1; t < tiles - 2; ++t, ++u) {
        STEP4_16(t, false, 64, false, true, 64, false);
      }
      STEP4_16(tiles - 2, false, 64, false, true, LAST, true); ++u;
      STEP4_16(tiles - 1, false, LAST, true, false, LAST, true); ++u;
#undef STEP4_16
      const int rowB = (PAIR8 && isPair) ? (row0 + 4) : row0;
      const int q2Out = (PAIR8 && isPair) ? q0 : (q0 + 2 * BQ);
      const int q3Out = (PAIR8 && isPair) ? (q0 + BQ) : (q0 + 3 * BQ);
      writeOut4x4<APPROX, APPROX, false, GATED ? 2 : 0>(p, row0, wg, h, q0, warp, g, tig, a0, ovfMask, 1u);
      writeOut4x4<APPROX, APPROX, false, GATED ? 2 : 0>(p, row0, wg, h, q0 + BQ, warp, g, tig, a1, ovfMask, 4u);
      writeOut4x4<APPROX, APPROX, false, GATED ? 2 : 0>(p, rowB, wg, h, q2Out, warp, g, tig, a2, ovfMask, 16u);
      writeOut4x4<APPROX, APPROX, false, GATED ? 2 : 0>(p, rowB, wg, h, q3Out, warp, g, tig, a3, ovfMask, 64u);
    }
  }
#endif
}

// X85/X114/X120: 8-bit (E4M3 Q/K, FP16 V/Bias or PV8T E4M3 V^T or packed 16 KiB K8+V8T) R=4 rows x TQ=4 query tiles.
// When QWG=true (V8T>0), quads assign 1 query tile per WG across 4 rows, holding 8 bias words in registers and preserving fused PV + next QK overlap.
template <int LAST, bool ROW_HEADS, bool APPROX, bool SPLIT, int V8T = 0, bool ONE_FENCE = false, bool QWG = false, bool BIAS_T = false, bool GATHER_E8 = false, int PAIR8 = 0, bool GATED = false>
__global__ void __launch_bounds__(640, 1) streamRows8_4x4K(const __grid_constant__ Params p, const __grid_constant__ BalSched bal, const __grid_constant__ SplitTail st) {
#if LF_FL90
  constexpr bool IS_P8 = (PAIR8 > 0);
  static_assert(V8T == 0 || APPROX, "V8T requires APPROX");
  static_assert(!GATED || (V8T != 1 && !GATHER_E8), "gated outputs come with f16 V or the packed e4m3 V");
  static_assert(!IS_P8 || (!SPLIT && ((V8T == 2 && QWG) || (V8T == 0 && !APPROX))), "PAIR8 requires V8T==2+QWG or 8d !APPROX");
  constexpr int D = 32, NST = 3, QSLOTS = (V8T > 0) ? 2 : 1;
  constexpr int K_BLK = 4 * BK * D;
  constexpr int V_ROW = (V8T == 1) ? 2560 : ((V8T == 2) ? 2048 : 4096);
  constexpr int V_BLK = (V8T > 0) ? 10240 : (4 * 4096);
  constexpr uint32_t V_TX = (V8T > 0) ? (4u * 2048u) : (uint32_t)V_BLK;
  constexpr int KV0_OFF = IS_P8 ? ((V8T == 2) ? (4 * BIAS_B + 2048) : (5 * BIAS_B)) : (4 * BIAS_B);
  constexpr int KV1_OFF = 2 * BIAS_B;
  constexpr int STG = KV0_OFF + K_BLK + V_BLK;
  constexpr int Q_TILE = 4 * BQ * D;
  constexpr int Q_QUAD = 4 * Q_TILE;
  constexpr int O_ONES = NST * STG;
  constexpr int O_Q = O_ONES + 2048;
  constexpr int O_BARS = O_Q + QSLOTS * Q_QUAD;
  constexpr int TOTAL_B = O_BARS + (2 * NST + 2 * QSLOTS) * 8;
  static_assert(TOTAL_B <= 232448, "streamRows8_4x4K smem");
  extern __shared__ __align__(1024) uint8_t smem[];
  uint64_t* full   = reinterpret_cast<uint64_t*>(smem + O_BARS);
  uint64_t* empty  = full + NST;
  uint64_t* qFull  = empty + NST;
  uint64_t* qEmpty = qFull + QSLOTS;
  const int tid = threadIdx.x, wg = (LF_FL8_4X4_OPT && V8T == 2) ? __shfl_sync(~0u, tid >> 7, 0) : (tid >> 7), lane = tid & 31;
  const int n = p.n, heads = p.heads, Wd = heads * D, tiles = (n + BK - 1) / BK, KVH = GATED ? heads : 4;
  const int qt1 = (n + BQ - 1) / BQ, rg4 = (p.rows + 3) / 4;
  const int qtp = (qt1 + 3) / 4;
  const int nQuad = qt1 - 3 * qtp;
  const int nTrip = qtp - nQuad;
  const bool p8Rem1 = (PAIR8 == 2) && ((qt1 & 3) == 1);
  const int qFullP8 = p8Rem1 ? ((qt1 - 5) >> 2) : ((qt1 - 2) >> 2);
  const int perRowP8 = qFullP8 + (p8Rem1 ? 1 : 0);
  const int perSgP8 = 2 * perRowP8 + 1, rg8 = rg4 >> 1;
  const int totalItemsP8 = rg8 * heads * perSgP8;
  const bool use3w = (bal.kvFirst == 3);
  if (tid == 0) {
    for (int s = 0; s < NST; ++s) { barInit(full + s, use3w ? 2 : 1); barInit(empty + s, 16); }
    for (int qs = 0; qs < QSLOTS; ++qs) { barInit(qFull + qs, 1); barInit(qEmpty + qs, 16); }
    asm volatile("fence.mbarrier_init.release.cluster;\n" ::: "memory");
  }
  if constexpr (V8T == 2) {
    if (tid < 512) {
#pragma unroll
      for (int s = 0; s < NST; ++s) {
        reinterpret_cast<uint32_t*>(smem + s * STG + KV0_OFF + 16384)[tid] = 0x18181818u;
        if constexpr (IS_P8) {
          reinterpret_cast<uint32_t*>(smem + s * STG + KV1_OFF + 16384)[tid] = 0x18181818u;
        }
      }
    }
  } else if constexpr (V8T == 1) {
    if (tid < 512) {
#pragma unroll
      for (int k = 0; k < 3; ++k) {
        const int w = tid * 3 + k, slot = w >> 7;
        reinterpret_cast<uint32_t*>(smem + (slot >> 2) * STG + 4 * BIAS_B + K_BLK + (slot & 3) * V_ROW + 2048)[w & 127] = 0x18181818u;
      }
    }
  } else {
    const uint32_t onesH2 = asU32(__float2half2_rn(1.f / p.outSc));
    if (tid < 512) reinterpret_cast<uint32_t*>(smem + O_ONES)[tid] = onesH2;
  }
  asm volatile("fence.proxy.async.shared::cta;\n" ::: "memory");
  __syncthreads();
  PDL_WAIT();
  PDL_TRIGGER();
  auto gcdInt = [](int a, int b) { while (b) { int t = a % b; a = b; b = t; } return a; };
  const int G = (int)gridDim.x;
  const int rotMode = (IS_P8 || nTrip == 0 || gcdInt(G, qtp) == 1) ? 0
                    : (gcdInt(G + 1, qtp) == 1) ? 1
                    : (gcdInt(G + 3, qtp) == 1) ? 3 : 5;
  auto itemAt = [&](int k, int& q0, int& row0, int& h, bool& isTrip, bool& isPair) -> bool {
    if constexpr (IS_P8) {
      int item;
#if LF_FL8_4X4_OPT
      if constexpr (V8T == 2) {
        if (p8Rem1 && bal.on) {
          const int c = (int)blockIdx.x;
          if (k < bal.P) {
            int b;
            if (bal.d == 1) b = c;
            else {
              const int a = (k / bal.L) % bal.d;
              if (bal.dPow2) b = c ^ a;
              else { b = c + a; if (b >= G) b -= G; }
            }
            item = k * G + b;
          } else {
            if (k * G + c >= totalItemsP8) return false;
            const int j = k - bal.P;
            const int x = j * G + c;
            const int u = j * bal.E + (c < bal.E ? c : bal.E);
            const int v = x - u;
            const int D = (u < bal.HA ? u : bal.HA) + (v < bal.HB ? v : bal.HB);
            const bool heavy = (c < bal.E) ? (u < bal.HA) : (v < bal.HB);
            const int nHeavyP8 = 2 * qFullP8 + 1;
            if (heavy) {
              item = bal.P * G + D + 2 * (D / nHeavyP8);
            } else {
              const int rr = D + bal.totS - 1 - x;
              item = bal.P * G + nHeavyP8 + rr + nHeavyP8 * (rr >> 1);
            }
          }
        } else {
          item = (int)blockIdx.x + k * G;
          if (item >= totalItemsP8) return false;
        }
      } else {
        item = (int)blockIdx.x + k * G;
        if (item >= totalItemsP8) return false;
      }
#else
      item = (int)blockIdx.x + k * G;
      if (item >= totalItemsP8) return false;
#endif
      int sg, qi;
#if LF_FL_DIVFREE
      const unsigned grp = (unsigned)item / (unsigned)perSgP8;
      qi = item - (int)grp * perSgP8;
      if constexpr (ROW_HEADS) {
        if (heads == 4) { sg = (int)(grp >> 2); h = (int)(grp & 3u); }
        else { sg = (int)(grp / (unsigned)heads); h = (int)grp - sg * heads; }
      } else {
        if (heads == 4) {
          const int g = (int)grp;
          const int hi = (g >= 2 * rg8), r = g - hi * (2 * rg8), lo = (r >= rg8);
          h = 2 * hi + lo; sg = r - lo * rg8;
        } else {
          h = (int)(grp / (unsigned)rg8); sg = (int)grp - h * rg8;
        }
      }
#else
      if constexpr (ROW_HEADS) {
        const int hp = heads * perSgP8;
        sg = item / hp; const int rem = item - sg * hp;
        h = rem / perSgP8; qi = rem - h * perSgP8;
      } else {
        const int sp = rg8 * perSgP8;
        h = item / sp; const int rem = item - h * sp;
        sg = rem / perSgP8; qi = rem - sg * perSgP8;
      }
#endif
#if LF_FL8_4X4_OPT
      if constexpr (V8T == 2) {
        if (p8Rem1) {
          if (qi < qFullP8) {
            isPair = false; isTrip = false; row0 = (sg << 3); q0 = (qi << 2) * BQ;
          } else if (qi < 2 * qFullP8) {
            isPair = false; isTrip = false; row0 = (sg << 3) + 4; q0 = ((qi - qFullP8) << 2) * BQ;
          } else if (qi == 2 * qFullP8) {
            isPair = true; isTrip = false; row0 = (sg << 3); q0 = (qt1 - 2) * BQ;
          } else {
            isPair = false; isTrip = true; row0 = (sg << 3) + ((qi - 2 * qFullP8 - 1) << 2); q0 = (qFullP8 << 2) * BQ;
          }
          return true;
        }
      }
#endif
      if (qi < perRowP8) {
        isPair = false; isTrip = p8Rem1 && (qi == qFullP8); row0 = (sg << 3); q0 = (qi << 2) * BQ;
      } else if (qi < 2 * perRowP8) {
        const int lq = qi - perRowP8;
        isPair = false; isTrip = p8Rem1 && (lq == qFullP8); row0 = (sg << 3) + 4; q0 = (lq << 2) * BQ;
      } else {
        isPair = true; isTrip = false; row0 = (sg << 3); q0 = (qt1 - 2) * BQ;
      }
      return true;
    } else if constexpr (SPLIT) {
      isPair = false;
      const int c = (int)blockIdx.x;
      int grp, qTile0;
      auto splitDiv = [&](int qIdx) __attribute__((always_inline)) {
        if (qIdx < st.unsplitQ) {
#if LF_FL_DIVFREE
          if (st.qtp == 4) { grp = qIdx >> 2; qTile0 = (qIdx & 3) * 4; }
          else { grp = (int)((unsigned)qIdx / (unsigned)st.qtp); qTile0 = (qIdx - grp * st.qtp) * 4; }
#else
          grp = qIdx / st.qtp; qTile0 = (qIdx - grp * st.qtp) * 4;
#endif
        } else {
          const int rem = qIdx - st.unsplitQ, qRem = st.qtp - 3;
#if LF_FL_DIVFREE
          const int sg = (qRem == 1) ? rem : (int)((unsigned)rem / (unsigned)qRem);
#else
          const int sg = rem / qRem;
#endif
          grp = (st.groups - st.S) + sg;
          qTile0 = (rem - sg * qRem) * 4;
        }
      };
      if (k < st.qHeavy) {
        splitDiv(k * G + c);
        isTrip = false;
      } else if (c < st.X) {
        if (k > st.K) return false;
        const int tIdx = (k - st.qHeavy) * st.X + c;
        grp = (st.groups - st.S) + (tIdx >> 2);
        qTile0 = 4 * (st.qtp - 3) + 3 * (tIdx & 3);
        isTrip = true;
      } else {
        if (k >= st.K) return false;
        splitDiv(st.qHeavy * G + (k - st.qHeavy) * (G - st.X) + (c - st.X));
        isTrip = false;
      }
      if constexpr (ROW_HEADS) {
#if LF_FL_DIVFREE
        if (heads == 4) { row0 = (grp >> 2) * 4; h = grp & 3; }
        else { const int rg = (int)((unsigned)grp / (unsigned)heads); h = grp - rg * heads; row0 = rg * 4; }
#else
        const int rg = grp / heads; h = grp - rg * heads; row0 = rg * 4;
#endif
      } else {
#if LF_FL_DIVFREE
        if (heads == 4) {
          const int hi = (grp >= 2 * rg4), r = grp - hi * (2 * rg4), lo = (r >= rg4);
          h = 2 * hi + lo; row0 = (r - lo * rg4) * 4;
        } else {
          h = (int)((unsigned)grp / (unsigned)rg4); const int rg = grp - h * rg4; row0 = rg * 4;
        }
#else
        h = grp / rg4; const int rg = grp - h * rg4; row0 = rg * 4;
#endif
      }
      q0 = qTile0 * BQ;
      return true;
    } else {
      isPair = false;
      int item;
      if constexpr (!APPROX) {
        if (bal.on) {
          const int c = (int)blockIdx.x;
          if (k < bal.P) {
            int b;
            if (bal.d == 1) b = c;
            else {
              const int a = (k / bal.L) % bal.d;
              if (bal.dPow2) b = c ^ a;
              else { b = c + a; if (b >= G) b -= G; }
            }
            item = k * G + b;
          } else {
            if (k * G + c >= p.items) return false;
            const int j = k - bal.P;
            const int x = j * G + c;
            const int u = j * bal.E + (c < bal.E ? c : bal.E);
            const int v = x - u;
            const int D = (u < bal.HA ? u : bal.HA) + (v < bal.HB ? v : bal.HB);
            const bool heavy = (c < bal.E) ? (u < bal.HA) : (v < bal.HB);
            if (heavy) {
              item = bal.P * G + D + nTrip * (D / nQuad);
            } else {
              const int rr = D + bal.totS - 1 - x;
              item = bal.P * G + nQuad + rr + nQuad * (rr / nTrip);
            }
          }
        } else {
          const int b = (rotMode == 0) ? (int)blockIdx.x : (((int)blockIdx.x + k * rotMode) % G);
          item = b + k * G;
          if (item >= p.items) return false;
        }
      } else {
        const int b = (rotMode == 0) ? (int)blockIdx.x : (((int)blockIdx.x + k * rotMode) % G);
        item = b + k * G;
        if (item >= p.items) return false;
      }
      int qi;
      if constexpr (ROW_HEADS) {
#if LF_FL_DIVFREE
        const unsigned gu = (unsigned)item / (unsigned)qtp;
        const int g = (int)gu;
        qi = item - g * qtp;
        if (st.headPair && heads == 4) {
          const int hi = (g >= 2 * rg4), x = g - hi * (2 * rg4);
          row0 = 4 * (x >> 1); h = (hi << 1) + (x & 1);
        } else if (heads == 4) {
          row0 = (int)(gu >> 2) * 4; h = (int)(gu & 3u);
        } else {
          const int rg = (int)(gu / (unsigned)heads); h = g - rg * heads; row0 = rg * 4;
        }
#else
        const int g = item / qtp;
        qi = item - g * qtp;
        if (st.headPair && heads == 4) {
          const int hi = (g >= 2 * rg4), x = g - hi * (2 * rg4);
          row0 = 4 * (x >> 1); h = (hi << 1) + (x & 1);
        } else {
          const int rg = g / heads; h = g - rg * heads; row0 = rg * 4;
        }
#endif
      } else {
        const int hq = rg4 * qtp;
        h = item / hq; const int rem = item - h * hq, rg = rem / qtp;
        qi = rem - rg * qtp; row0 = rg * 4;
      }
      isTrip = (qi >= nQuad);
      q0 = (isTrip ? (nQuad * 4 + (qi - nQuad) * 3) : (qi * 4)) * BQ;
      return true;
    }
  };
  if (wg == 4) {
    asm volatile("setmaxnreg.dec.sync.aligned.u32 32;\n" ::: "memory");
    const int pTid = tid & 127;
    const bool hintQ = p.qHint >= 1;
    const bool hintB = p.qHint >= 2;
    uint64_t polQ = 0, polB = 0;
    if (hintQ) asm("createpolicy.fractional.L2::evict_first.b64 %0, 1.0;\n" : "=l"(polQ));
    if (hintB) asm("createpolicy.fractional.L2::evict_last.b64 %0, 1.0;\n" : "=l"(polB));
    if (use3w) {
      if (pTid == 0) {
        uint32_t u = 0;
        int q0, row0, h; bool isTrip, isPair;
        for (int k = 0; itemAt(k, q0, row0, h, isTrip, isPair); ++k) {
          const uint32_t bBytes = isPair ? (uint32_t)(2 * BIAS_B) : (isTrip ? (uint32_t)(3 * BIAS_B) : (uint32_t)(4 * BIAS_B));
#pragma unroll 1
          for (int t = 0; t < tiles; ++t, ++u) {
            const int s = (int)(u % NST);
            if (u >= NST) { barWait(empty + s, ((u / NST) - 1u) & 1u); if constexpr (LF_FL8_4X4_OPT && V8T == 2) asm volatile("fence.proxy.async.shared::cta;\n" ::: "memory"); }
            const uint32_t st = su(smem) + (uint32_t)s * STG;
            barExpect(full + s, bBytes);
            auto tmaB = [&](uint32_t d, int qc) { if constexpr (BIAS_T) tma3H(hintB, polB, d, &p.mb, full + s, qc, t * BK, h); else tma3H(hintB, polB, d, &p.mb, full + s, t * BK, qc, h); };
            tmaB(st,              q0);
            tmaB(st + BIAS_B,     q0 + BQ);
            if (!isPair) {
              tmaB(st + 2 * BIAS_B, q0 + 2 * BQ);
              if (!isTrip) tmaB(st + 3 * BIAS_B, q0 + 3 * BQ);
            }
          }
        }
      } else if (pTid == 32) {
        uint32_t u = 0;
        int q0, row0, h; bool isTrip, isPair;
        constexpr uint32_t kv1Bytes = (uint32_t)K_BLK + V_TX;
        for (int k = 0; itemAt(k, q0, row0, h, isTrip, isPair); ++k) {
          const uint32_t kvBytes = isPair ? (2u * kv1Bytes) : kv1Bytes;
#pragma unroll 1
          for (int t = 0; t < tiles; ++t, ++u) {
            const int s = (int)(u % NST);
            if (u >= NST) { barWait(empty + s, ((u / NST) - 1u) & 1u); if constexpr (LF_FL8_4X4_OPT && V8T == 2) asm volatile("fence.proxy.async.shared::cta;\n" ::: "memory"); }
            const uint32_t st = su(smem) + (uint32_t)s * STG;
            barExpect(full + s, kvBytes);
            if constexpr (V8T == 2) {
              tma3(st + KV0_OFF, &p.mg, full + s, 0, (t * KVH + h) * 128, row0 >> 2);
              if constexpr (PAIR8) { if (isPair) tma3(st + KV1_OFF, &p.mg, full + s, 0, (t * KVH + h) * 128, (row0 >> 2) + 1); }
            } else if (V8T == 0 && p.pv8tPack) {
              tma3(st + KV0_OFF, &p.mg, full + s, 0, (t * 4 + h) * 192, row0 >> 2);
              if constexpr (PAIR8) { if (isPair) tma3(st + KV1_OFF, &p.mg, full + s, 0, (t * 4 + h) * 192, (row0 >> 2) + 1); }
            } else {
              tma3(st + KV0_OFF, &p.mk8, full + s, 2 * Wd + h*D, t * BK, row0);
              if constexpr (V8T == 1) {
#pragma unroll
                for (int r = 0; r < 4; ++r) tma3(st + KV0_OFF + K_BLK + r * V_ROW, &p.mg, full + s, 0, t * 128 + h * D, row0 + r);
              } else {
                tma3(st + KV0_OFF + K_BLK, &p.mq, full + s, 2 * Wd + h*D, t * BK, row0);
                if constexpr (PAIR8) {
                  if (isPair) {
                    tma3(st + KV1_OFF,         &p.mk8, full + s, 2 * Wd + h*D, t * BK, row0 + 4);
                    tma3(st + KV1_OFF + K_BLK, &p.mq,  full + s, 2 * Wd + h*D, t * BK, row0 + 4);
                  }
                }
              }
            }
          }
        }
      } else if (pTid == 64) {
        int q0, row0, h; bool isTrip, isPair;
        for (int k = 0; itemAt(k, q0, row0, h, isTrip, isPair); ++k) {
          const int qs = (QSLOTS == 2) ? (k & 1) : 0;
          const uint32_t qPh = (QSLOTS == 2) ? ((uint32_t)(k >> 1) & 1u) : ((uint32_t)k & 1u);
          if (k >= QSLOTS) barWait(qEmpty + qs, qPh ^ 1u);
          const uint32_t qDst = su(smem) + O_Q + (uint32_t)qs * Q_QUAD;
          const int qC0 = p.qHp ? 0 : (h * D), qR0 = row0 + h * p.qHp;
          barExpect(qFull + qs, isTrip ? (uint32_t)(3 * Q_TILE) : (uint32_t)Q_QUAD);
          tma3H(hintQ, polQ, qDst,              &p.mq8, qFull + qs, qC0, q0,          qR0);
          tma3H(hintQ, polQ, qDst + Q_TILE,     &p.mq8, qFull + qs, qC0, q0 + BQ,     qR0);
          if constexpr (PAIR8) {
            if (isPair) {
              tma3H(hintQ, polQ, qDst + 2 * Q_TILE, &p.mq8, qFull + qs, qC0, q0,      qR0 + 4);
              tma3H(hintQ, polQ, qDst + 3 * Q_TILE, &p.mq8, qFull + qs, qC0, q0 + BQ, qR0 + 4);
            } else {
              tma3H(hintQ, polQ, qDst + 2 * Q_TILE, &p.mq8, qFull + qs, qC0, q0 + 2 * BQ, qR0);
              if (!isTrip) tma3H(hintQ, polQ, qDst + 3 * Q_TILE, &p.mq8, qFull + qs, qC0, q0 + 3 * BQ, qR0);
            }
          } else {
            tma3H(hintQ, polQ, qDst + 2 * Q_TILE, &p.mq8, qFull + qs, qC0, q0 + 2 * BQ, qR0);
            if (!isTrip) tma3H(hintQ, polQ, qDst + 3 * Q_TILE, &p.mq8, qFull + qs, qC0, q0 + 3 * BQ, qR0);
          }
        }
      }
    } else if (pTid == 0) {
      uint32_t u = 0;
      int q0, row0, h; bool isTrip, isPair;
      for (int k = 0; itemAt(k, q0, row0, h, isTrip, isPair); ++k) {
        const uint32_t stgBytes = IS_P8 ? (isPair ? (uint32_t)(2 * BIAS_B + 2 * (K_BLK + V_TX)) : (uint32_t)((isTrip ? 3 : 4) * BIAS_B + K_BLK + V_TX))
                                        : ((isTrip ? (uint32_t)(STG - BIAS_B) : (uint32_t)STG) - (uint32_t)V_BLK + V_TX);
        auto issueKV = [&](int t) {
          const int s = (int)(u % NST);
          if (u >= NST) { barWait(empty + s, ((u / NST) - 1u) & 1u); if constexpr (LF_FL8_4X4_OPT && V8T == 2) asm volatile("fence.proxy.async.shared::cta;\n" ::: "memory"); }
          const uint32_t st = su(smem) + (uint32_t)s * STG;
          barExpect(full + s, stgBytes);
          auto tmaB = [&](uint32_t d, int qc) { if constexpr (BIAS_T) tma3H(hintB, polB, d, &p.mb, full + s, qc, t * BK, h); else tma3H(hintB, polB, d, &p.mb, full + s, t * BK, qc, h); };
          auto issueB = [&]() {
            tmaB(st,              q0);
            tmaB(st + BIAS_B,     q0 + BQ);
            if (!isPair) {
              tmaB(st + 2 * BIAS_B, q0 + 2 * BQ);
              if (!isTrip) tmaB(st + 3 * BIAS_B, q0 + 3 * BQ);
            }
          };
          if constexpr (V8T == 2) {
            tma3(st + KV0_OFF, &p.mg, full + s, 0, (t * KVH + h) * 128, row0 >> 2);
            if constexpr (PAIR8) { if (isPair) tma3(st + KV1_OFF, &p.mg, full + s, 0, (t * KVH + h) * 128, (row0 >> 2) + 1); }
            issueB();
          } else {
            issueB();
            if (V8T == 0 && p.pv8tPack) {
              tma3(st + KV0_OFF, &p.mg, full + s, 0, (t * 4 + h) * 192, row0 >> 2);
              if constexpr (PAIR8) { if (isPair) tma3(st + KV1_OFF, &p.mg, full + s, 0, (t * 4 + h) * 192, (row0 >> 2) + 1); }
            } else {
              tma3(st + KV0_OFF, &p.mk8, full + s, 2 * Wd + h*D, t * BK, row0);
              if constexpr (V8T == 1) {
#pragma unroll
                for (int r = 0; r < 4; ++r) tma3(st + KV0_OFF + K_BLK + r * V_ROW, &p.mg, full + s, 0, t * 128 + h * D, row0 + r);
              } else {
                tma3(st + KV0_OFF + K_BLK, &p.mq, full + s, 2 * Wd + h*D, t * BK, row0);
                if constexpr (PAIR8) {
                  if (isPair) {
                    tma3(st + KV1_OFF,         &p.mk8, full + s, 2 * Wd + h*D, t * BK, row0 + 4);
                    tma3(st + KV1_OFF + K_BLK, &p.mq,  full + s, 2 * Wd + h*D, t * BK, row0 + 4);
                  }
                }
              }
            }
          }
          ++u;
        };
        const int tStart = (k > 0 && bal.kvFirst) ? (bal.kvFirst >= 2 ? 2 : 1) : 0;
        for (int t = 0; t < tStart; ++t) issueKV(t);
        const int qs = (QSLOTS == 2) ? (k & 1) : 0;
        const uint32_t qPh = (QSLOTS == 2) ? ((uint32_t)(k >> 1) & 1u) : ((uint32_t)k & 1u);
        if (k >= QSLOTS) barWait(qEmpty + qs, qPh ^ 1u);
        const uint32_t qDst = su(smem) + O_Q + (uint32_t)qs * Q_QUAD;
        const int qC0 = p.qHp ? 0 : (h * D), qR0 = row0 + h * p.qHp;
        barExpect(qFull + qs, isTrip ? (uint32_t)(3 * Q_TILE) : (uint32_t)Q_QUAD);
        tma3H(hintQ, polQ, qDst,              &p.mq8, qFull + qs, qC0, q0,          qR0);
        tma3H(hintQ, polQ, qDst + Q_TILE,     &p.mq8, qFull + qs, qC0, q0 + BQ,     qR0);
        if constexpr (PAIR8) {
          if (isPair) {
            tma3H(hintQ, polQ, qDst + 2 * Q_TILE, &p.mq8, qFull + qs, qC0, q0,      qR0 + 4);
            tma3H(hintQ, polQ, qDst + 3 * Q_TILE, &p.mq8, qFull + qs, qC0, q0 + BQ, qR0 + 4);
          } else {
            tma3H(hintQ, polQ, qDst + 2 * Q_TILE, &p.mq8, qFull + qs, qC0, q0 + 2 * BQ, qR0);
            if (!isTrip) tma3H(hintQ, polQ, qDst + 3 * Q_TILE, &p.mq8, qFull + qs, qC0, q0 + 3 * BQ, qR0);
          }
        } else {
          tma3H(hintQ, polQ, qDst + 2 * Q_TILE, &p.mq8, qFull + qs, qC0, q0 + 2 * BQ, qR0);
          if (!isTrip) tma3H(hintQ, polQ, qDst + 3 * Q_TILE, &p.mq8, qFull + qs, qC0, q0 + 3 * BQ, qR0);
        }
#pragma unroll 1
        for (int t = tStart; t < tiles; ++t) {
          issueKV(t);
        }
      }
    }
    return;
  }
  asm volatile("setmaxnreg.inc.sync.aligned.u32 112;\n" ::: "memory");
  const int warp = (tid >> 5) & 3, g = lane >> 2, tig = lane & 3;
  const uint32_t smBase = su(smem);
  uint32_t bBase0, bBase1, bBase2, bBase3;
  constexpr bool BS3_8D = PAIR8 && QWG && (V8T == 0) && !APPROX;
  if constexpr (BIAS_T) {
    const int trow = ((lane & 16) >> 1) + (lane & 7);
    const int tcol = warp * 2 + ((lane >> 3) & 1);
    bBase0 = smBase + ((uint32_t)trow * 128u + (((uint32_t)tcol ^ ((uint32_t)lane & 7u)) << 4));
    bBase1 = BS3_8D ? 0u : (bBase0 + 2048u);
    bBase2 = BS3_8D ? 0u : (bBase0 + 4096u);
    bBase3 = BS3_8D ? 0u : (bBase0 + 6144u);
  } else {
    const int brow = warp * 16 + (lane & 15), bkb = lane >> 4;
    bBase0 = smBase + ((uint32_t)brow * 128u + (((uint32_t)(0 + bkb) ^ ((uint32_t)brow & 7u)) << 4));
    bBase1 = BS3_8D ? 0u : (smBase + ((uint32_t)brow * 128u + (((uint32_t)(2 + bkb) ^ ((uint32_t)brow & 7u)) << 4)));
    bBase2 = BS3_8D ? 0u : (smBase + ((uint32_t)brow * 128u + (((uint32_t)(4 + bkb) ^ ((uint32_t)brow & 7u)) << 4)));
    bBase3 = BS3_8D ? 0u : (smBase + ((uint32_t)brow * 128u + (((uint32_t)(6 + bkb) ^ ((uint32_t)brow & 7u)) << 4)));
  }
  const uint32_t q0Addr = __shfl_sync(~0u, smBase + O_Q + (uint32_t)wg * 2048u, 0);
  const uint32_t q1Addr = q0Addr + Q_TILE, q2Addr = q0Addr + 2u * Q_TILE, q3Addr = q0Addr + 3u * Q_TILE;
  const uint32_t k0Stage = __shfl_sync(~0u, smBase + (uint32_t)(KV0_OFF + wg * 2048u), 0);
  const uint32_t v0Stage = __shfl_sync(~0u, smBase + (uint32_t)(KV0_OFF + K_BLK + wg * (uint32_t)((V8T == 2) ? 512 : V_ROW)), 0);
  const uint32_t kd0Lo = (uint32_t)desc32(k0Stage);
  const uint32_t startBaseS = __shfl_sync(~0u, (v0Stage >> 4) + ((su(smem + O_ONES) - v0Stage) << 12), 0);
  const uint32_t k1Stage = __shfl_sync(~0u, smBase + (uint32_t)(KV1_OFF + wg * 2048u), 0);
  const uint32_t v1Stage = __shfl_sync(~0u, smBase + (uint32_t)(KV1_OFF + K_BLK + wg * (uint32_t)((V8T == 2) ? 512 : V_ROW)), 0);
  const uint32_t kd1Lo = (uint32_t)desc32(k1Stage);
  const uint32_t startBaseS1 = __shfl_sync(~0u, (v1Stage >> 4) + ((su(smem + O_ONES) - v1Stage) << 12), 0);
  const uint32_t startStepS = ((uint32_t)STG >> 4) - ((uint32_t)STG << 12);
  const uint64_t qd0Base = desc32(q0Addr), qd1Base = desc32(q1Addr), qd2Base = desc32(q2Addr), qd3Base = desc32(q3Addr);
  auto doPV = [&](auto cwTag, auto firstTag, auto preTqTag, auto noComTag, int curS, uint32_t (&S)[16], PVAcc4x4& acc,
                  __half2& peaks, __half2& thresh, uint32_t& bFold, uint32_t& ovfMask, uint32_t ovfBitLo, uint32_t (&nextS)[16], uint32_t sBase = 0u, int preTq = -1) {
    constexpr int CW = decltype(cwTag)::value;
    constexpr bool FIRST = decltype(firstTag)::value;
    constexpr int PRE_TQ = decltype(preTqTag)::value;
    if constexpr (V8T > 0) {
      constexpr bool NO_COM = decltype(noComTag)::value;
      const uint32_t v8 = v0Stage + (uint32_t)curS * STG;
      const uint64_t vd0 = (V8T == 2) ? desc64_2048(v8) : desc64(v8);
      softmaxPV8_4x4<CW, FIRST, (V8T == 2), PRE_TQ, STG, NO_COM, BIAS_T>(S, acc, thresh, bFold, ovfMask, ovfBitLo, vd0, nextS, curS, bBase0, bBase1, bBase2, bBase3);
    } else {
      softmaxPV_4x4<CW, FIRST, APPROX, true, PRE_TQ, STG, BIAS_T>(curS, sBase ? sBase : startBaseS, startStepS, S, acc, peaks, thresh, bFold, ovfMask, ovfBitLo, nextS, bBase0, bBase1, bBase2, bBase3, preTq >= 0 ? preTq : PRE_TQ);
    }
  };
  uint32_t u = 0;
  int q0, row0, h; bool isTrip, isPair;
  for (int k = 0; itemAt(k, q0, row0, h, isTrip, isPair); ++k) {
    const int qs = (QSLOTS == 2) ? (k & 1) : 0;
    const uint32_t qPh = (QSLOTS == 2) ? ((uint32_t)(k >> 1) & 1u) : ((uint32_t)k & 1u);
    const uint64_t qOff = (uint64_t)((uint32_t)qs * (Q_QUAD >> 4));
    const uint64_t qd0 = qd0Base + qOff, qd1 = qd1Base + qOff, qd2 = qd2Base + qOff, qd3 = qd3Base + qOff;
    barWait(qFull + qs, qPh);
    if (PAIR8 != 1 && isTrip) {
      if constexpr (QWG && V8T == 2 && ONE_FENCE && LF_FL8_4X4_OPT) {
        const int wgU = wg;
        const int tqA = (wgU < 2) ? 0 : 2, rA0 = (wgU & 1) * 2;
        const uint32_t qSlot = __shfl_sync(~0u, smBase + O_Q + (uint32_t)qs * Q_QUAD, 0);
        const uint32_t qA0Addr = qSlot + (uint32_t)tqA * Q_TILE + (uint32_t)rA0 * 2048u;
        const uint32_t qBAddr  = qSlot + Q_TILE + (uint32_t)wgU * 2048u;
        const uint32_t kBase0  = __shfl_sync(~0u, smBase + (uint32_t)KV0_OFF, 0);
        const uint32_t kdBase0 = (uint32_t)desc32(kBase0);
        constexpr uint32_t KD_RSTEP = 2048u >> 4;
        const uint32_t vBase0  = __shfl_sync(~0u, smBase + (uint32_t)(KV0_OFF + K_BLK), 0);
        constexpr uint32_t V8_RSTEP = 512u;
        PVAcc4x4 a0{}, a1{}, a2{};
        __half2 thresh0 = __float2half2_rn(-65504.f), thresh1 = __float2half2_rn(-65504.f), thresh2 = __float2half2_rn(-65504.f);
        uint32_t bFold0 = 0u, bFold1 = 0u, bFold2 = 0u, ovfMask = 0u;
        uint32_t bias8[8], carry[16], next[16];
        int curS = (int)(u % NST); uint32_t curPh = (u / NST) & 1u;
        barWait(full + curS, curPh);
        loadBiasLo8_4x4<64, false, STG, BIAS_T>(0, tqA, curS, n, tig, bBase0, bBase1, bias8);
        loadBiasHi8_4x4<64, false, STG, BIAS_T>(0, tqA, curS, n, tig, bBase2, bBase3, carry);
        copyBiasLo8_4x4<64>(bias8, carry);
        issueQK8_4x4<64, STG, false>(curS, kdBase0 + (uint32_t)rA0 * KD_RSTEP, qA0Addr, carry);
        wgWait0(); fenceR(carry);
#define STEP3_8_BS1F(T_IDX, FIRST, CW, CLAST, HASNXT, NW, NLAST) do { \
          const uint64_t vdTile = desc64_2048(vBase0 + (uint32_t)curS * STG); \
          softmaxPV8_4x4_qwg<CW, FIRST, CLAST, true, STG, true, BIAS_T, true>(T_IDX, tqA, curS, n, tig, bBase2, bBase3, bias8, carry, a0, thresh0, bFold0, ovfMask, 1u, vdTile + (uint64_t)rA0 * (V8_RSTEP >> 4), next); \
          issueQK8_4x4<CW, STG, true>(curS, kdBase0 + (uint32_t)(rA0 + 1) * KD_RSTEP, qA0Addr + 2048u, next); \
          wgWait0(); fenceR(carry); fenceR(next); a0.fence(); \
          softmaxPV8_4x4_qwg<CW, FIRST, CLAST, true, STG, true, BIAS_T, false>(T_IDX, 1, curS, n, tig, bBase2, bBase3, bias8, next, a1, thresh1, bFold1, ovfMask, 4u, vdTile + (uint64_t)(rA0 + 1) * (V8_RSTEP >> 4), carry, bBase0, bBase1); \
          issueQK8_4x4<CW, STG, true>(curS, kdBase0 + (uint32_t)wgU * KD_RSTEP, qBAddr, carry); \
          wgWait0(); fenceR(next); fenceR(carry); a1.fence(); \
          if constexpr (!(HASNXT)) { __syncwarp(); if (lane == 0) barArrive(qEmpty + qs); } \
          if constexpr (HASNXT) { \
            int nxtS = curS + 1; uint32_t nxtPh = curPh; if (nxtS == NST) { nxtS = 0; nxtPh ^= 1u; } \
            softmaxPV8_4x4_qwg_next<CW, NW, FIRST, NLAST, true, STG, BIAS_T>((T_IDX) + 1, tqA, nxtS, nxtPh, full, n, tig, bBase0, bBase1, bBase2, bBase3, bias8, carry, a2, thresh2, bFold2, ovfMask, 16u, vdTile + (uint64_t)wgU * (V8_RSTEP >> 4), next); \
            issueQK8_4x4<NW, STG, true>(nxtS, kdBase0 + (uint32_t)rA0 * KD_RSTEP, qA0Addr, next); \
            wgWait0(); fenceR(carry); fenceR(next); a2.fence(); \
            __syncwarp(); if (lane == 0) barArrive(empty + curS); \
            for (int i = 0; i < 16; ++i) carry[i] = next[i]; \
            curS = nxtS; curPh = nxtPh; \
          } else { \
            softmaxPV8_4x4<CW, FIRST, true, 0, STG, false, BIAS_T>(carry, a2, thresh2, bFold2, ovfMask, 16u, vdTile + (uint64_t)wgU * (V8_RSTEP >> 4), next, curS, bBase0, bBase1, bBase2, bBase3); \
            wgWait0(); fenceR(carry); a2.fence(); \
            if constexpr (LAST == 32 || LAST == 64) { ovfMask |= (carry[LAST / 8 - 1] >> 31); } \
            __syncwarp(); if (lane == 0) barArrive(empty + curS); \
          } \
        } while (0)
        STEP3_8_BS1F(0, true, 64, false, true, 64, false); ++u;
#pragma unroll 1
        for (int t = 1; t < tiles - 2; ++t, ++u) {
          STEP3_8_BS1F(t, false, 64, false, true, 64, false);
        }
        STEP3_8_BS1F(tiles - 2, false, 64, false, true, LAST, true); ++u;
        STEP3_8_BS1F(tiles - 1, false, LAST, true, false, LAST, true); ++u;
#undef STEP3_8_BS1F
        writeOut4x4<true, true, GATHER_E8, GATED>(p, row0, rA0,     h, q0 + tqA * BQ, warp, g, tig, a0, ovfMask, 1u);
        writeOut4x4<true, true, GATHER_E8, GATED>(p, row0, rA0 + 1, h, q0 + tqA * BQ, warp, g, tig, a1, ovfMask, 4u);
        writeOut4x4<true, true, GATHER_E8, GATED>(p, row0, wgU,     h, q0 + BQ,       warp, g, tig, a2, ovfMask, 16u);
      } else if constexpr (QWG && V8T == 2 && !ONE_FENCE) {
        const int wgU = __shfl_sync(~0u, wg, 0);
        const int tqA = (wgU < 2) ? 0 : 2, rA0 = (wgU & 1) * 2;
        const uint32_t qSlot = __shfl_sync(~0u, smBase + O_Q + (uint32_t)qs * Q_QUAD, 0);
        const uint32_t qA0Addr = qSlot + (uint32_t)tqA * Q_TILE + (uint32_t)rA0 * 2048u;
        const uint32_t qBAddr  = qSlot + Q_TILE + (uint32_t)wgU * 2048u;
        const uint32_t kBase0  = __shfl_sync(~0u, smBase + (uint32_t)KV0_OFF, 0);
        const uint32_t kdBase0 = (uint32_t)desc32(kBase0);
        constexpr uint32_t KD_RSTEP = 2048u >> 4;
        const uint32_t vBase0  = __shfl_sync(~0u, smBase + (uint32_t)(KV0_OFF + K_BLK), 0);
        constexpr uint32_t V8_RSTEP = 512u;
        PVAcc4x4 a0{}, a1{}, a2{};
        __half2 thresh0 = __float2half2_rn(-65504.f), thresh1 = __float2half2_rn(-65504.f), thresh2 = __float2half2_rn(-65504.f);
        uint32_t bFold0 = 0u, bFold1 = 0u, bFold2 = 0u, ovfMask = 0u;
        uint32_t biasA[16], carry[16];
        int curS = (int)(u % NST); uint32_t curPh = (u / NST) & 1u;
        barWait(full + curS, curPh);
        loadBiasMaskXor4x4<64, false, STG, BIAS_T>(0, tqA, curS, n, tig, bBase0, biasA);
#define STEP3_8_BS(T_IDX, FIRST, CW, CLAST, HASNXT, NW, NLAST) do { \
          const uint64_t vdTile = desc64_2048(vBase0 + (uint32_t)curS * STG); \
          copyBias4x4<CW>(biasA, carry); \
          issueQK8_4x4<CW, STG, false>(curS, kdBase0 + (uint32_t)rA0 * KD_RSTEP, qA0Addr, carry); \
          issueQK8_4x4<CW, STG, false>(curS, kdBase0 + (uint32_t)(rA0 + 1) * KD_RSTEP, qA0Addr + 2048u, biasA); \
          asm volatile("wgmma.wait_group.sync.aligned 1;\n" ::: "memory"); \
          fenceR(carry); \
          softmaxPV8_4x4<CW, FIRST, true, 0, STG, false, BIAS_T>(carry, a0, thresh0, bFold0, ovfMask, 1u, vdTile + (uint64_t)rA0 * (V8_RSTEP >> 4), biasA); \
          asm volatile("wgmma.wait_group.sync.aligned 1;\n" ::: "memory"); \
          fenceR(biasA); \
          softmaxPV8_4x4<CW, FIRST, true, 0, STG, false, BIAS_T>(biasA, a1, thresh1, bFold1, ovfMask, 4u, vdTile + (uint64_t)(rA0 + 1) * (V8_RSTEP >> 4), carry); \
          asm volatile("wgmma.wait_group.sync.aligned 1;\n" ::: "memory"); \
          fenceR(carry); a0.fence(); \
          loadBiasMaskXor4x4<CW, CLAST, STG, BIAS_T>(T_IDX, 1, curS, n, tig, bBase0, carry); \
          issueQK8_4x4<CW, STG, false>(curS, kdBase0 + (uint32_t)wgU * KD_RSTEP, qBAddr, carry); \
          wgWait0(); fenceR(biasA); a1.fence(); fenceR(carry); \
          if constexpr (!(HASNXT)) { if (lane == 0) barArrive(qEmpty + qs); } \
          softmaxPV8_4x4<CW, FIRST, true, 0, STG, false, BIAS_T>(carry, a2, thresh2, bFold2, ovfMask, 16u, vdTile + (uint64_t)wgU * (V8_RSTEP >> 4), biasA); \
          if constexpr (HASNXT) { \
            int nxtS = curS + 1; uint32_t nxtPh = curPh; if (nxtS == NST) { nxtS = 0; nxtPh ^= 1u; } \
            barWait(full + nxtS, nxtPh); \
            loadBiasMaskXor4x4<NW, NLAST, STG, BIAS_T>((T_IDX) + 1, tqA, nxtS, n, tig, bBase0, biasA); \
            wgWait0(); fenceR(carry); a2.fence(); \
            asm volatile("fence.proxy.async.shared::cta;\n" ::: "memory"); __syncwarp(); if (lane == 0) barArrive(empty + curS); \
            curS = nxtS; curPh = nxtPh; \
          } else { \
            wgWait0(); fenceR(carry); a2.fence(); \
            asm volatile("fence.proxy.async.shared::cta;\n" ::: "memory"); __syncwarp(); if (lane == 0) barArrive(empty + curS); \
          } \
        } while (0)
        STEP3_8_BS(0, true, 64, false, true, 64, false); ++u;
#pragma unroll 1
        for (int t = 1; t < tiles - 2; ++t, ++u) {
          STEP3_8_BS(t, false, 64, false, true, 64, false);
        }
        STEP3_8_BS(tiles - 2, false, 64, false, true, LAST, true); ++u;
        STEP3_8_BS(tiles - 1, false, LAST, true, false, LAST, true); ++u;
#undef STEP3_8_BS
        writeOut4x4<true, true, GATHER_E8, GATED>(p, row0, rA0,     h, q0 + tqA * BQ, warp, g, tig, a0, ovfMask, 1u);
        writeOut4x4<true, true, GATHER_E8, GATED>(p, row0, rA0 + 1, h, q0 + tqA * BQ, warp, g, tig, a1, ovfMask, 4u);
        writeOut4x4<true, true, GATHER_E8, GATED>(p, row0, wgU,     h, q0 + BQ,       warp, g, tig, a2, ovfMask, 16u);
      } else if constexpr (BS3_8D) {
        const int wgU = __shfl_sync(~0u, wg, 0);
        const int tqA = (wgU < 2) ? 0 : 2, rA0 = (wgU & 1) * 2;
        const uint32_t qA0Addr = __shfl_sync(~0u, smBase + O_Q + (uint32_t)tqA * Q_TILE + (uint32_t)rA0 * 2048u, 0);
        const uint32_t qBAddr  = __shfl_sync(~0u, smBase + O_Q + Q_TILE + (uint32_t)wgU * 2048u, 0);
        const uint32_t kBase0  = __shfl_sync(~0u, smBase + (uint32_t)KV0_OFF, 0);
        const uint32_t kdBase0 = (uint32_t)desc32(kBase0);
        constexpr uint32_t KD_RSTEP = 2048u >> 4;
        const uint32_t vBase3  = kBase0 + K_BLK + 3u * 4096u;
        const uint32_t vStart3 = __shfl_sync(~0u, (vBase3 >> 4) + ((su(smem + O_ONES) - vBase3) << 12), 0);
        constexpr uint64_t V_RPOS8 = 0x00ffff00ull;
        PVAcc4x4 a0{}, a1{}, a2{};
        __half2 peaks0 = __float2half2_rn(-65504.f), peaks1 = __float2half2_rn(-65504.f), peaks2 = __float2half2_rn(-65504.f);
        __half2 thresh0 = __float2half2_rn(-65504.f), thresh1 = __float2half2_rn(-65504.f), thresh2 = __float2half2_rn(-65504.f);
        uint32_t bFold0 = 0u, bFold1 = 0u, bFold2 = 0u, ovfMask = 0u;
        uint32_t biasA[16], carry[16];
        int curS = (int)(u % NST); uint32_t curPh = (u / NST) & 1u;
        barWait(full + curS, curPh);
        loadBiasMaskXor4x4<64, false, STG, BIAS_T>(0, tqA, curS, n, tig, bBase0, biasA);
#define STEP3_8D_BS(T_IDX, FIRST, CW, CLAST, HASNXT, NW, NLAST) do { \
          const uint64_t vdTile3 = ((2ull << 62) | (32ull << 32)) | (uint64_t)(vStart3 + (uint32_t)curS * startStepS + (uint32_t)(CW / 16 - 1) * (64u - (64u << 16))); \
          copyBias4x4<CW>(biasA, carry); \
          issueQK8_4x4<CW, STG, false>(curS, kdBase0 + (uint32_t)rA0 * KD_RSTEP, qA0Addr, carry); \
          issueQK8_4x4<CW, STG, false>(curS, kdBase0 + (uint32_t)(rA0 + 1) * KD_RSTEP, qA0Addr + 2048u, biasA); \
          asm volatile("wgmma.wait_group.sync.aligned 1;\n" ::: "memory"); \
          fenceR(carry); \
          softmaxPV_4x4_vd<CW, FIRST, false, 1, 0, STG, BIAS_T>(curS, vdTile3 + (uint64_t)(3 - rA0) * V_RPOS8, carry, a0, peaks0, thresh0, bFold0, ovfMask, 1u, biasA); \
          asm volatile("wgmma.wait_group.sync.aligned 1;\n" ::: "memory"); \
          fenceR(biasA); \
          softmaxPV_4x4_vd<CW, FIRST, false, 1, 0, STG, BIAS_T>(curS, vdTile3 + (uint64_t)(2 - rA0) * V_RPOS8, biasA, a1, peaks1, thresh1, bFold1, ovfMask, 4u, carry); \
          asm volatile("wgmma.wait_group.sync.aligned 1;\n" ::: "memory"); \
          fenceR(carry); a0.fence(); \
          loadBiasMaskXor4x4<CW, CLAST, STG, BIAS_T>(T_IDX, 1, curS, n, tig, bBase0, carry); \
          issueQK8_4x4<CW, STG, false>(curS, kdBase0 + (uint32_t)wgU * KD_RSTEP, qBAddr, carry); \
          wgWait0(); fenceR(biasA); a1.fence(); fenceR(carry); \
          if constexpr (!(HASNXT)) { if (lane == 0) barArrive(qEmpty + qs); } \
          softmaxPV_4x4_vd<CW, FIRST, false, 1, 0, STG, BIAS_T>(curS, vdTile3 + (uint64_t)(3 - wgU) * V_RPOS8, carry, a2, peaks2, thresh2, bFold2, ovfMask, 16u, biasA); \
          if constexpr (HASNXT) { \
            int nxtS = curS + 1; uint32_t nxtPh = curPh; if (nxtS == NST) { nxtS = 0; nxtPh ^= 1u; } \
            barWait(full + nxtS, nxtPh); \
            loadBiasMaskXor4x4<NW, NLAST, STG, BIAS_T>((T_IDX) + 1, tqA, nxtS, n, tig, bBase0, biasA); \
            wgWait0(); fenceR(carry); a2.fence(); \
            asm volatile("fence.proxy.async.shared::cta;\n" ::: "memory"); __syncwarp(); if (lane == 0) barArrive(empty + curS); \
            curS = nxtS; curPh = nxtPh; \
          } else { \
            wgWait0(); fenceR(carry); a2.fence(); \
            asm volatile("fence.proxy.async.shared::cta;\n" ::: "memory"); __syncwarp(); if (lane == 0) barArrive(empty + curS); \
          } \
        } while (0)
        STEP3_8D_BS(0, true, 64, false, true, 64, false); ++u;
#pragma unroll 1
        for (int t = 1; t < tiles - 2; ++t, ++u) {
          STEP3_8D_BS(t, false, 64, false, true, 64, false);
        }
        STEP3_8D_BS(tiles - 2, false, 64, false, true, LAST, true); ++u;
        STEP3_8D_BS(tiles - 1, false, LAST, true, false, LAST, true); ++u;
#undef STEP3_8D_BS
        writeOut4x4<false, false, false, GATED>(p, row0, rA0,     h, q0 + tqA * BQ, warp, g, tig, a0, ovfMask, 1u);
        writeOut4x4<false, false, false, GATED>(p, row0, rA0 + 1, h, q0 + tqA * BQ, warp, g, tig, a1, ovfMask, 4u);
        writeOut4x4<false, false, false, GATED>(p, row0, wgU,     h, q0 + BQ,       warp, g, tig, a2, ovfMask, 16u);
      } else {
      PVAcc4x4 a0{}, a1{}, a2{};
      __half2 peaks0 = __float2half2_rn(-65504.f), thresh0 = __float2half2_rn(-65504.f);
      __half2 peaks1 = __float2half2_rn(-65504.f), thresh1 = __float2half2_rn(-65504.f);
      __half2 peaks2 = __float2half2_rn(-65504.f), thresh2 = __float2half2_rn(-65504.f);
      uint32_t bFold0 = 0u, bFold1 = 0u, bFold2 = 0u, ovfMask = 0u;
      uint32_t carry[16], next[16];
      int curS = (int)(u % NST); uint32_t curPh = (u / NST) & 1u;
      loadQK8_4x4<64, false, STG, false, false, BIAS_T>(0, 0, curS, curPh, n, tig, full, bBase0, bBase1, bBase2, bBase3, kd0Lo, qd0, carry);
      wgWait0(); fenceR(carry);
#define STEP3_8(T_IDX, FIRST, CW, CLAST, HASNXT, NW, NLAST) do { \
        constexpr bool OF = ONE_FENCE && (V8T > 0) && !(CLAST); \
        doPV(std::integral_constant<int, CW>{}, std::bool_constant<FIRST>{}, std::integral_constant<int, 1>{}, std::bool_constant<OF>{}, curS, carry, a0, peaks0, thresh0, bFold0, ovfMask, 1u, next); \
        loadQK8_4x4<CW, CLAST, STG, true, OF, BIAS_T>(1, T_IDX, curS, curPh, n, tig, full, bBase0, bBase1, bBase2, bBase3, kd0Lo, qd1, next); \
        wgWait0(); fenceR(carry); fenceR(next); a0.fence(); \
        doPV(std::integral_constant<int, CW>{}, std::bool_constant<FIRST>{}, std::integral_constant<int, 2>{}, std::bool_constant<OF>{}, curS, next, a1, peaks1, thresh1, bFold1, ovfMask, 4u, carry); \
        loadQK8_4x4<CW, CLAST, STG, true, OF, BIAS_T>(2, T_IDX, curS, curPh, n, tig, full, bBase0, bBase1, bBase2, bBase3, kd0Lo, qd2, carry); \
        wgWait0(); fenceR(next); fenceR(carry); a1.fence(); \
        if constexpr (!(HASNXT)) { if (lane == 0) barArrive(qEmpty + qs); } \
        doPV(std::integral_constant<int, CW>{}, std::bool_constant<FIRST>{}, std::integral_constant<int, 0>{}, std::false_type{}, curS, carry, a2, peaks2, thresh2, bFold2, ovfMask, 16u, next); \
        if constexpr (HASNXT) { \
          int nxtS = curS + 1; uint32_t nxtPh = curPh; if (nxtS == NST) { nxtS = 0; nxtPh ^= 1u; } \
          loadQK8_4x4<NW, NLAST, STG, false, false, BIAS_T>(0, (T_IDX) + 1, nxtS, nxtPh, n, tig, full, bBase0, bBase1, bBase2, bBase3, kd0Lo, qd0, next); \
          asm volatile("wgmma.wait_group.sync.aligned 1;\n" ::: "memory"); \
          fenceR(carry); a2.fence(); \
          asm volatile("fence.proxy.async.shared::cta;\n" ::: "memory"); __syncwarp(); if (lane == 0) barArrive(empty + curS); \
          wgWait0(); fenceR(next); \
          for (int i = 0; i < 16; ++i) { carry[i] = next[i]; } \
          curS = nxtS; curPh = nxtPh; \
        } else { \
          wgWait0(); fenceR(carry); a2.fence(); \
          asm volatile("fence.proxy.async.shared::cta;\n" ::: "memory"); __syncwarp(); if (lane == 0) barArrive(empty + curS); \
        } \
      } while (0)
      STEP3_8(0, true, 64, false, true, 64, false); ++u;
#pragma unroll 1
      for (int t = 1; t < tiles - 2; ++t, ++u) {
        STEP3_8(t, false, 64, false, true, 64, false);
      }
      STEP3_8(tiles - 2, false, 64, false, true, LAST, true); ++u;
      STEP3_8(tiles - 1, false, LAST, true, false, LAST, true); ++u;
#undef STEP3_8
      writeOut4x4<APPROX, (V8T == 2), GATHER_E8, GATED>(p, row0, wg, h, q0, warp, g, tig, a0, ovfMask, 1u);
      writeOut4x4<APPROX, (V8T == 2), GATHER_E8, GATED>(p, row0, wg, h, q0 + BQ, warp, g, tig, a1, ovfMask, 4u);
      writeOut4x4<APPROX, (V8T == 2), GATHER_E8, GATED>(p, row0, wg, h, q0 + 2 * BQ, warp, g, tig, a2, ovfMask, 16u);
      }
    } else if constexpr (QWG && V8T > 0) {
      const int bSlot = LF_FL8_4X4_OPT ? __shfl_sync(~0u, (PAIR8 && isPair) ? (wg & 1) : wg, 0) : ((PAIR8 && isPair) ? (wg & 1) : wg);
      const uint32_t kvOff = LF_FL8_4X4_OPT ? __shfl_sync(~0u, (PAIR8 && isPair && wg >= 2) ? (uint32_t)KV1_OFF : (uint32_t)KV0_OFF, 0) : ((PAIR8 && isPair && wg >= 2) ? (uint32_t)KV1_OFF : (uint32_t)KV0_OFF);
      const uint32_t outRowQPack = LF_FL8_4X4_OPT ? __shfl_sync(~0u, ((uint32_t)(row0 + ((PAIR8 && isPair && wg >= 2) ? 4 : 0)) << 16) | (uint32_t)(q0 + bSlot * BQ), 0) : 0u;
      const uint32_t qWgSlot = __shfl_sync(~0u, smBase + O_Q + (uint32_t)qs * Q_QUAD + (uint32_t)wg * Q_TILE, 0);
      const uint32_t kBase0 = __shfl_sync(~0u, smBase + kvOff, 0);
      const uint32_t kdBase0 = (uint32_t)desc32(kBase0);
      constexpr uint32_t KD_RSTEP = 2048u >> 4;
      const uint32_t vBase0 = __shfl_sync(~0u, smBase + kvOff + K_BLK, 0);
      constexpr uint32_t V8_RSTEP = (V8T == 2) ? 512u : (uint32_t)V_ROW;
      PVAcc4x4 a0{}, a1{}, a2{}, a3{};
      __half2 thresh0 = __float2half2_rn(-65504.f);
      __half2 thresh1 = __float2half2_rn(-65504.f);
      __half2 thresh2 = __float2half2_rn(-65504.f);
      __half2 thresh3 = __float2half2_rn(-65504.f);
      uint32_t bFold0 = 0u, bFold1 = 0u, bFold2 = 0u, bFold3 = 0u, ovfMask = 0u;
      uint32_t bias8[8], carry[16], next[16];
      int curS = (int)(u % NST); uint32_t curPh = (u / NST) & 1u;
      barWait(full + curS, curPh);
      loadBiasLo8_4x4<64, false, STG, BIAS_T>(0, bSlot, curS, n, tig, bBase0, bBase1, bias8);
      seedBiasHi8_4x4<64, false, STG, BIAS_T>(0, bSlot, curS, n, tig, bBase2, bBase3, bias8, carry);
      issueQK8_4x4<64, STG, false>(curS, kdBase0, qWgSlot, carry);
      wgWait0(); fenceR(carry);
#define STEP4_8_QWG(T_IDX, FIRST, CW, CLAST, HASNXT, NW, NLAST) do { \
        constexpr bool OF = ONE_FENCE && (LF_FL8_4X4_OPT ? true : !(CLAST)); \
        const uint64_t vdTile = (V8T == 2) ? desc64_2048(vBase0 + (uint32_t)curS * STG) : desc64(vBase0 + (uint32_t)curS * STG); \
        softmaxPV8_4x4_qwg<CW, FIRST, CLAST, (V8T == 2), STG, OF, BIAS_T>(T_IDX, bSlot, curS, n, tig, bBase2, bBase3, bias8, carry, a0, thresh0, bFold0, ovfMask, 1u, vdTile, next); \
        issueQK8_4x4<CW, STG, OF>(curS, kdBase0 + KD_RSTEP, qWgSlot + 2048u, next); \
        wgWait0(); fenceR(carry); fenceR(next); a0.fence(); \
        softmaxPV8_4x4_qwg<CW, FIRST, CLAST, (V8T == 2), STG, OF, BIAS_T>(T_IDX, bSlot, curS, n, tig, bBase2, bBase3, bias8, next, a1, thresh1, bFold1, ovfMask, 4u, vdTile + (uint64_t)(V8_RSTEP >> 4), carry); \
        issueQK8_4x4<CW, STG, OF>(curS, kdBase0 + 2u * KD_RSTEP, qWgSlot + 4096u, carry); \
        wgWait0(); fenceR(next); fenceR(carry); a1.fence(); \
        softmaxPV8_4x4_qwg<CW, FIRST, CLAST, (V8T == 2), STG, OF, BIAS_T>(T_IDX, bSlot, curS, n, tig, bBase2, bBase3, bias8, carry, a2, thresh2, bFold2, ovfMask, 16u, vdTile + 2ull * (uint64_t)(V8_RSTEP >> 4), next); \
        issueQK8_4x4<CW, STG, OF>(curS, kdBase0 + 3u * KD_RSTEP, qWgSlot + 6144u, next); \
        wgWait0(); fenceR(carry); fenceR(next); a2.fence(); \
        if constexpr (!(HASNXT)) { __syncwarp(); if (lane == 0) barArrive(qEmpty + qs); } \
        if constexpr (OF && HASNXT) { \
          int nxtS = curS + 1; uint32_t nxtPh = curPh; if (nxtS == NST) { nxtS = 0; nxtPh ^= 1u; } \
          softmaxPV8_4x4_qwg_next<CW, NW, FIRST, NLAST, (V8T == 2), STG, BIAS_T>((T_IDX) + 1, bSlot, nxtS, nxtPh, full, n, tig, bBase0, bBase1, bBase2, bBase3, bias8, next, a3, thresh3, bFold3, ovfMask, 64u, vdTile + 3ull * (uint64_t)(V8_RSTEP >> 4), carry); \
          issueQK8_4x4<NW, STG, true>(nxtS, kdBase0, qWgSlot, carry); \
          wgWait0(); fenceR(next); fenceR(carry); a3.fence(); \
          if constexpr (LF_FL8_4X4_OPT == 0) asm volatile("fence.proxy.async.shared::cta;\n" ::: "memory"); \
          __syncwarp(); if (lane == 0) barArrive(empty + curS); \
          curS = nxtS; curPh = nxtPh; \
        } else { \
          softmaxPV8_4x4<CW, FIRST, (V8T == 2), 0, STG, false, BIAS_T>(next, a3, thresh3, bFold3, ovfMask, 64u, vdTile + 3ull * (uint64_t)(V8_RSTEP >> 4), carry, curS, bBase0, bBase1, bBase2, bBase3); \
          if constexpr (HASNXT) { \
            int nxtS = curS + 1; uint32_t nxtPh = curPh; if (nxtS == NST) { nxtS = 0; nxtPh ^= 1u; } \
            barWait(full + nxtS, nxtPh); \
            loadBiasLo8_4x4<NW, NLAST, STG, BIAS_T>((T_IDX) + 1, bSlot, nxtS, n, tig, bBase0, bBase1, bias8); \
            seedBiasHi8_4x4<NW, NLAST, STG, BIAS_T>((T_IDX) + 1, bSlot, nxtS, n, tig, bBase2, bBase3, bias8, carry); \
            issueQK8_4x4<NW, STG, false>(nxtS, kdBase0, qWgSlot, carry); \
            asm volatile("wgmma.wait_group.sync.aligned 1;\n" ::: "memory"); \
            fenceR(next); a3.fence(); \
            if constexpr (LF_FL8_4X4_OPT == 0) asm volatile("fence.proxy.async.shared::cta;\n" ::: "memory"); \
            __syncwarp(); if (lane == 0) barArrive(empty + curS); \
            wgWait0(); fenceR(carry); \
            curS = nxtS; curPh = nxtPh; \
          } else { \
            wgWait0(); fenceR(next); a3.fence(); \
            if constexpr (LF_FL8_4X4_OPT && (LAST == 32 || LAST == 64)) { ovfMask |= (next[LAST / 8 - 1] >> 31); } \
            if constexpr (LF_FL8_4X4_OPT == 0) asm volatile("fence.proxy.async.shared::cta;\n" ::: "memory"); \
            __syncwarp(); if (lane == 0) barArrive(empty + curS); \
          } \
        } \
      } while (0)
      STEP4_8_QWG(0, true, 64, false, true, 64, false); ++u;
#pragma unroll 1
      for (int t = 1; t < tiles - 2; ++t, ++u) {
        STEP4_8_QWG(t, false, 64, false, true, 64, false);
      }
      STEP4_8_QWG(tiles - 2, false, 64, false, true, LAST, true); ++u;
      STEP4_8_QWG(tiles - 1, false, LAST, true, false, LAST, true); ++u;
#undef STEP4_8_QWG
      const int outRow0 = LF_FL8_4X4_OPT ? (int)(outRowQPack >> 16) : (row0 + ((PAIR8 && isPair && wg >= 2) ? 4 : 0));
      const int qOut = LF_FL8_4X4_OPT ? (int)(outRowQPack & 0xffffu) : (q0 + bSlot * BQ);
      writeOut4x4<APPROX, (V8T == 2), GATHER_E8, GATED>(p, outRow0, 0, h, qOut, warp, g, tig, a0, ovfMask, 1u);
      writeOut4x4<APPROX, (V8T == 2), GATHER_E8, GATED>(p, outRow0, 1, h, qOut, warp, g, tig, a1, ovfMask, 4u);
      writeOut4x4<APPROX, (V8T == 2), GATHER_E8, GATED>(p, outRow0, 2, h, qOut, warp, g, tig, a2, ovfMask, 16u);
      writeOut4x4<APPROX, (V8T == 2), GATHER_E8, GATED>(p, outRow0, 3, h, qOut, warp, g, tig, a3, ovfMask, 64u);
    } else if constexpr (QWG && V8T == 0 && !APPROX) {
      const int wgU = __shfl_sync(~0u, wg, 0);
      const int bSlot = (PAIR8 && isPair) ? (wgU & 1) : wgU;
      const uint32_t kvOff = (PAIR8 && isPair && wgU >= 2) ? (uint32_t)KV1_OFF : (uint32_t)KV0_OFF;
      const uint32_t qWgAddr = __shfl_sync(~0u, smBase + O_Q + (uint32_t)wgU * Q_TILE, 0);
      const uint32_t kBase0 = __shfl_sync(~0u, smBase + kvOff, 0);
      const uint32_t kdBase0 = (uint32_t)desc32(kBase0);
      constexpr uint32_t KD_RSTEP = 2048u >> 4;
      const uint32_t vBase3 = kBase0 + K_BLK + 3u * 4096u;
      const uint32_t vStart3 = __shfl_sync(~0u, (vBase3 >> 4) + ((su(smem + O_ONES) - vBase3) << 12), 0);
      constexpr uint64_t V_RPOS8 = 0x00ffff00ull;
      PVAcc4x4 a0{}, a1{}, a2{}, a3{};
      __half2 peaks0 = __float2half2_rn(-65504.f), peaks1 = __float2half2_rn(-65504.f);
      __half2 peaks2 = __float2half2_rn(-65504.f), peaks3 = __float2half2_rn(-65504.f);
      __half2 thresh0 = __float2half2_rn(-65504.f), thresh1 = __float2half2_rn(-65504.f);
      __half2 thresh2 = __float2half2_rn(-65504.f), thresh3 = __float2half2_rn(-65504.f);
      uint32_t bFold0 = 0u, bFold1 = 0u, bFold2 = 0u, bFold3 = 0u, ovfMask = 0u;
      uint32_t bias[16], carry[16];
      int curS = (int)(u % NST); uint32_t curPh = (u / NST) & 1u;
      barWait(full + curS, curPh);
      constexpr bool USE_PAIR_G2_8D = (!SPLIT && PAIR8 == 0 && (LAST == 48 || LAST == 16)) || (PAIR8 == 2);
      loadBiasMaskXor4x4<64, false, STG, BIAS_T>(0, bSlot, curS, n, tig, bBase0, carry);
#define STEP4_8D_QWG(T_IDX, FIRST, CW, CLAST, HASNXT, NW, NLAST) do { \
        const uint64_t vdTile3 = ((2ull << 62) | (32ull << 32)) | (uint64_t)(vStart3 + (uint32_t)curS * startStepS + (uint32_t)(CW / 16 - 1) * (64u - (64u << 16))); \
        copyBias4x4<CW>(carry, bias); \
        issueQK8_4x4<CW, STG, false>(curS, kdBase0,            qWgAddr,          carry); \
        issueQK8_4x4<CW, STG, false>(curS, kdBase0 + KD_RSTEP, qWgAddr + 2048u,  bias); \
        asm volatile("wgmma.wait_group.sync.aligned 1;\n" ::: "memory"); \
        fenceR(carry); \
        softmaxPV_4x4_vd<CW, FIRST, false, (USE_PAIR_G2_8D ? 2 : 1), 0, STG, BIAS_T>(curS, vdTile3 + 3ull * V_RPOS8, carry, a0, peaks0, thresh0, bFold0, ovfMask, 1u, bias); \
        asm volatile("wgmma.wait_group.sync.aligned 1;\n" ::: "memory"); \
        fenceR(bias); \
        softmaxPV_4x4_vd<CW, FIRST, false, (USE_PAIR_G2_8D ? 2 : 1), 0, STG, BIAS_T>(curS, vdTile3 + 2ull * V_RPOS8, bias, a1, peaks1, thresh1, bFold1, ovfMask, 4u, carry); \
        if constexpr (USE_PAIR_G2_8D) { \
          wgWait0(); fenceR(carry); a0.fence(); fenceR(bias); a1.fence(); \
          loadBiasMaskXor4x4<CW, CLAST, STG, BIAS_T>(T_IDX, bSlot, curS, n, tig, bBase0, carry); \
        } else { \
          asm volatile("wgmma.wait_group.sync.aligned 1;\n" ::: "memory"); \
          fenceR(carry); a0.fence(); \
          loadBiasMaskXor4x4<CW, CLAST, STG, BIAS_T>(T_IDX, bSlot, curS, n, tig, bBase0, carry); \
          wgWait0(); fenceR(bias); a1.fence(); \
        } \
        copyBias4x4<CW>(carry, bias); \
        issueQK8_4x4<CW, STG, false>(curS, kdBase0 + 2u * KD_RSTEP, qWgAddr + 4096u,  carry); \
        issueQK8_4x4<CW, STG, false>(curS, kdBase0 + 3u * KD_RSTEP, qWgAddr + 6144u,  bias); \
        asm volatile("wgmma.wait_group.sync.aligned 1;\n" ::: "memory"); \
        fenceR(carry); \
        softmaxPV_4x4_vd<CW, FIRST, false, (USE_PAIR_G2_8D ? 2 : 1), 0, STG, BIAS_T>(curS, vdTile3 + V_RPOS8, carry, a2, peaks2, thresh2, bFold2, ovfMask, 16u, bias); \
        asm volatile("wgmma.wait_group.sync.aligned 1;\n" ::: "memory"); \
        fenceR(bias); \
        if constexpr (!(HASNXT)) { if (lane == 0) barArrive(qEmpty + qs); } \
        softmaxPV_4x4_vd<CW, FIRST, false, (USE_PAIR_G2_8D ? 2 : 1), 0, STG, BIAS_T>(curS, vdTile3, bias, a3, peaks3, thresh3, bFold3, ovfMask, 64u, carry); \
        if constexpr (USE_PAIR_G2_8D) { \
          wgWait0(); fenceR(carry); a2.fence(); fenceR(bias); a3.fence(); \
          asm volatile("fence.proxy.async.shared::cta;\n" ::: "memory"); __syncwarp(); if (lane == 0) barArrive(empty + curS); \
          if constexpr (HASNXT) { \
            int nxtS = curS + 1; uint32_t nxtPh = curPh; if (nxtS == NST) { nxtS = 0; nxtPh ^= 1u; } \
            barWait(full + nxtS, nxtPh); \
            loadBiasMaskXor4x4<NW, NLAST, STG, BIAS_T>((T_IDX) + 1, bSlot, nxtS, n, tig, bBase0, carry); \
            curS = nxtS; curPh = nxtPh; \
          } \
        } else if constexpr (HASNXT) { \
          int nxtS = curS + 1; uint32_t nxtPh = curPh; if (nxtS == NST) { nxtS = 0; nxtPh ^= 1u; } \
          asm volatile("wgmma.wait_group.sync.aligned 1;\n" ::: "memory"); \
          fenceR(carry); a2.fence(); \
          barWait(full + nxtS, nxtPh); \
          loadBiasMaskXor4x4<NW, NLAST, STG, BIAS_T>((T_IDX) + 1, bSlot, nxtS, n, tig, bBase0, carry); \
          wgWait0(); fenceR(bias); a3.fence(); \
          asm volatile("fence.proxy.async.shared::cta;\n" ::: "memory"); __syncwarp(); if (lane == 0) barArrive(empty + curS); \
          curS = nxtS; curPh = nxtPh; \
        } else { \
          wgWait0(); fenceR(carry); a2.fence(); fenceR(bias); a3.fence(); \
          asm volatile("fence.proxy.async.shared::cta;\n" ::: "memory"); __syncwarp(); if (lane == 0) barArrive(empty + curS); \
        } \
      } while (0)
      STEP4_8D_QWG(0, true, 64, false, true, 64, false); ++u;
#pragma unroll 1
      for (int t = 1; t < tiles - 2; ++t, ++u) {
        STEP4_8D_QWG(t, false, 64, false, true, 64, false);
      }
      STEP4_8D_QWG(tiles - 2, false, 64, false, true, LAST, true); ++u;
      STEP4_8D_QWG(tiles - 1, false, LAST, true, false, LAST, true); ++u;
#undef STEP4_8D_QWG
      const int outRow0 = row0 + ((PAIR8 && isPair && wgU >= 2) ? 4 : 0);
      const int qOut = q0 + bSlot * BQ;
      writeOut4x4<false, false, false, GATED>(p, outRow0, 0, h, qOut, warp, g, tig, a0, ovfMask, 1u);
      writeOut4x4<false, false, false, GATED>(p, outRow0, 1, h, qOut, warp, g, tig, a1, ovfMask, 4u);
      writeOut4x4<false, false, false, GATED>(p, outRow0, 2, h, qOut, warp, g, tig, a2, ovfMask, 16u);
      writeOut4x4<false, false, false, GATED>(p, outRow0, 3, h, qOut, warp, g, tig, a3, ovfMask, 64u);
    } else {
      const uint32_t kdLoB = (PAIR8 && isPair) ? kd1Lo : kd0Lo;
      const uint32_t startBaseSB = (PAIR8 && isPair) ? startBaseS1 : startBaseS;
      const int tq2 = (PAIR8 && isPair) ? 0 : 2;
      const int tq3 = (PAIR8 && isPair) ? 1 : 3;
      PVAcc4x4 a0{}, a1{}, a2{}, a3{};
      __half2 peaks0 = __float2half2_rn(-65504.f), thresh0 = __float2half2_rn(-65504.f);
      __half2 peaks1 = __float2half2_rn(-65504.f), thresh1 = __float2half2_rn(-65504.f);
      __half2 peaks2 = __float2half2_rn(-65504.f), thresh2 = __float2half2_rn(-65504.f);
      __half2 peaks3 = __float2half2_rn(-65504.f), thresh3 = __float2half2_rn(-65504.f);
      uint32_t bFold0 = 0u, bFold1 = 0u, bFold2 = 0u, bFold3 = 0u, ovfMask = 0u;
      uint32_t carry[16], next[16];
      int curS = (int)(u % NST); uint32_t curPh = (u / NST) & 1u;
      loadQK8_4x4<64, false, STG, false, false, BIAS_T>(0, 0, curS, curPh, n, tig, full, bBase0, bBase1, bBase2, bBase3, kd0Lo, qd0, carry);
      wgWait0(); fenceR(carry);
#define STEP4_8(T_IDX, FIRST, CW, CLAST, HASNXT, NW, NLAST) do { \
        constexpr bool OF = ONE_FENCE && (V8T > 0) && !(CLAST); \
        doPV(std::integral_constant<int, CW>{}, std::bool_constant<FIRST>{}, std::integral_constant<int, 1>{}, std::bool_constant<OF>{}, curS, carry, a0, peaks0, thresh0, bFold0, ovfMask, 1u, next, startBaseS, 1); \
        loadQK8_4x4<CW, CLAST, STG, true, OF, BIAS_T>(1, T_IDX, curS, curPh, n, tig, full, bBase0, bBase1, bBase2, bBase3, kd0Lo, qd1, next); \
        wgWait0(); fenceR(carry); fenceR(next); a0.fence(); \
        doPV(std::integral_constant<int, CW>{}, std::bool_constant<FIRST>{}, std::integral_constant<int, 2>{}, std::bool_constant<OF>{}, curS, next, a1, peaks1, thresh1, bFold1, ovfMask, 4u, carry, startBaseS, tq2); \
        loadQK8_4x4<CW, CLAST, STG, true, OF, BIAS_T>(tq2, T_IDX, curS, curPh, n, tig, full, bBase0, bBase1, bBase2, bBase3, kdLoB, qd2, carry); \
        wgWait0(); fenceR(next); fenceR(carry); a1.fence(); \
        doPV(std::integral_constant<int, CW>{}, std::bool_constant<FIRST>{}, std::integral_constant<int, 3>{}, std::bool_constant<OF>{}, curS, carry, a2, peaks2, thresh2, bFold2, ovfMask, 16u, next, startBaseSB, tq3); \
        loadQK8_4x4<CW, CLAST, STG, true, OF, BIAS_T>(tq3, T_IDX, curS, curPh, n, tig, full, bBase0, bBase1, bBase2, bBase3, kdLoB, qd3, next); \
        wgWait0(); fenceR(carry); fenceR(next); a2.fence(); \
        if constexpr (!(HASNXT)) { if (lane == 0) barArrive(qEmpty + qs); } \
        doPV(std::integral_constant<int, CW>{}, std::bool_constant<FIRST>{}, std::integral_constant<int, 0>{}, std::false_type{}, curS, next, a3, peaks3, thresh3, bFold3, ovfMask, 64u, carry, startBaseSB); \
        if constexpr (HASNXT) { \
          int nxtS = curS + 1; uint32_t nxtPh = curPh; if (nxtS == NST) { nxtS = 0; nxtPh ^= 1u; } \
          loadQK8_4x4<NW, NLAST, STG, false, false, BIAS_T>(0, (T_IDX) + 1, nxtS, nxtPh, n, tig, full, bBase0, bBase1, bBase2, bBase3, kd0Lo, qd0, carry); \
          asm volatile("wgmma.wait_group.sync.aligned 1;\n" ::: "memory"); \
          fenceR(next); a3.fence(); \
          asm volatile("fence.proxy.async.shared::cta;\n" ::: "memory"); __syncwarp(); if (lane == 0) barArrive(empty + curS); \
          wgWait0(); fenceR(carry); \
          curS = nxtS; curPh = nxtPh; \
        } else { \
          wgWait0(); fenceR(next); a3.fence(); \
          asm volatile("fence.proxy.async.shared::cta;\n" ::: "memory"); __syncwarp(); if (lane == 0) barArrive(empty + curS); \
        } \
      } while (0)
      STEP4_8(0, true, 64, false, true, 64, false); ++u;
#pragma unroll 1
      for (int t = 1; t < tiles - 2; ++t, ++u) {
        STEP4_8(t, false, 64, false, true, 64, false);
      }
      STEP4_8(tiles - 2, false, 64, false, true, LAST, true); ++u;
      STEP4_8(tiles - 1, false, LAST, true, false, LAST, true); ++u;
#undef STEP4_8
      const int rowB = (PAIR8 && isPair) ? (row0 + 4) : row0;
      const int q2Out = (PAIR8 && isPair) ? q0 : (q0 + 2 * BQ);
      const int q3Out = (PAIR8 && isPair) ? (q0 + BQ) : (q0 + 3 * BQ);
      writeOut4x4<APPROX, (V8T == 2), GATHER_E8, GATED>(p, row0, wg, h, q0, warp, g, tig, a0, ovfMask, 1u);
      writeOut4x4<APPROX, (V8T == 2), GATHER_E8, GATED>(p, row0, wg, h, q0 + BQ, warp, g, tig, a1, ovfMask, 4u);
      writeOut4x4<APPROX, (V8T == 2), GATHER_E8, GATED>(p, rowB, wg, h, q2Out, warp, g, tig, a2, ovfMask, 16u);
      writeOut4x4<APPROX, (V8T == 2), GATHER_E8, GATED>(p, rowB, wg, h, q3Out, warp, g, tig, a3, ovfMask, 64u);
    }
  }
#endif
}

template <int LAST, bool GATED>
static void run16_4x4(const Params& p, int sms, bool useRh, cudaStream_t stream, bool usePdl) {
  constexpr size_t SMEM = 198704;
  static const bool fl192s = true;
  static const int flSplit16Env = -1;
  const bool flSplit16 = (flSplit16Env >= 0) ? (flSplit16Env != 0) : (sms >= 132);
  static const int fl16KvFirst = 1;
  static const int fl16_3w = (sms >= 132 ? 1 : 0);
  const bool useApprox = p.approx && fl192s && p.outSc >= 16.f;
  const int grid = std::min(p.items, sms);
  SplitTail st = flSplit16 ? computeSplitTail(p.n, p.rows, p.heads, grid) : SplitTail{};
  st.kvFirst = (fl16_3w >= 2 || (fl16_3w == 1 && useApprox)) ? 3 : fl16KvFirst;
  static const int fl16Qwg = -1;
  static const int fl16Qwg16 = 1;
  static const int fl16Qwg16G2 = 1;
  static const int fl16QwgMinN = 577;
  static const int fl16Bs3 = 1;
  static const int fl16Pair8 = 1;
  static const int fl4x4Pdl = -1;
  const bool pdlUse = usePdl && (fl4x4Pdl >= 0 ? (fl4x4Pdl != 0) : (p.n < 385));
  const bool useQwg = useApprox && (fl16Qwg >= 0 ? (fl16Qwg != 0) : (p.n >= fl16QwgMinN));
  const bool useBs3 = useQwg && (fl16Bs3 != 0);
  const int qt1 = (p.n + BQ - 1) / BQ, rg4 = (p.rows + 3) / 4;
  const bool p8Rem2 = ((qt1 & 3) == 2) && qt1 >= 10;
  const bool p8Rem1 = (LF_FL_PAIR8_R1 != 0) && (LAST == 32) && ((qt1 & 3) == 1) && qt1 >= 9 &&
                      (useBs3 || (!useApprox && (fl16Qwg16 > 0) && (fl16Bs3 != 0)));
  const bool usePair8Shape = (fl16Pair8 > 0) && !st.on && (p8Rem2 || p8Rem1) && rg4 >= 2 && ((rg4 & 1) == 0);
  const bool usePair8 = usePair8Shape && (useBs3 || (!useApprox && ((LF_FL16_4X4_OPT ? (qt1 >= 10) : (qt1 >= 14)) || p8Rem1)));
  st.headPair = ((LF_FL16_HP != 0) && !st.on && !usePair8 && p.n >= 769) ? 1 : 0;
  const bool use16dQwgP8 = !useApprox && (fl16Qwg16 > 0) && (fl16Bs3 != 0) && (LF_FL16_4X4_OPT ? true : (LAST == 64 || LAST == 32)) && usePair8;
  const bool use16dQwgG2 = !useApprox && (fl16Qwg16G2 > 0) && (fl16Bs3 != 0) && (LF_FL16_4X4_OPT ? true : (!st.on && (LAST == 48 || LAST == 32))) && !usePair8 && (p.n >= fl16QwgMinN);
  const int perRowP8 = p8Rem1 ? (((qt1 - 5) >> 2) + 1) : ((qt1 - 2) >> 2);
  const int totalItemsP8 = (rg4 >> 1) * p.heads * (2 * perRowP8 + 1);
  const int gridP8 = usePair8 ? std::min(totalItemsP8, sms) : grid;
  constexpr size_t SMEM_P8 = 231552;
  auto go = [&](auto rhTag, auto apTag, auto spTag, auto btTag) {
    constexpr bool AP = decltype(apTag)::value;
    constexpr bool BT = decltype(btTag)::value;
    if constexpr (AP) {
      if (useBs3) {
        if constexpr (!decltype(spTag)::value) {
          if (usePair8) {
#if LF_FL16_4X4_OPT
            if constexpr (LAST == 32) {
              if (p8Rem1) {
                auto k = streamRows16_4x4K<LAST, decltype(rhTag)::value, true, false, true, true, BT, 2, GATED>;
                static thread_local bool ready = false;
                setSmemOnce4(k, ready, SMEM_P8);
                launchPdl4Split(k, dim3((unsigned)gridP8), dim3(640), SMEM_P8, p, st, stream, pdlUse);
                return;
              }
            }
            auto k = streamRows16_4x4K<LAST, decltype(rhTag)::value, true, false, true, true, BT, 1, GATED>;
            static thread_local bool ready = false;
            setSmemOnce4(k, ready, SMEM_P8);
            launchPdl4Split(k, dim3((unsigned)gridP8), dim3(640), SMEM_P8, p, st, stream, pdlUse);
            return;
#else
            constexpr int P8_M = (LAST == 32) ? 2 : 1;
            auto k = streamRows16_4x4K<LAST, decltype(rhTag)::value, true, false, true, true, BT, P8_M, GATED>;
            static thread_local bool ready = false;
            setSmemOnce4(k, ready, SMEM_P8);
            launchPdl4Split(k, dim3((unsigned)gridP8), dim3(640), SMEM_P8, p, st, stream, pdlUse);
            return;
#endif
          }
        }
        auto k = streamRows16_4x4K<LAST, decltype(rhTag)::value, true, decltype(spTag)::value, true, true, BT, 0, GATED>;
        static thread_local bool ready = false;
        setSmemOnce4(k, ready, SMEM);
        launchPdl4Split(k, dim3((unsigned)grid), dim3(640), SMEM, p, st, stream, pdlUse);
        return;
      }
      if constexpr (!BT) {
        if (useQwg) {
          auto k = streamRows16_4x4K<LAST, decltype(rhTag)::value, true, decltype(spTag)::value, true, false, false, 0, GATED>;
          static thread_local bool ready = false;
          setSmemOnce4(k, ready, SMEM);
          launchPdl4Split(k, dim3((unsigned)grid), dim3(640), SMEM, p, st, stream, pdlUse);
          return;
        }
        auto k = streamRows16_4x4K<LAST, decltype(rhTag)::value, true, decltype(spTag)::value, false, false, false, 0, GATED>;
        static thread_local bool ready = false;
        setSmemOnce4(k, ready, SMEM);
        launchPdl4Split(k, dim3((unsigned)grid), dim3(640), SMEM, p, st, stream, pdlUse);
        return;
      }
    } else {
      if constexpr (!decltype(spTag)::value && (LF_FL16_4X4_OPT || LAST == 64 || LAST == 32)) {
        if (use16dQwgP8) {
#if LF_FL16_4X4_OPT
          if constexpr (LAST == 32) {
            if (p8Rem1) {
              auto k = streamRows16_4x4K<LAST, decltype(rhTag)::value, false, false, true, true, BT, 2, GATED>;
              static thread_local bool ready = false;
              setSmemOnce4(k, ready, SMEM_P8);
              launchPdl4Split(k, dim3((unsigned)gridP8), dim3(640), SMEM_P8, p, st, stream, pdlUse);
              return;
            }
          }
          auto k = streamRows16_4x4K<LAST, decltype(rhTag)::value, false, false, true, true, BT, 1, GATED>;
          static thread_local bool ready = false;
          setSmemOnce4(k, ready, SMEM_P8);
          launchPdl4Split(k, dim3((unsigned)gridP8), dim3(640), SMEM_P8, p, st, stream, pdlUse);
          return;
#else
          constexpr int P8_M = (LAST == 32) ? 2 : 1;
          auto k = streamRows16_4x4K<LAST, decltype(rhTag)::value, false, false, true, true, BT, P8_M, GATED>;
          static thread_local bool ready = false;
          setSmemOnce4(k, ready, SMEM_P8);
          launchPdl4Split(k, dim3((unsigned)gridP8), dim3(640), SMEM_P8, p, st, stream, pdlUse);
          return;
#endif
        }
      }
      if constexpr (LF_FL16_4X4_OPT || (!decltype(spTag)::value && (LAST == 48 || LAST == 32))) {
        if (use16dQwgG2) {
          auto k = streamRows16_4x4K<LAST, decltype(rhTag)::value, false, decltype(spTag)::value, true, true, BT, 0, GATED>;
          static thread_local bool ready = false;
          setSmemOnce4(k, ready, SMEM);
          launchPdl4Split(k, dim3((unsigned)grid), dim3(640), SMEM, p, st, stream, pdlUse);
          return;
        }
      }
      if constexpr (!decltype(spTag)::value) {
        if (usePair8) {
          auto k = streamRows16_4x4K<LAST, decltype(rhTag)::value, false, false, false, false, BT, 1, GATED>;
          static thread_local bool ready = false;
          setSmemOnce4(k, ready, SMEM_P8);
          launchPdl4Split(k, dim3((unsigned)gridP8), dim3(640), SMEM_P8, p, st, stream, pdlUse);
          return;
        }
      }
      auto k = streamRows16_4x4K<LAST, decltype(rhTag)::value, false, decltype(spTag)::value, false, false, BT, 0, GATED>;
      static thread_local bool ready = false;
      setSmemOnce4(k, ready, SMEM);
      launchPdl4Split(k, dim3((unsigned)grid), dim3(640), SMEM, p, st, stream, pdlUse);
    }
  };
  auto goSp = [&](auto rhTag, auto apTag) {
    constexpr bool AP = decltype(apTag)::value;
    const bool bt = p.biasT && (!AP || useBs3);
    if constexpr (GATED) {        // (its writer lays the bias one way)
      if (st.on) go(rhTag, apTag, std::true_type{}, std::false_type{}); else go(rhTag, apTag, std::false_type{}, std::false_type{});
    } else if (st.on) {
      if (bt) go(rhTag, apTag, std::true_type{}, std::true_type{});
      else    go(rhTag, apTag, std::true_type{}, std::false_type{});
    } else {
      if (bt) go(rhTag, apTag, std::false_type{}, std::true_type{});
      else    go(rhTag, apTag, std::false_type{}, std::false_type{});
    }
  };
  if (useRh) { if (useApprox) goSp(std::true_type{}, std::true_type{}); else goSp(std::true_type{}, std::false_type{}); }
  else       { if (useApprox) goSp(std::false_type{}, std::true_type{}); else goSp(std::false_type{}, std::false_type{}); }
}

void launchStreamRows16_4x4TU(const Params& p, int sms, int last, bool rowHeads, int mode,
                              int peakShift, cudaStream_t stream, bool usePdl) {
  (void)mode; (void)peakShift;
  if (last <= 16)      p.gate8 ? run16_4x4<16, true>(p, sms, rowHeads, stream, usePdl) : run16_4x4<16, false>(p, sms, rowHeads, stream, usePdl);
  else if (last <= 32) p.gate8 ? run16_4x4<32, true>(p, sms, rowHeads, stream, usePdl) : run16_4x4<32, false>(p, sms, rowHeads, stream, usePdl);
  else if (last <= 48) p.gate8 ? run16_4x4<48, true>(p, sms, rowHeads, stream, usePdl) : run16_4x4<48, false>(p, sms, rowHeads, stream, usePdl);
  else                 p.gate8 ? run16_4x4<BK, true>(p, sms, rowHeads, stream, usePdl) : run16_4x4<BK, false>(p, sms, rowHeads, stream, usePdl);
}

template <int LAST>
static void run8_4x4(const Params& p, int sms, bool useRh, bool gatherE8, cudaStream_t stream, bool usePdl) {
  constexpr size_t SMEM = 206912, SMEM8T = 221264;
  static const bool fl192s = true;
  static const int flBal = 2;
  static const int flSplit8 = -1;
  static const int flKvFirst = -1;
  // GENIE: the packed 4x4 path's two-producer staging (use3w, through bal.kvFirst == 3). 50e568eb
  // added that form and 94e4207b kept it from 132 SMs up, both measured on OpenBind-0. Mol-1 does
  // not want it on an H100 SXM. One binary a constant apart, Bench7 on real bundles, A B B A,
  // warm mean of calls 2-3, --fp8 --approx, every cif byte-identical. Per length, mean of the
  // A B B A blocks (negative = this form off is faster), blocks negative out of blocks run:
  //   200 -0.34% 4/5 | 400 -0.04% 2/5 | 600 -0.54% 7/7 | 800 -0.21% 3/3 | 1000 -0.20% 4/4
  //   1200 +0.03% 1/4 | 1400 -0.20% 3/3   - 24 of 31 blocks negative, -0.21% over the seven.
  // Clear at 600-1000 and 1400, level at 400 and 1200. Other models were not measured here, so
  // if one of them still wants the two-producer form this wants a gate rather than this default.
  static const int fl8_3w = 0;
  const bool useApprox = p.approx && fl192s && p.outSc >= 16.f;
  const bool useV8t = useApprox && p.pv8t;
  const bool useV8tPack = useV8t && p.pv8tPack;
  if (gatherE8 && !useV8tPack) { fprintf(stderr, "flash90_4x4: gatherE8 requires V8T_M == 2\n"); exit(1); }
  const int grid = std::min(p.items, sms);
  const bool balOn = (flBal == 1) || (flBal == 2 && (!useApprox || p.n <= 448));
  BalSched bal = balOn ? computeBalSched(p.n, p.items, grid) : BalSched{};
  const int kvFirstVal = flKvFirst >= 0 ? flKvFirst : (useV8tPack ? 0 : 1);
  bal.kvFirst = (fl8_3w >= 2 || (fl8_3w == 1 && useApprox)) ? 3 : kvFirstVal;
  const bool doSplit8 = (flSplit8 >= 0) ? (flSplit8 != 0) : (useV8tPack || sms >= 132);
  SplitTail st = doSplit8 ? computeSplitTail(p.n, p.rows, p.heads, grid) : SplitTail{};
  static const int fl8_1f = 1;
  static const int fl8Qwg = -1;
  static const int fl8QwgMinN = 700;
  static const int fl8Pair8 = 1;
  static const int fl4x4Pdl = -1;
  const bool pdlUse = usePdl && (fl4x4Pdl >= 0 ? (fl4x4Pdl != 0) : (p.n < 385));
  const bool useQwg8 = fl8Qwg >= 0 ? (fl8Qwg != 0) : (p.n >= fl8QwgMinN || (useV8tPack && p.n >= 385 && p.n <= 448));
  const int qt1 = (p.n + BQ - 1) / BQ, rg4 = (p.rows + 3) / 4;
  const bool p8Rem2 = ((qt1 & 3) == 2) && qt1 >= 10;
  const bool p8Rem1 = (LF_FL_PAIR8_R1 != 0) && (LAST == 32) && ((qt1 & 3) == 1) && qt1 >= 9 && (useV8tPack || !useApprox);
  const bool usePair8Shape = (fl8Pair8 > 0) && !st.on && (p8Rem2 || p8Rem1) && rg4 >= 2 && ((rg4 & 1) == 0);
  const bool usePair8 = usePair8Shape && useV8tPack && (useQwg8 || p.gate8 || fl8Pair8 >= 2 || qt1 == 10 || p8Rem1);
  const bool usePair8_8d = usePair8Shape && !useApprox && (qt1 >= 14 || p8Rem1 || ((LF_FL_PAIR8_R1 != 0) && qt1 >= 10));
  const int perRowP8 = p8Rem1 ? (((qt1 - 5) >> 2) + 1) : ((qt1 - 2) >> 2);
  const int totalItemsP8 = (rg4 >> 1) * p.heads * (2 * perRowP8 + 1);
  const int gridP8 = (usePair8 || usePair8_8d) ? std::min(totalItemsP8, sms) : grid;
#if LF_FL8_4X4_OPT
  if (p8Rem1 && usePair8) {
    const int kvfSaved = bal.kvFirst;
    bal = computeBalSchedGS(totalItemsP8, gridP8, 2 * perRowP8 - 1, 2);
    bal.kvFirst = kvfSaved;
  }
#endif
  constexpr size_t SMEM8T_P8 = 227408, SMEM8D_P8 = 231552;
  if (p.gate8) {           // (gated models - 10, 12 and 14 heads: f16 V, e4m3 out through the gates)
    auto launch = [&](auto k, int g, size_t sm, bool& ready) {
      setSmemOnce4(k, ready, sm);
      launchPdl4Bal(k, dim3((unsigned)g), dim3(640), sm, p, bal, st, stream, pdlUse);
    };
    auto goG = [&](auto rhTag) {
      constexpr bool RH = decltype(rhTag)::value;
      static thread_local bool r0 = false, r1 = false, r2 = false, r3 = false, r4 = false, r6 = false, r7 = false, r8 = false;
      if (useV8tPack) {     // (the packed keys and e4m3 values: OpenBind-0's kernel body, its gates read as before)
        constexpr bool F1 = LF_FL8_4X4_OPT ? true : (LAST == 16 || LAST == 48);
        constexpr int P8_M = (LAST == 32) ? 2 : 1;
        if (usePair8)      launch(streamRows8_4x4K<LAST, RH, true, false, 2, F1, true, false, false, P8_M, true>, gridP8, SMEM8T_P8, r6);
        else if (st.on)    launch(streamRows8_4x4K<LAST, RH, true, true, 2, F1, true, false, false, 0, true>, grid, SMEM8T, r7);
        else               launch(streamRows8_4x4K<LAST, RH, true, false, 2, F1, true, false, false, 0, true>, grid, SMEM8T, r8);
        return;
      }
      if (useApprox) { if (st.on) launch(streamRows8_4x4K<LAST, RH, true, true, 0, false, false, false, false, 0, true>, grid, SMEM, r0);
                       else       launch(streamRows8_4x4K<LAST, RH, true, false, 0, false, false, false, false, 0, true>, grid, SMEM, r1); return; }
      if (usePair8_8d) {
        constexpr int P8_M = (LAST == 32) ? 2 : 1;
        launch(streamRows8_4x4K<LAST, RH, false, false, 0, false, (LAST == 64 || LAST == 32), false, false, P8_M, true>, gridP8, SMEM8D_P8, r2);
        return;
      }
      if constexpr (LAST == 48) {
        if (!st.on && p.n >= 577) { static thread_local bool r5 = false; launch(streamRows8_4x4K<LAST, RH, false, false, 0, false, true, false, false, 0, true>, grid, SMEM, r5); return; }
      }
      if (st.on) launch(streamRows8_4x4K<LAST, RH, false, true, 0, false, false, false, false, 0, true>, grid, SMEM, r3);
      else       launch(streamRows8_4x4K<LAST, RH, false, false, 0, false, false, false, false, 0, true>, grid, SMEM, r4);
    };
    if (useRh) goG(std::true_type{}); else goG(std::false_type{});
    return;
  }
  auto go = [&](auto rhTag, auto apTag, auto spTag, auto v8tTag) {
    constexpr int V8T_M = decltype(v8tTag)::value;
    constexpr size_t SM = (V8T_M > 0) ? SMEM8T : SMEM;
    constexpr bool CAN_1F = (V8T_M > 0) && (LAST == 16 || LAST == 48);
    constexpr bool CAN_1F_QWG = LF_FL8_4X4_OPT ? (V8T_M == 2) : CAN_1F;
    if constexpr (V8T_M == 2) {
      auto goBt = [&](auto btTag) {
        constexpr bool BT = decltype(btTag)::value;
        if constexpr (!decltype(spTag)::value) {
          if (usePair8) {
            constexpr int P8_M = (LAST == 32) ? 2 : 1;
            if (gatherE8) {
              if (!fl8_1f) { fprintf(stderr, "flash90_4x4: gatherE8 requires AF3_FL8_1F!=0\n"); exit(1); }
              auto k = streamRows8_4x4K<LAST, decltype(rhTag)::value, true, false, 2, CAN_1F_QWG, true, BT, true, P8_M>;
              static thread_local bool ready = false;
              setSmemOnce4(k, ready, SMEM8T_P8);
              launchPdl4Bal(k, dim3((unsigned)gridP8), dim3(640), SMEM8T_P8, p, bal, st, stream, pdlUse);
              return;
            }
            if (CAN_1F_QWG && fl8_1f) {
              auto k = streamRows8_4x4K<LAST, decltype(rhTag)::value, true, false, 2, CAN_1F_QWG, true, BT, false, P8_M>;
              static thread_local bool ready = false;
              setSmemOnce4(k, ready, SMEM8T_P8);
              launchPdl4Bal(k, dim3((unsigned)gridP8), dim3(640), SMEM8T_P8, p, bal, st, stream, pdlUse);
            } else {
              auto k = streamRows8_4x4K<LAST, decltype(rhTag)::value, true, false, 2, false, true, BT, false, P8_M>;
              static thread_local bool ready = false;
              setSmemOnce4(k, ready, SMEM8T_P8);
              launchPdl4Bal(k, dim3((unsigned)gridP8), dim3(640), SMEM8T_P8, p, bal, st, stream, pdlUse);
            }
            return;
          }
        }
        if (gatherE8) {
          if (!fl8_1f) { fprintf(stderr, "flash90_4x4: gatherE8 requires AF3_FL8_1F!=0\n"); exit(1); }
          if (useQwg8) {
            auto k = streamRows8_4x4K<LAST, decltype(rhTag)::value, true, decltype(spTag)::value, 2, CAN_1F_QWG, true, BT, true>;
            static thread_local bool ready = false;
            setSmemOnce4(k, ready, SM);
            launchPdl4Bal(k, dim3((unsigned)grid), dim3(640), SM, p, bal, st, stream, pdlUse);
          } else {
            auto k = streamRows8_4x4K<LAST, decltype(rhTag)::value, true, decltype(spTag)::value, 2, CAN_1F, false, BT, true>;
            static thread_local bool ready = false;
            setSmemOnce4(k, ready, SM);
            launchPdl4Bal(k, dim3((unsigned)grid), dim3(640), SM, p, bal, st, stream, pdlUse);
          }
          return;
        }
        if (useQwg8) {
          if (CAN_1F_QWG && fl8_1f) {
            auto k = streamRows8_4x4K<LAST, decltype(rhTag)::value, true, decltype(spTag)::value, 2, CAN_1F_QWG, true, BT>;
            static thread_local bool ready = false;
            setSmemOnce4(k, ready, SM);
            launchPdl4Bal(k, dim3((unsigned)grid), dim3(640), SM, p, bal, st, stream, pdlUse);
          } else {
            auto k = streamRows8_4x4K<LAST, decltype(rhTag)::value, true, decltype(spTag)::value, 2, false, true, BT>;
            static thread_local bool ready = false;
            setSmemOnce4(k, ready, SM);
            launchPdl4Bal(k, dim3((unsigned)grid), dim3(640), SM, p, bal, st, stream, pdlUse);
          }
          return;
        }
        if (CAN_1F && fl8_1f) {
          auto k = streamRows8_4x4K<LAST, decltype(rhTag)::value, true, decltype(spTag)::value, 2, CAN_1F, false, BT>;
          static thread_local bool ready = false;
          setSmemOnce4(k, ready, SM);
          launchPdl4Bal(k, dim3((unsigned)grid), dim3(640), SM, p, bal, st, stream, pdlUse);
        } else {
          auto k = streamRows8_4x4K<LAST, decltype(rhTag)::value, true, decltype(spTag)::value, 2, false, false, BT>;
          static thread_local bool ready = false;
          setSmemOnce4(k, ready, SM);
          launchPdl4Bal(k, dim3((unsigned)grid), dim3(640), SM, p, bal, st, stream, pdlUse);
        }
      };
      if (p.biasT) goBt(std::true_type{});
      else         goBt(std::false_type{});
      return;
    }
    if constexpr (V8T_M == 0 && !decltype(apTag)::value) {
      static const int fl8dQwg = 1;
      static const int fl8dQwgG2 = 1;
      auto goBt0 = [&](auto btTag) {
        constexpr bool BT = decltype(btTag)::value;
        if constexpr (!decltype(spTag)::value) {
          if (usePair8_8d) {
            if constexpr (LAST == 64 || LAST == 32) {
              if (fl8dQwg > 0) {
                constexpr int P8_M = (LAST == 32) ? 2 : 1;
                auto k = streamRows8_4x4K<LAST, decltype(rhTag)::value, false, false, 0, false, true, BT, false, P8_M>;
                static thread_local bool ready = false;
                setSmemOnce4(k, ready, SMEM8D_P8);
                launchPdl4Bal(k, dim3((unsigned)gridP8), dim3(640), SMEM8D_P8, p, bal, st, stream, pdlUse);
                return;
              }
            }
            auto k = streamRows8_4x4K<LAST, decltype(rhTag)::value, false, false, 0, false, false, BT, false, 1>;
            static thread_local bool ready = false;
            setSmemOnce4(k, ready, SMEM8D_P8);
            launchPdl4Bal(k, dim3((unsigned)gridP8), dim3(640), SMEM8D_P8, p, bal, st, stream, pdlUse);
            return;
          }
          if constexpr (LAST == 48 || LAST == 16) {
            if (fl8dQwgG2 > 0 && p.n >= (LAST == 48 ? 577 : 385)) {
              auto k = streamRows8_4x4K<LAST, decltype(rhTag)::value, false, false, 0, false, true, BT, false, 0>;
              static thread_local bool ready = false;
              setSmemOnce4(k, ready, SM);
              launchPdl4Bal(k, dim3((unsigned)grid), dim3(640), SM, p, bal, st, stream, pdlUse);
              return;
            }
          }
        }
        auto k = streamRows8_4x4K<LAST, decltype(rhTag)::value, false, decltype(spTag)::value, 0, false, false, BT>;
        static thread_local bool ready = false;
        setSmemOnce4(k, ready, SM);
        launchPdl4Bal(k, dim3((unsigned)grid), dim3(640), SM, p, bal, st, stream, pdlUse);
      };
      if (p.biasT) goBt0(std::true_type{});
      else         goBt0(std::false_type{});
      return;
    }
    if (CAN_1F && fl8_1f) {
      auto k = streamRows8_4x4K<LAST, decltype(rhTag)::value, decltype(apTag)::value, decltype(spTag)::value, V8T_M, CAN_1F, false>;
      static thread_local bool ready = false;
      setSmemOnce4(k, ready, SM);
      launchPdl4Bal(k, dim3((unsigned)grid), dim3(640), SM, p, bal, st, stream, pdlUse);
    } else {
      auto k = streamRows8_4x4K<LAST, decltype(rhTag)::value, decltype(apTag)::value, decltype(spTag)::value, V8T_M, false, false>;
      static thread_local bool ready = false;
      setSmemOnce4(k, ready, SM);
      launchPdl4Bal(k, dim3((unsigned)grid), dim3(640), SM, p, bal, st, stream, pdlUse);
    }
  };
  auto goSp = [&](auto rhTag, auto apTag, auto v8tTag) {
    if (st.on) go(rhTag, apTag, std::true_type{}, v8tTag);
    else       go(rhTag, apTag, std::false_type{}, v8tTag);
  };
  if (useRh) {
    if (useV8tPack)     goSp(std::true_type{},  std::true_type{},  std::integral_constant<int, 2>{});
    else if (useV8t)    goSp(std::true_type{},  std::true_type{},  std::integral_constant<int, 1>{});
    else if (useApprox) goSp(std::true_type{},  std::true_type{},  std::integral_constant<int, 0>{});
    else                goSp(std::true_type{},  std::false_type{}, std::integral_constant<int, 0>{});
  } else {
    if (useV8tPack)     goSp(std::false_type{}, std::true_type{},  std::integral_constant<int, 2>{});
    else if (useV8t)    goSp(std::false_type{}, std::true_type{},  std::integral_constant<int, 1>{});
    else if (useApprox) goSp(std::false_type{}, std::true_type{},  std::integral_constant<int, 0>{});
    else                goSp(std::false_type{}, std::false_type{}, std::integral_constant<int, 0>{});
  }
}

void launchStreamRows8_4x4TU(const Params& p, int sms, int last, bool rowHeads, int mode,
                             int peakShift, cudaStream_t stream, bool usePdl) {
  const bool gatherE8 = (mode == 10);
  (void)peakShift;
  if (last <= 16)      run8_4x4<16>(p, sms, rowHeads, gatherE8, stream, usePdl);
  else if (last <= 32) run8_4x4<32>(p, sms, rowHeads, gatherE8, stream, usePdl);
  else if (last <= 48) run8_4x4<48>(p, sms, rowHeads, gatherE8, stream, usePdl);
  else                 run8_4x4<BK>(p, sms, rowHeads, gatherE8, stream, usePdl);
}

}  // namespace fl90
