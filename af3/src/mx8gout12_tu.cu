// mx8gout12_tu.cu - GeForce/Workstation/Spark Blackwell (sm_120a / sm_121a) zero-scratch single-pass MXFP8
// contiguous wide gridOut (Wd in {256, 320, 384, 448, 512}, C >= 256 multiple of 64, P16 pair).
// Guarded strictly by #if LF_MXFP8_GOUT_SM12 and __CUDA_ARCH_FEAT_SM120_ALL / __CUDA_ARCH_FEAT_SM121_ALL
// so multi-arch builds (sm_75..sm_121a, LF_PAIR_FP16=0/1, -O2/--use_fast_math and -O1) compile with
// 0 warnings, 0 B stack frame, 0 B spills, and 0 -lcuda linkage.
#include "mx8gout12.h"
#if LF_MXFP8_GOUT_SM12
#include <cuda_bf16.h>
#include <cuda_fp16.h>
#include <cuda_fp8.h>
#include <cmath>
#include <cstdint>
#include <cstring>
#include "pair16.h"

namespace mx8go12 {

#if defined(__CUDA_ARCH_FEAT_SM120_ALL) || defined(__CUDA_ARCH_FEAT_SM121_ALL)
#define MX8GO12_DEV 1
static __global__ void __launch_bounds__(32) mx8go12ProbeK() {}
#else
#define MX8GO12_DEV 0
static __global__ void mx8go12ProbeK() {}
#endif

static_assert((W_STG & 511u) == 0, "SWIZZLE_64B 512B alignment law");
static_assert(smemBytes(512) <= 49152u, "2 CTAs/SM <= 48 KB SMEM budget on sm_120 / sm_121");

using TmaEncodeFn = CUresult (*)(
    CUtensorMap*, CUtensorMapDataType, cuuint32_t, void*,
    const cuuint64_t*, const cuuint64_t*, const cuuint32_t*, const cuuint32_t*,
    CUtensorMapInterleave, CUtensorMapSwizzle, CUtensorMapL2promotion, CUtensorMapFloatOOBfill);

static TmaEncodeFn resolveTmaEncoder() {
  static TmaEncodeFn fn = nullptr;
  static bool init = false;
  if (!init) {
    init = true;
    void* sym = nullptr;
#if CUDART_VERSION >= 12050
    cudaDriverEntryPointQueryResult st{};
    if (cudaGetDriverEntryPointByVersion("cuTensorMapEncodeTiled", &sym, 12000, cudaEnableDefault, &st) == cudaSuccess &&
        st == cudaDriverEntryPointSuccess && sym) {
      fn = reinterpret_cast<TmaEncodeFn>(sym);
    }
#elif CUDART_VERSION >= 12000
    cudaDriverEntryPointQueryResult st{};
    if (cudaGetDriverEntryPoint("cuTensorMapEncodeTiled", &sym, cudaEnableDefault, &st) == cudaSuccess &&
        st == cudaDriverEntryPointSuccess && sym) {
      fn = reinterpret_cast<TmaEncodeFn>(sym);
    }
#endif
  }
  return fn;
}

__device__ __forceinline__ uint32_t ue8m0Of(float amax) {
  uint32_t u;
  memcpy(&u, &amax, 4);
  const int code = (int)((u >> 23) & 0xFFu) - 8 + ((u & 0x7FFFFFu) > 0x600000u);
  return (uint32_t)(code < 1 ? 1 : code > 253 ? 253 : code);
}

__device__ __forceinline__ float ue8m0Inv(uint32_t code) {
  const uint32_t b = (254u - code) << 23;
  float f;
  memcpy(&f, &b, 4);
  return f;
}

// Bijection within each 32-element MXFP8 K block: maps MMA k_mma -> canonical k_canon
// matching 128-bit coalesced uint4 loads of 8 contiguous P16 elements per lane t in [0..3].
__device__ __forceinline__ int kperm32(int k_mma) {
  return (k_mma & ~31) + (((k_mma >> 2) & 3) << 3) + (((k_mma >> 4) & 1) << 2) + (k_mma & 3);
}

// Bijection within each 32-element N block: maps MMA n_mma -> canonical n_canon
// matching 128-bit coalesced uint4 read-modify-write epilogue of 8 contiguous P16 columns per lane t.
__device__ __forceinline__ int nperm32(int c) {
  const int b = c & ~31;
  const int p = c & 31;
  return b + (((p >> 1) & 3) << 3) + ((p >> 3) << 1) + (p & 1);
}

__device__ __forceinline__ bool packedP162NonFinite(uint32_t w) {
#if LF_PAIR_FP16
  constexpr uint32_t LO_EXP = 0x7C00u;
  constexpr uint32_t HI_EXP = 0x7C000000u;
#else
  constexpr uint32_t LO_EXP = 0x7F80u;
  constexpr uint32_t HI_EXP = 0x7F800000u;
#endif
  return ((w & LO_EXP) == LO_EXP) || ((w & HI_EXP) == HI_EXP);
}

#if MX8GO12_DEV
__device__ __forceinline__ uint32_t su(const void* p) { return (uint32_t)__cvta_generic_to_shared(p); }

__device__ __forceinline__ float2 unpackP162(uint32_t w) {
  return p2f(*reinterpret_cast<const P162*>(&w));
}

__device__ __forceinline__ uint32_t packP162(float a, float b) {
  const P162 v = f2p(a, b);
  uint32_t r;
  memcpy(&r, &v, 4);
  return r;
}

__device__ __forceinline__ uint32_t e4x4(float a, float b, float c, float d) {
  const uint32_t lo = __nv_cvt_float2_to_fp8x2(make_float2(a, b), __NV_SATFINITE, __NV_E4M3);
  const uint32_t hi = __nv_cvt_float2_to_fp8x2(make_float2(c, d), __NV_SATFINITE, __NV_E4M3);
  return lo | (hi << 16);
}

__device__ __forceinline__ void ldsm4(uint32_t* r, uint32_t a) {
  asm volatile("ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0,%1,%2,%3}, [%4];\n"
               : "=r"(r[0]), "=r"(r[1]), "=r"(r[2]), "=r"(r[3]) : "r"(a) : "memory");
}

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
  asm volatile("{\n .reg .pred P1;\n L_mb_%=:\n mbarrier.try_wait.parity.shared::cta.b64 P1, [%0], %1;\n @P1 bra D_mb_%=;\n bra L_mb_%=;\n D_mb_%=:\n }\n"
               :: "r"(b), "r"(par) : "memory");
}
__device__ __forceinline__ void tma2(uint32_t dst, const CUtensorMap* m, uint32_t bar, int c0, int c1) {
  asm volatile("cp.async.bulk.tensor.2d.shared::cta.global.mbarrier::complete_tx::bytes [%0], [%1, {%3, %4}], [%2];\n"
               :: "r"(dst), "l"(m), "r"(bar), "r"(c0), "r"(c1) : "memory");
}
__device__ __forceinline__ void fence_async_smem() { asm volatile("fence.proxy.async.shared::cta;\n" ::: "memory"); }

template <int BID>
__device__ __forceinline__ void mx8(float* c, const uint32_t* a, uint32_t b0, uint32_t b1, uint32_t sfa, uint32_t sfb) {
  asm("mma.sync.aligned.m16n8k32.row.col.kind::mxf8f6f4.block_scale.scale_vec::1X.f32.e4m3.e4m3.f32.ue8m0 "
      "{%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3}, %10, {%11,0}, %12, {%11,0};\n"
      : "+f"(c[0]), "+f"(c[1]), "+f"(c[2]), "+f"(c[3])
      : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "r"(b0), "r"(b1), "r"(sfa), "n"(BID), "r"(sfb));
}
#endif

// One-time direct-FP32 weight packer (avoids FP16 double-rounding; checks !isfinite before fmaxf + 0x7Fu/0xFFu poison).
static __global__ void __launch_bounds__(256)
packWoutF32K(const float* W, uint8_t* W8, uint16_t* sfW16, int K, int N, unsigned* ovf) {
#if MX8GO12_DEV
  const int k64 = K >> 6;
  const int total = N * k64;
  const int idx = (int)(blockIdx.x * blockDim.x + threadIdx.x);
  if (idx >= total) return;
  const int kb = idx % k64;
  const int n_mma = idx / k64;
  const int n_canon = nperm32(n_mma);
  const int nb = n_mma >> 6;
  const int nt = (n_mma >> 3) & 7;
  const int g  = n_mma & 7;

  uint32_t s16 = 0u;
  for (int kk = 0; kk < 2; ++kk) {
    const int k0 = kb * 64 + kk * 32;
    bool nf = false;
#pragma unroll 1
    for (int i = 0; i < 32; ++i)
      nf |= !isfinite(W[(size_t)kperm32(k0 + i) * (size_t)N + (size_t)n_canon]);
    if (nf && ovf) atomicExch(ovf, 1u);
    float am = 0.f;
#pragma unroll 1
    for (int i = 0; i < 32; ++i)
      am = fmaxf(am, fabsf(W[(size_t)kperm32(k0 + i) * (size_t)N + (size_t)n_canon]));
    const uint32_t code = nf ? 0xFFu : ue8m0Of(am);
    const float inv = ue8m0Inv(nf ? 127u : code);
#pragma unroll 1
    for (int i = 0; i < 32; ++i) {
      const float v = W[(size_t)kperm32(k0 + i) * (size_t)N + (size_t)n_canon];
      W8[(size_t)n_mma * (size_t)K + (size_t)(k0 + i)] = !isfinite(v)
          ? (uint8_t)0x7Fu
          : (uint8_t)__nv_cvt_float_to_fp8(v * inv, __NV_SATFINITE, __NV_E4M3);
    }
    s16 |= (code << (8 * kk));
  }
  sfW16[((size_t)(nb * k64 + kb) * 8u + (size_t)g) * 8u + (size_t)nt] = (uint16_t)s16;
#else
  (void)W; (void)W8; (void)sfW16; (void)K; (void)N; (void)ovf;
#endif
}

// Single-pass zero-scratch TMA MXFP8 contiguous gridOut (NW=4, R=64, MINB=2 -> <= 47.7 KB SMEM, 0 B stack/spills!).
// NOTE: No __restrict__ on pointer arguments for alias safety.
template <int K>
static __global__ void __launch_bounds__(NW * 32, MINB)
mx8GridOut1PK(const __grid_constant__ CUtensorMap tmW, const uint4* sfW,
              const P16* g16, P16* pairDst, size_t prs, int C, unsigned* ovf) {
#if MX8GO12_DEV
  static_assert(K == 256 || K == 320 || K == 384 || K == 448 || K == 512, "wide K");
  constexpr int K32 = K / 32;
  constexpr int KB = K / 64;
  constexpr size_t OFF_BAR = (size_t)NST * W_STG;
  constexpr size_t OFF_XA  = OFF_BAR + 64u;
  constexpr size_t OFF_SFA = OFF_XA + (size_t)R_TILE * (size_t)K;

  extern __shared__ __align__(1024) uint8_t smraw[];
  const uint32_t s0 = su(smraw);
  const uint32_t pad = (512u - (s0 & 511u)) & 511u;
  const uint32_t sbase = s0 + pad;
  const uint32_t bars = sbase + (uint32_t)OFF_BAR;
  uint4* xaSm = reinterpret_cast<uint4*>(smraw + pad + OFF_XA);
  uint16_t* sfaSm = reinterpret_cast<uint16_t*>(smraw + pad + OFF_SFA);

  const int tid = (int)threadIdx.x;
  const int warp = tid >> 5;
  const int lane = tid & 31;
  const int g = lane >> 2;
  const int t = lane & 3;
  const int nBlocks = C >> 6;
  const int totalTiles = nBlocks * KB;

  if (tid == 0) {
#pragma unroll
    for (int s = 0; s < NST; ++s) {
      mb_init(bars + 8u * (uint32_t)s, 1);
      mb_init(bars + 8u * (uint32_t)(NST + s), NW);
    }
    asm volatile("fence.mbarrier_init.release.cluster;\n" ::: "memory");
  }
  __syncthreads();

  auto issueTile = [&](int nb, int kb, int s) {
    const uint32_t d = sbase + (uint32_t)(s * W_STG);
    const uint32_t fb = bars + (uint32_t)(8 * s);
    mb_expect(fb, (uint32_t)W_STG);
    tma2(d, &tmW, fb, kb * 64, nb * 64);
  };
  if (tid == 0) {
#pragma unroll
    for (int s = 0; s < NST; ++s) {
      if (s < totalTiles) {
        const int nb0 = s / KB;
        const int kb0 = s - nb0 * KB;
        issueTile(nb0, kb0, s);
      }
    }
  }

  // ---- Phase 1: Coalesced 128-bit g16 loads -> on-the-fly MXFP8 quant into SMEM (0 B stack, overlaps TMA!) ----
  const size_t row0 = (size_t)blockIdx.x * (size_t)R_TILE;
  const size_t rowA = row0 + (size_t)warp * 16u + (size_t)g;
  const size_t rowB = rowA + 8u;
  const bool liveA = (rowA < prs);
  const bool liveB = (rowB < prs);

  const P16* gA = g16 + (liveA ? rowA * (size_t)K : 0) + t * 8;
  const P16* gB = g16 + (liveB ? rowB * (size_t)K : 0) + t * 8;

  bool badIn = false;
#pragma unroll 1
  for (int kb = 0; kb < KB; ++kb) {
    uint32_t sfWord = 0u;
#pragma unroll
    for (int kk = 0; kk < 2; ++kk) {
      const int k32 = kb * 2 + kk;
      const uint4 va = liveA ? *reinterpret_cast<const uint4*>(gA + k32 * 32) : make_uint4(0u, 0u, 0u, 0u);
      const uint4 vb = liveB ? *reinterpret_cast<const uint4*>(gB + k32 * 32) : make_uint4(0u, 0u, 0u, 0u);
      const uint32_t ra[4] = {va.x, va.y, va.z, va.w};
      const uint32_t rb[4] = {vb.x, vb.y, vb.z, vb.w};
      float yA[8], yB[8];
      bool nfA = false, nfB = false;
#pragma unroll
      for (int j = 0; j < 4; ++j) {
        const float2 fa = unpackP162(ra[j]);
        const float2 fb = unpackP162(rb[j]);
        yA[2 * j] = fa.x; yA[2 * j + 1] = fa.y;
        yB[2 * j] = fb.x; yB[2 * j + 1] = fb.y;
        nfA |= !(isfinite(fa.x) && isfinite(fa.y));
        nfB |= !(isfinite(fb.x) && isfinite(fb.y));
      }
      // Record elementwise !isfinite strictly BEFORE fmaxf reduction (FMNMX drops NaN).
      badIn |= (liveA && nfA) || (liveB && nfB);
      float mA = 0.f, mB = 0.f;
      if (liveA) {
#pragma unroll
        for (int i = 0; i < 8; ++i) mA = fmaxf(mA, fabsf(yA[i]));
      }
      if (liveB) {
#pragma unroll
        for (int i = 0; i < 8; ++i) mB = fmaxf(mB, fabsf(yB[i]));
      }
      mA = fmaxf(mA, __shfl_xor_sync(~0u, mA, 1));
      mA = fmaxf(mA, __shfl_xor_sync(~0u, mA, 2));
      mB = fmaxf(mB, __shfl_xor_sync(~0u, mB, 1));
      mB = fmaxf(mB, __shfl_xor_sync(~0u, mB, 2));
      const uint32_t cA = liveA ? ue8m0Of(mA) : 127u;
      const uint32_t cB = liveB ? ue8m0Of(mB) : 127u;
      const float iA = ue8m0Inv(cA), iB = ue8m0Inv(cB);
      const uint32_t q0 = liveA ? e4x4(yA[0] * iA, yA[1] * iA, yA[2] * iA, yA[3] * iA) : 0u;
      const uint32_t q1 = liveB ? e4x4(yB[0] * iB, yB[1] * iB, yB[2] * iB, yB[3] * iB) : 0u;
      const uint32_t q2 = liveA ? e4x4(yA[4] * iA, yA[5] * iA, yA[6] * iA, yA[7] * iA) : 0u;
      const uint32_t q3 = liveB ? e4x4(yB[4] * iB, yB[5] * iB, yB[6] * iB, yB[7] * iB) : 0u;
      xaSm[(warp * K32 + k32) * 32 + lane] = make_uint4(q0, q1, q2, q3);
      const uint32_t sCode = (lane & 1) ? cB : cA;
      sfWord |= (sCode << (8 * kk));
    }
    sfaSm[(warp * KB + kb) * 32 + lane] = (uint16_t)sfWord;
  }
  if (__any_sync(~0u, badIn) && lane == 0 && ovf) atomicExch(ovf, 1u);

  P16* prA = liveA ? (pairDst + rowA * (size_t)C + t * 8) : nullptr;
  P16* prB = liveB ? (pairDst + rowB * (size_t)C + t * 8) : nullptr;

  auto offB = [&](int rowBase, int kk) -> uint32_t {
    const int row = rowBase + (lane >> 4) * 8 + (lane & 7);
    const int ch = kk * 2 + ((lane >> 3) & 1);
    return (uint32_t)(row * 64 + ((ch ^ ((row >> 1) & 3)) << 4));
  };

  // ---- Phase 2: Explicit ring stage/parity counters (no % or div -> 0 -O1 spills) ----
  int st = 0, par = 0;
  int pst = 0, ppar = 0;
  int issNb = NST / KB, issKb = NST % KB;
  int issued = NST;
  int step = 0;
  bool badOut = false;

  for (int nb = 0; nb < nBlocks; ++nb) {
    float acc[8][4];
#pragma unroll
    for (int nt = 0; nt < 8; ++nt) acc[nt][0] = acc[nt][1] = acc[nt][2] = acc[nt][3] = 0.f;

#pragma unroll
    for (int kb = 0; kb < KB; ++kb) {
      if (tid == 0 && step >= 1 && issued < totalTiles) {
        mb_wait(bars + 8u * (uint32_t)(NST + pst), (uint32_t)ppar);
        issueTile(issNb, issKb, pst);
        ++issued;
        if (++issKb == KB) { issKb = 0; ++issNb; }
        if (++pst == NST) { pst = 0; ppar ^= 1; }
      }
      __syncwarp();
      mb_wait(bars + 8u * (uint32_t)st, (uint32_t)par);
      const uint32_t wT = sbase + (uint32_t)(st * W_STG);
      const uint4 sw = __ldg(sfW + (nb * KB + kb) * 8 + g);
      const uint32_t sb[8] = {
        sw.x, sw.x >> 16, sw.y, sw.y >> 16,
        sw.z, sw.z >> 16, sw.w, sw.w >> 16
      };
      const uint32_t sA = (uint32_t)sfaSm[(warp * KB + kb) * 32 + lane];
      const uint4 v0 = xaSm[(warp * K32 + kb * 2 + 0) * 32 + lane];
      const uint4 v1 = xaSm[(warp * K32 + kb * 2 + 1) * 32 + lane];
      const uint32_t a0[4] = {v0.x, v0.y, v0.z, v0.w};
      const uint32_t a1[4] = {v1.x, v1.y, v1.z, v1.w};
#pragma unroll
      for (int p = 0; p < 4; ++p) {
        uint32_t b0[4], b1[4];
        ldsm4(b0, wT + offB(p * 16, 0));
        ldsm4(b1, wT + offB(p * 16, 1));
        mx8<0>(acc[2 * p],     a0, b0[0], b0[1], sA, sb[2 * p]);
        mx8<0>(acc[2 * p + 1], a0, b0[2], b0[3], sA, sb[2 * p + 1]);
        mx8<1>(acc[2 * p],     a1, b1[0], b1[1], sA, sb[2 * p]);
        mx8<1>(acc[2 * p + 1], a1, b1[2], b1[3], sA, sb[2 * p + 1]);
      }
      fence_async_smem();
      __syncwarp();
      if (lane == 0) mb_arrive(bars + 8u * (uint32_t)(NST + st));
      if (++st == NST) { st = 0; par ^= 1; }
      ++step;
    }

    uint4 pwA0, pwA1, pwB0, pwB1;
    if (liveA) {
      pwA0 = *reinterpret_cast<const uint4*>(prA + nb * 64 + 0);
      pwA1 = *reinterpret_cast<const uint4*>(prA + nb * 64 + 32);
    }
    if (liveB) {
      pwB0 = *reinterpret_cast<const uint4*>(prB + nb * 64 + 0);
      pwB1 = *reinterpret_cast<const uint4*>(prB + nb * 64 + 32);
    }
    auto epil8 = [&](P16* dst8, uint4 pw, int qBase, int sub) {
      const uint32_t ps[4] = {pw.x, pw.y, pw.z, pw.w};
      uint32_t o[4];
#pragma unroll
      for (int k = 0; k < 4; ++k) {
        const float2 v = unpackP162(ps[k]);
        o[k] = packP162(v.x + acc[qBase + k][sub], v.y + acc[qBase + k][sub + 1]);
        badOut |= packedP162NonFinite(o[k]);
      }
      *reinterpret_cast<uint4*>(dst8) = make_uint4(o[0], o[1], o[2], o[3]);
    };
    if (liveA) {
      epil8(prA + nb * 64 + 0,  pwA0, 0, 0);
      epil8(prA + nb * 64 + 32, pwA1, 4, 0);
    }
    if (liveB) {
      epil8(prB + nb * 64 + 0,  pwB0, 0, 2);
      epil8(prB + nb * 64 + 32, pwB1, 4, 2);
    }
  }
  if (__any_sync(~0u, badOut) && lane == 0 && ovf) atomicExch(ovf, 1u);
#else
  (void)tmW; (void)sfW; (void)g16; (void)pairDst; (void)prs; (void)C; (void)ovf;
#endif
}

template <int K>
static bool prepKernel() {
  cudaFuncAttributes a{};
  auto k = mx8GridOut1PK<K>;
  if (cudaFuncGetAttributes(&a, k) != cudaSuccess) {
    (void)cudaGetLastError();
    return false;
  }
  if (cudaFuncSetAttribute(k, cudaFuncAttributeMaxDynamicSharedMemorySize, (int)smemBytes(K)) != cudaSuccess) {
    (void)cudaGetLastError();
    return false;
  }
  return true;
}

bool ready() {
  cudaFuncAttributes p{};
  if (cudaFuncGetAttributes(&p, mx8go12ProbeK) != cudaSuccess || p.maxThreadsPerBlock != 32) {
    (void)cudaGetLastError();
    return false;
  }
  if (!resolveTmaEncoder()) return false;
  return prepKernel<256>() && prepKernel<320>() && prepKernel<384>() &&
         prepKernel<448>() && prepKernel<512>();
}

bool encodeWeightMap(CUtensorMap* out, uint8_t* w8, int K, int N) {
  auto fn = resolveTmaEncoder();
  if (!fn || !out || !w8 || (K % 64) != 0 || (N % 64) != 0) return false;
  const cuuint64_t gdim[2] = {(cuuint64_t)K, (cuuint64_t)N};
  const cuuint64_t gstr[1] = {(cuuint64_t)K};
  const cuuint32_t bdim[2] = {64u, 64u};
  const cuuint32_t estr[2] = {1u, 1u};
  return fn(out, CU_TENSOR_MAP_DATA_TYPE_UINT8, 2, w8, gdim, gstr, bdim, estr,
            CU_TENSOR_MAP_INTERLEAVE_NONE, CU_TENSOR_MAP_SWIZZLE_64B,
            CU_TENSOR_MAP_L2_PROMOTION_L2_128B, CU_TENSOR_MAP_FLOAT_OOB_FILL_NONE) == CUDA_SUCCESS;
}

void packWeightsF32(const float* W, uint8_t* w8, uint16_t* sfW16, int K, int N, unsigned* ovf, cudaStream_t stream) {
  const int total = N * (K >> 6);
  const unsigned grid = (unsigned)((total + 255) / 256);
  packWoutF32K<<<grid, 256, 0, stream>>>(W, w8, sfW16, K, N, ovf);
}

bool launchContig(int K, const CUtensorMap* tmW, const uint4* sfW,
                  const void* g16, void* pairDst, size_t prs, int C, unsigned* ovf, cudaStream_t stream) {
  if (!tmW || !sfW || !g16 || !pairDst || prs == 0 || (C % 64) != 0) return false;
  const unsigned grid = (unsigned)((prs + (size_t)R_TILE - 1u) / (size_t)R_TILE);
  const size_t sm = smemBytes(K);
  const P16* gPtr = reinterpret_cast<const P16*>(g16);
  P16* pPtr = reinterpret_cast<P16*>(pairDst);
  switch (K) {
    case 256: mx8GridOut1PK<256><<<grid, NW * 32, sm, stream>>>(*tmW, sfW, gPtr, pPtr, prs, C, ovf); return true;
    case 320: mx8GridOut1PK<320><<<grid, NW * 32, sm, stream>>>(*tmW, sfW, gPtr, pPtr, prs, C, ovf); return true;
    case 384: mx8GridOut1PK<384><<<grid, NW * 32, sm, stream>>>(*tmW, sfW, gPtr, pPtr, prs, C, ovf); return true;
    case 448: mx8GridOut1PK<448><<<grid, NW * 32, sm, stream>>>(*tmW, sfW, gPtr, pPtr, prs, C, ovf); return true;
    case 512: mx8GridOut1PK<512><<<grid, NW * 32, sm, stream>>>(*tmW, sfW, gPtr, pPtr, prs, C, ovf); return true;
    default:  return false;
  }
}

}  // namespace mx8go12
#endif
