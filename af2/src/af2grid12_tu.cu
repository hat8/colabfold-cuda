// af2grid12_tu.cu - Separate TU for Blackwell (sm_120 / sm_121) AlphaFold 2 pair-attention go12+q8+vt8 kernels.
//   - Native on sm_120/sm_120a/sm_121/sm_121a; empty stub on sm_75..sm_100a.
//   - Zero pointer aliasing qualifiers (__restrict__), zero libcuda linkage, 0 B spills on -O1 & -O2 --use_fast_math.
//   - Airtight overflow-safe FP32 LayerNorm (warp-uniform cold 0x1p-72f recovery, zero hot-loop branches, NaN-preserving).
#include "af2grid12.h"
#if LF_AF2_GRID12
#include <cuda_bf16.h>
#include <cmath>
#include <cstdint>

namespace af2grid12 {

#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ == 1200 || __CUDA_ARCH__ == 1210)
#define AF2GRID12_DEV 1
static __global__ void __launch_bounds__(32) af2Grid12ProbeK() {}
#else
#define AF2GRID12_DEV 0
static __global__ void af2Grid12ProbeK() {}
#endif

using B16  = __nv_bfloat16;
using B162 = __nv_bfloat162;
using F8   = __nv_fp8_e4m3;

struct RelaxedCaptureGuard {
  cudaStreamCaptureMode mode = cudaStreamCaptureModeRelaxed;
  bool active = false;
  RelaxedCaptureGuard() {
    if (cudaThreadExchangeStreamCaptureMode(&mode) == cudaSuccess) active = true;
    else (void)cudaGetLastError();
  }
  ~RelaxedCaptureGuard() {
    if (active) {
      if (cudaThreadExchangeStreamCaptureMode(&mode) != cudaSuccess) (void)cudaGetLastError();
    }
  }
};

#if AF2GRID12_DEV
constexpr float XN_SCALE = 16.f;
constexpr float LOG2E_F  = 1.4426950408889634f;

__device__ __forceinline__ uint32_t su(const void* p) { return (uint32_t)__cvta_generic_to_shared(p); }
__device__ __forceinline__ void cp16(void* dst, const void* src, bool ok) {
  asm volatile("cp.async.cg.shared.global [%0], [%1], 16, %2;\n"
               :: "r"(su(dst)), "l"(src), "r"(ok ? 16 : 0) : "memory");
}
__device__ __forceinline__ void cpCommit() { asm volatile("cp.async.commit_group;\n" ::: "memory"); }
template <int N> __device__ __forceinline__ void cpWait() {
  asm volatile("cp.async.wait_group %0;\n" :: "n"(N) : "memory");
}
__device__ __forceinline__ void ldsm4(uint32_t* r, const void* p) {
  asm volatile("ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0,%1,%2,%3}, [%4];\n"
               : "=r"(r[0]), "=r"(r[1]), "=r"(r[2]), "=r"(r[3]) : "r"(su(p)) : "memory");
}
__device__ __forceinline__ void ldsm4t(uint32_t* r, const void* p) {
  asm volatile("ldmatrix.sync.aligned.m8n8.x4.trans.shared.b16 {%0,%1,%2,%3}, [%4];\n"
               : "=r"(r[0]), "=r"(r[1]), "=r"(r[2]), "=r"(r[3]) : "r"(su(p)) : "memory");
}
__device__ __forceinline__ void mma8f(float* c, const uint32_t* a, uint32_t b0, uint32_t b1) {
  asm volatile("mma.sync.aligned.m16n8k32.row.col.f32.e4m3.e4m3.f32 {%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};\n"
               : "+f"(c[0]), "+f"(c[1]), "+f"(c[2]), "+f"(c[3])
               : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "r"(b0), "r"(b1));
}
__device__ __forceinline__ void mma16816(float* d, const uint32_t* a, uint32_t b0, uint32_t b1) {
  asm volatile("mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32 {%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};\n"
               : "+f"(d[0]), "+f"(d[1]), "+f"(d[2]), "+f"(d[3])
               : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "r"(b0), "r"(b1));
}
__device__ __forceinline__ int swx8(int r, int c) {
  return r * 128 + ((((c >> 4) ^ r) & 7) << 4) + (c & 15);
}
__device__ __forceinline__ void ldA8(uint32_t* xa, const unsigned char* Xs, int r0, int ks, int lane) {
  ldsm4(xa, Xs + swx8(r0 + (lane & 15), ks * 32 + (lane >> 4) * 16));
}
__device__ __forceinline__ void ldB8(uint32_t* fb, const unsigned char* Ws, int n0, int ks, int lane) {
  const int n = n0 + (lane & 7) + ((lane >> 4) << 3);
  ldsm4(fb, Ws + swx8(n, ks * 32 + ((lane >> 3) & 1) * 16));
}
__device__ __forceinline__ uint32_t packH2(float a, float b) {
  const half2 h = __floats2half2_rn(a, b);
  return *reinterpret_cast<const uint32_t*>(&h);
}
__device__ __forceinline__ uint32_t packB2(float a, float b) {
  const B162 h = __floats2bfloat162_rn(a, b);
  return *reinterpret_cast<const uint32_t*>(&h);
}

// Exact 4-lane-per-row C=128 BF16 -> E4M3 LayerNorm (0-ULP identical to ln8Rows8 on normal inputs)
// with warp-uniform cold 0x1p-72f overflow guard (handles +-3.38e38, const 2^-120, +-2^65, NaN rows, 0 hot branches).
template <class RowPtrFn>
__device__ __forceinline__ void ln8Safe16(RowPtrFn rowPtr, const float* sSc, const float* sOf,
                                          unsigned char* X8, int lane) {
  const int b = lane >> 2, t = (lane & 3) * 4;
  auto tree = [](float4* s) {
    float u[4] = { s[0].x + s[1].x, s[0].y + s[1].y, s[0].z + s[1].z, s[0].w + s[1].w };
#pragma unroll
    for (int o = 2; o; o >>= 1)
#pragma unroll
      for (int j = 0; j < 4; ++j) u[j] += __shfl_xor_sync(~0u, u[j], o);
    return (u[0] + u[2]) + (u[1] + u[3]);
  };
  for (int base = 0; base < 16; base += 8) {
    const int r = base + b;
    const B16* xp = rowPtr(r);
    float4 v[8];
    bool nfIn = false;
#pragma unroll
    for (int i = 0; i < 8; ++i) {
      const int c = t + (i & 1) * 16 + (i >> 1) * 32;
      const uint2 w = xp ? *reinterpret_cast<const uint2*>(xp + c) : make_uint2(0u, 0u);
      const float2 lo = __bfloat1622float2(*reinterpret_cast<const B162*>(&w.x));
      const float2 hi = __bfloat1622float2(*reinterpret_cast<const B162*>(&w.y));
      v[i] = make_float4(lo.x, lo.y, hi.x, hi.y);
      nfIn |= !(isfinite(lo.x) && isfinite(lo.y) && isfinite(hi.x) && isfinite(hi.y));
    }
    float4 s[2] = { v[0], v[1] };
#pragma unroll
    for (int i = 2; i < 8; ++i) {
      float4& a = s[i & 1];
      a.x += v[i].x; a.y += v[i].y; a.z += v[i].z; a.w += v[i].w;
    }
    float mean = tree(s) * (1.f / 128.f);
    float4 q[2] = {};
#pragma unroll
    for (int i = 0; i < 8; ++i) {
      float4& a = q[i & 1];
      const float d0 = v[i].x - mean, d1 = v[i].y - mean, d2 = v[i].z - mean, d3 = v[i].w - mean;
      a.x += d0 * d0; a.y += d1 * d1; a.z += d2 * d2; a.w += d3 * d3;
    }
    float var = tree(q) * (1.f / 128.f);
    float inv = rsqrtf(var + 1e-5f);
    // Warp-uniform cold overflow guard (Law 4.5: all 32 lanes participate in shuffles!)
    bool rowNf = nfIn;
    rowNf |= (__shfl_xor_sync(~0u, (int)rowNf, 2) != 0);
    rowNf |= (__shfl_xor_sync(~0u, (int)rowNf, 1) != 0);
    const bool needCold = (!rowNf) && (!isfinite(mean) || !isfinite(var));
    if (__builtin_expect(__any_sync(~0u, needCold) != 0, 0)) {
      constexpr float S = 0x1p-72f;
      float4 ss[2] = {};
#pragma unroll
      for (int i = 0; i < 8; ++i) {
        float4& a = ss[i & 1];
        a.x += v[i].x * S; a.y += v[i].y * S; a.z += v[i].z * S; a.w += v[i].w * S;
      }
      const float mS = tree(ss) * (1.f / 128.f);
      float4 qs[2] = {};
#pragma unroll
      for (int i = 0; i < 8; ++i) {
        float4& a = qs[i & 1];
        const float d0 = v[i].x * S - mS, d1 = v[i].y * S - mS, d2 = v[i].z * S - mS, d3 = v[i].w * S - mS;
        a.x += d0 * d0; a.y += d1 * d1; a.z += d2 * d2; a.w += d3 * d3;
      }
      const float vS = tree(qs) * (1.f / 128.f);
      if (needCold) {
        mean = mS * 0x1p+72f;
        inv = (vS == 0.f) ? rsqrtf(1e-5f) : (rsqrtf(vS) * S);
      }
    }
#pragma unroll
    for (int i = 0; i < 8; ++i) {
      const int c = t + (i & 1) * 16 + (i >> 1) * 32;
      const float4 sc = *reinterpret_cast<const float4*>(sSc + c);
      const float4 of = *reinterpret_cast<const float4*>(sOf + c);
      const float y0 = ((v[i].x - mean) * inv * sc.x + of.x) * XN_SCALE;
      const float y1 = ((v[i].y - mean) * inv * sc.y + of.y) * XN_SCALE;
      const float y2 = ((v[i].z - mean) * inv * sc.z + of.z) * XN_SCALE;
      const float y3 = ((v[i].w - mean) * inv * sc.w + of.w) * XN_SCALE;
      const uint32_t lo = __nv_cvt_float2_to_fp8x2(make_float2(y0, y1), __NV_SATFINITE, __NV_E4M3);
      const uint32_t hi = __nv_cvt_float2_to_fp8x2(make_float2(y2, y3), __NV_SATFINITE, __NV_E4M3);
      *reinterpret_cast<uint32_t*>(X8 + swx8(r, c)) = (lo & 0xFFFFu) | (hi << 16);
    }
  }
}
#endif

// ---- Kernel 1: 2-CTA/SM (32 KB SMEM) F8_KV / Q8 + NOGATE + coalesced uint4 vt8 + inline bias ----
template <bool F8_KV, bool Q8>
static __global__ void __launch_bounds__(256, 2)
af2Grid12InK(const B16* pair, const float* lnScale, const float* lnOffset,
             const F8* W8, float alpha, half* out, int n, int row0, int nRows, bool tr,
             const F8* Wb8, float alphaB, half* bias, int heads, int stride, bool swap,
             uint8_t* kv8, uint8_t* vt8, float q8s) {
#if AF2GRID12_DEV
  constexpr int C = 128, NQ = 512, WQ = 128, NC = 64, KS = 4, WARPS = 8, NTH = 256;
  constexpr size_t STAGE = (size_t)NC * C; // 8192 B
  extern __shared__ __align__(16) unsigned char smem[];
  // [0..8192): W stage 0; [8192..16384): W stage 1; [16384..32768): 8 warps x 2048 B Xw
  // LN scale/offset loaded via __ldg (broadcast L1/constant cache, 0 extra SMEM)
  unsigned char* Wst = smem;
  const int warp = (int)threadIdx.x >> 5, lane = (int)threadIdx.x & 31, g = lane >> 2, tig = lane & 3;
  unsigned char* Xw = smem + 2 * STAGE + (size_t)warp * 2048;

  const unsigned per = ((unsigned)n + 15u) >> 4;
  const unsigned totalTiles = per * (unsigned)nRows;
  const unsigned nk = ((unsigned)n + 63u) & ~63u;
  const size_t totalRows = (size_t)nRows * (size_t)n;

  const unsigned tile = blockIdx.x * (unsigned)WARPS + (unsigned)warp;
  const bool live = tile < totalTiles;
  const unsigned gr = live ? (tile / per) : 0u;           // local grid row in [0, nRows)
  const unsigned G  = (unsigned)row0 + gr;                // global grid row in [0, n)
  const unsigned p0 = live ? ((tile - gr * per) << 4) : 0u;
  const int len = !live ? 0 : ((p0 + 16u <= (unsigned)n) ? 16 : (n - (int)p0));
  const size_t rowBase = (size_t)gr * (size_t)n + p0;

  constexpr int ITER = (NC * (C / 16)) / NTH;
  auto issueW = [&](int j, int st) {
    unsigned char* dst = Wst + (size_t)st * STAGE;
    if (j == 6) {
      for (int t = (int)threadIdx.x; t < 16 * (C / 16); t += NTH) {
        const int nn = t >> 3, c = (t & 7) << 4;
        cp16(dst + swx8(nn, c), Wb8 + (size_t)nn * C + c, true);
      }
    } else {
#pragma unroll
      for (int it = 0; it < ITER; ++it) {
        const int t = it * NTH + (int)threadIdx.x, nn = t >> 3, c = (t & 7) << 4;
        cp16(dst + swx8(nn, c), W8 + ((size_t)j * NC + nn) * C + c, true);
      }
    }
    cpCommit();
  };

  issueW(0, 0);

  // Exact overflow-safe 4-lane-per-row LN -> Xw (2 KB per warp)
  ln8Safe16([&](int r) -> const B16* {
      if (r >= len) return nullptr;
      const size_t idx = tr ? ((size_t)(p0 + (unsigned)r) * (size_t)n + G) : ((size_t)G * (size_t)n + p0 + (unsigned)r);
      return pair + idx * C;
    }, lnScale, lnOffset, Xw, lane);
  __syncwarp();

  uint32_t xa[KS][4];
#pragma unroll
  for (int ks = 0; ks < KS; ++ks) ldA8(xa[ks], Xw, 0, ks, lane);

  const int totalItems = bias ? 7 : 6;
  const int r_base = lane >> 3, c_out = (lane & 7) << 3;
  for (int j = 0; j < 6; ++j) {
    const int st = j & 1;
    cpWait<0>();
    __syncthreads();
    if (j + 1 < totalItems) issueW(j + 1, st ^ 1);

    const unsigned char* w = Wst + (size_t)st * STAGE;
    float acc[8][4] = {};
#pragma unroll
    for (int ks = 0; ks < KS; ++ks) {
#pragma unroll
      for (int n2 = 0; n2 < 4; ++n2) {
        uint32_t fb[4];
        ldB8(fb, w, n2 * 16, ks, lane);
        mma8f(acc[2 * n2],     xa[ks], fb[0], fb[1]);
        mma8f(acc[2 * n2 + 1], xa[ks], fb[2], fb[3]);
      }
    }
#pragma unroll
    for (int nt = 0; nt < 8; ++nt) {
      acc[nt][0] *= alpha; acc[nt][1] *= alpha; acc[nt][2] *= alpha; acc[nt][3] *= alpha;
    }

    if constexpr (F8_KV) {
      const int cc = (j * NC) & 127;
      if (j < 2 && !Q8) {
        // FP16 Q (when flash8 was compiled without LF_GRID_Q8_DEVICE, e.g. sm_121)
        auto y16 = [](int r, int c) { return r * 64 + (((c >> 3) ^ (r & 7)) << 3) + (c & 7); };
        half* Yh = reinterpret_cast<half*>(Xw);
#pragma unroll
        for (int nt = 0; nt < 8; ++nt) {
          const int c = nt * 8 + tig * 2;
          *reinterpret_cast<half2*>(Yh + y16(g, c))     = __floats2half2_rn(acc[nt][0], acc[nt][1]);
          *reinterpret_cast<half2*>(Yh + y16(g + 8, c)) = __floats2half2_rn(acc[nt][2], acc[nt][3]);
        }
        __syncwarp();
#pragma unroll
        for (int i = 0; i < 4; ++i) {
          const int r = i * 4 + r_base;
          if (r < len)
            *reinterpret_cast<uint4*>(out + (rowBase + (unsigned)r) * NQ + j * NC + c_out) =
                *reinterpret_cast<const uint4*>(Yh + y16(r, c_out));
        }
      } else {
        const float qs = (Q8 && j < 2) ? q8s : 0.f;
        auto e2 = [&](float a, float b) -> uint32_t {
          half2 h = __floats2half2_rn(a, b);
          if constexpr (Q8) {
            if (qs != 0.f) {
              const float2 x = __half22float2(h);
              h = __floats2half2_rn(x.x * qs, x.y * qs);
            }
          }
          return __nv_cvt_halfraw2_to_fp8x2(*reinterpret_cast<const __half2_raw*>(&h), __NV_SATFINITE, __NV_E4M3) & 0xFFFFu;
        };
        if (j >= 4 && vt8) {
          const bool odd = (g & 1) != 0, aOk = g < len, bOk = (g + 8) < len;
          uint32_t m[8];
#pragma unroll
          for (int nt = 0; nt < 8; ++nt) {
            const uint32_t x = aOk ? e2(acc[nt][0], acc[nt][1]) : 0u;
            const uint32_t y = bOk ? e2(acc[nt][2], acc[nt][3]) : 0u;
            m[nt] = (x & 0xFFu) | ((y & 0xFFu) << 8) | ((x & 0xFF00u) << 8) | ((y & 0xFF00u) << 16);
          }
#pragma unroll
          for (int nt = 0; nt < 8; nt += 2) {
            const uint32_t give = odd ? ((m[nt] & 0xFFFFu) | (m[nt + 1] << 16))
                                      : ((m[nt] >> 16) | (m[nt + 1] & 0xFFFF0000u));
            const uint32_t got = __shfl_xor_sync(~0u, give, 4);
#pragma unroll
            for (int e = 0; e < 2; ++e) {
              const uint32_t mine = odd ? (m[nt + e] >> 16) : (m[nt + e] & 0xFFFFu);
              const uint32_t his  = e ? (got >> 16) : (got & 0xFFFFu);
              const uint32_t lo = odd ? his : mine, hi = odd ? mine : his;
              const uint32_t wd = (lo & 0xFFu) | ((hi & 0xFFu) << 8) | ((lo & 0xFF00u) << 8) | ((hi & 0xFF00u) << 16);
              *reinterpret_cast<uint32_t*>(Xw + ((nt + e) * 8 + tig * 2 + (int)odd) * 16 + (g >> 1) * 4) = wd;
            }
          }
          __syncwarp();
          if (live) {
#pragma unroll
            for (int i = 0; i < 2; ++i) {
              uint8_t* col = vt8 + ((size_t)gr * WQ + cc + i * 32 + lane) * nk;
              *reinterpret_cast<uint4*>(col + p0) = *reinterpret_cast<const uint4*>(Xw + (i * 32 + lane) * 16);
              if (p0 + 16u >= (unsigned)n) {
                for (unsigned q = p0 + 16u; q < nk; q += 16u)
                  *reinterpret_cast<uint4*>(col + q) = make_uint4(0u, 0u, 0u, 0u);
              }
            }
          }
        } else {
          auto yAt = [](int r, int c) { return r * 64 + (((c >> 4) ^ ((r >> 1) & 3)) << 4) + (c & 15); };
#pragma unroll
          for (int nt = 0; nt < 8; ++nt) {
            const int c = nt * 8 + tig * 2;
            *reinterpret_cast<uint16_t*>(Xw + yAt(g, c))     = (uint16_t)e2(acc[nt][0], acc[nt][1]);
            *reinterpret_cast<uint16_t*>(Xw + yAt(g + 8, c)) = (uint16_t)e2(acc[nt][2], acc[nt][3]);
          }
          __syncwarp();
          uint8_t* dst = (j < 2) ? (reinterpret_cast<uint8_t*>(out + rowBase * NQ) + cc)
                                 : (kv8 + (j >= 4 ? totalRows * WQ : (size_t)0) + rowBase * WQ + cc);
          const size_t ld = (j < 2) ? (size_t)(NQ * 2) : (size_t)WQ;
#pragma unroll
          for (int i = 0; i < 2; ++i) {
            const int r = i * 8 + g;
            if (r < len)
              *reinterpret_cast<uint4*>(dst + (size_t)r * ld + tig * 16) = *reinterpret_cast<const uint4*>(Xw + yAt(r, tig * 16));
          }
        }
      }
    } else {
      // FP16 Q, K, V (for L < 256 / flashGrid2R) with NOGATE
      auto y16 = [](int r, int c) { return r * 64 + (((c >> 3) ^ (r & 7)) << 3) + (c & 7); };
      half* Yh = reinterpret_cast<half*>(Xw);
#pragma unroll
      for (int nt = 0; nt < 8; ++nt) {
        const int c = nt * 8 + tig * 2;
        *reinterpret_cast<half2*>(Yh + y16(g, c))     = __floats2half2_rn(acc[nt][0], acc[nt][1]);
        *reinterpret_cast<half2*>(Yh + y16(g + 8, c)) = __floats2half2_rn(acc[nt][2], acc[nt][3]);
      }
      __syncwarp();
#pragma unroll
      for (int i = 0; i < 4; ++i) {
        const int r = i * 4 + r_base;
        if (r < len)
          *reinterpret_cast<uint4*>(out + (rowBase + (unsigned)r) * NQ + j * NC + c_out) =
              *reinterpret_cast<const uint4*>(Yh + y16(r, c_out));
      }
    }
    __syncwarp();
  }

  if (bias) {
    cpWait<0>();
    __syncthreads();
    const unsigned char* w = Wst + (size_t)(6 & 1) * STAGE;
    float acc[2][4] = {};
#pragma unroll
    for (int ks = 0; ks < KS; ++ks) {
      uint32_t fb[4];
      ldB8(fb, w, 0, ks, lane);
      mma8f(acc[0], xa[ks], fb[0], fb[1]);
      if (heads > 8) mma8f(acc[1], xa[ks], fb[2], fb[3]);
    }
    if (swap == tr) {
      half* Bs = reinterpret_cast<half*>(Xw);
#pragma unroll
      for (int nt = 0; nt < 2; ++nt) {
        if (nt == 1 && heads <= 8) break;
        const int h = nt * 8 + tig * 2;
        Bs[h * 20 + g]           = __float2half(LOG2E_F * alphaB * acc[nt][0]);
        Bs[(h + 1) * 20 + g]     = __float2half(LOG2E_F * alphaB * acc[nt][1]);
        Bs[h * 20 + g + 8]       = __float2half(LOG2E_F * alphaB * acc[nt][2]);
        Bs[(h + 1) * 20 + g + 8] = __float2half(LOG2E_F * alphaB * acc[nt][3]);
      }
      __syncwarp();
      const int r = lane & 15;
      if (r < len) {
        const size_t base = (size_t)G * stride + p0 + (unsigned)r, hStep = (size_t)n * stride;
        for (int h = lane >> 4; h < heads; h += 2) bias[h * hStep + base] = Bs[h * 20 + r];
      }
    } else {
      for (int half8 = 0; half8 < 2; ++half8) {
        const int r = g + half8 * 8;
        if (r >= len) continue;
        const unsigned a = tr ? (p0 + (unsigned)r) : G;
        const unsigned b = tr ? G : (p0 + (unsigned)r);
        const size_t ii = swap ? b : a, jj = swap ? a : b;
#pragma unroll
        for (int nt = 0; nt < 2; ++nt)
#pragma unroll
          for (int e = 0; e < 2; ++e) {
            const int h = nt * 8 + tig * 2 + e;
            if (h < heads) bias[((size_t)h * n + ii) * stride + jj] = __float2half(LOG2E_F * alphaB * acc[nt][half8 * 2 + e]);
          }
      }
    }
  }
#endif
}

// ---- Kernel 2: Persistent Resident-Wout + E4M3-Gate GridOut (85 KB SMEM, 0 B spills, 0 extra DRAM) ----
static __global__ void __launch_bounds__(256, 1)
af2Grid12OutGK(const half* gathered, const half* Wout, const F8* Wg8, float alphaG,
               const float* lnScale, const float* lnOffset, const float* qb, const float* ob,
               B16* pair, int n, size_t q0, size_t rows, bool tr) {
#if AF2GRID12_DEV
  constexpr int C = 128, WARPS = 8, NTH = 256, LDX = 136, KS8 = 4, NT = 16;
  extern __shared__ __align__(16) unsigned char smem[];
  half* Ws = reinterpret_cast<half*>(smem);                       // 32,768 B (Wout FP16)
  unsigned char* Wgs = smem + 32768;                              // 16,384 B (Wg8 E4M3)
  float* sSc = reinterpret_cast<float*>(Wgs + 16384);             // 512 B (lnScale)
  float* sOf = sSc + 128;                                         // 512 B (lnOffset)
  const int warp = (int)threadIdx.x >> 5, lane = (int)threadIdx.x & 31, g = lane >> 2, tig = lane & 3;
  half* Xw = reinterpret_cast<half*>(sOf + 128) + warp * 16 * LDX;

  for (int t = (int)threadIdx.x; t < C * (C / 8); t += NTH) {
    const int k = t >> 4, c = t & 15, sw = (c ^ (k & 7)) << 3;
    cp16(Ws + k * C + sw, Wout + (size_t)k * C + c * 8, true);
  }
  for (int t = (int)threadIdx.x; t < C * (C / 16); t += NTH) {
    const int nn = t >> 3, c = (t & 7) << 4;
    cp16(Wgs + swx8(nn, c), Wg8 + (size_t)nn * C + c, true);
  }
  if ((int)threadIdx.x < 128) {
    sSc[threadIdx.x] = lnScale[threadIdx.x];
    sOf[threadIdx.x] = lnOffset[threadIdx.x];
  }
  cpCommit();
  cpWait<0>();
  __syncthreads();

  const int kl = ((lane >> 3) & 1) * 8 + (lane & 7), ch = lane >> 4, sx = lane & 7;
  auto wAt = [&](int ks, int et) { return Ws + (ks * 16 + kl) * C + (((et + ch) ^ sx) << 3); };
  const int rl0 = lane >> 4, cl0 = (lane & 15) * 4;
  const size_t tiles = (rows + 15) / 16;

  auto gt = [](uint32_t v, float g0, float g1) -> uint32_t {
    const float2 a = __half22float2(*reinterpret_cast<const half2*>(&v));
    const float2 f = __half22float2(__floats2half2_rn(g0, g1));
    return packH2(a.x / (1.f + __expf(-f.x)), a.y / (1.f + __expf(-f.y)));
  };

  for (size_t tile = (size_t)blockIdx.x * WARPS + (size_t)warp; tile < tiles; tile += (size_t)gridDim.x * WARPS) {
    const size_t row0 = tile * 16;
    // Prefetch residual pair rows in epilogue layout
    unsigned pe[8]; uint2 pv[2][8];
#pragma unroll
    for (int i = 0; i < 8; ++i) {
      const size_t q = row0 + (size_t)(i * 2 + rl0);
      if (q < rows) {
        const unsigned Q = (unsigned)(q0 + q), a = Q / (unsigned)n;
        pe[i] = tr ? (Q - a * (unsigned)n) * (unsigned)n + a : Q;
        pv[0][i] = *reinterpret_cast<const uint2*>(pair + (size_t)pe[i] * C + cl0);
        pv[1][i] = *reinterpret_cast<const uint2*>(pair + (size_t)pe[i] * C + 64 + cl0);
      } else pe[i] = ~0u;
    }

    // 1. Exact overflow-safe ln8 LN(pair) -> E4M3 into first 2 KB of Xw
    unsigned char* X8 = reinterpret_cast<unsigned char*>(Xw);
    ln8Safe16([&](int r) -> const B16* {
        const size_t q = row0 + (size_t)r;
        if (q >= rows) return nullptr;
        const unsigned Q = (unsigned)(q0 + q), a = Q / (unsigned)n;
        const size_t idx = tr ? ((size_t)(Q - a * (unsigned)n) * (size_t)n + a) : (size_t)Q;
        return pair + idx * C;
      }, sSc, sOf, X8, lane);
    __syncwarp();

    uint32_t la[KS8][4];
#pragma unroll
    for (int ks = 0; ks < KS8; ++ks) ldA8(la[ks], X8, 0, ks, lane);
    __syncwarp();

    // Overlap cp.async of gathered rows with first half of 4x-rate E4M3 gate QMMA
#pragma unroll
    for (int it = 0; it < 16 * (C / 8) / 32; ++it) {
      const int u = it * 32 + lane, r = u >> 4, c = (u & 15) * 8;
      const size_t q = row0 + (size_t)r;
      cp16(Xw + r * LDX + c, gathered + (q < rows ? q : 0) * C + c, q < rows);
    }
    cpCommit();

    // Split-half E4M3 Gate + exact FP16 Wout (peak acc[16][4] + gacc[8][4] -> 0 B spills!)
    float acc[NT][4] = {};
#pragma unroll
    for (int gh = 0; gh < 2; ++gh) {
      float gacc[8][4] = {};
#pragma unroll
      for (int ks = 0; ks < KS8; ++ks) {
#pragma unroll
        for (int n2 = 0; n2 < 4; ++n2) {
          uint32_t fb[4];
          ldB8(fb, Wgs, gh * 64 + n2 * 16, ks, lane);
          mma8f(gacc[2 * n2],     la[ks], fb[0], fb[1]);
          mma8f(gacc[2 * n2 + 1], la[ks], fb[2], fb[3]);
        }
      }
      if (gh == 0) { cpWait<0>(); __syncwarp(); }
#pragma unroll
      for (int k4 = 0; k4 < 4; ++k4) {
        const int ks = gh * 4 + k4;
        uint32_t x[4], ga[4];
        ldsm4(x, Xw + (lane & 15) * LDX + ks * 16 + (lane >> 4) * 8);
        const int c0 = ks * 16 + tig * 2;
        const float2 b0 = qb ? __ldg(reinterpret_cast<const float2*>(qb + c0))     : make_float2(0.f, 0.f);
        const float2 b1 = qb ? __ldg(reinterpret_cast<const float2*>(qb + c0 + 8)) : make_float2(0.f, 0.f);
        ga[0] = gt(x[0], gacc[2 * k4][0]     * alphaG + b0.x, gacc[2 * k4][1]     * alphaG + b0.y);
        ga[1] = gt(x[1], gacc[2 * k4][2]     * alphaG + b0.x, gacc[2 * k4][3]     * alphaG + b0.y);
        ga[2] = gt(x[2], gacc[2 * k4 + 1][0] * alphaG + b1.x, gacc[2 * k4 + 1][1] * alphaG + b1.y);
        ga[3] = gt(x[3], gacc[2 * k4 + 1][2] * alphaG + b1.x, gacc[2 * k4 + 1][3] * alphaG + b1.y);
#pragma unroll
        for (int et = 0; et < NT; et += 2) {
          uint32_t f[4];
          ldsm4t(f, wAt(ks, et));
          mma16816(acc[et],     ga, f[0], f[1]);
          mma16816(acc[et + 1], ga, f[2], f[3]);
        }
      }
    }

    // Epilogue (exact gridOutK residual add)
    float* Ys = reinterpret_cast<float*>(Xw);
    constexpr int LDY = 68;
    __syncwarp();
#pragma unroll
    for (int hh = 0; hh < 2; ++hh) {
#pragma unroll
      for (int e8 = 0; e8 < 8; ++e8) {
        const int et = hh * 8 + e8, c = e8 * 8 + tig * 2;
        *reinterpret_cast<float2*>(Ys + g * LDY + c)       = make_float2(acc[et][0], acc[et][1]);
        *reinterpret_cast<float2*>(Ys + (g + 8) * LDY + c) = make_float2(acc[et][2], acc[et][3]);
      }
      __syncwarp();
#pragma unroll
      for (int i = 0; i < 8; ++i) {
        if (pe[i] == ~0u) continue;
        float4 a4 = *reinterpret_cast<const float4*>(Ys + (i * 2 + rl0) * LDY + cl0);
        const float2 lo = __bfloat1622float2(*reinterpret_cast<const B162*>(&pv[hh][i].x));
        const float2 hi = __bfloat1622float2(*reinterpret_cast<const B162*>(&pv[hh][i].y));
        float4 v = make_float4(lo.x, lo.y, hi.x, hi.y);
        if (ob) {
          const float4 b4 = *reinterpret_cast<const float4*>(ob + hh * 64 + cl0);
          a4.x += b4.x; a4.y += b4.y; a4.z += b4.z; a4.w += b4.w;
        }
        v.x += a4.x; v.y += a4.y; v.z += a4.z; v.w += a4.w;
        *reinterpret_cast<uint2*>(pair + (size_t)pe[i] * C + hh * 64 + cl0) =
            make_uint2(packB2(v.x, v.y), packB2(v.z, v.w));
      }
      __syncwarp();
    }
  }
#endif
}

static int g_sms = 1;

bool ready() {
  RelaxedCaptureGuard guard;
  int dev = 0, major = 0, minor = 0, maxSmem = 0, sms = 0;
  if (cudaGetDevice(&dev) != cudaSuccess) { cudaGetLastError(); return false; }
  if (cudaDeviceGetAttribute(&major, cudaDevAttrComputeCapabilityMajor, dev) != cudaSuccess ||
      cudaDeviceGetAttribute(&minor, cudaDevAttrComputeCapabilityMinor, dev) != cudaSuccess ||
      cudaDeviceGetAttribute(&maxSmem, cudaDevAttrMaxSharedMemoryPerBlockOptin, dev) != cudaSuccess ||
      cudaDeviceGetAttribute(&sms, cudaDevAttrMultiProcessorCount, dev) != cudaSuccess) {
    cudaGetLastError();
    return false;
  }
  if (major != 12 || (minor != 0 && minor != 1) || (size_t)maxSmem < OUT_SMEM) return false;
  cudaFuncAttributes attr{};
  if (cudaFuncGetAttributes(&attr, af2Grid12ProbeK) != cudaSuccess || attr.maxThreadsPerBlock != 32) {
    cudaGetLastError();
    return false;
  }
  if (cudaFuncSetAttribute(af2Grid12InK<true, true>,   cudaFuncAttributeMaxDynamicSharedMemorySize, (int)IN_SMEM)  != cudaSuccess ||
      cudaFuncSetAttribute(af2Grid12InK<true, false>,  cudaFuncAttributeMaxDynamicSharedMemorySize, (int)IN_SMEM)  != cudaSuccess ||
      cudaFuncSetAttribute(af2Grid12InK<false, false>, cudaFuncAttributeMaxDynamicSharedMemorySize, (int)IN_SMEM)  != cudaSuccess ||
      cudaFuncSetAttribute(af2Grid12OutGK,             cudaFuncAttributeMaxDynamicSharedMemorySize, (int)OUT_SMEM) != cudaSuccess) {
    cudaGetLastError();
    return false;
  }
  if (sms > 0) g_sms = sms;
  return true;
}

void launchIn(bool f8, bool q8, const void* pairBf16, const float* lnScale, const float* lnOffset,
              const __nv_fp8_e4m3* W8, float alpha, half* out, int n, int row0, int nRows, bool tr,
              const __nv_fp8_e4m3* Wb8, float alphaB, half* bias, int heads, int stride, bool swap,
              uint8_t* kv8, uint8_t* vt8, float q8s, cudaStream_t stream) {
  const unsigned per = ((unsigned)n + 15u) >> 4;
  const unsigned totalTiles = per * (unsigned)nRows;
  if (totalTiles == 0) return;
  const unsigned grid = (totalTiles + 7u) >> 3;
  if (f8 && q8) {
    af2Grid12InK<true, true><<<grid, 256, IN_SMEM, stream>>>(
        reinterpret_cast<const B16*>(pairBf16), lnScale, lnOffset, W8, alpha, out, n, row0, nRows, tr,
        Wb8, alphaB, bias, heads, stride, swap, kv8, vt8, q8s);
  } else if (f8) {
    af2Grid12InK<true, false><<<grid, 256, IN_SMEM, stream>>>(
        reinterpret_cast<const B16*>(pairBf16), lnScale, lnOffset, W8, alpha, out, n, row0, nRows, tr,
        Wb8, alphaB, bias, heads, stride, swap, kv8, vt8, 0.f);
  } else {
    af2Grid12InK<false, false><<<grid, 256, IN_SMEM, stream>>>(
        reinterpret_cast<const B16*>(pairBf16), lnScale, lnOffset, W8, alpha, out, n, row0, nRows, tr,
        Wb8, alphaB, bias, heads, stride, swap, kv8, vt8, 0.f);
  }
}

void launchOutG(const half* gathered, const half* Wout, const __nv_fp8_e4m3* Wg8, float alphaG,
                const float* lnScale, const float* lnOffset, const float* qb, const float* ob,
                void* pairBf16, int n, size_t q0, size_t rows, bool tr, cudaStream_t stream) {
  if (rows == 0) return;
  const size_t tiles = (rows + 15) / 16;
  const size_t blocks = (tiles + 7) / 8 < (size_t)g_sms ? (tiles + 7) / 8 : (size_t)g_sms;
  if (blocks == 0) return;
  af2Grid12OutGK<<<(unsigned)blocks, 256, OUT_SMEM, stream>>>(
      gathered, Wout, Wg8, alphaG, lnScale, lnOffset, qb, ob,
      reinterpret_cast<B16*>(pairBf16), n, q0, rows, tr);
}

}  // namespace af2grid12
#endif
