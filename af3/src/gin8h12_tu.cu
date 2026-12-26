// gin8h12_tu.cu - the grid attention's input projection on GeForce Blackwell (sm_120 RTX 5090 / sm_121 GB10) under --fp8
// --approx: gridInK's contract (fusedtriangle.cuh) in AF3's form with q, k and v on e4m3 MMAs with f16 sums
// (m16n8k32.f16.e4m3.e4m3.f16, twice HMMA.F16's rate), the gate on HMMA.F16 and the pair bias on f32 sums. Q is rounded to
// e4m3 by flash8hSm12K and K and V are stored e4m3 anyway; the gate and the bias carry f16 rounding alone today, so they are
// the two kept off e4m3 (full e4m3 was the dead gridIn8K: final-pair relRMS 1.1e-1 at 522 tokens, dev/af3.md). gridInK is
// ONE 8-warp block an SM there (55 KB, 154 registers); this is 8 warps in 48 KB and <= 128 registers, two blocks an SM.
// A block is 128 rows, a warp 16:
//  - the rows' LayerNorm in f32 as gridInK's (lnRowsToShared's two-pass scalar path at C 128, eight rows' loads in flight:
//    the same sums in the same order), into shared memory in f16; then the f16 A fragments (ldmatrix), held through the
//    gate and the bias, and only then - their last use, two shuffles a register - the e4m3 ones for q, k and v from them:
//    four channels a register in channel order, pairTransition8hK's layout, the f16 rows' own words converted (XN_SCALE_H
//    1). The two sets are never held together through a step (32 and 16 registers: held through all five, with q, k and v
//    first and the bias last, they made 128 registers and a spill at __launch_bounds__(256, 2));
//  - five 16 KB steps, double-buffered by cp.async, each 16-byte piece of a row at piece ^ (row & 7): the gate's two
//    64-column halves as f16 [128 k][64 n] (ldmatrix.trans), then q, k and v as e4m3 [128 n][128 k] tiles (swx8 -
//    fp8kern.cuh's - B fragments by pairTransition8hK's ldmatrix); with noGate (Track A) the last three alone;
//  - 64 columns' f16 sums at a time through the warp's own 2 KB of shared memory to 16-byte stores (8-byte e4m3 for K8 and
//    V8), q, k and v first scaled back by their quarter's 2^-k (exact), every sum then tested for Inf / NaN - SATFINITE
//    would make an Inf 448 - and any one raising pvOvf, on which af3.cu runs the seed again with f32 sums (PV_HACC_OFF);
//  - the pair bias as gridInK makes it, f32 sums of the same f16 A fragments and gridInK's B fragments of the same weight
//    (read from global memory, L1's: 4 KB), after the gate: byte-identical to gridInK's.
// Shared memory: [0, 16K) stage 0, [16K, 32K) stage 1, [32K, 48K) Ys, 2 KB a warp; the LayerNorm'd rows (Xs, [128][256 B])
// lie over stage 1 and Ys until every warp holds its fragments. No f16 sum can overflow (gin8h12host.cuh bounds them below
// 16,384); the test stays.
#include "ln8.cuh"
#include "gin8h12.h"
#if LF_GRIDIN8H_SM12 || LF_GRIDIN8H_SM89
#include <cuda_bf16.h>
#include <cuda_fp8.h>
#include <cmath>
#include <type_traits>
#include "pair16.h"

namespace gin8h12 {
#if (LF_GRIDIN8H_SM12 && defined(__CUDA_ARCH__) && (__CUDA_ARCH__ == 1200 || __CUDA_ARCH__ == 1210)) || \
    (LF_GRIDIN8H_SM89 && defined(__CUDA_ARCH__) && __CUDA_ARCH__ == 890 && (__CUDACC_VER_MAJOR__ * 100 + __CUDACC_VER_MINOR__) >= 1208)
#define GIN8H12_DEVICE 1
__device__ __forceinline__ void cp16(uint32_t dst, const void* src) {
  asm volatile("cp.async.cg.shared.global [%0], [%1], 16;" :: "r"(dst), "l"(src) : "memory");
}
__device__ __forceinline__ void cpCommit() { asm volatile("cp.async.commit_group;" ::: "memory"); }
__device__ __forceinline__ void cpWait0() { asm volatile("cp.async.wait_group 0;" ::: "memory"); }
__device__ __forceinline__ void ldsm4(uint32_t (&r)[4], uint32_t addr) {
  asm volatile("ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0,%1,%2,%3}, [%4];"
               : "=r"(r[0]), "=r"(r[1]), "=r"(r[2]), "=r"(r[3]) : "r"(addr) : "memory");
}
__device__ __forceinline__ void ldsm4t(uint32_t (&r)[4], uint32_t addr) {
  asm volatile("ldmatrix.sync.aligned.m8n8.x4.trans.shared.b16 {%0,%1,%2,%3}, [%4];"
               : "=r"(r[0]), "=r"(r[1]), "=r"(r[2]), "=r"(r[3]) : "r"(addr) : "memory");
}
// (fp8kern.cuh's mma8h, pairTransition8hK's: d is rows g and g + 8 of an n8 tile, columns 2t and 2t + 1, as f16x2 words)
__device__ __forceinline__ void mma8h(uint32_t (&c)[2], const uint32_t (&a)[4], uint32_t b0, uint32_t b1) {
  asm volatile("mma.sync.aligned.m16n8k32.row.col.f16.e4m3.e4m3.f16 {%0,%1}, {%2,%3,%4,%5}, {%6,%7}, {%0,%1};"
               : "+r"(c[0]), "+r"(c[1]) : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "r"(b0), "r"(b1));
}
// (fp8kern.cuh's mma16816h: the same d)
__device__ __forceinline__ void mmaH(uint32_t (&d)[2], const uint32_t (&a)[4], uint32_t b0, uint32_t b1) {
  asm volatile("mma.sync.aligned.m16n8k16.row.col.f16.f16.f16.f16 {%0,%1}, {%2,%3,%4,%5}, {%6,%7}, {%0,%1};"
               : "+r"(d[0]), "+r"(d[1]) : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "r"(b0), "r"(b1));
}
// (flash.cuh's mma16816 on sm_80 and later: gridInK's bias sums)
__device__ __forceinline__ void mmaF(float (&d)[4], const uint32_t (&a)[4], uint32_t b0, uint32_t b1) {
  asm volatile("mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32 {%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};"
               : "+f"(d[0]), "+f"(d[1]), "+f"(d[2]), "+f"(d[3])
               : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "r"(b0), "r"(b1));
}
// two f16 (a half2 word) -> two e4m3 in the low 16 bits, the low half the low byte (gridInK's K8 and V8 conversion)
__device__ __forceinline__ uint32_t e2(uint32_t u) {
  __half2_raw r2; r2.x = (unsigned short)(u & 0xFFFF); r2.y = (unsigned short)(u >> 16);
  return __nv_cvt_halfraw2_to_fp8x2(r2, __NV_SATFINITE, __NV_E4M3);
}
__device__ __forceinline__ uint32_t mulH2(uint32_t u, __half2 s) {
  const __half2 v = __hmul2(*reinterpret_cast<const __half2*>(&u), s);
  return *reinterpret_cast<const uint32_t*>(&v);
}
// an f16x2 word with an Inf or a NaN in either half (its exponent all ones)
__device__ __forceinline__ bool bad(uint32_t u) { return (u & 0x7C00u) == 0x7C00u || (u & 0x7C000000u) == 0x7C000000u; }
#else
#define GIN8H12_DEVICE 0
#endif

// rows q0 .. q0+rows of the attention's order (tr: output row (r, j) reads pair row (j, r)); q/k/v/gate for [wlo, wlo + wRows)
// only (out, kv8 from wlo); every row's LN, and its bias where `bias` - gridInK's arguments. steps: 5, or 3 without the gate
// VT: v into vt8 in flash8's transposed form, 16 bytes a store - gridInK's VT16: whole grid rows, a warp's tile 16 aligned keys
// of one of them (its last tile short), so a grid row is ceil(n / 16) tiles
template <class PT, bool VT>
__global__ void __launch_bounds__(256, 2)
gridIn8hSm12K(const float* __restrict__ pair, const float* __restrict__ lnScale, const float* __restrict__ lnOffset,
              const uint8_t* __restrict__ W8, const half* __restrict__ Wq, float inv0, float inv1, float inv2,
              half* __restrict__ out, int n, unsigned q0, unsigned rows, bool tr, const half* __restrict__ Wb,
              half* __restrict__ bias, int heads, int stride, bool swap, uint8_t* __restrict__ kv8, uint8_t* __restrict__ vt8,
              unsigned wlo, unsigned wRows, int steps, unsigned* __restrict__ pvOvf, float q8s) {   // q8s: q e4m3 at the head of its row, times q8s (GRID_Q8); 0: f16
#if GIN8H12_DEVICE
  constexpr int C = 128, NQ = 512, WQ = NQ / 4, KS = C / 16, ST = 16384;
  constexpr float L2E = 1.4426950408889634f;        // (= flash.cuh's LOG2E, gridInK's bias scale)
  static_assert(3 * ST == (int)SMEM && WQ * C == ST && C * 64 * 2 == ST && 128 * C * 2 == 2 * ST, "48 KB: two stages and Ys");
  extern __shared__ __align__(16) unsigned char gin8hSm[];
  const int tid = (int)threadIdx.x, lane = tid & 31, warp = tid >> 5, g = lane >> 2, tig = lane & 3;
  const uint32_t sb = (uint32_t)__cvta_generic_to_shared(gin8hSm);
  auto tileAt = [&](unsigned t, unsigned& len) -> unsigned {      // the first row of the block's tile t, and how many it has
    len = 16u;
    if constexpr (VT) {
      const unsigned T = blockIdx.x * 8u + t, per = ((unsigned)n + 15u) / 16u, gr = T / per, p0 = (T - gr * per) * 16u;
      if (p0 + 16u > (unsigned)n) len = (unsigned)n - p0;
      return gr * (unsigned)n + p0;
    } else return blockIdx.x * 128u + t * 16u;
  };
  unsigned tileLen, tl7;
  const unsigned tileRow0 = tileAt((unsigned)warp, tileLen), row0 = tileAt(0u, tl7), row1 = tileAt(7u, tl7) + 16u;
  // the steps as they run: the gate's two 64-column halves first (weights 3 and 4; none with noGate), then q, k and v (0-2)
  const int NG = steps - 3;
  auto wid = [&](int k) { return k < NG ? 3 + k : k - NG; };
  // weight s's 16 KB into the stage at st, row r's eight 16-byte pieces at piece ^ (r & 7): 0-2 quarter s of W8 (row r a
  // column, 128 bytes of k - swx8's layout), 3-4 the gate's columns 384 + 64 (s - 3) .. + 63 of Wq (row r a k)
  auto issue = [&](int s, uint32_t st) {
    const unsigned char* src = s < 3 ? W8 + (size_t)s * ST : reinterpret_cast<const unsigned char*>(Wq + 3 * WQ + (s - 3) * 64);
    const size_t pitch = s < 3 ? (size_t)C : (size_t)NQ * 2;
#pragma unroll
    for (int it = 0; it < 4; ++it) {
      const int i = tid + it * 256, r = i >> 3, c = i & 7;
      cp16(st + (uint32_t)(r * 128 + ((c ^ (r & 7)) << 4)), src + (size_t)r * pitch + c * 16);
    }
    cpCommit();
  };
  issue(wid(0), sb);
  {
    // a warp's own 16 rows, written f16 at piece ^ (row & 7) of their 256-byte rows
    float sc[4], of[4];
#pragma unroll
    for (int k = 0; k < 4; ++k) { sc[k] = lnScale[lane + 32 * k]; of[k] = lnOffset[lane + 32 * k]; }
    unsigned char* const Xs = gin8hSm + ST;
#if LN8_DEVICE
    if constexpr (std::is_same_v<PT, __nv_bfloat16>) {
      float4 sc8[8], of8[8];
      ln8Weights(lnScale, lnOffset, lane, sc8, of8);
      ln8Rows8<16, 1>([&](int r) {
          const unsigned q = tileRow0 + (unsigned)r;
          const bool ok = q < rows && (!VT || (unsigned)r < tileLen);
          const unsigned Q = q0 + q, a = tr ? Q / (unsigned)n : 0u;
          const PT* x = reinterpret_cast<const PT*>(pair) + (!ok ? 0 : tr ? (size_t)(Q - a * (unsigned)n) * n + a : (size_t)Q) * C;
          return [=](int c) { return ok ? *reinterpret_cast<const uint2*>(x + c) : make_uint2(0u, 0u); };
        }, sc8, of8, 0, lane,
        [&](int r, int c, float4 y) {
          const half2 lo = __floats2half2_rn(y.x, y.y), hi = __floats2half2_rn(y.z, y.w);
          *reinterpret_cast<uint2*>(Xs + (warp * 16 + r) * 256 + (((c >> 3) ^ (r & 7)) << 4) + (c & 7) * 2) =
              make_uint2(*reinterpret_cast<const uint32_t*>(&lo), *reinterpret_cast<const uint32_t*>(&hi));
        });
    } else
#endif
#pragma unroll 1
    for (int base = 0; base < 16; base += 8) {
      PT w[8][4];
#pragma unroll
      for (int b = 0; b < 8; ++b) {
        const unsigned q = tileRow0 + (unsigned)(base + b);
        size_t row = SIZE_MAX;
        if (q < rows && (!VT || (unsigned)(base + b) < tileLen)) {
          const unsigned Q = q0 + q, a = tr ? Q / (unsigned)n : 0u;      // (32-bit: a 64-bit divide is ~70 instructions)
          row = tr ? (size_t)(Q - a * (unsigned)n) * n + a : (size_t)Q;
        }
        const PT* xp = reinterpret_cast<const PT*>(pair) + (row != SIZE_MAX ? row * C + lane : 0);
#pragma unroll
        for (int k = 0; k < 4; ++k) { w[b][k] = row != SIZE_MAX ? xp[32 * k] : PT(0.f); }
      }
#pragma unroll
      for (int b = 0; b < 8; ++b) {
        float v[4], s = 0.f;
#pragma unroll
        for (int k = 0; k < 4; ++k) { v[k] = (float)w[b][k]; s += v[k]; }
        for (int o = 16; o; o >>= 1) s += __shfl_xor_sync(~0u, s, o);
        float mean = s / C, inv, q = 0.f;
#pragma unroll
        for (int k = 0; k < 4; ++k) { float d = v[k] - mean; q += d * d; }
        for (int o = 16; o; o >>= 1) q += __shfl_xor_sync(~0u, q, o);
        inv = rsqrtf(q / C + 1e-5f);
        const int r = warp * 16 + base + b;
#pragma unroll
        for (int k = 0; k < 4; ++k) {
          const int c = lane + 32 * k;
          *reinterpret_cast<half*>(Xs + r * 256 + (((c >> 3) ^ (r & 7)) << 4) + (c & 7) * 2) =
              __float2half((v[k] - mean) * inv * sc[k] + of[k]);
        }
      }
    }
  }
  cpWait0();
  __syncthreads();
  // f16 A fragments: rows lane & 15 at piece 2 ks + (lane >> 4), swizzled (row & 7 is lane & 7)
  uint32_t xa[KS][4];
  {
    const uint32_t xLane = (uint32_t)(warp * 16 + (lane & 15)) * 256u + ((uint32_t)((lane >> 4) ^ (lane & 7)) << 4);
#pragma unroll
    for (int ks = 0; ks < KS; ++ks) { ldsm4(xa[ks], sb + ST + (xLane ^ ((uint32_t)ks << 5))); }
  }
  __syncthreads();      // (every warp's fragments read: stage 1 and Ys over Xs from here)
  // a block wholly outside the window: its rows' bias alone (block-uniform, so its barriers are)
  const bool inWin = row0 < wlo + wRows && row1 > wlo;
  unsigned char* const ys = gin8hSm + 2 * ST + warp * 2048;
  bool ovf = false;
  // a 16 x 64 tile of weight s's sums through the warp's own Ys rows (piece ^ (row & 7)), then 16 bytes a lane: whole
  // 128-byte rows
  auto emit = [&](uint32_t (&acc)[8][2], int s, int col, __half2 iv) {
#pragma unroll
    for (int t = 0; t < 8; ++t) {
      const int off = ((t ^ g) << 4) + tig * 4;
      *reinterpret_cast<uint32_t*>(ys + g * 128 + off) = acc[t][0];
      *reinterpret_cast<uint32_t*>(ys + (g + 8) * 128 + off) = acc[t][1];
    }
    __syncwarp();
    if (VT && s == 2) {
      // v: a lane takes two columns down the tile's 16 keys, vtPerm64's order - word w is keys 2w, 2w+1, 2w+8, 2w+9
      if (tileRow0 < rows && tileRow0 >= wlo && tileRow0 - wlo < wRows) {
        const unsigned nk = ((unsigned)n + 63u) & ~63u, tr0 = tileRow0 - wlo, gr = tr0 / (unsigned)n, p0 = tr0 - gr * (unsigned)n;
        uint32_t b[16];
#pragma unroll
        for (int i = 0; i < 16; ++i) {
          const uint32_t x = mulH2(*reinterpret_cast<const uint32_t*>(ys + i * 128 + (((lane >> 2) ^ (i & 7)) << 4) + (lane & 3) * 4), iv);
          const bool in = (unsigned)i < tileLen;
          if (in && bad(x)) ovf = true;
          b[i] = in ? e2(x) : 0u;
        }
        uint32_t w0[4], w1[4];
#pragma unroll
        for (int w = 0; w < 4; ++w) {
          const uint32_t x0 = b[2 * w], x1 = b[2 * w + 1], x2 = b[2 * w + 8], x3 = b[2 * w + 9];
          w0[w] = (x0 & 0xFF) | (x1 & 0xFF) << 8 | (x2 & 0xFF) << 16 | (x3 & 0xFF) << 24;
          w1[w] = (x0 >> 8 & 0xFF) | (x1 >> 8 & 0xFF) << 8 | (x2 >> 8 & 0xFF) << 16 | (x3 >> 8 & 0xFF) << 24;
        }
        uint8_t* cl = vt8 + ((size_t)gr * WQ + col + lane * 2) * nk;
        *reinterpret_cast<uint4*>(cl + p0) = make_uint4(w0[0], w0[1], w0[2], w0[3]);
        *reinterpret_cast<uint4*>(cl + nk + p0) = make_uint4(w1[0], w1[1], w1[2], w1[3]);
        if (p0 + 16u >= (unsigned)n)                  // (a grid row's last tile zeroes the padding)
          for (unsigned q = p0 + 16u; q < nk; q += 16u) {
            *reinterpret_cast<uint4*>(cl + q) = make_uint4(0, 0, 0, 0);
            *reinterpret_cast<uint4*>(cl + nk + q) = make_uint4(0, 0, 0, 0);
          }
      }
      __syncwarp();
      return;
    }
#pragma unroll
    for (int i = 0; i < 4; ++i) {
      const int r = i * 4 + (lane >> 3), c = lane & 7;
      const unsigned row = tileRow0 + (unsigned)r;
      if (row >= rows || row < wlo || row - wlo >= wRows || (VT && (unsigned)r >= tileLen)) continue;
      uint4 h = *reinterpret_cast<const uint4*>(ys + r * 128 + ((c ^ (r & 7)) << 4));
      if (s < 3) { h.x = mulH2(h.x, iv); h.y = mulH2(h.y, iv); h.z = mulH2(h.z, iv); h.w = mulH2(h.w, iv); }
      // (after the power-of-two scale, which keeps an Inf or a NaN one and makes none at 2^-k <= 1; before the e4m3
      // rounding, whose SATFINITE makes an Inf 448: the seed runs again on f32 sums)
      if (bad(h.x) || bad(h.y) || bad(h.z) || bad(h.w)) { ovf = true; continue; }
      const size_t wr = row - wlo;
      if (s == 1 || s == 2) {
        *reinterpret_cast<uint2*>(kv8 + (s == 2 ? (size_t)wRows * WQ : (size_t)0) + wr * WQ + col + c * 8) =
            make_uint2(e2(h.x) | e2(h.y) << 16, e2(h.z) | e2(h.w) << 16);
      } else if (s == 0 && q8s != 0.f) {
        auto q2 = [&](uint32_t u) {                   // (flash8hSm12K's own: times the attention's scale in f16, then e4m3)
          const float2 f = __half22float2(*reinterpret_cast<const half2*>(&u));
          const half2 v = __floats2half2_rn(f.x * q8s, f.y * q8s);
          return e2(*reinterpret_cast<const uint32_t*>(&v)) & 0xFFFFu;
        };
        *reinterpret_cast<uint2*>(reinterpret_cast<uint8_t*>(out + wr * NQ) + col + c * 8) = make_uint2(q2(h.x) | q2(h.y) << 16, q2(h.z) | q2(h.w) << 16);
      } else {
        *reinterpret_cast<uint4*>(out + wr * NQ + (s == 0 ? 0 : 3 * WQ) + col + c * 8) = h;
      }
    }
    __syncwarp();     // (these reads before the next tile's writes)
  };
  // step k's barrier: its weights landed, and every warp past step k - 1's reads of the stage step k + 1 then takes
  auto advance = [&](int k) {
    if (k > 0) {
      cpWait0();
      __syncthreads();
      if (k + 1 < steps) issue(wid(k + 1), sb + (uint32_t)((k + 1) & 1) * ST);
    }
  };
  if (inWin) {
    issue(wid(1), sb + ST);
    // f16 B fragments: ldmatrix.trans of rows k = 16 ks + 8 ((lane >> 3) & 1) + (lane & 7) at piece 2 p + (lane >> 4), swizzled
    const uint32_t bLaneH = (uint32_t)(((lane >> 3) & 1) * 8 + (lane & 7)) * 128u + ((uint32_t)((lane >> 4) ^ (lane & 7)) << 4);
#pragma unroll 1
    for (int k = 0; k < NG; ++k) {
      advance(k);
      const uint32_t st = sb + (uint32_t)(k & 1) * ST;
      // the gate's 64 columns: 64 HMMA.F16 (B1's chunk)
      uint32_t acc[8][2];
#pragma unroll
      for (int t = 0; t < 8; ++t) { acc[t][0] = acc[t][1] = 0u; }
      uint32_t f[2][4];
      ldsm4t(f[0], st + bLaneH);
#pragma unroll
      for (int ks = 0; ks < KS; ++ks) {
#pragma unroll
        for (int p = 0; p < 4; ++p) {
          const int cur = (ks * 4 + p) & 1;
          if (p + 1 < 4) {
            ldsm4t(f[cur ^ 1], st + (uint32_t)ks * 2048u + (bLaneH ^ ((uint32_t)(p + 1) << 5)));
          } else if (ks + 1 < KS) {
            ldsm4t(f[cur ^ 1], st + (uint32_t)(ks + 1) * 2048u + bLaneH);
          }
          mmaH(acc[2 * p], xa[ks], f[cur][0], f[cur][1]);
          mmaH(acc[2 * p + 1], xa[ks], f[cur][2], f[cur][3]);
        }
      }
      emit(acc, 3 + k, k * 64, __float2half2_rn(1.f));
    }
  }
  // the pair bias: gridInK's code at MT 1 - f32 sums of the same f16 A fragments, so the same bytes. Its B fragments are the
  // halves gridInK's ldmatrix.trans gives (Wb [128 k][16 n], lane (g, tig): column g's k 16 ks + 2 tig and + 1, then those
  // + 8, then column 8 + g's), read from global memory - 4 KB every block reads, so L1's: no stage is free for them before
  // q, k and v are done, and xa must be done with before they start
  if (bias) {
    float bacc[2][4] = {};
    const unsigned short* const wb = reinterpret_cast<const unsigned short*>(Wb);
    auto bf = [&](int k, int col) -> uint32_t {
      return (uint32_t)__ldg(wb + k * 16 + col) | (uint32_t)__ldg(wb + (k + 1) * 16 + col) << 16;
    };
    if (heads <= 8) {
#pragma unroll
      for (int ks = 0; ks < KS; ++ks) { mmaF(bacc[0], xa[ks], bf(ks * 16 + 2 * tig, g), bf(ks * 16 + 8 + 2 * tig, g)); }
    } else {
#pragma unroll
      for (int ks = 0; ks < KS; ++ks) {
        mmaF(bacc[0], xa[ks], bf(ks * 16 + 2 * tig, g), bf(ks * 16 + 8 + 2 * tig, g));
        mmaF(bacc[1], xa[ks], bf(ks * 16 + 2 * tig, 8 + g), bf(ks * 16 + 8 + 2 * tig, 8 + g));
      }
    }
    if (swap == tr) {
      half* Ys = reinterpret_cast<half*>(ys);
#pragma unroll
      for (int nt = 0; nt < 2; ++nt) {
        if (nt == 1 && heads <= 8) break;
        int h = nt * 8 + tig * 2;
        Ys[h * 20 + g] = __float2half(L2E * bacc[nt][0]);
        Ys[(h + 1) * 20 + g] = __float2half(L2E * bacc[nt][1]);
        Ys[h * 20 + g + 8] = __float2half(L2E * bacc[nt][2]);
        Ys[(h + 1) * 20 + g + 8] = __float2half(L2E * bacc[nt][3]);
      }
      __syncwarp();
      int r = lane & 15;
      unsigned q = tileRow0 + (unsigned)r;
      if (q < rows && (!VT || (unsigned)r < tileLen)) {
        unsigned Q = q0 + q, qa = Q / (unsigned)n, qm = Q - qa * (unsigned)n;
        size_t base = (size_t)qa * stride + qm, hStep = (size_t)n * stride;
        for (int h = lane >> 4; h < heads; h += 2) { bias[h * hStep + base] = Ys[h * 20 + r]; }
      }
      __syncwarp();     // (these reads before q's tile is written over them)
    } else {
#pragma unroll
      for (int half8 = 0; half8 < 2; ++half8) {
        unsigned q = tileRow0 + (unsigned)(g + half8 * 8);
        if (q >= rows || (VT && (unsigned)(g + half8 * 8) >= tileLen)) continue;
        unsigned Q = q0 + q, qa = Q / (unsigned)n, qm = Q - qa * (unsigned)n;
        unsigned a = tr ? qm : qa, b = tr ? qa : qm;               // p = (a, b)
        size_t i = swap ? b : a, jj = swap ? a : b;
#pragma unroll
        for (int nt = 0; nt < 2; ++nt) {           // (braced: a pragma opening a braceless body is CUDA 12.2's and 13's to disagree on)
#pragma unroll
          for (int e = 0; e < 2; ++e) {
            int h = nt * 8 + tig * 2 + e;
            if (h < heads) { bias[((size_t)h * n + i) * stride + jj] = __float2half(L2E * bacc[nt][half8 * 2 + e]); }
          }
        }
      }
    }
  }
  if (!inWin) return;
  // e4m3 A fragments, pairTransition8hK's: k32 block kt's {row g, channels 32 kt + 4 tig .. + 3}, {row g + 8, the same},
  // {row g, + 16}, {row g + 8, + 16}, four channels a register, the first the low byte - made here from xa, its last use (Xs
  // is under the stages by now), so the two are never held through a step together. Channels 16 ks + 4 tig .. + 3 of a row
  // are lane (g, 2 tig & 3)'s pair and lane (g, 2 tig + 1 & 3)'s, in their words of the k-step's first eight channels for
  // tig < 2, of its second eight for tig >= 2: each lane converts its own words (the f16 rows' very words, so the same bytes)
  // and takes the two halves it needs
  uint32_t xa8[4][4];
  {
    const int src = (lane & ~3) | ((lane & 1) << 1);
    const uint32_t sel = tig < 2 ? 0x5410u : 0x7632u;
#pragma unroll
    for (int ks = 0; ks < KS; ++ks) {
#pragma unroll
      for (int rg = 0; rg < 2; ++rg) {
        const uint32_t w = e2(xa[ks][rg]) | e2(xa[ks][rg + 2]) << 16;
        const uint32_t lo = __shfl_sync(0xFFFFFFFFu, w, src), hi = __shfl_sync(0xFFFFFFFFu, w, src | 1);
        xa8[ks >> 1][2 * (ks & 1) + rg] = __byte_perm(lo, hi, sel);
      }
    }
  }
  // e4m3 B fragments, pairTransition8hK's: rows n = 8 nt + (lane & 7) at bytes 64 k2 + 16 (lane >> 3), swx8 - {b0, b1} of k32
  // block 2 k2, then of 2 k2 + 1
  const uint32_t bLane8 = (uint32_t)(lane & 7) * 128u + ((uint32_t)((lane >> 3) ^ (lane & 7)) << 4);
#pragma unroll 1
  for (int s = 0; s < 3; ++s) {
    advance(NG + s);
    const uint32_t st = sb + (uint32_t)((NG + s) & 1) * ST;
    // q, k or v: two 64-column halves of the quarter, 32 e4m3 MMAs each
    const __half2 iv = __float2half2_rn(s == 0 ? inv0 : (s == 1 ? inv1 : inv2));
#pragma unroll 1
    for (int hf = 0; hf < 2; ++hf) {
      const uint32_t sub = st + (uint32_t)hf * 8192u;
      uint32_t acc[8][2];
#pragma unroll
      for (int t = 0; t < 8; ++t) { acc[t][0] = acc[t][1] = 0u; }
      uint32_t f[2][4];
      ldsm4(f[0], sub + bLane8);
#pragma unroll
      for (int k2 = 0; k2 < 2; ++k2) {
#pragma unroll
        for (int nt = 0; nt < 8; ++nt) {
          const int cur = (k2 * 8 + nt) & 1;
          if (nt + 1 < 8) {
            ldsm4(f[cur ^ 1], sub + (uint32_t)(nt + 1) * 1024u + (bLane8 ^ ((uint32_t)k2 << 6)));
          } else if (k2 + 1 < 2) {
            ldsm4(f[cur ^ 1], sub + (bLane8 ^ ((uint32_t)(k2 + 1) << 6)));
          }
          mma8h(acc[nt], xa8[2 * k2], f[cur][0], f[cur][1]);
          mma8h(acc[nt], xa8[2 * k2 + 1], f[cur][2], f[cur][3]);
        }
      }
      emit(acc, s, hf * 64, iv);
    }
  }
  if (__any_sync(0xFFFFFFFFu, ovf) && lane == 0 && pvOvf) atomicExch(pvOvf, 1u);
#else
  (void)pair; (void)lnScale; (void)lnOffset; (void)W8; (void)Wq; (void)inv0; (void)inv1; (void)inv2; (void)out; (void)n; (void)q0;
  (void)rows; (void)tr; (void)Wb; (void)bias; (void)heads; (void)stride; (void)swap; (void)kv8; (void)vt8; (void)wlo; (void)wRows; (void)steps;
  (void)pvOvf; (void)q8s;
#endif
}

// f16 [128 k][512 n] -> e4m3 [384 n][128 k] at the quarters' scales (q, k, v; the gate stays f16)
__global__ void gin8hQuantK(const half* __restrict__ Wq, uint8_t* __restrict__ W8, float s0, float s1, float s2) {
#if GIN8H12_DEVICE
  const int t = (int)(blockIdx.x * blockDim.x + threadIdx.x);
  if (t >= 384 * 128) return;
  const int nn = t >> 7, k = t & 127, q = nn >> 7;
  const float s = q == 0 ? s0 : (q == 1 ? s1 : s2);
  W8[t] = (uint8_t)__nv_cvt_float_to_fp8(__half2float(Wq[(size_t)k * 512 + nn]) * s, __NV_SATFINITE, __NV_E4M3);
#else
  (void)Wq; (void)W8; (void)s0; (void)s1; (void)s2;
#endif
}

bool ready(int cc) {
  const auto one = [cc](auto k) {
    cudaFuncAttributes a{};
    if (cudaFuncGetAttributes(&a, k) != cudaSuccess) { (void)cudaGetLastError(); return false; }
    const bool okArch = cc == 89 ? (LF_GRIDIN8H_SM89 && ((__CUDACC_VER_MAJOR__ * 100 + __CUDACC_VER_MINOR__) >= 1208) && a.ptxVersion == 89) : (LF_GRIDIN8H_SM12 && a.ptxVersion >= 120);
    if (okArch &&
        cudaFuncSetAttribute(k, cudaFuncAttributeMaxDynamicSharedMemorySize, (int)SMEM) == cudaSuccess) return true;
    (void)cudaGetLastError();
    return false;
  };
  return one(gridIn8hSm12K<P16, false>) && one(gridIn8hSm12K<float, false>) && one(gridIn8hSm12K<P16, true>) && one(gridIn8hSm12K<float, true>);
}
void quantize(const half* Wq, uint8_t* W8, const int kq[3], cudaStream_t stream) {
  gin8hQuantK<<<192, 256, 0, stream>>>(Wq, W8, ldexpf(1.f, kq[0]), ldexpf(1.f, kq[1]), ldexpf(1.f, kq[2]));
}
void launch(bool pairBf16, const float* pair, const float* lnScale, const float* lnOffset, const uint8_t* W8, const half* Wq,
            const float inv[3], half* out, int n, size_t q0, size_t rows, bool tr, const half* Wb, half* bias, int heads,
            int stride, bool swap, uint8_t* kv8, uint8_t* vt8, size_t wlo, size_t wRows, bool noGate, unsigned* pvOvf,
            float q8s, cudaStream_t stream) {
  if (rows == 0) return;
  const unsigned blocks = vt8 ? (unsigned)((rows / n * (((size_t)n + 15) / 16) + 7) / 8) : (unsigned)((rows + 127) / 128);
  const int steps = noGate ? 3 : 5;
  const auto go = [&](auto k) {
    k<<<blocks, 256, SMEM, stream>>>(pair, lnScale, lnOffset, W8, Wq, inv[0], inv[1], inv[2], out, n, (unsigned)q0, (unsigned)rows,
        tr, Wb, bias, heads, stride, swap, kv8, vt8, (unsigned)wlo, (unsigned)wRows, steps, pvOvf, q8s);
  };
  if (pairBf16) { if (vt8) go(gridIn8hSm12K<P16, true>); else go(gridIn8hSm12K<P16, false>); }
  else { if (vt8) go(gridIn8hSm12K<float, true>); else go(gridIn8hSm12K<float, false>); }
}
}  // namespace gin8h12
#endif
