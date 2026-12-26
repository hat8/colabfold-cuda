// gin256.cuh - the grid attention's input projection at 256 channels on Hopper (sm_90a), an FP8 form: Protenix-2's and Chai-1's.
// gin90's contract (out[row][NQ] = LN(pair row) Wq for the window's rows, f16, the gate's bias on its quarter; with `bias` the pair
// bias LN(pair) Wb times log2 e into the flash kernel's [h][i][stride] layout; the column direction's rows read transposed where
// they lie) - in place of a LayerNorm pass that writes the normed pair, a bias-layout pass, a transposed gather, cuBLAS's GEMM and
// a gate-bias pass. The idea is the A100 branch's (gridi8.cuh).
//
// The kernel is ESMFold2's transition's front half (ef2/src/pair90.cuh, whose helpers these are), its W8 form: a 128-row tile
// LayerNormed into a shared e4m3 tile (x16) by two warpgroups, the weight e4m3 streamed a 64-column block a ring slot by a third,
// m64n64k32 chains with both operands in shared memory - two blocks in flight, one's staging and TMA store under the next one's
// products. 🔴 f16 it LOST to the path it replaces (dev/af3.md): a 128-row tile takes the whole weight through the ring, and at
// 32 KB a block that stream - not the products - was two thirds of the kernel. e4m3 is half the bytes and half the products.
// The pair bias is a seventeenth block of the same products (its heads the block's first columns): exact f32 dot
// products in the LayerNorm's registers were tried and cost as much as the rest of the kernel.
#pragma once

namespace tri90 {
constexpr int Q_SLOT = 32768, Q_NSLOT = 4, Q_STAGE = NCWG * 2 * 16384, Q_HEADS = 16;
constexpr int Q_SMEM = T_BM * CZ + Q_NSLOT * Q_SLOT + Q_STAGE + 2 * CZ * 4 + 128;
static_assert(Q_SMEM <= 232448, "gin256 shared memory");
struct QParams {
  CUtensorMap tm_w;          // Wq K-major e4m3 [NQ + 128 (n)][CZ (k)], the bias heads' 16 rows after NQ: box {128, 128, 1}, 128B swizzle
  float inv;                 // 1 / (16 x Wq's scale)
  float invQ, invK;          // K8Q8: inv * (scale * LOG2E / 4) for Q, inv * 4 for K
  float invV;                // inv times the scale the attention wants its values at (flash90.cuh's GATE_OUT.vScale)
  CUtensorMap tm_o;          // out f16 [window rows][NQ]: box {64, 64, 1}, 128B swizzle (two 64-col halves per 128-col block)
  CUtensorMap tm_o8;         // K8Q8: out bytes [window rows][2 * NQ]: box {128, 64, 1}, 128B swizzle (Q, K, G e4m3 blocks)
  const __nv_bfloat16* pair; const float* gamma; const float* beta; const float* qb; half* bias;
  size_t q0, rows, wRows;
  int n, heads, stride, tiles, nblk, gate0; bool tr, swap;
  // PACK (flash90_d64v8_tu.cu reads it): keys and values not beside q and the gate but in blocks of their own, a block the 64 keys of
  // two rows and one head: [2 rows][64 keys][64] e4m3 keys, 64 B swizzled, then the two rows' transposed e4m3 values / 16, eight
  // channels (512 B) of a row in turn. A tile's 128 rows are then two rows' 64-key pieces, padded where a row ends.
  uint8_t* kvPack;
  CUtensorMap tm_vt;
};

#if LF_TRI90
T90_DEVI void bulk_store_q(uint64_t d, uint32_t s, uint32_t bytes) {
  asm volatile("cp.async.bulk.global.shared::cta.bulk_group [%0], [%1], %2;\n" :: "l"(d), "r"(s), "r"(bytes) : "memory");
}
T90_DEVI void sts32q(uint32_t a, uint32_t v) { asm volatile("st.shared.b32 [%0], %1;\n" :: "r"(a), "r"(v) : "memory"); }
T90_DEVI uint32_t cvt_e4x2_q(float a, float b) {
  uint16_t e;
  asm("cvt.rn.satfinite.e4m3x2.f32 %0, %1, %2;\n" : "=h"(e) : "f"(b), "f"(a));
  return (uint32_t)e;
}
template <int OFFA, int OFFB>
T90_DEVI void mma64n128_z(float (&d)[64], uint32_t alo, uint32_t ahi, uint32_t blo, uint32_t bhi) {
  asm volatile(
    "{\n.reg .b32 la, lb;\n.reg .b64 da, db;\nadd.u32 la, %64, %68;\nadd.u32 lb, %66, %69;\n"
    "mov.b64 da, {la, %65};\nmov.b64 db, {lb, %67};\n"
    "wgmma.mma_async.sync.aligned.m64n128k32.f32.e4m3.e4m3 "
    "{%0, %1, %2, %3, %4, %5, %6, %7, %8, %9, %10, %11, %12, %13, %14, %15, "
    "%16, %17, %18, %19, %20, %21, %22, %23, %24, %25, %26, %27, %28, %29, %30, %31, "
    "%32, %33, %34, %35, %36, %37, %38, %39, %40, %41, %42, %43, %44, %45, %46, %47, "
    "%48, %49, %50, %51, %52, %53, %54, %55, %56, %57, %58, %59, %60, %61, %62, %63}, da, db, 0, 1, 1;\n}\n"
    : "=f"(d[0]), "=f"(d[1]), "=f"(d[2]), "=f"(d[3]), "=f"(d[4]), "=f"(d[5]), "=f"(d[6]), "=f"(d[7]),
      "=f"(d[8]), "=f"(d[9]), "=f"(d[10]), "=f"(d[11]), "=f"(d[12]), "=f"(d[13]), "=f"(d[14]), "=f"(d[15]),
      "=f"(d[16]), "=f"(d[17]), "=f"(d[18]), "=f"(d[19]), "=f"(d[20]), "=f"(d[21]), "=f"(d[22]), "=f"(d[23]),
      "=f"(d[24]), "=f"(d[25]), "=f"(d[26]), "=f"(d[27]), "=f"(d[28]), "=f"(d[29]), "=f"(d[30]), "=f"(d[31]),
      "=f"(d[32]), "=f"(d[33]), "=f"(d[34]), "=f"(d[35]), "=f"(d[36]), "=f"(d[37]), "=f"(d[38]), "=f"(d[39]),
      "=f"(d[40]), "=f"(d[41]), "=f"(d[42]), "=f"(d[43]), "=f"(d[44]), "=f"(d[45]), "=f"(d[46]), "=f"(d[47]),
      "=f"(d[48]), "=f"(d[49]), "=f"(d[50]), "=f"(d[51]), "=f"(d[52]), "=f"(d[53]), "=f"(d[54]), "=f"(d[55]),
      "=f"(d[56]), "=f"(d[57]), "=f"(d[58]), "=f"(d[59]), "=f"(d[60]), "=f"(d[61]), "=f"(d[62]), "=f"(d[63])
    : "r"(alo), "r"(ahi), "r"(blo), "r"(bhi), "n"(OFFA >> 4), "n"(OFFB >> 4));
}
template <int OFFA, int OFFB>
T90_DEVI void mma64n128_a(float (&d)[64], uint32_t alo, uint32_t ahi, uint32_t blo, uint32_t bhi) {
  asm volatile(
    "{\n.reg .b32 la, lb;\n.reg .b64 da, db;\nadd.u32 la, %64, %68;\nadd.u32 lb, %66, %69;\n"
    "mov.b64 da, {la, %65};\nmov.b64 db, {lb, %67};\n"
    "wgmma.mma_async.sync.aligned.m64n128k32.f32.e4m3.e4m3 "
    "{%0, %1, %2, %3, %4, %5, %6, %7, %8, %9, %10, %11, %12, %13, %14, %15, "
    "%16, %17, %18, %19, %20, %21, %22, %23, %24, %25, %26, %27, %28, %29, %30, %31, "
    "%32, %33, %34, %35, %36, %37, %38, %39, %40, %41, %42, %43, %44, %45, %46, %47, "
    "%48, %49, %50, %51, %52, %53, %54, %55, %56, %57, %58, %59, %60, %61, %62, %63}, da, db, 1, 1, 1;\n}\n"
    : "+f"(d[0]), "+f"(d[1]), "+f"(d[2]), "+f"(d[3]), "+f"(d[4]), "+f"(d[5]), "+f"(d[6]), "+f"(d[7]),
      "+f"(d[8]), "+f"(d[9]), "+f"(d[10]), "+f"(d[11]), "+f"(d[12]), "+f"(d[13]), "+f"(d[14]), "+f"(d[15]),
      "+f"(d[16]), "+f"(d[17]), "+f"(d[18]), "+f"(d[19]), "+f"(d[20]), "+f"(d[21]), "+f"(d[22]), "+f"(d[23]),
      "+f"(d[24]), "+f"(d[25]), "+f"(d[26]), "+f"(d[27]), "+f"(d[28]), "+f"(d[29]), "+f"(d[30]), "+f"(d[31]),
      "+f"(d[32]), "+f"(d[33]), "+f"(d[34]), "+f"(d[35]), "+f"(d[36]), "+f"(d[37]), "+f"(d[38]), "+f"(d[39]),
      "+f"(d[40]), "+f"(d[41]), "+f"(d[42]), "+f"(d[43]), "+f"(d[44]), "+f"(d[45]), "+f"(d[46]), "+f"(d[47]),
      "+f"(d[48]), "+f"(d[49]), "+f"(d[50]), "+f"(d[51]), "+f"(d[52]), "+f"(d[53]), "+f"(d[54]), "+f"(d[55]),
      "+f"(d[56]), "+f"(d[57]), "+f"(d[58]), "+f"(d[59]), "+f"(d[60]), "+f"(d[61]), "+f"(d[62]), "+f"(d[63])
    : "r"(alo), "r"(ahi), "r"(blo), "r"(bhi), "n"(OFFA >> 4), "n"(OFFB >> 4));
}
T90_DEVI void chainSS8Z128(float (&acc)[64], uint64_t da, uint64_t db) {
  const uint32_t alo = (uint32_t)da, ahi = (uint32_t)(da >> 32), blo = (uint32_t)db, bhi = (uint32_t)(db >> 32);
  mma64n128_z<0, 0>(acc, alo, ahi, blo, bhi);
  mma64n128_a<32, 32>(acc, alo, ahi, blo, bhi);
  mma64n128_a<64, 64>(acc, alo, ahi, blo, bhi);
  mma64n128_a<96, 96>(acc, alo, ahi, blo, bhi);
  mma64n128_a<16384, 16384>(acc, alo, ahi, blo, bhi);
  mma64n128_a<16384 + 32, 16384 + 32>(acc, alo, ahi, blo, bhi);
  mma64n128_a<16384 + 64, 16384 + 64>(acc, alo, ahi, blo, bhi);
  mma64n128_a<16384 + 96, 16384 + 96>(acc, alo, ahi, blo, bhi);
}
#endif

template <int NB, bool K8Q8 = false, bool PACK = false>
__global__ void __launch_bounds__(NTHR, 1) gin256K(const __grid_constant__ QParams p) {
#if LF_TRI90
  extern __shared__ __align__(1024) uint8_t smem[];
  uint8_t* sX = smem;                                     // [128 rows][256] e4m3 as 2 slabs of [128 rows][128 ch], 128-byte swizzled rows
  uint8_t* sW = sX + T_BM * CZ;                           // the ring: a slot a block's [128 n][256 k] bytes, 2 k-chunks of 16 KB
  uint8_t* sStage = sW + Q_NSLOT * Q_SLOT;                // a consumer warpgroup's two [64 rows][128 columns] f16 (or e4m3) stage slots
  float* sG = reinterpret_cast<float*>(sStage + Q_STAGE);
  float* sB = sG + CZ;
  uint64_t* bars = reinterpret_cast<uint64_t*>(sB + CZ);
  uint64_t *wFull = bars, *wEmpty = bars + Q_NSLOT;
  const int tid = threadIdx.x, warp = tid >> 5, lane = tid & 31;
  const int wg = __shfl_sync(0xffffffffu, tid >> 7, 0);
  const int nIter = (p.tiles - (int)blockIdx.x + (int)gridDim.x - 1) / (int)gridDim.x;
  for (int i = tid; i < CZ; i += NTHR) { sG[i] = 16.f * p.gamma[i]; sB[i] = 16.f * p.beta[i]; }
  if (tid == 0) {
    for (int s = 0; s < Q_NSLOT; ++s) { mbar_init(wFull + s, 1); mbar_init(wEmpty + s, 4 * NCWG); }
    fence_barrier_init();
    prefetch_map(&p.tm_w); prefetch_map(&p.tm_o);
    if constexpr (K8Q8) prefetch_map(&p.tm_o8);
  }
  __syncthreads();
  if (wg == 0) {                                          // ---- producer: a 128-col block a slot for every tile in the window
    setmaxnreg_dec<24>();
    if (warp == 0 && lane == 0) {
      uint32_t w = 0;
      for (int t = 0; t < nIter; ++t) {
        const size_t row0 = ((size_t)blockIdx.x + (size_t)t * gridDim.x) * T_BM;
        const int b0 = row0 < p.wRows ? 0 : NB, b1 = p.bias ? NB + 1 : NB;
        for (int b = b0; b < b1; ++b, ++w) {
          const int s = w % Q_NSLOT; const uint32_t u = w / Q_NSLOT;
          if (u > 0) mbar_wait(wEmpty + s, (u - 1) & 1);
          mbar_expect(wFull + s, Q_SLOT);
          for (int kc = 0; kc < 2; ++kc) tma_load_3d(sW + s * Q_SLOT + kc * 16384, &p.tm_w, wFull + s, 128 * kc, 128 * b, 0);
        }
      }
    }
    __syncwarp();
    return;
  }
  setmaxnreg_inc<240>();
  const int cw = wg - 1, wiw = warp & 3, g = lane >> 2, q = lane & 3;
  const uint32_t sX_u = smem_u32(sX), sW_u = smem_u32(sW);
  const uint64_t dxa = smem_desc(sX_u + (uint32_t)(cw * 8192));
  const int bar = 1 + cw;
  const bool elect = wiw == 0 && lane == 0;
  const unsigned n = (unsigned)p.n;
  const int l16 = lane & 15, half_ = lane >> 4;
  uint32_t w = 0, eb = 0;
  uint4 raw[8][2];
  const unsigned KT = (n + 63u) / 64u;                    // (PACK: a warpgroup's 64 rows are keys [64 kt, 64 kt + 64) of row prow)
  auto loadRaw = [&](int t) {
    const size_t base = ((size_t)blockIdx.x + (size_t)t * gridDim.x) * T_BM + 64 * cw + 16 * wiw;
#pragma unroll
    for (int u = 0; u < 8; ++u) {
      const size_t qq = base + 2 * u + half_;
      size_t src = p.q0 + qq;
      if constexpr (PACK) {
        const unsigned wt = (unsigned)(qq >> 6), prow = wt / KT, tok = (wt - prow * KT) * 64u + (unsigned)(qq & 63);
        const uint4* rp = reinterpret_cast<const uint4*>(p.pair + (p.tr ? (size_t)tok * n + prow : (size_t)prow * n + tok) * CZ + 16 * l16);
        const bool ok = tok < n && prow < n;
        raw[u][0] = ok ? rp[0] : make_uint4(0u, 0u, 0u, 0u); raw[u][1] = ok ? rp[1] : make_uint4(0u, 0u, 0u, 0u);
        continue;
      }
      if (p.tr) { const unsigned U = (unsigned)src, a = U / n; src = (size_t)(U - a * n) * n + a; }
      const uint4* rp = reinterpret_cast<const uint4*>(p.pair + src * CZ + 16 * l16);
      const bool ok = qq < p.rows;
      raw[u][0] = ok ? rp[0] : make_uint4(0u, 0u, 0u, 0u); raw[u][1] = ok ? rp[1] : make_uint4(0u, 0u, 0u, 0u);
    }
  };
  loadRaw(0);
  for (int t = 0; t < nIter; ++t) {
    const size_t row0 = ((size_t)blockIdx.x + (size_t)t * gridDim.x) * T_BM;
    const size_t wg0 = row0 + 64 * cw;
    const unsigned wt = (unsigned)(wg0 >> 6), prow = PACK ? wt / KT : 0u, kt = PACK ? wt - prow * KT : 0u;
    if (t > 0) named_bar_sync(bar, 128);
    {
      float gm[16], bt[16];
#pragma unroll
      for (int e = 0; e < 16; e += 2) {
        const float2 gv = lds64f(smem_u32(sG) + 4u * (uint32_t)(16 * l16 + e));
        const float2 bv = lds64f(smem_u32(sB) + 4u * (uint32_t)(16 * l16 + e));
        gm[e] = gv.x; gm[e + 1] = gv.y; bt[e] = bv.x; bt[e + 1] = bv.y;
      }
#pragma unroll
      for (int u = 0; u < 8; ++u) {
        float v[16];
#pragma unroll
        for (int hh = 0; hh < 2; ++hh) {
          const uint4 x = raw[u][hh];
          v[8 * hh + 0] = bflo(x.x); v[8 * hh + 1] = bfhi(x.x); v[8 * hh + 2] = bflo(x.y); v[8 * hh + 3] = bfhi(x.y);
          v[8 * hh + 4] = bflo(x.z); v[8 * hh + 5] = bfhi(x.z); v[8 * hh + 6] = bflo(x.w); v[8 * hh + 7] = bfhi(x.w);
        }
        float s = 0.f;
#pragma unroll
        for (int e = 0; e < 16; ++e) s += v[e];
#pragma unroll
        for (int o = 8; o; o >>= 1) s += __shfl_xor_sync(0xffffffffu, s, o);
        const float mean = s * (1.f / CZ);
        float ss = 0.f;
#pragma unroll
        for (int e = 0; e < 16; ++e) { const float d = v[e] - mean; ss = fmaf(d, d, ss); }
#pragma unroll
        for (int o = 8; o; o >>= 1) ss += __shfl_xor_sync(0xffffffffu, ss, o);
        const float r = rsqrtf_(ss * (1.f / CZ) + 1e-5f);
        uint32_t e8[8];
#pragma unroll
        for (int e = 0; e < 8; ++e) {
          e8[e] = cvt_e4x2_q(fmaf((v[2 * e] - mean) * r, gm[2 * e], bt[2 * e]),
                             fmaf((v[2 * e + 1] - mean) * r, gm[2 * e + 1], bt[2 * e + 1]));
        }
        uint4 h8;
        h8.x = e8[0] | (e8[1] << 16); h8.y = e8[2] | (e8[3] << 16);
        h8.z = e8[4] | (e8[5] << 16); h8.w = e8[6] | (e8[7] << 16);
        const int trow = 64 * cw + 16 * wiw + 2 * u + half_;
        sts128(sX_u + (uint32_t)(l16 >> 3) * 16384u + swz128((uint32_t)trow, (uint32_t)((l16 & 7) * 16)), h8);
      }
    }
    fence_proxy_async();
    named_bar_sync(bar, 128);
    if (t + 1 < nIter) loadRaw(t + 1);
    // ---- q, k, v and the gate, 128 columns a block (m64n128k32, =f on SD=0 -> zero C7514 serialization)
    {
      auto issue = [&](float (&acc)[64], uint32_t wi) {
        const int s = wi % Q_NSLOT; mbar_wait(wFull + s, (wi / Q_NSLOT) & 1);
        wgmma_fence();
        chainSS8Z128(acc, dxa, smem_desc(sW_u + s * Q_SLOT));
        wgmma_commit();
      };
      auto release = [&](uint32_t wi) { __syncwarp(); if (lane == 0) mbar_arrive(wEmpty + wi % Q_NSLOT); };
      auto epilogue8 = [&](float (&acc)[64], int b, auto isGTag) {
        constexpr bool IS_G = decltype(isGTag)::value;
        fence_regs(acc);
        // Two 16 KB stage slots in turn: wait_group.read 0 after stsm_x4 drains the OTHER slot's store while
        // overlapping it with this block's wgmma + stsm_x4; this slot's previous store already drained one block ago.
        uint8_t* sbuf = sStage + cw * 32768 + (eb & 1) * 16384;
        ++eb;
        const uint32_t sb_u = smem_u32(sbuf);
        const bool isK = !IS_G && (b >= NB / 4);
        const float sc = IS_G ? (p.inv * 16.f) : (isK ? p.invK : p.invQ);
        // The two register pairs are adjacent bytes in output order (H100A 081b0ca).
        const int mtx = lane >> 3, srow = 16 * wiw + (lane & 7) + 8 * (mtx & 1);
        const uint32_t sw = (uint32_t)(srow & 7);
#pragma unroll
        for (int h = 0; h < 2; ++h) {
          uint32_t pA[4], pB[4];
#pragma unroll
          for (int c = 0; c < 8; c += 2) {
            const int c0 = h * 8 + c;
            float b0 = 0.f, b1 = 0.f, b2 = 0.f, b3 = 0.f;
            if constexpr (IS_G) {
              if (p.qb) {
                const float4 bv = *reinterpret_cast<const float4*>(p.qb + (128 * b - p.gate0) + 8 * c0 + 4 * q);
                b0 = bv.x * 16.f; b1 = bv.y * 16.f; b2 = bv.z * 16.f; b3 = bv.w * 16.f;
              }
            }
            const uint32_t eA0 = cvt_e4x2_q(fmaf(acc[4 * c0], sc, b0), fmaf(acc[4 * c0 + 1], sc, b1));
            const uint32_t eB0 = cvt_e4x2_q(fmaf(acc[4 * c0 + 2], sc, b0), fmaf(acc[4 * c0 + 3], sc, b1));
            const uint32_t eA1 = cvt_e4x2_q(fmaf(acc[4 * (c0 + 1)], sc, b2), fmaf(acc[4 * (c0 + 1) + 1], sc, b3));
            const uint32_t eB1 = cvt_e4x2_q(fmaf(acc[4 * (c0 + 1) + 2], sc, b2), fmaf(acc[4 * (c0 + 1) + 3], sc, b3));
            pA[c >> 1] = eA0 | (eA1 << 16);
            pB[c >> 1] = eB0 | (eB1 << 16);
          }
#pragma unroll
          for (int c2 = 0; c2 < 2; ++c2) {
            const uint32_t gran = (uint32_t)(4 * h + 2 * c2 + (mtx >> 1));
            const uint32_t at = PACK && isK ? (uint32_t)(h * 4096 + srow * 64) + (((gran & 3u) ^ ((uint32_t)(srow >> 1) & 3u)) << 4)
                                            : (uint32_t)srow * 128u + ((gran ^ sw) << 4);
            stsm_x4(sb_u + at,
                    pA[2 * c2], pB[2 * c2], pA[2 * c2 + 1], pB[2 * c2 + 1]);
          }
        }
        fence_proxy_async();
        if (elect) asm volatile("cp.async.bulk.wait_group.read 0;\n" ::: "memory");
        named_bar_sync(bar, 128);
        if constexpr (PACK) {
          if (elect) {
            if (!isK) tma_store_3d(&p.tm_o8, sbuf, IS_G ? NB * 32 + 128 * (b - 3 * NB / 4) : 128 * b, (int)(kt * 64u), (int)prow);
            else if (prow < n) {
              const uint64_t d = (uint64_t)(p.kvPack + (((size_t)(prow >> 1) * KT + kt) * p.heads + 2 * (b - NB / 4)) * 16384u + (prow & 1u) * 4096u);
              bulk_store_q(d, sb_u, 4096u); bulk_store_q(d + 16384u, sb_u + 4096u, 4096u);
            }
            tma_commit();
          }
          return;
        }
        const int col8 = IS_G ? (3 * NB * 64 + 128 * (b - 3 * NB / 4)) : (isK ? (NB * 64 + 128 * (b - NB / 4)) : (128 * b));
        if (elect) { tma_store_3d(&p.tm_o8, sbuf, col8, (int)wg0, 0); tma_commit(); }
      };
      // (PACK) two heads' values, 64 channels x 64 keys each as 64 B swizzled rows, the keys in the order a register fragment of 8-bit
      // weights holds them (0 1 8 9 2 3 10 11 ... of each 16), as ginw90K256 writes its 32-wide heads'
      auto epilogueV = [&](float (&acc)[64], int b) {
        fence_regs(acc);
        uint8_t* sbuf = sStage + cw * 32768 + (eb & 1) * 16384;
        ++eb;
        const uint32_t sb_u = smem_u32(sbuf), kOff = (uint32_t)(16 * wiw + 4 * (g >> 1));
#pragma unroll
        for (int c = 0; c < 16; ++c) {
          const uint32_t v = cvt_e4x2_q(acc[4 * c] * p.invV, acc[4 * c + 1] * p.invV) | (cvt_e4x2_q(acc[4 * c + 2] * p.invV, acc[4 * c + 3] * p.invV) << 16);
          const uint32_t o = __shfl_xor_sync(0xffffffffu, v, 4);
          const uint32_t u = (g & 1) ? __byte_perm(o, v, 0x7351u) : __byte_perm(v, o, 0x6240u);
          const uint32_t chan = (uint32_t)(8 * c + 2 * q + (g & 1));
          sts32q(sb_u + chan * 64u + (kOff ^ (((chan >> 1) & 3u) << 4)), u);
        }
        fence_proxy_async();
        if (elect) asm volatile("cp.async.bulk.wait_group.read 0;\n" ::: "memory");
        named_bar_sync(bar, 128);
        if (elect) {
          tma_store_3d(&p.tm_vt, sbuf, (int)((prow & 1u) * 128u), 0, (int)(((prow >> 1) * KT + kt) * (unsigned)p.heads) + 2 * (b - NB / 2));
          tma_commit();
        }
      };
      auto epilogue16 = [&](float (&acc)[64], int b, auto checkGateTag) {
        constexpr bool CHECK_GATE = decltype(checkGateTag)::value;
        fence_regs(acc);
        uint8_t* sbuf = sStage + cw * 32768 + (eb & 1) * 16384;
        ++eb;
        const uint32_t sb_u = smem_u32(sbuf);
        const bool gate = CHECK_GATE && p.qb && 128 * b >= p.gate0;
        const float inv = 2 * b >= NB && 128 * b < p.gate0 ? p.invV : p.inv;
        const int mtx = lane >> 3, srow = 16 * wiw + (lane & 7) + 8 * (mtx & 1);
#pragma unroll
        for (int h = 0; h < 2; ++h) {
          uint32_t hA[8], hB[8];
#pragma unroll
          for (int c = 0; c < 8; ++c) {
            const int c0 = h * 8 + c;
            float b0 = 0.f, b1 = 0.f;
            if constexpr (CHECK_GATE) {
              if (gate) {
                const float2 bv = *reinterpret_cast<const float2*>(p.qb + (128 * b - p.gate0) + 8 * c0 + 2 * q);
                b0 = bv.x; b1 = bv.y;
              }
            }
            hA[c] = pack_h2(fmaf(acc[4 * c0], inv, b0), fmaf(acc[4 * c0 + 1], inv, b1));
            hB[c] = pack_h2(fmaf(acc[4 * c0 + 2], inv, b0), fmaf(acc[4 * c0 + 3], inv, b1));
          }
#pragma unroll
          for (int c2 = 0; c2 < 4; ++c2) {
            const uint32_t gran = (uint32_t)(2 * c2 + (mtx >> 1));
            stsm_x4(sb_u + (uint32_t)(h * 8192) + (uint32_t)srow * 128u + ((gran ^ (uint32_t)(srow & 7)) << 4),
                    hA[2 * c2], hB[2 * c2], hA[2 * c2 + 1], hB[2 * c2 + 1]);
          }
        }
        fence_proxy_async();
        if (elect) asm volatile("cp.async.bulk.wait_group.read 0;\n" ::: "memory");
        named_bar_sync(bar, 128);
        if (elect) {
          tma_store_3d(&p.tm_o, sbuf, 128 * b, (int)wg0, 0);
          tma_store_3d(&p.tm_o, sbuf + 8192, 128 * b + 64, (int)wg0, 0);
          tma_commit();
        }
      };
      auto storeBias = [&](float (&acc)[64]) {
        fence_regs(acc);
#pragma unroll
        for (int rr = 0; rr < 2; ++rr) {
          const size_t row = wg0 + 16 * wiw + g + 8 * rr;
          const unsigned tok = kt * 64u + 16u * wiw + g + 8u * rr;
          if (PACK ? tok >= n || prow >= n : row >= p.rows) continue;
          const unsigned Q = (unsigned)(p.q0 + row), qa = PACK ? prow : Q / n, qb_ = PACK ? tok : Q - qa * n;
          const unsigned a = p.tr ? qb_ : qa, b_ = p.tr ? qa : qb_;
          const size_t i = p.swap ? b_ : a, jj = p.swap ? a : b_;
#pragma unroll
          for (int c = 0; c < 2; ++c) {
#pragma unroll
            for (int e = 0; e < 2; ++e) {
              const int h = 8 * c + 2 * q + e;
              if (h < p.heads) { p.bias[((size_t)h * n + i) * p.stride + jj] = __float2half(1.4426950408889634f * p.inv * acc[4 * c + 2 * rr + e]); }
            }
          }
        }
      };
      float acc0[64], acc1[64];
      auto values = [&](float (&acc)[64], int b) { if constexpr (PACK) epilogueV(acc, b); else epilogue16(acc, b, std::false_type{}); };
      if (row0 < p.wRows) {
        issue(acc0, w);
        if constexpr (K8Q8) {
          if constexpr (NB == 4) {
            issue(acc1, w + 1); wgmma_wait1(); release(w); epilogue8(acc0, 0, std::false_type{});
            issue(acc0, w + 2); wgmma_wait1(); release(w + 1); epilogue8(acc1, 1, std::false_type{});
            issue(acc1, w + 3); wgmma_wait1(); release(w + 2); values(acc0, 2);
            w += 2;
          } else {
            issue(acc1, w + 1); wgmma_wait1(); release(w); epilogue8(acc0, 0, std::false_type{});
            issue(acc0, w + 2); wgmma_wait1(); release(w + 1); epilogue8(acc1, 1, std::false_type{});
            issue(acc1, w + 3); wgmma_wait1(); release(w + 2); epilogue8(acc0, 2, std::false_type{});
            issue(acc0, w + 4); wgmma_wait1(); release(w + 3); epilogue8(acc1, 3, std::false_type{});
            issue(acc1, w + 5); wgmma_wait1(); release(w + 4); values(acc0, 4);
            issue(acc0, w + 6); wgmma_wait1(); release(w + 5); values(acc1, 5);
            issue(acc1, w + 7); wgmma_wait1(); release(w + 6); epilogue8(acc0, 6, std::true_type{});
            w += 6;
          }
          if (p.bias) {
            issue(acc0, w + 2);
            wgmma_wait1(); release(w + 1); epilogue8(acc1, NB - 1, std::true_type{});
            wgmma_wait0(); release(w + 2); w += 3;
            storeBias(acc0);
          } else {
            wgmma_wait0(); release(w + 1); epilogue8(acc1, NB - 1, std::true_type{});
            w += 2;
          }
        } else {
          if constexpr (NB == 4) {
            issue(acc1, w + 1); wgmma_wait1(); release(w); epilogue16(acc0, 0, std::false_type{});
            issue(acc0, w + 2); wgmma_wait1(); release(w + 1); epilogue16(acc1, 1, std::false_type{});
            issue(acc1, w + 3); wgmma_wait1(); release(w + 2); epilogue16(acc0, 2, std::false_type{});
            w += 2;
          } else {
            issue(acc1, w + 1); wgmma_wait1(); release(w); epilogue16(acc0, 0, std::false_type{});
            issue(acc0, w + 2); wgmma_wait1(); release(w + 1); epilogue16(acc1, 1, std::false_type{});
            issue(acc1, w + 3); wgmma_wait1(); release(w + 2); epilogue16(acc0, 2, std::false_type{});
            issue(acc0, w + 4); wgmma_wait1(); release(w + 3); epilogue16(acc1, 3, std::false_type{});
            issue(acc1, w + 5); wgmma_wait1(); release(w + 4); epilogue16(acc0, 4, std::false_type{});
            issue(acc0, w + 6); wgmma_wait1(); release(w + 5); epilogue16(acc1, 5, std::false_type{});
            issue(acc1, w + 7); wgmma_wait1(); release(w + 6); epilogue16(acc0, 6, std::true_type{});
            w += 6;
          }
          if (p.bias) {
            issue(acc0, w + 2);
            wgmma_wait1(); release(w + 1); epilogue16(acc1, NB - 1, std::true_type{});
            wgmma_wait0(); release(w + 2); w += 3;
            storeBias(acc0);
          } else {
            wgmma_wait0(); release(w + 1); epilogue16(acc1, NB - 1, std::true_type{});
            w += 2;
          }
        }
      } else if (p.bias) {
        issue(acc0, w); wgmma_wait0(); release(w); ++w;
        storeBias(acc0);
      }
    }
  }
  if (elect) tma_wait_all();
#else
  if (threadIdx.x == 0) __trap();
#endif
}

// A WGMMA lane owns two columns in each group of eight. For byte outputs,
// give it four consecutive channels across two such groups (H100A 081b0ca).
__device__ inline int gridByteColumn(int c, int nq) {
  const bool value = c >= nq / 2 && c < 3 * nq / 4;
  return value ? c : (c & ~15) + 2 * (c & 6) + ((c & 8) >> 2) + (c & 1);
}
__global__ void packGridBytesK(const half* w, uint8_t* out, float scale, int nq) {
  const int c = blockIdx.x, k = threadIdx.x;
  const int src = gridByteColumn(c, nq);
  const __nv_fp8_e4m3 v(__half2float(w[src * CZ + k]) * scale);
  out[c * CZ + k] = *reinterpret_cast<const uint8_t*>(&v);
}

// ---------------- 100% 16-bit (--no-fp8) 256-row fused grid-attention input projection ----------------
// Keeps 256 normalized FP16 rows in sX (128 KB: 4 slabs of [256][64] 32 KB apart), 2 x 32 KB FP16 weight
// slots in sW (64 KB), and 2 WGs x 2 x 8 KB output staging in sStage (32 KB) -> 231,552 B <= 232,448 B.
// Amortizes the 512 KB FP16 weights over 256 rows (2 KB/row, matching 128-row e4m3) and eliminates
// lnNormHeadsK, transposed gather, bias layout, and gate-bias passes with zero 8-bit operands.
constexpr int Q16_BM = 256, Q16_NSLOT = 2, Q16_SLOT = 32768, Q16_STAGE = NCWG * 2 * 8192;
constexpr int Q16_SMEM = Q16_BM * CZ * 2 + Q16_NSLOT * Q16_SLOT + Q16_STAGE + 2 * CZ * 4 + 128;
static_assert(Q16_SMEM <= 232448, "gin256F16 shared memory");

struct Q16Params {
  CUtensorMap tm_w, tm_o;
  const __nv_bfloat16* pair;
  const float *gamma, *beta, *qb;
  half* bias;
  size_t q0, rows, wRows;
  int n, heads, stride, tiles, gate0;
  float vs, qs;              // the values' scale (GATE_OUT.vScale) and the queries' (1, or the attention's where its kernel adds Q K^T to the bias as it is)
  bool tr, swap;
  // LF_Q16_BYTES (q16bytes.h, the wide form; gin256F16W128K alone): the queries times this and the gates times 16 stored as e4m3 through tm_b
  float q8s = 0.f;
  CUtensorMap tm_b;
};

#if LF_TRI90
template <int... Is>
T90_DEVI void chainSS32K_(float (&acc)[32], uint32_t alo, uint32_t ahi, uint32_t blo, uint32_t bhi, std::integer_sequence<int, Is...>) {
  (mma64s_sd<(Is >> 2) * 32768 + (Is & 3) * 32, (Is >> 2) * 8192 + (Is & 3) * 32, Is == 0 ? 0 : 1>(acc, alo, ahi, blo, bhi), ...);
}
T90_DEVI void chainSS32K(float (&acc)[32], uint64_t da, uint64_t db) {
  chainSS32K_(acc, (uint32_t)da, (uint32_t)(da >> 32), (uint32_t)db, (uint32_t)(db >> 32), std::make_integer_sequence<int, KS>{});
}
T90_DEVI uint32_t g16_cluster_rank() { uint32_t r; asm volatile("mov.u32 %0, %%cluster_ctarank;\n" : "=r"(r)); return r; }
T90_DEVI void g16_cluster_sync() { asm volatile("barrier.cluster.arrive.aligned;\nbarrier.cluster.wait.aligned;\n" ::: "memory"); }
T90_DEVI void g16_mbar_expect_remote(uint32_t bar_u, int rank, int n) {
  uint32_t rem;
  asm volatile("mapa.shared::cluster.u32 %0, %1, %2;\n" : "=r"(rem) : "r"(bar_u), "r"(rank));
  asm volatile("mbarrier.arrive.expect_tx.shared::cluster.b64 _, [%0], %1;\n" :: "r"(rem), "r"(n) : "memory");
}
T90_DEVI void g16_mbar_arrive_rank0(uint64_t* b) {
  uint32_t rem;
  asm volatile("mapa.shared::cluster.u32 %0, %1, 0;\n" : "=r"(rem) : "r"(smem_u32(b)));
  asm volatile("mbarrier.arrive.shared::cluster.b64 _, [%0];\n" :: "r"(rem) : "memory");
}
T90_DEVI void g16_tma_load_mcast_3d(void* dst, const CUtensorMap* m, uint64_t* b, uint16_t mask, int c0, int c1, int c2) {
  asm volatile("cp.async.bulk.tensor.3d.shared::cluster.global.mbarrier::complete_tx::bytes.multicast::cluster [%0], [%1, {%4, %5, %6}], [%2], %3;\n"
               :: "r"(smem_u32(dst)), "l"(m), "r"(smem_u32(b)), "h"(mask), "r"(c0), "r"(c1), "r"(c2) : "memory");
}
template <int OFFA, int OFFB, int SD>
T90_DEVI void mma64n128s_sd(float (&d)[64], uint32_t alo, uint32_t ahi, uint32_t blo, uint32_t bhi) {
  if constexpr (SD == 0) {
    asm volatile(
      "{\n.reg .b32 la, lb;\n.reg .b64 da, db;\nadd.u32 la, %64, %68;\nadd.u32 lb, %66, %69;\n"
      "mov.b64 da, {la, %65};\nmov.b64 db, {lb, %67};\n"
      "wgmma.mma_async.sync.aligned.m64n128k16.f32.f16.f16 "
      "{%0,%1,%2,%3,%4,%5,%6,%7,%8,%9,%10,%11,%12,%13,%14,%15,%16,%17,%18,%19,%20,%21,%22,%23,%24,%25,%26,%27,%28,%29,%30,%31,"
      "%32,%33,%34,%35,%36,%37,%38,%39,%40,%41,%42,%43,%44,%45,%46,%47,%48,%49,%50,%51,%52,%53,%54,%55,%56,%57,%58,%59,%60,%61,%62,%63}, da, db, 0, 1, 1, 0, 0;\n}\n"
      : "=f"(d[0]),"=f"(d[1]),"=f"(d[2]),"=f"(d[3]),"=f"(d[4]),"=f"(d[5]),"=f"(d[6]),"=f"(d[7]),
        "=f"(d[8]),"=f"(d[9]),"=f"(d[10]),"=f"(d[11]),"=f"(d[12]),"=f"(d[13]),"=f"(d[14]),"=f"(d[15]),
        "=f"(d[16]),"=f"(d[17]),"=f"(d[18]),"=f"(d[19]),"=f"(d[20]),"=f"(d[21]),"=f"(d[22]),"=f"(d[23]),
        "=f"(d[24]),"=f"(d[25]),"=f"(d[26]),"=f"(d[27]),"=f"(d[28]),"=f"(d[29]),"=f"(d[30]),"=f"(d[31]),
        "=f"(d[32]),"=f"(d[33]),"=f"(d[34]),"=f"(d[35]),"=f"(d[36]),"=f"(d[37]),"=f"(d[38]),"=f"(d[39]),
        "=f"(d[40]),"=f"(d[41]),"=f"(d[42]),"=f"(d[43]),"=f"(d[44]),"=f"(d[45]),"=f"(d[46]),"=f"(d[47]),
        "=f"(d[48]),"=f"(d[49]),"=f"(d[50]),"=f"(d[51]),"=f"(d[52]),"=f"(d[53]),"=f"(d[54]),"=f"(d[55]),
        "=f"(d[56]),"=f"(d[57]),"=f"(d[58]),"=f"(d[59]),"=f"(d[60]),"=f"(d[61]),"=f"(d[62]),"=f"(d[63])
      : "r"(alo), "r"(ahi), "r"(blo), "r"(bhi), "n"(OFFA >> 4), "n"(OFFB >> 4));
  } else {
    asm volatile(
      "{\n.reg .b32 la, lb;\n.reg .b64 da, db;\nadd.u32 la, %64, %68;\nadd.u32 lb, %66, %69;\n"
      "mov.b64 da, {la, %65};\nmov.b64 db, {lb, %67};\n"
      "wgmma.mma_async.sync.aligned.m64n128k16.f32.f16.f16 "
      "{%0,%1,%2,%3,%4,%5,%6,%7,%8,%9,%10,%11,%12,%13,%14,%15,%16,%17,%18,%19,%20,%21,%22,%23,%24,%25,%26,%27,%28,%29,%30,%31,"
      "%32,%33,%34,%35,%36,%37,%38,%39,%40,%41,%42,%43,%44,%45,%46,%47,%48,%49,%50,%51,%52,%53,%54,%55,%56,%57,%58,%59,%60,%61,%62,%63}, da, db, 1, 1, 1, 0, 0;\n}\n"
      : "+f"(d[0]),"+f"(d[1]),"+f"(d[2]),"+f"(d[3]),"+f"(d[4]),"+f"(d[5]),"+f"(d[6]),"+f"(d[7]),
        "+f"(d[8]),"+f"(d[9]),"+f"(d[10]),"+f"(d[11]),"+f"(d[12]),"+f"(d[13]),"+f"(d[14]),"+f"(d[15]),
        "+f"(d[16]),"+f"(d[17]),"+f"(d[18]),"+f"(d[19]),"+f"(d[20]),"+f"(d[21]),"+f"(d[22]),"+f"(d[23]),
        "+f"(d[24]),"+f"(d[25]),"+f"(d[26]),"+f"(d[27]),"+f"(d[28]),"+f"(d[29]),"+f"(d[30]),"+f"(d[31]),
        "+f"(d[32]),"+f"(d[33]),"+f"(d[34]),"+f"(d[35]),"+f"(d[36]),"+f"(d[37]),"+f"(d[38]),"+f"(d[39]),
        "+f"(d[40]),"+f"(d[41]),"+f"(d[42]),"+f"(d[43]),"+f"(d[44]),"+f"(d[45]),"+f"(d[46]),"+f"(d[47]),
        "+f"(d[48]),"+f"(d[49]),"+f"(d[50]),"+f"(d[51]),"+f"(d[52]),"+f"(d[53]),"+f"(d[54]),"+f"(d[55]),
        "+f"(d[56]),"+f"(d[57]),"+f"(d[58]),"+f"(d[59]),"+f"(d[60]),"+f"(d[61]),"+f"(d[62]),"+f"(d[63])
      : "r"(alo), "r"(ahi), "r"(blo), "r"(bhi), "n"(OFFA >> 4), "n"(OFFB >> 4));
  }
}
template <int... Is>
T90_DEVI void chainSS128K_(float (&acc)[64], uint32_t alo, uint32_t ahi, uint32_t blo, uint32_t bhi, std::integer_sequence<int, Is...>) {
  (mma64n128s_sd<(Is >> 2) * 16384 + (Is & 3) * 32, (Is >> 2) * 16384 + (Is & 3) * 32, Is == 0 ? 0 : 1>(acc, alo, ahi, blo, bhi), ...);
}
T90_DEVI void chainSS128K(float (&acc)[64], uint64_t da, uint64_t db) {
  chainSS128K_(acc, (uint32_t)da, (uint32_t)(da >> 32), (uint32_t)db, (uint32_t)(db >> 32), std::make_integer_sequence<int, KS>{});
}
#endif
constexpr int W128_BM = 128, W128_NSLOT = 2, W128_SLOT = 65536, W128_STAGE = NCWG * 2 * 8192;
constexpr int W128_SMEM = W128_BM * CZ * 2 + W128_NSLOT * W128_SLOT + W128_STAGE + 2 * CZ * 4 + 128;
static_assert(W128_SMEM <= 232448, "gin256F16W128 shared memory");

template <int NB>
__global__ void __launch_bounds__(NTHR, 1) gin256F16K(const __grid_constant__ Q16Params p) {
#if LF_TRI90
  extern __shared__ __align__(1024) uint8_t smem[];
  uint8_t* sX = smem;                                     // 128 KB: 4 slabs of [256 rows][64 ch] fp16 (32 KB/slab)
  uint8_t* sW = sX + Q16_BM * CZ * 2;                     // 64 KB: 2 slots of [64 n][256 k] fp16 (32 KB/slot)
  uint8_t* sStage = sW + Q16_NSLOT * Q16_SLOT;            // 32 KB: 2 WGs x 2 slots x 8 KB [64][64] fp16
  float* sG = reinterpret_cast<float*>(sStage + Q16_STAGE);
  float* sB = sG + CZ;
  uint64_t* bars = reinterpret_cast<uint64_t*>(sB + CZ);
  uint64_t *wFull = bars, *wEmpty = bars + Q16_NSLOT;
  const int tid = threadIdx.x, warp = tid >> 5, lane = tid & 31;
  const int wg = __shfl_sync(0xffffffffu, tid >> 7, 0);
  const int nIter = (p.tiles - (int)blockIdx.x + (int)gridDim.x - 1) / (int)gridDim.x;
  for (int i = tid; i < CZ; i += NTHR) { sG[i] = p.gamma[i]; sB[i] = p.beta[i]; }
  if (tid == 0) {
    for (int s = 0; s < Q16_NSLOT; ++s) { mbar_init(wFull + s, 1); mbar_init(wEmpty + s, 4 * NCWG); }
    fence_barrier_init();
    prefetch_map(&p.tm_w); prefetch_map(&p.tm_o);
  }
  __syncthreads();
  if (wg == 0) {
    setmaxnreg_dec<24>();
    if (warp == 0 && lane == 0) {
      uint32_t w = 0;
      for (int t = 0; t < nIter; ++t) {
        const size_t row0 = ((size_t)blockIdx.x + (size_t)t * gridDim.x) * Q16_BM;
        const int b0 = row0 < p.wRows ? 0 : NB, b1 = p.bias ? NB + 1 : NB;
        for (int b = b0; b < b1; ++b, ++w) {
          const int s = w & 1; const uint32_t u = w >> 1;
          if (u > 0) mbar_wait(wEmpty + s, (u - 1) & 1);
          mbar_expect(wFull + s, Q16_SLOT);
#pragma unroll
          for (int kc = 0; kc < 4; ++kc) tma_load_3d(sW + s * Q16_SLOT + kc * 8192, &p.tm_w, wFull + s, 64 * kc, 64 * b, 0);
        }
      }
    }
    __syncwarp();
    return;
  }
  setmaxnreg_inc<240>();
  const int cw = wg - 1, wiw = warp & 3, g = lane >> 2, q = lane & 3, mtx = lane >> 3;
  const uint32_t sX_u = smem_u32(sX), sW_u = smem_u32(sW);
  const uint64_t dxa0 = smem_desc(sX_u + (uint32_t)((2 * cw) * 8192));
  const uint64_t dxa1 = smem_desc(sX_u + (uint32_t)((2 * cw + 1) * 8192));
  const int bar = 1 + cw;
  const bool elect = (wiw == 0 && lane == 0);
  const unsigned n = (unsigned)p.n;
  const int l16 = lane & 15, half_ = lane >> 4;
  float gm[16], bt[16];
#pragma unroll
  for (int e = 0; e < 16; ++e) { gm[e] = sG[16 * l16 + e]; bt[e] = sB[16 * l16 + e]; }
  const uint32_t xSlab = (uint32_t)(l16 >> 2) * 32768u;
  const uint32_t xGran = (uint32_t)((l16 & 3) * 32);
  const int srow = 16 * wiw + (lane & 7) + 8 * (mtx & 1);
  uint32_t w = 0;

  for (int t = 0; t < nIter; ++t) {
    const size_t row0 = ((size_t)blockIdx.x + (size_t)t * gridDim.x) * Q16_BM;
    const size_t wg0 = row0 + 128 * cw;
    if (t > 0) named_bar_sync(bar, 128);
    uint4 pref[2][2];
    auto fetch = [&](int u) {
#pragma unroll
      for (int k = 0; k < 2; ++k) {
        const size_t qq = wg0 + 32 * wiw + 2 * (u + k) + half_;
        size_t src = p.q0 + qq;
        if (p.tr) { const unsigned U = (unsigned)src, a = U / n; src = (size_t)(U - a * n) * n + a; }
        const uint4* rp = reinterpret_cast<const uint4*>(p.pair + src * CZ + 16 * l16);
        const bool ok = qq < p.rows;
        pref[k][0] = ok ? __ldg(rp) : make_uint4(0u, 0u, 0u, 0u);
        pref[k][1] = ok ? __ldg(rp + 1) : make_uint4(0u, 0u, 0u, 0u);
      }
    };
    fetch(0);
#pragma unroll 2
    for (int u4 = 0; u4 < 16; u4 += 2) {
      float v[2][16], s[2];
#pragma unroll
      for (int k = 0; k < 2; ++k) {
        const uint4 r0 = pref[k][0], r1 = pref[k][1];
        v[k][0] = bflo(r0.x); v[k][1] = bfhi(r0.x); v[k][2] = bflo(r0.y); v[k][3] = bfhi(r0.y);
        v[k][4] = bflo(r0.z); v[k][5] = bfhi(r0.z); v[k][6] = bflo(r0.w); v[k][7] = bfhi(r0.w);
        v[k][8] = bflo(r1.x); v[k][9] = bfhi(r1.x); v[k][10] = bflo(r1.y); v[k][11] = bfhi(r1.y);
        v[k][12] = bflo(r1.z); v[k][13] = bfhi(r1.z); v[k][14] = bflo(r1.w); v[k][15] = bfhi(r1.w);
        float sm = 0.f;
#pragma unroll
        for (int e = 0; e < 16; ++e) sm += v[k][e];
        s[k] = sm;
      }
      if (u4 < 14) fetch(u4 + 2);
#pragma unroll
      for (int o = 8; o; o >>= 1) {
        s[0] += __shfl_xor_sync(0xffffffffu, s[0], o);
        s[1] += __shfl_xor_sync(0xffffffffu, s[1], o);
      }
      float mean[2], ss[2] = {0.f, 0.f};
#pragma unroll
      for (int k = 0; k < 2; ++k) {
        mean[k] = s[k] * (1.f / CZ);
#pragma unroll
        for (int e = 0; e < 16; ++e) { const float d = v[k][e] - mean[k]; ss[k] = fmaf(d, d, ss[k]); }
      }
#pragma unroll
      for (int o = 8; o; o >>= 1) {
        ss[0] += __shfl_xor_sync(0xffffffffu, ss[0], o);
        ss[1] += __shfl_xor_sync(0xffffffffu, ss[1], o);
      }
      float r[2];
      r[0] = rsqrtf_(ss[0] * (1.f / CZ) + 1e-5f);
      r[1] = rsqrtf_(ss[1] * (1.f / CZ) + 1e-5f);
#pragma unroll
      for (int k = 0; k < 2; ++k) {
        const uint32_t trow = (uint32_t)(128 * cw + 32 * wiw + 2 * (u4 + k) + half_);
        uint4 h0, h1;
        h0.x = pack_h2(fmaf((v[k][0] - mean[k]) * r[k], gm[0], bt[0]), fmaf((v[k][1] - mean[k]) * r[k], gm[1], bt[1]));
        h0.y = pack_h2(fmaf((v[k][2] - mean[k]) * r[k], gm[2], bt[2]), fmaf((v[k][3] - mean[k]) * r[k], gm[3], bt[3]));
        h0.z = pack_h2(fmaf((v[k][4] - mean[k]) * r[k], gm[4], bt[4]), fmaf((v[k][5] - mean[k]) * r[k], gm[5], bt[5]));
        h0.w = pack_h2(fmaf((v[k][6] - mean[k]) * r[k], gm[6], bt[6]), fmaf((v[k][7] - mean[k]) * r[k], gm[7], bt[7]));
        h1.x = pack_h2(fmaf((v[k][8] - mean[k]) * r[k], gm[8], bt[8]), fmaf((v[k][9] - mean[k]) * r[k], gm[9], bt[9]));
        h1.y = pack_h2(fmaf((v[k][10] - mean[k]) * r[k], gm[10], bt[10]), fmaf((v[k][11] - mean[k]) * r[k], gm[11], bt[11]));
        h1.z = pack_h2(fmaf((v[k][12] - mean[k]) * r[k], gm[12], bt[12]), fmaf((v[k][13] - mean[k]) * r[k], gm[13], bt[13]));
        h1.w = pack_h2(fmaf((v[k][14] - mean[k]) * r[k], gm[14], bt[14]), fmaf((v[k][15] - mean[k]) * r[k], gm[15], bt[15]));
        sts128(sX_u + xSlab + swz128(trow, xGran), h0);
        sts128(sX_u + xSlab + swz128(trow, xGran + 16u), h1);
      }
    }
    fence_proxy_async();
    named_bar_sync(bar, 128);

    auto epilogue = [&](float (&acc)[32], int rh, int b) {
      fence_regs(acc);
      uint8_t* sbuf = sStage + cw * 16384 + rh * 8192;
      const uint32_t sb_u = smem_u32(sbuf);
      const bool gate = p.qb && 64 * b >= p.gate0;
      const float m = 96 * b >= p.gate0 && 64 * b < p.gate0 ? p.vs : 192 * b < p.gate0 ? p.qs : 1.f;
      uint32_t hA[8], hB[8];
#pragma unroll
      for (int c = 0; c < 8; ++c) {
        float b0 = 0.f, b1 = 0.f;
        if (gate) {
          const float2 bv = *reinterpret_cast<const float2*>(p.qb + (64 * b - p.gate0) + 8 * c + 2 * q);
          b0 = bv.x; b1 = bv.y;
        }
        hA[c] = pack_h2(acc[4 * c] * m + b0, acc[4 * c + 1] * m + b1);
        hB[c] = pack_h2(acc[4 * c + 2] * m + b0, acc[4 * c + 3] * m + b1);
      }
      if (elect) {      // (two slots in turn, so one store may be pending; the last tile's half without rows commits none: drain them all)
        if (wg0 + 64 < p.wRows) asm volatile("cp.async.bulk.wait_group.read 1;\n" ::: "memory");
        else asm volatile("cp.async.bulk.wait_group.read 0;\n" ::: "memory");
      }
      named_bar_sync(bar, 128);
#pragma unroll
      for (int c2 = 0; c2 < 4; ++c2) {
        const uint32_t gran = (uint32_t)(2 * c2 + (mtx >> 1));
        stsm_x4(sb_u + (uint32_t)srow * 128u + ((gran ^ (uint32_t)(srow & 7)) << 4),
                hA[2 * c2], hB[2 * c2], hA[2 * c2 + 1], hB[2 * c2 + 1]);
      }
      fence_proxy_async();
      named_bar_sync(bar, 128);
      if (elect && wg0 + 64 * rh < p.wRows) {
        tma_store_3d(&p.tm_o, sbuf, 64 * b, (int)(wg0 + 64 * rh), 0);
        tma_commit();
      }
    };
    auto storeBias = [&](float (&acc)[32], int rh) {
      fence_regs(acc);
#pragma unroll
      for (int rr = 0; rr < 2; ++rr) {
        const size_t row = wg0 + 64 * rh + 16 * wiw + g + 8 * rr;
        if (row >= p.rows) continue;
        const unsigned Q = (unsigned)(p.q0 + row), qa = Q / n, qb_ = Q - qa * n;
        const unsigned a = p.tr ? qb_ : qa, b_ = p.tr ? qa : qb_;
        const size_t i = p.swap ? b_ : a, jj = p.swap ? a : b_;
#pragma unroll
        for (int c = 0; c < 2; ++c) {
#pragma unroll
          for (int e = 0; e < 2; ++e) {
            const int h = 8 * c + 2 * q + e;
            if (h < p.heads) { p.bias[((size_t)h * n + i) * p.stride + jj] = __float2half(1.4426950408889634f * acc[4 * c + 2 * rr + e]); }
          }
        }
      }
    };

    if (row0 < p.wRows) {
#pragma unroll 1
      for (int b = 0; b < NB; ++b, ++w) {
        const int s = w & 1;
        const uint64_t dw = smem_desc(sW_u + s * Q16_SLOT);
        float acc0[32], acc1[32];
        mbar_wait(wFull + s, (w >> 1) & 1);
        wgmma_fence();
        chainSS32K(acc0, dxa0, dw);
        wgmma_commit();
        wgmma_fence();
        chainSS32K(acc1, dxa1, dw);
        wgmma_commit();
        wgmma_wait1();
        epilogue(acc0, 0, b);
        wgmma_wait0();
        __syncwarp();
        if (lane == 0) mbar_arrive(wEmpty + s);
        epilogue(acc1, 1, b);
      }
    }
    if (p.bias) {
      const int s = w & 1;
      const uint64_t dw = smem_desc(sW_u + s * Q16_SLOT);
      float acc0[32], acc1[32];
      mbar_wait(wFull + s, (w >> 1) & 1);
      wgmma_fence();
      chainSS32K(acc0, dxa0, dw);
      wgmma_commit();
      wgmma_fence();
      chainSS32K(acc1, dxa1, dw);
      wgmma_commit();
      wgmma_wait1();
      storeBias(acc0, 0);
      wgmma_wait0();
      __syncwarp();
      if (lane == 0) mbar_arrive(wEmpty + s);
      storeBias(acc1, 1);
      ++w;
    }
  }
  if (elect) tma_wait_all();
#else
  if (threadIdx.x == 0) __trap();
#endif
}

// 100% 16-bit wide m64n128k16 + CLUSTER=2 TMA multicast weights (BM=128 per CTA, 256 rows/cluster -> half the WGMMA issues and L2 weight reads).
// (BY: LF_Q16_BYTES's form, a kernel of its own: as a branch in this one it cost the other form 1.5 to 2% of Protenix-2's trunk)
template <int NB128, bool BY = false>
__global__ void __launch_bounds__(NTHR, 1) gin256F16W128K(const __grid_constant__ Q16Params p) {
#if LF_TRI90
  extern __shared__ __align__(1024) uint8_t smem[];
  uint8_t* sX = smem;                                     // 64 KB: 4 slabs of [128 rows][64 ch] fp16 (16 KB/slab)
  uint8_t* sW = sX + W128_BM * CZ * 2;                    // 128 KB: 2 slots of [128 n][256 k] fp16 (64 KB/slot)
  uint8_t* sStage = sW + W128_NSLOT * W128_SLOT;          // 32 KB: 2 WGs x 2 slots x 8 KB [64][64] fp16
  float* sG = reinterpret_cast<float*>(sStage + W128_STAGE);
  float* sB = sG + CZ;
  uint64_t* bars = reinterpret_cast<uint64_t*>(sB + CZ);
  uint64_t *wFull = bars, *wEmpty = bars + W128_NSLOT;
  const int tid = threadIdx.x, warp = tid >> 5, lane = tid & 31;
  const int wg = __shfl_sync(0xffffffffu, tid >> 7, 0);
  const uint32_t rank = g16_cluster_rank();
  const int cIdx = (int)(blockIdx.x >> 1), nClus = (int)(gridDim.x >> 1);
  const int tilesPerClus = (p.tiles + 1) >> 1;
  const int nIter = (tilesPerClus - cIdx + nClus - 1) / nClus;
  for (int i = tid; i < CZ; i += NTHR) { sG[i] = p.gamma[i]; sB[i] = p.beta[i]; }
  if (tid == 0) {
    for (int s = 0; s < W128_NSLOT; ++s) { mbar_init(wFull + s, 1); mbar_init(wEmpty + s, 4 * NCWG * 2); }
    fence_barrier_init();
    prefetch_map(&p.tm_w); prefetch_map(&p.tm_o);
  }
  g16_cluster_sync();
  if (wg == 0) {
    setmaxnreg_dec<24>();
    if (warp == 0 && lane == 0 && rank == 0) {
      uint32_t w = 0;
      for (int t = 0; t < nIter; ++t) {
        const int b1 = p.bias ? NB128 + 1 : NB128;
        for (int b = 0; b < b1; ++b, ++w) {
          const int s = w & 1; const uint32_t u = w >> 1;
          if (u > 0) mbar_wait(wEmpty + s, (u - 1) & 1);
          const uint32_t wf_u = smem_u32(wFull + s);
          g16_mbar_expect_remote(wf_u, 0, W128_SLOT);
          g16_mbar_expect_remote(wf_u, 1, W128_SLOT);
#pragma unroll
          for (int kc = 0; kc < 4; ++kc)
            g16_tma_load_mcast_3d(sW + s * W128_SLOT + kc * 16384, &p.tm_w, wFull + s, 3u, 64 * kc, 128 * b, 0);
        }
      }
    }
    __syncwarp();
    return;
  }
  setmaxnreg_inc<240>();
  const int cw = wg - 1, wiw = warp & 3, g = lane >> 2, q = lane & 3, mtx = lane >> 3;
  const uint32_t sX_u = smem_u32(sX), sW_u = smem_u32(sW);
  const uint64_t dxa = smem_desc(sX_u + (uint32_t)(cw * 8192));
  const int bar = 1 + cw;
  const bool elect = (wiw == 0 && lane == 0);
  const unsigned n = (unsigned)p.n;
  const int l16 = lane & 15, half_ = lane >> 4;
  float gm[16], bt[16];
#pragma unroll
  for (int e = 0; e < 16; ++e) { gm[e] = sG[16 * l16 + e]; bt[e] = sB[16 * l16 + e]; }
  const uint32_t xSlab = (uint32_t)(l16 >> 2) * 16384u;
  const uint32_t xGran = (uint32_t)((l16 & 3) * 32);
  const int srow = 16 * wiw + (lane & 7) + 8 * (mtx & 1);
  uint32_t w = 0;
  for (int t = 0; t < nIter; ++t) {
    const int tileId = (cIdx + t * nClus) * 2 + (int)rank;
    const size_t row0 = (size_t)tileId * W128_BM, wg0 = row0 + 64 * cw;
    if (t > 0) named_bar_sync(bar, 128);
    uint4 pref[2][2];
    auto fetch = [&](int u) {
#pragma unroll
      for (int k = 0; k < 2; ++k) {
        const size_t qq = wg0 + 16 * wiw + 2 * (u + k) + half_;
        size_t src = p.q0 + qq;
        if (p.tr) { const unsigned U = (unsigned)src, a = U / n; src = (size_t)(U - a * n) * n + a; }
        const uint4* rp = reinterpret_cast<const uint4*>(p.pair + src * CZ + 16 * l16);
        const bool ok = qq < p.rows;
        pref[k][0] = ok ? __ldg(rp) : make_uint4(0u, 0u, 0u, 0u);
        pref[k][1] = ok ? __ldg(rp + 1) : make_uint4(0u, 0u, 0u, 0u);
      }
    };
    fetch(0);
#pragma unroll 2
    for (int u4 = 0; u4 < 8; u4 += 2) {
      float v[2][16], s[2];
#pragma unroll
      for (int k = 0; k < 2; ++k) {
        const uint4 r0 = pref[k][0], r1 = pref[k][1];
        v[k][0] = bflo(r0.x); v[k][1] = bfhi(r0.x); v[k][2] = bflo(r0.y); v[k][3] = bfhi(r0.y);
        v[k][4] = bflo(r0.z); v[k][5] = bfhi(r0.z); v[k][6] = bflo(r0.w); v[k][7] = bfhi(r0.w);
        v[k][8] = bflo(r1.x); v[k][9] = bfhi(r1.x); v[k][10] = bflo(r1.y); v[k][11] = bfhi(r1.y);
        v[k][12] = bflo(r1.z); v[k][13] = bfhi(r1.z); v[k][14] = bflo(r1.w); v[k][15] = bfhi(r1.w);
        float sm = 0.f;
#pragma unroll
        for (int e = 0; e < 16; ++e) sm += v[k][e];
        s[k] = sm;
      }
      if (u4 < 6) fetch(u4 + 2);
#pragma unroll
      for (int o = 8; o; o >>= 1) {
        s[0] += __shfl_xor_sync(0xffffffffu, s[0], o);
        s[1] += __shfl_xor_sync(0xffffffffu, s[1], o);
      }
      float mean[2], ss[2] = {0.f, 0.f};
#pragma unroll
      for (int k = 0; k < 2; ++k) {
        mean[k] = s[k] * (1.f / CZ);
#pragma unroll
        for (int e = 0; e < 16; ++e) { const float d = v[k][e] - mean[k]; ss[k] = fmaf(d, d, ss[k]); }
      }
#pragma unroll
      for (int o = 8; o; o >>= 1) {
        ss[0] += __shfl_xor_sync(0xffffffffu, ss[0], o);
        ss[1] += __shfl_xor_sync(0xffffffffu, ss[1], o);
      }
      float r[2];
      r[0] = rsqrtf_(ss[0] * (1.f / CZ) + 1e-5f);
      r[1] = rsqrtf_(ss[1] * (1.f / CZ) + 1e-5f);
#pragma unroll
      for (int k = 0; k < 2; ++k) {
        const uint32_t trow = (uint32_t)(64 * cw + 16 * wiw + 2 * (u4 + k) + half_);
        uint4 h0, h1;
        h0.x = pack_h2(fmaf((v[k][0] - mean[k]) * r[k], gm[0], bt[0]), fmaf((v[k][1] - mean[k]) * r[k], gm[1], bt[1]));
        h0.y = pack_h2(fmaf((v[k][2] - mean[k]) * r[k], gm[2], bt[2]), fmaf((v[k][3] - mean[k]) * r[k], gm[3], bt[3]));
        h0.z = pack_h2(fmaf((v[k][4] - mean[k]) * r[k], gm[4], bt[4]), fmaf((v[k][5] - mean[k]) * r[k], gm[5], bt[5]));
        h0.w = pack_h2(fmaf((v[k][6] - mean[k]) * r[k], gm[6], bt[6]), fmaf((v[k][7] - mean[k]) * r[k], gm[7], bt[7]));
        h1.x = pack_h2(fmaf((v[k][8] - mean[k]) * r[k], gm[8], bt[8]), fmaf((v[k][9] - mean[k]) * r[k], gm[9], bt[9]));
        h1.y = pack_h2(fmaf((v[k][10] - mean[k]) * r[k], gm[10], bt[10]), fmaf((v[k][11] - mean[k]) * r[k], gm[11], bt[11]));
        h1.z = pack_h2(fmaf((v[k][12] - mean[k]) * r[k], gm[12], bt[12]), fmaf((v[k][13] - mean[k]) * r[k], gm[13], bt[13]));
        h1.w = pack_h2(fmaf((v[k][14] - mean[k]) * r[k], gm[14], bt[14]), fmaf((v[k][15] - mean[k]) * r[k], gm[15], bt[15]));
        sts128(sX_u + xSlab + swz128(trow, xGran), h0);
        sts128(sX_u + xSlab + swz128(trow, xGran + 16u), h1);
      }
    }
    fence_proxy_async();
    named_bar_sync(bar, 128);
    auto store128 = [&](const float (&acc)[64], int b) {
      if (row0 >= p.wRows) return;
      auto storeHalf = [&](const float* a, int hh, int b64) {
        uint8_t* sbuf = sStage + cw * 16384 + hh * 8192;
        const uint32_t sb_u = smem_u32(sbuf);
        const bool gateCol = 64 * b64 >= p.gate0, gate = p.qb && gateCol;      // (Protenix-2's gates have no bias)
#if LF_Q16_BYTES
        const bool bytes = BY && (gateCol || 192 * b64 < p.gate0);
        const float m = 96 * b64 >= p.gate0 && 64 * b64 < p.gate0 ? p.vs : 192 * b64 < p.gate0 ? (bytes ? p.q8s : p.qs) : bytes ? 16.f : 1.f;
#else
        const float m = 96 * b64 >= p.gate0 && 64 * b64 < p.gate0 ? p.vs : 192 * b64 < p.gate0 ? p.qs : 1.f;
#endif
        uint32_t hA[8], hB[8];
#pragma unroll
        for (int c = 0; c < 8; ++c) {
          float b0 = 0.f, b1 = 0.f;
          if (gate) {
#if LF_Q16_BYTES
            const int gc = bytes ? 16 * (c >> 1) + 4 * q + 2 * (c & 1) : 8 * c + 2 * q;      // (bytesOrder's)
            const float2 bv = *reinterpret_cast<const float2*>(p.qb + (64 * b64 - p.gate0) + gc);
            b0 = bytes ? bv.x * 16.f : bv.x; b1 = bytes ? bv.y * 16.f : bv.y;
#else
            const float2 bv = *reinterpret_cast<const float2*>(p.qb + (64 * b64 - p.gate0) + 8 * c + 2 * q);
            b0 = bv.x; b1 = bv.y;
#endif
          }
          hA[c] = pack_h2(a[4 * c] * m + b0, a[4 * c + 1] * m + b1);
          hB[c] = pack_h2(a[4 * c + 2] * m + b0, a[4 * c + 3] * m + b1);
        }
        if (elect) {      // (as above: a group past the last row commits nothing, and must not write under the tile before's stores)
          if (wg0 < p.wRows) asm volatile("cp.async.bulk.wait_group.read 1;\n" ::: "memory");
          else asm volatile("cp.async.bulk.wait_group.read 0;\n" ::: "memory");
        }
        named_bar_sync(bar, 128);
#if LF_Q16_BYTES
        if (bytes) {      // (64 columns x 64 rows of e4m3, 64 B swizzled, as ginw90F16K256 stores them)
          const uint32_t sw64 = (uint32_t)((srow >> 1) & 3);
          auto e4 = [&](uint32_t u, uint32_t v) -> uint32_t {
            uint16_t x, y;
            asm("cvt.rn.satfinite.e4m3x2.f16x2 %0, %1;\n" : "=h"(x) : "r"(u)); asm("cvt.rn.satfinite.e4m3x2.f16x2 %0, %1;\n" : "=h"(y) : "r"(v));
            return (uint32_t)x | ((uint32_t)y << 16);
          };
#pragma unroll
          for (int c2 = 0; c2 < 2; ++c2) {
            const uint32_t gran = (uint32_t)(2 * c2 + (mtx >> 1));
            stsm_x4(sb_u + (uint32_t)srow * 64u + ((gran ^ sw64) << 4), e4(hA[4 * c2], hA[4 * c2 + 1]), e4(hB[4 * c2], hB[4 * c2 + 1]),
                    e4(hA[4 * c2 + 2], hA[4 * c2 + 3]), e4(hB[4 * c2 + 2], hB[4 * c2 + 3]));
          }
          fence_proxy_async();
          named_bar_sync(bar, 128);
          if (elect && wg0 < p.wRows) { tma_store_3d(&p.tm_b, sbuf, gateCol ? 64 * b64 + p.gate0 : 64 * b64, (int)wg0, 0); tma_commit(); }
          return;
        }
#endif
#pragma unroll
        for (int c2 = 0; c2 < 4; ++c2) {
          const uint32_t gran = (uint32_t)(2 * c2 + (mtx >> 1));
          stsm_x4(sb_u + (uint32_t)srow * 128u + ((gran ^ (uint32_t)(srow & 7)) << 4),
                  hA[2 * c2], hB[2 * c2], hA[2 * c2 + 1], hB[2 * c2 + 1]);
        }
        fence_proxy_async();
        named_bar_sync(bar, 128);
        if (elect && wg0 < p.wRows) { tma_store_3d(&p.tm_o, sbuf, 64 * b64, (int)wg0, 0); tma_commit(); }
      };
      storeHalf(acc, 0, 2 * b);
      storeHalf(acc + 32, 1, 2 * b + 1);
    };
    auto release = [&](int s) { __syncwarp(); if (lane == 0) g16_mbar_arrive_rank0(wEmpty + s); };
#pragma unroll 1
    for (int b = 0; b < NB128; ++b, ++w) {
      const int s = w & 1;
      float acc[64];
      mbar_wait(wFull + s, (w >> 1) & 1);
      wgmma_fence();
      chainSS128K(acc, dxa, smem_desc(sW_u + s * W128_SLOT));
      wgmma_commit();
      wgmma_wait0();
      fence_regs(acc);
      release(s);
      store128(acc, b);
    }
    if (p.bias) {
      const int s = w & 1;
      float acc[64];
      mbar_wait(wFull + s, (w >> 1) & 1);
      wgmma_fence();
      chainSS128K(acc, dxa, smem_desc(sW_u + s * W128_SLOT));
      wgmma_commit();
      wgmma_wait0();
      fence_regs(acc);
      release(s);
      ++w;
#pragma unroll
      for (int rr = 0; rr < 2; ++rr) {
        const size_t row = wg0 + 16 * wiw + g + 8 * rr;
        if (row >= p.rows) continue;
        const unsigned Q = (unsigned)(p.q0 + row), qa = Q / n, qb_ = Q - qa * n;
        const unsigned a = p.tr ? qb_ : qa, b_ = p.tr ? qa : qb_;
        const size_t i = p.swap ? b_ : a, jj = p.swap ? a : b_;
#pragma unroll
        for (int c = 0; c < 2; ++c) {
#pragma unroll
          for (int e = 0; e < 2; ++e) {
            const int h = 8 * c + 2 * q + e;
            if (h < p.heads) { p.bias[((size_t)h * n + i) * p.stride + jj] = __float2half(1.4426950408889634f * acc[4 * c + 2 * rr + e]); }
          }
        }
      }
    }
  }
  if (elect) tma_wait_all();
  g16_cluster_sync();
#else
  if (threadIdx.x == 0) __trap();
#endif
}

#if LF_Q16_BYTES
inline LF_TLS bool Q8_WRITTEN = false;      // (gridIn256F16's last launch stored its queries and gates as bytes: its caller tells flash90, Q_BYTES)
// The queries' and gates' weight rows in the order a register fragment needs to store rows of bytes: of each 16 columns, 8 cc + 2 q + e holds 4 q + 2 cc + e
inline void bytesOrder(half* dst, const half* src, int NQ) {
  const size_t row = CZ * sizeof(half);
  for (int from : {0, 3 * (NQ / 4)})
    for (int cc = 0; cc < 2; ++cc)
      for (int q = 0; q < 4; ++q)
        CK(cudaMemcpy2DAsync(dst + (size_t)(from + 8 * cc + 2 * q) * CZ, 16 * row, src + (size_t)(from + 4 * q + 2 * cc) * CZ, 16 * row, 2 * row, NQ / 4 / 16,
                             cudaMemcpyDeviceToDevice, STREAM));
}
#endif
inline bool gridIn256F16(const float* pair, const float* lnScale, const float* lnOffset, const half* Wq, int NQ, const float* gateBias, half* out,
                         int n, size_t q0, size_t rows, bool tr, const half* Wb, half* bias, int heads, int stride, bool swap, size_t whi, float vs, float qs, float q8s = 0.f) {
  if ((NQ != 512 && NQ != 1024) || (q0 + rows) >> 32) return false;
  static LF_TLS std::map<const half*, half*> packed16[2];
  static LF_TLS bool hooked = false;
  if (!hooked) { FORGET_HOOKS.push_back([] { packed16[0].clear(); packed16[1].clear(); }); hooked = true; }
  static const bool w128On = true;
  const bool useW128 = w128On && NQ == 1024 && smCount() >= 114 && (smCount() & 1) == 0 && whi >= rows;
#if LF_Q16_BYTES
  const bool bytes = q8s != 0.f && useW128;
  Q8_WRITTEN = bytes;
#else
  constexpr bool bytes = false; (void)q8s;
#endif
  half*& w16 = packed16[bytes][Wq];
  if (!w16) {
    const half* km = ptc::kMajor(Wq, CZ, NQ);
    const half* kb = ptc::kMajor(Wb, CZ, 16);
    const size_t e = (size_t)NQ * CZ, eb = (size_t)16 * CZ;
    w16 = wpool<half>(e + (size_t)128 * CZ);
    CK(cudaMemcpyAsync(w16, km, e * sizeof(half), cudaMemcpyDeviceToDevice, STREAM));
#if LF_Q16_BYTES
    if (bytes) bytesOrder(w16, km, NQ);
#endif
    CK(cudaMemcpyAsync(w16 + e, kb, eb * sizeof(half), cudaMemcpyDeviceToDevice, STREAM));
    CK(cudaMemsetAsync(w16 + e + eb, 0, (size_t)112 * CZ * sizeof(half), STREAM));
  }
  using tc5a::map3;
  Q16Params p{};
  p.tm_w = map3(CU_TENSOR_MAP_DATA_TYPE_FLOAT16, w16, {(uint64_t)CZ, (uint64_t)NQ + 128, 1}, {(uint64_t)CZ * 2, (uint64_t)(NQ + 128) * CZ * 2}, {64, useW128 ? 128u : 64u, 1}, CU_TENSOR_MAP_SWIZZLE_128B);
  const size_t wRows = whi < rows ? whi : rows;
  p.tm_o = map3(CU_TENSOR_MAP_DATA_TYPE_FLOAT16, out, {(uint64_t)NQ, wRows, 1}, {(uint64_t)NQ * 2, wRows * NQ * 2}, {64, 64, 1}, CU_TENSOR_MAP_SWIZZLE_128B);
  p.pair = reinterpret_cast<const __nv_bfloat16*>(pair); p.gamma = lnScale; p.beta = lnOffset; p.qb = gateBias; p.bias = bias;
  p.q0 = q0; p.rows = rows; p.wRows = wRows;
  p.n = n; p.heads = heads; p.stride = stride; p.tr = tr; p.swap = swap; p.gate0 = 3 * (NQ / 4); p.vs = vs; p.qs = qs;
#if LF_Q16_BYTES
  if (bytes) {
    p.q8s = q8s;
    p.tm_b = map3(CU_TENSOR_MAP_DATA_TYPE_UINT8, out, {(uint64_t)2 * NQ, wRows, 1}, {(uint64_t)2 * NQ, wRows * 2 * NQ}, {64, 64, 1}, CU_TENSOR_MAP_SWIZZLE_64B);
  }
#endif
  if (useW128) {
    p.tiles = (int)((rows + W128_BM - 1) / W128_BM);
    static LF_TLS bool attrW128 = false;
    if (!attrW128) {
      smemAttrNamed(gin256F16W128K<8>, (size_t)W128_SMEM, "tri90::gin256F16W128K<8>");
      CK(cudaFuncSetAttribute(gin256F16W128K<8>, cudaFuncAttributeNonPortableClusterSizeAllowed, 1));
#if LF_Q16_BYTES
      smemAttrNamed(gin256F16W128K<8, true>, (size_t)W128_SMEM, "tri90::gin256F16W128K<8, bytes>");
      CK(cudaFuncSetAttribute(gin256F16W128K<8, true>, cudaFuncAttributeNonPortableClusterSizeAllowed, 1));
#endif
      attrW128 = true;
    }
    int g = std::min((p.tiles + 1) & ~1, smCount() & ~1);
    if (g < 2) g = 2;
    cudaLaunchConfig_t cfg{};
    cfg.gridDim = (unsigned)g; cfg.blockDim = NTHR; cfg.dynamicSmemBytes = W128_SMEM; cfg.stream = STREAM;
    cudaLaunchAttribute attr[1];
    attr[0].id = cudaLaunchAttributeClusterDimension;
    attr[0].val.clusterDim.x = 2; attr[0].val.clusterDim.y = 1; attr[0].val.clusterDim.z = 1;
    cfg.attrs = attr; cfg.numAttrs = 1;
#if LF_Q16_BYTES
    if (bytes) { CK(cudaLaunchKernelEx(&cfg, gin256F16W128K<8, true>, p)); return true; }
#endif
    CK(cudaLaunchKernelEx(&cfg, gin256F16W128K<8>, p));
    return true;
  }
  p.tiles = (int)((rows + Q16_BM - 1) / Q16_BM);
  if (NQ == 512) {
    static LF_TLS bool attr8 = false;
    if (!attr8) { smemAttrNamed(gin256F16K<8>, (size_t)Q16_SMEM, "tri90::gin256F16K<8>"); attr8 = true; }
    gin256F16K<8><<<(unsigned)std::min(p.tiles, smCount()), NTHR, Q16_SMEM, STREAM>>>(p);
  } else {
    static LF_TLS bool attr16 = false;
    if (!attr16) { smemAttrNamed(gin256F16K<16>, (size_t)Q16_SMEM, "tri90::gin256F16K<16>"); attr16 = true; }
    gin256F16K<16><<<(unsigned)std::min(p.tiles, smCount()), NTHR, Q16_SMEM, STREAM>>>(p);
  }
  return true;
}

// where it runs: a Hopper card (FP8 via gin256K from h90Min^2 rows, or 100% 16-bit via 256-row gin256F16K from >=140k rows / ~375 tokens where the normed pair spills L2), a bf16 pair of 256 channels, 512 or 1,024 projected columns. Wq [CZ][NQ] and Wb [CZ][16] as the GEMMs take them
inline bool gridIn256Use(int NQ, size_t rows, int heads) {
  static const bool f16On = true;
  const bool fp8 = fp8TriHopper();
  const size_t minRows = fp8 ? (size_t)h90Min() * h90Min() : (size_t)140000;
  const bool on = fp8 || (hopperKernels() && f16On);
  return on && PAIR16 && (NQ == 512 || NQ == 1024) && rows >= minRows && heads <= Q_HEADS && !(rows >> 32);
}
inline bool gridIn256(const float* pair, const float* lnScale, const float* lnOffset, const half* Wq, int NQ, const float* gateBias, half* out,
                      int n, size_t q0, size_t rows, bool tr, const half* Wb, half* bias, int heads, int stride, bool swap, size_t whi,
                      float qScaleLog2e = 0.f, float vs = 1.f, uint8_t* kvPack = nullptr, float q8s = 0.f) {
  if (!fp8TriHopper()) return gridIn256F16(pair, lnScale, lnOffset, Wq, NQ, gateBias, out, n, q0, rows, tr, Wb, bias, heads, stride, swap, whi, vs, qScaleLog2e > 0.f ? qScaleLog2e : 1.f, q8s);
  if ((NQ != 512 && NQ != 1024) || (q0 + rows) >> 32) return false;   // (gridIn256Use says whether the card and the build have it)
  static std::map<const half*, std::pair<uint8_t*, float>> packed8[2];       // (by the weight, as ptc::kMajor's: forgotten with it)
  static const bool hook = (FORGET_HOOKS.push_back([] { packed8[0].clear(); packed8[1].clear(); }), true);
  (void)hook;
  const bool k8q8 = qScaleLog2e > 0.f;
  auto& w8 = packed8[k8q8][Wq];
  if (!w8.first) {                 // [NQ + 128][CZ]: Wq's rows, the bias heads' 16, zeros - one scale
    const half* km = ptc::kMajor(Wq, CZ, NQ);
    const half* kb = ptc::kMajor(Wb, CZ, 16);
    const size_t e = (size_t)NQ * CZ, eb = (size_t)16 * CZ;
    const float mx = std::max(absMaxH(km, e), absMaxH(kb, eb));
    w8.second = mx > 0 ? exp2f(floorf(log2f(448.f / mx))) : 1.f;
    w8.first = wpool<uint8_t>(e + (size_t)128 * CZ);
    CK(cudaMemsetAsync(w8.first + e, 0, (size_t)128 * CZ, STREAM));
    if (k8q8) packGridBytesK<<<NQ, CZ, 0, STREAM>>>(km, w8.first, w8.second, NQ);
    else transW1e4K<<<(unsigned)((e + 255) / 256), 256, 0, STREAM>>>(km, w8.first, w8.second, e);
    transW1e4K<<<(unsigned)((eb + 255) / 256), 256, 0, STREAM>>>(kb, w8.first + e, w8.second, eb);
  }
  using tc5a::map3;
  QParams p;
  p.tm_w = map3(CU_TENSOR_MAP_DATA_TYPE_UINT8, w8.first, {(uint64_t)CZ, (uint64_t)NQ + 128, 1}, {(uint64_t)CZ, (uint64_t)(NQ + 128) * CZ}, {128, 128, 1}, CU_TENSOR_MAP_SWIZZLE_128B);
  p.inv = 1.f / (16.f * w8.second);
  p.invQ = p.inv * (qScaleLog2e * 0.25f);
  p.invK = p.inv * 4.f;
  p.invV = p.inv * vs;
  const size_t wRows = whi < rows ? whi : rows;
  p.tm_o = map3(CU_TENSOR_MAP_DATA_TYPE_FLOAT16, out, {(uint64_t)NQ, wRows, 1}, {(uint64_t)NQ * 2, wRows * NQ * 2}, {64, 64, 1}, CU_TENSOR_MAP_SWIZZLE_128B);
  if (k8q8) p.tm_o8 = map3(CU_TENSOR_MAP_DATA_TYPE_UINT8, out, {(uint64_t)NQ * 2, wRows, 1}, {(uint64_t)NQ * 2, wRows * NQ * 2}, {128, 64, 1}, CU_TENSOR_MAP_SWIZZLE_128B);
  p.pair = reinterpret_cast<const __nv_bfloat16*>(pair); p.gamma = lnScale; p.beta = lnOffset; p.qb = gateBias; p.bias = bias;
  p.q0 = q0; p.rows = rows; p.wRows = wRows;
  p.n = n; p.heads = heads; p.stride = stride; p.tr = tr; p.swap = swap; p.nblk = NQ / 128; p.gate0 = 3 * (NQ / 4);
  p.tiles = (int)((rows + T_BM - 1) / T_BM);
  p.kvPack = kvPack;
  if (kvPack) {
    const size_t KT = ((size_t)n + 63) / 64, N = (size_t)n, W = (size_t)heads * 64;
    if (!k8q8 || p.nblk != 8 || heads != 4 || q0 || rows != N * N || wRows != rows) { fprintf(stderr, "gin256: packed keys and values asked for a part of the pair\n"); lfExit(1); }
    p.tiles = (int)((N * KT + 1) / 2); p.wRows = (size_t)p.tiles * T_BM;
    p.invV = p.inv * 0.0625f;
    p.tm_o8 = map3(CU_TENSOR_MAP_DATA_TYPE_UINT8, out, {(uint64_t)(2 * W), N, N}, {(uint64_t)(2 * W), N * 2 * W}, {128, 64, 1}, CU_TENSOR_MAP_SWIZZLE_128B);
    p.tm_vt = map3(CU_TENSOR_MAP_DATA_TYPE_UINT32, kvPack + 8192, {256, 8, (uint64_t)((N + 1) / 2) * KT * heads}, {1024, 16384}, {128, 8, 2}, CU_TENSOR_MAP_SWIZZLE_NONE);
    static bool attrP = false;
    if (!attrP) { smemAttrNamed((gin256K<8, true, true>), (size_t)Q_SMEM, "tri90::gin256K<8,1,PACK>"); attrP = true; }
    gin256K<8, true, true><<<(unsigned)std::min(p.tiles, smCount()), NTHR, Q_SMEM, STREAM>>>(p);
    return true;
  }
  static bool attr4 = false, attr8 = false, attr4q = false, attr8q = false;
  if (p.nblk == 4) {
    if (k8q8) {
      if (!attr4q) { smemAttrNamed((gin256K<4, true>), (size_t)Q_SMEM, "tri90::gin256K<4,1>"); attr4q = true; }
      gin256K<4, true><<<(unsigned)std::min(p.tiles, smCount()), NTHR, Q_SMEM, STREAM>>>(p);
    } else {
      if (!attr4) { smemAttrNamed((gin256K<4, false>), (size_t)Q_SMEM, "tri90::gin256K<4>"); attr4 = true; }
      gin256K<4, false><<<(unsigned)std::min(p.tiles, smCount()), NTHR, Q_SMEM, STREAM>>>(p);
    }
  } else {
    if (k8q8) {
      if (!attr8q) { smemAttrNamed((gin256K<8, true>), (size_t)Q_SMEM, "tri90::gin256K<8,1>"); attr8q = true; }
      gin256K<8, true><<<(unsigned)std::min(p.tiles, smCount()), NTHR, Q_SMEM, STREAM>>>(p);
    } else {
      if (!attr8) { smemAttrNamed((gin256K<8, false>), (size_t)Q_SMEM, "tri90::gin256K<8>"); attr8 = true; }
      gin256K<8, false><<<(unsigned)std::min(p.tiles, smCount()), NTHR, Q_SMEM, STREAM>>>(p);
    }
  }
  return true;
}
}  // namespace tri90
