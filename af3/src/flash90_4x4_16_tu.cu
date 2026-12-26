// 16-bit Hopper 4x4 PV_HACC triangle attention kernels.
#define LF_FL16_4X4_TU 1
#include "flash90_4x4_common.cuh"

namespace fl90 {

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
        const bool qb = (LF_Q16_BYTES != 0) && APPROX && p.qBytes;
        const uint32_t qB = qb ? (uint32_t)(Q_TILE / 2) : (uint32_t)Q_TILE;
        const uint32_t qDst = su(smem) + O_Q + (qb ? (uint32_t)(Q_TILE / 2) : 0u);
        for (int k = 0; itemAt(k, q0, row0, h, isTrip, isPair); ++k) {
          if (k > 0) barWait(qEmpty, (uint32_t)((k - 1) & 1));
          const int qC0 = p.qHp ? 0 : (h * D), qR0 = row0 + h * p.qHp;
          barExpect(qFull, isTrip ? (3u * qB) : (4u * qB));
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
      const bool qb = (LF_Q16_BYTES != 0) && APPROX && p.qBytes;
      const uint32_t qB = qb ? (uint32_t)(Q_TILE / 2) : (uint32_t)Q_TILE;
      const uint32_t qDst = su(smem) + O_Q + (qb ? (uint32_t)(Q_TILE / 2) : 0u);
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
        barExpect(qFull, isTrip ? (3u * qB) : (4u * qB));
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
    bool decodedQ8 = false;
    if constexpr (LF_Q16_BYTES != 0 && APPROX) {
      if (p.qBytes) {
        decodedQ8 = true;
        auto loadQ8Row4 = [&](uint32_t tileOff, int rowInTile, uint2 (&e)[2]) __attribute__((always_inline)) {
          const uint8_t* src = smem + tileOff + 8192u + (uint32_t)rowInTile * 2048u;
#pragma unroll
          for (int rr = 0; rr < 2; ++rr) {
            const int r = warp * 16 + g + rr * 8;
            const uint32_t off = (uint32_t)r * 32u + ((((uint32_t)tig >> 1) ^ (((uint32_t)r >> 2) & 1u)) << 4) + (((uint32_t)tig & 1u) << 3);
            e[rr] = *reinterpret_cast<const uint2*>(src + off);
          }
        };
        auto storeQ8Row4 = [&](uint32_t tileOff, int rowInTile, const uint2 (&e)[2]) __attribute__((always_inline)) {
          uint8_t* dst = smem + tileOff + (uint32_t)rowInTile * 4096u;
#pragma unroll
          for (int rr = 0; rr < 2; ++rr) {
            const int r = warp * 16 + g + rr * 8;
            const uint32_t off = (uint32_t)r * 64u + ((((uint32_t)tig) ^ (((uint32_t)r >> 1) & 3u)) << 4);
            uint32_t h0, h1, h2, h3;
            asm("cvt.rn.f16x2.e4m3x2 %0, %1;\n" : "=r"(h0) : "h"((uint16_t)(e[rr].x & 0xffffu)));
            asm("cvt.rn.f16x2.e4m3x2 %0, %1;\n" : "=r"(h1) : "h"((uint16_t)(e[rr].x >> 16)));
            asm("cvt.rn.f16x2.e4m3x2 %0, %1;\n" : "=r"(h2) : "h"((uint16_t)(e[rr].y & 0xffffu)));
            asm("cvt.rn.f16x2.e4m3x2 %0, %1;\n" : "=r"(h3) : "h"((uint16_t)(e[rr].y >> 16)));
            *reinterpret_cast<uint4*>(dst + off) = make_uint4(h0, h1, h2, h3);
          }
        };
        if constexpr (QWG) {
          if (PAIR8 != 1 && isTrip) {
            uint2 e0[2], e1[2], e2[2];
            loadQ8Row4(O_Q,               wg, e0);
            loadQ8Row4(O_Q + Q_TILE,      wg, e1);
            loadQ8Row4(O_Q + 2u * Q_TILE, wg, e2);
            asm volatile("barrier.cta.sync 5, 512;\n" ::: "memory");
            storeQ8Row4(O_Q,               wg, e0);
            storeQ8Row4(O_Q + Q_TILE,      wg, e1);
            storeQ8Row4(O_Q + 2u * Q_TILE, wg, e2);
            asm volatile("fence.proxy.async.shared::cta;\n" ::: "memory");
            asm volatile("barrier.cta.sync 5, 512;\n" ::: "memory");
          } else {
            const uint32_t qWgOff = O_Q + (uint32_t)wg * Q_TILE;
            uint2 e0[2], e1[2], e2[2], e3[2];
            loadQ8Row4(qWgOff, 0, e0); storeQ8Row4(qWgOff, 0, e0);
            loadQ8Row4(qWgOff, 1, e1); storeQ8Row4(qWgOff, 1, e1);
            loadQ8Row4(qWgOff, 2, e2);
            loadQ8Row4(qWgOff, 3, e3);
            asm volatile("barrier.cta.sync %0, 128;\n" :: "r"(wg + 1) : "memory");
            storeQ8Row4(qWgOff, 2, e2);
            storeQ8Row4(qWgOff, 3, e3);
            asm volatile("fence.proxy.async.shared::cta;\n" ::: "memory");
            asm volatile("barrier.cta.sync %0, 128;\n" :: "r"(wg + 1) : "memory");
          }
        } else {
          uint2 e0[2], e1[2];
          loadQ8Row4(O_Q,               wg, e0);
          loadQ8Row4(O_Q + Q_TILE,      wg, e1);
          asm volatile("barrier.cta.sync 5, 512;\n" ::: "memory");
          storeQ8Row4(O_Q,               wg, e0);
          storeQ8Row4(O_Q + Q_TILE,      wg, e1);
          loadQ8Row4(O_Q + 2u * Q_TILE, wg, e0);
          if (!isTrip) loadQ8Row4(O_Q + 3u * Q_TILE, wg, e1);
          asm volatile("barrier.cta.sync 5, 512;\n" ::: "memory");
          storeQ8Row4(O_Q + 2u * Q_TILE, wg, e0);
          if (!isTrip) storeQ8Row4(O_Q + 3u * Q_TILE, wg, e1);
          asm volatile("fence.proxy.async.shared::cta;\n" ::: "memory");
          asm volatile("barrier.cta.sync %0, 128;\n" :: "r"(wg + 1) : "memory");
        }
      }
    }
    if (!decodedQ8 && !p.qPre) {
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


template <int LAST, bool GATED>
static void run16_4x4(const Params& p, int sms, bool useRh, cudaStream_t stream, bool usePdl) {
  constexpr size_t SMEM = 198704;
  static const bool fl192s = true;
  static const int flSplit16Env = -1;
  const bool flSplit16 = (flSplit16Env >= 0) ? (flSplit16Env != 0) : (sms >= 132);
  static const int fl16KvFirst = 1;
  static const int fl16_3w = (sms >= 132 ? 1 : 0);
  const bool useApprox = p.approx && fl192s && p.outSc >= 16.f;
  if (p.qBytes && (!LF_Q16_BYTES || !useApprox)) {
    fprintf(stderr, "flash90_4x4: p.qBytes requires LF_Q16_BYTES && useApprox (n=%d, outSc=%g)\n", p.n, p.outSc);
    exit(1);
  }
  if (p.out8 && (!LF_O16_BYTES || !useApprox || GATED)) {
    fprintf(stderr, "flash90_4x4: p.out8 requires LF_O16_BYTES && useApprox && !GATED (n=%d, outSc=%g)\n", p.n, p.outSc);
    exit(1);
  }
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


}  // namespace fl90
