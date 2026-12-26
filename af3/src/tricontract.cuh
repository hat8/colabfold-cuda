// The triangle multiplication's bf16 contraction (af3's pair track and ESMFold2's 256-channel one)
#pragma once
#include "common.cuh"
#include "tc8_90.cuh"
#include "ctr16pp.cuh"
#include "ctr400s.cuh"
#include "fp8pair.h"

// The bf16 contraction, one np x np GEMM per channel. cuBLAS's default picks a 64x256 tile from
// np 152 to 392 (cuBLAS 12, A100), where a 128x128 tile is up to a quarter faster - 66.5 against
// 84.7 us at np 264 (261 tokens), 83 against 111 at 336, 31 against 39 at 200 - and level at 360
// and up, where the default takes it itself; below ~192 the default wins. So there, cuBLASLt with
// the heuristic list's first 128x128 candidate: a fixed rule, never a timing, so the choice (and
// the output) is the same every run.
// planAll (ESMFold2, whose single trunk pass has no CUDA graph to hide host time): a cached cuBLASLt plan
// at every np - cuBLASLt's own first candidate outside the 128x128 window - because cuBLAS's per-call
// choice for a bf16 batched GEMM cost ~60 us of host a call (ESMFold2 at 261 tokens: 11.5 ms of idle GPU)
// A bf16 batched GEMM (bf16 out, f32 accumulation), as cublasGemmStridedBatchedEx - but past 1e10 multiply-adds a
// channel with the algorithm cuBLASLt's heuristic picks for ONE channel's GEMM, run over the batch: there cuBLAS 12's
// batched heuristic (A100) turns to 64x64 tiles at 80-150 TFLOP/s, where the single-matrix pick (a 256x128 or 128x256
// tile, 15 stages) runs the whole batch at 260-277 - a 6,916-token fold's blocks (6928 x 872 x 6928, 128 channels) 135
// -> 39 ms, np 5000 whole 88 -> 29 ms per 32 channels, level at np 2976. A plan a shape, cached; the choice is
// cuBLASLt's own list, never a timing
// ...and where that one-channel plan starts, by card. The A10G (8.6) and the L40S (8.9) run cuBLAS's batched pick far below
// their peak from np ~1,200 and ~1,400, where the one-channel pick does not: an A10G at 128 channels np 1,200 8.50 -> 7.64 ms,
// 1,504 17.6 -> 13.2, 2,000 44.3 -> 31.5; an L40S np 1,408 4.87 -> 4.49 ms, 2,000 16.2 -> 11.6 (256 channels 33.7 -> 23.0),
// both arms the same at every np from 1,200 / 1,400 to 2,112, 128 and 256 channels (standalone, 2026-12-22). Below those it is
// mixed (an L40S's np 1,312 4.6% slower), and an A100 or H100 gains nothing at any np, so they keep 1e10.
// --define=LF_TC_ONE_CARD=0: 1e10 on every card
#ifndef LF_TC_ONE_CARD
#define LF_TC_ONE_CARD 1
#endif
inline double oneChannelFrom() {
  static const double from = [] {
    const int cc = ccOf();
    if (LF_TC_ONE_CARD && cc == 86) return 1.7e9;      // np 1,200 (1.73e9) on; 1,104 (1.35e9) off
    if (LF_TC_ONE_CARD && cc == 89) return 2.7e9;      // np 1,400 (2.74e9) on; 1,312 (2.26e9) off
    return 1e10;
  }();
  return from;
}
// ...and a small Blackwell card (an RTX PRO 4000, sm_120, 70 SMs): square planes of 152 to 1,408 take a tile by np. Below np 696 cuBLAS's
// batched pick there is mostly 32 x 32 and the batched offers hold nothing over 64 x 64, so the larger tiles come from one channel's. 128
// channels, both arms, us a call, cuBLAS / this: np 200 105, 145 / 73, 74; 400 577, 822 / 338, 327; 600 2,301, 2,788 / 1,207, 1,078; 1,008
// 4,575, 3,939 / 3,133, 3,037; 1,408 10,034, 9,983 / 7,689, 7,517. The table is that card's, not timed at another SM count. The bytes are
// cuBLAS's own but where np % 64 is 40 or 56 below 576 (last digits of a few hundred values a plane, both as far from float64's).
// --define=LF_TC_SM12_TILES=0: off
#ifndef LF_TC_SM12_TILES
#define LF_TC_SM12_TILES 1
#endif
// ...and an H100 or H200 of 132 SMs, more than 128 channels: cuBLAS's own pick for the 16-bit product is 6 to 37% behind the best offer at
// most sizes, and the rows' stride matters as much as the tile. M x M x M at 256 channels, us a call, cuBLAS on rows of M rounded to 16 /
// the best offer on rows rounded to 64: 400 121 / 99, 648 458 / 291, 800 591 / 461, 1,000 964 / 770, 1,200 1,555 / 1,342, 1,400 2,357 /
// 2,053; every M from 200 to 1,408 in 8s, the median of four rounds in both orders, 12.5% less on average. The pair's tile grid runs
// flat only over planes with no padding, though (triin90.cuh's Grid), which is worth more than the stride below about 900 tokens: `pad`
// says which. {tile on rows of 64, tile on rows of M, pad}, M = 200, 208 ... 1,408; tile 0: cuBLAS's pick.
// --define=LF_TRI16_LD=0: off; 2: pad wherever a plane is not already flat on rows of 64 (a control)
#ifndef LF_TRI16_LD
#define LF_TRI16_LD 1
#endif
struct Tri16At { short padded, flat; bool pad; };
inline const Tri16At* tri16At(int m) {
  static const Tri16At T[] = {
      {330,211,0}, {331,412,0}, {332,217,0}, {220,333,0}, {223,223,0}, {226,20,0}, {20,229,0}, {15,15,0}, {323,178,0}, {323,235,0}, {239,184,0}, {239,151,0},
      {325,188,0}, {325,243,0}, {0,0,1}, {0,0,0}, {251,0,0}, {0,166,0}, {0,0,0}, {0,0,0}, {33,259,0}, {0,0,0}, {0,0,0}, {209,209,0},
      {330,211,0}, {330,333,0}, {331,217,0}, {331,333,0}, {333,184,0}, {333,333,0}, {333,0,1}, {334,334,0}, {0,224,0}, {28,0,0}, {0,23,0}, {0,195,0},
      {417,417,0}, {20,23,0}, {21,24,0}, {20,20,0}, {459,145,0}, {460,467,0}, {166,0,1}, {151,151,0}, {166,184,1}, {166,151,0}, {151,0,1}, {209,209,0},
      {407,423,0}, {29,29,0}, {407,423,0}, {30,29,0}, {29,197,1}, {30,29,0}, {29,0,1}, {29,29,0}, {197,197,0}, {197,197,0}, {197,197,0}, {197,197,0},
      {201,201,1}, {0,201,0}, {201,201,1}, {184,184,0}, {184,495,0}, {406,0,0}, {459,24,0}, {20,151,0}, {189,24,0}, {20,32,0}, {407,24,1}, {20,20,0},
      {29,29,1}, {30,0,0}, {29,197,1}, {30,30,0}, {197,197,1}, {197,419,0}, {197,197,1}, {197,197,0}, {406,406,1}, {184,421,0}, {184,356,1}, {184,184,0},
      {29,414,1}, {201,414,1}, {189,414,1}, {29,29,0}, {29,32,0}, {458,458,0}, {29,194,0}, {458,458,0}, {151,0,1}, {458,458,1}, {151,0,1}, {29,29,0},
      {197,24,0}, {184,500,0}, {197,230,0}, {197,197,0}, {184,23,1}, {184,23,1}, {201,0,1}, {20,20,0}, {201,0,0}, {201,470,0}, {201,201,1}, {201,201,0},
      {32,32,1}, {0,0,1}, {413,32,1}, {29,29,0}, {166,139,1}, {166,460,0}, {166,0,1}, {29,0,0}, {32,154,0}, {184,0,1}, {32,154,1}, {184,184,0},
      {201,0,0}, {197,0,0}, {0,0,1}, {201,201,0}, {201,0,1}, {201,0,1}, {201,0,1}, {201,201,0}, {409,417,0}, {409,201,0}, {0,0,0}, {0,0,0},
      {0,0,0}, {30,0,1}, {0,0,1}, {29,29,0}, {166,460,1}, {166,0,1}, {166,460,1}, {458,458,0}, {166,460,1}, {460,0,1}, {460,458,1}, {201,201,0},
      {415,415,1}, {409,409,0}, {201,0,1}, {201,201,1}, {409,0,1}, {409,416,1}, {201,416,1}, {201,201,0},
  };
  static_assert(sizeof(T) / sizeof(T[0]) == (1408 - 200) / 8 + 1);
  static const bool on = LF_TRI16_LD && ccOf() == 90 && gemm16Sms() >= 128;
  return on && m >= 200 && m <= 1408 && m % 8 == 0 ? &T[(m - 200) / 8] : nullptr;
}
// The row stride of a 256-channel 16-bit product's planes for n tokens (np: the stride without this rule)
inline int tri16Ld(int n, int np) {
  const int m = (n + 7) / 8 * 8;
  const Tri16At* t = tri16At(m);
  if (!t) return np;
  return n == m && !(LF_TRI16_LD == 2 ? n % 64 != 0 : t->pad) ? n : (n + 63) / 64 * 64;
}
// ...and a large RTX 50 or RTX PRO card (sm_120, timed on an RTX PRO 6000 of 188 SMs), square planes from 200: cuBLAS's own pick for the batch
// is a 32 x 32 tile up to 690 and a 64 x 64 one above, and the batch's offers hold better. 128 channels, A^T B and A B^T, ms a call, cuBLAS / this:
// 200 0.032, 0.047 / 0.024, 0.024; 400 0.18, 0.29 / 0.09, 0.09; 608 0.56, 0.82 / 0.29, 0.28; 800 0.63, 0.57 / 0.56, 0.56; 1,008 1.33, 1.14 /
// 0.93, 0.88; 1,408 at 256 channels 6.20, 5.92 / 4.77, 4.26. Every plane from 200 to 1,408 in 8s, the median of three rounds in both orders:
// 31% less on average for A^T B and 39% for A B^T, 1% behind the best offer. `nt`: A B^T. --define=LF_TC_BIG12_TILES=0: off
#ifndef LF_TC_BIG12_TILES
#define LF_TC_BIG12_TILES 1
#endif
inline int bf16TileBig(bool nt, int m) {
  if (LF_TC_BIG12_TILES && ccOf() == 120 && gemm16Sms() >= 150 && m >= 200 && m <= 1408) {
    if (m < 696) return 15;
    if (m > 1152 && m <= 1240) return 20;
    return nt && m > 1344 ? 21 : 19;
  }
  // ...and a large sm_89 card (an L40S, 142 SMs), from 696, where cuBLAS's own pick turns to a 64 x 64 tile: a 128 x 64 one, a 128 x 128 where m is
  // an odd multiple of 8. 128 channels, A^T B and A B^T, ms a call: 800 1.38, 1.36 / 1.06, 0.98; 1,008 2.61, 2.47 / 1.90, 1.75; 1,200 4.03, 4.22 /
  // 3.23, 3.07; 1,408 6.72, 6.15 / 4.43, 4.60; 20 to 34% less at the multiples of 16 the planes have. QWEN3 found cuBLAS's pick behind on an
  // RTX 4500 Ada (60 SMs), where this table is not timed. --define=LF_TC_BIG89_TILES=0: off
#ifndef LF_TC_BIG89_TILES
#define LF_TC_BIG89_TILES 1
#endif
  // (to 1,392: from 1,408 on oneChannelFrom's plan is the faster one, 1 to 2% of a 1,400-token trunk on MAIZE's L40S)
  if (LF_TC_BIG89_TILES && ccOf() == 89 && gemm16Sms() >= 100 && m >= 696 && m < 1408) return m % 16 ? 20 : 18;
  return 0;
}
// A plane under 640 tokens there is a multiple of 16 as well (from 640 it is on every card): the odd multiples of 8 take 20 to 45% longer than the
// next even one (584 0.37 ms, 592 0.29; 600 0.41, 608 0.29)
inline bool triPlane16(int n) { return n >= 640 || (LF_TC_BIG12_TILES && n >= 200 && ccOf() == 120 && gemm16Sms() >= 150); }
inline int bf16Tile(int m, int n, int k, int ld = 0, int batch = 0, bool nt = false) {
  if (m == n && n == k) if (const int t = bf16TileBig(nt, m)) return t;
  if (m == n && n == k && batch > 128) {
    if (const Tri16At* t = tri16At(m)) {
      const int tile = ld == (m + 63) / 64 * 64 ? t->padded : ld == m ? t->flat : 0;
      if (tile) return tile;
    }
  }
  if (!LF_TC_SM12_TILES || m != n || n != k || m < 152 || m > 1408 || ccOf() != 120 || gemm16Sms() >= 150) return 0;
  return m > 1152 ? 23 : m > 608 ? 20 : m > 448 || (m > 336 && m % 16) ? 18 : 15;
}
inline void bf16Gemms(cublasOperation_t ta, cublasOperation_t tb, int m, int nn, int k, float alpha,
                      const __nv_bfloat16* A, int lda, long long sA, const __nv_bfloat16* B, int ldb, long long sB,
                      __nv_bfloat16* Cm, int ldc, long long sC, int batch) {
  const float zero = 0.f;
  const int tile = bf16Tile(m, nn, k, lda == ldb && ldb == ldc ? lda : 0, batch, ta == CUBLAS_OP_N);
  if (tile || (double)m * nn * k >= oneChannelFrom()) {
    struct Plan { cublasLtMatmulDesc_t op; cublasLtMatrixLayout_t la, lb, lc; cublasLtMatmulAlgo_t algo; uint32_t al[4]; bool ok; };
    static LF_TLS cublasLtHandle_t lt = nullptr;
    static LF_TLS std::map<std::tuple<int, int, int, int, int, int, int, int, long long, long long, long long, int>, Plan> plans;
    if (!lt) CB(cublasLtCreate(&lt));
    auto key = std::make_tuple((int)ta, (int)tb, m, nn, k, lda, ldb, ldc, sA, sB, sC, batch);
    auto it = plans.find(key);
    if (it == plans.end()) {
      Plan pl{};
      CB(cublasLtMatmulDescCreate(&pl.op, CUBLAS_COMPUTE_32F, CUDA_R_32F));
      CB(cublasLtMatmulDescSetAttribute(pl.op, CUBLASLT_MATMUL_DESC_TRANSA, &ta, sizeof(ta)));
      CB(cublasLtMatmulDescSetAttribute(pl.op, CUBLASLT_MATMUL_DESC_TRANSB, &tb, sizeof(tb)));
      auto layout = [&](int rows, int cols, int ld, long long stride, int count) {
        cublasLtMatrixLayout_t l; CB(cublasLtMatrixLayoutCreate(&l, CUDA_R_16BF, rows, cols, ld));
        if (count > 1) {
          CB(cublasLtMatrixLayoutSetAttribute(l, CUBLASLT_MATRIX_LAYOUT_BATCH_COUNT, &count, sizeof(count)));
          CB(cublasLtMatrixLayoutSetAttribute(l, CUBLASLT_MATRIX_LAYOUT_STRIDED_BATCH_OFFSET, &stride, sizeof(stride)));
        }
        return l;
      };
      const int ar = ta == CUBLAS_OP_N ? m : k, ac = ta == CUBLAS_OP_N ? k : m;
      const int br = tb == CUBLAS_OP_N ? k : nn, bc = tb == CUBLAS_OP_N ? nn : k;
      cublasLtMatrixLayout_t a1 = layout(ar, ac, lda, 0, 1), b1 = layout(br, bc, ldb, 0, 1), c1 = layout(m, nn, ldc, 0, 1);
      pl.la = layout(ar, ac, lda, sA, batch); pl.lb = layout(br, bc, ldb, sB, batch); pl.lc = layout(m, nn, ldc, sC, batch);
      cublasLtMatmulPreference_t pref; CB(cublasLtMatmulPreferenceCreate(&pref));
      size_t ws = 0;     // no workspace: captured in a CUDA graph as it is
      CB(cublasLtMatmulPreferenceSetAttribute(pref, CUBLASLT_MATMUL_PREF_MAX_WORKSPACE_BYTES, &ws, sizeof(ws)));
      cublasLtMatmulHeuristicResult_t res[32]; int got = 0, more = 0;
      // (64 x 64: the batch's offers. An error is no offer)
      if (tile && cublasLtMatmulAlgoGetHeuristic(lt, pl.op, pl.la, pl.lb, pl.lc, pl.lc, pref, 16, res, &got) != CUBLAS_STATUS_SUCCESS) got = 0;
      const int batched = got;
      if (cublasLtMatmulAlgoGetHeuristic(lt, pl.op, a1, b1, c1, c1, pref, tile ? 16 : 8, res + got, &more) != CUBLAS_STATUS_SUCCESS) more = 0;
      got += more;
      for (int i = 0; i < got && !pl.ok; ++i) {
        cublasLtMatmulHeuristicResult_t chk;
        int t = 0, splitk = 1; size_t sz;
        if (tile && res[i].state == CUBLAS_STATUS_SUCCESS) {
          CB(cublasLtMatmulAlgoConfigGetAttribute(&res[i].algo, CUBLASLT_ALGO_CONFIG_TILE_ID, &t, sizeof(t), &sz));
          CB(cublasLtMatmulAlgoConfigGetAttribute(&res[i].algo, CUBLASLT_ALGO_CONFIG_SPLITK_NUM, &splitk, sizeof(splitk), &sz));
        }
        // (an offer made for the batch needs no check, and on an H100 the check finds each one short of 4 bytes of workspace)
        if (i < batched && res[i].state == CUBLAS_STATUS_SUCCESS && t == tile && splitk <= 1 && res[i].workspaceSize == 0) { pl.algo = res[i].algo; pl.ok = true; break; }
        if (res[i].state == CUBLAS_STATUS_SUCCESS && (!tile || (t == tile && splitk <= 1)) &&
            cublasLtMatmulAlgoCheck(lt, pl.op, pl.la, pl.lb, pl.lc, pl.lc, &res[i].algo, &chk) == CUBLAS_STATUS_SUCCESS &&
            chk.workspaceSize == 0) { pl.algo = res[i].algo; pl.ok = true; }
      }
      CB(cublasLtMatmulPreferenceDestroy(pref));
      cublasLtMatrixLayoutDestroy(a1); cublasLtMatrixLayoutDestroy(b1); cublasLtMatrixLayoutDestroy(c1);
      const cublasLtMatmulAlgoCapAttributes_t cap[4] = { CUBLASLT_ALGO_CAP_MIN_ALIGNMENT_A_BYTES, CUBLASLT_ALGO_CAP_MIN_ALIGNMENT_B_BYTES,
                                                         CUBLASLT_ALGO_CAP_MIN_ALIGNMENT_C_BYTES, CUBLASLT_ALGO_CAP_MIN_ALIGNMENT_D_BYTES };
      size_t sz;
      if (pl.ok) for (int i = 0; i < 4; ++i) CB(cublasLtMatmulAlgoCapGetAttribute(&pl.algo, cap[i], &pl.al[i], sizeof(uint32_t), &sz));
      it = plans.emplace(key, pl).first;
    }
    const Plan& pl = it->second;
    const auto on = [](const void* p, uint32_t al) { return !al || (uintptr_t)p % al == 0; };
    if (pl.ok && on(A, pl.al[0]) && on(B, pl.al[1]) && on(Cm, pl.al[2]) && on(Cm, pl.al[3])) {     // (else cuBLAS's own pick, below)
      CB(cublasLtMatmul(lt, pl.op, &alpha, A, pl.la, B, pl.lb, &zero, Cm, pl.lc, Cm, pl.lc, &pl.algo, nullptr, 0, STREAM));
      return;
    }
  }
  CB(cublasGemmStridedBatchedEx(H, ta, tb, m, nn, k, &alpha, A, CUDA_R_16BF, lda, sA, B, CUDA_R_16BF, ldb, sB, &zero,
    Cm, CUDA_R_16BF, ldc, sC, batch, CUBLAS_COMPUTE_32F, CUBLAS_GEMM_DEFAULT_TENSOR_OP));
}
// The contraction in the OUTGOING layout for either direction (the incoming one's operands written transposed, RectMap's
// T): p[c][i][j] = sum_k a[c][i][k] b[c][j][k], the contracted index contiguous in both - the only layout an FP8 GEMM
// takes. fp8: a and b e4m3 (unscaled: the operands sit well inside its range - folds within 0.03 A of bf16's, emulated),
// through cuBLASLt into a bf16 product; else bf16 (bf16Gemms)
// C (m x n, bf16 or `ct`, column-major, ld ldc) = A^T B, A k x m (ld lda) and B k x n (ld ldb) e4m3 - the one layout
// (TN) an FP8 GEMM takes, batched over `batch` at the given strides; f32 accumulation. A plan a shape, cached
// The cuBLASLt plan fp8GemmTN takes: by its tile, from a table or a rule, never timed at run time (two processes timed one shape to two
// plans, and so to two outputs). 0, or a tile that is not among the offers: the heuristic's first offer.
//   Ada, Blackwell (sm_89, sm_120, sm_121): tile 20 everywhere. Every plane from 208 to 1,408 in steps of 16, 128 and 256 channels, bf16
//   and e4m3 products: an RTX PRO 6000's first offers are 21-27% off the best on average and tile 20 0.3% or less, an L40S's 6-11% and 0.4-2%.
//   H100, B200: no one tile, so the square planes whose first offer is 1% or more slower (the mean 7-10%, 816 on an H100 70%). The winner
//   hardly depends on the channels (320, 384 and 448 timed on the H100 too), so the idle planes of liveunits.cuh change nothing.
// Timed with cuBLASLt 12.8's 16 offers; a release that offers other tiles falls back to its own first.
inline int lt8Tile(int m, int n, int k, int lda, bool e8, int batch = 0) {
  const int cc = ccOf();
  // ...but the denoiser's shapes (768 or 1,536 in, tokens x samples columns), on a small sm_120 card (an RTX PRO 4000, 70 SMs, the only
  // count timed): tile 18, 128 x 64, the same bytes. 768 -> 768 from 1,025 to 1,440 rows 17 to 24% less, 1,536 -> 768 1 to 7% from 704 and
  // 20 to 26% from 1,040, 768 -> 3,072 up to 5% at 736 to 1,024. 20 where 18 is not offered. --define=LF_LT8_DIFF_TILE=0: 20 everywhere
#ifndef LF_LT8_DIFF_TILE
#define LF_LT8_DIFF_TILE 1
#endif
  if (LF_LT8_DIFF_TILE && cc == 120 && !e8 && m != n && (k == 768 || k == 1536) && gemm16Sms() < 150 &&
      ((m == 768 && n >= (k == 768 ? 1025 : 704) && n <= 1440) || (m == 3072 && n >= 736 && n <= 1024))) return 18;
  if (cc != 90 && cc != 100) return 20;
  if (m != n || n != k) return 0;
#ifndef LF_TRI_SXM_TILES
#define LF_TRI_SXM_TILES 1
#endif
#ifndef LF_TRI_LD_TILES
#define LF_TRI_LD_TILES 1
#endif
  static const int sms = [] { int dev = 0, n = 114; CK(cudaGetDevice(&dev)); CK(cudaDeviceGetAttribute(&n, cudaDevAttrMultiProcessorCount, dev)); return n; }();
  const bool sxm = LF_TRI_SXM_TILES && cc == 90 && sms >= 128;
  if (cc == 90 && m == 1200 && lda == 1280 && (e8 || sxm)) return 201;
  if (sxm) {
    if (m == 2048) return 201;
    if (m == 4096) return e8 ? 29 : 24;
  }
  // ...and more than 128 channels, where the tables below are 3% or more behind the best offer: {m, row stride, tile for a bf16 product, for an
  // e4m3 one; 0: the tables}. 256 channels, m 208 to 1,408 in 16s on rows of m and of m to 32 and 64, the median of four rounds in both
  // orders, the winner ahead in all four. 1,008 on rows of 1,024 (ESMFold2 --fp8 at 1,000 tokens): 514 -> 442 us. The same bytes.
  // --define=LF_TRI_W256_TILES=0: off
#ifndef LF_TRI_W256_TILES
#define LF_TRI_W256_TILES 1
#endif
  if (LF_TRI_W256_TILES && sxm && batch > 128) {
    static const short W[][4] = {
        {400, 448, 330, 0}, {464, 512, 0, 29}, {496, 512, 0, 23}, {656, 656, 197, 201}, {656, 704, 0, 201}, {672, 672, 197, 0}, {672, 704, 197, 0},
        {720, 768, 406, 0}, {736, 768, 29, 151}, {752, 768, 0, 151}, {784, 832, 29, 0}, {800, 832, 29, 30}, {816, 832, 0, 235}, {848, 864, 201, 0},
        {864, 864, 0, 240}, {864, 896, 0, 184}, {880, 896, 0, 165}, {896, 896, 29, 0}, {912, 928, 458, 151}, {928, 928, 458, 151}, {928, 960, 151, 151},
        {944, 960, 458, 151}, {960, 960, 0, 29}, {976, 992, 0, 201}, {992, 992, 201, 201}, {1008, 1024, 0, 406}, {1024, 1024, 29, 0}, {1040, 1056, 0, 201},
        {1040, 1088, 201, 201}, {1088, 1088, 184, 0}, {1104, 1120, 0, 166}, {1120, 1120, 0, 221}, {1120, 1152, 0, 30}, {1136, 1152, 406, 0}, {1152, 1152, 0, 184},
        {1168, 1168, 416, 0}, {1168, 1184, 0, 201}, {1168, 1216, 0, 201}, {1184, 1184, 201, 201}, {1184, 1216, 201, 201}, {1200, 1216, 201, 0}, {1232, 1248, 0, 201},
        {1248, 1248, 29, 0}, {1264, 1264, 0, 23}, {1264, 1280, 0, 29}, {1312, 1312, 0, 151}, {1312, 1344, 0, 151}, {1344, 1344, 197, 0}, {1360, 1376, 0, 409},
        {1360, 1408, 201, 201},
    };
    for (const auto& e : W) if (e[0] == m && e[1] == lda) { if (const int t = e[e8 ? 3 : 2]) return t; break; }
  }
  // H100 (CUDA 12.8) (m, lda)-keyed FP8 tiles for widened planes (lda != m, C=128..448): stock H16/H8 were timed at lda == m
  // and lose 2..17% on widened strides (C263 / wide-C LF_TRI8_STRIDE / m=1200 ld=1216). Off: --define=LF_TRI_LD_TILES=0
  if (LF_TRI_LD_TILES && cc == 90 && lda != m) {
    static const short H16Ld[][3] = {
        {592, 640, 29}, {624, 640, 29}, {656, 672, 197}, {656, 704, 197}, {736, 768, 23}, {784, 832, 338},
        {816, 832, 338}, {848, 896, 406}, {864, 896, 184}, {912, 960, 458}, {944, 960, 29}, {976, 1024, 406},
        {992, 1024, 184}, {1008, 1024, 406}, {1104, 1120, 465}, {1104, 1152, 166}, {1120, 1152, 421}, {1136, 1152, 421},
        {1168, 1184, 416}, {1168, 1216, 201}, {1200, 1216, 227}, {1232, 1280, 201}, {1248, 1280, 29}, {1264, 1280, 29},
        {1328, 1344, 460}, {1392, 1408, 409},
    };
    static const short H8Ld[][3] = {
        {592, 608, 423}, {592, 640, 29}, {624, 640, 29}, {656, 672, 201}, {656, 704, 165}, {720, 768, 406},
        {848, 896, 406}, {864, 896, 240}, {912, 960, 151}, {944, 960, 458}, {976, 1024, 201}, {992, 1024, 201},
        {1104, 1152, 460}, {1136, 1152, 209}, {1200, 1216, 201}, {1232, 1248, 195}, {1232, 1280, 201},
        {1264, 1280, 195}, {1392, 1408, 409},
    };
    const auto findLd = [&](const auto& t) { for (const auto& e : t) if (e[0] == m && e[1] == lda) return (int)e[2]; return 0; };
    if (const int t = e8 ? findLd(H8Ld) : findLd(H16Ld)) return t;
  }
  static const short H16[][2] = {
      {272, 235}, {288, 151}, {304, 243}, {320, 29}, {336, 251}, {384, 28}, {400, 266}, {416, 184}, {432, 184}, {448, 29},
      {480, 30}, {496, 201}, {512, 20}, {528, 460}, {544, 151}, {576, 184}, {592, 243}, {608, 30}, {624, 412}, {640, 29},
      {656, 495}, {688, 201}, {736, 151}, {784, 29}, {800, 465}, {816, 419}, {832, 184}, {848, 421}, {864, 414}, {880, 409},
      {896, 165}, {912, 465}, {928, 195}, {944, 465}, {960, 29}, {976, 23}, {1008, 23}, {1024, 20}, {1056, 201}, {1104, 139},
      {1120, 465}, {1136, 154}, {1152, 184}, {1216, 201}, {1264, 502}, {1280, 184}, {1296, 460}, {1312, 458}, {1328, 467},
      {1360, 419}, {1376, 201}, {1392, 421},
  };
  static const short H8[][2] = {
      {208, 215}, {224, 221}, {240, 227}, {272, 235}, {288, 151}, {304, 243}, {320, 30}, {336, 251}, {352, 255}, {368, 28},
      {400, 268}, {416, 184}, {432, 184}, {448, 29}, {464, 276}, {480, 30}, {496, 201}, {528, 166}, {544, 151}, {592, 243},
      {608, 30}, {624, 215}, {640, 29}, {656, 495}, {672, 221}, {688, 201}, {720, 23}, {768, 29}, {784, 338}, {800, 421},
      {816, 236}, {832, 184}, {848, 240}, {864, 221}, {880, 221}, {896, 29}, {976, 23}, {1008, 23}, {1024, 201}, {1056, 201},
      {1072, 236}, {1136, 154}, {1168, 227}, {1200, 244}, {1216, 201}, {1232, 23}, {1264, 248}, {1280, 29}, {1360, 236},
      {1376, 201}, {1392, 240},
  };
  static const short B16[][2] = {
      {256, 20}, {272, 26}, {304, 243}, {336, 408}, {352, 409}, {368, 32}, {384, 32}, {432, 29}, {544, 458}, {576, 535}, {592, 423},
      {640, 29}, {656, 24}, {672, 414}, {688, 232}, {704, 209}, {720, 232}, {736, 23}, {768, 23}, {832, 570}, {864, 414},
      {880, 414}, {896, 32}, {928, 32}, {960, 32}, {992, 23}, {1024, 23}, {1104, 232}, {1136, 177}, {1184, 23}, {1216, 23},
      {1232, 513}, {1248, 23}, {1264, 502}, {1280, 23}, {1296, 472}, {1312, 232}, {1344, 32}, {1376, 421}, {1392, 443}, {1408, 201},
  };
  static const short B8[][2] = {
      {272, 235}, {304, 243}, {320, 29}, {352, 409}, {368, 32}, {384, 32}, {512, 23}, {544, 194}, {592, 423}, {640, 29}, {656, 24},
      {672, 414}, {704, 23}, {720, 232}, {736, 23}, {752, 24}, {768, 23}, {864, 414}, {880, 423}, {896, 32}, {928, 32}, {960, 32},
      {992, 23}, {1024, 23}, {1088, 32}, {1104, 232}, {1136, 177}, {1152, 32}, {1184, 23}, {1216, 23}, {1232, 24}, {1248, 23},
      {1264, 502}, {1280, 23}, {1312, 414}, {1344, 32}, {1360, 443}, {1376, 443}, {1392, 443}, {1408, 201},
  };
  const auto find = [&](const auto& t) { for (const auto& e : t) if (e[0] == m) return (int)e[1]; return 0; };
  return cc == 90 ? (e8 ? find(H8) : find(H16)) : (e8 ? find(B8) : find(B16));
}
// The workspace of cuBLASLt's FP8 plans, held from the first eager product on whether that one wants it or not: a captured pass can
// take a plan its eager pass did not - the triangle's e4m3 product, whose scales the first pass finds - and cannot allocate. At 529
// to 544 tokens that plan alone wants one, while the eager product there is tc8's own kernel: every --fp8 --approx fold of a
// 128-channel model on Hopper stopped. So triContractTN asks for it too, before its kernels
constexpr size_t FP8LT_WS = 1 << 20;
// The eager hold is a preference. If no plan fits, the fallback can use the full limit.
constexpr size_t TRI_FP8_WS_LIMIT = 32u << 20;
static_assert(FP8LT_WS <= TRI_FP8_WS_LIMIT);
inline void fp8LtHold() { (void)scratch<unsigned char>("tri.fp8ws", FP8LT_WS); }
inline void fp8GemmTN(int m, int n, int k, float alpha, const void* A, int lda, long long sA, const void* B, int ldb,
                      long long sB, void* Cm, int ldc, long long sC, int batch, cudaDataType ct = CUDA_R_16BF, float beta = 0.f,
                      bool fastAccum = true, float* amaxD = nullptr, const float* dScalePtr = nullptr) {
  struct Plan { cublasLtMatmulDesc_t op; cublasLtMatrixLayout_t la, lb, lc, ld; cublasLtMatmulAlgo_t algo; size_t ws; };
  static LF_TLS cublasLtHandle_t lt = nullptr;
  static LF_TLS float* dScale1 = nullptr;
  static LF_TLS std::map<std::tuple<int, int, int, int, long long, int, long long, int, long long, int, int, bool, bool>, Plan> plans;
  if (!lt) CB(cublasLtCreate(&lt));
  const bool fp8Out = (ct == CUDA_R_8F_E4M3 || ct == CUDA_R_8F_E5M2);
  const bool useAmax = (amaxD != nullptr) && fp8Out;
  auto key = std::make_tuple(m, n, k, lda, sA, ldb, sB, ldc, sC, batch, (int)ct, fastAccum, useAmax);
  auto it = plans.find(key);
  if (it == plans.end()) {
    static const bool faOn = true;
    Plan pl{};
    CB(cublasLtMatmulDescCreate(&pl.op, CUBLAS_COMPUTE_32F, CUDA_R_32F));
    cublasOperation_t ta = CUBLAS_OP_T, tb = CUBLAS_OP_N;
    CB(cublasLtMatmulDescSetAttribute(pl.op, CUBLASLT_MATMUL_DESC_TRANSA, &ta, sizeof(ta)));
    CB(cublasLtMatmulDescSetAttribute(pl.op, CUBLASLT_MATMUL_DESC_TRANSB, &tb, sizeof(tb)));
    if (faOn && fastAccum) {
      int8_t fa = 1;
      CB(cublasLtMatmulDescSetAttribute(pl.op, CUBLASLT_MATMUL_DESC_FAST_ACCUM, &fa, sizeof(fa)));
    }
    if (fp8Out) {
      const float* sPtr = dScalePtr ? dScalePtr : dScale1;
      if (!sPtr) {
        CK(keptMalloc(&dScale1, sizeof(float)));
        float one = 1.f;
        CK(cudaMemcpy(dScale1, &one, sizeof(float), cudaMemcpyHostToDevice));
        sPtr = dScale1;
      }
      CB(cublasLtMatmulDescSetAttribute(pl.op, CUBLASLT_MATMUL_DESC_D_SCALE_POINTER, &sPtr, sizeof(sPtr)));
      if (useAmax) {
        CB(cublasLtMatmulDescSetAttribute(pl.op, CUBLASLT_MATMUL_DESC_AMAX_D_POINTER, &amaxD, sizeof(amaxD)));
      }
    }
    auto layout = [&](cudaDataType t, int rows, int cols, int ld, long long stride) {
      cublasLtMatrixLayout_t l; CB(cublasLtMatrixLayoutCreate(&l, t, rows, cols, ld));
      CB(cublasLtMatrixLayoutSetAttribute(l, CUBLASLT_MATRIX_LAYOUT_BATCH_COUNT, &batch, sizeof(batch)));
      CB(cublasLtMatrixLayoutSetAttribute(l, CUBLASLT_MATRIX_LAYOUT_STRIDED_BATCH_OFFSET, &stride, sizeof(stride)));
      return l;
    };
    pl.la = layout(CUDA_R_8F_E4M3, k, m, lda, sA); pl.lb = layout(CUDA_R_8F_E4M3, k, n, ldb, sB);
    pl.lc = layout(fp8Out ? CUDA_R_16BF : ct, m, n, ldc, sC);
    pl.ld = fp8Out ? layout(ct, m, n, ldc, sC) : pl.lc;
    cublasLtMatmulPreference_t pref; CB(cublasLtMatmulPreferenceCreate(&pref));
    cublasLtMatmulHeuristicResult_t res[16]; int got = 0;
    size_t wsLim = TRI_FP8_WS_LIMIT;     // (the offers ask for a few bytes; ws below is a scratch buffer)
    CB(cublasLtMatmulPreferenceSetAttribute(pref, CUBLASLT_MATMUL_PREF_MAX_WORKSPACE_BYTES, &wsLim, sizeof(wsLim)));
    cublasLtMatmulAlgoGetHeuristic(lt, pl.op, pl.la, pl.lb, pl.lc, pl.ld, pref, 16, res, &got);
    CB(cublasLtMatmulPreferenceDestroy(pref));
    const int first = lt8Tile(m, n, k, lda, fp8Out, batch);
    int pick = -1;
    for (int want : {first, first == 18 ? 20 : 0}) for (int i = 0; i < got && pick < 0; ++i) {
      uint32_t tile = 0, splitk = 1; size_t sz = 0;
      if (want && res[i].state == CUBLAS_STATUS_SUCCESS && res[i].workspaceSize <= FP8LT_WS &&
          cublasLtMatmulAlgoConfigGetAttribute(&res[i].algo, CUBLASLT_ALGO_CONFIG_TILE_ID, &tile, sizeof(tile), &sz) == CUBLAS_STATUS_SUCCESS &&
          cublasLtMatmulAlgoConfigGetAttribute(&res[i].algo, CUBLASLT_ALGO_CONFIG_SPLITK_NUM, &splitk, sizeof(splitk), &sz) == CUBLAS_STATUS_SUCCESS &&
          tile == (uint32_t)want && splitk <= 1) pick = i;
    }
    for (int i = 0; i < got && pick < 0; ++i) if (res[i].state == CUBLAS_STATUS_SUCCESS && res[i].workspaceSize <= FP8LT_WS) pick = i;
    for (int i = 0; i < got && pick < 0; ++i) if (res[i].state == CUBLAS_STATUS_SUCCESS) pick = i;
    if (pick < 0) { fprintf(stderr, "no cuBLASLt FP8 algorithm for %d x %d x %d\n", m, n, k); lfExit(1); }
    pl.algo = res[pick].algo; pl.ws = res[pick].workspaceSize;
    it = plans.emplace(key, pl).first;
  }
  const Plan& pl = it->second;
  if (fp8Out) {
    const float* sPtr = dScalePtr ? dScalePtr : dScale1;
    if (!sPtr) {
      CK(keptMalloc(&dScale1, sizeof(float)));
      float one = 1.f;
      CK(cudaMemcpy(dScale1, &one, sizeof(float), cudaMemcpyHostToDevice));
      sPtr = dScale1;
    }
    CB(cublasLtMatmulDescSetAttribute(pl.op, CUBLASLT_MATMUL_DESC_D_SCALE_POINTER, &sPtr, sizeof(sPtr)));
  }
  if (useAmax) CB(cublasLtMatmulDescSetAttribute(pl.op, CUBLASLT_MATMUL_DESC_AMAX_D_POINTER, &amaxD, sizeof(amaxD)));
  if (!capturingNow()) fp8LtHold();
  void* ws = pl.ws ? scratch<unsigned char>("tri.fp8ws", std::max(pl.ws, FP8LT_WS)) : nullptr;
  const void* cPtr = (beta == 0.f) ? nullptr : Cm;
  CB(cublasLtMatmul(lt, pl.op, &alpha, A, pl.la, B, pl.lb, &beta, cPtr, pl.lc, Cm, pl.ld, &pl.algo, ws, pl.ws, STREAM));
}
// H100 PCIe (CUDA 12.8) C=128 BF16 cuBLASLt tile table for square triangle contractions where Lt beats cublasGemmStridedBatchedEx
// (keeps StridedEx for C>=256 wide models and np=1408 where StridedEx wins on real activations). Deterministic zero-workspace splitk=1 plans.
inline bool bf16ContractLt(int np, int ldA, size_t csA, int ldC, size_t csC, int C, float alpha,
                           const __nv_bfloat16* a, const __nv_bfloat16* b, __nv_bfloat16* p) {
  static const bool on = true && hopperKernels();
  static const int sms = [] { int dev = 0, n = 114; CK(cudaGetDevice(&dev)); CK(cudaDeviceGetAttribute(&n, cudaDevAttrMultiProcessorCount, dev)); return n; }();
  const bool sxm = LF_TRI_SXM_TILES && sms >= 128;
  if (!on || C != 128 || np <= 272 || ldA < np || ldC != ldA || csA != (size_t)ldA * ldA || csC != csA) return false;
  if (!sxm && (double)np * np * np >= 1e10) return false;
  static const int tileEnv = -1;
  // Real-fold ABBA verified on H100 PCIe 350W (sms<128) and H100 SXM 700W (sms>=128), gated on both (np, ldA):
  // PCIe: (400,400)->330, (608,608)->29, (800,832)->29 (-15.7ms vs 421), (1008,1024)->197, (1200,1216)->201, (2048,2048)->29.
  // SXM:  (400,400)->184 (-0.64..-0.86% trunk), (1008,1024)->184 (-0.10..-0.27%), (4096,4096)->24 (-255ms R=1).
  const int wantTile = tileEnv >= 0 ? tileEnv :
      (np == 400 && ldA == 400 ? (sxm ? 184 : 330) :
       np == 608 && ldA == 608 ? 29 :
       np == 800 && ldA == 832 ? 29 :
       np == 1008 && ldA == 1024 ? (sxm ? 184 : 197) :
       np == 1200 && ldA == 1216 ? 201 :
       np == 2048 && ldA == 2048 ? 29 :
       sxm && np == 4096 && ldA == 4096 ? 24 : 0);
  if (!wantTile) return false;
  struct Plan { cublasLtMatmulDesc_t op; cublasLtMatrixLayout_t l; cublasLtMatmulAlgo_t algo; bool ok; };
  static LF_TLS cublasLtHandle_t lt = nullptr;
  static LF_TLS std::map<std::tuple<int, int, size_t, int, int>, Plan> plans;
  if (!lt) CB(cublasLtCreate(&lt));
  auto it = plans.find({np, ldA, csA, C, wantTile});
  if (it == plans.end()) {
    Plan pl{};
    CB(cublasLtMatmulDescCreate(&pl.op, CUBLAS_COMPUTE_32F, CUDA_R_32F));
    const cublasOperation_t ta = CUBLAS_OP_T, tb = CUBLAS_OP_N;
    CB(cublasLtMatmulDescSetAttribute(pl.op, CUBLASLT_MATMUL_DESC_TRANSA, &ta, sizeof(ta)));
    CB(cublasLtMatmulDescSetAttribute(pl.op, CUBLASLT_MATMUL_DESC_TRANSB, &tb, sizeof(tb)));
    CB(cublasLtMatrixLayoutCreate(&pl.l, CUDA_R_16BF, np, np, ldA));
    int batch = C; long long stride = (long long)csA;
    CB(cublasLtMatrixLayoutSetAttribute(pl.l, CUBLASLT_MATRIX_LAYOUT_BATCH_COUNT, &batch, sizeof(batch)));
    CB(cublasLtMatrixLayoutSetAttribute(pl.l, CUBLASLT_MATRIX_LAYOUT_STRIDED_BATCH_OFFSET, &stride, sizeof(stride)));
    cublasLtMatmulPreference_t pref; CB(cublasLtMatmulPreferenceCreate(&pref));
    size_t ws = 0;
    CB(cublasLtMatmulPreferenceSetAttribute(pref, CUBLASLT_MATMUL_PREF_MAX_WORKSPACE_BYTES, &ws, sizeof(ws)));
    cublasLtMatmulHeuristicResult_t res[16]; int got = 0;
    const cublasStatus_t hs = cublasLtMatmulAlgoGetHeuristic(lt, pl.op, pl.l, pl.l, pl.l, pl.l, pref, 16, res, &got);
    CB(cublasLtMatmulPreferenceDestroy(pref));
    if (hs == CUBLAS_STATUS_NOT_SUPPORTED) got = 0; else CB(hs);
    for (int i = 0; i < got && !pl.ok; ++i) {
      if (res[i].state != CUBLAS_STATUS_SUCCESS || res[i].workspaceSize != 0) continue;
      uint32_t tile = 0, splitk = 1; size_t sz = 0;
      if (cublasLtMatmulAlgoConfigGetAttribute(&res[i].algo, CUBLASLT_ALGO_CONFIG_TILE_ID, &tile, sizeof(tile), &sz) == CUBLAS_STATUS_SUCCESS &&
          tile == (uint32_t)wantTile &&
          cublasLtMatmulAlgoConfigGetAttribute(&res[i].algo, CUBLASLT_ALGO_CONFIG_SPLITK_NUM, &splitk, sizeof(splitk), &sz) == CUBLAS_STATUS_SUCCESS &&
          splitk <= 1) { pl.algo = res[i].algo; pl.ok = true; }
    }
    it = plans.emplace(std::make_tuple(np, ldA, csA, C, wantTile), pl).first;
  }
  if (!it->second.ok) return false;
  const Plan& pl = it->second;
  const float zero = 0.f;
  CB(cublasLtMatmul(lt, pl.op, &alpha, b, pl.l, a, pl.l, &zero, p, pl.l, p, pl.l, &pl.algo, nullptr, 0, STREAM));
  return true;
}
// A small sm_120 card (an RTX PRO 4000, 70 SMs, the only count timed), a plane under 496 (from there the planes are rounded to 32-byte
// rows, LF_TRI_ROW32, and cuBLASLt's product is level or 6-10% ahead): the e4m3 contraction on f8k::triProd8K - the same bytes. 128
// channels, between the kernels before and after it as the program runs them, every plane from 160 to 480 in 16s against cuBLASLt's
// tile 20: 6 to 35% less, and level at 384, which stays with cuBLASLt.
inline bool triProd8Takes(int np, int ldA, size_t csA, int ldC, size_t csC, const void* a, const void* b, const void* p) {
  return LF_TRI8_PROD12 && ccOf() == 120 && gemm16Sms() < 150 && np < 496 && np != 384 && !(np & 15) && !(ldA & 15) && !(ldC & 15) && !(csA & 15) && !(csC & 7) &&
         ldA >= np && ldC >= np && !(((uintptr_t)a | (uintptr_t)b | (uintptr_t)p) & 15) && fitsSmem(f8a::triProd8Smem());
}
inline void triContractTN(int np, int ldA, size_t csA, int ldC, size_t csC, int C, float alpha, const void* a, const void* b, __nv_bfloat16* p, bool fp8, int L = 0) {
  if (!fp8) {
    const auto* x = (const __nv_bfloat16*)a; const auto* y = (const __nv_bfloat16*)b;
    if (ctrpp::contract(np, ldA, csA, ldC, csC, C, alpha, x, y, p)) return;
    if (tc16::contract(np, ldA, csA, ldC, csC, C, alpha, x, y, p)) return;
    if (ctr4s::contract(np, ldA, csA, ldC, csC, C, alpha, x, y, p)) return;
    if (bf16ContractLt(np, ldA, csA, ldC, csC, C, alpha, x, y, p)) return;
    bf16Gemms(CUBLAS_OP_T, CUBLAS_OP_N, np, np, np, alpha, y, ldA, csA, x, ldA, csA, p, ldC, csC, C);
    return;
  }
  if (!capturingNow()) fp8LtHold();
  if (tc8::contract(np, ldA, csA, ldC, csC, C, alpha, a, b, p, L)) return;
#if defined(LF_AF3_MAIN_TU)              // (fp8pair.cu, its kernel, is linked into cf-af3 only)
  if (triProd8Takes(np, ldA, csA, ldC, csC, a, b, p)) {
    f8a::launchTriProd8((const __nv_fp8_e4m3*)a, (const __nv_fp8_e4m3*)b, p, np, ldA, csA, ldC, csC, C, alpha, STREAM);
    return;
  }
#endif
  fp8GemmTN(np, np, np, alpha, b, ldA, (long long)csA, a, ldA, (long long)csA, p, ldC, (long long)csC, C);
}
inline void triContractTN(int np, size_t cs, int C, float alpha, const void* a, const void* b, __nv_bfloat16* p, bool fp8, int L = 0) {
  triContractTN(np, np, cs, np, cs, C, alpha, a, b, p, fp8, L);
}
inline void triContractTN8(int np, int ld, size_t cs, int C, float alpha, const void* a, const void* b, uint8_t* p,
                           cudaDataType ct = CUDA_R_8F_E4M3, const float* dScalePtr = nullptr) {
  fp8GemmTN(np, np, np, alpha, b, ld, (long long)cs, a, ld, (long long)cs, p, ld, (long long)cs, C, ct, 0.f, true, nullptr, dScalePtr);
}
inline void triContractTN8(int np, size_t cs, int C, float alpha, const void* a, const void* b, uint8_t* p) {
  triContractTN8(np, np, cs, C, alpha, a, b, p);
}
inline void triContractBf16(bool outgoing, int np, size_t cs, int C, float alpha, const __nv_bfloat16* a,
                            const __nv_bfloat16* b, __nv_bfloat16* p, bool planAll = false) {
  const float zero = 0.f;
  if (bf16TileBig(!outgoing, np) || (bf16Tile(np, np, np, np, C) && tri16At(np))) {
    if (outgoing) bf16Gemms(CUBLAS_OP_T, CUBLAS_OP_N, np, np, np, alpha, b, np, cs, a, np, cs, p, np, cs, C);
    else bf16Gemms(CUBLAS_OP_N, CUBLAS_OP_T, np, np, np, alpha, a, np, cs, b, np, cs, p, np, cs, C);
    return;
  }
  const bool window = np >= 200 && np <= 352;
  if (window || (planAll && (double)np * np * np < oneChannelFrom())) {
    struct Plan { cublasLtMatmulDesc_t op; cublasLtMatrixLayout_t l; cublasLtMatmulAlgo_t algo; bool ok; };
    static LF_TLS cublasLtHandle_t lt = nullptr;
    static LF_TLS std::map<std::tuple<int, bool, int, size_t>, Plan> plans;     // the plan holds the batch and its stride
    if (!lt) CB(cublasLtCreate(&lt));
    auto it = plans.find({np, outgoing, C, cs});
    if (it == plans.end()) {
      // (the key needs no planAll: inside the window both take the 128x128 candidate, outside only planAll plans)
      Plan pl{}; 
      CB(cublasLtMatmulDescCreate(&pl.op, CUBLAS_COMPUTE_32F, CUDA_R_32F));
      cublasOperation_t ta = outgoing ? CUBLAS_OP_T : CUBLAS_OP_N, tb = outgoing ? CUBLAS_OP_N : CUBLAS_OP_T;
      CB(cublasLtMatmulDescSetAttribute(pl.op, CUBLASLT_MATMUL_DESC_TRANSA, &ta, sizeof(ta)));
      CB(cublasLtMatmulDescSetAttribute(pl.op, CUBLASLT_MATMUL_DESC_TRANSB, &tb, sizeof(tb)));
      CB(cublasLtMatrixLayoutCreate(&pl.l, CUDA_R_16BF, np, np, np));
      int batch = C; long long stride = (long long)cs;
      CB(cublasLtMatrixLayoutSetAttribute(pl.l, CUBLASLT_MATRIX_LAYOUT_BATCH_COUNT, &batch, sizeof(batch)));
      CB(cublasLtMatrixLayoutSetAttribute(pl.l, CUBLASLT_MATRIX_LAYOUT_STRIDED_BATCH_OFFSET, &stride, sizeof(stride)));
      cublasLtMatmulPreference_t pref; CB(cublasLtMatmulPreferenceCreate(&pref));
      size_t ws = 0;     // no workspace: the plan is captured in the trunk's CUDA graph as it is
      CB(cublasLtMatmulPreferenceSetAttribute(pref, CUBLASLT_MATMUL_PREF_MAX_WORKSPACE_BYTES, &ws, sizeof(ws)));
      cublasLtMatmulHeuristicResult_t res[32]; int got = 0;
      CB(cublasLtMatmulAlgoGetHeuristic(lt, pl.op, pl.l, pl.l, pl.l, pl.l, pref, 32, res, &got));
      CB(cublasLtMatmulPreferenceDestroy(pref));
      for (int i = 0; i < got && !pl.ok; ++i) {
        int tile = 0, splitk = 1; size_t sz;
        cublasLtMatmulAlgoConfigGetAttribute(&res[i].algo, CUBLASLT_ALGO_CONFIG_TILE_ID, &tile, sizeof(tile), &sz);
        cublasLtMatmulAlgoConfigGetAttribute(&res[i].algo, CUBLASLT_ALGO_CONFIG_SPLITK_NUM, &splitk, sizeof(splitk), &sz);
        if (res[i].state == CUBLAS_STATUS_SUCCESS && splitk <= 1 && (!window || tile == CUBLASLT_MATMUL_TILE_128x128)) {
          pl.algo = res[i].algo; pl.ok = true;
        }
      }
      it = plans.emplace(std::make_tuple(np, outgoing, C, cs), pl).first;
    }
    if (it->second.ok) {          // (a cuBLAS without that candidate keeps its own pick, below)
      const Plan& pl = it->second;
      CB(cublasLtMatmul(lt, pl.op, &alpha, outgoing ? b : a, pl.l, outgoing ? a : b, pl.l, &zero, p, pl.l, p, pl.l,
                        &pl.algo, nullptr, 0, STREAM));
      return;
    }
  }
  if (outgoing) bf16Gemms(CUBLAS_OP_T, CUBLAS_OP_N, np, np, np, alpha, b, np, cs, a, np, cs, p, np, cs, C);
  else bf16Gemms(CUBLAS_OP_N, CUBLAS_OP_T, np, np, np, alpha, a, np, cs, b, np, cs, p, np, cs, C);
}


