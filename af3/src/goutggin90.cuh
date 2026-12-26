// goutggin90.cuh - fused row goutg90K + column gin90K on Hopper (sm_90a), included inside namespace gout90 (gout90.cuh).
// Eliminates the full bf16 pair write->strided-transposed-read round trip (and 592 kernel launches + bias memsets) between
// pairAttention1 (row, tr=false) and pairAttention2 (col, tr=true):
//   - 100%-resident weights (zero weight reloads): sWout (32 KB) + sWg (32 KB) + sWqkv (96 KB) + sWb[4][128] (1 KB) = 161 KB.
//   - 2 warpgroups (256 threads, up to 255 regs/thread), each owning 16 KB sP + 16 KB sXY (sX gathered, reused as sY for Q/K/V).
//   - Double-pipelined with 1 stage via split pFull/xFull barriers: next tile's sP loads during Q/K/V WGMMAs; next tile's sX loads
//     during next tile's Phase 1a (gate LN + Wg WGMMA).
//   - EDGE mode (1 <= n % 64 <= 16, e.g. 261 tail=5, 522 tail=10): packs 4 consecutive rows of the short tail into one 64-row tile
//     ({64, 16, 4} loads/pair store, 4x {128, 1, 16}/{64, 1, 16} transposed qkvgOut stores), cutting 261-tok tiles 1305 -> 1110 (-15%).
#pragma once

struct FuseGin {
  bool want = false, done = false, swapBias = false, k8 = false, q8 = false, q16Pre = false;
  const float *gmQ = nullptr, *btQ = nullptr;
  const half *WqCol = nullptr, *WbCol = nullptr;
  half *out = nullptr, *bias = nullptr;
  int stride = 0;
  float qs = 0.f;
  float vScale = 1.f;
  bool biasChain = false;  // includes a bias on the following attention
};
inline LF_TLS FuseGin FUSE_GIN;

template <int RW_ = 2>
struct LayGG_ {
  static constexpr int RW = RW_, NTHR = RW * 128, HTILE = 16384;
  static constexpr int WOUT_O = 0;
  static constexpr int WG_O   = (RW == 3) ? 16384 : 32768;
  static constexpr int WQKV_O = (RW == 3) ? 32768 : 65536;
  static constexpr int P_O    = WQKV_O + 3 * 32768;          // RW=2: 163,840; RW=3 (GO_E8): 131,072
  static constexpr int XY_O   = P_O + RW * HTILE;            // RW=2: 196,608; RW=3 (GO_E8): 180,224
  static constexpr int WB_O   = XY_O + RW * HTILE;           // RW=2: 229,376; RW=3 (GO_E8): 229,376
  static constexpr int BAR_O  = WB_O + 1024;                 // RW=2: 230,400; RW=3 (GO_E8): 230,400
  static constexpr int AF_O   = BAR_O + (RW == 3 ? 128 : 64);
  static constexpr int SMEM   = (RW == 3) ? AF_O : (AF_O + 3 * 512);
  // K136 (FOLD=true only): Q=(+0), V=(+32768), K=(+65536, 2*17408=34816)
  static constexpr int K136_WQ_O  = WQKV_O;
  static constexpr int K136_WV_O  = WQKV_O + 32768;
  static constexpr int K136_WK_O  = WQKV_O + 65536;
  static constexpr int WK_SL      = 17408;                   // 136 * 128 B = 17,408 B per K-slice (17 * 1024 B aligned)
  static constexpr int K136_P_O   = K136_WK_O + 2 * WK_SL;   // RW=2: 165,888; RW=3 (GO_E8): 133,120 (130 * 1024 B aligned)
  static constexpr int K136_XY_O  = K136_P_O + RW * HTILE;   // RW=2: 198,656; RW=3 (GO_E8): 182,272 (178 * 1024 B aligned)
  static constexpr int K136_BAR_O = K136_XY_O + RW * HTILE;  // RW=2: 231,424; RW=3 (GO_E8): 231,424
  static constexpr int K136_SMEM  = K136_BAR_O + (RW == 3 ? 128 : 64); // RW=2: 231,488; RW=3: 231,552 <= 232,448
  static_assert(SMEM <= 232448 && K136_SMEM <= 232448, "goutgGin90K shared memory");
};
using LayGG = LayGG_<2>;
using LayGG136 = LayGG_<2>;

#if LF_GRIDBIAS90_FAST && (!defined(AF3_GG_FAST) || AF3_GG_FAST)
struct LayGGBias3 {
  // Seven mbarriers occupy [BAR_O, BAR_O+56). DYN's six tile IDs occupy
  // [BAR_O+64, BAR_O+88). Metadata uses the remaining aligned padding.
  static constexpr int META_REL = 96, META_BYTES = 16;
  static constexpr int BIAS_O = LayGG_<3>::AF_O;
  static constexpr int SMEM = BIAS_O + 128 * sizeof(float);
  static_assert(META_REL >= 64 + 2 * 3 * sizeof(int) && META_REL + META_BYTES <= 128,
                "3-WG bias metadata overlaps barriers/tile IDs");
  // Cache only the gate vector: allow for the reported 1024 static bytes in
  // addition to dynamic SMEM. K136 keeps its allocation and indirect loads.
  static_assert(SMEM + 1024 <= 232448, "3-WG bias cache including static allowance");
};
#endif

struct LayGGE8 {
  static constexpr int RW = 2, NTHR = RW * 128, HTILE = 16384;
  static constexpr int WOUT_O = 0;
  static constexpr int WG_O   = 16384;
  static constexpr int WQ_O   = 32768;
  static constexpr int WV_O   = 49152;
  static constexpr int WK_O   = 65536;                   // 17,408 B (K136) or 16,384 B (!K136)
  static constexpr int P_O    = 82944;                   // 4 x 16 KB = 65,536 B (double-buffered sP per WG, 1024-B aligned)
  static constexpr int XY_O   = 148480;                  // 4 x 16 KB = 65,536 B (double-buffered sXY per WG, 1024-B aligned)
  static constexpr int WB_O   = 214016;                  // 1,024 B (f16 sWb for !K136)
  static constexpr int BAR_O    = 215040;                  // wBar(1) + pFull(4) + xFull(4) = 72 B
  static constexpr int QKV_SB_O = 215168;                  // 3 * 64 * 16 = 3,072 B (interleaved float4{sc0,sc1,bi0,bi1})
  static constexpr int SMEM     = 218240;                  // <= 232,448 B
  static_assert(SMEM <= 232448, "goutgGin90K QKV_E8 shared memory");
};

struct ParamsGG {
  CUtensorMap mx;       // gathered f16 [pairs][C]: dims {C, pairs, 1}, box {64, 64, 1}, 128B swizzle
  CUtensorMap mp;       // pair bf16 [n][n][C]: dims {C, n, n}, box {64, 64, 1}, 128B swizzle
  CUtensorMap mw;       // Wout_row K-major f16 [C][C]: box {64, 128, 1}, 128B swizzle
  CUtensorMap mwg;      // Wq_row K-major f16 [512][C]: gate at row 384, box {64, 128, 1}, 128B swizzle
  CUtensorMap mwqkv;    // Wq_col K-major f16 [512][C]: Q/K/V at rows 0/128/256, box {64, 128, 1}, 128B swizzle
  CUtensorMap mo;       // col qkvgOut f16 [n (b)][n (a)][512]: dims {512, n, n}, box {64, 1, 64}, 128B swizzle
  CUtensorMap mo8;      // col qkvgOut bytes [n (b)][n (a)][1024]: dims {1024, n, n}, box {128, 1, 64}, 128B swizzle
  const half* wbKm;     // kMajor(Wb_col, 128, 16): first 4 rows are [4][128] f16
  const float *gmG, *btG, *gmQ, *btQ;
  half* bias;
  int n, tilesRow, tiles, stride;
  bool swap;
  float q8s;
  float q16s = 0.f;
  float vs = 1.f;
  bool prePair = false;
  uint64_t xProp = 0, pOutProp = 0, qkvProp = 0;
  float pOutFrac = 0.f;
  int pf = 0;
  uint32_t* dynCtr = nullptr;
  bool tt = false, v8t = false, v8tOnly = false, qPk = false;
  bool q16b = false;         // (LF_Q16_BYTES: 16-bit mode, the queries stored e4m3 through mo8)
  uint32_t v8sc = 0x3c003c00u;
  CUtensorMap mv8t;
  uint8_t* kvPack = nullptr;
  int kvT = 0;
  float e8hg = 0.f, e8io = 0.f;
  const uint8_t* wb8Km = nullptr;
  const float *e8Sc = nullptr, *e8Bi = nullptr, *wb8Sc = nullptr, *wb8Bi = nullptr;
};

struct ParamsGGE : ParamsGG {
  CUtensorMap mxEdge;   // gathered f16 [n][n][C]: box {64, ew, er}, 128B swizzle
  CUtensorMap mpEdge;   // pair bf16 [n][n][C]: box {64, ew, er}, 128B swizzle
  CUtensorMap moEdge;   // col qkvgOut f16 [n][n][512]: box {64, 1, ew}, 128B swizzle
  CUtensorMap mo8Edge;  // col qkvgOut bytes [n][n][1024]: box {128, 1, ew}, 128B swizzle
  int bodyTiles;
  int er = 4;           // edge rows per tile: 4 x 16 (tail 1..16) or 2 x 32 (tail 17..32)
};

#if !defined(LF_AF3_MAIN_TU) && !defined(LF_PAIR90_TU_SPLIT)
#if LF_GIN90
TR90_DEVI void chainRS128(float (&acc)[64], const uint32_t (&af)[8][4], uint64_t dw) {
  const uint32_t lo = (uint32_t)dw, hi = (uint32_t)(dw >> 32);
  tr90::mmaRS0<0>(acc, af[0], lo, hi);         tr90::mmaRS<32>(acc, af[1], lo, hi);
  tr90::mmaRS<64>(acc, af[2], lo, hi);         tr90::mmaRS<96>(acc, af[3], lo, hi);
  tr90::mmaRS<16384>(acc, af[4], lo, hi);      tr90::mmaRS<16384 + 32>(acc, af[5], lo, hi);
  tr90::mmaRS<16384 + 64>(acc, af[6], lo, hi); tr90::mmaRS<16384 + 96>(acc, af[7], lo, hi);
}
TR90_DEVI void chainRS128H(uint32_t (&acc)[32], const uint32_t (&af)[8][4], uint64_t dw) {
  const uint32_t lo = (uint32_t)dw, hi = (uint32_t)(dw >> 32);
  tr90::mmaRSH0<0>(acc, af[0], lo, hi);         tr90::mmaRSH<32>(acc, af[1], lo, hi);
  tr90::mmaRSH<64>(acc, af[2], lo, hi);         tr90::mmaRSH<96>(acc, af[3], lo, hi);
  tr90::mmaRSH<16384>(acc, af[4], lo, hi);      tr90::mmaRSH<16384 + 32>(acc, af[5], lo, hi);
  tr90::mmaRSH<16384 + 64>(acc, af[6], lo, hi); tr90::mmaRSH<16384 + 96>(acc, af[7], lo, hi);
}
template <int OFF, int SD>
TR90_DEVI void mmaRS136(float (&d)[68], const uint32_t (&a)[4], uint32_t lo, uint32_t hi) {
  if constexpr (SD == 0) {
    asm volatile(
      "{\n.reg .b32 l;\n.reg .b64 ds;\nadd.u32 l, %72, %74;\nmov.b64 ds, {l, %73};\n"
      "wgmma.mma_async.sync.aligned.m64n136k16.f32.f16.f16 {%0,%1,%2,%3,%4,%5,%6,%7,%8,%9,%10,%11,%12,%13,%14,%15,%16,%17,%18,%19,%20,%21,%22,%23,%24,%25,%26,%27,%28,%29,%30,%31,%32,%33,%34,%35,%36,%37,%38,%39,%40,%41,%42,%43,%44,%45,%46,%47,%48,%49,%50,%51,%52,%53,%54,%55,%56,%57,%58,%59,%60,%61,%62,%63,%64,%65,%66,%67}, {%68,%69,%70,%71}, ds, 0, 1, 1, 0;\n}\n"
      : "=f"(d[0]),"=f"(d[1]),"=f"(d[2]),"=f"(d[3]),"=f"(d[4]),"=f"(d[5]),"=f"(d[6]),"=f"(d[7]),"=f"(d[8]),"=f"(d[9]),"=f"(d[10]),"=f"(d[11]),"=f"(d[12]),"=f"(d[13]),"=f"(d[14]),"=f"(d[15]),"=f"(d[16]),"=f"(d[17]),"=f"(d[18]),"=f"(d[19]),"=f"(d[20]),"=f"(d[21]),"=f"(d[22]),"=f"(d[23]),"=f"(d[24]),"=f"(d[25]),"=f"(d[26]),"=f"(d[27]),"=f"(d[28]),"=f"(d[29]),"=f"(d[30]),"=f"(d[31]),"=f"(d[32]),"=f"(d[33]),"=f"(d[34]),"=f"(d[35]),"=f"(d[36]),"=f"(d[37]),"=f"(d[38]),"=f"(d[39]),"=f"(d[40]),"=f"(d[41]),"=f"(d[42]),"=f"(d[43]),"=f"(d[44]),"=f"(d[45]),"=f"(d[46]),"=f"(d[47]),"=f"(d[48]),"=f"(d[49]),"=f"(d[50]),"=f"(d[51]),"=f"(d[52]),"=f"(d[53]),"=f"(d[54]),"=f"(d[55]),"=f"(d[56]),"=f"(d[57]),"=f"(d[58]),"=f"(d[59]),"=f"(d[60]),"=f"(d[61]),"=f"(d[62]),"=f"(d[63]),"=f"(d[64]),"=f"(d[65]),"=f"(d[66]),"=f"(d[67])
      : "r"(a[0]),"r"(a[1]),"r"(a[2]),"r"(a[3]),"r"(lo),"r"(hi),"n"(OFF >> 4));
  } else {
    asm volatile(
      "{\n.reg .b32 l;\n.reg .b64 ds;\nadd.u32 l, %72, %74;\nmov.b64 ds, {l, %73};\n"
      "wgmma.mma_async.sync.aligned.m64n136k16.f32.f16.f16 {%0,%1,%2,%3,%4,%5,%6,%7,%8,%9,%10,%11,%12,%13,%14,%15,%16,%17,%18,%19,%20,%21,%22,%23,%24,%25,%26,%27,%28,%29,%30,%31,%32,%33,%34,%35,%36,%37,%38,%39,%40,%41,%42,%43,%44,%45,%46,%47,%48,%49,%50,%51,%52,%53,%54,%55,%56,%57,%58,%59,%60,%61,%62,%63,%64,%65,%66,%67}, {%68,%69,%70,%71}, ds, 1, 1, 1, 0;\n}\n"
      : "+f"(d[0]),"+f"(d[1]),"+f"(d[2]),"+f"(d[3]),"+f"(d[4]),"+f"(d[5]),"+f"(d[6]),"+f"(d[7]),"+f"(d[8]),"+f"(d[9]),"+f"(d[10]),"+f"(d[11]),"+f"(d[12]),"+f"(d[13]),"+f"(d[14]),"+f"(d[15]),"+f"(d[16]),"+f"(d[17]),"+f"(d[18]),"+f"(d[19]),"+f"(d[20]),"+f"(d[21]),"+f"(d[22]),"+f"(d[23]),"+f"(d[24]),"+f"(d[25]),"+f"(d[26]),"+f"(d[27]),"+f"(d[28]),"+f"(d[29]),"+f"(d[30]),"+f"(d[31]),"+f"(d[32]),"+f"(d[33]),"+f"(d[34]),"+f"(d[35]),"+f"(d[36]),"+f"(d[37]),"+f"(d[38]),"+f"(d[39]),"+f"(d[40]),"+f"(d[41]),"+f"(d[42]),"+f"(d[43]),"+f"(d[44]),"+f"(d[45]),"+f"(d[46]),"+f"(d[47]),"+f"(d[48]),"+f"(d[49]),"+f"(d[50]),"+f"(d[51]),"+f"(d[52]),"+f"(d[53]),"+f"(d[54]),"+f"(d[55]),"+f"(d[56]),"+f"(d[57]),"+f"(d[58]),"+f"(d[59]),"+f"(d[60]),"+f"(d[61]),"+f"(d[62]),"+f"(d[63]),"+f"(d[64]),"+f"(d[65]),"+f"(d[66]),"+f"(d[67])
      : "r"(a[0]),"r"(a[1]),"r"(a[2]),"r"(a[3]),"r"(lo),"r"(hi),"n"(OFF >> 4));
  }
}
template <int OFF, int SD>
TR90_DEVI void mmaRS136H(uint32_t (&d)[34], const uint32_t (&a)[4], uint32_t lo, uint32_t hi) {
  if constexpr (SD == 0) {
    asm volatile(
      "{\n.reg .b32 l;\n.reg .b64 ds;\nadd.u32 l, %38, %40;\nmov.b64 ds, {l, %39};\n"
      "wgmma.mma_async.sync.aligned.m64n136k16.f16.f16.f16 {%0,%1,%2,%3,%4,%5,%6,%7,%8,%9,%10,%11,%12,%13,%14,%15,%16,%17,%18,%19,%20,%21,%22,%23,%24,%25,%26,%27,%28,%29,%30,%31,%32,%33}, {%34,%35,%36,%37}, ds, 0, 1, 1, 0;\n}\n"
      : "=r"(d[0]),"=r"(d[1]),"=r"(d[2]),"=r"(d[3]),"=r"(d[4]),"=r"(d[5]),"=r"(d[6]),"=r"(d[7]),"=r"(d[8]),"=r"(d[9]),"=r"(d[10]),"=r"(d[11]),"=r"(d[12]),"=r"(d[13]),"=r"(d[14]),"=r"(d[15]),"=r"(d[16]),"=r"(d[17]),"=r"(d[18]),"=r"(d[19]),"=r"(d[20]),"=r"(d[21]),"=r"(d[22]),"=r"(d[23]),"=r"(d[24]),"=r"(d[25]),"=r"(d[26]),"=r"(d[27]),"=r"(d[28]),"=r"(d[29]),"=r"(d[30]),"=r"(d[31]),"=r"(d[32]),"=r"(d[33])
      : "r"(a[0]),"r"(a[1]),"r"(a[2]),"r"(a[3]),"r"(lo),"r"(hi),"n"(OFF >> 4));
  } else {
    asm volatile(
      "{\n.reg .b32 l;\n.reg .b64 ds;\nadd.u32 l, %38, %40;\nmov.b64 ds, {l, %39};\n"
      "wgmma.mma_async.sync.aligned.m64n136k16.f16.f16.f16 {%0,%1,%2,%3,%4,%5,%6,%7,%8,%9,%10,%11,%12,%13,%14,%15,%16,%17,%18,%19,%20,%21,%22,%23,%24,%25,%26,%27,%28,%29,%30,%31,%32,%33}, {%34,%35,%36,%37}, ds, 1, 1, 1, 0;\n}\n"
      : "+r"(d[0]),"+r"(d[1]),"+r"(d[2]),"+r"(d[3]),"+r"(d[4]),"+r"(d[5]),"+r"(d[6]),"+r"(d[7]),"+r"(d[8]),"+r"(d[9]),"+r"(d[10]),"+r"(d[11]),"+r"(d[12]),"+r"(d[13]),"+r"(d[14]),"+r"(d[15]),"+r"(d[16]),"+r"(d[17]),"+r"(d[18]),"+r"(d[19]),"+r"(d[20]),"+r"(d[21]),"+r"(d[22]),"+r"(d[23]),"+r"(d[24]),"+r"(d[25]),"+r"(d[26]),"+r"(d[27]),"+r"(d[28]),"+r"(d[29]),"+r"(d[30]),"+r"(d[31]),"+r"(d[32]),"+r"(d[33])
      : "r"(a[0]),"r"(a[1]),"r"(a[2]),"r"(a[3]),"r"(lo),"r"(hi),"n"(OFF >> 4));
  }
}
TR90_DEVI void chainRS136(float (&acc)[68], const uint32_t (&af)[8][4], uint64_t dw) {
  const uint32_t lo = (uint32_t)dw, hi = (uint32_t)(dw >> 32);
  mmaRS136<0, 0>(acc, af[0], lo, hi);                    mmaRS136<32, 1>(acc, af[1], lo, hi);
  mmaRS136<64, 1>(acc, af[2], lo, hi);                   mmaRS136<96, 1>(acc, af[3], lo, hi);
  mmaRS136<LayGG136::WK_SL, 1>(acc, af[4], lo, hi);      mmaRS136<LayGG136::WK_SL + 32, 1>(acc, af[5], lo, hi);
  mmaRS136<LayGG136::WK_SL + 64, 1>(acc, af[6], lo, hi); mmaRS136<LayGG136::WK_SL + 96, 1>(acc, af[7], lo, hi);
}
TR90_DEVI void chainRS136H(uint32_t (&acc)[34], const uint32_t (&af)[8][4], uint64_t dw) {
  const uint32_t lo = (uint32_t)dw, hi = (uint32_t)(dw >> 32);
  mmaRS136H<0, 0>(acc, af[0], lo, hi);                    mmaRS136H<32, 1>(acc, af[1], lo, hi);
  mmaRS136H<64, 1>(acc, af[2], lo, hi);                   mmaRS136H<96, 1>(acc, af[3], lo, hi);
  mmaRS136H<LayGG136::WK_SL, 1>(acc, af[4], lo, hi);      mmaRS136H<LayGG136::WK_SL + 32, 1>(acc, af[5], lo, hi);
  mmaRS136H<LayGG136::WK_SL + 64, 1>(acc, af[6], lo, hi); mmaRS136H<LayGG136::WK_SL + 96, 1>(acc, af[7], lo, hi);
}
TR90_DEVI void chainRS128e8(float (&acc)[64], const uint32_t (&af)[4][4], uint64_t dw) {
  const uint32_t lo = (uint32_t)dw, hi = (uint32_t)(dw >> 32);
  mma128e8<0, 0>(acc, af[0], lo, hi);
  mma128e8<32, 1>(acc, af[1], lo, hi);
  mma128e8<64, 1>(acc, af[2], lo, hi);
  mma128e8<96, 1>(acc, af[3], lo, hi);
}
template <int OFF, int SD = 1>
TR90_DEVI void mma136e8(float (&d)[68], const uint32_t (&a)[4], uint32_t lo, uint32_t hi) {
  if constexpr (SD == 0) {
    asm volatile(
      "{\n.reg .b32 l;\n.reg .b64 ds;\nadd.u32 l, %72, %74;\nmov.b64 ds, {l, %73};\n"
      "wgmma.mma_async.sync.aligned.m64n136k32.f32.e4m3.e4m3 {%0,%1,%2,%3,%4,%5,%6,%7,%8,%9,%10,%11,%12,%13,%14,%15,%16,%17,%18,%19,%20,%21,%22,%23,%24,%25,%26,%27,%28,%29,%30,%31,%32,%33,%34,%35,%36,%37,%38,%39,%40,%41,%42,%43,%44,%45,%46,%47,%48,%49,%50,%51,%52,%53,%54,%55,%56,%57,%58,%59,%60,%61,%62,%63,%64,%65,%66,%67}, {%68,%69,%70,%71}, ds, 0, 1, 1;\n}\n"
      : "=f"(d[0]),"=f"(d[1]),"=f"(d[2]),"=f"(d[3]),"=f"(d[4]),"=f"(d[5]),"=f"(d[6]),"=f"(d[7]),
        "=f"(d[8]),"=f"(d[9]),"=f"(d[10]),"=f"(d[11]),"=f"(d[12]),"=f"(d[13]),"=f"(d[14]),"=f"(d[15]),
        "=f"(d[16]),"=f"(d[17]),"=f"(d[18]),"=f"(d[19]),"=f"(d[20]),"=f"(d[21]),"=f"(d[22]),"=f"(d[23]),
        "=f"(d[24]),"=f"(d[25]),"=f"(d[26]),"=f"(d[27]),"=f"(d[28]),"=f"(d[29]),"=f"(d[30]),"=f"(d[31]),
        "=f"(d[32]),"=f"(d[33]),"=f"(d[34]),"=f"(d[35]),"=f"(d[36]),"=f"(d[37]),"=f"(d[38]),"=f"(d[39]),
        "=f"(d[40]),"=f"(d[41]),"=f"(d[42]),"=f"(d[43]),"=f"(d[44]),"=f"(d[45]),"=f"(d[46]),"=f"(d[47]),
        "=f"(d[48]),"=f"(d[49]),"=f"(d[50]),"=f"(d[51]),"=f"(d[52]),"=f"(d[53]),"=f"(d[54]),"=f"(d[55]),
        "=f"(d[56]),"=f"(d[57]),"=f"(d[58]),"=f"(d[59]),"=f"(d[60]),"=f"(d[61]),"=f"(d[62]),"=f"(d[63]),
        "=f"(d[64]),"=f"(d[65]),"=f"(d[66]),"=f"(d[67])
      : "r"(a[0]),"r"(a[1]),"r"(a[2]),"r"(a[3]),"r"(lo),"r"(hi),"n"(OFF >> 4));
  } else {
    asm volatile(
      "{\n.reg .b32 l;\n.reg .b64 ds;\nadd.u32 l, %72, %74;\nmov.b64 ds, {l, %73};\n"
      "wgmma.mma_async.sync.aligned.m64n136k32.f32.e4m3.e4m3 {%0,%1,%2,%3,%4,%5,%6,%7,%8,%9,%10,%11,%12,%13,%14,%15,%16,%17,%18,%19,%20,%21,%22,%23,%24,%25,%26,%27,%28,%29,%30,%31,%32,%33,%34,%35,%36,%37,%38,%39,%40,%41,%42,%43,%44,%45,%46,%47,%48,%49,%50,%51,%52,%53,%54,%55,%56,%57,%58,%59,%60,%61,%62,%63,%64,%65,%66,%67}, {%68,%69,%70,%71}, ds, 1, 1, 1;\n}\n"
      : "+f"(d[0]),"+f"(d[1]),"+f"(d[2]),"+f"(d[3]),"+f"(d[4]),"+f"(d[5]),"+f"(d[6]),"+f"(d[7]),
        "+f"(d[8]),"+f"(d[9]),"+f"(d[10]),"+f"(d[11]),"+f"(d[12]),"+f"(d[13]),"+f"(d[14]),"+f"(d[15]),
        "+f"(d[16]),"+f"(d[17]),"+f"(d[18]),"+f"(d[19]),"+f"(d[20]),"+f"(d[21]),"+f"(d[22]),"+f"(d[23]),
        "+f"(d[24]),"+f"(d[25]),"+f"(d[26]),"+f"(d[27]),"+f"(d[28]),"+f"(d[29]),"+f"(d[30]),"+f"(d[31]),
        "+f"(d[32]),"+f"(d[33]),"+f"(d[34]),"+f"(d[35]),"+f"(d[36]),"+f"(d[37]),"+f"(d[38]),"+f"(d[39]),
        "+f"(d[40]),"+f"(d[41]),"+f"(d[42]),"+f"(d[43]),"+f"(d[44]),"+f"(d[45]),"+f"(d[46]),"+f"(d[47]),
        "+f"(d[48]),"+f"(d[49]),"+f"(d[50]),"+f"(d[51]),"+f"(d[52]),"+f"(d[53]),"+f"(d[54]),"+f"(d[55]),
        "+f"(d[56]),"+f"(d[57]),"+f"(d[58]),"+f"(d[59]),"+f"(d[60]),"+f"(d[61]),"+f"(d[62]),"+f"(d[63]),
        "+f"(d[64]),"+f"(d[65]),"+f"(d[66]),"+f"(d[67])
      : "r"(a[0]),"r"(a[1]),"r"(a[2]),"r"(a[3]),"r"(lo),"r"(hi),"n"(OFF >> 4));
  }
}
TR90_DEVI void chainRS136e8(float (&acc)[68], const uint32_t (&af)[4][4], uint64_t dw) {
  const uint32_t lo = (uint32_t)dw, hi = (uint32_t)(dw >> 32);
  mma136e8<0, 0>(acc, af[0], lo, hi);
  mma136e8<32, 1>(acc, af[1], lo, hi);
  mma136e8<64, 1>(acc, af[2], lo, hi);
  mma136e8<96, 1>(acc, af[3], lo, hi);
}
#endif

template <int DROP>
__device__ __forceinline__ uint32_t ggRoundH2Rne(uint32_t u) {
  if constexpr (DROP <= 0) return u;
  constexpr uint32_t kHalf = ((1u << (DROP - 1)) - 1u) * 0x00010001u;
  constexpr uint32_t kMask = (~((1u << DROP) - 1u) & 0xffffu) * 0x00010001u;
  const __half2 h = *reinterpret_cast<const __half2*>(&u);
  const __half2 lim = __float2half2_rn(64512.f);
  const uint32_t r = (u + kHalf + ((u >> DROP) & 0x00010001u)) & kMask;
  return __hblt2(__habs2(h), lim) ? r : u;
}

template <bool K8, bool Q8, typename PT = ParamsGG, bool SM = false, bool FOLD = false, bool DYN = false, bool HACC = false, bool K136 = false, bool PACKED = false, bool GO_E8 = false, int RW = 2, bool QKV_E8 = false, bool KV_RND = false, bool X_E8 = false>
__global__ void __launch_bounds__(LayGG_<RW>::NTHR, 1) goutgGin90K(const __grid_constant__ PT p) {
#if LF_GIN90
  static_assert(!K136 || FOLD, "goutgGin90K K136 requires FOLD");
  static_assert(!GO_E8 || FOLD, "goutgGin90K GO_E8 requires FOLD");
  static_assert(RW == 2 || (GO_E8 && FOLD), "3-WG goutgGin90K requires GO_E8 + FOLD");
  static_assert(!QKV_E8 || (GO_E8 && FOLD && K8 && Q8 && RW == 2 && !HACC && !DYN), "goutgGin90K QKV_E8 constraints");
  constexpr bool X_W = X_E8 && !QKV_E8;      // (q16bytes.h, LF_O16_BYTES: the bytes widened to f16 as they are read)
  static_assert(!X_W || (!GO_E8 && RW == 2), "goutgGin90K X_E8 without QKV_E8 is the 16-bit body");
  using namespace tr90;
  using L = LayGG_<RW>;
  constexpr bool EDGE = std::is_base_of_v<ParamsGGE, PT>;
  constexpr bool BIASED = gridbias90::biased<PT>;
  static_assert(!QKV_E8 || !EDGE, "goutgGin90K QKV_E8 non-edge only");
  constexpr int NST_BUF = QKV_E8 ? 2 : 1;
  extern __shared__ __align__(1024) uint8_t smem[];
  uint8_t* sWout = smem + (QKV_E8 ? LayGGE8::WOUT_O : L::WOUT_O);
  uint8_t* sWg   = smem + (QKV_E8 ? LayGGE8::WG_O   : L::WG_O);
  uint8_t* sWq   = smem + (QKV_E8 ? LayGGE8::WQ_O   : (K136 ? L::K136_WQ_O : L::WQKV_O));
  uint8_t* sWk   = smem + (QKV_E8 ? LayGGE8::WK_O   : (K136 ? L::K136_WK_O : (L::WQKV_O + 32768)));
  uint8_t* sWv   = smem + (QKV_E8 ? LayGGE8::WV_O   : (K136 ? L::K136_WV_O : (L::WQKV_O + 65536)));
  uint8_t* sPAll = smem + (QKV_E8 ? LayGGE8::P_O    : (K136 ? L::K136_P_O  : L::P_O));
  uint8_t* sXYAll = smem + (QKV_E8 ? LayGGE8::XY_O  : (K136 ? L::K136_XY_O : L::XY_O));
  half*    sWb   = reinterpret_cast<half*>(smem + (QKV_E8 ? LayGGE8::WB_O : L::WB_O));
  float*   sGmG  = reinterpret_cast<float*>(smem + L::AF_O);
  float*   sBtG  = sGmG + 128;
  float*   sGmQ  = sBtG + 128;
  constexpr int BAR_OFF = QKV_E8 ? LayGGE8::BAR_O : (K136 ? L::K136_BAR_O : L::BAR_O);
  uint64_t* bars = reinterpret_cast<uint64_t*>(smem + BAR_OFF);
  uint64_t* wBar = bars;
  uint64_t* pFull = bars + 1;
  uint64_t* xFull = bars + 1 + L::RW * NST_BUF;
  int* sTile = reinterpret_cast<int*>(smem + BAR_OFF + (RW == 3 ? 64 : 40));

  const int tid = threadIdx.x, cw = __shfl_sync(~0u, tid >> 7, 0), wiw = (tid >> 5) & 3, lane = tid & 31, g = lane >> 2, q = lane & 3;
  const bool issuer = (wiw == 0 && lane == 0);

#if LF_GRIDBIAS90_FAST && (!defined(AF3_GG_FAST) || AF3_GG_FAST)
  // 2-WG variants use holes already present in their launch allocation:
  // QKV_E8+K136 embeds Wb in Wk, freeing WB; 2-WG GO_E8 leaves half of Wout
  // unused; non-edge folded F16 launches reserve the unused affine vectors.
  // 3-WG non-K136 launches additionally reserve just the gate vector at AF_O.
  constexpr bool CACHE_BIAS = BIASED && ((QKV_E8 && K136) ||
      (GO_E8 && !QKV_E8 && (RW == 2 || !K136)) || (!GO_E8 && SM && FOLD && !K136 && !EDGE && RW == 2));
  constexpr int BIAS_O = QKV_E8 ? LayGGE8::WB_O : (GO_E8 && RW == 2 ? 16384 : L::AF_O);
  static_assert(!CACHE_BIAS || BIAS_O + (RW == 3 ? 512 : 1024) <=
      (RW == 3 ? LayGGBias3::SMEM : (QKV_E8 ? LayGGE8::BAR_O : (GO_E8 ? L::WG_O : L::SMEM))), "grid bias cache bounds");
  float* sGateBias = reinterpret_cast<float*>(smem + BIAS_O);
  float* sOutBias = sGateBias + 128;
  uint8_t* sBiasMeta = smem + BAR_OFF + LayGGBias3::META_REL;
  if constexpr (BIASED && RW == 3) {
    if constexpr (CACHE_BIAS) {
      gridbias90::stageMask(reinterpret_cast<unsigned*>(sBiasMeta), p.gateBias, p.outBias, tid);
      if (tid == 0) reinterpret_cast<const float**>(sBiasMeta)[1] = p.outBias;
    } else
      gridbias90::stagePointers(reinterpret_cast<const float**>(sBiasMeta), p.gateBias, p.outBias, tid);
  }
  if constexpr (CACHE_BIAS) {
    gridbias90::stage(sGateBias, p.gateBias, tid);
    if constexpr (RW != 3) gridbias90::stage(sOutBias, p.outBias, tid);
  }
#endif

  if (tid == 128) {
    barInit(wBar, 1);
    for (int w = 0; w < L::RW * NST_BUF; ++w) { barInit(pFull + w, 1); barInit(xFull + w, 1); }
    asm volatile("fence.mbarrier_init.release.cluster;\n" ::: "memory");
    if constexpr (QKV_E8) {
      barExpect(wBar, 5 * 16384);
      tma3(su(sWout), &p.mw,    wBar, 0, 0);
      tma3(su(sWg),   &p.mwg,   wBar, 0, 0);
      tma3(su(sWq),   &p.mwqkv, wBar, 0, 0);
      tma3(su(sWk),   &p.mwqkv, wBar, 0, 128);
      tma3(su(sWv),   &p.mwqkv, wBar, 0, 256);
    } else {
      if constexpr (GO_E8) {
        barExpect(wBar, 32768 + 3 * 32768);
        tma3(su(sWout), &p.mw, wBar, 0, 0);
        tma3(su(sWg),   &p.mwg, wBar, 0, 0);
      } else {
        barExpect(wBar, 5 * 32768);
        tma3(su(sWout), &p.mw, wBar, 0, 0);         tma3(su(sWout) + 16384, &p.mw, wBar, 64, 0);
        tma3(su(sWg),   &p.mwg, wBar, 0, FOLD ? 0 : 384); tma3(su(sWg) + 16384, &p.mwg, wBar, 64, FOLD ? 0 : 384);
      }
      if constexpr (K136) {
        tma3(su(sWq), &p.mwqkv, wBar, 0, 0);   tma3(su(sWq) + 16384, &p.mwqkv, wBar, 64, 0);
        tma3(su(sWv), &p.mwqkv, wBar, 0, 256); tma3(su(sWv) + 16384, &p.mwqkv, wBar, 64, 256);
        tma3(su(sWk), &p.mwqkv, wBar, 0, 128); tma3(su(sWk) + L::WK_SL, &p.mwqkv, wBar, 64, 128);
      } else {
        tma3(su(sWq), &p.mwqkv, wBar, 0, 0);   tma3(su(sWq) + 16384, &p.mwqkv, wBar, 64, 0);
        tma3(su(sWk), &p.mwqkv, wBar, 0, 128); tma3(su(sWk) + 16384, &p.mwqkv, wBar, 64, 128);
        tma3(su(sWv), &p.mwqkv, wBar, 0, 256); tma3(su(sWv) + 16384, &p.mwqkv, wBar, 64, 256);
      }
    }
  }
  if (tid < 64) {
    if constexpr (QKV_E8 && K136) {
      if (tid < 32) {
        const int h = tid >> 3, c16 = tid & 7;
        const uint4 v = __ldg(reinterpret_cast<const uint4*>(p.wb8Km) + tid);
        uint8_t* dst = sWk + 16384;
        const uint32_t r0 = (uint32_t)(2 * h), r1 = r0 + 1u;
        *reinterpret_cast<uint4*>(dst + swz(r0, (uint32_t)(c16 * 16))) = v;
        *reinterpret_cast<uint4*>(dst + swz(r1, (uint32_t)(c16 * 16))) = v;
      }
    } else if constexpr (K136) {
      const int h = tid >> 4, chunk = tid & 15, sl = chunk >> 3, c16 = chunk & 7;
      const uint4 v = __ldg(reinterpret_cast<const uint4*>(p.wbKm) + h * 16 + chunk);
      uint8_t* dst = sWk + sl * LayGG136::WK_SL + 16384;
      const uint32_t r0 = (uint32_t)(2 * h), r1 = r0 + 1u;
      *reinterpret_cast<uint4*>(dst + swz(r0, (uint32_t)(c16 * 16))) = v;
      *reinterpret_cast<uint4*>(dst + swz(r1, (uint32_t)(c16 * 16))) = v;
    } else {
#if !defined(AF3_GG_FAST) || AF3_GG_FAST
      if constexpr (SM) {
        const uint32_t* src = reinterpret_cast<const uint32_t*>(p.wbKm) + tid;
        reinterpret_cast<uint4*>(sWb)[tid] = make_uint4(src[0], src[64], src[128], src[192]);
      } else {
        reinterpret_cast<uint4*>(sWb)[tid] = __ldg(reinterpret_cast<const uint4*>(p.wbKm) + tid);
      }
#else
      reinterpret_cast<uint4*>(sWb)[tid] = __ldg(reinterpret_cast<const uint4*>(p.wbKm) + tid);
#endif
    }
  }
  if constexpr (K136) {
    asm volatile("fence.proxy.async.shared::cta;\n" ::: "memory");
  }
  if constexpr (SM && !FOLD) {
    if (tid < 128) {
      sGmG[tid] = p.gmG[tid];
      sBtG[tid] = p.btG[tid];
      sGmQ[tid] = p.gmQ[tid];
    }
  }
  float4* sQkvSB = reinterpret_cast<float4*>(smem + LayGGE8::QKV_SB_O);
  if constexpr (QKV_E8) {
    if (tid < 64) {
      const float qm = p.q8s, km = 4.f, vm = (p.v8t && p.v8tOnly) ? 0.0625f : p.vs;
      const float2 qs = __ldg(reinterpret_cast<const float2*>(p.e8Sc) + tid);
      const float2 qb = __ldg(reinterpret_cast<const float2*>(p.e8Bi) + tid);
      sQkvSB[tid] = make_float4(qs.x * qm, qs.y * qm, qb.x * qm, qb.y * qm);
      const float2 ks = __ldg(reinterpret_cast<const float2*>(p.e8Sc + 128) + tid);
      const float2 kb = __ldg(reinterpret_cast<const float2*>(p.e8Bi + 128) + tid);
      sQkvSB[64 + tid] = make_float4(ks.x * km, ks.y * km, kb.x * km, kb.y * km);
      const float2 vs = __ldg(reinterpret_cast<const float2*>(p.e8Sc + 256) + tid);
      const float2 vb = __ldg(reinterpret_cast<const float2*>(p.e8Bi + 256) + tid);
      sQkvSB[128 + tid] = make_float4(vs.x * vm, vs.y * vm, vb.x * vm, vb.y * vm);
    }
  }
  const float wbSc = QKV_E8 ? (__ldg(p.wb8Sc + q) * LOG2E) : LOG2E;
  const float wbBi = QKV_E8 ? (__ldg(p.wb8Bi + q) * LOG2E) : 0.f;
  __syncthreads();
  if (!p.prePair) { PDL_WAIT(); PDL_TRIGGER(); }

  uint8_t* sP0  = sPAll + cw * NST_BUF * L::HTILE;
  uint8_t* sXY0 = sXYAll + cw * NST_BUF * L::HTILE;
  const uint32_t sPu0 = su(sP0), sXYu0 = su(sXY0);
  const int stride = (int)gridDim.x * L::RW, first = (int)blockIdx.x * L::RW + cw;
  const int nIter = first < p.tiles ? (p.tiles - first + stride - 1) / stride : 0;

#ifndef LF_GOUT_RECIP
#define LF_GOUT_RECIP 1
#endif
  const uint32_t tcDiv = (p.tilesRow > 0) ? (uint32_t)p.tilesRow : 1u;
  const uint32_t tcMul = (LF_GOUT_RECIP && !GO_E8) ? (0xffffffffu / tcDiv) : 0u;
  auto tileCoordsById = [&](int t, int& ar, int& b0, bool& isEdge) {
    if constexpr (EDGE) {
      if (t < p.bodyTiles) { isEdge = true; ar = t * p.er; b0 = p.tilesRow * 64; return; }
      if constexpr (LF_GOUT_RECIP != 0) {
        const uint32_t tb = (uint32_t)(t - p.bodyTiles);
        uint32_t q, r;
        if constexpr (!GO_E8) {
          q = __umulhi(tb, tcMul); r = tb - q * tcDiv;
          if (r >= tcDiv) { ++q; r -= tcDiv; }
        } else {
          q = tb / tcDiv; r = tb - q * tcDiv;
        }
        isEdge = false; ar = (int)q; b0 = (int)r * 64; return;
      } else {
        const int tb = t - p.bodyTiles;
        isEdge = false; ar = tb / p.tilesRow; b0 = (tb % p.tilesRow) * 64; return;
      }
    }
    if constexpr (LF_GOUT_RECIP != 0) {
      const uint32_t ut = (uint32_t)t;
      uint32_t q, r;
      if constexpr (!GO_E8) {
        q = __umulhi(ut, tcMul); r = ut - q * tcDiv;
        if (r >= tcDiv) { ++q; r -= tcDiv; }
      } else {
        q = ut / tcDiv; r = ut - q * tcDiv;
      }
      isEdge = false; ar = (int)q; b0 = (int)r * 64;
    } else {
      isEdge = false; ar = t / p.tilesRow; b0 = (t % p.tilesRow) * 64;
    }
  };
  auto tileCoords = [&](int k, int& ar, int& b0, bool& isEdge) {
    tileCoordsById(first + k * stride, ar, b0, isEdge);
  };

  auto issuePIdAt = [&](int t, int slot) {
    int ar, b0; bool isEdge;
    tileCoordsById(t, ar, b0, isEdge);
    const int bs = cw * NST_BUF + slot;
    const uint32_t dst = sPu0 + (uint32_t)slot * (uint32_t)L::HTILE;
    barExpect(pFull + bs, L::HTILE);
    const CUtensorMap* mpMap = &p.mp;
    if constexpr (EDGE) { if (isEdge) mpMap = &p.mpEdge; }
#pragma unroll
    for (int sl = 0; sl < 2; ++sl)
      asm volatile("cp.async.bulk.tensor.3d.shared::cluster.global.mbarrier::complete_tx::bytes [%0], [%1, {%3, %4, %5}], [%2];\n"
                   :: "r"(dst + sl * 8192u), "l"(mpMap), "r"(su(pFull + bs)), "r"(64 * sl), "r"(p.tt ? ar : b0), "r"(p.tt ? b0 : ar) : "memory");
  };
  auto issuePId = [&](int t) { issuePIdAt(t, 0); };
  auto issueP = [&](int k) { issuePIdAt(first + k * stride, QKV_E8 ? (k & 1) : 0); };
  const uint64_t xPol = goutL2Pol(p.xProp), pOutPol = goutPairOutPol(p.pOutProp, p.pOutFrac), qkvPol = goutL2Pol(p.qkvProp);
  auto issueXIdAt = [&](int t, int slot) {
    int ar, b0; bool isEdge;
    tileCoordsById(t, ar, b0, isEdge);
    const int bs = cw * NST_BUF + slot;
    const uint32_t dst = sXYu0 + (uint32_t)slot * (uint32_t)L::HTILE;
    barExpect(xFull + bs, X_E8 ? 8192u : (uint32_t)L::HTILE);
    if constexpr (EDGE) {
      if (isEdge) {
#pragma unroll
        for (int sl = 0; sl < 2; ++sl) {
          tma3LoadHint(dst + sl * 8192u, &p.mxEdge, xFull + bs, 64 * sl, b0, ar, xPol);
        }
        return;
      }
    }
    if constexpr (X_E8) {
      tma3LoadHint(dst, &p.mx, xFull + bs, 0, p.tt ? ar : ar * p.n + b0, p.tt ? b0 : 0, xPol);
    } else {
      tma3LoadHint(dst,         &p.mx, xFull + bs,  0, p.tt ? ar : ar * p.n + b0, p.tt ? b0 : 0, xPol);
      tma3LoadHint(dst + 8192u, &p.mx, xFull + bs, 64, p.tt ? ar : ar * p.n + b0, p.tt ? b0 : 0, xPol);
    }
  };
  auto issueXId = [&](int t) { issueXIdAt(t, 0); };
  auto issueX = [&](int k) { issueXIdAt(first + k * stride, QKV_E8 ? (k & 1) : 0); };
  auto claimTile = [&](int slot) -> int {
    if (issuer) {
      const uint32_t raw = atomicInc(p.dynCtr, (uint32_t)(p.tiles + stride - 1));
      sTile[slot] = (int)raw;
    }
    barSync(1 + cw);
    return sTile[slot];
  };
  int tCur = 0;
  if constexpr (DYN) {
    tCur = claimTile(cw);
    if (issuer && tCur < p.tiles) { issuePId(tCur); if (!p.prePair) issueXId(tCur); }
    if (p.prePair && tCur >= p.tiles) { PDL_WAIT(); PDL_TRIGGER(); }
  } else {
    if (issuer && nIter > 0) {
      issueP(0); if (!p.prePair) issueX(0);
      if constexpr (QKV_E8) { if (nIter > 1) { issueP(1); if (!p.prePair) issueX(1); } }
    }
    if (p.prePair && nIter == 0) { PDL_WAIT(); PDL_TRIGGER(); }
  }
  barWait(wBar, 0);

  const uint64_t dwOut = desc(su(sWout)), dwG = desc(su(sWg));
  const uint32_t rl = 16 * wiw + g;
  auto sg = [](float v) { float th; asm("tanh.approx.f32 %0, %1;\n" : "=f"(th) : "f"(0.5f * v)); return fmaf(0.5f, th, 0.5f); };

  uint32_t g0[RW == 2 ? (X_E8 && !X_W ? 8 : 16) : 1], g1[RW == 2 ? (X_E8 && !X_W ? 8 : 16) : 1];
  auto loadXFrom = [&](uint32_t baseU, auto& dst0, auto& dst1) {
    if constexpr (X_E8) {
#pragma unroll
      for (int st = 0; st < 4; ++st) {
        const uint32_t row = 16 * wiw + (lane & 15);
        const uint32_t col = st * 32 + (lane >> 4) * 16;
        const uint32_t ptr = baseU + swz(row, col);
        asm volatile("ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0,%1,%2,%3}, [%4];\n"
                     : "=r"(dst0[2 * st]), "=r"(dst1[2 * st]), "=r"(dst0[2 * st + 1]), "=r"(dst1[2 * st + 1])
                     : "r"(ptr) : "memory");
      }
      if constexpr (X_W) {      // (word c: channels of f16 words 2 c and 2 c + 1; from the top, so none is overwritten before it is read)
#pragma unroll
        for (int c = 7; c >= 0; --c) {
          const uint32_t e0 = dst0[c], e1 = dst1[c];
          asm("cvt.rn.f16x2.e4m3x2 %0, %1;\n" : "=r"(dst0[2 * c + 1]) : "h"((uint16_t)(e0 >> 16)));
          asm("cvt.rn.f16x2.e4m3x2 %0, %1;\n" : "=r"(dst0[2 * c]) : "h"((uint16_t)e0));
          asm("cvt.rn.f16x2.e4m3x2 %0, %1;\n" : "=r"(dst1[2 * c + 1]) : "h"((uint16_t)(e1 >> 16)));
          asm("cvt.rn.f16x2.e4m3x2 %0, %1;\n" : "=r"(dst1[2 * c]) : "h"((uint16_t)e1));
        }
      }
    } else {
#pragma unroll
      for (int u = 0; u < 8; ++u) {
        const uint32_t row = 16 * wiw + (lane & 15);
        const uint32_t col = (u & 3) * 32 + (lane >> 4) * 16;
        const uint32_t ptr = baseU + (u >> 2) * 8192 + swz(row, col);
        asm volatile("ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0,%1,%2,%3}, [%4];\n"
                     : "=r"(dst0[2 * u]), "=r"(dst1[2 * u]), "=r"(dst0[2 * u + 1]), "=r"(dst1[2 * u + 1])
                     : "r"(ptr) : "memory");
      }
    }
  };
  constexpr bool pfStatic = (RW == 2) && !QKV_E8;
  const bool pf = pfStatic && (p.pf != 0);

  for (int k = 0; DYN ? (tCur < p.tiles) : (k < nIter); ++k) {
    int ar, b0; bool isEdge;
    if constexpr (DYN) tileCoordsById(tCur, ar, b0, isEdge);
    else tileCoords(k, ar, b0, isEdge);
    const int cur = QKV_E8 ? (k & 1) : 0;
    const int ph  = QKV_E8 ? ((k >> 1) & 1) : (k & 1);
    const int bs  = cw * NST_BUF + cur;
    uint8_t* sP   = sP0  + cur * L::HTILE;
    uint8_t* sXY  = sXY0 + cur * L::HTILE;
    const uint32_t sPu = sPu0 + (uint32_t)cur * (uint32_t)L::HTILE;
    const uint32_t sXYu = sXYu0 + (uint32_t)cur * (uint32_t)L::HTILE;
    auto loadX = [&] { loadXFrom(sXYu, g0, g1); };

    // ---- Phase 1a: wait for sP, quad-lane LN1(pair) -> af[8][4] -> Wg WGMMA (sX still arriving!)
    barWait(pFull + bs, ph);
    uint32_t af[QKV_E8 ? 1 : 8][4];
    uint32_t go8[GO_E8 ? 4 : 1][4];
    if constexpr (GO_E8) {
#pragma unroll
      for (int e = 0; e < 4; ++e) { go8[e][0] = 0u; go8[e][1] = 0u; go8[e][2] = 0u; go8[e][3] = 0u; }
    }
    // H100A e32a628: load pair fragments via ldmatrix.x4 and retain in registers across both projections for residual.
    uint32_t x0[16], x1[16];
    {
#pragma unroll
      for (int u = 0; u < 8; ++u) {
        const uint32_t row = 16 * wiw + (lane & 15);
        const uint32_t col = (u & 3) * 32 + (lane >> 4) * 16;
        const uint32_t ptr = sPu + (u >> 2) * 8192 + swz(row, col);
        asm volatile("ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0,%1,%2,%3}, [%4];\n"
                     : "=r"(x0[2 * u]), "=r"(x1[2 * u]), "=r"(x0[2 * u + 1]), "=r"(x1[2 * u + 1])
                     : "r"(ptr) : "memory");
      }
      float s0 = 0.f, s1 = 0.f, v0 = 0.f, v1 = 0.f;
#if !defined(AF3_GG_FAST) || AF3_GG_FAST
#pragma unroll
      for (int nb = 0; nb < 16; ++nb) {
        const float a0 = bflo(x0[nb]), a1 = bfhi(x0[nb]), b0 = bflo(x1[nb]), b1 = bfhi(x1[nb]);
        s0 += a0 + a1; v0 = fmaf(a0, a0, fmaf(a1, a1, v0));
        s1 += b0 + b1; v1 = fmaf(b0, b0, fmaf(b1, b1, v1));
      }
      s0 += __shfl_xor_sync(0xffffffffu, s0, 1); s0 += __shfl_xor_sync(0xffffffffu, s0, 2);
      s1 += __shfl_xor_sync(0xffffffffu, s1, 1); s1 += __shfl_xor_sync(0xffffffffu, s1, 2);
      v0 += __shfl_xor_sync(0xffffffffu, v0, 1); v0 += __shfl_xor_sync(0xffffffffu, v0, 2);
      v1 += __shfl_xor_sync(0xffffffffu, v1, 1); v1 += __shfl_xor_sync(0xffffffffu, v1, 2);
      const float m0 = s0 * (1.f / 128.f), m1 = s1 * (1.f / 128.f);
      const float i0 = rsqrtf(fmaxf(fmaf(-m0, m0, v0 * (1.f / 128.f)), 0.f) + 1e-5f);
      const float i1 = rsqrtf(fmaxf(fmaf(-m1, m1, v1 * (1.f / 128.f)), 0.f) + 1e-5f);
      if constexpr (FOLD) {
        const float mi0 = fmaf(-m0, i0, 0.25f), mi1 = fmaf(-m1, i1, 0.25f);
#pragma unroll
        for (int nb = 0; nb < 16; ++nb) {
          if constexpr (GO_E8) {
            const int st = nb >> 2, hh = (nb >> 1) & 1, sh = 16 * (nb & 1);
            go8[st][2 * hh]     |= e8x2(fmaf(bflo(x0[nb]), i0, mi0), fmaf(bfhi(x0[nb]), i0, mi0)) << sh;
            go8[st][2 * hh + 1] |= e8x2(fmaf(bflo(x1[nb]), i1, mi1), fmaf(bfhi(x1[nb]), i1, mi1)) << sh;
          } else {
            af[nb >> 1][(nb & 1) * 2]     = packH(fmaf(bflo(x0[nb]), i0, mi0), fmaf(bfhi(x0[nb]), i0, mi0));
            af[nb >> 1][(nb & 1) * 2 + 1] = packH(fmaf(bflo(x1[nb]), i1, mi1), fmaf(bfhi(x1[nb]), i1, mi1));
          }
        }
      } else {
        const float mi0 = -m0 * i0, mi1 = -m1 * i1;
#pragma unroll
        for (int nb = 0; nb < 16; ++nb) {
          const float2 gm = SM ? *reinterpret_cast<const float2*>(sGmG + 8 * nb + 2 * q) : __ldg(reinterpret_cast<const float2*>(p.gmG + 8 * nb + 2 * q));
          const float2 bt = SM ? *reinterpret_cast<const float2*>(sBtG + 8 * nb + 2 * q) : __ldg(reinterpret_cast<const float2*>(p.btG + 8 * nb + 2 * q));
          af[nb >> 1][(nb & 1) * 2]     = packH(fmaf(fmaf(bflo(x0[nb]), i0, mi0), gm.x, bt.x), fmaf(fmaf(bfhi(x0[nb]), i0, mi0), gm.y, bt.y));
          af[nb >> 1][(nb & 1) * 2 + 1] = packH(fmaf(fmaf(bflo(x1[nb]), i1, mi1), gm.x, bt.x), fmaf(fmaf(bfhi(x1[nb]), i1, mi1), gm.y, bt.y));
        }
      }
#else
#pragma unroll
      for (int nb = 0; nb < 16; ++nb) {
        s0 += bflo(x0[nb]) + bfhi(x0[nb]); s1 += bflo(x1[nb]) + bfhi(x1[nb]);
      }
      s0 += __shfl_xor_sync(0xffffffffu, s0, 1); s0 += __shfl_xor_sync(0xffffffffu, s0, 2);
      s1 += __shfl_xor_sync(0xffffffffu, s1, 1); s1 += __shfl_xor_sync(0xffffffffu, s1, 2);
      const float m0 = s0 * (1.f / 128.f), m1 = s1 * (1.f / 128.f);
#pragma unroll
      for (int nb = 0; nb < 16; ++nb) {
        const float a = bflo(x0[nb]) - m0, b = bfhi(x0[nb]) - m0, c = bflo(x1[nb]) - m1, d = bfhi(x1[nb]) - m1;
        v0 = fmaf(a, a, v0); v0 = fmaf(b, b, v0); v1 = fmaf(c, c, v1); v1 = fmaf(d, d, v1);
      }
      v0 += __shfl_xor_sync(0xffffffffu, v0, 1); v0 += __shfl_xor_sync(0xffffffffu, v0, 2);
      v1 += __shfl_xor_sync(0xffffffffu, v1, 1); v1 += __shfl_xor_sync(0xffffffffu, v1, 2);
      const float i0 = rsqrtf(v0 * (1.f / 128.f) + 1e-5f), i1 = rsqrtf(v1 * (1.f / 128.f) + 1e-5f);
#pragma unroll
      for (int nb = 0; nb < 16; ++nb) {
        const float2 gm = __ldg(reinterpret_cast<const float2*>(p.gmG + 8 * nb + 2 * q));
        const float2 bt = __ldg(reinterpret_cast<const float2*>(p.btG + 8 * nb + 2 * q));
        af[nb >> 1][(nb & 1) * 2]     = packH(fmaf((bflo(x0[nb]) - m0) * i0, gm.x, bt.x), fmaf((bfhi(x0[nb]) - m0) * i0, gm.y, bt.y));
        af[nb >> 1][(nb & 1) * 2 + 1] = packH(fmaf((bflo(x1[nb]) - m1) * i1, gm.x, bt.x), fmaf((bfhi(x1[nb]) - m1) * i1, gm.y, bt.y));
      }
#endif
    }
    float accA[(HACC && !GO_E8) ? 1 : 64];
    uint32_t accAH[HACC ? 32 : 1];
    if constexpr (GO_E8) {
#pragma unroll
      for (int e = 0; e < 4; ++e) fenceR4(go8[e]);
      wgFence();
      chainRS128e8(accA, go8, dwG);
    } else {
#pragma unroll
      for (int e = 0; e < 8; ++e) fenceR4(af[e]);
      wgFence();
      if constexpr (HACC) { chainRS128H(accAH, af, dwG); } else { chainRS128(accA, af, dwG); }
    }
    wgCommit();
    if (p.prePair && k == 0) {
      PDL_WAIT(); PDL_TRIGGER();
      if (issuer) {
        if constexpr (DYN) issueXId(tCur);
        else { issueX(0); if constexpr (QKV_E8) { if (nIter > 1) issueX(1); } }
      }
    }
#if !defined(AF3_GG_FAST) || AF3_GG_FAST
    if constexpr (pfStatic) {
    if (pf && k > 0) {
      if constexpr (!GO_E8 && !BIASED) {
#pragma unroll
        for (int nb = 0; nb < 16; ++nb) {
          asm("mul.rn.f16x2 %0, %1, %2;\n" : "=r"(g0[nb]) : "r"(g0[nb]), "r"(0x38003800u));
          asm("mul.rn.f16x2 %0, %1, %2;\n" : "=r"(g1[nb]) : "r"(g1[nb]), "r"(0x38003800u));
        }
      }
      // Pin g0/g1 before wgWait0 so ptxas executes loads/scales inside Wg's empty latency window.
      asm volatile("" :: "r"(g0[0]), "r"(g0[1]), "r"(g0[2]), "r"(g0[3]), "r"(g0[4]), "r"(g0[5]), "r"(g0[6]), "r"(g0[7]),
                         "r"(g0[8]), "r"(g0[9]), "r"(g0[10]), "r"(g0[11]), "r"(g0[12]), "r"(g0[13]), "r"(g0[14]), "r"(g0[15]),
                         "r"(g1[0]), "r"(g1[1]), "r"(g1[2]), "r"(g1[3]), "r"(g1[4]), "r"(g1[5]), "r"(g1[6]), "r"(g1[7]),
                         "r"(g1[8]), "r"(g1[9]), "r"(g1[10]), "r"(g1[11]), "r"(g1[12]), "r"(g1[13]), "r"(g1[14]), "r"(g1[15]) : "memory");
    }
    }
#endif
    // Overlap xFull wait + conflict-free ldmatrix.x4 load of sXY behind Wg WGMMA (RW==2)!
    if constexpr (RW == 2) {
      if (!pf || k == 0) {
        barWait(xFull + bs, ph);
        loadX();
#if !defined(AF3_GG_FAST) || AF3_GG_FAST
        if constexpr (!GO_E8 && !BIASED) {
#pragma unroll
          for (int nb = 0; nb < 16; ++nb) {
            asm("mul.rn.f16x2 %0, %1, %2;\n" : "=r"(g0[nb]) : "r"(g0[nb]), "r"(0x38003800u));
            asm("mul.rn.f16x2 %0, %1, %2;\n" : "=r"(g1[nb]) : "r"(g1[nb]), "r"(0x38003800u));
          }
        }
#endif
      }
    }
    int tNxt = 0;
    if constexpr (DYN) {
      if (pf && k == 0) { asm volatile("fence.proxy.async.shared::cta;\n" ::: "memory"); }
      tNxt = claimTile(L::RW + cw);
      if (pf && issuer) {
        if (k > 0 || tNxt < p.tiles)
          asm volatile("cp.async.bulk.wait_group.read 0;\n" ::: "memory");
        if (tNxt < p.tiles) issueXId(tNxt);
      }
    } else if (pf && k + 1 < nIter) {
      if (k == 0) {
        asm volatile("fence.proxy.async.shared::cta;\n" ::: "memory");
        barSync(1 + cw);
      }
      if (issuer) {
        asm volatile("cp.async.bulk.wait_group.read 0;\n" ::: "memory");
        issueX(k + 1);
      }
    }
    wgWait0();
    if constexpr (GO_E8) {
      fenceF(accA);
#pragma unroll
      for (int e = 0; e < 4; ++e) fenceR4(go8[e]);
    } else {
      if constexpr (HACC) { fenceU(accAH); } else { fenceF(accA); }
#pragma unroll
      for (int e = 0; e < 8; ++e) fenceR4(af[e]);
    }

    // ---- Phase 1b: gate preloaded sXY (g0/g1) into go8/af, run Wout WGMMA
    if constexpr (BIASED) {
      // goutg90K's order: FP32 projection + gate bias, sigmoid, multiply,
      // then round the gated value. Q/K/V carry no gatingQueryBias.
      if constexpr (RW == 3) barWait(xFull + cw, ph);
      if constexpr (GO_E8) {
#pragma unroll
        for (int e = 0; e < 4; ++e) for (int j = 0; j < 4; ++j) go8[e][j] = 0u;
      }
#pragma unroll
      for (int nb = 0; nb < 16; ++nb) {
        uint32_t xa, xb;
        if constexpr (RW == 3) {
          const uint32_t* r = reinterpret_cast<const uint32_t*>(sXY0 + cur * L::HTILE + (nb >> 3) * 8192 + swz(rl, (nb & 7) * 16) + 4 * q);
#if LF_GRIDBIAS90_FAST && (!defined(AF3_GG_FAST) || AF3_GG_FAST)
          // Keep just this channel pair live, rather than hoisting the tile.
          xa = lds32(r); xb = lds32(r + 8 * 128 / 4);
#else
          xa = r[0]; xb = r[8 * 128 / 4];
#endif
        } else if constexpr (X_E8 && !X_W) {
          const uint16_t a = (uint16_t)(g0[nb >> 1] >> (16 * (nb & 1)));
          const uint16_t b = (uint16_t)(g1[nb >> 1] >> (16 * (nb & 1)));
          asm("cvt.rn.f16x2.e4m3x2 %0, %1;\n" : "=r"(xa) : "h"(a));
          asm("cvt.rn.f16x2.e4m3x2 %0, %1;\n" : "=r"(xb) : "h"(b));
        } else { xa = g0[nb]; xb = g1[nb]; }
        const float2 a = __half22float2(*reinterpret_cast<const __half2*>(&xa));
        const float2 b = __half22float2(*reinterpret_cast<const __half2*>(&xb));
        float2 ga, gb;
        if constexpr (HACC && !GO_E8) {
          ga = __half22float2(*reinterpret_cast<const __half2*>(&accAH[2 * nb]));
          gb = __half22float2(*reinterpret_cast<const __half2*>(&accAH[2 * nb + 1]));
        } else {
          const float sc = GO_E8 ? 2.f * p.e8hg : 1.f;
          ga = make_float2(__fmul_rn(accA[4 * nb], sc), __fmul_rn(accA[4 * nb + 1], sc));
          gb = make_float2(__fmul_rn(accA[4 * nb + 2], sc), __fmul_rn(accA[4 * nb + 3], sc));
        }
        const int c = 8 * nb + 2 * q;
        const float mul = GO_E8 ? 2.f : 1.f;  // undone by e8io after Wout
#if LF_GRIDBIAS90_FAST && (!defined(AF3_GG_FAST) || AF3_GG_FAST)
        const auto bias = [&] {
          if constexpr (RW == 3) return gridbias90::loadStoredPair<CACHE_BIAS, 1>(sGateBias, sBiasMeta, c);
          else return gridbias90::loadPair<CACHE_BIAS>(p.gateBias, sGateBias, c);
        }();
        const uint32_t oa = packH(mul * (a.x * sg(gridbias90::addValue(ga.x, bias.lo, bias.present))),
                                  mul * (a.y * sg(gridbias90::addValue(ga.y, bias.hi, bias.present))));
        const uint32_t ob = packH(mul * (b.x * sg(gridbias90::addValue(gb.x, bias.lo, bias.present))),
                                  mul * (b.y * sg(gridbias90::addValue(gb.y, bias.hi, bias.present))));
#else
        const uint32_t oa = packH(mul * (a.x * sg(gridbias90::add(ga.x, p.gateBias, c))),
                                  mul * (a.y * sg(gridbias90::add(ga.y, p.gateBias, c + 1))));
        const uint32_t ob = packH(mul * (b.x * sg(gridbias90::add(gb.x, p.gateBias, c))),
                                  mul * (b.y * sg(gridbias90::add(gb.y, p.gateBias, c + 1))));
#endif
        if constexpr (GO_E8) {
          const int st = nb >> 2, hh = (nb >> 1) & 1, sh = 16 * (nb & 1);
          go8[st][2 * hh] |= e8x2h(oa) << sh;
          go8[st][2 * hh + 1] |= e8x2h(ob) << sh;
        } else {
          af[nb >> 1][(nb & 1) * 2] = oa;
          af[nb >> 1][(nb & 1) * 2 + 1] = ob;
        }
      }
      if constexpr (GO_E8) {
#pragma unroll
        for (int e = 0; e < 4; ++e) fenceR4(go8[e]);
        wgFence(); chainRS128e8(accA, go8, dwOut); wgCommit(); wgWait0(); fenceF(accA);
#pragma unroll
        for (int e = 0; e < 4; ++e) fenceR4(go8[e]);
      } else {
#pragma unroll
        for (int e = 0; e < 8; ++e) fenceR4(af[e]);
        wgFence();
        if constexpr (HACC) { chainRS128H(accAH, af, dwOut); } else { chainRS128(accA, af, dwOut); }
        wgCommit(); wgWait0();
        if constexpr (HACC) { fenceU(accAH); } else { fenceF(accA); }
#pragma unroll
        for (int e = 0; e < 8; ++e) fenceR4(af[e]);
      }
    } else if constexpr (GO_E8) {
      if constexpr (RW == 3) {
        barWait(xFull + cw, ph);
#pragma unroll
        for (int e = 0; e < 4; ++e) { go8[e][0] = 0u; go8[e][1] = 0u; go8[e][2] = 0u; go8[e][3] = 0u; }
        // Stream 1 ldmatrix.x4 (2 nb = 16 cols) at a time so g0/g1 stay 4 regs instead of 32 (0 spills at 384 thr!)
#pragma unroll
        for (int u = 0; u < 8; ++u) {
          uint32_t r0, r1, r2, r3;
          const uint32_t row = 16 * wiw + (lane & 15);
          const uint32_t col = (u & 3) * 32 + (lane >> 4) * 16;
          const uint32_t ptr = sXYu + (u >> 2) * 8192 + swz(row, col);
          asm volatile("ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0,%1,%2,%3}, [%4];\n"
                       : "=r"(r0), "=r"(r1), "=r"(r2), "=r"(r3) : "r"(ptr) : "memory");
          const uint32_t gA[2] = { r0, r2 }, gB[2] = { r1, r3 };
#pragma unroll
          for (int j = 0; j < 2; ++j) {
            const int nb = 2 * u + j;
            uint32_t ga = packH(accA[4 * nb] * p.e8hg,     accA[4 * nb + 1] * p.e8hg);
            uint32_t gb = packH(accA[4 * nb + 2] * p.e8hg, accA[4 * nb + 3] * p.e8hg);
            uint32_t ta, tb, outA, outB;
            asm("tanh.approx.f16x2 %0, %1;\n" : "=r"(ta) : "r"(ga));
            asm("tanh.approx.f16x2 %0, %1;\n" : "=r"(tb) : "r"(gb));
            asm("fma.rn.f16x2 %0, %1, %2, %1;\n" : "=r"(outA) : "r"(gA[j]), "r"(ta));
            asm("fma.rn.f16x2 %0, %1, %2, %1;\n" : "=r"(outB) : "r"(gB[j]), "r"(tb));
            const int st = nb >> 2, hh = (nb >> 1) & 1, sh = 16 * (nb & 1);
            go8[st][2 * hh]     |= e8x2h(outA) << sh;
            go8[st][2 * hh + 1] |= e8x2h(outB) << sh;
          }
        }
      } else {
        if constexpr (X_E8) {
#pragma unroll
          for (int st = 0; st < 4; ++st) {
#pragma unroll
            for (int hh = 0; hh < 2; ++hh) {
              const int nb0 = 4 * st + 2 * hh;
              const uint32_t xA = g0[2 * st + hh], xB = g1[2 * st + hh];
              uint32_t h0a, h0b, h1a, h1b, t0a, t0b, t1a, t1b, o0a, o0b, o1a, o1b;
              const uint32_t g0a = packH(accA[4 * nb0] * p.e8hg,           accA[4 * nb0 + 1] * p.e8hg);
              const uint32_t g0b = packH(accA[4 * nb0 + 2] * p.e8hg,       accA[4 * nb0 + 3] * p.e8hg);
              const uint32_t g1a = packH(accA[4 * (nb0 + 1)] * p.e8hg,     accA[4 * (nb0 + 1) + 1] * p.e8hg);
              const uint32_t g1b = packH(accA[4 * (nb0 + 1) + 2] * p.e8hg, accA[4 * (nb0 + 1) + 3] * p.e8hg);
              asm("tanh.approx.f16x2 %0, %1;\n" : "=r"(t0a) : "r"(g0a));
              asm("tanh.approx.f16x2 %0, %1;\n" : "=r"(t0b) : "r"(g0b));
              asm("tanh.approx.f16x2 %0, %1;\n" : "=r"(t1a) : "r"(g1a));
              asm("tanh.approx.f16x2 %0, %1;\n" : "=r"(t1b) : "r"(g1b));
              asm("cvt.rn.f16x2.e4m3x2 %0, %1;\n" : "=r"(h0a) : "h"((uint16_t)xA));
              asm("cvt.rn.f16x2.e4m3x2 %0, %1;\n" : "=r"(h0b) : "h"((uint16_t)xB));
              asm("cvt.rn.f16x2.e4m3x2 %0, %1;\n" : "=r"(h1a) : "h"((uint16_t)(xA >> 16)));
              asm("cvt.rn.f16x2.e4m3x2 %0, %1;\n" : "=r"(h1b) : "h"((uint16_t)(xB >> 16)));
              asm("fma.rn.f16x2 %0, %1, %2, %1;\n" : "=r"(o0a) : "r"(h0a), "r"(t0a));
              asm("fma.rn.f16x2 %0, %1, %2, %1;\n" : "=r"(o0b) : "r"(h0b), "r"(t0b));
              asm("fma.rn.f16x2 %0, %1, %2, %1;\n" : "=r"(o1a) : "r"(h1a), "r"(t1a));
              asm("fma.rn.f16x2 %0, %1, %2, %1;\n" : "=r"(o1b) : "r"(h1b), "r"(t1b));
              go8[st][2 * hh]     = e8x2h(o0a) | (e8x2h(o1a) << 16);
              go8[st][2 * hh + 1] = e8x2h(o0b) | (e8x2h(o1b) << 16);
            }
          }
        } else {
#pragma unroll
          for (int e = 0; e < 4; ++e) { go8[e][0] = 0u; go8[e][1] = 0u; go8[e][2] = 0u; go8[e][3] = 0u; }
#pragma unroll
          for (int nb = 0; nb < 16; ++nb) {
            uint32_t ga, gb, ta, tb, outA, outB;
            ga = packH(accA[4 * nb] * p.e8hg,     accA[4 * nb + 1] * p.e8hg);
            gb = packH(accA[4 * nb + 2] * p.e8hg, accA[4 * nb + 3] * p.e8hg);
            asm("tanh.approx.f16x2 %0, %1;\n" : "=r"(ta) : "r"(ga));
            asm("tanh.approx.f16x2 %0, %1;\n" : "=r"(tb) : "r"(gb));
            asm("fma.rn.f16x2 %0, %1, %2, %1;\n" : "=r"(outA) : "r"(g0[nb]), "r"(ta));
            asm("fma.rn.f16x2 %0, %1, %2, %1;\n" : "=r"(outB) : "r"(g1[nb]), "r"(tb));
            const int st = nb >> 2, hh = (nb >> 1) & 1, sh = 16 * (nb & 1);
            go8[st][2 * hh]     |= e8x2h(outA) << sh;
            go8[st][2 * hh + 1] |= e8x2h(outB) << sh;
          }
        }
      }
#pragma unroll
      for (int e = 0; e < 4; ++e) fenceR4(go8[e]);
      wgFence();
      chainRS128e8(accA, go8, dwOut);
      wgCommit();
      wgWait0();
      fenceF(accA);
#pragma unroll
      for (int e = 0; e < 4; ++e) fenceR4(go8[e]);
    } else {
    if constexpr (HACC) {
#pragma unroll
      for (int nb = 0; nb < 16; ++nb) {
        uint32_t ga, gb, ta, tb, outA, outB;
        asm("mul.rn.f16x2 %0, %1, %2;\n" : "=r"(ga) : "r"(accAH[2 * nb]), "r"(0x38003800u));
        asm("mul.rn.f16x2 %0, %1, %2;\n" : "=r"(gb) : "r"(accAH[2 * nb + 1]), "r"(0x38003800u));
        asm("tanh.approx.f16x2 %0, %1;\n" : "=r"(ta) : "r"(ga));
        asm("tanh.approx.f16x2 %0, %1;\n" : "=r"(tb) : "r"(gb));
        asm("fma.rn.f16x2 %0, %1, %2, %1;\n" : "=r"(outA) : "r"(g0[nb]), "r"(ta));
        asm("fma.rn.f16x2 %0, %1, %2, %1;\n" : "=r"(outB) : "r"(g1[nb]), "r"(tb));
        af[nb >> 1][(nb & 1) * 2]     = outA;
        af[nb >> 1][(nb & 1) * 2 + 1] = outB;
      }
    } else {
#if !defined(AF3_GG_FAST) || AF3_GG_FAST
#pragma unroll
      for (int nb = 0; nb < 16; ++nb) {
        uint32_t ga, gb, ta, tb, outA, outB;
        asm("mul.rn.f16x2 %0, %1, %2;\n" : "=r"(ga) : "r"(packH(accA[4 * nb], accA[4 * nb + 1])), "r"(0x38003800u));
        asm("mul.rn.f16x2 %0, %1, %2;\n" : "=r"(gb) : "r"(packH(accA[4 * nb + 2], accA[4 * nb + 3])), "r"(0x38003800u));
        asm("tanh.approx.f16x2 %0, %1;\n" : "=r"(ta) : "r"(ga));
        asm("tanh.approx.f16x2 %0, %1;\n" : "=r"(tb) : "r"(gb));
        asm("fma.rn.f16x2 %0, %1, %2, %1;\n" : "=r"(outA) : "r"(g0[nb]), "r"(ta));
        asm("fma.rn.f16x2 %0, %1, %2, %1;\n" : "=r"(outB) : "r"(g1[nb]), "r"(tb));
        af[nb >> 1][(nb & 1) * 2]     = outA;
        af[nb >> 1][(nb & 1) * 2 + 1] = outB;
      }
#else
#pragma unroll
      for (int nb = 0; nb < 16; ++nb) {
        const float2 a = __half22float2(*reinterpret_cast<const __half2*>(&g0[nb]));
        const float2 b = __half22float2(*reinterpret_cast<const __half2*>(&g1[nb]));
        af[nb >> 1][(nb & 1) * 2]     = packH(a.x * sg(accA[4 * nb]),     a.y * sg(accA[4 * nb + 1]));
        af[nb >> 1][(nb & 1) * 2 + 1] = packH(b.x * sg(accA[4 * nb + 2]), b.y * sg(accA[4 * nb + 3]));
      }
#endif
    }
#pragma unroll
    for (int e = 0; e < 8; ++e) fenceR4(af[e]);
    wgFence();
    if constexpr (HACC) { chainRS128H(accAH, af, dwOut); } else { chainRS128(accA, af, dwOut); }
    wgCommit();
    wgWait0();
    if constexpr (HACC) { fenceU(accAH); } else { fenceF(accA); }
#pragma unroll
    for (int e = 0; e < 8; ++e) fenceR4(af[e]);
    }

    // ---- Update pair in sP via stmatrix.x4 + keep exact bf16-rounded values in p0/p1 for col LN2
    uint32_t p0[16], p1[16];
    float s0 = 0.f, s1 = 0.f, v0 = 0.f, v1 = 0.f;
#pragma unroll
    for (int nb = 0; nb < 16; ++nb) {
      uint32_t n0, n1;
#if LF_GRIDBIAS90_FAST && (!defined(AF3_GG_FAST) || AF3_GG_FAST)
      if constexpr (BIASED && RW == 3) {
        // sP is unchanged until the stmatrix loop below; the next TMA load is
        // issued later still. Kill all 32 LN1 pair registers across Wg/Wout.
        const uint32_t* r = reinterpret_cast<const uint32_t*>(sP + (nb >> 3) * 8192 + swz(rl, (nb & 7) * 16) + 4 * q);
        x0[nb] = lds32(r); x1[nb] = lds32(r + 8 * 128 / 4);
      }
#endif
      if constexpr (BIASED) {
        float2 a, b;
        if constexpr (HACC && !GO_E8) {
          a = __half22float2(*reinterpret_cast<const __half2*>(&accAH[2 * nb]));
          b = __half22float2(*reinterpret_cast<const __half2*>(&accAH[2 * nb + 1]));
        } else {
          a = make_float2(accA[4 * nb], accA[4 * nb + 1]);
          b = make_float2(accA[4 * nb + 2], accA[4 * nb + 3]);
        }
        const float sc = GO_E8 ? p.e8io : 1.f;
        const int c = 8 * nb + 2 * q;
#if LF_GRIDBIAS90_FAST && (!defined(AF3_GG_FAST) || AF3_GG_FAST)
        const auto bias = [&] {
          if constexpr (RW == 3) return gridbias90::loadStoredPair<false, 2>(nullptr, sBiasMeta, c);
          else return gridbias90::loadPair<CACHE_BIAS>(p.outBias, sOutBias, c);
        }();
        n0 = packB(gridbias90::residualValue(bflo(x0[nb]), a.x, sc, bias.lo, bias.present),
                   gridbias90::residualValue(bfhi(x0[nb]), a.y, sc, bias.hi, bias.present));
        n1 = packB(gridbias90::residualValue(bflo(x1[nb]), b.x, sc, bias.lo, bias.present),
                   gridbias90::residualValue(bfhi(x1[nb]), b.y, sc, bias.hi, bias.present));
#else
        n0 = packB(gridbias90::residual(bflo(x0[nb]), a.x, sc, p.outBias, c),
                   gridbias90::residual(bfhi(x0[nb]), a.y, sc, p.outBias, c + 1));
        n1 = packB(gridbias90::residual(bflo(x1[nb]), b.x, sc, p.outBias, c),
                   gridbias90::residual(bfhi(x1[nb]), b.y, sc, p.outBias, c + 1));
#endif
      } else if constexpr (GO_E8) {
        n0 = packB(fmaf(accA[4 * nb], p.e8io, bflo(x0[nb])),     fmaf(accA[4 * nb + 1], p.e8io, bfhi(x0[nb])));
        n1 = packB(fmaf(accA[4 * nb + 2], p.e8io, bflo(x1[nb])), fmaf(accA[4 * nb + 3], p.e8io, bfhi(x1[nb])));
      } else if constexpr (HACC) {
        const float2 d0 = __half22float2(*reinterpret_cast<const __half2*>(&accAH[2 * nb]));
        const float2 d1 = __half22float2(*reinterpret_cast<const __half2*>(&accAH[2 * nb + 1]));
        n0 = packB(bflo(x0[nb]) + d0.x, bfhi(x0[nb]) + d0.y);
        n1 = packB(bflo(x1[nb]) + d1.x, bfhi(x1[nb]) + d1.y);
      } else {
        n0 = packB(bflo(x0[nb]) + accA[4 * nb],     bfhi(x0[nb]) + accA[4 * nb + 1]);
        n1 = packB(bflo(x1[nb]) + accA[4 * nb + 2], bfhi(x1[nb]) + accA[4 * nb + 3]);
      }
      p0[nb] = n0; p1[nb] = n1;
      const float a0 = bflo(n0), a1 = bfhi(n0), b0v = bflo(n1), b1v = bfhi(n1);
      s0 += a0 + a1; s1 += b0v + b1v;
#if !defined(AF3_GG_FAST) || AF3_GG_FAST
      v0 = fmaf(a0, a0, fmaf(a1, a1, v0));
      v1 = fmaf(b0v, b0v, fmaf(b1v, b1v, v1));
#endif
    }
#pragma unroll
    for (int u = 0; u < 8; ++u) {
      const uint32_t row = 16 * wiw + (lane & 15);
      const uint32_t col = (u & 3) * 32 + (lane >> 4) * 16;
      const uint32_t ptr = sPu + (u >> 2) * 8192 + swz(row, col);
      asm volatile("stmatrix.sync.aligned.m8n8.x4.shared.b16 [%0], {%1,%2,%3,%4};\n"
                   :: "r"(ptr), "r"(p0[2 * u]), "r"(p1[2 * u]), "r"(p0[2 * u + 1]), "r"(p1[2 * u + 1]) : "memory");
    }
    asm volatile("fence.proxy.async.shared::cta;\n" ::: "memory");
    barSync(1 + cw);
    if (issuer) {
      const CUtensorMap* mpMap = &p.mp;
      if constexpr (EDGE) { if (isEdge) mpMap = &p.mpEdge; }
#pragma unroll
      for (int sl = 0; sl < 2; ++sl) {
        tma3StoreHint(mpMap, sPu + sl * 8192u, 64 * sl, p.tt ? ar : b0, p.tt ? b0 : ar, pOutPol);
      }
      asm volatile("cp.async.bulk.commit_group;\n" ::: "memory");
    }

    // ---- Phase 2a: col LN2 straight from bf16-rounded p0/p1 -> af[8][4] or go8[4][4]
    float ln2I0 = 0.f, ln2I1 = 0.f, ln2M0 = 0.f, ln2M1 = 0.f;
#if !defined(AF3_GG_FAST) || AF3_GG_FAST
    {
      s0 += __shfl_xor_sync(0xffffffffu, s0, 1); s0 += __shfl_xor_sync(0xffffffffu, s0, 2);
      s1 += __shfl_xor_sync(0xffffffffu, s1, 1); s1 += __shfl_xor_sync(0xffffffffu, s1, 2);
      v0 += __shfl_xor_sync(0xffffffffu, v0, 1); v0 += __shfl_xor_sync(0xffffffffu, v0, 2);
      v1 += __shfl_xor_sync(0xffffffffu, v1, 1); v1 += __shfl_xor_sync(0xffffffffu, v1, 2);
      const float m0 = s0 * (1.f / 128.f), m1 = s1 * (1.f / 128.f);
      const float i0 = rsqrtf(fmaxf(fmaf(-m0, m0, v0 * (1.f / 128.f)), 0.f) + 1e-5f);
      const float i1 = rsqrtf(fmaxf(fmaf(-m1, m1, v1 * (1.f / 128.f)), 0.f) + 1e-5f);
      const float mi0 = FOLD ? fmaf(-m0, i0, 0.25f) : (-m0 * i0), mi1 = FOLD ? fmaf(-m1, i1, 0.25f) : (-m1 * i1);
      if constexpr (QKV_E8) {
        ln2I0 = i0; ln2I1 = i1; ln2M0 = mi0; ln2M1 = mi1;
        const float i0s = 32.f * i0, i1s = 32.f * i1;
        const float mi0s = -m0 * i0s, mi1s = -m1 * i1s;
#pragma unroll
        for (int e = 0; e < 4; ++e) { go8[e][0] = 0u; go8[e][1] = 0u; go8[e][2] = 0u; go8[e][3] = 0u; }
#pragma unroll
        for (int nb = 0; nb < 16; ++nb) {
          const int st = nb >> 2, hh = (nb >> 1) & 1, sh = 16 * (nb & 1);
          go8[st][2 * hh]     |= e8x2(fmaf(bflo(p0[nb]), i0s, mi0s), fmaf(bfhi(p0[nb]), i0s, mi0s)) << sh;
          go8[st][2 * hh + 1] |= e8x2(fmaf(bflo(p1[nb]), i1s, mi1s), fmaf(bfhi(p1[nb]), i1s, mi1s)) << sh;
        }
      } else {
#pragma unroll
      for (int nb = 0; nb < 16; ++nb) {
        const int c = 8 * nb + 2 * q;
        uint32_t h0, h1;
        if constexpr (FOLD) {
          h0 = packH(fmaf(bflo(p0[nb]), i0, mi0), fmaf(bfhi(p0[nb]), i0, mi0));
          h1 = packH(fmaf(bflo(p1[nb]), i1, mi1), fmaf(bfhi(p1[nb]), i1, mi1));
        } else {
          const float2 gm = SM ? *reinterpret_cast<const float2*>(sGmQ + c) : __ldg(reinterpret_cast<const float2*>(p.gmQ + c));
          const float2 bt = __ldg(reinterpret_cast<const float2*>(p.btQ + c));
          h0 = packH(fmaf(fmaf(bflo(p0[nb]), i0, mi0), gm.x, bt.x), fmaf(fmaf(bfhi(p0[nb]), i0, mi0), gm.y, bt.y));
          h1 = packH(fmaf(fmaf(bflo(p1[nb]), i1, mi1), gm.x, bt.x), fmaf(fmaf(bfhi(p1[nb]), i1, mi1), gm.y, bt.y));
        }
        af[nb >> 1][(nb & 1) * 2]     = h0;
        af[nb >> 1][(nb & 1) * 2 + 1] = h1;
      }
      }
    }
#else
    {
      s0 += __shfl_xor_sync(0xffffffffu, s0, 1); s0 += __shfl_xor_sync(0xffffffffu, s0, 2);
      s1 += __shfl_xor_sync(0xffffffffu, s1, 1); s1 += __shfl_xor_sync(0xffffffffu, s1, 2);
      const float m0 = s0 * (1.f / 128.f), m1 = s1 * (1.f / 128.f);
#pragma unroll
      for (int nb = 0; nb < 16; ++nb) {
        const float a = bflo(p0[nb]) - m0, b = bfhi(p0[nb]) - m0, c = bflo(p1[nb]) - m1, d = bfhi(p1[nb]) - m1;
        v0 = fmaf(a, a, v0); v0 = fmaf(b, b, v0); v1 = fmaf(c, c, v1); v1 = fmaf(d, d, v1);
      }
      v0 += __shfl_xor_sync(0xffffffffu, v0, 1); v0 += __shfl_xor_sync(0xffffffffu, v0, 2);
      v1 += __shfl_xor_sync(0xffffffffu, v1, 1); v1 += __shfl_xor_sync(0xffffffffu, v1, 2);
      const float i0 = rsqrtf(v0 * (1.f / 128.f) + 1e-5f), i1 = rsqrtf(v1 * (1.f / 128.f) + 1e-5f);
      float bA[4] = {}, bB[4] = {};
#pragma unroll
      for (int nb = 0; nb < 16; ++nb) {
        const int c = 8 * nb + 2 * q;
        const float2 gm = __ldg(reinterpret_cast<const float2*>(p.gmQ + c));
        const float2 bt = __ldg(reinterpret_cast<const float2*>(p.btQ + c));
        const uint32_t h0 = packH(fmaf((bflo(p0[nb]) - m0) * i0, gm.x, bt.x), fmaf((bfhi(p0[nb]) - m0) * i0, gm.y, bt.y));
        const uint32_t h1 = packH(fmaf((bflo(p1[nb]) - m1) * i1, gm.x, bt.x), fmaf((bfhi(p1[nb]) - m1) * i1, gm.y, bt.y));
        af[nb >> 1][(nb & 1) * 2]     = h0;
        af[nb >> 1][(nb & 1) * 2 + 1] = h1;
        const float2 f0 = __half22float2(*reinterpret_cast<const __half2*>(&h0));
        const float2 f1 = __half22float2(*reinterpret_cast<const __half2*>(&h1));
#pragma unroll
        for (int h = 0; h < 4; ++h) {
          const float2 w = __half22float2(*reinterpret_cast<const __half2*>(sWb + h * 128 + c));
          bA[h] = fmaf(f0.x, w.x, fmaf(f0.y, w.y, bA[h]));
          bB[h] = fmaf(f1.x, w.x, fmaf(f1.y, w.y, bB[h]));
        }
      }
#pragma unroll
      for (int h = 0; h < 4; ++h) {
        bA[h] += __shfl_xor_sync(0xffffffffu, bA[h], 1); bA[h] += __shfl_xor_sync(0xffffffffu, bA[h], 2);
        bB[h] += __shfl_xor_sync(0xffffffffu, bB[h], 1); bB[h] += __shfl_xor_sync(0xffffffffu, bB[h], 2);
      }
      const float myA = (q == 0) ? bA[0] : (q == 1) ? bA[1] : (q == 2) ? bA[2] : bA[3];
      const float myB = (q == 0) ? bB[0] : (q == 1) ? bB[1] : (q == 2) ? bB[2] : bB[3];
      int rowA = ar, bbA = b0 + (int)rl;
      if constexpr (EDGE) {
        if (isEdge) {
          rowA = ar + (p.er == 4 ? wiw : (wiw >> 1));
          bbA  = b0 + (p.er == 4 ? 0 : ((wiw & 1) * 16)) + g;
        }
      }
      const int bbB = bbA + 8;
      if (rowA < p.n) {
        if (bbA < p.n) {
          const size_t ii = p.swap ? (size_t)bbA : (size_t)rowA, jj = p.swap ? (size_t)rowA : (size_t)bbA;
          p.bias[((size_t)q * p.n + ii) * p.stride + jj] = __float2half(LOG2E * myA);
        }
        if (bbB < p.n) {
          const size_t ii = p.swap ? (size_t)bbB : (size_t)rowA, jj = p.swap ? (size_t)rowA : (size_t)bbB;
          p.bias[((size_t)q * p.n + ii) * p.stride + jj] = __float2half(LOG2E * myB);
        }
      }
    }
#endif

    // ---- Phase 2b: col Q, K, V WGMMAs (2 in flight for RW=2; 1 at a time for RW=3 to stay <=168 regs, 0 spills)
    const uint64_t dwQ = desc(su(sWq)), dwK = desc(su(sWk)), dwV = desc(su(sWv));
    float accB[(HACC || RW == 3) ? 1 : (K136 ? 68 : 64)];
    uint32_t accBH[(HACC && RW == 2) ? (K136 ? 34 : 32) : 1];
    if constexpr (QKV_E8) {
#pragma unroll
      for (int e = 0; e < 4; ++e) fenceR4(go8[e]);
      wgFence();
      chainRS128e8(accA, go8, dwQ); wgCommit();
      if constexpr (K136) { chainRS136e8(accB, go8, dwK); } else { chainRS128e8(accB, go8, dwK); }
      wgCommit();
    } else {
#pragma unroll
      for (int e = 0; e < 8; ++e) fenceR4(af[e]);
      wgFence();
      if constexpr (HACC) {
        chainRS128H(accAH, af, dwQ); wgCommit();
        if constexpr (RW == 2) {
          if constexpr (K136) { chainRS136H(accBH, af, dwK); } else { chainRS128H(accBH, af, dwK); }
          wgCommit();
        }
      } else {
        chainRS128(accA, af, dwQ); wgCommit();
        if constexpr (RW == 2) {
          if constexpr (K136) { chainRS136(accB, af, dwK); } else { chainRS128(accB, af, dwK); }
          wgCommit();
        }
      }
    }
#if !defined(AF3_GG_FAST) || AF3_GG_FAST
    if constexpr (!K136) {
      // Overlap full 4-head bias dot (128 fma.rn.f16x2 + 16 LDS.128) + shuffle + global scatter behind Q + K WGMMAs!
      // Reading af read-only while Q/K WGMMAs are in flight is legal in Hopper PTX and frees 8 regs across Q/K launch.
      float bA[4], bB[4];
      if constexpr (BIASED && !HACC && !GO_E8) {
        // The newly admitted non-approx path must not inherit the old f16
        // accumulation of the four pair-bias dot products.
#pragma unroll
        for (int h = 0; h < 4; ++h) { bA[h] = 0.f; bB[h] = 0.f; }
#pragma unroll
        for (int nb = 0; nb < 16; ++nb) {
          const int c = 8 * nb + 2 * q;
          const float2 a = __half22float2(*reinterpret_cast<const __half2*>(&af[nb >> 1][(nb & 1) * 2]));
          const float2 b = __half22float2(*reinterpret_cast<const __half2*>(&af[nb >> 1][(nb & 1) * 2 + 1]));
#pragma unroll
          for (int h = 0; h < 4; ++h) {
            const uint32_t w = SM ? reinterpret_cast<const uint32_t*>(sWb)[(c >> 1) * 4 + h]
                                  : *reinterpret_cast<const uint32_t*>(sWb + h * 128 + c);
            const float2 f = __half22float2(*reinterpret_cast<const __half2*>(&w));
            bA[h] = fmaf(a.x, f.x, fmaf(a.y, f.y, bA[h]));
            bB[h] = fmaf(b.x, f.x, fmaf(b.y, f.y, bB[h]));
          }
        }
#pragma unroll
        for (int h = 0; h < 4; ++h) {
          bA[h] += __shfl_xor_sync(~0u, bA[h], 1); bA[h] += __shfl_xor_sync(~0u, bA[h], 2);
          bB[h] += __shfl_xor_sync(~0u, bB[h], 1); bB[h] += __shfl_xor_sync(~0u, bB[h], 2);
        }
      } else {
      uint32_t bA2[4] = {}, bB2[4] = {};
#pragma unroll
      for (int nb = 0; nb < 16; ++nb) {
        const int c = 8 * nb + 2 * q;
        const uint32_t h0 = QKV_E8 ? packH(fmaf(bflo(p0[nb]), ln2I0, ln2M0), fmaf(bfhi(p0[nb]), ln2I0, ln2M0))
                                   : af[nb >> 1][(nb & 1) * 2];
        const uint32_t h1 = QKV_E8 ? packH(fmaf(bflo(p1[nb]), ln2I1, ln2M1), fmaf(bfhi(p1[nb]), ln2I1, ln2M1))
                                   : af[nb >> 1][(nb & 1) * 2 + 1];
        if constexpr (SM) {
          const uint4 wv = reinterpret_cast<const uint4*>(sWb)[c >> 1];
          const uint32_t ws[4] = { wv.x, wv.y, wv.z, wv.w };
#pragma unroll
          for (int h = 0; h < 4; ++h) {
            asm("fma.rn.f16x2 %0, %1, %2, %0;\n" : "+r"(bA2[h]) : "r"(h0), "r"(ws[h]));
            asm("fma.rn.f16x2 %0, %1, %2, %0;\n" : "+r"(bB2[h]) : "r"(h1), "r"(ws[h]));
          }
        } else {
#pragma unroll
          for (int h = 0; h < 4; ++h) {
            const uint32_t w2 = *reinterpret_cast<const uint32_t*>(sWb + h * 128 + c);
            asm("fma.rn.f16x2 %0, %1, %2, %0;\n" : "+r"(bA2[h]) : "r"(h0), "r"(w2));
            asm("fma.rn.f16x2 %0, %1, %2, %0;\n" : "+r"(bB2[h]) : "r"(h1), "r"(w2));
          }
        }
      }
#pragma unroll
      for (int h = 0; h < 4; ++h) {
        const float2 fa2 = __half22float2(*reinterpret_cast<const __half2*>(&bA2[h]));
        const float2 fb2 = __half22float2(*reinterpret_cast<const __half2*>(&bB2[h]));
        float sA = fa2.x + fa2.y, sB = fb2.x + fb2.y;
        sA += __shfl_xor_sync(0xffffffffu, sA, 1); sA += __shfl_xor_sync(0xffffffffu, sA, 2);
        sB += __shfl_xor_sync(0xffffffffu, sB, 1); sB += __shfl_xor_sync(0xffffffffu, sB, 2);
        bA[h] = sA; bB[h] = sB;
      }
      }
      const float myA = (q == 0) ? bA[0] : (q == 1) ? bA[1] : (q == 2) ? bA[2] : bA[3];
      const float myB = (q == 0) ? bB[0] : (q == 1) ? bB[1] : (q == 2) ? bB[2] : bB[3];
      int rowA = ar, bbA = b0 + (int)rl;
      if constexpr (EDGE) {
        if (isEdge) {
          rowA = ar + (p.er == 4 ? wiw : (wiw >> 1));
          bbA  = b0 + (p.er == 4 ? 0 : ((wiw & 1) * 16)) + g;
        }
      }
      const int bbB = bbA + 8;
      if (rowA < p.n) {
        if (bbA < p.n) {
          const size_t ii = p.swap ? (size_t)bbA : (size_t)rowA, jj = p.swap ? (size_t)rowA : (size_t)bbA;
          p.bias[((size_t)q * p.n + ii) * p.stride + jj] = __float2half(LOG2E * myA);
        }
        if (bbB < p.n) {
          const size_t ii = p.swap ? (size_t)bbB : (size_t)rowA, jj = p.swap ? (size_t)rowA : (size_t)bbB;
          p.bias[((size_t)q * p.n + ii) * p.stride + jj] = __float2half(LOG2E * myB);
        }
      }
    }
#endif

    auto epiStore = [&](int blk, auto& acc, bool needWait, bool startNextP) {
      if constexpr (HACC) { fenceU(acc); } else { fenceF(acc); }
      uint8_t* Ys = (K8 && Q8 && blk == 1) ? (sXY + 8192) : sXY;
      if (needWait) {
        if (issuer) asm volatile("cp.async.bulk.wait_group.read 0;\n" ::: "memory");
        barSync(1 + cw);
      }
      if constexpr (LF_Q16_BYTES && PACKED && !K8 && HACC) {
        if (blk == 0 && p.q16b) {
          const __half2 scH2 = __float2half2_rn(p.q16s);
          const uint32_t sc2 = *reinterpret_cast<const uint32_t*>(&scH2);
          const uint32_t swB = ((uint32_t)rl >> 2) & 1u;
#pragma unroll
          for (int nb = 0; nb < 16; ++nb) {
            const uint32_t off = (uint32_t)(nb >> 2) * 2048u + ((((uint32_t)(nb >> 1) & 1u) ^ swB) << 4) + ((uint32_t)(nb & 1) << 3) + 2u * q;
            uint32_t s0, s1; uint16_t e0, e1;
            asm("mul.rn.f16x2 %0, %1, %2;\n" : "=r"(s0) : "r"(acc[2 * nb]),     "r"(sc2));
            asm("mul.rn.f16x2 %0, %1, %2;\n" : "=r"(s1) : "r"(acc[2 * nb + 1]), "r"(sc2));
            asm("cvt.rn.satfinite.e4m3x2.f16x2 %0, %1;\n" : "=h"(e0) : "r"(s0));
            asm("cvt.rn.satfinite.e4m3x2.f16x2 %0, %1;\n" : "=h"(e1) : "r"(s1));
            *reinterpret_cast<uint16_t*>(Ys + (uint32_t)rl * 32u + off)       = e0;
            *reinterpret_cast<uint16_t*>(Ys + (uint32_t)(rl + 8) * 32u + off) = e1;
          }
          asm volatile("fence.proxy.async.shared::cta;\n" ::: "memory");
          barSync(1 + cw);
          if (issuer) {
            asm volatile("cp.async.bulk.tensor.4d.global.shared::cta.bulk_group [%0, {%2, %3, %4, %5}], [%1];\n"
                         :: "l"(&p.mo8), "r"(su(Ys)), "r"(0), "r"(b0), "r"(ar), "r"(0) : "memory");
            asm volatile("cp.async.bulk.commit_group;\n" ::: "memory");
            if constexpr (DYN) {
              if (startNextP && tNxt < p.tiles) {
                asm volatile("cp.async.bulk.wait_group.read 1;\n" ::: "memory");
                issuePId(tNxt);
              }
            } else if (startNextP && k + NST_BUF < nIter) {
              asm volatile("cp.async.bulk.wait_group.read 1;\n" ::: "memory");
              issueP(k + NST_BUF);
            }
          }
          return;
        }
      }
      if (K8 && (blk == 1 || (Q8 && blk == 0))) {
        if constexpr (PACKED) {
          if (blk == 1) {
            const uint32_t sw = (uint32_t)((rl >> 2) & 1);
            if constexpr (QKV_E8) {
              const float4* sbB = sQkvSB + 64;
#pragma unroll
              for (int nb = 0; nb < 16; ++nb) {
                const float4 sb = sbB[4 * nb + q];
                uint16_t e0, e1;
                asm("cvt.rn.satfinite.e4m3x2.f32 %0, %2, %1;" : "=h"(e0) : "f"(fmaf(acc[4 * nb],     sb.x, sb.z)), "f"(fmaf(acc[4 * nb + 1], sb.y, sb.w)));
                asm("cvt.rn.satfinite.e4m3x2.f32 %0, %2, %1;" : "=h"(e1) : "f"(fmaf(acc[4 * nb + 2], sb.x, sb.z)), "f"(fmaf(acc[4 * nb + 3], sb.y, sb.w)));
                const uint32_t hh = (uint32_t)(nb >> 2);
                const uint32_t off = ((((uint32_t)((nb >> 1) & 1)) ^ sw) << 4) + ((uint32_t)(nb & 1) << 3) + 2u * q;
                *reinterpret_cast<uint16_t*>(Ys + hh * 2048u + rl * 32u + off)       = e0;
                *reinterpret_cast<uint16_t*>(Ys + hh * 2048u + (rl + 8) * 32u + off) = e1;
              }
            } else if constexpr (HACC) {
              const __half2 scH2 = __float2half2_rn(4.f);
              const uint32_t sc2 = *reinterpret_cast<const uint32_t*>(&scH2);
#pragma unroll
              for (int nb = 0; nb < 16; ++nb) {
                uint32_t s0, s1; uint16_t e0, e1;
                asm("mul.rn.f16x2 %0, %1, %2;\n" : "=r"(s0) : "r"(acc[2 * nb]), "r"(sc2));
                asm("mul.rn.f16x2 %0, %1, %2;\n" : "=r"(s1) : "r"(acc[2 * nb + 1]), "r"(sc2));
                asm("cvt.rn.satfinite.e4m3x2.f16x2 %0, %1;\n" : "=h"(e0) : "r"(s0));
                asm("cvt.rn.satfinite.e4m3x2.f16x2 %0, %1;\n" : "=h"(e1) : "r"(s1));
                const uint32_t hh = (uint32_t)(nb >> 2);
                const uint32_t off = ((((uint32_t)((nb >> 1) & 1)) ^ sw) << 4) + ((uint32_t)(nb & 1) << 3) + 2u * q;
                *reinterpret_cast<uint16_t*>(Ys + hh * 2048u + rl * 32u + off)       = e0;
                *reinterpret_cast<uint16_t*>(Ys + hh * 2048u + (rl + 8) * 32u + off) = e1;
              }
            } else {
#pragma unroll
              for (int nb = 0; nb < 16; ++nb) {
                const __nv_fp8x2_e4m3 e0(make_float2(4.f * acc[4 * nb],     4.f * acc[4 * nb + 1])),
                                      e1(make_float2(4.f * acc[4 * nb + 2], 4.f * acc[4 * nb + 3]));
                const uint32_t hh = (uint32_t)(nb >> 2);
                const uint32_t off = ((((uint32_t)((nb >> 1) & 1)) ^ sw) << 4) + ((uint32_t)(nb & 1) << 3) + 2u * q;
                *reinterpret_cast<uint16_t*>(Ys + hh * 2048u + rl * 32u + off)       = *reinterpret_cast<const uint16_t*>(&e0);
                *reinterpret_cast<uint16_t*>(Ys + hh * 2048u + (rl + 8) * 32u + off) = *reinterpret_cast<const uint16_t*>(&e1);
              }
            }
            asm volatile("fence.proxy.async.shared::cta;\n" ::: "memory");
            barSync(1 + cw);
            if (issuer) {
              const size_t slotB = p.v8t ? 16384u : 24576u;
              const uint64_t gBase = (uint64_t)(p.kvPack + (((size_t)(ar >> 2) * (size_t)p.kvT + (size_t)(b0 >> 6)) * 4u) * slotB + (uint32_t)(ar & 3) * 2048u);
#pragma unroll
              for (int hh = 0; hh < 4; ++hh)
                asm volatile("cp.async.bulk.global.shared::cta.bulk_group [%0], [%1], 2048;\n"
                             :: "l"(gBase + (uint64_t)hh * (uint64_t)slotB), "r"(su(Ys) + (uint32_t)hh * 2048u) : "memory");
              asm volatile("cp.async.bulk.commit_group;\n" ::: "memory");
            }
            return;
          }
        }
        const uint32_t sw = (uint32_t)(rl & 7);
        const bool pkQ = PACKED && (blk == 0) && p.qPk;
        const uint32_t rowB = pkQ ? 32u : 128u, swP = ((uint32_t)rl >> 2) & 1u;
        if constexpr (QKV_E8) {
          const float4* sbB = sQkvSB + blk * 64;
#pragma unroll
          for (int nb = 0; nb < 16; ++nb) {
            const float4 sb = sbB[4 * nb + q];
            uint16_t e0, e1;
            asm("cvt.rn.satfinite.e4m3x2.f32 %0, %2, %1;" : "=h"(e0) : "f"(fmaf(acc[4 * nb],     sb.x, sb.z)), "f"(fmaf(acc[4 * nb + 1], sb.y, sb.w)));
            asm("cvt.rn.satfinite.e4m3x2.f32 %0, %2, %1;" : "=h"(e1) : "f"(fmaf(acc[4 * nb + 2], sb.x, sb.z)), "f"(fmaf(acc[4 * nb + 3], sb.y, sb.w)));
            const uint32_t off = pkQ ? ((uint32_t)(nb >> 2) * 2048u + ((((uint32_t)(nb >> 1) & 1u) ^ swP) << 4) + ((uint32_t)(nb & 1) << 3) + 2u * q)
                                     : ((((uint32_t)(nb >> 1) ^ sw) << 4) + ((uint32_t)(nb & 1) << 3) + 2u * q);
            *reinterpret_cast<uint16_t*>(Ys + (uint32_t)rl * rowB + off)       = e0;
            *reinterpret_cast<uint16_t*>(Ys + (uint32_t)(rl + 8) * rowB + off) = e1;
          }
        } else if constexpr (HACC) {
          const float sc8 = blk ? 4.f : p.q8s;
          const __half2 scH2 = __float2half2_rn(sc8);
          const uint32_t sc2 = *reinterpret_cast<const uint32_t*>(&scH2);
#pragma unroll
          for (int nb = 0; nb < 16; ++nb) {
            const uint32_t off = pkQ ? ((uint32_t)(nb >> 2) * 2048u + ((((uint32_t)(nb >> 1) & 1u) ^ swP) << 4) + ((uint32_t)(nb & 1) << 3) + 2u * q)
                                     : ((((uint32_t)(nb >> 1) ^ sw) << 4) + ((uint32_t)(nb & 1) << 3) + 2u * q);
            uint32_t s0, s1; uint16_t e0, e1;
            asm("mul.rn.f16x2 %0, %1, %2;\n" : "=r"(s0) : "r"(acc[2 * nb]), "r"(sc2));
            asm("mul.rn.f16x2 %0, %1, %2;\n" : "=r"(s1) : "r"(acc[2 * nb + 1]), "r"(sc2));
            asm("cvt.rn.satfinite.e4m3x2.f16x2 %0, %1;\n" : "=h"(e0) : "r"(s0));
            asm("cvt.rn.satfinite.e4m3x2.f16x2 %0, %1;\n" : "=h"(e1) : "r"(s1));
            *reinterpret_cast<uint16_t*>(Ys + (uint32_t)rl * rowB + off)       = e0;
            *reinterpret_cast<uint16_t*>(Ys + (uint32_t)(rl + 8) * rowB + off) = e1;
          }
        } else {
          const float sc8 = blk ? 4.f : p.q8s;
#pragma unroll
          for (int nb = 0; nb < 16; ++nb) {
            const uint32_t off = pkQ ? ((uint32_t)(nb >> 2) * 2048u + ((((uint32_t)(nb >> 1) & 1u) ^ swP) << 4) + ((uint32_t)(nb & 1) << 3) + 2u * q)
                                     : ((((uint32_t)(nb >> 1) ^ sw) << 4) + ((uint32_t)(nb & 1) << 3) + 2u * q);
            const __nv_fp8x2_e4m3 e0(make_float2(sc8 * acc[4 * nb],     sc8 * acc[4 * nb + 1])),
                                  e1(make_float2(sc8 * acc[4 * nb + 2], sc8 * acc[4 * nb + 3]));
            *reinterpret_cast<uint16_t*>(Ys + (uint32_t)rl * rowB + off)       = *reinterpret_cast<const uint16_t*>(&e0);
            *reinterpret_cast<uint16_t*>(Ys + (uint32_t)(rl + 8) * rowB + off) = *reinterpret_cast<const uint16_t*>(&e1);
          }
        }
        asm volatile("fence.proxy.async.shared::cta;\n" ::: "memory");
        barSync(1 + cw);
        if (issuer) {
          if constexpr (EDGE) {
            if (isEdge) {
              const uint32_t rStr = (p.er == 2) ? 4096u : 2048u;
#pragma unroll
              for (int r = 0; r < 4; ++r) {
                if (r >= p.er) break;
                if (ar + r < p.n) {
                  tma3StoreHint(&p.mo8Edge, su(Ys) + (uint32_t)r * rStr, 256 * blk, ar + r, b0, qkvPol);
                }
              }
            } else {
              if (pkQ) tma4StoreHint(&p.mo8, su(Ys), 0, b0, ar, 0, qkvPol);
              else     tma3StoreHint(&p.mo8, su(Ys), 256 * blk, p.tt ? b0 : ar, p.tt ? ar : b0, qkvPol);
            }
          } else {
            if (pkQ) tma4StoreHint(&p.mo8, su(Ys), 0, b0, ar, 0, qkvPol);
            else     tma3StoreHint(&p.mo8, su(Ys), 256 * blk, p.tt ? b0 : ar, p.tt ? ar : b0, qkvPol);
          }
          asm volatile("cp.async.bulk.commit_group;\n" ::: "memory");
          if constexpr (DYN) {
            if (startNextP && tNxt < p.tiles) {
              asm volatile("cp.async.bulk.wait_group.read 1;\n" ::: "memory");
              issuePId(tNxt);
            }
          } else if (startNextP && k + NST_BUF < nIter) {
            asm volatile("cp.async.bulk.wait_group.read 1;\n" ::: "memory");
            issueP(k + NST_BUF);
          }
        }
        return;
      }
      const uint32_t Ysu = su(Ys);
      if constexpr (K8 && Q8) {
        if (blk == 2 && p.v8t && !(EDGE && isEdge) && p.v8tOnly) {
        const uint32_t kOff = (uint32_t)(16 * wiw + 4 * (g >> 1));
        const uint32_t sel1 = (g & 1) ? 0x7351u : 0x6240u;
#pragma unroll
        for (int nb = 0; nb < 16; ++nb) {
          uint16_t eA, eB;
          if constexpr (QKV_E8) {
            const float4 sb = sQkvSB[128 + 4 * nb + q];
            asm("cvt.rn.satfinite.e4m3x2.f32 %0, %2, %1;" : "=h"(eA) : "f"(fmaf(acc[4 * nb],     sb.x, sb.z)), "f"(fmaf(acc[4 * nb + 1], sb.y, sb.w)));
            asm("cvt.rn.satfinite.e4m3x2.f32 %0, %2, %1;" : "=h"(eB) : "f"(fmaf(acc[4 * nb + 2], sb.x, sb.z)), "f"(fmaf(acc[4 * nb + 3], sb.y, sb.w)));
          } else {
            const float vs = p.vs;
            const uint32_t v8sc = p.v8sc;
            uint32_t hA, hB;
            if constexpr (HACC) {
              const __half2 vsh = __float2half2_rn(vs);
              const uint32_t vshU = *reinterpret_cast<const uint32_t*>(&vsh);
              asm("mul.rn.f16x2 %0, %1, %2;" : "=r"(hA) : "r"(acc[2 * nb]),     "r"(vshU));
              asm("mul.rn.f16x2 %0, %1, %2;" : "=r"(hB) : "r"(acc[2 * nb + 1]), "r"(vshU));
            } else {
              hA = packH(vs * acc[4 * nb],     vs * acc[4 * nb + 1]);
              hB = packH(vs * acc[4 * nb + 2], vs * acc[4 * nb + 3]);
            }
            asm("mul.rn.f16x2 %0, %1, %2;" : "=r"(hA) : "r"(hA), "r"(v8sc));
            asm("mul.rn.f16x2 %0, %1, %2;" : "=r"(hB) : "r"(hB), "r"(v8sc));
            asm("cvt.rn.satfinite.e4m3x2.f16x2 %0, %1;" : "=h"(eA) : "r"(hA));
            asm("cvt.rn.satfinite.e4m3x2.f16x2 %0, %1;" : "=h"(eB) : "r"(hB));
          }
          const uint32_t z = (uint32_t)eA | ((uint32_t)eB << 16);
          const uint32_t o1 = __shfl_xor_sync(~0u, z, 4);
          const uint32_t u = (g & 1) ? __byte_perm(o1, z, sel1) : __byte_perm(z, o1, sel1);
          const int c = 8 * nb + 2 * q + (g & 1);
          const uint32_t addr = Ysu + (uint32_t)c * 64u + (kOff ^ (((uint32_t)(c >> 1) & 3u) << 4));
          asm volatile("st.shared.b32 [%0], %1;\n" :: "r"(addr), "r"(u) : "memory");
        }
        asm volatile("fence.proxy.async.shared::cta;\n" ::: "memory");
        barSync(1 + cw);
        if (issuer) {
          if constexpr (PACKED) {
            const int slot0 = ((ar >> 2) * p.kvT + (b0 >> 6)) * 4;
            const int c0 = (ar & 3) * 128;
#pragma unroll
            for (int hh = 0; hh < 4; ++hh)
              asm volatile("cp.async.bulk.tensor.3d.global.shared::cta.bulk_group [%0, {%2, %3, %4}], [%1];\n"
                           :: "l"(&p.mv8t), "r"(Ysu + (uint32_t)hh * 2048u), "r"(c0), "r"(0), "r"(slot0 + hh) : "memory");
          } else {
            asm volatile("cp.async.bulk.tensor.3d.global.shared::cta.bulk_group [%0, {%2, %3, %4}], [%1];\n"
                         :: "l"(&p.mv8t), "r"(Ysu), "r"(0), "r"(2 * b0), "r"(ar) : "memory");
          }
          asm volatile("cp.async.bulk.commit_group;\n" ::: "memory");
        }
        return;
        }
      }
      if (blk == 0 && p.q16s != 0.f) {
        const float q16s = p.q16s;
        const bool pkQ16 = PACKED && !K8 && p.qPk;
        const uint32_t row = 16u * wiw + ((uint32_t)lane & 15u);
        const uint32_t n0 = (uint32_t)lane >> 4;
        const uint32_t qA = pkQ16
            ? (row * 64u + ((n0 ^ ((row >> 1) & 3u)) << 4))
            : (row * 128u + ((n0 ^ (row & 7u)) << 4));
        const uint32_t qB = qA ^ (pkQ16 ? 4096u : 64u);
#pragma unroll
        for (int u = 0; u < 8; ++u) {
          uint32_t h0, h1, h2, h3;
          if constexpr (HACC) {
            auto scH2 = [&](uint32_t w) -> uint32_t {
              const float2 f = __half22float2(*reinterpret_cast<const __half2*>(&w));
              return packH(f.x * q16s, f.y * q16s);
            };
            h0 = scH2(acc[4 * u]);     h1 = scH2(acc[4 * u + 1]);
            h2 = scH2(acc[4 * u + 2]); h3 = scH2(acc[4 * u + 3]);
          } else {
            const int nb0 = 2 * u, nb1 = nb0 + 1;
            const float2 f0 = __half22float2(__floats2half2_rn(acc[4 * nb0],     acc[4 * nb0 + 1]));
            const float2 f1 = __half22float2(__floats2half2_rn(acc[4 * nb0 + 2], acc[4 * nb0 + 3]));
            const float2 f2 = __half22float2(__floats2half2_rn(acc[4 * nb1],     acc[4 * nb1 + 1]));
            const float2 f3 = __half22float2(__floats2half2_rn(acc[4 * nb1 + 2], acc[4 * nb1 + 3]));
            h0 = packH(f0.x * q16s, f0.y * q16s); h1 = packH(f1.x * q16s, f1.y * q16s);
            h2 = packH(f2.x * q16s, f2.y * q16s); h3 = packH(f3.x * q16s, f3.y * q16s);
          }
          const uint32_t ptr = Ysu + ((((u & 2) ? qB : qA) ^ ((u & 1) ? 32u : 0u)) + ((u & 4) ? 8192u : 0u));
          asm volatile("stmatrix.sync.aligned.m8n8.x4.shared.b16 [%0], {%1,%2,%3,%4};\n"
                       :: "r"(ptr), "r"(h0), "r"(h1), "r"(h2), "r"(h3) : "memory");
        }
      } else {
        const float vs = blk == 2 ? p.vs : 1.f;
        const bool pack16 = PACKED && (K8 ? (!p.v8t && blk == 2) : (blk != 0 || p.qPk));
        const uint32_t row = 16u * wiw + ((uint32_t)lane & 15u);
        const uint32_t n0 = (uint32_t)lane >> 4;
        const uint32_t qA = pack16
            ? (row * 64u + ((n0 ^ ((row >> 1) & 3u)) << 4))
            : (row * 128u + ((n0 ^ (row & 7u)) << 4));
        const uint32_t qB = qA ^ (pack16 ? 4096u : 64u);
        const __half2 vsh = __float2half2_rn(vs);
        auto mulH2 = [&](uint32_t u) -> uint32_t {
          __half2 h = __hmul2(*reinterpret_cast<const __half2*>(&u), vsh);
          return *reinterpret_cast<const uint32_t*>(&h);
        };
#pragma unroll
        for (int u = 0; u < 8; ++u) {
          uint32_t h0, h1, h2, h3;
          if constexpr (QKV_E8) {
            const int nb0 = 2 * u, nb1 = nb0 + 1;
            const float4 sb0 = sQkvSB[blk * 64 + 4 * nb0 + q];
            const float4 sb1 = sQkvSB[blk * 64 + 4 * nb1 + q];
            h0 = packH(fmaf(acc[4 * nb0], sb0.x, sb0.z), fmaf(acc[4 * nb0 + 1], sb0.y, sb0.w));
            h1 = packH(fmaf(acc[4 * nb0 + 2], sb0.x, sb0.z), fmaf(acc[4 * nb0 + 3], sb0.y, sb0.w));
            h2 = packH(fmaf(acc[4 * nb1], sb1.x, sb1.z), fmaf(acc[4 * nb1 + 1], sb1.y, sb1.w));
            h3 = packH(fmaf(acc[4 * nb1 + 2], sb1.x, sb1.z), fmaf(acc[4 * nb1 + 3], sb1.y, sb1.w));
          } else if constexpr (HACC) {
            h0 = mulH2(acc[4 * u]);     h1 = mulH2(acc[4 * u + 1]);
            h2 = mulH2(acc[4 * u + 2]); h3 = mulH2(acc[4 * u + 3]);
          } else {
            const int nb0 = 2 * u, nb1 = nb0 + 1;
            h0 = packH(vs * acc[4 * nb0], vs * acc[4 * nb0 + 1]); h1 = packH(vs * acc[4 * nb0 + 2], vs * acc[4 * nb0 + 3]);
            h2 = packH(vs * acc[4 * nb1], vs * acc[4 * nb1 + 1]); h3 = packH(vs * acc[4 * nb1 + 2], vs * acc[4 * nb1 + 3]);
          }
          if constexpr (KV_RND && !K8 && !QKV_E8) {
            if (blk == 1) {
              auto r4 = [](uint32_t u) { return (u + 0x00070007u + ((u >> 4) & 0x00010001u)) & 0xfff0fff0u; };
              h0 = r4(h0); h1 = r4(h1); h2 = r4(h2); h3 = r4(h3);
            } else if (blk == 2) {
              auto r5 = [](uint32_t u) { return (u + 0x000f000fu + ((u >> 5) & 0x00010001u)) & 0xffe0ffe0u; };
              h0 = r5(h0); h1 = r5(h1); h2 = r5(h2); h3 = r5(h3);
            }
          }
          const uint32_t ptr = Ysu + ((((u & 2) ? qB : qA) ^ ((u & 1) ? 32u : 0u)) + ((u & 4) ? 8192u : 0u));
          asm volatile("stmatrix.sync.aligned.m8n8.x4.shared.b16 [%0], {%1,%2,%3,%4};\n"
                       :: "r"(ptr), "r"(h0), "r"(h1), "r"(h2), "r"(h3) : "memory");
        }
      }
      asm volatile("fence.proxy.async.shared::cta;\n" ::: "memory");
      barSync(1 + cw);
      if (issuer) {
        if constexpr (PACKED) {
          if constexpr (!K8) {
            if (blk != 0) {
              const uint64_t gBase = (uint64_t)(p.kvPack + (((size_t)(ar >> 2) * (size_t)p.kvT + (size_t)(b0 >> 6)) * 4u) * 32768u
                                                + (uint32_t)(ar & 3) * 8192u + (blk == 2 ? 4096u : 0u));
#pragma unroll
              for (int hh = 0; hh < 4; ++hh)
                asm volatile("cp.async.bulk.global.shared::cta.bulk_group [%0], [%1], 4096;\n"
                             :: "l"(gBase + (uint64_t)hh * 32768u), "r"(su(Ys) + (uint32_t)hh * 4096u) : "memory");
              asm volatile("cp.async.bulk.commit_group;\n" ::: "memory");
              return;
            }
          } else if (blk == 2 && !p.v8t) {
            const uint64_t gBase = (uint64_t)(p.kvPack + (((size_t)(ar >> 2) * (size_t)p.kvT + (size_t)(b0 >> 6)) * 4u) * 24576u
                                              + 8192u + (uint32_t)(ar & 3) * 4096u);
#pragma unroll
            for (int hh = 0; hh < 4; ++hh)
              asm volatile("cp.async.bulk.global.shared::cta.bulk_group [%0], [%1], 4096;\n"
                           :: "l"(gBase + (uint64_t)hh * 24576u), "r"(su(Ys) + (uint32_t)hh * 4096u) : "memory");
            asm volatile("cp.async.bulk.commit_group;\n" ::: "memory");
            return;
          }
        }
        if constexpr (EDGE) {
          if (isEdge) {
            const uint32_t rStr = (p.er == 2) ? 4096u : 2048u;
#pragma unroll
            for (int r = 0; r < 4; ++r) {
              if (r >= p.er) break;
              if (ar + r < p.n) {
                tma3StoreHint(&p.moEdge, su(Ys) + (uint32_t)r * rStr,         blk * 128,      ar + r, b0, qkvPol);
                tma3StoreHint(&p.moEdge, su(Ys) + 8192u + (uint32_t)r * rStr, blk * 128 + 64, ar + r, b0, qkvPol);
              }
            }
          } else {
            if (PACKED && !K8 && blk == 0 && p.qPk) {
              tma4StoreHint(&p.mo, su(Ys), 0, b0, ar, 0, qkvPol);
            } else {
              tma3StoreHint(&p.mo, su(Ys),         blk * 128,      p.tt ? b0 : ar, p.tt ? ar : b0, qkvPol);
              tma3StoreHint(&p.mo, su(Ys) + 8192u, blk * 128 + 64, p.tt ? b0 : ar, p.tt ? ar : b0, qkvPol);
            }
          }
        } else {
          if (PACKED && !K8 && blk == 0 && p.qPk) {
            tma4StoreHint(&p.mo, su(Ys), 0, b0, ar, 0, qkvPol);
          } else {
            tma3StoreHint(&p.mo, su(Ys),         blk * 128,      p.tt ? b0 : ar, p.tt ? ar : b0, qkvPol);
            tma3StoreHint(&p.mo, su(Ys) + 8192u, blk * 128 + 64, p.tt ? b0 : ar, p.tt ? ar : b0, qkvPol);
          }
        }
        asm volatile("cp.async.bulk.commit_group;\n" ::: "memory");
        if constexpr (DYN) {
          if (startNextP && tNxt < p.tiles) {
            asm volatile("cp.async.bulk.wait_group.read 1;\n" ::: "memory");
            issuePId(tNxt);
          }
        } else if (startNextP && k + NST_BUF < nIter) {
          asm volatile("cp.async.bulk.wait_group.read 1;\n" ::: "memory");
          issueP(k + NST_BUF);
        }
      }
      if constexpr (K8 && Q8) {
        if (blk == 2 && p.v8t && !(EDGE && isEdge)) {
        uint32_t vr[32];
        const uint32_t ysA = su(Ys);
#pragma unroll
        for (int dg = 0; dg < 4; ++dg) {
#pragma unroll
          for (int j = 0; j < 2; ++j) {
            const int pos = 8 * (4 * j + (lane >> 3)) + (lane & 7);
            const uint32_t cc = (uint32_t)((wiw & 1) * 4 + dg);
            const uint32_t a = ysA + (uint32_t)(wiw >> 1) * 8192u + (uint32_t)pos * 128u + ((cc ^ (uint32_t)(pos & 7)) << 4);
            asm volatile("ldmatrix.sync.aligned.m8n8.x4.trans.shared.b16 {%0,%1,%2,%3}, [%4];\n"
                         : "=r"(vr[8 * dg + 4 * j]), "=r"(vr[8 * dg + 4 * j + 1]), "=r"(vr[8 * dg + 4 * j + 2]), "=r"(vr[8 * dg + 4 * j + 3])
                         : "r"(a) : "memory");
          }
        }
        barSync(1 + cw);
        if (issuer) asm volatile("cp.async.bulk.wait_group.read 0;\n" ::: "memory");
        barSync(1 + cw);
#pragma unroll
        for (int dg = 0; dg < 4; ++dg) {
          uint32_t e[8];
#pragma unroll
          for (int kb = 0; kb < 8; ++kb) {
            uint32_t h; uint16_t e16;
            asm("mul.rn.f16x2 %0, %1, %2;" : "=r"(h) : "r"(vr[8 * dg + kb]), "r"(p.v8sc));
            asm("cvt.rn.satfinite.e4m3x2.f16x2 %0, %1;" : "=h"(e16) : "r"(h));
            e[kb] = e16;
          }
          const int c = 32 * wiw + 8 * dg + g;
          const uint32_t swz = (uint32_t)((c >> 1) & 3) << 4;
#pragma unroll
          for (int qq = 0; qq < 4; ++qq)
            asm volatile("st.shared.b32 [%0], %1;\n" :: "r"(ysA + (uint32_t)c * 64u + ((uint32_t)(16 * qq + 4 * q) ^ swz)), "r"(e[2 * qq] | (e[2 * qq + 1] << 16)) : "memory");
        }
        asm volatile("fence.proxy.async.shared::cta;\n" ::: "memory");
        barSync(1 + cw);
        if (issuer) {
          asm volatile("cp.async.bulk.tensor.3d.global.shared::cta.bulk_group [%0, {%2, %3, %4}], [%1];\n"
                       :: "l"(&p.mv8t), "r"(ysA), "r"(0), "r"(2 * b0), "r"(ar) : "memory");
          asm volatile("cp.async.bulk.commit_group;\n" ::: "memory");
        }
        }
      }
    };

    if constexpr (RW == 2) {
    if (pf && (DYN ? (tNxt < p.tiles) : (k + 1 < nIter))) {
      barWait(xFull + cw, (k + 1) & 1);
      loadX();
      barSync(1 + cw);
    }
    wgWait1();
    if constexpr (HACC) { epiStore(0, accAH, pf && k > 0 && (DYN ? (tNxt >= p.tiles) : (k + 1 == nIter)), true); }
    else                { epiStore(0, accA,  pf && k > 0 && (DYN ? (tNxt >= p.tiles) : (k + 1 == nIter)), true); }

    wgFence();
    if constexpr (QKV_E8) { chainRS128e8(accA, go8, dwV); }
    else if constexpr (HACC) { chainRS128H(accAH, af, dwV); }
    else { chainRS128(accA, af, dwV); }
    wgCommit();

    wgWait1();
    if constexpr (K136) {
      float myA, myB;
      if constexpr (HACC) {
        fenceU(accBH);
        myA = __low2float(*reinterpret_cast<const __half2*>(&accBH[32]));
        myB = __low2float(*reinterpret_cast<const __half2*>(&accBH[33]));
      } else {
        fenceF(accB);
        myA = accB[64];
        myB = accB[66];
      }
      int rowA = ar, bbA = b0 + (int)rl;
      if constexpr (EDGE) {
        if (isEdge) {
          rowA = ar + (p.er == 4 ? wiw : (wiw >> 1));
          bbA  = b0 + (p.er == 4 ? 0 : ((wiw & 1) * 16)) + g;
        }
      }
      const int bbB = bbA + 8;
      if (rowA < p.n) {
        if (bbA < p.n) {
          const size_t ii = p.swap ? (size_t)bbA : (size_t)rowA, jj = p.swap ? (size_t)rowA : (size_t)bbA;
          p.bias[((size_t)q * p.n + ii) * p.stride + jj] = __float2half(QKV_E8 ? fmaf(myA, wbSc, wbBi) : (LOG2E * myA));
        }
        if (bbB < p.n) {
          const size_t ii = p.swap ? (size_t)bbB : (size_t)rowA, jj = p.swap ? (size_t)rowA : (size_t)bbB;
          p.bias[((size_t)q * p.n + ii) * p.stride + jj] = __float2half(QKV_E8 ? fmaf(myB, wbSc, wbBi) : (LOG2E * myB));
        }
      }
    }
    if constexpr (HACC) { epiStore(1, accBH, !(K8 && Q8), false); }
    else                { epiStore(1, accB,  !(K8 && Q8), false); }

    wgWait0();
    if constexpr (HACC) { epiStore(2, accAH, true, false); }
    else                { epiStore(2, accA,  true, false); }
    } else {
    // RW == 3: single-accumulator sequential Q -> K -> V (3 WGs saturate tensor cores; 0 register spills!)
    wgWait0();
    if constexpr (HACC) { epiStore(0, accAH, false, true); }
    else                { epiStore(0, accA,  false, true); }
    if constexpr (K136) {
      uint32_t accKH[34];
      wgFence();
      chainRS136H(accKH, af, dwK);
      wgCommit();
      wgWait0();
      fenceU(accKH);
      const float myA = __low2float(*reinterpret_cast<const __half2*>(&accKH[32]));
      const float myB = __low2float(*reinterpret_cast<const __half2*>(&accKH[33]));
      const int rowA = ar, bbA = b0 + (int)rl, bbB = bbA + 8;
      if (rowA < p.n) {
        if (bbA < p.n) {
          const size_t ii = p.swap ? (size_t)bbA : (size_t)rowA, jj = p.swap ? (size_t)rowA : (size_t)bbA;
          p.bias[((size_t)q * p.n + ii) * p.stride + jj] = __float2half(LOG2E * myA);
        }
        if (bbB < p.n) {
          const size_t ii = p.swap ? (size_t)bbB : (size_t)rowA, jj = p.swap ? (size_t)rowA : (size_t)bbB;
          p.bias[((size_t)q * p.n + ii) * p.stride + jj] = __float2half(LOG2E * myB);
        }
      }
      epiStore(1, accKH, !(K8 && Q8), false);
    } else {
      wgFence();
      if constexpr (HACC) { chainRS128H(accAH, af, dwK); } else { chainRS128(accA, af, dwK); }
      wgCommit();
      wgWait0();
      if constexpr (HACC) { epiStore(1, accAH, !(K8 && Q8), false); }
      else                { epiStore(1, accA,  !(K8 && Q8), false); }
    }
    wgFence();
    if constexpr (HACC) { chainRS128H(accAH, af, dwV); } else { chainRS128(accA, af, dwV); }
    wgCommit();
    wgWait0();
    if constexpr (HACC) { epiStore(2, accAH, true, false); }
    else                { epiStore(2, accA,  true, false); }
    }
    if constexpr (QKV_E8) {
#pragma unroll
      for (int e = 0; e < 4; ++e) fenceR4(go8[e]);
    } else {
#pragma unroll
      for (int e = 0; e < 8; ++e) fenceR4(af[e]);
    }

    if (!pf && issuer && (DYN ? (tNxt < p.tiles) : (k + NST_BUF < nIter))) {
      asm volatile("cp.async.bulk.wait_group.read 0;\n" ::: "memory");
      if constexpr (DYN) issueXId(tNxt); else issueX(k + NST_BUF);
    }
    if constexpr (DYN) tCur = tNxt;
  }
  if (issuer) asm volatile("cp.async.bulk.wait_group.read 0;\n" ::: "memory");
#endif
}
#else
void tu_launchGoutGin(bool useEdge, bool k8, bool q8, bool ggSm, bool ggFold, bool useDyn, bool ggHacc, bool ggK136,
                      bool goE8, bool gg3wg, bool qkvE8, const ParamsGG* pg, const ParamsGGE* pge, unsigned grid, cudaStream_t stream, bool usePdl, bool gatherE8 = false);
#if LF_RF3_FUSE
void tu_launchGoutGinBias(bool useEdge, bool k8, bool q8, bool ggSm, bool ggFold, bool useDyn, bool ggHacc, bool ggK136,
                          bool goE8, bool gg3wg, bool qkvE8, const ParamsGG* pg, const ParamsGGE* pge, unsigned grid,
                          cudaStream_t stream, bool usePdl, bool gatherE8, const float* gateBias, const float* outBias);
#endif
#endif

#if !defined(LF_GOUT90_TU)
inline bool runGateGin(const half* gathered, const half* Wout, const float* ob, float* pair, int n, size_t q0, size_t rows, bool tr) {
  static const bool on = true;
  const fl90::GateOut& go = fl90::GATE_OUT;
  fl90::V8T_BUF = nullptr; fl90::V8T_PACK = false; fl90::KV16_BUF = nullptr; fl90::BIAS_T = false; fl90::V_SHIFT = 0.f; fl90::Q_PACKED = false; fl90::Q_BYTES = false;
  if (!on || tr || ((ob || go.qb) && !gridbias90::enabled()) || q0 != 0 || rows != (size_t)n * n || !FUSE_GIN.out || !FUSE_GIN.bias) return false;
  static const bool k8on = fp8Asked90();
  static const bool q8on = true;
  const bool k8 = k8on;
  const bool q8 = k8 && q8on && FUSE_GIN.qs > 0.f;
  static const bool ggSm = true;
#if !defined(AF3_GG_FAST) || AF3_GG_FAST
  static const bool ggFoldEnv = true;
#else
  constexpr bool ggFoldEnv = false;
#endif
  const bool biased = gridbias90::enabled() && (go.qb || ob || FUSE_GIN.biasChain);
  // LN folding is algebraic, as on the unbiased path. HACC/GO_E8 stay opt-in;
  // the biased specialization keeps gate, output and pair-bias sums in FP32.
  const bool ggFold = ggFoldEnv && ggSm && (!k8 || q8);
  static const int ggHaccEnv = haccAllowed() ? 1 : 0;
  const bool ggHacc = (ggHaccEnv >= 2) || (ggHaccEnv == 1 && n >= 256);
  const bool canPackCol = (ggFold && ggHacc) || biased;
  const int pv8 = fl90::pv8Level();
  const bool wantColV8t = canPackCol && (pv8 >= 4) && k8 && q8 && fl90::pv8tWillConsume(n, 4, 32);
  const bool wantColKv816Pack = canPackCol && !wantColV8t && k8 && q8 && fl90::kv816PackWillConsume(n, 4, 32);
  const bool wantColKv16Pack = canPackCol && !k8 && fl90::kv16PackWillConsume(n, 4, 32);
  const int tail = n & 63;
  static const bool ggE32 = true;
  const int er = tail <= 16 ? 4 : 2, ew = 64 / er;
  static const int sms = [] { int dev, s; CK(cudaGetDevice(&dev)); CK(cudaDeviceGetAttribute(&s, cudaDevAttrMultiProcessorCount, dev)); return s; }();
  const int wavesPlain = (n * ((n + 63) / 64) + LayGG::RW * sms - 1) / (LayGG::RW * sms);
  const int wavesEdge  = (n * (n / 64) + (n + er - 1) / er + LayGG::RW * sms - 1) / (LayGG::RW * sms);
  const bool useEdge = !wantColV8t && !wantColKv816Pack && !wantColKv16Pack && (tail >= 1 && (tail <= 16 || (ggE32 && tail <= 32)) && n >= 64 && wavesEdge < wavesPlain);
  static const int ggE8Env = 1;
  static const int ggQkvE8Env = 1;
  const bool wantGoE8 = k8 && q8 && ggFold && ggHacc && (ggE8Env != 0);
  const bool wantQkvE8 = wantGoE8 && !useEdge && (ggQkvE8Env > 0 ? (ggQkvE8Env >= 2 || n >= 384) : false);
  const float vShift16 = (wantColKv16Pack && ggFold) ? pairVShift(n, 4, 32) : 0.f;
  const float vShift8  = (wantColV8t && pv8 >= 6 && ggFold) ? pairVShift8(n, 4, 32) : 0.f;
  bool goE8 = false, qkvE8 = false;
  auto fillBase = [&](ParamsGG& p, int tilesRow, int tiles) {
    if (go.gatherE8) {
      p.mx = tc5a::map3(CU_TENSOR_MAP_DATA_TYPE_UINT8, gathered,
                        { (uint64_t)C, rows, 1 }, { (uint64_t)C, rows * C }, { 128, 64, 1 }, CU_TENSOR_MAP_SWIZZLE_128B);
    } else {
      p.mx = tc5a::map3(CU_TENSOR_MAP_DATA_TYPE_FLOAT16, gathered,
                        { (uint64_t)C, rows, 1 }, { (uint64_t)C * 2, rows * C * 2 }, { 64, 64, 1 }, CU_TENSOR_MAP_SWIZZLE_128B);
    }
    p.mp = tc5a::map3(CU_TENSOR_MAP_DATA_TYPE_BFLOAT16, pair,
                      { (uint64_t)C, (uint64_t)n, (uint64_t)n }, { (uint64_t)C * 2, (uint64_t)n * C * 2 },
                      { 64, 64, 1 }, CU_TENSOR_MAP_SWIZZLE_128B);
    const half* woutKm = ptc::kMajor(Wout, C, C);
    p.mw = tc5a::map3(CU_TENSOR_MAP_DATA_TYPE_FLOAT16, woutKm,
                      { (uint64_t)C, (uint64_t)C, 1 }, { (uint64_t)C * 2, (uint64_t)C * C * 2 }, { 64, 128, 1 }, CU_TENSOR_MAP_SWIZZLE_128B);
    if (ggFold) {
      const half* wgF = foldZeroSumRows(go.Wq, gin90::NQ, 384, 128, go.gamma, go.beta);
      if (wantGoE8) {
        auto wo8 = packGoE8(woutKm);
        auto wg8 = packGoE8(wgF);
        if (wo8.first && wg8.first) {
          p.mw  = tc5a::map3(CU_TENSOR_MAP_DATA_TYPE_UINT8, wo8.first,
                             { (uint64_t)C, (uint64_t)C, 1 }, { (uint64_t)C, (uint64_t)C * C }, { 128, 128, 1 }, CU_TENSOR_MAP_SWIZZLE_128B);
          p.mwg = tc5a::map3(CU_TENSOR_MAP_DATA_TYPE_UINT8, wg8.first,
                             { (uint64_t)C, 128, 1 }, { (uint64_t)C, (uint64_t)128 * C }, { 128, 128, 1 }, CU_TENSOR_MAP_SWIZZLE_128B);
          p.e8hg = 0.5f / wg8.second;
          p.e8io = 1.f / (2.f * wo8.second);
          goE8 = true;
          if (wantQkvE8) {
            auto qkv8 = packQkvE8Pr(FUSE_GIN.WqCol, gin90::NQ, 0, 384, FUSE_GIN.gmQ, FUSE_GIN.btQ, pairKShift(), vShift8);
            auto wb8  = packQkvE8Pr(FUSE_GIN.WbCol, 16, 0, 4, FUSE_GIN.gmQ, FUSE_GIN.btQ);
            if (qkv8.w && wb8.w) {
              p.mwqkv = tc5a::map3(CU_TENSOR_MAP_DATA_TYPE_UINT8, qkv8.w,
                                   { (uint64_t)C, 384, 1 }, { (uint64_t)C, (uint64_t)384 * C }, { 128, 128, 1 }, CU_TENSOR_MAP_SWIZZLE_128B);
              p.wb8Km = wb8.w;
              p.e8Sc = qkv8.invSc; p.e8Bi = qkv8.bi;
              p.wb8Sc = wb8.invSc; p.wb8Bi = wb8.bi;
              qkvE8 = true;
            }
          }
        }
      }
      if (!goE8) {
        p.mwg = tc5a::map3(CU_TENSOR_MAP_DATA_TYPE_FLOAT16, wgF,
                           { (uint64_t)C, 128, 1 }, { (uint64_t)C * 2, (uint64_t)128 * C * 2 }, { 64, 128, 1 }, CU_TENSOR_MAP_SWIZZLE_128B);
      }
      if (!qkvE8) {
        const half* wqF = foldZeroSumRows(FUSE_GIN.WqCol, gin90::NQ, 0, 384, FUSE_GIN.gmQ, FUSE_GIN.btQ, k8 ? pairKShift() : pairKShift16(n), k8 ? vShift8 : vShift16);
        const half* wbF = foldZeroSumRows(FUSE_GIN.WbCol, 16, 0, 4, FUSE_GIN.gmQ, FUSE_GIN.btQ);
        p.mwqkv = tc5a::map3(CU_TENSOR_MAP_DATA_TYPE_FLOAT16, wqF,
                             { (uint64_t)C, 384, 1 }, { (uint64_t)C * 2, (uint64_t)384 * C * 2 }, { 64, 128, 1 }, CU_TENSOR_MAP_SWIZZLE_128B);
        p.wbKm = wbF;
      }
    } else {
      p.mwg = tc5a::map3(CU_TENSOR_MAP_DATA_TYPE_FLOAT16, ptc::kMajor(go.Wq, C, gin90::NQ),
                         { (uint64_t)C, (uint64_t)gin90::NQ, 1 }, { (uint64_t)C * 2, (uint64_t)gin90::NQ * C * 2 }, { 64, 128, 1 }, CU_TENSOR_MAP_SWIZZLE_128B);
      p.mwqkv = tc5a::map3(CU_TENSOR_MAP_DATA_TYPE_FLOAT16, ptc::kMajor(FUSE_GIN.WqCol, C, gin90::NQ),
                           { (uint64_t)C, (uint64_t)gin90::NQ, 1 }, { (uint64_t)C * 2, (uint64_t)gin90::NQ * C * 2 }, { 64, 128, 1 }, CU_TENSOR_MAP_SWIZZLE_128B);
      p.wbKm = ptc::kMajor(FUSE_GIN.WbCol, C, 16);
    }
    p.mo = tc5a::map3(CU_TENSOR_MAP_DATA_TYPE_FLOAT16, FUSE_GIN.out,
                      { (uint64_t)gin90::NQ, (uint64_t)n, (uint64_t)n },
                      { (uint64_t)gin90::NQ * 2, (uint64_t)n * gin90::NQ * 2 },
                      { 64, 1, 64 }, CU_TENSOR_MAP_SWIZZLE_128B);
    if (k8) {
      p.mo8 = tc5a::map3(CU_TENSOR_MAP_DATA_TYPE_UINT8, FUSE_GIN.out,
                         { (uint64_t)gin90::NQ * 2, (uint64_t)n, (uint64_t)n },
                         { (uint64_t)gin90::NQ * 2, (uint64_t)n * gin90::NQ * 2 },
                         { 128, 1, 64 }, CU_TENSOR_MAP_SWIZZLE_128B);
    }
    p.gmG = go.gamma; p.btG = go.beta; p.gmQ = FUSE_GIN.gmQ; p.btQ = FUSE_GIN.btQ;
    p.bias = FUSE_GIN.bias;
    p.n = n; p.tilesRow = tilesRow; p.tiles = tiles; p.stride = FUSE_GIN.stride;
    p.swap = FUSE_GIN.swapBias;
    p.q8s = q8 ? (0.25f * FUSE_GIN.qs) : 0.f;
    const bool q16Pre = !k8 && FUSE_GIN.qs > 0.f && fl90::q16PreWant(n, 4, 32, false);
    FUSE_GIN.q16Pre = q16Pre;
    p.q16s = q16Pre ? FUSE_GIN.qs : 0.f;
    FUSE_GIN.vScale = fl90::pvHaccVScale(n, 4, 32, k8, q8);
    p.vs = FUSE_GIN.vScale;
    static const bool prePairOn = true;
    p.prePair = prePairOn;
    p.xProp = goutL2Prop((goutL2Mask() & 1) ? 1 : 0);
    p.pOutProp = goutL2Prop(0);
    p.qkvProp = goutL2Prop((goutL2Mask() & 8) ? 2 : 0);
    p.pOutFrac = goutPairOutFrac();
    static const int pf = 1;
    p.pf = pf;
  };

  if (useEdge) {
    if (go.gatherE8) { fprintf(stderr, "runGateGin<edge>: unconsumed gatherE8\n"); lfExit(1); }
    ParamsGGE p{};
    const int bodyTilesRow = n / 64, bodyTiles = n * bodyTilesRow, edgeTiles = (n + er - 1) / er;
    fillBase(p, bodyTilesRow, bodyTiles + edgeTiles);
    p.bodyTiles = edgeTiles;   // edge tiles run first (t < edgeTiles) so they never sit in the tail wave
    p.er = er;
    p.mxEdge = tc5a::map3(CU_TENSOR_MAP_DATA_TYPE_FLOAT16, gathered,
                          { (uint64_t)C, (uint64_t)n, (uint64_t)n }, { (uint64_t)C * 2, (uint64_t)n * C * 2 },
                          { 64, (uint32_t)ew, (uint32_t)er }, CU_TENSOR_MAP_SWIZZLE_128B);
    p.mpEdge = tc5a::map3(CU_TENSOR_MAP_DATA_TYPE_BFLOAT16, pair,
                          { (uint64_t)C, (uint64_t)n, (uint64_t)n }, { (uint64_t)C * 2, (uint64_t)n * C * 2 },
                          { 64, (uint32_t)ew, (uint32_t)er }, CU_TENSOR_MAP_SWIZZLE_128B);
    p.moEdge = tc5a::map3(CU_TENSOR_MAP_DATA_TYPE_FLOAT16, FUSE_GIN.out,
                          { (uint64_t)gin90::NQ, (uint64_t)n, (uint64_t)n },
                          { (uint64_t)gin90::NQ * 2, (uint64_t)n * gin90::NQ * 2 },
                          { 64, 1, (uint32_t)ew }, CU_TENSOR_MAP_SWIZZLE_128B);
    if (k8) {
      p.mo8Edge = tc5a::map3(CU_TENSOR_MAP_DATA_TYPE_UINT8, FUSE_GIN.out,
                             { (uint64_t)gin90::NQ * 2, (uint64_t)n, (uint64_t)n },
                             { (uint64_t)gin90::NQ * 2, (uint64_t)n * gin90::NQ * 2 },
                             { 128, 1, (uint32_t)ew }, CU_TENSOR_MAP_SWIZZLE_128B);
    }
    const unsigned grid = (unsigned)std::min((p.tiles + LayGG::RW - 1) / LayGG::RW, sms);
    static const bool ggDyn522 = true;
    const bool useDyn = ggDyn522 && ggFold && (n >= 384) && (n <= 640) && (p.tiles >= 6 * sms);
    if (useDyn) {
      static LF_TLS uint32_t* ctrRing = nullptr;
      static LF_TLS uint32_t ctrIdx = 0;
      static LF_TLS bool hooked = false;
      if (!hooked) { FORGET_HOOKS.push_back([] { if (ctrRing) { CK(cudaFreeAsync(ctrRing, STREAM)); ctrRing = nullptr; } ctrIdx = 0; }); hooked = true; }
      if (!ctrRing) { CK(keptMalloc(&ctrRing, 64 * sizeof(uint32_t))); CK(cudaMemset(ctrRing, 0, 64 * sizeof(uint32_t))); }
      p.dynCtr = ctrRing + (ctrIdx++ & 63u);
    }
#if defined(LF_AF3_MAIN_TU) || defined(LF_PAIR90_TU_SPLIT)
    static const int ggK136Env = -1;
    const bool ggK136 = lfmath::allowApprox() && ggFold && (ggK136Env >= 0 ? (ggK136Env != 0) : true);
#if LF_RF3_FUSE
    if (biased) tu_launchGoutGinBias(true, k8, q8, ggSm, ggFold, useDyn, ggHacc, ggK136, goE8, false, false, nullptr, &p, grid, STREAM, n <= gout90::outPdlMaxN() && ((trunkPdlMask() & 16) != 0) && pdlUse(), false, go.qb ? go.qb + 384 : nullptr, ob);
    else
#endif
    tu_launchGoutGin(true, k8, q8, ggSm, ggFold, useDyn, ggHacc, ggK136, goE8, false, false, nullptr, &p, grid, STREAM, n <= gout90::outPdlMaxN() && ((trunkPdlMask() & 16) != 0) && pdlUse());
#else
    if (k8 && q8) {
      if (useDyn && ggHacc) {
        static LF_TLS bool attr = false;
        if (!attr) { smemAttrNamed((goutgGin90K<true, true, ParamsGGE, true, true, true, true>), (size_t)LayGG::AF_O, "gout90::goutgGin90K<1,1,E,S,F,D,H>"); attr = true; }
        trunkPdlLaunch<4>(goutgGin90K<true, true, ParamsGGE, true, true, true, true>, dim3(grid), dim3(LayGG::NTHR), (size_t)LayGG::AF_O, p);
      } else if (useDyn) {
        static LF_TLS bool attr = false;
        if (!attr) { smemAttrNamed((goutgGin90K<true, true, ParamsGGE, true, true, true>), (size_t)LayGG::AF_O, "gout90::goutgGin90K<1,1,E,S,F,D>"); attr = true; }
        trunkPdlLaunch<4>(goutgGin90K<true, true, ParamsGGE, true, true, true>, dim3(grid), dim3(LayGG::NTHR), (size_t)LayGG::AF_O, p);
      } else if (ggFold && ggHacc) {
        static LF_TLS bool attr = false;
        if (!attr) { smemAttrNamed((goutgGin90K<true, true, ParamsGGE, true, true, false, true>), (size_t)LayGG::AF_O, "gout90::goutgGin90K<1,1,E,S,F,H>"); attr = true; }
        trunkPdlLaunch<4>(goutgGin90K<true, true, ParamsGGE, true, true, false, true>, dim3(grid), dim3(LayGG::NTHR), (size_t)LayGG::AF_O, p);
      } else if (ggFold) {
        static LF_TLS bool attr = false;
        if (!attr) { smemAttrNamed((goutgGin90K<true, true, ParamsGGE, true, true>), (size_t)LayGG::AF_O, "gout90::goutgGin90K<1,1,E,S,F>"); attr = true; }
        trunkPdlLaunch<4>(goutgGin90K<true, true, ParamsGGE, true, true>, dim3(grid), dim3(LayGG::NTHR), (size_t)LayGG::AF_O, p);
      } else if (ggSm) {
        static LF_TLS bool attr = false;
        if (!attr) { smemAttrNamed((goutgGin90K<true, true, ParamsGGE, true>), (size_t)LayGG::SMEM, "gout90::goutgGin90K<1,1,E,S>"); attr = true; }
        trunkPdlLaunch<4>(goutgGin90K<true, true, ParamsGGE, true>, dim3(grid), dim3(LayGG::NTHR), (size_t)LayGG::SMEM, p);
      } else {
        static LF_TLS bool attr = false;
        if (!attr) { smemAttrNamed((goutgGin90K<true, true, ParamsGGE, false>), (size_t)LayGG::AF_O, "gout90::goutgGin90K<1,1,E>"); attr = true; }
        trunkPdlLaunch<4>(goutgGin90K<true, true, ParamsGGE, false>, dim3(grid), dim3(LayGG::NTHR), (size_t)LayGG::AF_O, p);
      }
    } else if (k8) {
      static LF_TLS bool attr = false;
      if (!attr) { smemAttrNamed((goutgGin90K<true, false, ParamsGGE, false>), (size_t)LayGG::AF_O, "gout90::goutgGin90K<1,0,E>"); attr = true; }
      trunkPdlLaunch<4>(goutgGin90K<true, false, ParamsGGE, false>, dim3(grid), dim3(LayGG::NTHR), (size_t)LayGG::AF_O, p);
    } else {
      if (useDyn && ggHacc) {
        static LF_TLS bool attr = false;
        if (!attr) { smemAttrNamed((goutgGin90K<false, false, ParamsGGE, true, true, true, true>), (size_t)LayGG::AF_O, "gout90::goutgGin90K<0,0,E,S,F,D,H>"); attr = true; }
        trunkPdlLaunch<4>(goutgGin90K<false, false, ParamsGGE, true, true, true, true>, dim3(grid), dim3(LayGG::NTHR), (size_t)LayGG::AF_O, p);
      } else if (useDyn) {
        static LF_TLS bool attr = false;
        if (!attr) { smemAttrNamed((goutgGin90K<false, false, ParamsGGE, true, true, true>), (size_t)LayGG::AF_O, "gout90::goutgGin90K<0,0,E,S,F,D>"); attr = true; }
        trunkPdlLaunch<4>(goutgGin90K<false, false, ParamsGGE, true, true, true>, dim3(grid), dim3(LayGG::NTHR), (size_t)LayGG::AF_O, p);
      } else if (ggFold && ggHacc) {
        static LF_TLS bool attr = false;
        if (!attr) { smemAttrNamed((goutgGin90K<false, false, ParamsGGE, true, true, false, true>), (size_t)LayGG::AF_O, "gout90::goutgGin90K<0,0,E,S,F,H>"); attr = true; }
        trunkPdlLaunch<4>(goutgGin90K<false, false, ParamsGGE, true, true, false, true>, dim3(grid), dim3(LayGG::NTHR), (size_t)LayGG::AF_O, p);
      } else if (ggFold) {
        static LF_TLS bool attr = false;
        if (!attr) { smemAttrNamed((goutgGin90K<false, false, ParamsGGE, true, true>), (size_t)LayGG::AF_O, "gout90::goutgGin90K<0,0,E,S,F>"); attr = true; }
        trunkPdlLaunch<4>(goutgGin90K<false, false, ParamsGGE, true, true>, dim3(grid), dim3(LayGG::NTHR), (size_t)LayGG::AF_O, p);
      } else if (ggSm) {
        static LF_TLS bool attr = false;
        if (!attr) { smemAttrNamed((goutgGin90K<false, false, ParamsGGE, true>), (size_t)LayGG::SMEM, "gout90::goutgGin90K<0,0,E,S>"); attr = true; }
        trunkPdlLaunch<4>(goutgGin90K<false, false, ParamsGGE, true>, dim3(grid), dim3(LayGG::NTHR), (size_t)LayGG::SMEM, p);
      } else {
        static LF_TLS bool attr = false;
        if (!attr) { smemAttrNamed((goutgGin90K<false, false, ParamsGGE, false>), (size_t)LayGG::AF_O, "gout90::goutgGin90K<0,0,E>"); attr = true; }
        trunkPdlLaunch<4>(goutgGin90K<false, false, ParamsGGE, false>, dim3(grid), dim3(LayGG::NTHR), (size_t)LayGG::AF_O, p);
      }
    }
#endif
    FUSE_GIN.k8 = k8; FUSE_GIN.q8 = q8; FUSE_GIN.done = true;
    return true;
  }

  ParamsGG p{};
  const int tilesRow = (n + 63) / 64;
  fillBase(p, tilesRow, n * tilesRow);
  if (wantColV8t) {
    const int T = (n + 63) / 64;
    const bool pack = (pv8 >= 6);
    const int rg4 = (n + 3) >> 2;
    const size_t qBytes = ((size_t)n * n * 128u + 1023u) & ~1023u;
    uint8_t* buf = pack ? (reinterpret_cast<uint8_t*>(FUSE_GIN.out) + qBytes) : fl90::v8tScratch((size_t)n * T * 8192u);
    if (buf) {
      if (go.gatherE8) {
        p.mx = tc5a::map3(CU_TENSOR_MAP_DATA_TYPE_UINT8, gathered, { (uint64_t)C, (uint64_t)n, (uint64_t)n },
                          { (uint64_t)C, (uint64_t)n * C }, { 128, 1, 64 }, CU_TENSOR_MAP_SWIZZLE_128B);
      } else {
        p.mx = tc5a::map3(CU_TENSOR_MAP_DATA_TYPE_FLOAT16, gathered, { (uint64_t)C, (uint64_t)n, (uint64_t)n },
                          { (uint64_t)C * 2, (uint64_t)n * C * 2 }, { 64, 1, 64 }, CU_TENSOR_MAP_SWIZZLE_128B);
      }
      p.mp = tc5a::map3(CU_TENSOR_MAP_DATA_TYPE_BFLOAT16, pair, { (uint64_t)C, (uint64_t)n, (uint64_t)n },
                        { (uint64_t)C * 2, (uint64_t)n * C * 2 }, { 64, 1, 64 }, CU_TENSOR_MAP_SWIZZLE_128B);
      p.mo = tc5a::map3(CU_TENSOR_MAP_DATA_TYPE_FLOAT16, FUSE_GIN.out, { (uint64_t)gin90::NQ, (uint64_t)n, (uint64_t)n },
                        { (uint64_t)gin90::NQ * 2, (uint64_t)n * gin90::NQ * 2 }, { 64, 64, 1 }, CU_TENSOR_MAP_SWIZZLE_128B);
      if (pack) {
        if (fl90::qPackedOn(n)) {
          p.mo8 = tc5a::map4(CU_TENSOR_MAP_DATA_TYPE_UINT8, FUSE_GIN.out, { 32, (uint64_t)n, (uint64_t)n, 4 },
                             { 32, (uint64_t)n * 32, (uint64_t)n * n * 32 }, { 32, 64, 1, 4 }, CU_TENSOR_MAP_SWIZZLE_32B);
          p.qPk = true; fl90::Q_PACKED = true;
        } else {
          p.mo8 = tc5a::map3(CU_TENSOR_MAP_DATA_TYPE_UINT8, FUSE_GIN.out, { 128, (uint64_t)n, (uint64_t)n },
                             { 128, (uint64_t)n * 128 }, { 128, 64, 1 }, CU_TENSOR_MAP_SWIZZLE_128B);
        }
        p.mv8t = tc5a::map3(CU_TENSOR_MAP_DATA_TYPE_UINT32, buf + 8192, { 512, 4, (uint64_t)rg4 * T * 4 },
                            { 2048, 16384 }, { 128, 4, 1 }, CU_TENSOR_MAP_SWIZZLE_NONE);
        p.kvPack = buf; p.kvT = T;
      } else {
        p.mo8 = tc5a::map3(CU_TENSOR_MAP_DATA_TYPE_UINT8, FUSE_GIN.out, { (uint64_t)gin90::NQ * 2, (uint64_t)n, (uint64_t)n },
                           { (uint64_t)gin90::NQ * 2, (uint64_t)n * gin90::NQ * 2 }, { 128, 64, 1 }, CU_TENSOR_MAP_SWIZZLE_128B);
        p.mv8t = tc5a::map3(CU_TENSOR_MAP_DATA_TYPE_UINT8, buf, { 64, (uint64_t)T * 128, (uint64_t)n },
                            { 64, (uint64_t)T * 8192 }, { 64, 128, 1 }, CU_TENSOR_MAP_SWIZZLE_64B);
      }
      const __half2 sc = __float2half2_rn(0.0625f / p.vs);
      p.v8sc = *reinterpret_cast<const uint32_t*>(&sc);
      static const bool biasTOn = true;
      if (biasTOn && pack && !p.swap) { fl90::BIAS_T = true; }
      else { p.swap = !p.swap; }
      p.tt = true;
      p.v8t = true;
      p.v8tOnly = (pv8 >= 5);
      fl90::V8T_BUF = buf; fl90::V8T_L = n; fl90::V8T_T = T; fl90::V8T_PACK = pack;
      fl90::V_SHIFT = pack ? vShift8 : 0.f;
    }
  } else if (wantColKv816Pack) {
    const int T = (n + 63) / 64;
    const size_t qBytes = ((size_t)n * n * 128u + 1023u) & ~1023u;
    uint8_t* buf = reinterpret_cast<uint8_t*>(FUSE_GIN.out) + qBytes;
    p.mx = tc5a::map3(CU_TENSOR_MAP_DATA_TYPE_FLOAT16, gathered, { (uint64_t)C, (uint64_t)n, (uint64_t)n },
                      { (uint64_t)C * 2, (uint64_t)n * C * 2 }, { 64, 1, 64 }, CU_TENSOR_MAP_SWIZZLE_128B);
    p.mp = tc5a::map3(CU_TENSOR_MAP_DATA_TYPE_BFLOAT16, pair, { (uint64_t)C, (uint64_t)n, (uint64_t)n },
                      { (uint64_t)C * 2, (uint64_t)n * C * 2 }, { 64, 1, 64 }, CU_TENSOR_MAP_SWIZZLE_128B);
    if (fl90::qPackedOn(n)) {
      p.mo8 = tc5a::map4(CU_TENSOR_MAP_DATA_TYPE_UINT8, FUSE_GIN.out, { 32, (uint64_t)n, (uint64_t)n, 4 },
                         { 32, (uint64_t)n * 32, (uint64_t)n * n * 32 }, { 32, 64, 1, 4 }, CU_TENSOR_MAP_SWIZZLE_32B);
      p.qPk = true; fl90::Q_PACKED = true;
    } else {
      p.mo8 = tc5a::map3(CU_TENSOR_MAP_DATA_TYPE_UINT8, FUSE_GIN.out, { 128, (uint64_t)n, (uint64_t)n },
                         { 128, (uint64_t)n * 128 }, { 128, 64, 1 }, CU_TENSOR_MAP_SWIZZLE_128B);
    }
    p.kvPack = buf; p.kvT = T;
    static const bool biasTOn8 = true;
    if (biasTOn8 && !lfmath::allowApprox() && !p.swap) { fl90::BIAS_T = true; }
    else { p.swap = !p.swap; }
    p.tt = true;
    fl90::KV16_BUF = buf; fl90::KV16_L = n; fl90::KV16_T = T; fl90::V_SHIFT = vShift16;
  } else if (wantColKv16Pack) {
    const int T = (n + 63) / 64;
    const size_t qBytes = ((size_t)n * n * 256u + 1023u) & ~1023u;
    uint8_t* buf = reinterpret_cast<uint8_t*>(FUSE_GIN.out) + qBytes;
    p.mx = tc5a::map3(CU_TENSOR_MAP_DATA_TYPE_FLOAT16, gathered, { (uint64_t)C, (uint64_t)n, (uint64_t)n },
                      { (uint64_t)C * 2, (uint64_t)n * C * 2 }, { 64, 1, 64 }, CU_TENSOR_MAP_SWIZZLE_128B);
    p.mp = tc5a::map3(CU_TENSOR_MAP_DATA_TYPE_BFLOAT16, pair, { (uint64_t)C, (uint64_t)n, (uint64_t)n },
                      { (uint64_t)C * 2, (uint64_t)n * C * 2 }, { 64, 1, 64 }, CU_TENSOR_MAP_SWIZZLE_128B);
    if (LF_O16_BYTES && go.gatherE8)
      p.mx = tc5a::map3(CU_TENSOR_MAP_DATA_TYPE_UINT8, gathered, { (uint64_t)C, (uint64_t)n, (uint64_t)n },
                        { (uint64_t)C, (uint64_t)n * C }, { 128, 1, 64 }, CU_TENSOR_MAP_SWIZZLE_128B);
    if (LF_Q16_BYTES && p.q16s != 0.f && lfmath::allowApprox()) {
      p.mo8 = tc5a::map4(CU_TENSOR_MAP_DATA_TYPE_UINT8, FUSE_GIN.out, { 32, (uint64_t)n, (uint64_t)n, 4 },
                         { 32, (uint64_t)n * 32, (uint64_t)n * n * 32 }, { 32, 64, 1, 4 }, CU_TENSOR_MAP_SWIZZLE_32B);
      p.q16b = true; fl90::Q_BYTES = true;
    } else if (fl90::q16PackedOn(n)) {
      p.mo = tc5a::map4(CU_TENSOR_MAP_DATA_TYPE_FLOAT16, FUSE_GIN.out, { 32, (uint64_t)n, (uint64_t)n, 4 },
                        { 64, (uint64_t)n * 64, (uint64_t)n * n * 64 }, { 32, 64, 1, 4 }, CU_TENSOR_MAP_SWIZZLE_64B);
      p.qPk = true; fl90::Q_PACKED = true;
    } else {
      p.mo = tc5a::map3(CU_TENSOR_MAP_DATA_TYPE_FLOAT16, FUSE_GIN.out, { 128, (uint64_t)n, (uint64_t)n },
                        { 256, (uint64_t)n * 256 }, { 64, 64, 1 }, CU_TENSOR_MAP_SWIZZLE_128B);
    }
    p.kvPack = buf; p.kvT = T;
    static const bool biasTOn16 = true &&
                                  true &&
                                  true;
    if (biasTOn16 && !p.swap) { fl90::BIAS_T = true; }
    else { p.swap = !p.swap; }
    p.tt = true;
    fl90::KV16_BUF = buf; fl90::KV16_L = n; fl90::KV16_T = T; fl90::V_SHIFT = vShift16;
  }
#if defined(LF_AF3_MAIN_TU) || defined(LF_PAIR90_TU_SPLIT)
  static const int ggK136Env2 = -1;
  const bool ggK136_2 = lfmath::allowApprox() && ggFold && (ggK136Env2 >= 0 ? (ggK136Env2 != 0) : true);
  static const int gg3wgEnv = 0;
  const bool gg3wg = goE8 && !qkvE8 && ggHacc && (gg3wgEnv > 0);
  const unsigned grid = (unsigned)std::min((p.tiles + (gg3wg ? 3 : LayGG::RW) - 1) / (gg3wg ? 3 : LayGG::RW), sms);
  if (go.gatherE8 && !(k8 && q8 && goE8 && ggFold && ggHacc && qkvE8 && p.kvPack != nullptr) &&
      !(LF_O16_BYTES && !k8 && !q8 && wantColKv16Pack && ggFold && ggHacc && ggK136_2 && !biased && p.kvPack != nullptr)) {
    fprintf(stderr, "runGateGin: unconsumed gatherE8 (k8=%d q8=%d goE8=%d fold=%d hacc=%d qkvE8=%d pk=%d)\n",
            (int)k8, (int)q8, (int)goE8, (int)ggFold, (int)ggHacc, (int)qkvE8, (int)(p.kvPack != nullptr));
    lfExit(1);
  }
#if LF_RF3_FUSE
  if (biased) tu_launchGoutGinBias(false, k8, q8, ggSm, ggFold, false, ggHacc, ggK136_2, goE8, gg3wg, qkvE8, &p, nullptr, grid, STREAM, n <= gout90::outPdlMaxN() && ((trunkPdlMask() & 16) != 0) && pdlUse(), go.gatherE8, go.qb ? go.qb + 384 : nullptr, ob);
  else
#endif
  tu_launchGoutGin(false, k8, q8, ggSm, ggFold, false, ggHacc, ggK136_2, goE8, gg3wg, qkvE8, &p, nullptr, grid, STREAM, n <= gout90::outPdlMaxN() && ((trunkPdlMask() & 16) != 0) && pdlUse(), go.gatherE8);
#else
  const unsigned grid = (unsigned)std::min((p.tiles + LayGG::RW - 1) / LayGG::RW, sms);
  if (k8 && q8) {
    static const int ggHaccEnv2 = haccAllowed() ? 1 : 0;
    const bool ggHacc2 = (ggHaccEnv2 >= 2) || (ggHaccEnv2 == 1 && n >= 256);
    if (ggFold && ggHacc2) {
      static LF_TLS bool attr = false;
      if (!attr) { smemAttrNamed((goutgGin90K<true, true, ParamsGG, true, true, false, true>), (size_t)LayGG::SMEM, "gout90::goutgGin90K<1,1,S,F,H>"); attr = true; }
      trunkPdlLaunch<4>(goutgGin90K<true, true, ParamsGG, true, true, false, true>, dim3(grid), dim3(LayGG::NTHR), (size_t)LayGG::SMEM, p);
    } else if (ggFold) {
      static LF_TLS bool attr = false;
      if (!attr) { smemAttrNamed((goutgGin90K<true, true, ParamsGG, true, true>), (size_t)LayGG::SMEM, "gout90::goutgGin90K<1,1,S,F>"); attr = true; }
      trunkPdlLaunch<4>(goutgGin90K<true, true, ParamsGG, true, true>, dim3(grid), dim3(LayGG::NTHR), (size_t)LayGG::SMEM, p);
    } else if (ggSm) {
      static LF_TLS bool attr = false;
      if (!attr) { smemAttrNamed((goutgGin90K<true, true, ParamsGG, true>), (size_t)LayGG::SMEM, "gout90::goutgGin90K<1,1,S>"); attr = true; }
      trunkPdlLaunch<4>(goutgGin90K<true, true, ParamsGG, true>, dim3(grid), dim3(LayGG::NTHR), (size_t)LayGG::SMEM, p);
    } else {
      static LF_TLS bool attr = false;
      if (!attr) { smemAttrNamed((goutgGin90K<true, true, ParamsGG, false>), (size_t)LayGG::SMEM, "gout90::goutgGin90K<1,1>"); attr = true; }
      trunkPdlLaunch<4>(goutgGin90K<true, true, ParamsGG, false>, dim3(grid), dim3(LayGG::NTHR), (size_t)LayGG::SMEM, p);
    }
  } else if (k8) {
    static LF_TLS bool attr = false;
    if (!attr) { smemAttrNamed((goutgGin90K<true, false, ParamsGG, false>), (size_t)LayGG::SMEM, "gout90::goutgGin90K<1,0>"); attr = true; }
    trunkPdlLaunch<4>(goutgGin90K<true, false, ParamsGG, false>, dim3(grid), dim3(LayGG::NTHR), (size_t)LayGG::SMEM, p);
  } else {
    static const int ggHaccEnv2 = haccAllowed() ? 1 : 0;
    const bool ggHacc2 = (ggHaccEnv2 >= 2) || (ggHaccEnv2 == 1 && n >= 256);
    if (ggFold && ggHacc2) {
      static LF_TLS bool attr = false;
      if (!attr) { smemAttrNamed((goutgGin90K<false, false, ParamsGG, true, true, false, true>), (size_t)LayGG::SMEM, "gout90::goutgGin90K<0,0,S,F,H>"); attr = true; }
      trunkPdlLaunch<4>(goutgGin90K<false, false, ParamsGG, true, true, false, true>, dim3(grid), dim3(LayGG::NTHR), (size_t)LayGG::SMEM, p);
    } else if (ggFold) {
      static LF_TLS bool attr = false;
      if (!attr) { smemAttrNamed((goutgGin90K<false, false, ParamsGG, true, true>), (size_t)LayGG::SMEM, "gout90::goutgGin90K<0,0,S,F>"); attr = true; }
      trunkPdlLaunch<4>(goutgGin90K<false, false, ParamsGG, true, true>, dim3(grid), dim3(LayGG::NTHR), (size_t)LayGG::SMEM, p);
    } else if (ggSm) {
      static LF_TLS bool attr = false;
      if (!attr) { smemAttrNamed((goutgGin90K<false, false, ParamsGG, true>), (size_t)LayGG::SMEM, "gout90::goutgGin90K<0,0,S>"); attr = true; }
      trunkPdlLaunch<4>(goutgGin90K<false, false, ParamsGG, true>, dim3(grid), dim3(LayGG::NTHR), (size_t)LayGG::SMEM, p);
    } else {
      static LF_TLS bool attr = false;
      if (!attr) { smemAttrNamed((goutgGin90K<false, false, ParamsGG, false>), (size_t)LayGG::SMEM, "gout90::goutgGin90K<0,0>"); attr = true; }
      trunkPdlLaunch<4>(goutgGin90K<false, false, ParamsGG, false>, dim3(grid), dim3(LayGG::NTHR), (size_t)LayGG::SMEM, p);
    }
  }
#endif
  FUSE_GIN.k8 = k8; FUSE_GIN.q8 = q8; FUSE_GIN.done = true;
  return true;
}
#endif
