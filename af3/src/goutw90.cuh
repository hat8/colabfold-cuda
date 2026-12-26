// goutw90.cuh - the grid-attention output projection, width-generic.
//
// gout90.cuh fixes C at 128 (a namespace constant), so Protenix-2 (pair 256), Mol-1 (320/448) and
// OpenDDE (512) never reach it: under --fp8 their output projection is a cuBLAS e4m3 GEMM instead,
// and the fusions that hang off gout90 - the transition, the column-direction projection - are out
// of reach with it. This is the same kernel with C and Wd as parameters.
//
// Why the weight stays resident here rather than streaming, which was the first plan: gout90K loads
// its weight ONCE per CTA and reuses it over every row tile, so a whole launch moves about 4 MB of
// weight. Streaming it per row tile instead costs (rows/ROWS) * C * Wd * 2 - at Protenix-2, n=600,
// C=Wd=256, that is 5,625 tiles x 131 KB = 737 MB a launch, about 94 us against a ~190 us kernel.
// L2 rather than HBM, but not free. At 256 the whole weight still fits beside two warpgroups'
// tiles (231,424 of 232,448 B), so residency is kept and only the warpgroup count gives way,
// 12 warps/SM -> 8. Widths from 320 up cannot hold the weight resident (200-512 KB), but they do NOT
// need ginw90's streamed ring: WRES=false blocks the weight by output column instead, holding only
// the 128 columns the current m64n128 block consumes. 448 (Mol-1) and 512 (OpenDDE) are exact that
// way - 117,784 B - at the cost of RG=1, 4 warps/SM, because RG=2 lands 40 B over the 232,448 budget.
// Those forty bytes are the +1024 alignment reserve below, not the tiles: see the note on SMEM.
//
// At C == Wd == 128 the layout and the MMA chain are gout90K's exactly, which is what
// test_goutw90x.cu checks byte for byte before any wider instantiation is believed.

// Off until FoldBench has passed it: with it, Protenix-2 under --fp8 --approx against the 16-bit default is -0.94 x100 of mean DockQ
// [-3.07, +0.92] over seeds 42 and 43, past the limit of -2. Without it the mode reads -1.10 [-2.82, +0.55] on the same seeds, and the
// two against each other +0.17 [-0.74, +1.05]: the kernel is not what moves it.
// Build with --define=LF_GOUTW90=1 to turn it on; at 0 the call site in pairtrack.cuh keeps its
// cuBLAS GEMM: that is the control arm, so the two benchmark arms come from one tree and differ by
// one predicate. Every number quoted at the gate in pairtrack.cuh is such a pair.
#ifndef LF_GOUTW90
#define LF_GOUTW90 0
#endif
// The top k slab of a padded width is half TMA zero fill, so half its k-steps multiply by zero and
// are skipped. Build with --define=LF_GOUTW_KTAIL=0 to emit the full tile instead: same results,
// more work, which is the control that says what the trim is worth. (KITE's LF_TRI_KTAIL in
// toutw90.cuh is the same switch for TriMul-out.)
#ifndef LF_GOUTW_KTAIL
#define LF_GOUTW_KTAIL 1
#endif

namespace goutw90 {

constexpr int WSLAB = 64 * 128 * 2;        // one weight slab: 64 k x 128 n f16 (gout90's TMA box)
constexpr int XSLAB = 64 * 64 * 2;         // one gathered slab: 64 rows x 64 k f16

// WRES: hold the WHOLE output weight resident (gout90K's design), or only the 128 output columns the
// current block needs. Residency is quadratic - C*Wd*EB - and runs out at C=448, where the weight
// alone is 200,704 B and the floor is 16,144 over budget at minimum staging. Blocking the weight
// makes the term C*128*EB, linear in C, which reaches 448 (Mol-1) and 512 (OpenDDE). The cost is
// re-reading the weight once per (row tile x column block) instead of once per CTA; every CTA reads
// the SAME weight, so that traffic is served by L2, not HBM.
// WBUF: 0 keeps the per-warpgroup blocked layout (WBYTES = RG * WONE, each warpgroup holding its
// own 128-column block); >0 SHARES that many blocks across the whole CTA, so the weight costs WONE
// no matter how many warpgroups read it. Every warpgroup reads the SAME bytes, so the extra reads
// hit L2 rather than HBM - ginw90.cuh:16's idiom. That is what buys occupancy at the widths where
// the resident C x Wd weight is what runs out:
//
//   width   resident        shared          warps/SM
//    256    RG=5            RG=6            20 -> 24
//    320    RG=2 231,960    RG=4 215,600     8 -> 16
//    384    RG=2            RG=4             8 -> 16
//    448    does not fit    RG=3 216,104     0 -> 12
//    512    does not fit    RG=3 216,104     0 -> 12
//
// 320 and 384 pad to the same WDP and CP and are byte-identical layouts.
template <class OT, int C, int WD, int ROWS, int RG, int STG, bool WRES = true, int WBUF = 0>
struct LayW {
  static constexpr int EB    = (int)sizeof(OT);    // 2 for f16/bf16, 1 for e4m3
  static constexpr int KPS   = EB == 1 ? 128 : 64; // k a slab: FP8 wgmma is k32, the 16-bit one k16
  // Mol-1's 448 is 3*128 + 64, so neither the m64n128 output block nor the FP8 k32 slab divides it.
  // Both dimensions are padded to whole blocks and the padding is left to the TMA: a load whose
  // coordinates run past the tensor ZERO-FILLS, so the dead half of the top k slab contributes
  // exactly 0, and a store past the end is DROPPED, so the dead half of the last output block is
  // computed as 0 and discarded. Padding alone is therefore correct; KHALF below only removes the
  // work. (KITE's stepFp8X<SD,NK,N64> in toutw90.cuh:195 trims the same two dimensions for TriMul.)
  static constexpr int WDP   = ((WD + KPS - 1) / KPS) * KPS;  // reduction padded to whole slabs
  static constexpr int CP    = ((C + 127) / 128) * 128;       // output padded to whole m64n128 blocks
  static constexpr int KSL   = WDP / KPS;          // gathered/weight slabs spanning the reduction
  static constexpr int NBLK  = CP / 128;           // output column blocks (the m64n128 chain's width)
  static constexpr int KLIVE = WD - (KSL - 1) * KPS;          // live k in the top slab, 1..KPS
  static constexpr bool KHALF = (LF_GOUTW_KTAIL != 0) && KLIVE * 2 <= KPS;  // top slab: 2 of its 4 k-steps live
  static constexpr int XT    = ROWS * WDP * EB;    // gathered tile
  static constexpr int PT    = ROWS * 128 * 2;     // one column block's pair rows, bf16
  static constexpr int TILE  = XT + PT;
  static constexpr int W_O   = RG * STG * TILE;
  static constexpr int WCOL  = WRES ? CP : 128;       // output columns of weight held at once
  static constexpr int WONE  = WCOL * WDP * EB;       // one warpgroup's weight
  static constexpr bool WSHARE = !WRES && WBUF > 0;
  static constexpr int NWCOPY = WRES ? 1 : (WSHARE ? WBUF : RG);   // copies of the weight block held
  static constexpr int WBYTES = NWCOPY * WONE;
  static constexpr int OB_O  = W_O + WBYTES;
  // C, not CP: the tail column block's dead columns never read this array - the epilogue hands them
  // a zero bias directly, which is the number they read before - so the slots the store would drop
  // need not exist. 256 bytes at 320 and at 448, and those two widths sit inside a kilobyte of the
  // budget at the occupancy above the one they run at.
  static constexpr int BAR_O = OB_O + C * 4;
  // 960, not 1024, for the alignment skew the kernel takes when it re-aligns smem_raw by hand.
  // The declaration asks for 1024-byte alignment and the kernel re-aligns anyway because the
  // request is not a guarantee - but the floor is 64 (PTX 5.4.5), and nvcc 13.0 does emit the
  // request: `.extern .shared .align 1024 .b8 _ZN7goutw908smem_rawE[]`. A base that is a multiple
  // of 64 makes the worst (1024 - (base & 1023)) & 1023 equal 960, never 1024, since a skew of
  // 1024 would need a base one byte short of the boundary. The round-up below is unchanged; only
  // the reserve stops claiming a case that cannot occur. (WARP, issue 5 #8100608227.)
  static constexpr int SMEM  = BAR_O + (RG * STG + 1 + (WRES ? 0 : NWCOPY)) * 8 + 960;
  static constexpr int NTHR  = RG * 128;
  static_assert(SMEM <= 232448, "goutw90 shared memory - this width needs the streamed ring, not residency");
  static_assert(WD % 64 == 0, "goutw90: Wd is a multiple of 64 (the TMA box's k granularity)");
  static_assert(C % 64 == 0, "goutw90: C is a multiple of 64 (the pair store's column granularity)");
  static_assert(ROWS == 64, "goutw90 v1: 64-row tiles, as gout90K");
  static_assert(WBUF <= 1, "goutw90: WBUF > 1 is not wired - one shared block stages under a CTA-wide "
                           "sync, which a second buffer would replace with a producer/consumer phase pair");
  static_assert(!WSHARE || STG == 1, "goutw90: the shared block steps the column loop in lockstep "
                                     "across warpgroups, which assumes one tile stage");
};

// v1 serves 128 (the width that validates it against gout90K) and 256 (Protenix-2).
template <class OT, int C> struct Shape;
template <> struct Shape<half, 128>            { static constexpr int ROWS = 64, RG = 3, STG = 2; };  // 230,968 B, 12 warps/SM (gout90K's own shape)
template <> struct Shape<half, 256>            { static constexpr int ROWS = 64, RG = 2, STG = 1; };  // 231,448 B,  8 warps/SM
template <> struct Shape<__nv_bfloat16, 128>   { static constexpr int ROWS = 64, RG = 3, STG = 2; };
template <> struct Shape<__nv_bfloat16, 256>   { static constexpr int ROWS = 64, RG = 2, STG = 1; };
// e4m3 halves the gathered tile and the weight, so 256 runs at 12 warps/SM where f16 manages 8.
// 320 is NOT here: the m64n128 output block and the FP8 k32 slab both want a multiple of 128, and
// 320 = 2*128 + 64. It needs padding to 384 (231,936 B, 8 warps) plus a 64-wide tail block - real
// work, not an instantiation. 448 and 512 need the streamed ring whatever the operand type.
template <> struct Shape<__nv_fp8_e4m3, 128>   { static constexpr int ROWS = 64, RG = 3, STG = 2; };  // 165,376 B, 12 warps/SM
template <> struct Shape<__nv_fp8_e4m3, 256>   { static constexpr int ROWS = 64, RG = 3, STG = 1; };  // 165,888 B, 12 warps/SM
template <class OT, int C, int WD> using LayFor = LayW<OT, C, WD, Shape<OT, C>::ROWS, Shape<OT, C>::RG, Shape<OT, C>::STG>;
static_assert(LayFor<half, 128, 128>::SMEM <= 232448, "goutw90<f16,128>");
static_assert(LayFor<half, 256, 256>::SMEM <= 232448, "goutw90<f16,256>");
static_assert(LayFor<__nv_fp8_e4m3, 256, 256>::SMEM <= 232448, "goutw90<e4m3,256>");

struct Params {
  CUtensorMap mx;            // gathered f16 [rows][Wd]: dims {Wd, rows, 1}, box {64, 64, 1}, 128B swizzle
  CUtensorMap mp;            // pair bf16 [n][n][C]: box {64, 64, 1} (rows) or {64, 1, 64} (columns)
  CUtensorMap mw;            // Wout K-major f16 [C (n)][Wd (k)]: dims {Wd, C, 1}, box {64, 128, 1}
  const float* ob;
  int n, a0, tilesRow, tiles; bool tr;
  // The FP8 call site hands the projection an e4m3 weight and an e4m3 gathered tile, each with its
  // own power-of-two scale, and the cuBLAS call it replaces folds 1/(gatherScale * weightScale) into
  // the GEMM's alpha. Default 1 so every 16-bit site and every test is unchanged, bit for bit:
  // multiplying an f32 accumulator by 1.0f is exact.
  float alpha = 1.f;
};

// Defined in goutw90_tu.cu, as gout90's tu_launchGout is: the kernel lives in its own translation
// unit so the main one does not pay to compile it. Returns false for a width with no instantiation.
bool tu_launchGoutwE8(const Params& p, int C, int Wd, int sms, cudaStream_t stream);

}  // namespace goutw90

#if defined(LF_GOUTW90_TU)       // (goutw90_tu.cu alone: cf-af3's main unit and the training programs do not compile the kernel)
namespace goutw90 {

// The reduction as a compile-time chain: slab KS contributes four m64n128k16 products at the
// gathered slab's 8,192-byte stride and the weight slab's 16,384. KS == 0 opens the accumulator
// (SD = 0); the rest add to it. At KSL == 2 this emits exactly gout90K's eight calls.
#if LF_GIN90
// OT selects the wgmma operand type: half -> .f32.f16.f16, __nv_bfloat16 -> .f32.bf16.bf16.
// Shape, k and the shared-memory descriptors are identical for both (two-byte elements), so only
// the instruction differs. e4m3 is NOT a member of this family: FP8 wgmma is m64n128k32 and its
// operands are one byte, which changes the slab layout - it needs its own chain.
// One k slab: four k-steps, at BYTE offsets 0/32/64/96 inside the slab's 128-byte swizzled rows
// (mmaSS takes a byte offset and shifts it into the descriptor's 16-byte units). SD0 opens the
// accumulator. HALF emits only the first two steps - k 0..63 of the slab - which is all that is
// live when the width was padded up to this slab, the rest being TMA zero fill whose product is
// exactly 0. Skipping it is bit-exact, not an approximation.
template <class OT, int KS, bool SD0, bool HALF> struct Slab {
  static __device__ __forceinline__ void go(float (&acc)[64], uint32_t alo, uint32_t ahi, uint32_t blo, uint32_t bhi) {
    constexpr int A = KS * XSLAB, B = KS * WSLAB;
    if constexpr (std::is_same_v<OT, __nv_fp8_e4m3>) {
      if constexpr (SD0) gin90e8::mmaSS<A, B, 0>(acc, alo, ahi, blo, bhi);
      else               gin90e8::mmaSS<A, B>(acc, alo, ahi, blo, bhi);
      gin90e8::mmaSS<A + 32, B + 32>(acc, alo, ahi, blo, bhi);
      if constexpr (!HALF) {
        gin90e8::mmaSS<A + 64, B + 64>(acc, alo, ahi, blo, bhi);
        gin90e8::mmaSS<A + 96, B + 96>(acc, alo, ahi, blo, bhi);
      }
    } else if constexpr (std::is_same_v<OT, half>) {
      if constexpr (SD0) gin90::mmaSS<A, B, 0>(acc, alo, ahi, blo, bhi);
      else               gin90::mmaSS<A, B>(acc, alo, ahi, blo, bhi);
      gin90::mmaSS<A + 32, B + 32>(acc, alo, ahi, blo, bhi);
      if constexpr (!HALF) {
        gin90::mmaSS<A + 64, B + 64>(acc, alo, ahi, blo, bhi);
        gin90::mmaSS<A + 96, B + 96>(acc, alo, ahi, blo, bhi);
      }
    } else {
      if constexpr (SD0) gin90bf::mmaSS<A, B, 0>(acc, alo, ahi, blo, bhi);
      else               gin90bf::mmaSS<A, B>(acc, alo, ahi, blo, bhi);
      gin90bf::mmaSS<A + 32, B + 32>(acc, alo, ahi, blo, bhi);
      if constexpr (!HALF) {
        gin90bf::mmaSS<A + 64, B + 64>(acc, alo, ahi, blo, bhi);
        gin90bf::mmaSS<A + 96, B + 96>(acc, alo, ahi, blo, bhi);
      }
    }
  }
};
// KHALF applies to the TOP slab only; every slab below it is whole. At KHALF == false the emission
// order is gout90K's own, call for call, which is what test_goutw90.cu checks byte for byte.
template <class OT, int KS, bool KHALF = false> struct Chain {
  static __device__ __forceinline__ void go(float (&acc)[64], uint32_t alo, uint32_t ahi, uint32_t blo, uint32_t bhi) {
    Chain<OT, KS - 1, false>::go(acc, alo, ahi, blo, bhi);
    Slab<OT, KS, false, KHALF>::go(acc, alo, ahi, blo, bhi);
  }
};
template <class OT, bool KHALF> struct Chain<OT, 0, KHALF> {
  static __device__ __forceinline__ void go(float (&acc)[64], uint32_t alo, uint32_t ahi, uint32_t blo, uint32_t bhi) {
    Slab<OT, 0, true, KHALF>::go(acc, alo, ahi, blo, bhi);
  }
};
#endif

// v1 is single-buffered on purpose. Byte identity with gout90K does not depend on the staging - only
// on the MMA chain and the order the residual is added - so correctness is settled first and the
// double buffering gout90K carries is put back afterwards, measured.
template <class OT, int C, int WD, int ROWS, int RG, int STG, bool WRES = true, int WBUF = 0>
__global__ void __launch_bounds__(RG * 128, 1) goutw90K(const __grid_constant__ Params p) {
#if LF_GIN90
  using namespace tr90;
  using L = LayW<OT, C, WD, ROWS, RG, STG, WRES, WBUF>;
  extern __shared__ __align__(1024) uint8_t smem_raw[];
  uint8_t* smem = smem_raw + ((1024u - ((uint32_t)__cvta_generic_to_shared(smem_raw) & 1023u)) & 1023u);
  uint8_t* sW = smem + L::W_O;
  float* sOb = reinterpret_cast<float*>(smem + L::OB_O);
  uint64_t* full = reinterpret_cast<uint64_t*>(smem + L::BAR_O);     // one per warpgroup
  uint64_t* wBar = full + RG;                                       // blocked: one per warpgroup
  const int tid = threadIdx.x, wg = tid >> 7, wiw = (tid >> 5) & 3, lane = tid & 31, g = lane >> 2, q = lane & 3;

  // C, not CP. A padded width's last column block used to read bias past the real end, so the array
  // was padded and zeroed to CP; the epilogue now hands those columns their zero directly.
  for (int i = tid; i < C; i += L::NTHR) sOb[i] = p.ob ? p.ob[i] : 0.f;
  if (tid == 0) {
    for (int s = 0; s < RG; ++s) barInit(full + s, 1);
    for (int s = 0; s < (WRES ? 1 : L::NWCOPY); ++s) barInit(wBar + s, 1);
    asm volatile("fence.mbarrier_init.release.cluster;\n" ::: "memory");
    if constexpr (WRES) {
      barExpect(wBar, L::WONE);
      // the whole output weight, once per CTA: NBLK column blocks of KSL k-slabs each
#pragma unroll
      for (int nb = 0; nb < L::NBLK; ++nb)
#pragma unroll
        for (int ks = 0; ks < L::KSL; ++ks)
          tma3(su(sW) + (nb * L::KSL + ks) * WSLAB, &p.mw, wBar, ks * L::KPS, nb * 128);
    }
  }
  __syncthreads();
  if constexpr (WRES) barWait(wBar, 0);

  const int stride = (int)gridDim.x * RG, first = (int)blockIdx.x * RG + wg;
  const int nIter = first < p.tiles ? (p.tiles - first + stride - 1) / stride : 0;
  // Warpgroup 0 has the smallest `first` and so the largest trip count. With the weight block
  // shared, the column loop carries __syncthreads(), so every warpgroup must execute the same
  // number of iterations; one past its own tiles runs DRY - it still arrives at every barrier and
  // simply produces no output. (KITE, issue 5 #8074025365: partial final groups must still
  // contribute their arrivals even when they have no rows.)
  const int first0 = (int)blockIdx.x * RG;
  const int nIterAll = first0 < p.tiles ? (p.tiles - first0 + stride - 1) / stride : 0;
  const int nLoop = L::WSHARE ? nIterAll : nIter;
  const bool issuer = wiw == 0 && lane == 0;
  uint8_t* st = smem + (size_t)wg * L::TILE;        // this warpgroup's tile: gathered then one pair block
  uint8_t* sP = st + L::XT;
  uint8_t* sWg = sW + ((WRES || L::WSHARE) ? 0 : wg * L::WONE);  // shared: one block for the CTA
  uint32_t phase = 0, wphase = 0;

  for (int k = 0; k < nLoop; ++k) {
    const bool live = !L::WSHARE || (first + k * stride) < p.tiles;
    const int t = live ? first + k * stride : 0;
    const int ar = t / p.tilesRow, b0 = (t % p.tilesRow) * ROWS;
    // the gathered rows, KSL slabs of 64 channels
    if (live && issuer) {
      barExpect(full + wg, L::XT);
#pragma unroll
      for (int ks = 0; ks < L::KSL; ++ks)
        tma3(su(st) + ks * XSLAB, &p.mx, full + wg, ks * L::KPS, ar * p.n + b0);
    }
    if (live) { barWait(full + wg, phase & 1); ++phase; barSync(1 + wg); }

#pragma unroll 1
    for (int nb = 0; nb < L::NBLK; ++nb) {
      if constexpr (L::WSHARE) {    // ONE 128-column block for the whole CTA, restaged per column
        __syncthreads();            // every warpgroup has finished reading the previous block
        if (tid == 0) {
          barExpect(wBar, L::WONE);
#pragma unroll
          for (int ks = 0; ks < L::KSL; ++ks)
            tma3(su(sW) + ks * WSLAB, &p.mw, wBar, ks * L::KPS, nb * 128);
        }
        barWait(wBar, wphase & 1); ++wphase;
        __syncthreads();
        if (!live) continue;        // AFTER both barriers: a dry warpgroup still arrives at each
      } else if constexpr (!WRES) { // this block's 128 output columns of weight, from L2
        if (issuer) {
          barExpect(wBar + wg, L::WONE);
#pragma unroll
          for (int ks = 0; ks < L::KSL; ++ks)
            tma3(su(sWg) + ks * WSLAB, &p.mw, wBar + wg, ks * L::KPS, nb * 128);
        }
        barWait(wBar + wg, wphase & 1); ++wphase;
        barSync(1 + wg);
      }
      // this column block's pair rows, for the residual and the store
      if (issuer) {
        barExpect(full + wg, L::PT);
#pragma unroll
        for (int sl = 0; sl < 2; ++sl)
          asm volatile("cp.async.bulk.tensor.3d.shared::cluster.global.mbarrier::complete_tx::bytes [%0], [%1, {%3, %4, %5}], [%2];\n"
                       :: "r"(su(sP) + sl * 8192), "l"(&p.mp), "r"(su(full + wg)),
                          "r"(nb * 128 + 64 * sl), "r"(p.tr ? p.a0 + ar : b0), "r"(p.tr ? b0 : p.a0 + ar) : "memory");
      }
      barWait(full + wg, phase & 1); ++phase;
      barSync(1 + wg);

      float acc[64];
      wgFence();
      {
        const uint64_t dx = desc(su(st)), dw = desc(su(sWg) + (WRES ? nb * L::KSL * WSLAB : 0));
        const uint32_t alo = (uint32_t)dx, ahi = (uint32_t)(dx >> 32), blo = (uint32_t)dw, bhi = (uint32_t)(dw >> 32);
        // k = 0..Wd-1 as KSL slabs of 64, four m64n128k16 chains each.
        // At KSL == 2 this is gout90K's eight calls, in its order.
        Chain<OT, L::KSL - 1, L::KHALF>::go(acc, alo, ahi, blo, bhi);
      }
      wgCommit();
      wgWait0();
      fenceF(acc);

      const uint32_t rl = 16 * wiw + g;
      const float* ob = sOb + nb * 128;
      const float al = p.alpha;
      // A padded width's tail block is half dead: its columns 64..127 are past C, computed from TMA
      // zero fill and dropped by the store. They used to read a zeroed slot of sOb; they take the
      // same zero from here. The column a lane reads is 8 * nbb + 2 * q, so nbb < 8 is exactly the
      // live half (max 63) and nbb >= 8 exactly the dead one (min 64): the test is on nbb alone,
      // uniform across the warp.
      const bool otail = (L::CP > C) && nb == L::NBLK - 1;
#pragma unroll
      for (int nbb = 0; nbb < 16; ++nbb) {
        const float2 b = (otail && nbb >= 8) ? make_float2(0.f, 0.f)
                                             : *reinterpret_cast<const float2*>(ob + 8 * nbb + 2 * q);
        uint32_t* r0 = reinterpret_cast<uint32_t*>(sP + (nbb >> 3) * 8192 + swz(rl, (uint32_t)((nbb & 7) * 16)) + 4 * q);
        uint32_t* r1 = r0 + 8 * 128 / 4;
        const uint32_t x0 = *r0, x1 = *r1;
        *r0 = packB(bflo(x0) + (acc[4 * nbb] * al + b.x), bfhi(x0) + (acc[4 * nbb + 1] * al + b.y));
        *r1 = packB(bflo(x1) + (acc[4 * nbb + 2] * al + b.x), bfhi(x1) + (acc[4 * nbb + 3] * al + b.y));
      }
      asm volatile("fence.proxy.async.shared::cta;\n" ::: "memory");
      barSync(1 + wg);
      if (issuer) {
#pragma unroll
        for (int sl = 0; sl < 2; ++sl)
          asm volatile("cp.async.bulk.tensor.3d.global.shared::cta.bulk_group [%0, {%2, %3, %4}], [%1];\n"
                       :: "l"(&p.mp), "r"(su(sP) + sl * 8192), "r"(nb * 128 + 64 * sl),
                          "r"(p.tr ? p.a0 + ar : b0), "r"(p.tr ? b0 : p.a0 + ar) : "memory");
        asm volatile("cp.async.bulk.commit_group;\n" ::: "memory");
        asm volatile("cp.async.bulk.wait_group.read 0;\n" ::: "memory");
      }
      barSync(1 + wg);
    }
  }
  if (issuer) asm volatile("cp.async.bulk.wait_group 0;\n" ::: "memory");
#endif
}

}  // namespace goutw90
#endif
