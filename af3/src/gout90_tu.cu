// Separate translation unit for Hopper C=128 grid-out / goutTrans / goutgGin kernels (gout90.cuh + goutggin90.cuh).
#include "tu_common.cuh"
#include "tr90_ptx.cuh"
#define LF_GIN90 LF_TR90

namespace tr90 {
constexpr int C = 128, I = 512, BM = 128, BH = 64, NHC = I / BH, KS = C / 16;
}

namespace gin90 {
#if LF_GIN90
template <int OFFA, int OFFB, int SD = 1>
__device__ __forceinline__ void mmaSS(float (&d)[64], uint32_t alo, uint32_t ahi, uint32_t blo, uint32_t bhi) {
  if constexpr (SD == 0) {
    asm volatile(
      "{\n.reg .b32 la, lb;\n.reg .b64 da, db;\nadd.u32 la, %64, %68;\nadd.u32 lb, %66, %69;\n"
      "mov.b64 da, {la, %65};\nmov.b64 db, {lb, %67};\n"
      "wgmma.mma_async.sync.aligned.m64n128k16.f32.f16.f16 {%0, %1, %2, %3, %4, %5, %6, %7, %8, %9, %10, %11, %12, %13, %14, %15, %16, %17, %18, %19, %20, %21, %22, %23, %24, %25, %26, %27, %28, %29, %30, %31, %32, %33, %34, %35, %36, %37, %38, %39, %40, %41, %42, %43, %44, %45, %46, %47, %48, %49, %50, %51, %52, %53, %54, %55, %56, %57, %58, %59, %60, %61, %62, %63}, da, db, 0, 1, 1, 0, 0;\n}\n"
      : "=f"(d[0]), "=f"(d[1]), "=f"(d[2]), "=f"(d[3]), "=f"(d[4]), "=f"(d[5]), "=f"(d[6]), "=f"(d[7]), "=f"(d[8]), "=f"(d[9]), "=f"(d[10]), "=f"(d[11]), "=f"(d[12]), "=f"(d[13]), "=f"(d[14]), "=f"(d[15]), "=f"(d[16]), "=f"(d[17]), "=f"(d[18]), "=f"(d[19]), "=f"(d[20]), "=f"(d[21]), "=f"(d[22]), "=f"(d[23]), "=f"(d[24]), "=f"(d[25]), "=f"(d[26]), "=f"(d[27]), "=f"(d[28]), "=f"(d[29]), "=f"(d[30]), "=f"(d[31]), "=f"(d[32]), "=f"(d[33]), "=f"(d[34]), "=f"(d[35]), "=f"(d[36]), "=f"(d[37]), "=f"(d[38]), "=f"(d[39]), "=f"(d[40]), "=f"(d[41]), "=f"(d[42]), "=f"(d[43]), "=f"(d[44]), "=f"(d[45]), "=f"(d[46]), "=f"(d[47]), "=f"(d[48]), "=f"(d[49]), "=f"(d[50]), "=f"(d[51]), "=f"(d[52]), "=f"(d[53]), "=f"(d[54]), "=f"(d[55]), "=f"(d[56]), "=f"(d[57]), "=f"(d[58]), "=f"(d[59]), "=f"(d[60]), "=f"(d[61]), "=f"(d[62]), "=f"(d[63])
      : "r"(alo), "r"(ahi), "r"(blo), "r"(bhi), "n"(OFFA >> 4), "n"(OFFB >> 4));
  } else {
    asm volatile(
      "{\n.reg .b32 la, lb;\n.reg .b64 da, db;\nadd.u32 la, %64, %68;\nadd.u32 lb, %66, %69;\n"
      "mov.b64 da, {la, %65};\nmov.b64 db, {lb, %67};\n"
      "wgmma.mma_async.sync.aligned.m64n128k16.f32.f16.f16 {%0, %1, %2, %3, %4, %5, %6, %7, %8, %9, %10, %11, %12, %13, %14, %15, %16, %17, %18, %19, %20, %21, %22, %23, %24, %25, %26, %27, %28, %29, %30, %31, %32, %33, %34, %35, %36, %37, %38, %39, %40, %41, %42, %43, %44, %45, %46, %47, %48, %49, %50, %51, %52, %53, %54, %55, %56, %57, %58, %59, %60, %61, %62, %63}, da, db, 1, 1, 1, 0, 0;\n}\n"
      : "+f"(d[0]), "+f"(d[1]), "+f"(d[2]), "+f"(d[3]), "+f"(d[4]), "+f"(d[5]), "+f"(d[6]), "+f"(d[7]), "+f"(d[8]), "+f"(d[9]), "+f"(d[10]), "+f"(d[11]), "+f"(d[12]), "+f"(d[13]), "+f"(d[14]), "+f"(d[15]), "+f"(d[16]), "+f"(d[17]), "+f"(d[18]), "+f"(d[19]), "+f"(d[20]), "+f"(d[21]), "+f"(d[22]), "+f"(d[23]), "+f"(d[24]), "+f"(d[25]), "+f"(d[26]), "+f"(d[27]), "+f"(d[28]), "+f"(d[29]), "+f"(d[30]), "+f"(d[31]), "+f"(d[32]), "+f"(d[33]), "+f"(d[34]), "+f"(d[35]), "+f"(d[36]), "+f"(d[37]), "+f"(d[38]), "+f"(d[39]), "+f"(d[40]), "+f"(d[41]), "+f"(d[42]), "+f"(d[43]), "+f"(d[44]), "+f"(d[45]), "+f"(d[46]), "+f"(d[47]), "+f"(d[48]), "+f"(d[49]), "+f"(d[50]), "+f"(d[51]), "+f"(d[52]), "+f"(d[53]), "+f"(d[54]), "+f"(d[55]), "+f"(d[56]), "+f"(d[57]), "+f"(d[58]), "+f"(d[59]), "+f"(d[60]), "+f"(d[61]), "+f"(d[62]), "+f"(d[63])
      : "r"(alo), "r"(ahi), "r"(blo), "r"(bhi), "n"(OFFA >> 4), "n"(OFFB >> 4));
  }
}
#endif
}  // namespace gin90

#define LF_GOUT90_TU 1
#include "gout90.cuh"

namespace gout90 {

void tu_launchGout(const Params& p, int sms, cudaStream_t stream) {
  static LF_TLS bool a = false;
  lf_tu::setSmemOnce(gout90K, a, (size_t)SMEM, "gout90::gout90K");
  gout90K<<<(unsigned)std::min((p.tiles + R - 1) / R, sms), NTHR, SMEM, stream>>>(p);
}

void tu_launchGoutGate(const ParamsG& p, int sms, cudaStream_t stream) {
  using L = LayG<3, 5>;
  static LF_TLS bool a = false;
  lf_tu::setSmemOnce((goutg90K<3, 5>), a, (size_t)L::SMEM, "gout90::goutg90K<3,5>");
  goutg90K<3, 5><<<(unsigned)std::min(p.tiles, sms), L::NTHR, L::SMEM, stream>>>(p);
}

template <class PT>
static void launchGoutTransImpl(bool use3, bool ab3, bool w1h, bool goE8, int kind, const PT& p, int sms, cudaStream_t stream, bool usePdl, bool gatherE8) {
  if (use3) {
#if LF_GOUT3_RELU_E8
    // ReLU (kind 2) reads qb and ob directly from ParamsT, also on the edge.
    if constexpr (!gridbias90::biased<PT>) {
      if (kind == 2) {
        static LF_TLS bool attr = false;
        lf_tu::setSmemOnce(goutTrans3ReluE8K<PT>, attr, (size_t)LayT3::SMEM, "gout90::goutTrans3ReluE8K");
        lf_tu::launchPdl(goutTrans3ReluE8K<PT>, dim3((unsigned)std::min(p.pairs, sms)), dim3(LayT3::NTHR), (size_t)LayT3::SMEM, stream, usePdl, p);
        return;
      }
    }
#endif
    if (ab3) {
      if (goE8) {
        static const int w2ResEnv = 1;
        if (w2ResEnv != 0) {
          if (w1h) {
            if (gatherE8) {
              static LF_TLS bool ahewx = false;
              lf_tu::setSmemOnce((goutTrans3K<PT, true, true, true, true, true>), ahewx, (size_t)LayT3W2::SMEM, "gout90::goutTrans3K<AB,W1H,E8,W2R,XE8>");
              lf_tu::launchPdl((goutTrans3K<PT, true, true, true, true, true>), dim3((unsigned)std::min(p.pairs, sms)), dim3(LayT3W2::NTHR), (size_t)LayT3W2::SMEM, stream, usePdl, p);
              return;
            }
            static LF_TLS bool ahew = false;
            lf_tu::setSmemOnce((goutTrans3K<PT, true, true, true, true>), ahew, (size_t)LayT3W2::SMEM, "gout90::goutTrans3K<AB,W1H,E8,W2R>");
            lf_tu::launchPdl((goutTrans3K<PT, true, true, true, true>), dim3((unsigned)std::min(p.pairs, sms)), dim3(LayT3W2::NTHR), (size_t)LayT3W2::SMEM, stream, usePdl, p);
          } else {
            if (gatherE8) { fprintf(stderr, "goutTrans3K: gatherE8 requires w1h\n"); std::exit(1); }
            static LF_TLS bool aew = false;
            lf_tu::setSmemOnce((goutTrans3K<PT, true, false, true, true>), aew, (size_t)LayT3W2::SMEM, "gout90::goutTrans3K<AB,E8,W2R>");
            lf_tu::launchPdl((goutTrans3K<PT, true, false, true, true>), dim3((unsigned)std::min(p.pairs, sms)), dim3(LayT3W2::NTHR), (size_t)LayT3W2::SMEM, stream, usePdl, p);
          }
        } else if (w1h) {
          if (gatherE8) { fprintf(stderr, "goutTrans3K: gatherE8 requires w2Res\n"); std::exit(1); }
          static LF_TLS bool ahe = false;
          lf_tu::setSmemOnce((goutTrans3K<PT, true, true, true>), ahe, (size_t)LayT3E8::SMEM, "gout90::goutTrans3K<AB,W1H,E8>");
          lf_tu::launchPdl((goutTrans3K<PT, true, true, true>), dim3((unsigned)std::min(p.pairs, sms)), dim3(LayT3E8::NTHR), (size_t)LayT3E8::SMEM, stream, usePdl, p);
        } else {
          if (gatherE8) { fprintf(stderr, "goutTrans3K: gatherE8 requires w2Res && w1h\n"); std::exit(1); }
          static LF_TLS bool ae = false;
          lf_tu::setSmemOnce((goutTrans3K<PT, true, false, true>), ae, (size_t)LayT3E8::SMEM, "gout90::goutTrans3K<AB,E8>");
          lf_tu::launchPdl((goutTrans3K<PT, true, false, true>), dim3((unsigned)std::min(p.pairs, sms)), dim3(LayT3E8::NTHR), (size_t)LayT3E8::SMEM, stream, usePdl, p);
        }
      } else if (w1h) {
        if (gatherE8) { fprintf(stderr, "goutTrans3K: gatherE8 requires goE8\n"); std::exit(1); }
        static LF_TLS bool ah = false;
        lf_tu::setSmemOnce((goutTrans3K<PT, true, true>), ah, (size_t)LayT3::SMEM, "gout90::goutTrans3K<AB,W1H>");
        lf_tu::launchPdl((goutTrans3K<PT, true, true>), dim3((unsigned)std::min(p.pairs, sms)), dim3(LayT3::NTHR), (size_t)LayT3::SMEM, stream, usePdl, p);
      } else {
        if (gatherE8) { fprintf(stderr, "goutTrans3K: gatherE8 requires goE8\n"); std::exit(1); }
        static LF_TLS bool a = false;
        lf_tu::setSmemOnce((goutTrans3K<PT, true>), a, (size_t)LayT3::SMEM, "gout90::goutTrans3K<AB>");
        lf_tu::launchPdl((goutTrans3K<PT, true>), dim3((unsigned)std::min(p.pairs, sms)), dim3(LayT3::NTHR), (size_t)LayT3::SMEM, stream, usePdl, p);
      }
    } else {
      if (goE8 || gatherE8) { fprintf(stderr, "goutTrans3K: goE8/gatherE8 packed without AB\n"); std::exit(1); }
      static LF_TLS bool a = false;
      lf_tu::setSmemOnce((goutTrans3K<PT, false>), a, (size_t)LayT3::SMEM, "gout90::goutTrans3K");
      lf_tu::launchPdl((goutTrans3K<PT, false>), dim3((unsigned)std::min(p.pairs, sms)), dim3(LayT3::NTHR), (size_t)LayT3::SMEM, stream, usePdl, p);
    }
    return;
  }
  if (goE8 || gatherE8) { fprintf(stderr, "goutTrans90K: goE8/gatherE8 packed without use3\n"); std::exit(1); }
  auto go = [&](auto kern, bool& attr) {
    lf_tu::setSmemOnce(kern, attr, (size_t)LayT::SMEM, "gout90::goutTrans90K");
    lf_tu::launchPdl(kern, dim3((unsigned)std::min(p.pairs, sms)), dim3(LayT::NTHR), (size_t)LayT::SMEM, stream, usePdl, p);
  };
  static LF_TLS bool a0 = false, a1 = false, a1h = false, a2 = false, a3 = false, a3fh_pp = false, a4 = false, a5 = false, a6 = false;
  static const int gt3F16Env = -1;
  const bool useGt3F16 = (gt3F16Env > 0) || (gt3F16Env < 0 && (p.three || (sms > 114 ? p.tiles >= 3000 : p.tiles >= 4500)));
  if constexpr (!gridbias90::biased<PT>) {
    if (kind == 3 && p.hacc && useGt3F16) {
      PT p3 = p;
      p3.pairs = (p.tiles + LayT3::NCWG - 1) / LayT3::NCWG;
      p3.narrow = gt3Narrow(p.tiles, sms);
      lf_tu::setSmemOnce((goutTrans3F16K<PT, true, true, false>), a3fh_pp, (size_t)LayT3::SMEM, "gout90::goutTrans3F16K<H,PP>");
      lf_tu::launchPdl((goutTrans3F16K<PT, true, true, false>), dim3((unsigned)std::min(p3.pairs, sms)), dim3(LayT3::NTHR), (size_t)LayT3::SMEM, stream, usePdl, p3);
      return;
    }
  }
  switch (kind) {
    case 0: go(goutTrans90K<false, PT, true,  false, false, false>, a0); break;
    case 1: if (w1h) go(goutTrans90K<false, PT, true, true, false, false, true>, a1h); else go(goutTrans90K<false, PT, true, true, false, false>, a1); break;
    case 2: go(goutTrans90K<true,  PT, false, false, false, false>, a2); break;
    case 3: go(goutTrans90K<false, PT, false, true,  true,  true >, a3); break;
    case 4: go(goutTrans90K<false, PT, false, true,  true,  false>, a4); break;
    case 5: go(goutTrans90K<false, PT, false, true,  false, false>, a5); break;
    default: go(goutTrans90K<false, PT, false, false, false, false>, a6); break;
  }
}

void tu_launchGoutTrans(bool useEdge, bool use3, bool ab3, bool w1h, bool goE8, int kind, const ParamsT* pt, const ParamsTE* pte,
                        int sms, cudaStream_t stream, bool usePdl, bool gatherE8) {
  if (useEdge) launchGoutTransImpl(use3, ab3, w1h, goE8, kind, *pte, sms, stream, usePdl, gatherE8);
  else         launchGoutTransImpl(use3, ab3, w1h, goE8, kind, *pt,  sms, stream, usePdl, gatherE8);
}

#if LF_RF3_FUSE
void tu_launchGoutTransBias(bool useEdge, bool use3, bool ab3, bool w1h, bool goE8, int kind,
                           const ParamsT* pt, const ParamsTE* pte, int sms, cudaStream_t stream, bool usePdl, bool gatherE8) {
  auto launch = [&](const auto& base) {
    using Base = std::decay_t<decltype(base)>;
    gridbias90::Params<Base> p{};
    static_cast<Base&>(p) = base;
    p.gateBias = p.qb ? p.qb + 384 : nullptr; p.outBias = p.ob;
    launchGoutTransImpl(use3, ab3, w1h, goE8, kind, p, sms, stream, usePdl, gatherE8);
  };
  if (useEdge) launch(*pte); else launch(*pt);
}
#endif

template <class PG, class PGE>
static void launchGoutGinImpl(bool useEdge, bool k8, bool q8, bool ggSm, bool ggFold, bool useDyn, bool ggHacc, bool ggK136,
                      bool goE8, bool gg3wg, bool qkvE8, const PG* pg, const PGE* pge, unsigned grid, cudaStream_t stream, bool usePdl, bool gatherE8) {
  auto go = [&](auto kern, bool& attr, size_t sm, const auto& pp) {
    lf_tu::setSmemOnce(kern, attr, sm, "gout90::goutgGin90K");
    lf_tu::launchPdl(kern, dim3(grid), dim3(LayGG::NTHR), sm, stream, usePdl, pp);
  };
  auto go3 = [&](auto kern, bool& attr, size_t sm, const auto& pp) {
    lf_tu::setSmemOnce(kern, attr, sm, "gout90::goutgGin90K<3WG>");
    lf_tu::launchPdl(kern, dim3(grid), dim3(LayGG_<3>::NTHR), sm, stream, usePdl, pp);
  };
  if (useEdge) {
    if (gatherE8) { fprintf(stderr, "tu_launchGoutGin: gatherE8 unsupported on edge\n"); exit(1); }
    const PGE& p = *pge;
    if (k8 && q8) {
      if (goE8 && ggFold && ggHacc) {
        if (useDyn) {
          if (ggK136) { static LF_TLS bool a=false; go(goutgGin90K<true, true, PGE, true, true, true, true, true, false, true>, a, LayGG::K136_SMEM, p); }
          else        { static LF_TLS bool a=false; go(goutgGin90K<true, true, PGE, true, true, true, true, false, false, true>, a, LayGG::AF_O, p); }
        } else {
          if (ggK136) { static LF_TLS bool a=false; go(goutgGin90K<true, true, PGE, true, true, false, true, true, false, true>, a, LayGG::K136_SMEM, p); }
          else        { static LF_TLS bool a=false; go(goutgGin90K<true, true, PGE, true, true, false, true, false, false, true>, a, LayGG::AF_O, p); }
        }
        return;
      }
      if (goE8 || gatherE8) { fprintf(stderr, "tu_launchGoutGin: goE8/gatherE8 requires ggFold && ggHacc\n"); exit(1); }
      if (useDyn && ggHacc) {
        if (ggK136) { static LF_TLS bool a=false; go(goutgGin90K<true, true, PGE, true, true, true, true, true>, a, LayGG::K136_SMEM, p); }
        else        { static LF_TLS bool a=false; go(goutgGin90K<true, true, PGE, true, true, true, true>, a, LayGG::AF_O, p); }
      } else if (useDyn) {
        if (ggK136) { static LF_TLS bool a=false; go(goutgGin90K<true, true, PGE, true, true, true, false, true>, a, LayGG::K136_SMEM, p); }
        else        { static LF_TLS bool a=false; go(goutgGin90K<true, true, PGE, true, true, true, false>, a, LayGG::AF_O, p); }
      } else if (ggFold && ggHacc) {
        if (ggK136) { static LF_TLS bool a=false; go(goutgGin90K<true, true, PGE, true, true, false, true, true>, a, LayGG::K136_SMEM, p); }
        else        { static LF_TLS bool a=false; go(goutgGin90K<true, true, PGE, true, true, false, true>, a, LayGG::AF_O, p); }
      } else if (ggFold) {
        if (ggK136) { static LF_TLS bool a=false; go(goutgGin90K<true, true, PGE, true, true, false, false, true>, a, LayGG::K136_SMEM, p); }
        else        { static LF_TLS bool a=false; go(goutgGin90K<true, true, PGE, true, true, false, false>, a, LayGG::AF_O, p); }
      } else if (ggSm) {
        static LF_TLS bool a=false; go(goutgGin90K<true, true, PGE, true, false, false, false>, a, LayGG::SMEM, p);
      } else {
        static LF_TLS bool a=false; go(goutgGin90K<true, true, PGE, false, false, false, false>, a, LayGG::AF_O, p);
      }
    } else if (k8) {
      static LF_TLS bool a=false; go(goutgGin90K<true, false, PGE, false, false, false, false>, a, LayGG::AF_O, p);
    } else {
      if (goE8 || gatherE8) { fprintf(stderr, "tu_launchGoutGin: goE8/gatherE8 requires ggFold && ggHacc\n"); exit(1); }
      if (useDyn && ggHacc) {
        if (ggK136) { static LF_TLS bool a=false; go(goutgGin90K<false, false, PGE, true, true, true, true, true>, a, LayGG::K136_SMEM, p); }
        else        { static LF_TLS bool a=false; go(goutgGin90K<false, false, PGE, true, true, true, true>, a, LayGG::AF_O, p); }
      } else if (useDyn) {
        if (ggK136) { static LF_TLS bool a=false; go(goutgGin90K<false, false, PGE, true, true, true, false, true>, a, LayGG::K136_SMEM, p); }
        else        { static LF_TLS bool a=false; go(goutgGin90K<false, false, PGE, true, true, true, false>, a, LayGG::AF_O, p); }
      } else if (ggFold && ggHacc) {
        if (ggK136) { static LF_TLS bool a=false; go(goutgGin90K<false, false, PGE, true, true, false, true, true>, a, LayGG::K136_SMEM, p); }
        else        { static LF_TLS bool a=false; go(goutgGin90K<false, false, PGE, true, true, false, true>, a, LayGG::AF_O, p); }
      } else if (ggFold) {
        if (ggK136) { static LF_TLS bool a=false; go(goutgGin90K<false, false, PGE, true, true, false, false, true>, a, LayGG::K136_SMEM, p); }
        else        { static LF_TLS bool a=false; go(goutgGin90K<false, false, PGE, true, true, false, false>, a, LayGG::AF_O, p); }
      } else if (ggSm) {
        static LF_TLS bool a=false; go(goutgGin90K<false, false, PGE, true, false, false, false>, a, LayGG::SMEM, p);
      } else {
        static LF_TLS bool a=false; go(goutgGin90K<false, false, PGE, false, false, false, false>, a, LayGG::AF_O, p);
      }
    }
    return;
  }
  const PG& p = *pg;
  const bool pk = (p.kvPack != nullptr);
#if LF_O16_BYTES
  if constexpr (!gridbias90::biased<PG>) if (gatherE8 && !k8 && !q8) {
    if (!(ggFold && ggHacc && ggK136 && pk && !goE8)) { fprintf(stderr, "tu_launchGoutGin: O stored as bytes wants the packed 16-bit-sum form\n"); exit(1); }
    static LF_TLS bool a = false; go(goutgGin90K<false, false, PG, true, true, false, true, true, true, false, 2, false, true, true>, a, LayGG::K136_SMEM, p);
    return;
  }
#endif
#if LF_RF3_FUSE
  if constexpr (gridbias90::biased<PG>) {
    // Packing does not require HACC. Cover folded and explicit LN without
    // changing any original unbiased specialization.
    if (pk && (!ggFold || !ggHacc)) {
      if (goE8 || gatherE8 || qkvE8) { fprintf(stderr, "biased goutgGin90K: E8 products require folded HACC dispatch\n"); std::exit(1); }
      if (k8 && q8 && ggFold) {
        static LF_TLS bool a = false;
        go(goutgGin90K<true, true, PG, true, true, false, false, false, true>, a, LayGG::SMEM, p);
      } else if (!k8 && ggFold) {
        static LF_TLS bool a = false;
        go(goutgGin90K<false, false, PG, true, true, false, false, false, true>, a, LayGG::SMEM, p);
      } else if (k8 && q8) {
        static LF_TLS bool a = false;
        go(goutgGin90K<true, true, PG, true, false, false, false, false, true>, a, LayGG::SMEM, p);
      } else if (!k8) {
        static LF_TLS bool a = false;
        go(goutgGin90K<false, false, PG, true, false, false, false, false, true>, a, LayGG::SMEM, p);
      } else { fprintf(stderr, "biased goutgGin90K: packed K8 requires Q8\n"); std::exit(1); }
      return;
    }
  }
#endif
  if (k8 && q8) {
    if (goE8 && ggFold && ggHacc) {
      if (qkvE8) {
        // Always use K136 mma136e8 for QKV_E8 (REG:197 vs REG:255, eliminates sWb bias dot on both 8d and 8a)
        if (gatherE8) {
          if (!pk) { fprintf(stderr, "tu_launchGoutGin: gatherE8 requires pk\n"); exit(1); }
          static LF_TLS bool ax=false; go(goutgGin90K<true, true, PG, true, true, false, false, true, true, true, 2, true, false, true>, ax, LayGGE8::SMEM, p);
          return;
        }
        if (pk) { static LF_TLS bool a=false; go(goutgGin90K<true, true, PG, true, true, false, false, true, true, true, 2, true>, a, LayGGE8::SMEM, p); }
        else    { static LF_TLS bool a=false; go(goutgGin90K<true, true, PG, true, true, false, false, true, false, true, 2, true>, a, LayGGE8::SMEM, p); }
        return;
      }
      if (gatherE8) { fprintf(stderr, "tu_launchGoutGin: gatherE8 requires qkvE8\n"); exit(1); }
      if (gg3wg) {
#if LF_GRIDBIAS90_FAST && (!defined(AF3_GG_FAST) || AF3_GG_FAST)
        constexpr size_t sm3 = gridbias90::biased<PG> ? LayGGBias3::SMEM : LayGG_<3>::SMEM;
#endif
        if (ggK136) {
          if (pk) { static LF_TLS bool a=false; go3(goutgGin90K<true, true, PG, true, true, false, true, true, true, true, 3>, a, LayGG_<3>::K136_SMEM, p); }
          else    { static LF_TLS bool a=false; go3(goutgGin90K<true, true, PG, true, true, false, true, true, false, true, 3>, a, LayGG_<3>::K136_SMEM, p); }
        } else {
#if LF_GRIDBIAS90_FAST && (!defined(AF3_GG_FAST) || AF3_GG_FAST)
          if (pk) { static LF_TLS bool a=false; go3(goutgGin90K<true, true, PG, true, true, false, true, false, true, true, 3>, a, sm3, p); }
          else    { static LF_TLS bool a=false; go3(goutgGin90K<true, true, PG, true, true, false, true, false, false, true, 3>, a, sm3, p); }
#else
          if (pk) { static LF_TLS bool a=false; go3(goutgGin90K<true, true, PG, true, true, false, true, false, true, true, 3>, a, LayGG_<3>::SMEM, p); }
          else    { static LF_TLS bool a=false; go3(goutgGin90K<true, true, PG, true, true, false, true, false, false, true, 3>, a, LayGG_<3>::SMEM, p); }
#endif
        }
        return;
      }
      if (ggK136) {
        if (pk) { static LF_TLS bool a=false; go(goutgGin90K<true, true, PG, true, true, false, true, true, true, true, 2>, a, LayGG::K136_SMEM, p); }
        else    { static LF_TLS bool a=false; go(goutgGin90K<true, true, PG, true, true, false, true, true, false, true, 2>, a, LayGG::K136_SMEM, p); }
      } else {
        if (pk) { static LF_TLS bool a=false; go(goutgGin90K<true, true, PG, true, true, false, true, false, true, true, 2>, a, LayGG::AF_O, p); }
        else    { static LF_TLS bool a=false; go(goutgGin90K<true, true, PG, true, true, false, true, false, false, true, 2>, a, LayGG::AF_O, p); }
      }
      return;
    }
    if (goE8 || gatherE8) { fprintf(stderr, "tu_launchGoutGin: goE8/gatherE8 requires ggFold && ggHacc\n"); exit(1); }
    if (ggFold && ggHacc) {
      if (ggK136) {
        if (pk) { static LF_TLS bool a=false; go(goutgGin90K<true, true, PG, true, true, false, true, true, true>, a, LayGG::K136_SMEM, p); }
        else    { static LF_TLS bool a=false; go(goutgGin90K<true, true, PG, true, true, false, true, true, false>, a, LayGG::K136_SMEM, p); }
      } else {
        if (pk) { static LF_TLS bool a=false; go(goutgGin90K<true, true, PG, true, true, false, true, false, true>, a, LayGG::SMEM, p); }
        else    { static LF_TLS bool a=false; go(goutgGin90K<true, true, PG, true, true, false, true, false, false>, a, LayGG::SMEM, p); }
      }
    } else if (ggFold) {
      if (ggK136) { static LF_TLS bool a=false; go(goutgGin90K<true, true, PG, true, true, false, false, true>, a, LayGG::K136_SMEM, p); }
      else        { static LF_TLS bool a=false; go(goutgGin90K<true, true, PG, true, true, false, false>, a, LayGG::SMEM, p); }
    } else if (ggSm) {
      static LF_TLS bool a=false; go(goutgGin90K<true, true, PG, true, false, false, false>, a, LayGG::SMEM, p);
    } else {
      static LF_TLS bool a=false; go(goutgGin90K<true, true, PG, false, false, false, false>, a, LayGG::SMEM, p);
    }
  } else if (k8) {
    static LF_TLS bool a=false; go(goutgGin90K<true, false, PG, false, false, false, false>, a, LayGG::SMEM, p);
  } else {
    if (goE8 || gatherE8) { fprintf(stderr, "tu_launchGoutGin: goE8/gatherE8 requires ggFold && ggHacc\n"); exit(1); }
    if (ggFold && ggHacc) {
      if (ggK136) {
        static const bool kvRnd = true;
        if (kvRnd) {
          if (pk) { static LF_TLS bool a=false; go(goutgGin90K<false, false, PG, true, true, false, true, true, true, false, 2, false, true>, a, LayGG::K136_SMEM, p); }
          else    { static LF_TLS bool a=false; go(goutgGin90K<false, false, PG, true, true, false, true, true, false, false, 2, false, true>, a, LayGG::K136_SMEM, p); }
        } else {
          if (pk) { static LF_TLS bool a=false; go(goutgGin90K<false, false, PG, true, true, false, true, true, true>, a, LayGG::K136_SMEM, p); }
          else    { static LF_TLS bool a=false; go(goutgGin90K<false, false, PG, true, true, false, true, true, false>, a, LayGG::K136_SMEM, p); }
        }
      } else {
        if (pk) { static LF_TLS bool a=false; go(goutgGin90K<false, false, PG, true, true, false, true, false, true>, a, LayGG::SMEM, p); }
        else    { static LF_TLS bool a=false; go(goutgGin90K<false, false, PG, true, true, false, true, false, false>, a, LayGG::SMEM, p); }
      }
    } else if (ggFold) {
      if (ggK136) { static LF_TLS bool a=false; go(goutgGin90K<false, false, PG, true, true, false, false, true>, a, LayGG::K136_SMEM, p); }
      else        { static LF_TLS bool a=false; go(goutgGin90K<false, false, PG, true, true, false, false>, a, LayGG::SMEM, p); }
    } else if (ggSm) {
      static LF_TLS bool a=false; go(goutgGin90K<false, false, PG, true, false, false, false>, a, LayGG::SMEM, p);
    } else {
      static LF_TLS bool a=false; go(goutgGin90K<false, false, PG, false, false, false, false>, a, LayGG::SMEM, p);
    }
  }
}

void tu_launchGoutGin(bool useEdge, bool k8, bool q8, bool ggSm, bool ggFold, bool useDyn, bool ggHacc, bool ggK136,
                      bool goE8, bool gg3wg, bool qkvE8, const ParamsGG* pg, const ParamsGGE* pge, unsigned grid,
                      cudaStream_t stream, bool usePdl, bool gatherE8) {
  launchGoutGinImpl(useEdge, k8, q8, ggSm, ggFold, useDyn, ggHacc, ggK136, goE8, gg3wg, qkvE8, pg, pge, grid, stream, usePdl, gatherE8);
}

#if LF_RF3_FUSE
void tu_launchGoutGinBias(bool useEdge, bool k8, bool q8, bool ggSm, bool ggFold, bool useDyn, bool ggHacc, bool ggK136,
                          bool goE8, bool gg3wg, bool qkvE8, const ParamsGG* pg, const ParamsGGE* pge, unsigned grid,
                          cudaStream_t stream, bool usePdl, bool gatherE8, const float* gateBias, const float* outBias) {
  gridbias90::Params<ParamsGG> p{};
  gridbias90::Params<ParamsGGE> pe{};
  if (useEdge) static_cast<ParamsGGE&>(pe) = *pge; else static_cast<ParamsGG&>(p) = *pg;
  p.gateBias = pe.gateBias = gateBias; p.outBias = pe.outBias = outBias;
  launchGoutGinImpl(useEdge, k8, q8, ggSm, ggFold, useDyn, ggHacc, ggK136, goE8, gg3wg, qkvE8, &p, &pe, grid, stream, usePdl, gatherE8);
}
#endif

struct PaeFused90P {
  const __nv_bfloat16* pair;
  const half* wKm;           // [64][128] K-major f16 (ptc::kMajor(Wh(paeLogits), 128, 64))
  const float* gm;
  const float* bt;
  const float* mask;
  const float* centres;
  const float* perBin;
  const int* chainOf;
  const float* tables;
  float* paeOut;
  float* tmOut;
  float* tmChainOut;
  size_t pairs;
  int n;
  int nc;
};

__global__ void __launch_bounds__(256, 2) paeFused90K(const __grid_constant__ PaeFused90P p) {
#if LF_GIN90
  using namespace tr90;
  // SMEM: sW (16 KB) + sP[2] (32 KB) + sGm (512 B) + sBt (512 B) + sC (256 B) + sD (256 B) = 50,688 B
  extern __shared__ __align__(1024) uint8_t smem[];
  uint8_t* sW = smem;
  uint8_t* sPAll = smem + 16384;
  float* sGm = reinterpret_cast<float*>(smem + 49152);
  float* sBt = sGm + 128;
  float* sC  = sBt + 128;
  float* sD  = sC + 64;

  const int tid = threadIdx.x, cw = tid >> 7, t = tid & 127;
  const int wiw = (t >> 5) & 3, lane = t & 31, g = lane >> 2, q = lane & 3;

  // Load W_pae [64][128] f16 -> two 8 KB 128B-swizzled slabs (k=0..63 and k=64..127)
#pragma unroll
  for (int rep = 0; rep < 4; ++rep) {
    const int i = tid + rep * 256; // 0..1023 uint4 = 16 KB
    const uint32_t row = (uint32_t)(i >> 4), c16 = (uint32_t)(i & 15);
    const uint32_t sl = c16 >> 3, col = (c16 & 7u) * 16u;
    *reinterpret_cast<uint4*>(sW + sl * 8192u + swz(row, col)) = reinterpret_cast<const uint4*>(p.wKm)[i];
  }
  if (tid < 128) {
    sGm[tid] = p.gm[tid];
    sBt[tid] = p.bt[tid];
    if (tid < 64) { sC[tid] = p.centres[tid]; sD[tid] = p.perBin[tid]; }
  }
  asm volatile("fence.proxy.async.shared::cta;\n" ::: "memory");
  __syncthreads();

  uint8_t* sP = sPAll + (size_t)cw * 16384u;
  const uint32_t sPu = su(sP);
  const uint64_t dw = desc(su(sW));
  const uint32_t dwLo = (uint32_t)dw, dwHi = (uint32_t)(dw >> 32);

  const size_t totalTiles = (p.pairs + 63u) >> 6;
  const size_t stride = (size_t)gridDim.x * 2u;
  for (size_t tile = (size_t)blockIdx.x * 2u + (size_t)cw; tile < totalTiles; tile += stride) {
    const size_t rTile = tile << 6;
    // Coalesced load of 64 rows x 128 bf16 (16 KB) into swizzled sP
#pragma unroll
    for (int u = 0; u < 8; ++u) {
      const uint32_t idx = (uint32_t)(u * 128 + t);
      const uint32_t row = idx >> 4, c16 = idx & 15u;
      const uint32_t sl = c16 >> 3, col = (c16 & 7u) * 16u;
      const size_t gr = rTile + (size_t)row;
      const uint4 v = (gr < p.pairs) ? reinterpret_cast<const uint4*>(p.pair + gr * 128u)[c16] : make_uint4(0u, 0u, 0u, 0u);
      *reinterpret_cast<uint4*>(sP + sl * 8192u + swz(row, col)) = v;
    }
    barSync(1 + cw);

    // ldmatrix.x4 -> quad-lane LayerNorm -> f16 register fragments af[8][4]
    uint32_t x0[16], x1[16];
#pragma unroll
    for (int u = 0; u < 8; ++u) {
      const uint32_t row = (uint32_t)(16 * wiw + (lane & 15));
      const uint32_t col = (uint32_t)((u & 3) * 32 + (lane >> 4) * 16);
      const uint32_t ptr = sPu + (uint32_t)(u >> 2) * 8192u + swz(row, col);
      asm volatile("ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0,%1,%2,%3}, [%4];\n"
                   : "=r"(x0[2 * u]), "=r"(x1[2 * u]), "=r"(x0[2 * u + 1]), "=r"(x1[2 * u + 1])
                   : "r"(ptr) : "memory");
    }
    barSync(1 + cw);

    float s0 = 0.f, s1 = 0.f, v0 = 0.f, v1 = 0.f;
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
    const float mi0 = -m0 * i0, mi1 = -m1 * i1;
    uint32_t af[8][4];
#pragma unroll
    for (int nb = 0; nb < 16; ++nb) {
      const int c = 8 * nb + 2 * q;
      const float2 gm = *reinterpret_cast<const float2*>(sGm + c);
      const float2 bt = *reinterpret_cast<const float2*>(sBt + c);
      af[nb >> 1][(nb & 1) * 2]     = packH(fmaf(fmaf(bflo(x0[nb]), i0, mi0), gm.x, bt.x), fmaf(fmaf(bfhi(x0[nb]), i0, mi0), gm.y, bt.y));
      af[nb >> 1][(nb & 1) * 2 + 1] = packH(fmaf(fmaf(bflo(x1[nb]), i1, mi1), gm.x, bt.x), fmaf(fmaf(bfhi(x1[nb]), i1, mi1), gm.y, bt.y));
    }
    float acc[32];
#pragma unroll
    for (int i = 0; i < 32; ++i) acc[i] = 0.f;
#pragma unroll
    for (int e = 0; e < 8; ++e) fenceR4(af[e]);
    fenceF(acc);
    wgFence();
    mmaRS64<0>(acc, af[0], dwLo, dwHi);         mmaRS64<32>(acc, af[1], dwLo, dwHi);
    mmaRS64<64>(acc, af[2], dwLo, dwHi);        mmaRS64<96>(acc, af[3], dwLo, dwHi);
    mmaRS64<8192>(acc, af[4], dwLo, dwHi);      mmaRS64<8192 + 32>(acc, af[5], dwLo, dwHi);
    mmaRS64<8192 + 64>(acc, af[6], dwLo, dwHi); mmaRS64<8192 + 96>(acc, af[7], dwLo, dwHi);
    wgCommit();
    wgWait0();
    fenceF(acc);
#pragma unroll
    for (int e = 0; e < 8; ++e) fenceR4(af[e]);

    // Softmax + PAE / global TM / per-chain TM expectations directly in registers
    auto reduceRow = [&](size_t row, int side) __attribute__((always_inline)) {
      float mx = -INFINITY;
#pragma unroll
      for (int nb = 0; nb < 8; ++nb) {
        mx = fmaxf(mx, acc[4 * nb + 2 * side]);
        mx = fmaxf(mx, acc[4 * nb + 2 * side + 1]);
      }
      mx = fmaxf(mx, __shfl_xor_sync(0xffffffffu, mx, 1));
      mx = fmaxf(mx, __shfl_xor_sync(0xffffffffu, mx, 2));

      const size_t safeR = (row < p.pairs) ? row : 0u;
      const int ca = p.chainOf[safeR / (size_t)p.n];
      const int cb = p.chainOf[safeR % (size_t)p.n];
      const bool hasChain = (ca >= 0 && cb >= 0);
      const float* ct = hasChain ? (p.tables + ((size_t)ca * (size_t)p.nc + (size_t)cb) * 64u) : nullptr;

      float total = 0.f, wPae = 0.f, wTm = 0.f, wCh = 0.f;
#pragma unroll
      for (int nb = 0; nb < 8; ++nb) {
        const int b0 = 8 * nb + 2 * q;
        const float p0 = expf(acc[4 * nb + 2 * side]     - mx);
        const float p1 = expf(acc[4 * nb + 2 * side + 1] - mx);
        total += p0 + p1;
        wPae = fmaf(p0, sC[b0], fmaf(p1, sC[b0 + 1], wPae));
        wTm  = fmaf(p0, sD[b0], fmaf(p1, sD[b0 + 1], wTm));
        if (ct) {
          const float2 t2 = __ldg(reinterpret_cast<const float2*>(ct + b0));
          wCh = fmaf(p0, t2.x, fmaf(p1, t2.y, wCh));
        }
      }
      total += __shfl_xor_sync(0xffffffffu, total, 1); total += __shfl_xor_sync(0xffffffffu, total, 2);
      wPae  += __shfl_xor_sync(0xffffffffu, wPae, 1);  wPae  += __shfl_xor_sync(0xffffffffu, wPae, 2);
      wTm   += __shfl_xor_sync(0xffffffffu, wTm, 1);   wTm   += __shfl_xor_sync(0xffffffffu, wTm, 2);
      wCh   += __shfl_xor_sync(0xffffffffu, wCh, 1);   wCh   += __shfl_xor_sync(0xffffffffu, wCh, 2);

      if (q == 0 && row < p.pairs) {
        const float inv = 1.f / total;
        p.paeOut[row] = wPae * inv * (p.mask ? p.mask[row] : 1.f);
        p.tmOut[row]  = wTm * inv;
        p.tmChainOut[row] = hasChain ? (wCh * inv) : 0.f;
      }
    };
    const size_t rowA = rTile + (size_t)(16 * wiw + g);
    reduceRow(rowA, 0);
    reduceRow(rowA + 8u, 1);
  }
#endif
}

void tu_launchPaeFused90(const void* pair, const half* wKm, const float* gm, const float* bt, const float* mask,
                         const float* centres, const float* perBin, const int* chainOf, const float* tables,
                         float* paeOut, float* tmOut, float* tmChainOut, size_t pairs, int n, int nc, int sms, cudaStream_t stream) {
  PaeFused90P p{ reinterpret_cast<const __nv_bfloat16*>(pair), wKm, gm, bt, mask, centres, perBin, chainOf, tables,
                 paeOut, tmOut, tmChainOut, pairs, n, nc };
  constexpr size_t SMEM = 50688;
  static LF_TLS bool ready = false;
  lf_tu::setSmemOnce(paeFused90K, ready, SMEM, "gout90::paeFused90K");
  const unsigned grid = (unsigned)std::min<size_t>((pairs + 127u) >> 7, (size_t)sms * 4u);
  if (grid) paeFused90K<<<grid, 256, SMEM, stream>>>(p);
}

}  // namespace gout90
