// Separate translation unit for Hopper C=128 triangle-output kernels (tout90.cuh).
#include "tu_common.cuh"
#include "tr90_ptx.cuh"
#define LF_GIN90 LF_TR90

namespace gout90 {
#if LF_TR90
template <int OFF, int SD = 1>
TR90_DEVI void mma128e8(float (&d)[64], const uint32_t (&a)[4], uint32_t lo, uint32_t hi) {
  if constexpr (SD == 0) {
    asm volatile(
      "{\n.reg .b32 l;\n.reg .b64 ds;\nadd.u32 l, %68, %70;\nmov.b64 ds, {l, %69};\n"
      "wgmma.mma_async.sync.aligned.m64n128k32.f32.e4m3.e4m3 "
      "{%0, %1, %2, %3, %4, %5, %6, %7, %8, %9, %10, %11, %12, %13, %14, %15, %16, %17, %18, %19, %20, %21, %22, %23, %24, %25, %26, %27, %28, %29, %30, %31, %32, %33, %34, %35, %36, %37, %38, %39, %40, %41, %42, %43, %44, %45, %46, %47, %48, %49, %50, %51, %52, %53, %54, %55, %56, %57, %58, %59, %60, %61, %62, %63}, {%64, %65, %66, %67}, ds, 0, 1, 1;\n}\n"
      : "=f"(d[0]), "=f"(d[1]), "=f"(d[2]), "=f"(d[3]), "=f"(d[4]), "=f"(d[5]), "=f"(d[6]), "=f"(d[7]), "=f"(d[8]), "=f"(d[9]), "=f"(d[10]), "=f"(d[11]), "=f"(d[12]), "=f"(d[13]), "=f"(d[14]), "=f"(d[15]), "=f"(d[16]), "=f"(d[17]), "=f"(d[18]), "=f"(d[19]), "=f"(d[20]), "=f"(d[21]), "=f"(d[22]), "=f"(d[23]), "=f"(d[24]), "=f"(d[25]), "=f"(d[26]), "=f"(d[27]), "=f"(d[28]), "=f"(d[29]), "=f"(d[30]), "=f"(d[31]), "=f"(d[32]), "=f"(d[33]), "=f"(d[34]), "=f"(d[35]), "=f"(d[36]), "=f"(d[37]), "=f"(d[38]), "=f"(d[39]), "=f"(d[40]), "=f"(d[41]), "=f"(d[42]), "=f"(d[43]), "=f"(d[44]), "=f"(d[45]), "=f"(d[46]), "=f"(d[47]), "=f"(d[48]), "=f"(d[49]), "=f"(d[50]), "=f"(d[51]), "=f"(d[52]), "=f"(d[53]), "=f"(d[54]), "=f"(d[55]), "=f"(d[56]), "=f"(d[57]), "=f"(d[58]), "=f"(d[59]), "=f"(d[60]), "=f"(d[61]), "=f"(d[62]), "=f"(d[63])
      : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "r"(lo), "r"(hi), "n"(OFF >> 4));
  } else {
    asm volatile(
      "{\n.reg .b32 l;\n.reg .b64 ds;\nadd.u32 l, %68, %70;\nmov.b64 ds, {l, %69};\n"
      "wgmma.mma_async.sync.aligned.m64n128k32.f32.e4m3.e4m3 "
      "{%0, %1, %2, %3, %4, %5, %6, %7, %8, %9, %10, %11, %12, %13, %14, %15, %16, %17, %18, %19, %20, %21, %22, %23, %24, %25, %26, %27, %28, %29, %30, %31, %32, %33, %34, %35, %36, %37, %38, %39, %40, %41, %42, %43, %44, %45, %46, %47, %48, %49, %50, %51, %52, %53, %54, %55, %56, %57, %58, %59, %60, %61, %62, %63}, {%64, %65, %66, %67}, ds, 1, 1, 1;\n}\n"
      : "+f"(d[0]), "+f"(d[1]), "+f"(d[2]), "+f"(d[3]), "+f"(d[4]), "+f"(d[5]), "+f"(d[6]), "+f"(d[7]), "+f"(d[8]), "+f"(d[9]), "+f"(d[10]), "+f"(d[11]), "+f"(d[12]), "+f"(d[13]), "+f"(d[14]), "+f"(d[15]), "+f"(d[16]), "+f"(d[17]), "+f"(d[18]), "+f"(d[19]), "+f"(d[20]), "+f"(d[21]), "+f"(d[22]), "+f"(d[23]), "+f"(d[24]), "+f"(d[25]), "+f"(d[26]), "+f"(d[27]), "+f"(d[28]), "+f"(d[29]), "+f"(d[30]), "+f"(d[31]), "+f"(d[32]), "+f"(d[33]), "+f"(d[34]), "+f"(d[35]), "+f"(d[36]), "+f"(d[37]), "+f"(d[38]), "+f"(d[39]), "+f"(d[40]), "+f"(d[41]), "+f"(d[42]), "+f"(d[43]), "+f"(d[44]), "+f"(d[45]), "+f"(d[46]), "+f"(d[47]), "+f"(d[48]), "+f"(d[49]), "+f"(d[50]), "+f"(d[51]), "+f"(d[52]), "+f"(d[53]), "+f"(d[54]), "+f"(d[55]), "+f"(d[56]), "+f"(d[57]), "+f"(d[58]), "+f"(d[59]), "+f"(d[60]), "+f"(d[61]), "+f"(d[62]), "+f"(d[63])
      : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "r"(lo), "r"(hi), "n"(OFF >> 4));
  }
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
#endif
}  // namespace gout90

#define LF_TOUT90_TU 1
#include "tout90.cuh"

namespace tout90 {
#include "touttin90h.cuh"
#include "toutgtin3wg.cuh"
}

namespace tout90 {

void tu_launchTout(int R, int NST, const Params& p, int sms, cudaStream_t stream) {
  if (R == 2 && NST == 2) {
    using LY = Lay<2, 2>;
    static LF_TLS bool a = false;
    lf_tu::setSmemOnce((tout90K<2, 2>), a, (size_t)LY::SMEM, "tout90::tout90K<2,2>");
    tout90K<2, 2><<<(unsigned)std::min((p.tiles + 1) / 2, sms), LY::NTHR, LY::SMEM, stream>>>(p);
  } else {
    using LY = Lay<4, 1>;
    static LF_TLS bool a = false;
    lf_tu::setSmemOnce((tout90K<4, 1>), a, (size_t)LY::SMEM, "tout90::tout90K<4,1>");
    tout90K<4, 1><<<(unsigned)std::min((p.tiles + 3) / 4, sms), LY::NTHR, LY::SMEM, stream>>>(p);
  }
}

void tu_launchToutG(int R, int NST, bool fold, const ParamsG& p, int sms, cudaStream_t stream, bool usePdl) {
  (void)R; (void)NST;
  using LY = LayG<2, 2>;
  static LF_TLS bool a0 = false, a1 = false;
  if (fold) {
    lf_tu::setSmemOnce((toutg90K<2, 2, true>), a1, (size_t)LY::SMEM, "tout90::toutg90K<F>");
    lf_tu::launchPdl((toutg90K<2, 2, true>), dim3((unsigned)std::min(p.tiles, sms)), dim3(LY::NTHR), (size_t)LY::SMEM, stream, usePdl, p);
  } else {
    lf_tu::setSmemOnce((toutg90K<2, 2, false>), a0, (size_t)LY::SMEM, "tout90::toutg90K");
    lf_tu::launchPdl((toutg90K<2, 2, false>), dim3((unsigned)std::min(p.tiles, sms)), dim3(LY::NTHR), (size_t)LY::SMEM, stream, usePdl, p);
  }
}

#ifndef LF_TOUT_R3
#define LF_TOUT_R3 1
#endif
void tu_launchToutGin(bool k8q8, int lm, bool k136, bool goE8, bool qkvE8, const ParamsTG& p, unsigned grid, cudaStream_t stream, bool usePdl, bool prodE8) {
  static const bool tgHacc = haccAllowed();
  const int pm = (p.kvPack && p.edgeTiles == 0) ? 2 : (p.edgeTiles == 0 ? 1 : 0);
  const unsigned grid3 = (unsigned)std::min((unsigned)((p.tiles + 2) / 3), grid);
  auto go = [&](auto kern, bool& a, const char* nm) {
    lf_tu::setSmemOnce(kern, a, (size_t)LayTG::SMEM, nm);
    lf_tu::launchPdl(kern, dim3(grid), dim3(LayTG::NTHR), (size_t)LayTG::SMEM, stream, usePdl, p);
  };
  auto goE = [&](auto kern, bool& a, const char* nm) {
    lf_tu::setSmemOnce(kern, a, (size_t)LayTGE8::SMEM, nm);
    lf_tu::launchPdl(kern, dim3(grid), dim3(LayTGE8::NTHR), (size_t)LayTGE8::SMEM, stream, usePdl, p);
  };
  auto goQ = [&](auto kern, bool& a, const char* nm) {
    lf_tu::setSmemOnce(kern, a, (size_t)LayTGQ8::SMEM, nm);
    lf_tu::launchPdl(kern, dim3(grid), dim3(LayTGQ8::NTHR), (size_t)LayTGQ8::SMEM, stream, usePdl, p);
  };
  auto goQ3 = [&](auto kern, bool& a, const char* nm) {
    lf_tu::setSmemOnce(kern, a, (size_t)LayTGQ8R3::SMEM, nm);
    lf_tu::launchPdl(kern, dim3(grid3), dim3(LayTGQ8R3::NTHR), (size_t)LayTGQ8R3::SMEM, stream, usePdl, p);
  };
  const bool useR3 = LF_TOUT_R3 && (LF_TOUT_R3 >= 2 || p.L >= 512 || (p.L > 384 && p.L <= 400));
  if (k8q8) {
    if (qkvE8 && lm == 3 && goE8) {
      if (useR3 && prodE8 && pm == 2) {
        static LF_TLS bool a = false; goQ3(toutGin90K<true, true, 3, true, 2, false, true, true, false, true, 3>, a, "tout90::toutGin90K8<3,P2,QE8,PE8,R3>");
        return;
      }
      if (prodE8) {
        if (pm == 2)      { static LF_TLS bool a = false; goQ(toutGin90K<true, true, 3, true, 2, false, true, true, false, true>, a, "tout90::toutGin90K8<3,P2,QE8,PE8>"); }
        else if (pm == 1) { static LF_TLS bool a = false; goQ(toutGin90K<true, true, 3, true, 1, false, true, true, false, true>, a, "tout90::toutGin90K8<3,P1,QE8,PE8>"); }
        else              { fprintf(stderr, "toutGin90K: prodE8 requires edgeTiles==0\n"); std::exit(1); }
        return;
      }
      if (pm == 2)      { static LF_TLS bool a = false; goQ(toutGin90K<true, true, 3, true, 2, false, true, true>, a, "tout90::toutGin90K8<3,P2,QE8>"); }
      else if (pm == 1) { static LF_TLS bool a = false; goQ(toutGin90K<true, true, 3, true, 1, false, true, true>, a, "tout90::toutGin90K8<3,P1,QE8>"); }
      else              { static LF_TLS bool a = false; goQ(toutGin90K<true, true, 3, true, 0, false, true, true>, a, "tout90::toutGin90K8<3,QE8>"); }
      return;
    }
    if (k136 && lm == 3) {
      if (tgHacc && goE8) {
        if (pm == 2)      { static LF_TLS bool a = false; goE(toutGin90K<true, true, 3, true, 2, true, true>, a, "tout90::toutGin90K8<3,K136,P2,H,E8>"); }
        else if (pm == 1) { static LF_TLS bool a = false; goE(toutGin90K<true, true, 3, true, 1, true, true>, a, "tout90::toutGin90K8<3,K136,P1,H,E8>"); }
        else              { static LF_TLS bool a = false; goE(toutGin90K<true, true, 3, true, 0, true, true>, a, "tout90::toutGin90K8<3,K136,H,E8>"); }
      } else if (tgHacc) {
        if (pm == 2)      { static LF_TLS bool a = false; go(toutGin90K<true, true, 3, true, 2, true>, a, "tout90::toutGin90K8<3,K136,P2,H>"); }
        else if (pm == 1) { static LF_TLS bool a = false; go(toutGin90K<true, true, 3, true, 1, true>, a, "tout90::toutGin90K8<3,K136,P1,H>"); }
        else              { static LF_TLS bool a = false; go(toutGin90K<true, true, 3, true, 0, true>, a, "tout90::toutGin90K8<3,K136,H>"); }
      } else {
        if (goE8) { fprintf(stderr, "toutGin90K: goE8 packed without tgHacc\n"); std::exit(1); }
        if (pm == 2)      { static LF_TLS bool a = false; go(toutGin90K<true, true, 3, true, 2>, a, "tout90::toutGin90K8<3,K136,P2>"); }
        else if (pm == 1) { static LF_TLS bool a = false; go(toutGin90K<true, true, 3, true, 1>, a, "tout90::toutGin90K8<3,K136,P1>"); }
        else              { static LF_TLS bool a = false; go(toutGin90K<true, true, 3, true, 0>, a, "tout90::toutGin90K8<3,K136>"); }
      }
    } else if (lm == 3) {
      if (tgHacc && goE8) {
        if (pm == 2)      { static LF_TLS bool a = false; goE(toutGin90K<true, true, 3, false, 2, true, true>, a, "tout90::toutGin90K8<3,P2,H,E8>"); }
        else if (pm == 1) { static LF_TLS bool a = false; goE(toutGin90K<true, true, 3, false, 1, true, true>, a, "tout90::toutGin90K8<3,P1,H,E8>"); }
        else              { static LF_TLS bool a = false; goE(toutGin90K<true, true, 3, false, 0, true, true>, a, "tout90::toutGin90K8<3,H,E8>"); }
      } else if (tgHacc) {
        if (pm == 2)      { static LF_TLS bool a = false; go(toutGin90K<true, true, 3, false, 2, true>, a, "tout90::toutGin90K8<3,P2,H>"); }
        else if (pm == 1) { static LF_TLS bool a = false; go(toutGin90K<true, true, 3, false, 1, true>, a, "tout90::toutGin90K8<3,P1,H>"); }
        else              { static LF_TLS bool a = false; go(toutGin90K<true, true, 3, false, 0, true>, a, "tout90::toutGin90K8<3,H>"); }
      } else {
        if (goE8) { fprintf(stderr, "toutGin90K: goE8 packed without tgHacc\n"); std::exit(1); }
        if (pm == 2)      { static LF_TLS bool a = false; go(toutGin90K<true, true, 3, false, 2>, a, "tout90::toutGin90K8<3,P2>"); }
        else if (pm == 1) { static LF_TLS bool a = false; go(toutGin90K<true, true, 3, false, 1>, a, "tout90::toutGin90K8<3,P1>"); }
        else              { static LF_TLS bool a = false; go(toutGin90K<true, true, 3, false, 0>, a, "tout90::toutGin90K8<3>"); }
      }
    } else if (lm == 2) {
      if (goE8) { fprintf(stderr, "toutGin90K: goE8 packed for lm==2\n"); std::exit(1); }
      static LF_TLS bool a = false; go(toutGin90K<true, true, 2>, a, "tout90::toutGin90K8<2>");
    } else {
      if (goE8) { fprintf(stderr, "toutGin90K: goE8 packed for lm==0\n"); std::exit(1); }
      static LF_TLS bool a = false; go(toutGin90K<true, true, 0>, a, "tout90::toutGin90K8<0>");
    }
  } else {
    if (goE8) { fprintf(stderr, "toutGin90K: goE8 packed for 16b\n"); std::exit(1); }
    if (k136 && lm == 3) {
      static const bool kvRnd = true;
      if (tgHacc) {
        if (kvRnd) {
          if (pm == 2)      { static LF_TLS bool a = false; go(toutGin90K<false, false, 3, true, 2, true, false, false, true>, a, "tout90::toutGin90K16<3,K136,P2,H,R>"); }
          else if (pm == 1) { static LF_TLS bool a = false; go(toutGin90K<false, false, 3, true, 1, true, false, false, true>, a, "tout90::toutGin90K16<3,K136,P1,H,R>"); }
          else              { static LF_TLS bool a = false; go(toutGin90K<false, false, 3, true, 0, true, false, false, true>, a, "tout90::toutGin90K16<3,K136,H,R>"); }
        } else {
          if (pm == 2)      { static LF_TLS bool a = false; go(toutGin90K<false, false, 3, true, 2, true>, a, "tout90::toutGin90K16<3,K136,P2,H>"); }
          else if (pm == 1) { static LF_TLS bool a = false; go(toutGin90K<false, false, 3, true, 1, true>, a, "tout90::toutGin90K16<3,K136,P1,H>"); }
          else              { static LF_TLS bool a = false; go(toutGin90K<false, false, 3, true, 0, true>, a, "tout90::toutGin90K16<3,K136,H>"); }
        }
      } else {
        if (pm == 2)      { static LF_TLS bool a = false; go(toutGin90K<false, false, 3, true, 2>, a, "tout90::toutGin90K16<3,K136,P2>"); }
        else if (pm == 1) { static LF_TLS bool a = false; go(toutGin90K<false, false, 3, true, 1>, a, "tout90::toutGin90K16<3,K136,P1>"); }
        else              { static LF_TLS bool a = false; go(toutGin90K<false, false, 3, true, 0>, a, "tout90::toutGin90K16<3,K136>"); }
      }
    } else if (lm == 3) {
      if (tgHacc) {
        if (pm == 2)      { static LF_TLS bool a = false; go(toutGin90K<false, false, 3, false, 2, true>, a, "tout90::toutGin90K16<3,P2,H>"); }
        else if (pm == 1) { static LF_TLS bool a = false; go(toutGin90K<false, false, 3, false, 1, true>, a, "tout90::toutGin90K16<3,P1,H>"); }
        else              { static LF_TLS bool a = false; go(toutGin90K<false, false, 3, false, 0, true>, a, "tout90::toutGin90K16<3,H>"); }
      } else {
        if (pm == 2)      { static LF_TLS bool a = false; go(toutGin90K<false, false, 3, false, 2>, a, "tout90::toutGin90K16<3,P2>"); }
        else if (pm == 1) { static LF_TLS bool a = false; go(toutGin90K<false, false, 3, false, 1>, a, "tout90::toutGin90K16<3,P1>"); }
        else              { static LF_TLS bool a = false; go(toutGin90K<false, false, 3, false, 0>, a, "tout90::toutGin90K16<3>"); }
      }
    } else if (lm == 2) {
      static LF_TLS bool a = false; go(toutGin90K<false, false, 2>, a, "tout90::toutGin90K16<2>");
    } else {
      static LF_TLS bool a = false; go(toutGin90K<false, false, 0>, a, "tout90::toutGin90K16<0>");
    }
  }
}

void tu_launchToutTin16(bool useEdge, bool fold, const ParamsTT16& p, unsigned grid, cudaStream_t stream, bool usePdl, bool out8) {
  if (out8) {
    if (useEdge) {
      static LF_TLS bool a = false;
      lf_tu::setSmemOnce((toutgTin90K16<true, true, false, true>), a, (size_t)LayTT16::SMEM, "tout90::toutgTin90K16<E,F,O8>");
      lf_tu::launchPdl((toutgTin90K16<true, true, false, true>), dim3(grid), dim3(LayTT16::NTHR), (size_t)LayTT16::SMEM, stream, usePdl, p);
    } else {
      static LF_TLS bool a = false;
      lf_tu::setSmemOnce((toutgTin90K16<false, true, false, true>), a, (size_t)LayTT16::SMEM, "tout90::toutgTin90K16<F,O8>");
      lf_tu::launchPdl((toutgTin90K16<false, true, false, true>), dim3(grid), dim3(LayTT16::NTHR), (size_t)LayTT16::SMEM, stream, usePdl, p);
    }
    return;
  }
  static const bool ttHacc = haccAllowed();
  if (useEdge) {
    if (fold && ttHacc) {
      static LF_TLS bool a = false;
      lf_tu::setSmemOnce((toutgTin90K16<true, true, true>), a, (size_t)LayTT16::SMEM, "tout90::toutgTin90K16<E,F,H>");
      lf_tu::launchPdl((toutgTin90K16<true, true, true>), dim3(grid), dim3(LayTT16::NTHR), (size_t)LayTT16::SMEM, stream, usePdl, p);
    } else if (fold) {
      static LF_TLS bool a = false;
      lf_tu::setSmemOnce((toutgTin90K16<true, true>), a, (size_t)LayTT16::SMEM, "tout90::toutgTin90K16<E,F>");
      lf_tu::launchPdl((toutgTin90K16<true, true>), dim3(grid), dim3(LayTT16::NTHR), (size_t)LayTT16::SMEM, stream, usePdl, p);
    } else {
      static LF_TLS bool a = false;
      lf_tu::setSmemOnce((toutgTin90K16<true, false>), a, (size_t)LayTT16::SMEM, "tout90::toutgTin90K16<E>");
      lf_tu::launchPdl((toutgTin90K16<true, false>), dim3(grid), dim3(LayTT16::NTHR), (size_t)LayTT16::SMEM, stream, usePdl, p);
    }
  } else {
    if (fold && ttHacc) {
      static LF_TLS bool a = false;
      lf_tu::setSmemOnce((toutgTin90K16<false, true, true>), a, (size_t)LayTT16::SMEM, "tout90::toutgTin90K16<F,H>");
      lf_tu::launchPdl((toutgTin90K16<false, true, true>), dim3(grid), dim3(LayTT16::NTHR), (size_t)LayTT16::SMEM, stream, usePdl, p);
    } else if (fold) {
      static LF_TLS bool a = false;
      lf_tu::setSmemOnce((toutgTin90K16<false, true>), a, (size_t)LayTT16::SMEM, "tout90::toutgTin90K16<F>");
      lf_tu::launchPdl((toutgTin90K16<false, true>), dim3(grid), dim3(LayTT16::NTHR), (size_t)LayTT16::SMEM, stream, usePdl, p);
    } else {
      static LF_TLS bool a = false;
      lf_tu::setSmemOnce((toutgTin90K16<false, false>), a, (size_t)LayTT16::SMEM, "tout90::toutgTin90K16");
      lf_tu::launchPdl((toutgTin90K16<false, false>), dim3(grid), dim3(LayTT16::NTHR), (size_t)LayTT16::SMEM, stream, usePdl, p);
    }
  }
}

void tu_launchToutTin16_3(const ParamsTT16_3& p, unsigned grid, cudaStream_t stream, bool usePdl) {
  using LY = LayTT16_3;
  auto go = [&](auto kern, bool& a, const char* name) {
    lf_tu::setSmemOnce(kern, a, (size_t)LY::SMEM, name);
    lf_tu::launchPdl(kern, dim3(grid), dim3(LY::NTHR), (size_t)LY::SMEM, stream, usePdl, p);
  };
  static const bool hacc = haccAllowed();
  if (hacc) { static LF_TLS bool a = false; go(toutgTin90K16_3WG<true>, a, "tout90::toutgTin90K16_3WG<H>"); }
  else      { static LF_TLS bool a = false; go(toutgTin90K16_3WG<false>, a, "tout90::toutgTin90K16_3WG"); }
}

void tu_launchToutTin8H(int prodMode, const ParamsTT8H& p, int sms, cudaStream_t stream, bool usePdl) {
  using LY = LayTT8H;
  const dim3 grid((unsigned)std::min((p.tiles + LY::R - 1) / LY::R, sms));
  auto run = [&](auto mode, const char* name) {
    constexpr int PM = decltype(mode)::value;
    static LF_TLS bool a = false;
    lf_tu::setSmemOnce(toutgTin90K8H<PM>, a, (size_t)LY::SMEM, name);
    lf_tu::launchPdl(toutgTin90K8H<PM>, grid, dim3(LY::NTHR), (size_t)LY::SMEM, stream, usePdl, p);
  };
  if (prodMode == 2) run(std::integral_constant<int, 2>{}, "tout90::toutgTin90K8H<2>");
  else if (prodMode == 1) run(std::integral_constant<int, 1>{}, "tout90::toutgTin90K8H<1>");
  else run(std::integral_constant<int, 0>{}, "tout90::toutgTin90K8H<0>");
}

void tu_launchToutTin8(bool useEdge, bool goE8, const ParamsTT8& p, unsigned grid, cudaStream_t stream, bool usePdl, bool prodE8) {
  static const bool tt8Hacc = haccAllowed();
  const bool useR3 = LF_TOUT_R3 && (LF_TOUT_R3 >= 2 || p.L >= 512);
  const unsigned grid3 = (unsigned)std::min((unsigned)((p.tiles + 2) / 3), grid);
  if (useEdge) {
    if (prodE8) { fprintf(stderr, "toutgTin90K8: prodE8 requires !useEdge\n"); std::exit(1); }
    if (goE8) {
      static LF_TLS bool a = false;
      lf_tu::setSmemOnce((toutgTin90K8<true, false, true>), a, (size_t)LayTT8E8::SMEM, "tout90::toutgTin90K8<E,E8>");
      lf_tu::launchPdl((toutgTin90K8<true, false, true>), dim3(grid), dim3(LayTT8E8::NTHR), (size_t)LayTT8E8::SMEM, stream, usePdl, p);
    } else if (tt8Hacc) {
      static LF_TLS bool a = false;
      lf_tu::setSmemOnce((toutgTin90K8<true, true>), a, (size_t)LayTT8::SMEM, "tout90::toutgTin90K8<E,H>");
      lf_tu::launchPdl((toutgTin90K8<true, true>), dim3(grid), dim3(LayTT8::NTHR), (size_t)LayTT8::SMEM, stream, usePdl, p);
    } else {
      static LF_TLS bool a = false;
      lf_tu::setSmemOnce((toutgTin90K8<true>), a, (size_t)LayTT8::SMEM, "tout90::toutgTin90K8<E>");
      lf_tu::launchPdl((toutgTin90K8<true>), dim3(grid), dim3(LayTT8::NTHR), (size_t)LayTT8::SMEM, stream, usePdl, p);
    }
  } else {
    if (goE8 && prodE8) {
      if (useR3) {
        static LF_TLS bool a = false;
        lf_tu::setSmemOnce((toutgTin90K8<false, false, true, true, 3>), a, (size_t)LayTT8E8R3::SMEM, "tout90::toutgTin90K8<E8,PE8,R3>");
        lf_tu::launchPdl((toutgTin90K8<false, false, true, true, 3>), dim3(grid3), dim3(LayTT8E8R3::NTHR), (size_t)LayTT8E8R3::SMEM, stream, usePdl, p);
      } else {
        static LF_TLS bool a = false;
        lf_tu::setSmemOnce((toutgTin90K8<false, false, true, true>), a, (size_t)LayTT8E8::SMEM, "tout90::toutgTin90K8<E8,PE8>");
        lf_tu::launchPdl((toutgTin90K8<false, false, true, true>), dim3(grid), dim3(LayTT8E8::NTHR), (size_t)LayTT8E8::SMEM, stream, usePdl, p);
      }
    } else if (goE8) {
      static LF_TLS bool a = false;
      lf_tu::setSmemOnce((toutgTin90K8<false, false, true>), a, (size_t)LayTT8E8::SMEM, "tout90::toutgTin90K8<E8>");
      lf_tu::launchPdl((toutgTin90K8<false, false, true>), dim3(grid), dim3(LayTT8E8::NTHR), (size_t)LayTT8E8::SMEM, stream, usePdl, p);
    } else if (tt8Hacc) {
      static LF_TLS bool a = false;
      lf_tu::setSmemOnce((toutgTin90K8<false, true>), a, (size_t)LayTT8::SMEM, "tout90::toutgTin90K8<H>");
      lf_tu::launchPdl((toutgTin90K8<false, true>), dim3(grid), dim3(LayTT8::NTHR), (size_t)LayTT8::SMEM, stream, usePdl, p);
    } else {
      static LF_TLS bool a = false;
      lf_tu::setSmemOnce((toutgTin90K8<false>), a, (size_t)LayTT8::SMEM, "tout90::toutgTin90K8");
      lf_tu::launchPdl((toutgTin90K8<false>), dim3(grid), dim3(LayTT8::NTHR), (size_t)LayTT8::SMEM, stream, usePdl, p);
    }
  }
}

}  // namespace tout90
