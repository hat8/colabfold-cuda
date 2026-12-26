// af2grid12host.cuh - Host dispatcher & LF_TLS go12+q8+vt8 state for Blackwell cf-af2 pair attention.
// Included inside af2/src/evoformer.cuh when LF_AF2_GRID12 && LF_GATE_OUT_SM12.
#pragma once
#include "af2grid12.h"
#if LF_AF2_GRID12 && LF_GATE_OUT_SM12

namespace af2grid12 {

struct GateState {
  bool active = false;
  const f8m::F8* wg8 = nullptr;
  float alphaG = 0.f;
  const float* lnS = nullptr;
  const float* lnO = nullptr;
  const float* qb = nullptr;
};
inline LF_TLS GateState STATE;

inline bool ensureReady() {
  static LF_TLS int st = -1;
  if (st < 0) {
    if (capturingNow()) return false;
    st = ready() ? 1 : 0;
  }
  return st == 1;
}

inline bool canUse(bool f8, bool pair16, int C, int Wp, int Dp, bool hasMask, bool inPlace, int heads) {
  if (LF_PAIR_FP16 || !pair16 || !inPlace || hasMask || C != 128 || Wp != 128 || Dp != 32 || heads > 16) return false;
  if (!f8m::on() || LF_FP8_EMULATE || !fp8Tensor()) return false;
  if (ccOf() != 120 && ccOf() != 121) return false;
  if (!f8 && ccOf() == 120) return false;  // sm_120 (170+ SMs): stock gridIn8K+gridOutPK wins ~1% at L<256 where f8=false
  if (!go12::on() || !fitsSmem(OUT_SMEM) || !ensureReady()) return false;
  return true;
}

inline bool runIn(const std::string& key, bool f8, bool& usedQ8Out, const float* pair, const float* lnS, const float* lnO,
                  const half* Wq, const float* qb, half* out, int n, int row0, int nRows, bool tr,
                  const half* Wb, half* bias, int heads, int stride, bool swap,
                  uint8_t* kv8, uint8_t* vt8, float q8s) {
  usedQ8Out = false;
  if (!pair || !lnS || !lnO || !Wq || !out || n <= 0 || nRows <= 0) return false;
  if ((((uintptr_t)pair | (uintptr_t)lnS | (uintptr_t)lnO | (uintptr_t)out) & 15) != 0) return false;
  if (qb && (((uintptr_t)qb & 15) != 0)) return false;
  if (f8 && (!kv8 || !vt8 || (((uintptr_t)kv8 | (uintptr_t)vt8) & 15) != 0)) return false;
  if (bias && (!Wb || heads > 16 || (stride & 7) != 0)) return false;
  const f8m::W& w = f8m::weight(key + "/qkvg", Wq, 128, 512);
  if (!w.wt) return false;
  const f8m::W* wb = bias ? &f8m::weight(key + "/feat2d", Wb, 128, 16) : nullptr;
  if (bias && (!wb || !wb->wt)) return false;
  const bool q8 = LF_AF2_GRID12_Q8 && f8 && gridQ8Built() && !lfmath::allowApprox();
  const float alpha = w.inv / f8m::XN_SCALE;
  launchIn(f8, q8, pair, lnS, lnO, w.wt, alpha, out, n, row0, nRows, tr,
           wb ? wb->wt : nullptr, wb ? (wb->inv / f8m::XN_SCALE) : 0.f,
           bias, heads, stride, swap, kv8, vt8, q8 ? q8s : 0.f, STREAM);
  go12::GATE_OUT12.in = true;
  usedQ8Out = q8;
  STATE = GateState{ true, w.wt + (size_t)384 * 128, alpha, lnS, lnO, qb ? qb + 384 : nullptr };
  return true;
}

inline bool runOut(const half* gathered, const half* Wout, const float* ob, float* pair,
                   int n, size_t q0, size_t rows, bool tr) {
  if (!STATE.active) return false;
  if (!go12::GATE_OUT12.att || !gathered || !Wout || !pair || !STATE.wg8) {
    fprintf(stderr, "af2grid12: ungated attention handoff mismatch\n");
    lfExit(1);
  }
  launchOutG(gathered, Wout, STATE.wg8, STATE.alphaG, STATE.lnS, STATE.lnO, STATE.qb, ob,
             pair, n, q0, rows, tr, STREAM);
  go12::GATE_OUT12.out = true;
  STATE = GateState{};
  return true;
}

}  // namespace af2grid12
#endif
