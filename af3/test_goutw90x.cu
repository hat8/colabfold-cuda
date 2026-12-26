// goutw90K on EXACT arithmetic: every input an integer small enough that the f32 reduction is exact
// in any order and the bf16 result is exactly representable. Summation order then cannot explain a
// difference, so the kernel must match the reference BIT FOR BIT. Any mismatch is a real defect.
//   nvcc -std=c++17 -arch=sm_90a -O2 --default-stream per-thread af3/test_goutw90x.cu -o test-goutw90x -ldl
#include <vector>
#include <cmath>
#include "src/goutw90_tu.cu"

template <int C, int WD, int RG, int STG>
static int exact(int n, int sms, int tr) {
  const size_t rows = (size_t)n * n;
  uint64_t s = 1234567 + C + tr; auto u = [&] { s = s * 6364136223846793005ull + 1442695040888963407ull; return (uint32_t)(s >> 33); };
  auto tern = [&](int oneIn) { uint32_t v = u(); return (v % oneIn) ? 0.f : ((v >> 8) & 1 ? 1.f : -1.f); };
  std::vector<half> hx(rows * WD);      for (auto& v : hx) v = __float2half(tern(16));
  std::vector<half> hw((size_t)C * WD); for (auto& v : hw) v = __float2half(tern(4));
  std::vector<__nv_bfloat16> hp(rows * C); for (auto& v : hp) v = __float2bfloat16((float)((int)(u() % 65) - 32));
  std::vector<float> hob(C);            for (auto& v : hob) v = (float)((int)(u() % 17) - 8);

  half *x, *w; float* ob; __nv_bfloat16* pr;
  cudaMalloc(&x, hx.size() * 2); cudaMalloc(&w, hw.size() * 2); cudaMalloc(&ob, C * 4); cudaMalloc(&pr, hp.size() * 2);
  cudaMemcpy(x, hx.data(), hx.size() * 2, cudaMemcpyHostToDevice);
  cudaMemcpy(w, hw.data(), hw.size() * 2, cudaMemcpyHostToDevice);
  cudaMemcpy(ob, hob.data(), C * 4, cudaMemcpyHostToDevice);
  cudaMemcpy(pr, hp.data(), hp.size() * 2, cudaMemcpyHostToDevice);

  using L = goutw90::LayW<half, C, WD, 64, RG, STG>;
  goutw90::Params p{};
  p.mx = lf_tu::makeMap3(CU_TENSOR_MAP_DATA_TYPE_FLOAT16, x, {(uint64_t)WD, rows, 1}, {(uint64_t)WD * 2, rows * WD * 2}, {64, 64, 1}, CU_TENSOR_MAP_SWIZZLE_128B);
  p.mp = lf_tu::makeMap3(CU_TENSOR_MAP_DATA_TYPE_BFLOAT16, pr, {(uint64_t)C, (uint64_t)n, (uint64_t)n}, {(uint64_t)C * 2, (uint64_t)n * C * 2},
                         tr ? std::array<uint32_t,3>{64,1,64} : std::array<uint32_t,3>{64,64,1}, CU_TENSOR_MAP_SWIZZLE_128B);
  p.mw = lf_tu::makeMap3(CU_TENSOR_MAP_DATA_TYPE_FLOAT16, w, {(uint64_t)WD, (uint64_t)C, 1}, {(uint64_t)WD * 2, (uint64_t)C * WD * 2}, {64, 128, 1}, CU_TENSOR_MAP_SWIZZLE_128B);
  p.ob = ob; p.n = n; p.a0 = 0; p.tilesRow = (n + 63) / 64; p.tiles = n * p.tilesRow; p.tr = (bool)tr;
  static bool at = false;
  lf_tu::setSmemOnce((goutw90::goutw90K<half, C, WD, 64, RG, STG>), at, (size_t)L::SMEM, "goutw90K");
  goutw90::goutw90K<half, C, WD, 64, RG, STG><<<(unsigned)std::min((p.tiles + RG - 1) / RG, sms), L::NTHR, L::SMEM, cudaStreamPerThread>>>(p);
  cudaStreamSynchronize(cudaStreamPerThread);
  if (cudaError_t e = cudaGetLastError()) { printf("C=%-4d tr=%d CUDA %s\n", C, tr, cudaGetErrorString(e)); return 1; }

  std::vector<__nv_bfloat16> got(hp.size());
  cudaMemcpy(got.data(), pr, hp.size() * 2, cudaMemcpyDeviceToHost);
  size_t bad = 0, firstR = 0; int firstC = 0; float fw = 0, fh = 0; float maxMag = 0;
  for (size_t r = 0; r < rows; ++r) for (int c = 0; c < C; ++c) {
    const size_t rt = tr ? (r % (size_t)n) * (size_t)n + r / (size_t)n : r;   // tr stores source row (i, j) at pair (j, i)
    float acc = 0.f;
    for (int k = 0; k < WD; ++k) acc += __half2float(hx[r * WD + k]) * __half2float(hw[(size_t)c * WD + k]);
    const float want = __bfloat162float(hp[rt * C + c]) + acc + hob[c];
    const float have = __bfloat162float(got[rt * C + c]);
    maxMag = fmaxf(maxMag, fabsf(want));
    if (want != have) { if (!bad) { firstR = rt; firstC = c; fw = want; fh = have; } ++bad; }
  }
  printf("C=%-4d Wd=%-4d tr=%d smem=%6d  max|value| %.0f (exact below 256)  mismatches %zu of %zu",
         C, WD, tr, L::SMEM, maxMag, bad, rows * (size_t)C);
  if (bad) printf("   first at row %zu (i=%zu j=%zu) col %d: want %+.0f have %+.0f  <-- BUG", firstR, firstR / n, firstR % n, firstC, fw, fh);
  printf("%s\n", bad ? "" : "   EXACT");
  cudaFree(x); cudaFree(w); cudaFree(ob); cudaFree(pr);
  return bad ? 1 : 0;
}

// A VERBATIM copy of exact() above with only the operand types changed (f16 -> bf16). The reference
// formula is untouched; {0,+-1} inputs are exactly representable in bf16 too, so it stays exact.
template <int C, int WD, int RG, int STG>
static int exactBf(int n, int sms, int tr) {
  const size_t rows = (size_t)n * n;
  uint64_t s = 1234567 + C + tr; auto u = [&] { s = s * 6364136223846793005ull + 1442695040888963407ull; return (uint32_t)(s >> 33); };
  auto tern = [&](int oneIn) { uint32_t v = u(); return (v % oneIn) ? 0.f : ((v >> 8) & 1 ? 1.f : -1.f); };
  std::vector<__nv_bfloat16> hx(rows * WD);      for (auto& v : hx) v = __float2bfloat16(tern(16));
  std::vector<__nv_bfloat16> hw((size_t)C * WD); for (auto& v : hw) v = __float2bfloat16(tern(4));
  std::vector<__nv_bfloat16> hp(rows * C); for (auto& v : hp) v = __float2bfloat16((float)((int)(u() % 65) - 32));
  std::vector<float> hob(C);            for (auto& v : hob) v = (float)((int)(u() % 17) - 8);

  __nv_bfloat16 *x, *w; float* ob; __nv_bfloat16* pr;
  cudaMalloc(&x, hx.size() * 2); cudaMalloc(&w, hw.size() * 2); cudaMalloc(&ob, C * 4); cudaMalloc(&pr, hp.size() * 2);
  cudaMemcpy(x, hx.data(), hx.size() * 2, cudaMemcpyHostToDevice);
  cudaMemcpy(w, hw.data(), hw.size() * 2, cudaMemcpyHostToDevice);
  cudaMemcpy(ob, hob.data(), C * 4, cudaMemcpyHostToDevice);
  cudaMemcpy(pr, hp.data(), hp.size() * 2, cudaMemcpyHostToDevice);

  using L = goutw90::LayW<__nv_bfloat16, C, WD, 64, RG, STG>;
  goutw90::Params p{};
  p.mx = lf_tu::makeMap3(CU_TENSOR_MAP_DATA_TYPE_BFLOAT16, x, {(uint64_t)WD, rows, 1}, {(uint64_t)WD * 2, rows * WD * 2}, {64, 64, 1}, CU_TENSOR_MAP_SWIZZLE_128B);
  p.mp = lf_tu::makeMap3(CU_TENSOR_MAP_DATA_TYPE_BFLOAT16, pr, {(uint64_t)C, (uint64_t)n, (uint64_t)n}, {(uint64_t)C * 2, (uint64_t)n * C * 2},
                         tr ? std::array<uint32_t,3>{64,1,64} : std::array<uint32_t,3>{64,64,1}, CU_TENSOR_MAP_SWIZZLE_128B);
  p.mw = lf_tu::makeMap3(CU_TENSOR_MAP_DATA_TYPE_BFLOAT16, w, {(uint64_t)WD, (uint64_t)C, 1}, {(uint64_t)WD * 2, (uint64_t)C * WD * 2}, {64, 128, 1}, CU_TENSOR_MAP_SWIZZLE_128B);
  p.ob = ob; p.n = n; p.a0 = 0; p.tilesRow = (n + 63) / 64; p.tiles = n * p.tilesRow; p.tr = (bool)tr;
  static bool at = false;
  lf_tu::setSmemOnce((goutw90::goutw90K<__nv_bfloat16, C, WD, 64, RG, STG>), at, (size_t)L::SMEM, "goutw90K<bf16>");
  goutw90::goutw90K<__nv_bfloat16, C, WD, 64, RG, STG><<<(unsigned)std::min((p.tiles + RG - 1) / RG, sms), L::NTHR, L::SMEM, cudaStreamPerThread>>>(p);
  cudaStreamSynchronize(cudaStreamPerThread);
  if (cudaError_t e = cudaGetLastError()) { printf("C=%-4d tr=%d CUDA %s\n", C, tr, cudaGetErrorString(e)); return 1; }

  std::vector<__nv_bfloat16> got(hp.size());
  cudaMemcpy(got.data(), pr, hp.size() * 2, cudaMemcpyDeviceToHost);
  size_t bad = 0, firstR = 0; int firstC = 0; float fw = 0, fh = 0; float maxMag = 0;
  for (size_t r = 0; r < rows; ++r) for (int c = 0; c < C; ++c) {
    const size_t rt = tr ? (r % (size_t)n) * (size_t)n + r / (size_t)n : r;   // tr stores source row (i, j) at pair (j, i)
    float acc = 0.f;
    for (int k = 0; k < WD; ++k) acc += __bfloat162float(hx[r * WD + k]) * __bfloat162float(hw[(size_t)c * WD + k]);
    const float want = __bfloat162float(hp[rt * C + c]) + acc + hob[c];
    const float have = __bfloat162float(got[rt * C + c]);
    maxMag = fmaxf(maxMag, fabsf(want));
    if (want != have) { if (!bad) { firstR = rt; firstC = c; fw = want; fh = have; } ++bad; }
  }
  printf("bf16 C=%-4d Wd=%-4d tr=%d smem=%6d  max|value| %.0f (exact below 256)  mismatches %zu of %zu",
         C, WD, tr, L::SMEM, maxMag, bad, rows * (size_t)C);
  if (bad) printf("   first at row %zu (i=%zu j=%zu) col %d: want %+.0f have %+.0f  <-- BUG", firstR, firstR / n, firstR % n, firstC, fw, fh);
  printf("%s\n", bad ? "" : "   EXACT");
  cudaFree(x); cudaFree(w); cudaFree(ob); cudaFree(pr);
  return bad ? 1 : 0;
}


// A check that uses no host reference at all: run the SAME inputs in both directions and require
// out_tr1[j][i] - pair_in[j][i] == out_tr0[i][j] - pair_in[i][j]. Both are the same dot + bias, only
// the destination differs, so this holds whatever the arithmetic is - and it is independent of the
// reference indexing I had to correct. It is the only tr=1 evidence at C=256, where no shipped
// kernel exists to compare against.
template <class OT, int C, int WD, int RG, int STG, bool WRES = true>
static int transposeConsistent(int n, int sms) {
  const size_t rows = (size_t)n * n;
  constexpr int EB = (int)sizeof(OT);
  constexpr CUtensorMapDataType DT = EB == 1 ? CU_TENSOR_MAP_DATA_TYPE_UINT8 : (std::is_same_v<OT,half> ? CU_TENSOR_MAP_DATA_TYPE_FLOAT16 : CU_TENSOR_MAP_DATA_TYPE_BFLOAT16);
  constexpr uint32_t KBOX = EB == 1 ? 128u : 64u;
  uint64_t s = 909090 + C; auto u = [&] { s = s * 6364136223846793005ull + 1442695040888963407ull; return (uint32_t)(s >> 33); };
  auto tern = [&](int oneIn) { uint32_t v = u(); return (v % oneIn) ? 0.f : ((v >> 8) & 1 ? 1.f : -1.f); };
  std::vector<OT> hx(rows * WD);      for (auto& v : hx) v = (OT)tern(16);
  std::vector<OT> hw((size_t)C * WD); for (auto& v : hw) v = (OT)tern(4);
  std::vector<__nv_bfloat16> hp(rows * C); for (auto& v : hp) v = __float2bfloat16((float)((int)(u() % 65) - 32));
  std::vector<float> hob(C);            for (auto& v : hob) v = (float)((int)(u() % 17) - 8);
  OT *x, *w; float* ob; __nv_bfloat16* pr[2];
  cudaMalloc(&x, hx.size() * EB); cudaMalloc(&w, hw.size() * EB); cudaMalloc(&ob, C * 4);
  for (int i = 0; i < 2; ++i) cudaMalloc(&pr[i], hp.size() * 2);
  cudaMemcpy(x, hx.data(), hx.size() * EB, cudaMemcpyHostToDevice);
  cudaMemcpy(w, hw.data(), hw.size() * EB, cudaMemcpyHostToDevice);
  cudaMemcpy(ob, hob.data(), C * 4, cudaMemcpyHostToDevice);
  using L = goutw90::LayW<OT, C, WD, 64, RG, STG, WRES>;
  for (int tr = 0; tr < 2; ++tr) {
    cudaMemcpy(pr[tr], hp.data(), hp.size() * 2, cudaMemcpyHostToDevice);
    goutw90::Params p{};
    p.mx = lf_tu::makeMap3(DT, x, {(uint64_t)WD, rows, 1}, {(uint64_t)WD * EB, rows * WD * EB}, {KBOX, 64, 1}, CU_TENSOR_MAP_SWIZZLE_128B);
    p.mp = lf_tu::makeMap3(CU_TENSOR_MAP_DATA_TYPE_BFLOAT16, pr[tr], {(uint64_t)C, (uint64_t)n, (uint64_t)n}, {(uint64_t)C * 2, (uint64_t)n * C * 2},
                           tr ? std::array<uint32_t,3>{64,1,64} : std::array<uint32_t,3>{64,64,1}, CU_TENSOR_MAP_SWIZZLE_128B);
    p.mw = lf_tu::makeMap3(DT, w, {(uint64_t)WD, (uint64_t)C, 1}, {(uint64_t)WD * EB, (uint64_t)C * WD * EB}, {KBOX, 128, 1}, CU_TENSOR_MAP_SWIZZLE_128B);
    p.ob = ob; p.n = n; p.a0 = 0; p.tilesRow = (n + 63) / 64; p.tiles = n * p.tilesRow; p.tr = (bool)tr;
    static bool at2 = false;
    lf_tu::setSmemOnce((goutw90::goutw90K<OT, C, WD, 64, RG, STG, WRES>), at2, (size_t)L::SMEM, "goutw90K");
    goutw90::goutw90K<OT, C, WD, 64, RG, STG, WRES><<<(unsigned)std::min((p.tiles + RG - 1) / RG, sms), L::NTHR, L::SMEM, cudaStreamPerThread>>>(p);
  }
  cudaStreamSynchronize(cudaStreamPerThread);
  if (cudaError_t e = cudaGetLastError()) { printf("C=%-4d CUDA %s\n", C, cudaGetErrorString(e)); return 1; }
  std::vector<__nv_bfloat16> a(hp.size()), b(hp.size());
  cudaMemcpy(a.data(), pr[0], hp.size() * 2, cudaMemcpyDeviceToHost);
  cudaMemcpy(b.data(), pr[1], hp.size() * 2, cudaMemcpyDeviceToHost);
  size_t bad = 0;
  for (size_t i = 0; i < (size_t)n; ++i) for (size_t j = 0; j < (size_t)n; ++j) for (int c = 0; c < C; ++c) {
    const float d0 = __bfloat162float(a[(i * n + j) * C + c]) - __bfloat162float(hp[(i * n + j) * C + c]);
    const float d1 = __bfloat162float(b[(j * n + i) * C + c]) - __bfloat162float(hp[(j * n + i) * C + c]);
    if (d0 != d1) ++bad;
  }
  printf("%-5s C=%-4d Wd=%-4d transpose consistency: %zu of %zu differ   %s\n", (std::is_same_v<OT,half> ? "f16" : (EB == 1 ? "e4m3" : "bf16")), C, WD, bad, rows * (size_t)C, bad ? "<-- BUG" : "consistent");
  cudaFree(x); cudaFree(w); cudaFree(ob); for (int i = 0; i < 2; ++i) cudaFree(pr[i]);
  return bad ? 1 : 0;
}


// E4M3 operands. Same exact-integer trick: {0,+-1} is exactly representable in e4m3 too, and the f32
// accumulation of small integers is exact, so bit equality is still the right demand. The TMA boxes
// differ: a 128-byte swizzle row is 128 e4m3 elements, not 64 f16 ones.
template <int C, int WD, int RG, int STG, bool WRES = true, int WBUF = 0>
static int exactE8(int n, int sms, int tr) {
  const size_t rows = (size_t)n * n;
  uint64_t s = 4242 + C + tr; auto u = [&] { s = s * 6364136223846793005ull + 1442695040888963407ull; return (uint32_t)(s >> 33); };
  auto tern = [&](int oneIn) { uint32_t v = u(); return (v % oneIn) ? 0.f : ((v >> 8) & 1 ? 1.f : -1.f); };
  std::vector<__nv_fp8_e4m3> hx(rows * WD);      for (auto& v : hx) v = __nv_fp8_e4m3(tern(16));
  std::vector<__nv_fp8_e4m3> hw((size_t)C * WD); for (auto& v : hw) v = __nv_fp8_e4m3(tern(4));
  std::vector<__nv_bfloat16> hp(rows * C); for (auto& v : hp) v = __float2bfloat16((float)((int)(u() % 65) - 32));
  std::vector<float> hob(C);               for (auto& v : hob) v = (float)((int)(u() % 17) - 8);
  __nv_fp8_e4m3 *x, *w; float* ob; __nv_bfloat16* pr;
  cudaMalloc(&x, hx.size()); cudaMalloc(&w, hw.size()); cudaMalloc(&ob, C * 4); cudaMalloc(&pr, hp.size() * 2);
  cudaMemcpy(x, hx.data(), hx.size(), cudaMemcpyHostToDevice);
  cudaMemcpy(w, hw.data(), hw.size(), cudaMemcpyHostToDevice);
  cudaMemcpy(ob, hob.data(), C * 4, cudaMemcpyHostToDevice);
  cudaMemcpy(pr, hp.data(), hp.size() * 2, cudaMemcpyHostToDevice);
  using L = goutw90::LayW<__nv_fp8_e4m3, C, WD, 64, RG, STG, WRES, WBUF>;
  goutw90::Params p{};
  p.mx = lf_tu::makeMap3(CU_TENSOR_MAP_DATA_TYPE_UINT8, x, {(uint64_t)WD, rows, 1}, {(uint64_t)WD, rows * WD}, {128, 64, 1}, CU_TENSOR_MAP_SWIZZLE_128B);
  p.mp = lf_tu::makeMap3(CU_TENSOR_MAP_DATA_TYPE_BFLOAT16, pr, {(uint64_t)C, (uint64_t)n, (uint64_t)n}, {(uint64_t)C * 2, (uint64_t)n * C * 2},
                         tr ? std::array<uint32_t,3>{64,1,64} : std::array<uint32_t,3>{64,64,1}, CU_TENSOR_MAP_SWIZZLE_128B);
  p.mw = lf_tu::makeMap3(CU_TENSOR_MAP_DATA_TYPE_UINT8, w, {(uint64_t)WD, (uint64_t)C, 1}, {(uint64_t)WD, (uint64_t)C * WD}, {128, 128, 1}, CU_TENSOR_MAP_SWIZZLE_128B);
  p.ob = ob; p.n = n; p.a0 = 0; p.tilesRow = (n + 63) / 64; p.tiles = n * p.tilesRow; p.tr = (bool)tr;
  static bool at = false;
  if (WBUF) printf("   [shared] C=%-4d Wd=%-4d RG=%d WBUF=%d  smem %7d  warps/SM %2d\n", C, WD, RG, WBUF, (int)L::SMEM, 4 * RG);
  lf_tu::setSmemOnce((goutw90::goutw90K<__nv_fp8_e4m3, C, WD, 64, RG, STG, WRES, WBUF>), at, (size_t)L::SMEM, "goutw90K<e4m3>");
  goutw90::goutw90K<__nv_fp8_e4m3, C, WD, 64, RG, STG, WRES, WBUF><<<(unsigned)std::min((p.tiles + RG - 1) / RG, sms), L::NTHR, L::SMEM, cudaStreamPerThread>>>(p);
  cudaStreamSynchronize(cudaStreamPerThread);
  if (cudaError_t e = cudaGetLastError()) { printf("e4m3 C=%-4d tr=%d CUDA %s\n", C, tr, cudaGetErrorString(e)); return 1; }
  std::vector<__nv_bfloat16> got(hp.size());
  cudaMemcpy(got.data(), pr, hp.size() * 2, cudaMemcpyDeviceToHost);
  size_t bad = 0; float maxMag = 0; float fw = 0, fh = 0; size_t firstR = 0; int firstC = 0;
  for (size_t r = 0; r < rows; ++r) for (int c = 0; c < C; ++c) {
    const size_t rt = tr ? (r % (size_t)n) * (size_t)n + r / (size_t)n : r;   // tr stores source row (i, j) at pair (j, i)
    float acc = 0.f;
    for (int k = 0; k < WD; ++k) acc += (float)hx[r * WD + k] * (float)hw[(size_t)c * WD + k];
    const float want = __bfloat162float(hp[rt * C + c]) + acc + hob[c];
    const float have = __bfloat162float(got[rt * C + c]);
    maxMag = fmaxf(maxMag, fabsf(want));
    if (want != have) { if (!bad) { firstR = rt; firstC = c; fw = want; fh = have; } ++bad; }
  }
  printf("e4m3 C=%-4d Wd=%-4d tr=%d smem=%6d  max|value| %.0f  mismatches %zu of %zu", C, WD, tr, L::SMEM, maxMag, bad, rows * (size_t)C);
  if (bad) printf("   first row %zu col %d: want %+.0f have %+.0f  <-- BUG", firstR, firstC, fw, fh);
  printf("%s\n", bad ? "" : "   EXACT");
  cudaFree(x); cudaFree(w); cudaFree(ob); cudaFree(pr);
  return bad ? 1 : 0;
}

int main(int argc, char** argv) {
  int dev, sms, bad = 0; cudaGetDevice(&dev); cudaDeviceGetAttribute(&sms, cudaDevAttrMultiProcessorCount, dev);
  const int n = argc > 1 ? atoi(argv[1]) : 128;
  printf("exact-arithmetic check, n=%d\n", n);
  for (int tr = 0; tr < 2; ++tr) bad += exact<128, 128, 3, 2>(n, sms, tr);   // the width validated against gout90K
  for (int tr = 0; tr < 2; ++tr) bad += exact<256, 256, 2, 1>(n, sms, tr);   // the new width
  printf("\n-- bf16 operands (same kernel, .f32.bf16.bf16) --\n");
  for (int tr = 0; tr < 2; ++tr) bad += exactBf<128, 128, 3, 2>(n, sms, tr);
  for (int tr = 0; tr < 2; ++tr) bad += exactBf<256, 256, 2, 1>(n, sms, tr);
  printf("\n-- e4m3 operands (m64n128k32, the FP8 path) --\n");
  for (int tr = 0; tr < 2; ++tr) bad += exactE8<256, 256, 3, 1>(n, sms, tr);
  // Occupancy probe: the resident budget admits far more warpgroups than Shape<> currently asks for.
  // RG=5 at C=256 is 231,472 B and 20 warps/SM against the shipped RG=3's 12 - if it is still exact
  // and does not spill, Shape<> is leaving occupancy on the table.
  bad += exactE8<256, 256, 4, 1>(n, sms, 0);
  bad += exactE8<256, 256, 5, 1>(n, sms, 0);
  // C=384: 231,960 B at RG=2. If this works, Mol-1 (320, padded to 384) needs NO streamed ring.
  bad += exactE8<384, 384, 2, 1>(n, sms, 0);
  // Every shape the launcher can now select. Wd = heads * D, so C=256 can arrive with any of these;
  // none of them ships without passing here first.
  printf("\n-- launcher shapes (C, Wd, RG, STG) --\n");
  bad += exactE8<256, 128, 5, 1>(n, sms, 0);
  bad += exactE8<256, 384, 3, 1>(n, sms, 0);
  bad += exactE8<256, 512, 2, 1>(n, sms, 0);
  // Column-blocked weight (WRES=false): the weight term becomes C*128*EB instead of C*Wd*EB, which
  // is what reaches OpenDDE's 512. Must reproduce the resident result exactly - same arithmetic,
  // only the residency of the weight differs.
  printf("\n-- column-blocked weight (WRES=false) --\n");
  // Blocked costs RG copies of a 128-column block, so it only saves where RG*128 < C. At C=256 with
  // RG=2 the two modes cost the same, which makes it the clean equivalence check: same arithmetic,
  // weight resident vs re-read per block.
  bad += exactE8<256, 256, 2, 1, true >(n, sms, 0);
  bad += exactE8<256, 256, 2, 1, false>(n, sms, 0);
  bad += exactE8<512, 512, 1, 1, false>(n, sms, 0);   // OpenDDE's width, unreachable when resident
  // Mol-1's width. 448 = 3*128 + 64, so the top k slab and the last output block are each half
  // padding: the weight and gathered loads past 448 zero-fill, the stores past 448 are dropped,
  // and the top slab's dead k-steps are not emitted at all (LayW::KHALF). The reference here is
  // exact integer arithmetic over the REAL 448, so it fails if any of those three is wrong.
  bad += exactE8<320, 320, 2, 1, true >(n, sms, 0);

  // SHARED weight block (WBUF=1): one 128-column block for the whole CTA instead of one per
  // warpgroup. Same arithmetic and the same reference - only who holds the bytes changes - so a
  // mismatch here is the lockstep column loop or the dry trailing warpgroup, not the math.
  // Measured SMEM, which is also the point: 256/RG2 100,384  320/RG4 215,600  448/RG3 216,104.
  printf("\n-- shared weight block (WBUF=1) --\n");
  bad += exactE8<256, 256, 2, 1, false, 1>(n, sms, 0);
  bad += exactE8<256, 256, 3, 1, false, 1>(n, sms, 0);
  bad += exactE8<320, 320, 4, 1, false, 1>(n, sms, 0);   // 8 -> 16 warps/SM, the one that matters
  bad += exactE8<384, 384, 4, 1, false, 1>(n, sms, 0);   // identical layout to 320
  bad += exactE8<448, 448, 3, 1, false, 1>(n, sms, 0);   // no resident form exists at this width
  bad += exactE8<512, 512, 3, 1, false, 1>(n, sms, 0);
  // The dry trailing warpgroup: a tile count that does not divide across the warpgroups, so at
  // least one runs with no rows of its own and must still arrive at every CTA-wide barrier.
  bad += exactE8<320, 320, 4, 1, false, 1>(n + 64, sms, 0);
  bad += exactE8<448, 448, 3, 1, false, 1>(n + 64, sms, 0);   // Mol-1's dominant width, padded to 384
  bad += exactE8<448, 448, 1, 1, false>(n, sms, 0);
  printf("\n-- transpose consistency (no host reference involved) --\n");
  bad += transposeConsistent<half, 128, 128, 3, 2>(n, sms);
  bad += transposeConsistent<half, 256, 256, 2, 1>(n, sms);
  bad += transposeConsistent<__nv_bfloat16, 128, 128, 3, 2>(n, sms);
  bad += transposeConsistent<__nv_bfloat16, 256, 256, 2, 1>(n, sms);
  bad += transposeConsistent<__nv_fp8_e4m3, 128, 128, 3, 2>(n, sms);
  bad += transposeConsistent<__nv_fp8_e4m3, 256, 256, 3, 1>(n, sms);
  bad += transposeConsistent<__nv_fp8_e4m3, 320, 320, 2, 1, true >(n, sms);
  bad += transposeConsistent<__nv_fp8_e4m3, 448, 448, 1, 1, false>(n, sms);
  printf(bad ? "\nDEFECT\n" : "\nall exact\n");
  return bad ? 1 : 0;
}
