#pragma once
// TEST ONLY (LF_Q16_BYTES=2, never shipped): the queries' bytes widened to halves in a buffer of their own, by the packed-by-head layout,
// so the writers can be checked against the present 16-bit reader.
namespace fl90 {
static __device__ unsigned long long Q16B_TOP = 0;      // bytes at the format's largest magnitude (|x| >= 432 before the conversion, clipped or not)
static __global__ void q16bWidenK(const uint16_t* in, uint32_t* out, size_t pairs) {
  unsigned top = 0;
  for (size_t i = (size_t)blockIdx.x * blockDim.x + threadIdx.x; i < pairs; i += (size_t)gridDim.x * blockDim.x) {
    uint32_t w; asm("cvt.rn.f16x2.e4m3x2 %0, %1;\n" : "=r"(w) : "h"(in[i])); out[i] = w;
    top += (in[i] & 0x7f) >= 0x7e; top += ((in[i] >> 8) & 0x7f) >= 0x7e;
  }
  if (top) atomicAdd(&Q16B_TOP, (unsigned long long)top);
}
static __global__ void q16bWidenWideK(half* rec, size_t pairs, int C) {      // [pairs][4 C] halves, the first C bytes of each the queries: in place, from the end
  half b[512];
  for (size_t i = (size_t)blockIdx.x * blockDim.x + threadIdx.x; i < pairs; i += (size_t)gridDim.x * blockDim.x) {
    half* r = rec + i * 4 * C; const uint16_t* q = reinterpret_cast<const uint16_t*>(r); unsigned top = 0;
    for (int c = 0; c < C / 2; ++c) {
      uint32_t w; const uint16_t e = q[c]; asm("cvt.rn.f16x2.e4m3x2 %0, %1;\n" : "=r"(w) : "h"(e)); *reinterpret_cast<uint32_t*>(b + 2 * c) = w;
      top += (e & 0x7f) >= 0x7e; top += ((e >> 8) & 0x7f) >= 0x7e;
    }
    for (int c = 0; c < C; ++c) r[c] = b[c];
    if (top) atomicAdd(&Q16B_TOP, (unsigned long long)top);
  }
}
static const half* q16bWiden(const half* qkvg, int n, int heads, size_t rows) {
  if (!Q_BYTES) return qkvg;
  if (!KV16_BUF) {
    static bool said = false; if (!said) { said = true; fprintf(stderr, "q16b: queries stored as bytes, wide form, n %d\n", n); }
    q16bWidenWideK<<<4096, 128, 0, STREAM>>>(const_cast<half*>(qkvg), rows * n, heads * 32); CK(cudaGetLastError());
    static long calls = 0; cudaStreamCaptureStatus cap = cudaStreamCaptureStatusNone; CK(cudaStreamIsCapturing(STREAM, &cap));
    if (++calls % 480 == 0 && cap == cudaStreamCaptureStatusNone) {
      unsigned long long t = 0; if (cudaMemcpyFromSymbol(&t, Q16B_TOP, sizeof t) == cudaSuccess) fprintf(stderr, "q16b: %ld wide calls, %llu at the top code\n", calls, t);
    }
    Q_BYTES = false; GATE_OUT.q16Pre = true;
    return qkvg;
  }
  static half* buf = nullptr; static size_t room = 0;
  const size_t c = (size_t)n * n * heads * 32;
  if (c > room) { CK(cudaMalloc(&buf, c * 2)); room = c; fprintf(stderr, "q16b: queries stored as bytes, n %d\n", n); }
  q16bWidenK<<<8192, 256, 0, STREAM>>>(reinterpret_cast<const uint16_t*>(qkvg), reinterpret_cast<uint32_t*>(buf), c / 2);
  CK(cudaGetLastError());
  static long calls = 0; static double seen = 0; seen += (double)c;
  cudaStreamCaptureStatus cap = cudaStreamCaptureStatusNone; CK(cudaStreamIsCapturing(STREAM, &cap));      // (no read-back while a graph is recorded)
  if (++calls % 480 == 0 && cap == cudaStreamCaptureStatusNone) {      // (five passes of 48 blocks, both directions; an eager test path, so the wait does not matter)
    unsigned long long t = 0; if (cudaMemcpyFromSymbol(&t, Q16B_TOP, sizeof t) == cudaSuccess)
      fprintf(stderr, "q16b: %ld calls, %.4g queries, %llu at the top code\n", calls, seen, t);
  }
  Q_BYTES = false; Q_PACKED = true;
  return buf;
}
}  // namespace fl90
