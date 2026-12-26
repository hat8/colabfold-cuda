// nvcc -std=c++17 -O2 -arch=native -I"$CUDA_HOME/extras/CUPTI/include" tests/profile_window_test.cu -ldl -o /tmp/profile_window_test && /tmp/profile_window_test
// Run with matching CUPTI on the loader path. No model inputs or CUPTI link dependency.
#include <cuda_runtime.h>
#include <algorithm>
#include <atomic>
#include <cassert>
#include <cstdio>
#include <cstdlib>
#include <map>
#include <cstring>

[[noreturn]] static void lfExit(int code) { std::_Exit(code); }
static void checkCuda(cudaError_t e) {
  if (e != cudaSuccess) { fprintf(stderr, "%s\n", cudaGetErrorString(e)); lfExit(1); }
}
#define CK(x) checkCuda(x)
#include "../af3/src/profile.cuh"

// Count deliveries before the profiler filters records by its window flag.
static std::atomic<int> delivered{0};
static decltype(prof::getNextRecord) nextRecord;
static CUptiResult countRecord(uint8_t* data, size_t size, CUpti_Activity** record) {
  CUptiResult r = nextRecord(data, size, record);
  if (r == CUPTI_SUCCESS && ((*record)->kind == CUPTI_ACTIVITY_KIND_CONCURRENT_KERNEL ||
                             (*record)->kind == CUPTI_ACTIVITY_KIND_KERNEL)) ++delivered;
  return r;
}

extern "C" __global__ void firstJob(int* value) { ++*value; }
extern "C" __global__ void plainJob(int* value) { *value += 2; }
extern "C" __global__ void nextJob(int* value) { *value += 3; }
extern "C" __global__ void slowJob(int* value, long long spin) {
  for (long long i = 0; i < spin; ++i) __threadfence_block();
  atomicAdd(value, 1);
}

static void drain() {
  CK(cudaDeviceSynchronize());
  if (prof::flushAll(0) != CUPTI_SUCCESS) lfExit(1);
}

static void outside(int* value) {
  int before = delivered.load();
  plainJob<<<1, 1>>>(value);
  drain();
  assert(!prof::on && delivered.load() == before);
}

static void checkReport(const char* name, int calls) {
  assert(!prof::on && !prof::partial && !prof::untimed);
  assert(prof::byName.size() == 1 && prof::byName.at(name).second == calls);
  assert(prof::intervals.size() == size_t(calls) && prof::summed > 0);
}

static int countLines(const char* path, const char* prefix) {
  FILE* f = fopen(path, "r");
  assert(f);
  char line[512];
  int n = 0;
  const size_t len = strlen(prefix);
  while (fgets(line, sizeof line, f))
    if (!strncmp(line, prefix, len)) ++n;
  fclose(f);
  return n;
}

// --profile-trace keeps the stream and the extents the summary drops. Two non-blocking
// streams, so the records must carry two stream ids and overlap in time; the grid and block
// are 3-D and 2-D, so every extent must survive, not just x; a second window must append
// rather than replace, since a multi-input run profiles one window an input; and with no
// path the vector must stay empty, which is what keeps the default --profile free.
static void traceKeepsStreams(const char* path) {
  int* v;
  CK(cudaMalloc(&v, sizeof(int)));
  CK(cudaMemset(v, 0, sizeof(int)));
  int rows = 0;
  cudaStream_t a, b;
  CK(cudaStreamCreateWithFlags(&a, cudaStreamNonBlocking));
  CK(cudaStreamCreateWithFlags(&b, cudaStreamNonBlocking));
  prof::init();
  {
    prof::Window trace;
    prof::tracePath = path;
    trace.start();
    slowJob<<<dim3(2, 3, 4), dim3(32, 2), 0, a>>>(v, 4000000);
    slowJob<<<dim3(2, 3, 4), dim3(32, 2), 0, b>>>(v, 4000000);
    trace.stop(1);
    assert(prof::launches.size() == 2);
    assert(prof::launches[0].stream != prof::launches[1].stream);
    assert(prof::launches[0].start < prof::launches[1].end &&
           prof::launches[1].start < prof::launches[0].end);   // they ran together
    // Every extent, not just x: gridX alone would call this a 2-block launch of 32 threads.
    for (const prof::Launch& l : prof::launches)
      assert(l.name && *l.name == "slowJob" && l.end > l.start &&
             l.gridX == 2 && l.gridY == 3 && l.gridZ == 4 &&
             l.blockX == 32 && l.blockY == 2 && l.blockZ == 1);
    FILE* f = fopen(path, "r");
    assert(f);
    char first[64] = {0};
    assert(fgets(first, sizeof first, f) && first[0] == '#');
    fclose(f);
    assert(countLines(path, "# window ") == 1 && countLines(path, "window\tstart_ns") == 1);
    rows = countLines(path, "0\t");
    assert(rows == 2);   // both launches of this window
  }
  {   // a second window appends: a run that folds several inputs must keep them all
    prof::Window trace;
    prof::tracePath = path;
    trace.start();
    slowJob<<<dim3(5, 1, 1), dim3(64, 1), 0, a>>>(v, 1000);
    trace.stop(1);
    assert(prof::launches.size() == 1 && prof::launches[0].gridX == 5);
    assert(countLines(path, "# window ") == 2);              // both window headers
    assert(countLines(path, "window\tstart_ns") == 1);        // one column header only
    assert(countLines(path, "0\t") == rows);                  // window 0's rows survived
    assert(countLines(path, "1\t") == 1);                     // and window 1 is there
  }
  {   // with no path the records are not kept at all
    prof::Window trace;
    prof::tracePath = nullptr;
    trace.start();
    assert(prof::launches.empty());
    nextJob<<<1, 1, 0, a>>>(v);
    trace.stop(1);
    assert(prof::launches.empty());
  }
  CK(cudaStreamDestroy(a));
  CK(cudaStreamDestroy(b));
  CK(cudaFree(v));
}

int main(int argc, char** argv) {
  prof::init();
  nextRecord = prof::getNextRecord;
  prof::getNextRecord = countRecord;
  int* value;
  CK(cudaMalloc(&value, sizeof(int)));
  CK(cudaMemset(value, 0, sizeof(int)));
  outside(value);
  {
    prof::Window trace;
    trace.start();
    firstJob<<<1, 1>>>(value);
    drain();
    trace.start();  // A retry of group zero must keep the earlier records.
    firstJob<<<1, 1>>>(value);
    trace.stop(1);
    checkReport("firstJob", 2);
    outside(value);
    trace.start();  // A second window without a second init.
    nextJob<<<1, 1>>>(value);
    trace.stop(1);
    checkReport("nextJob", 1);
  }
  struct Cancelled {};
  try {
    prof::init();
    prof::Window trace;
    trace.start();
    firstJob<<<1, 1>>>(value);
    drain();
    throw Cancelled{};
  } catch (const Cancelled&) {}
  outside(value);
  prof::init();
  prof::Window trace;
  trace.start();
  nextJob<<<1, 1>>>(value);
  trace.stop(1);
  checkReport("nextJob", 1);
  outside(value);
  int result;
  CK(cudaMemcpy(&result, value, sizeof(int), cudaMemcpyDeviceToHost));
  CK(cudaFree(value));
  assert(result == 17 && delivered.load() == 5);
  traceKeepsStreams(argc > 1 ? argv[1] : "/tmp/profile_window_test_trace.tsv");
  puts("profile_window_test: ok");
}
