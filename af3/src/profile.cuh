// --profile: CUPTI's activity API records every kernel's start and end on the device; a table
// of summed time by name and the fraction of the first-to-last span covered by at least one recorded kernel.
// CUPTI is LOADED when --profile asks for it (dlopen), never linked: a fold needs no CUPTI, and a prebuilt binary
// (the wheel) must not depend on a library only the profiler reads.
#pragma once
#include <cupti.h>
#include <cxxabi.h>
#include <dlfcn.h>
#include <map>
#include <memory>
#include <mutex>
#include <string>
#include <string_view>
#include <vector>

namespace prof {
inline CUptiResult (*getNextRecord)(uint8_t*, size_t, CUpti_Activity**) = nullptr;
inline CUptiResult (*registerCallbacks)(CUpti_BuffersCallbackRequestFunc, CUpti_BuffersCallbackCompleteFunc) = nullptr;
inline CUptiResult (*enable)(CUpti_ActivityKind) = nullptr;
inline CUptiResult (*disable)(CUpti_ActivityKind) = nullptr;
inline CUptiResult (*flushAll)(uint32_t) = nullptr;
inline std::map<std::string, std::pair<double, int>> byName;   // name -> (ns, calls)
inline std::vector<std::pair<uint64_t, uint64_t>> intervals;
// --profile-trace: one record a launch, kept only when the flag named a file, so
// the default --profile carries no extra state and does no extra work.
// Overloads share a short name, and so share a name pointer, as byName does.
inline const char* tracePath = nullptr;
inline int traceWindows = 0;        // windows already written to tracePath, so later ones append
struct Launch {
  uint64_t start, end, graphNodeId;
  const std::string* name;            // owned by byName, which outlives this vector
  uint32_t stream, device, context, graphId;
  // All three extents of each: a launch whose grid or block is 2-D or 3-D has no
  // single "width", so gridX alone would understate the CTA count and the block size.
  int32_t gridX, gridY, gridZ, blockX, blockY, blockZ;
};
inline std::vector<Launch> launches;
inline double summed = 0;
inline size_t untimed = 0;
inline CUptiResult (*getDropped)(CUcontext, uint32_t, size_t*) = nullptr;
inline std::mutex records;
inline bool on = false, partial = false;
inline void CUPTIAPI bufferRequested(uint8_t** buffer, size_t* size, size_t* maxRecords) {
  *size = 8 << 20; *buffer = (uint8_t*)aligned_alloc(8, *size); *maxRecords = 0;
}
inline std::string shortName(const char* mangled) {
  int status = 0;
  std::unique_ptr<char, void (*)(void*)> d(abi::__cxa_demangle(mangled, nullptr, nullptr, &status), std::free);
  std::string n = status == 0 ? d.get() : mangled;
  size_t p = n.find('(');            // drop the argument list; keep template arguments
  return p == std::string::npos ? n : n.substr(0, p);
}
inline void CUPTIAPI bufferCompleted(CUcontext, uint32_t, uint8_t* buffer, size_t, size_t validSize) {
  std::lock_guard<std::mutex> lock(records);
  // Demangle once per distinct symbol in this buffer. Own the keys since CUPTI
  // supplies the strings. Overloads can share a short name and hence a counter.
  std::map<std::string, decltype(byName)::value_type*, std::less<>> counters;
  CUpti_Activity* record = nullptr;
  CUptiResult status;
  while ((status = getNextRecord(buffer, validSize, &record)) == CUPTI_SUCCESS) {
    if (record->kind == CUPTI_ACTIVITY_KIND_CONCURRENT_KERNEL || record->kind == CUPTI_ACTIVITY_KIND_KERNEL) {
      auto* k = (CUpti_ActivityKernel5*)record;
      if (!on) continue;
      const std::string_view symbol(k->name);
      auto it = counters.find(symbol);
      if (it == counters.end()) it = counters.emplace(symbol, &*byName.try_emplace(shortName(k->name)).first).first;
      auto& e = it->second->second;
      ++e.second;
      // CUPTI uses (0, 0) for an unavailable timestamp. Count the call without extending the span.
      const uint64_t start = k->start, end = k->end;
      if (!end || end < start) { ++untimed; continue; }
      const double ns = (double)(end - start);
      e.first += ns; summed += ns;
      intervals.emplace_back(start, end);
      if (tracePath)
        launches.push_back({start, end, k->graphNodeId, &it->second->first,
                            k->streamId, k->deviceId, k->contextId, k->graphId,
                            k->gridX, k->gridY, k->gridZ, k->blockX, k->blockY, k->blockZ});
    }
  }
  if (on && status != CUPTI_ERROR_MAX_LIMIT_REACHED) partial = true;
  free(buffer);
}
inline void registerActivity() {
  // the CUPTI of the toolkit this was compiled with (12 here, 13 on Colab): its activity records are read through that
  // toolkit's own struct layouts, which another major version need not keep
  const std::string name = "libcupti.so." + std::to_string(CUDART_VERSION / 1000);
  void* lib = dlopen(name.c_str(), RTLD_NOW | RTLD_GLOBAL);
  if (!lib) lib = dlopen("libcupti.so", RTLD_NOW | RTLD_GLOBAL);
  if (!lib) { fprintf(stderr, "--profile needs CUPTI (%s, the CUDA toolkit's extras/CUPTI/lib64): %s\n", name.c_str(), dlerror()); lfExit(1); }
  getNextRecord = (decltype(getNextRecord))dlsym(lib, "cuptiActivityGetNextRecord");
  registerCallbacks = (decltype(registerCallbacks))dlsym(lib, "cuptiActivityRegisterCallbacks");
  enable = (decltype(enable))dlsym(lib, "cuptiActivityEnable");
  disable = (decltype(disable))dlsym(lib, "cuptiActivityDisable");
  flushAll = (decltype(flushAll))dlsym(lib, "cuptiActivityFlushAll");
  getDropped = (decltype(getDropped))dlsym(lib, "cuptiActivityGetNumDroppedRecords");
  if (!getNextRecord || !registerCallbacks || !enable || !disable || !flushAll) { fprintf(stderr, "--profile: this CUPTI lacks the activity API\n"); lfExit(1); }
  if (registerCallbacks(bufferRequested, bufferCompleted) != CUPTI_SUCCESS) {
    fprintf(stderr, "--profile: CUPTI callback registration failed\n"); lfExit(1);
  }
}
inline void init() {
  static std::once_flag once;
  std::call_once(once, registerActivity);
}

// The callers profile one region at a time. Ignoring a callback does not stop
// CUPTI from tracing the rest of the process, including later unprofiled --serve jobs.
struct Window {
  Window() = default;
  Window(const Window&) = delete;
  Window& operator=(const Window&) = delete;
  ~Window() { if (active) close(); }  // also on early return or a recoverable job error

  void start() {
    if (active) return;  // group zero can be retried
    // Never hold records across a CUPTI call that can deliver buffers.
    // Flush a previous aborted request and reset the drop counter while off.
    bool failed = flushAll(0) != CUPTI_SUCCESS;
    size_t ignored = 0;
    if (getDropped && getDropped(nullptr, 0, &ignored) != CUPTI_SUCCESS) failed = true;
    if (enable(CUPTI_ACTIVITY_KIND_CONCURRENT_KERNEL) != CUPTI_SUCCESS) {
      fprintf(stderr, "--profile: CUPTI kernel tracing failed to start\n"); lfExit(1);
    }
    std::lock_guard<std::mutex> lock(records);
    byName.clear(); intervals.clear(); summed = 0; untimed = 0; partial = failed;
    launches.clear();   // no cached name pointer outlives byName
    on = active = true;
  }
  void stop(int top = 25);

 private:
  bool active = false;
  void close() {
    if (disable(CUPTI_ACTIVITY_KIND_CONCURRENT_KERNEL) != CUPTI_SUCCESS) {
      fprintf(stderr, "--profile: CUPTI kernel tracing failed to stop\n"); lfExit(1);
    }
    std::lock_guard<std::mutex> lock(records);
    on = active = false;
  }
};
inline void Window::stop(int top) {
  if (!active) return;
  CK(cudaDeviceSynchronize());
  const bool failed = flushAll(0) != CUPTI_SUCCESS;
  close();
  if (failed) partial = true;
  size_t dropped = 0;
  if (getDropped && getDropped(nullptr, 0, &dropped) != CUPTI_SUCCESS) partial = true;
  if (partial) fprintf(stderr, "--profile: partial trace due to a CUPTI activity error\n");
  if (dropped) fprintf(stderr, "--profile: partial trace, CUPTI dropped %zu activity records\n", dropped);
  if (tracePath) {
    // A trace with holes would misstate what overlapped, so an incomplete one is refused
    // rather than written: dropped records do not set partial, so both are checked.
    if (partial || dropped) {
      fprintf(stderr, "--profile-trace: no trace written, the recording is incomplete\n");
    } else {
      // A run can profile more than one window (--affinity and --batch fold several
      // inputs, each in its own window), so the first window starts the file and the
      // rest append a window of their own: truncating here would leave only the last.
      // Each window carries its own origin, since each is timed from its own first launch.
      FILE* f = fopen(tracePath, traceWindows ? "a" : "w");
      if (!f) { fprintf(stderr, "--profile-trace: cannot write %s\n", tracePath); lfExit(1); }
      std::sort(launches.begin(), launches.end(), [](const Launch& a, const Launch& b) {
        return a.start != b.start ? a.start < b.start : a.end < b.end;
      });
      const uint64_t t0 = launches.empty() ? 0 : launches.front().start;
      fprintf(f, "# window %d, launches %zu, untimed %zu, origin_ns %llu\n", traceWindows,
              launches.size(), untimed, (unsigned long long)t0);
      if (!traceWindows)
        fprintf(f, "window\tstart_ns\tend_ns\tdur_ns\tdevice\tcontext\tstream\tgrid_x\tgrid_y\tgrid_z\tblock_x\tblock_y\tblock_z\tgraph\tgraph_node\tkernel\n");
      for (const Launch& v : launches)
        fprintf(f, "%d\t%llu\t%llu\t%llu\t%u\t%u\t%u\t%d\t%d\t%d\t%d\t%d\t%d\t%u\t%llu\t%s\n",
                traceWindows,
                (unsigned long long)(v.start - t0), (unsigned long long)(v.end - t0),
                (unsigned long long)(v.end - v.start), v.device, v.context, v.stream,
                v.gridX, v.gridY, v.gridZ, v.blockX, v.blockY, v.blockZ,
                v.graphId, (unsigned long long)v.graphNodeId, v.name->c_str());
      if (ferror(f) || fclose(f)) { fprintf(stderr, "--profile-trace: cannot write %s\n", tracePath); lfExit(1); }
      fprintf(stderr, "--profile-trace: %zu launches written to %s (window %d)\n",
              launches.size(), tracePath, traceWindows);
      ++traceWindows;
    }
  }
  std::vector<std::pair<std::string, std::pair<double, int>>> rows(byName.begin(), byName.end());
  std::sort(rows.begin(), rows.end(), [](auto& a, auto& b) { return a.second.first > b.second.first; });
  // Records can arrive out of order. Count overlap once for busy time, once per kernel for the table.
  std::sort(intervals.begin(), intervals.end());
  uint64_t covered = 0, last = 0;
  for (auto [start, end] : intervals) if (end > last) {
    covered += end - std::max(last, start);
    last = end;
  }
  const double span = intervals.empty() ? 0 : (double)(last - intervals.front().first);
  if (rows.empty()) fprintf(stderr, "--profile: no kernel records received\n");
  if (untimed) fprintf(stderr, "--profile: skipped timing for %zu kernel calls without valid timestamps\n", untimed);
  if (span)
    printf("GPU kernel time %.1f ms over a %.1f ms span (%.0f%% busy):\n", summed / 1e6, span / 1e6, 100. * covered / span);
  else
    printf("GPU kernel time %.1f ms (coverage unavailable):\n", summed / 1e6);
  for (int i = 0; i < (int)rows.size() && i < top; ++i)
    printf("  %8.2f ms %5.1f%% %7d  %s\n", rows[i].second.first / 1e6, summed ? 100 * rows[i].second.first / summed : 0.,
           rows[i].second.second, rows[i].first.substr(0, 90).c_str());
}
}  // namespace prof
