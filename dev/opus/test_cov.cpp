// Standalone host regression for AF3_COV sidecar validation in af3/src/common.cuh.
// Extracts covSites() and covRound() verbatim via dev/opus/test_cov.py.
#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <functional>
#include <limits>
#include <map>
#include <stdexcept>
#include <string>
#include <vector>
#include <sys/wait.h>
#include <unistd.h>

using half = uint16_t;
using cudaStream_t = void*;
constexpr int cudaMemcpyHostToDevice = 0;
static int allocations = 0, uploads = 0, launches = 0;
static std::vector<char> uploaded;
template <class T> int cudaMalloc(T** p, size_t n) {
  ++allocations; *p = static_cast<T*>(std::malloc(n)); return *p ? 0 : 1;
}
template <class T> int cudaMallocAsync(T** p, size_t n, cudaStream_t) { return cudaMalloc(p, n); }
int cudaFreeAsync(void* p, cudaStream_t) { std::free(p); return 0; }
int cudaMemcpy(void* dst, const void* src, size_t n, int) {
  ++uploads; uploaded.assign(static_cast<const char*>(src), static_cast<const char*>(src) + n);
  std::memcpy(dst, src, n); return 0;
}
void covRoundK(const half*, half*, size_t, size_t, int, int, const char*, float, int) { ++launches; }
static bool approx = true, hopper = true;
namespace lfmath { bool allowApprox2() { return approx; } }
namespace fl90 { bool PV_HACC_OFF = false, PV_HACC_HOLD = false; }
bool fp8TriHopper() { return hopper; }
void checkCuda(int code) { if (code) { std::fputs("TEST: CUDA stub allocation failed\n", stderr); _exit(2); } }
#define CK(call) checkCuda(call)
#include "cov-source.inc"

void require(bool ok, const char* message) { if (!ok) throw std::runtime_error(message); }
struct Record {
  std::string id = "dtq.0";
  unsigned K = 1;
  std::vector<float> h = std::vector<float>(1 + COV_R, 0.f);
  Record() { h[0] = 2.f; }
};
static std::string fixture;
void writeFile(const std::vector<Record>& records, const char* magic = "AF3COV01", int count = -1) {
  FILE* f = std::fopen(fixture.c_str(), "wb"); require(f != nullptr, "fixture open");
  const unsigned n = count < 0 ? (unsigned)records.size() : (unsigned)count;
  require(std::fwrite(magic, 1, 8, f) == 8 && std::fwrite(&n, 4, 1, f) == 1, "fixture header");
  for (const auto& r : records) {
    char id[16] = {}; std::memcpy(id, r.id.data(), std::min(r.id.size(), sizeof(id)));
    require(std::fwrite(id, 1, 16, f) == 16 && std::fwrite(&r.K, 4, 1, f) == 1, "fixture record");
    require(std::fwrite(r.h.data(), 4, r.h.size(), f) == r.h.size(), "fixture payload");
  }
  require(std::fclose(f) == 0, "fixture close");
}
template <class T> T field(size_t offset) {
  require(offset + sizeof(T) <= uploaded.size(), "upload size");
  T value; std::memcpy(&value, uploaded.data() + offset, sizeof(T)); return value;
}
void roundSite(int K = 1) {
  half w = 0; CovTmp tmp;
  require(covRound(tmp, "dtq.", 0, &w, 1, K, K, 1, 1.f, 2, nullptr) == tmp.p, "rounded pointer");
}
static int passed = 0, failed = 0;
void run(const char* name, bool reject, const std::function<void()>& fn, const char* diagnostic = "AF3_COV:") {
  int pipes[2]; require(pipe(pipes) == 0, "pipe"); std::fflush(nullptr);
  const pid_t child = fork(); require(child >= 0, "fork");
  if (child == 0) {
    close(pipes[0]);
    if (dup2(pipes[1], STDERR_FILENO) < 0) _exit(2);
    close(pipes[1]);
    setenv("AF3_COV", fixture.c_str(), 1);
    try { fn(); std::fflush(nullptr); _exit(0); }
    catch (const std::exception& e) { std::fprintf(stderr, "TEST: %s\n", e.what()); _exit(2); }
  }
  close(pipes[1]); std::string errors; char buf[1024]; ssize_t n;
  while ((n = read(pipes[0], buf, sizeof(buf))) > 0) errors.append(buf, (size_t)n);
  close(pipes[0]); int status = 0; require(waitpid(child, &status, 0) == child, "waitpid");
  const bool ok = WIFEXITED(status) && WEXITSTATUS(status) == (reject ? 1 : 0) &&
                  (!reject || errors.find(diagnostic) != std::string::npos);
  std::printf("%s %s\n", ok ? "PASS" : "FAIL", name);
  if (ok) ++passed; else { ++failed; if (!errors.empty()) std::fputs(errors.c_str(), stdout); }
}

int main(int argc, char** argv) {
  if (argc != 2) { std::fprintf(stderr, "usage: test_cov BUILD_DIR\n"); return 2; }
  fixture = std::string(argv[1]) + "/fixture.bin";
  const float nan = std::numeric_limits<float>::quiet_NaN(), inf = std::numeric_limits<float>::infinity();

  run("AF3_COV unset", false, [] {
    unsetenv("AF3_COV"); require(!covOn(), "disabled");
    half w = 0; CovTmp tmp; require(covRound(tmp, "dtq.", 0, &w, 1, 1, 1, 1, 1.f, 2, nullptr) == &w, "passthrough");
    require(allocations == 0 && uploads == 0 && launches == 0, "disabled CUDA calls");
  });
  run("empty AF3_COV value", false, [] { setenv("AF3_COV", "", 1); require(!covOn(), "empty env"); });
  run("empty statistics file", false, [] { writeFile({}); require(!covOn(), "empty map"); });
  run("positive D, zero L; cached setup", false, [] {
    writeFile({Record{}}); roundSite();
    require(uploads == 1 && launches == 1 && field<int>(0) == 0, "first setup");
    for (int r = 0; r < COV_R; ++r) require(field<float>(4 + (COV_R + r) * 4) == 0.f, "zero G");
    const auto first = uploaded; roundSite();
    require(uploads == 1 && launches == 2 && uploaded == first, "cache reuse");
  });
  run("zero D (dead channel) accepted and zeroed by covRound", false, [] {
    Record r; r.h[0] = 0.f; writeFile({r}); roundSite();
    for (int j = 0; j < COV_R; ++j) require(field<float>(4 + (COV_R + j) * 4) == 0.f, "dead channel zero G");
  });
  run("positive subnormal D", false, [] {
    Record r; r.h[0] = std::numeric_limits<float>::denorm_min(); writeFile({r}); roundSite();
    require(field<float>(4 + COV_R * 4) == 0.f, "subnormal D is positive and finite");
  });
  run("signed L; analytic rank-one G", false, [] {
    Record rec; rec.h[1] = -2.f; rec.h[2] = 3.f; writeFile({rec}); roundSite();
    require(field<float>(4 + COV_R * 4) == (float)(-2. / 15.), "G[0]");
    require(field<float>(4 + (COV_R + 1) * 4) == (float)(3. / 15.), "G[1]");
    for (int r = 2; r < COV_R; ++r) require(field<float>(4 + (COV_R + r) * 4) == 0.f, "G tail");
  });
  run("two channels; sorted order and analytic update", false, [] {
    Record rec; rec.K = 2; rec.h.assign(2 * (1 + COV_R), 0.f);
    rec.h[0] = 2.f; rec.h[1] = 3.f; rec.h[2] = 1.f; rec.h[2 + COV_R] = 2.f;
    writeFile({rec}); roundSite(2);
    require(field<int>(0) == 1 && field<int>(4) == 0, "descending order");
    const size_t g = 8 + 2 * COV_R * 4;
    require(std::fabs(field<float>(g) - 4.f / 17.f) < 1e-7f, "updated G");
    require(field<float>(g + COV_R * 4) == (float)(1. / 3.), "first G");
  });
  run("full 16-byte IDs and distinct sites", false, [] {
    Record a, b; a.id = "abcdefghijklmnop"; b.id = "tin.1"; writeFile({a, b});
    require(covSites().size() == 2 && covSites().count(a.id) == 1, "IDs");
  });
  run("missing site / K mismatch / disabled mode passthrough", false, [] {
    writeFile({Record{}}); half w = 0; CovTmp tmp;
    require(covRound(tmp, "tin.", 0, &w, 1, 1, 1, 1, 1.f, 2, nullptr) == &w, "missing");
    require(covRound(tmp, "dtq.", 0, &w, 1, 2, 2, 1, 1.f, 2, nullptr) == &w, "K mismatch");
    approx = false;
    require(covRound(tmp, "dtq.", 0, &w, 1, 1, 1, 1, 1.f, 2, nullptr) == &w, "disabled mode");
    require(allocations == 0 && uploads == 0 && launches == 0, "passthrough CUDA calls");
  });
  for (const auto& item : std::vector<std::pair<const char*, float>>{
         {"negative D", -1.f}, {"NaN D", nan}, {"positive infinity D", inf}, {"negative infinity D", -inf}}) {
    run(item.first, true, [value = item.second] { Record r; r.h[0] = value; writeFile({r}); (void)covSites(); });
  }
  run("K=2 negative second D", true, [] {
    Record r; r.K = 2; r.h.assign(2 * (1 + COV_R), 0.f); r.h[0] = 1.f; r.h[1] = -0.5f;
    writeFile({r}); (void)covSites();
  });
  for (const auto& item : std::vector<std::pair<const char*, float>>{
         {"NaN L", nan}, {"positive infinity L", inf}, {"negative infinity L", -inf}}) {
    run(item.first, true, [value = item.second] { Record r; r.h.back() = value; writeFile({r}); (void)covSites(); });
  }
  run("second record NaN L", true, [nan] {
    Record a, b; b.id = "dto.0"; b.h.back() = nan; writeFile({a, b}); (void)covSites();
  });
  run("empty ID", true, [] { Record r; r.id = ""; writeFile({r}); (void)covSites(); });
  run("leading NUL ID", true, [] { Record r; r.id = std::string("\0dtq.0", 6); writeFile({r}); (void)covSites(); });
  run("duplicate ID", true, [] { Record r; writeFile({r, r}); (void)covSites(); });
  run("duplicate ID with changed K", true, [] {
    Record a, b; b.K = 2; b.h.assign(2 * (1 + COV_R), 1.f); writeFile({a, b}); (void)covSites();
  });
  run("duplicate C-string ID with different padding", true, [] {
    Record a, b; b.id = std::string("dtq.0\0x", 7); writeFile({a, b}); (void)covSites();
  });
  run("bad magic", true, [] { writeFile({}, "NOTCOV00"); (void)covSites(); });
  run("excessive count", true, [] { writeFile({}, "AF3COV01", 4097); (void)covSites(); });
  run("missing record", true, [] { writeFile({}, "AF3COV01", 1); (void)covSites(); });
  run("zero K", true, [] { Record r; r.K = 0; writeFile({r}); (void)covSites(); });
  run("excessive K", true, [] { Record r; r.K = 4097; writeFile({r}); (void)covSites(); });
  run("truncated payload", true, [] { Record r; r.h.pop_back(); writeFile({r}); (void)covSites(); });

  std::remove(fixture.c_str());
  std::printf("%d passed, %d failed\n", passed, failed);
  return failed ? 1 : 0;
}
