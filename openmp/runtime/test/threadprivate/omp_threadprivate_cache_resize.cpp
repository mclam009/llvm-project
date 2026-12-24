// RUN: %libomp-cxx-compile -fnoopenmp-use-tls && \
// RUN:   env KMP_DEVICE_THREAD_LIMIT=8 %libomp-run
// -fnoopenmp-use-tls is Clang's.
// UNSUPPORTED: gcc

// With -fnoopenmp-use-tls (and with Flang), libomp keeps the threadprivate
// copies itself, in caches with one slot per gtid. With
// KMP_DEVICE_THREAD_LIMIT=8 the caches start with 8 slots, and the ninth root
// that is alive at once makes libomp replace them with larger ones, while the
// old ones stay in use. When the roots end, their slots must be cleared in the
// old caches and the new ones alike, without writing past the end of an old
// one, so that the roots that take the same gtids later, and the workers of a
// team, find copies of their own.

#include <omp.h>

#include <atomic>
#include <cstddef>
#include <cstdio>
#include <thread>
#include <vector>

extern "C" int __kmpc_global_thread_num(void *loc);
extern "C" void *__kmpc_threadprivate_cached(void *loc, int gtid, void *data,
                                             size_t size, void ***cache);

static std::atomic<int> constructed{0};
static std::atomic<int> destroyed{0};

struct counted {
  counted() { constructed.fetch_add(1); }
  counted(const counted &other) : value(other.value) {
    constructed.fetch_add(1);
  }
  ~counted() { destroyed.fetch_add(1); }
  int value = -1;
};

counted tp;
#pragma omp threadprivate(tp)
int pod = 42;
#pragma omp threadprivate(pod)

static int failures;

static void check(bool ok, const char *what, int found, int expected) {
  if (!ok) {
    std::printf("failed: %s: found %d, expected %d\n", what, found, expected);
    ++failures;
  }
}

__attribute__((noinline)) static void exchange(int value, int &found,
                                               int &pod_found) {
  found = tp.value;
  tp.value = value;
  pod_found = pod;
  pod = value;
}

// n roots, which take gtids in turn and are all alive at once before they end.
static void roots(const char *name, int n) {
  std::vector<int> found(n), pod_found(n), gtid(n);
  std::atomic<int> turn{0}, done{0};
  std::vector<std::thread> threads;
  for (int i = 0; i < n; ++i)
    threads.emplace_back([&, i] {
      while (turn.load() != i)
        std::this_thread::yield();
      gtid[i] = __kmpc_global_thread_num(nullptr); // registers the root
      exchange(100 + gtid[i], found[i], pod_found[i]);
      turn.store(i + 1);
      done.fetch_add(1);
      while (done.load() < n)
        std::this_thread::yield();
    });
  for (std::thread &thread : threads)
    thread.join();
  for (int i = 0; i < n; ++i) {
    if (found[i] != -1 || pod_found[i] != 42)
      std::printf("%s: the root with gtid %d found %d and %d\n", name, gtid[i],
                  found[i], pod_found[i]);
    check(found[i] == -1, "a root's copy", found[i], -1);
    check(pod_found[i] == 42, "a root's pod", pod_found[i], 42);
  }
  check(gtid[n - 1] >= 8, "the last root's gtid (at least 8)", gtid[n - 1], 8);
}

static int marker;
static void **marker_cache;

int main() {
  omp_set_dynamic(0);
  int found, pod_found;
  exchange(5, found, pod_found);
  // A cache of this test's own, which shows the resize: it moves marker_cache.
  __kmpc_threadprivate_cached(nullptr, __kmpc_global_thread_num(nullptr),
                              &marker, sizeof marker, &marker_cache);
  void **const first_cache = marker_cache;
  const int built = constructed.load();

  roots("first roots", 12);
  check(marker_cache != first_cache, "the caches were replaced", 0, 1);
  check(destroyed.load() == 12, "destructions after the first roots ended",
        destroyed.load(), 12);
  roots("second roots", 12);
  check(destroyed.load() == 24, "destructions after the second roots ended",
        destroyed.load(), 24);

  int bad = 0;
#pragma omp parallel num_threads(8) reduction(+ : bad)
  {
    if (omp_get_thread_num() != 0 && (tp.value != -1 || pod != 42))
      ++bad;
  }
  check(bad == 0, "workers of a team that found a dead root's values", bad, 0);
  check(constructed.load() - built == 31, "constructions",
        constructed.load() - built, 31);

  if (failures) {
    std::printf("failed: %d checks\n", failures);
    return 1;
  }
  std::printf("passed\n");
  return 0;
}
