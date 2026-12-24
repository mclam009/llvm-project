// RUN: %libomp-cxx-compile -fnoopenmp-use-tls && %libomp-run
// -fnoopenmp-use-tls is Clang's.
// UNSUPPORTED: gcc
// Clang's default, a native thread-local variable, must pass the same checks.
// RUN: %libomp-cxx-compile-and-run

// With -fnoopenmp-use-tls (and with Flang), libomp keeps the threadprivate
// copies in __kmpc_threadprivate_cached's caches, one slot per gtid. A thread
// that takes the gtid of a root thread that has ended must get a new copy, made
// by the constructor, and not the ended root's.

#include <omp.h>

#include <atomic>
#include <cstdio>
#include <thread>

extern "C" int __kmpc_global_thread_num(void *loc);

static std::atomic<int> constructed{0};

struct counted {
  counted() { constructed.fetch_add(1); }
  counted(const counted &other) : value(other.value) {
    constructed.fetch_add(1);
  }
  int value = -1;
};

counted tp;
#pragma omp threadprivate(tp)

static int failures;

static void check(bool ok, const char *what, int found, int expected) {
  if (!ok) {
    std::printf("failed: %s: found %d, expected %d\n", what, found, expected);
    ++failures;
  }
}

// A new thread becomes a root when it uses tp; it stores `store` and ends.
static int run_root(int store, int &gtid) {
  int found = 0;
  std::thread([&] {
    found = tp.value;
    tp.value = store;
    gtid = __kmpc_global_thread_num(nullptr);
  }).join();
  return found;
}

int main() {
  omp_set_dynamic(0);
  tp.value = 5; // registers the initial thread, whose copy is tp itself

  int first_gtid = -1, second_gtid = -1;
  int found = run_root(999, first_gtid);
  check(found == -1, "first root", found, -1);
  found = run_root(0, second_gtid);
  check(found == -1, "second root, after the first ended", found, -1);
  // The checks are void unless the second root took the first root's gtid.
  check(second_gtid == first_gtid, "second root's gtid", second_gtid,
        first_gtid);

  int found_sum = 0, ranks = 0, dead_gtid_rank = 0;
#pragma omp parallel num_threads(4) reduction(+ : found_sum, ranks)            \
    reduction(max : dead_gtid_rank)
  {
    if (omp_get_thread_num() != 0) {
      found_sum += tp.value;
      tp.value = 1000;
      ++ranks;
      if (__kmpc_global_thread_num(nullptr) == first_gtid)
        dead_gtid_rank = omp_get_thread_num();
    }
  }
  check(ranks == 3, "workers of a team of four", ranks, 3);
  check(found_sum == -3, "the workers' sum, after both roots ended", found_sum,
        -3);
  check(dead_gtid_rank != 0, "a worker took the roots' gtid", dead_gtid_rank,
        1);

  if (failures) {
    std::printf("failed: %d checks\n", failures);
    return 1;
  }
  std::printf("passed\n");
  return 0;
}
