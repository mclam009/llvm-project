// RUN: %libomp-cxx-compile -fnoopenmp-use-tls && %libomp-run
// -fnoopenmp-use-tls is Clang's.
// UNSUPPORTED: gcc
// Clang's default, a native thread-local variable, must pass the same checks.
// RUN: %libomp-cxx-compile-and-run

// The compiler registers a threadprivate variable's constructor and destructor
// once, at static initialization (__kmpc_threadprivate_register). When libomp
// keeps the copies itself (-fnoopenmp-use-tls, Flang), the copies that the
// workers of a team make after the initial thread's hard pause must still be
// made by the constructor, and destroyed by the destructor when the next hard
// pause ends the workers. A variable without a constructor must still start
// from its initial value, not from the primary thread's value at the pause.

#include <omp.h>

#include <atomic>
#include <cstdio>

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

// The sums of what ranks 1 to 3 of a team of four find in tp and in pod. Not
// inlined, like set_primary: Clang asks for the gtid once per function, and a
// hard pause leaves the gtid of the function that paused stale.
__attribute__((noinline)) static int workers_find(int &pod_sum) {
  int found_sum = 0, ranks = 0;
  pod_sum = 0;
#pragma omp parallel num_threads(4) reduction(+ : found_sum, pod_sum, ranks)
  {
    if (omp_get_thread_num() != 0) {
      found_sum += tp.value;
      tp.value = 1000 + omp_get_thread_num();
      pod_sum += pod;
      pod = 2000 + omp_get_thread_num();
      ++ranks;
    }
  }
  check(ranks == 3, "workers of a team of four", ranks, 3);
  return found_sum;
}

__attribute__((noinline)) static void set_primary(int value) {
  tp.value = value;
  pod = value;
}

int main() {
  omp_set_dynamic(0);
  set_primary(5);

  int pod_sum = 0;
  int found = workers_find(pod_sum);
  check(found == -3, "the workers' sum before the pause", found, -3);
  check(pod_sum == 126, "the workers' pod sum before the pause", pod_sum, 126);
  int built = constructed.load();
  set_primary(6);
  int status = omp_pause_resource_all(omp_pause_hard);
  check(status == 0, "first hard pause", status, 0);
  check(destroyed.load() == 3, "destructions by the first pause",
        destroyed.load(), 3);

  // The workers' copies are new, made by the constructor, not copies of the
  // primary thread's object (6 each), and pod's start from 42 again.
  found = workers_find(pod_sum);
  check(found == -3, "the workers' sum after the pause", found, -3);
  check(pod_sum == 126, "the workers' pod sum after the pause", pod_sum, 126);
  check(constructed.load() - built == 3, "constructions after the pause",
        constructed.load() - built, 3);
  status = omp_pause_resource_all(omp_pause_hard);
  check(status == 0, "second hard pause", status, 0);
  check(destroyed.load() == 6, "destructions after the second pause",
        destroyed.load(), 6);

  if (failures) {
    std::printf("failed: %d checks\n", failures);
    return 1;
  }
  std::printf("passed\n");
  return 0;
}
