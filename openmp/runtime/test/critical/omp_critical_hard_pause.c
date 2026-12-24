// RUN: %libomp-compile-and-run
// The locks of each kind: tas is a direct lock, which the name holds itself;
// the others are indirect, which the runtime allocates.
// RUN: env KMP_LOCK_KIND=tas %libomp-run
// RUN: env KMP_LOCK_KIND=ticket %libomp-run
// RUN: env KMP_LOCK_KIND=queuing %libomp-run
// RUN: env KMP_LOCK_KIND=drdpa %libomp-run
// A reduction that takes the critical section of its reduction name.
// RUN: env KMP_FORCE_REDUCTION=critical %libomp-run
// The hard pause that also stops the tool.
// RUN: %libomp-compile -DPAUSE_KIND=omp_pause_stop_tool && %libomp-run

// The runtime makes the lock of a critical construct, and of a reduction, the
// first time that the program needs it and keeps it in the construct's name,
// which the program cannot reset. After omp_pause_resource_all(omp_pause_hard)
// the same constructs must work again.

#include <omp.h>
#include <stdio.h>

#define N 4

#ifndef PAUSE_KIND
#define PAUSE_KIND omp_pause_hard
#endif

static int failures;

static void check(int found, int expected, const char *what, int round) {
  if (found != expected) {
    printf("failed: round %d: %s: found %d, expected %d\n", round, what, found,
           expected);
    ++failures;
  }
}

// Not inlined: a hard pause leaves stale the gtid that a function asked for
// before it.
__attribute__((noinline)) static int unnamed_critical(void) {
  int count = 0;
#pragma omp parallel num_threads(N)
  {
#pragma omp critical
    ++count;
  }
  return count;
}

__attribute__((noinline)) static int named_critical(void) {
  int count = 0;
#pragma omp parallel num_threads(N)
  {
#pragma omp critical(omp_critical_hard_pause_name)
    ++count;
  }
  return count;
}

__attribute__((noinline)) static int reduction(void) {
  int sum = 0;
#pragma omp parallel num_threads(N) reduction(+ : sum)
  sum += 1;
  return sum;
}

__attribute__((noinline)) static void run(int round) {
  check(unnamed_critical(), N, "an unnamed critical construct", round);
  check(named_critical(), N, "a named critical construct", round);
  check(reduction(), N, "a reduction", round);
}

int main(void) {
  omp_set_dynamic(0);
  for (int round = 0; round < 3; ++round) {
    run(round);
    check(omp_pause_resource_all(PAUSE_KIND), 0, "the hard pause", round);
  }
  run(3);
  if (failures) {
    printf("failed: %d checks\n", failures);
    return 1;
  }
  printf("passed\n");
  return 0;
}
