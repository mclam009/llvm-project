// clang-format off
// RUN: %libomp-compile-and-run | FileCheck %s
// REQUIRES: ompt
// clang-format on

// ompt_finalize_tool ends the runtime, which starts again when the program
// uses OpenMP afterwards. A critical construct, a reduction and an omp_lock_t
// that the program used before must then still work: the critical construct's
// name and the lock refer to the runtime's locks.
#include "callback.h"
#include "omp_testsuite.h"

static omp_lock_t lock;

static int run(void) {
  int count = 0, locked = 0, sum = 0;
#pragma omp parallel num_threads(2) reduction(+ : sum)
  {
#pragma omp critical
    ++count;
    omp_set_lock(&lock);
    ++locked;
    omp_unset_lock(&lock);
    sum += 1;
  }
  printf("critical %d, lock %d, reduction %d\n", count, locked, sum);
  return count == 2 && locked == 2 && sum == 2;
}

int main() {
  omp_init_lock(&lock);
  int ok = run();

  printf("Before ompt_finalize_tool\n");
  ompt_finalize_tool();
  printf("After ompt_finalize_tool\n");

  ok = run() && ok;
  omp_destroy_lock(&lock);
  printf("%s\n", ok ? "passed" : "failed");
  return ok ? 0 : 1;
}

// clang-format off
// CHECK: {{^}}critical 2, lock 2, reduction 2
// CHECK: {{^}}Before ompt_finalize_tool
// CHECK: 0: ompt_event_runtime_shutdown
// CHECK: {{^}}After ompt_finalize_tool
// CHECK: {{^}}critical 2, lock 2, reduction 2
// CHECK: {{^}}passed
// clang-format on
