// clang-format off
// RUN: %libomp-compile
// RUN: env OMP_NUM_THREADS=2 %libomp-run exit | FileCheck %s --implicit-check-not=ompt_event_runtime_shutdown
// RUN: env OMP_NUM_THREADS=2 %libomp-run serial | \
// RUN:   FileCheck %s --check-prefixes=CHECK,RESUME,SERIAL --implicit-check-not=ompt_event_runtime_shutdown
// RUN: env OMP_NUM_THREADS=2 %libomp-run | \
// RUN:   FileCheck %s --check-prefixes=CHECK,RESUME,FULL --implicit-check-not=ompt_event_runtime_shutdown
// REQUIRES: ompt
// clang-format on
#include "callback.h"
#include <omp.h>
#include <string.h>

int main(int argc, char **argv) {
  int x = 0;
#pragma omp parallel
#pragma omp single
  x++;
  int ret = omp_pause_resource_all(omp_pause_hard);
  printf("omp_pause_resource_all %s\n", ret ? "failed" : "succeeded");
  if (argc == 1) {
#pragma omp parallel
#pragma omp single
    x++;
    printf("x = %d\n", x);
  } else if (strcmp(argv[1], "serial") == 0) {
    printf("max threads = %d\n", omp_get_max_threads());
  }
  printf("returning from main\n");
  return 0;

  // clang-format off
  // CHECK-NOT: {{^}}0: Could not register callback
  // CHECK: 0: NULL_POINTER=
  // CHECK: ompt_event_parallel_begin
  // CHECK: ompt_event_parallel_end
  // CHECK: omp_pause_resource_all succeeded
  // RESUME: ompt_event_initial_task_begin
  // SERIAL: max threads = 2
  // FULL: ompt_event_parallel_begin
  // FULL: ompt_event_parallel_end
  // FULL: x = 2
  // CHECK: returning from main
  // RESUME: ompt_event_initial_task_end
  // RESUME: ompt_event_thread_end
  // CHECK: 0: ompt_event_runtime_shutdown
  // CHECK-NOT: ompt_event_
  // clang-format on
}
