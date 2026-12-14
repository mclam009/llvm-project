// RUN: %libomp-compile && env KMP_BLOCKTIME=infinite KMP_USE_YIELD=1 \
// RUN: %libomp-run
//
// When a root thread that ran a parallel region exits, the workers of its team
// go back to the thread pool. With an infinite blocktime they poll there for
// good, and the runtime does not count them when it decides whether the
// process is oversubscribed. KMP_USE_YIELD=1 makes such waits yield after a
// spin, so that the team of the initial thread gets the processors it needs.
// On macOS arm64 these waits yield only when the process is oversubscribed
// while a blocktime keeps them polling, unless KMP_USE_YIELD is set: without
// yields the regions below took 8.5 to 10 s instead of 0.02 to 0.08 s. The
// limit leaves room for a loaded machine, where they once took 3.6 s.

#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include "omp_testsuite.h"

#define REGIONS 500
#define MAX_SECONDS 5.0

static int nthreads;
static int counter;

static void region(void) {
#pragma omp parallel num_threads(nthreads)
  {
#pragma omp atomic
    ++counter;
  }
}

static void *exiting_root(void *arg) {
  region();
  return arg;
}

int main(void) {
  pthread_t thread;
  double start, seconds;
  int i, error;
  nthreads = omp_get_num_procs();
  // The team of the initial thread, which polls between its regions.
  region();
  // A second root's team of as many threads, which its exit leaves in the pool.
  error = pthread_create(&thread, NULL, exiting_root, NULL);
  if (error) {
    printf("FAIL: pthread_create: %s\n", strerror(error));
    return EXIT_FAILURE;
  }
  pthread_join(thread, NULL);
  start = omp_get_wtime();
  for (i = 0; i < REGIONS; ++i)
    region();
  seconds = omp_get_wtime() - start;
  if (counter != (REGIONS + 2) * nthreads) {
    printf("FAIL: %d increments instead of %d\n", counter,
           (REGIONS + 2) * nthreads);
    return EXIT_FAILURE;
  }
  if (seconds > MAX_SECONDS) {
    printf("FAIL: %d regions of %d threads took %.2f s\n", REGIONS, nthreads,
           seconds);
    return EXIT_FAILURE;
  }
  puts("passed");
  return EXIT_SUCCESS;
}
