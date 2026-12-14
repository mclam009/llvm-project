// RUN: %libomp-compile-and-run
//
// An ordered loop passes its turn from one thread to the next. In a team of
// twice as many threads as processors, the next thread is often preempted, and
// the threads that wait for their turns must give it their processors. On
// macOS arm64, where these waits did not yield, an iteration took about 2.5 ms
// instead of about 15 us. Check ordered and doacross loops in such a team.

#include <omp.h>
#include <stdio.h>
#include <stdlib.h>

#define ITERATIONS 2000
#define MAX_SECONDS 2.0

static int ordered_loop(int nthreads) {
  int i, last = -1, failed = 0;
#pragma omp parallel for ordered schedule(static, 1) num_threads(nthreads)     \
    shared(last, failed)
  for (i = 0; i < ITERATIONS; ++i) {
#pragma omp ordered
    {
      failed |= last != i - 1;
      last = i;
    }
  }
  return !failed && last == ITERATIONS - 1;
}

static int doacross_loop(int nthreads) {
  int i, last = -1, failed = 0;
#pragma omp parallel for ordered(1) schedule(static, 1) num_threads(nthreads)  \
    shared(last, failed)
  for (i = 0; i < ITERATIONS; ++i) {
#pragma omp ordered depend(sink : i - 1)
    failed |= last != i - 1;
    last = i;
#pragma omp ordered depend(source)
  }
  return !failed && last == ITERATIONS - 1;
}

int main(void) {
  int nthreads = 2 * omp_get_num_procs();
  double start, ordered_seconds, doacross_seconds;
  omp_set_dynamic(0);
  start = omp_get_wtime();
  if (!ordered_loop(nthreads)) {
    puts("FAIL: the ordered loop ran out of order");
    return EXIT_FAILURE;
  }
  ordered_seconds = omp_get_wtime() - start;
  start = omp_get_wtime();
  if (!doacross_loop(nthreads)) {
    puts("FAIL: the doacross loop ran out of order");
    return EXIT_FAILURE;
  }
  doacross_seconds = omp_get_wtime() - start;
  if (ordered_seconds > MAX_SECONDS || doacross_seconds > MAX_SECONDS) {
    printf("FAIL: %d iterations in %d threads took %.2f s (ordered) and %.2f s "
           "(doacross)\n",
           ITERATIONS, nthreads, ordered_seconds, doacross_seconds);
    return EXIT_FAILURE;
  }
  puts("passed");
  return EXIT_SUCCESS;
}
