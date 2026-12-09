// RUN: %libomp-compile && env -u OMP_NUM_THREADS %libomp-run
//
// A root thread that registers before the runtime's middle initialization has
// nthreads-var 0, which the middle initialization replaces with the default
// number of threads, under the initialization lock. It tested the value and
// stored the default in two steps, while omp_set_num_threads() stored the
// root's own value without the lock: a value stored in between was lost, and
// omp_get_max_threads() returned the default. omp_set_num_threads() now runs
// or waits for the middle initialization under its lock first. The threads
// below set their value while the initial thread runs the middle
// initialization, and a hard pause shuts the runtime down, so that every
// iteration runs it again. Their value is not the default (the number of
// processors), so that an overwrite with the default shows; with
// OMP_NUM_THREADS a root would register with a value of its own.

#include <stdio.h>
#include <string.h>
#include "omp_testsuite.h"

#define MAX_THREADS 8
#define ITERATIONS 200

static int value, ready, go, failures, regions;

static void *root(void *arg) {
  int start = 0;
  (void)arg;
  (void)omp_get_level(); // registers the thread as a root
#pragma omp atomic update
  ++ready;
  while (!start) {
#pragma omp atomic read
    start = go;
  }
  omp_set_num_threads(value);
  if (omp_get_max_threads() != value) {
#pragma omp atomic update
    ++failures;
  }
  return NULL;
}

int main(void) {
  pthread_t threads[MAX_THREADS];
  int iteration, i, n, created, error;
  // Spinning threads must not outnumber the processors.
  int num_threads = omp_get_num_procs() - 1;
  if (num_threads > MAX_THREADS)
    num_threads = MAX_THREADS;
  if (num_threads < 1)
    num_threads = 1;
  value = omp_get_num_procs() + 1;
  omp_pause_resource_all(omp_pause_hard);

  for (iteration = 0; iteration < ITERATIONS; ++iteration) {
    ready = go = 0;
    // The initial thread registers first (serial initialization only), so that
    // a root that exits always finds another and does not shut the paused
    // runtime down before the middle initialization below.
    (void)omp_get_level();
    error = 0;
    for (created = 0; created < num_threads; ++created) {
      error = pthread_create(&threads[created], NULL, root, NULL);
      if (error)
        break;
    }
    // Release and join only the threads that were created.
    n = 0;
    while (n != created) {
#pragma omp atomic read
      n = ready;
    }
#pragma omp atomic write
    go = 1;
    (void)omp_get_max_threads(); // runs the middle initialization
    for (i = 0; i < created; ++i)
      pthread_join(threads[i], NULL);
    if (error) {
      printf("Failed: pthread_create: %s\n", strerror(error));
      return EXIT_FAILURE;
    }
    // A parallel region resumes the paused runtime before it is paused again.
#pragma omp parallel
    {
      if (omp_get_thread_num() == 0)
        ++regions; // once per region
    }
    if (omp_pause_resource_all(omp_pause_hard)) {
      printf("omp_pause_resource_all failed\n");
      return EXIT_FAILURE;
    }
  }

  if (regions != ITERATIONS) {
    printf("Failed: %d of %d parallel regions ran\n", regions, ITERATIONS);
    return EXIT_FAILURE;
  }
  if (failures) {
    printf("Failed: nthreads-var lost in %d of %d threads\n", failures,
           ITERATIONS * num_threads);
    return EXIT_FAILURE;
  }
  printf("passed\n");
  return EXIT_SUCCESS;
}
