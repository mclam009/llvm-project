// RUN: %libomp-compile-and-run

#include <omp.h>
#include <pthread.h>
#include <stdio.h>

static int failures;

static void *pause_from_root(void *arg) {
  int team_size = 0;
  int sum = 0;
  (void)arg;

  if (omp_get_max_threads() < 1)
    ++failures;
  if (omp_pause_resource_all(omp_pause_hard) != 0) {
    ++failures;
    return NULL;
  }

  // Hard pause unregisters this root; the next OpenMP entry must register it
  // again rather than use the descriptor that the pause just freed.
  if (omp_get_max_threads() < 1 || omp_get_thread_num() != 0)
    ++failures;
  omp_set_num_threads(2);
#pragma omp parallel reduction(+ : sum) shared(team_size)
  {
#pragma omp single
    team_size = omp_get_num_threads();
    sum += omp_get_thread_num();
  }
  if (team_size != 2 || sum != 1)
    ++failures;
  return NULL;
}

int main(void) {
  pthread_t thread;

  // Keep the runtime initialized while the sibling root pauses.
  (void)omp_get_max_threads();
  if (pthread_create(&thread, NULL, pause_from_root, NULL) != 0)
    return 1;
  if (pthread_join(thread, NULL) != 0)
    return 1;

  if (failures) {
    printf("failed: %d checks\n", failures);
    return 1;
  }
  printf("passed\n");
  return 0;
}
