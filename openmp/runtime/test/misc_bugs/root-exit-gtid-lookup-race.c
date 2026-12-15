// RUN: %libomp-compile && env MallocScribble=1 %libomp-run
//
// On macOS libomp found the calling thread's gtid by searching the stack
// windows of all threads (KMP_GTID_MODE=1). A search that loaded the structure
// of a root thread just before that thread exited could read it after it was
// freed. A debug build fills freed memory with a pattern that makes the window
// match any address: the search returned the exited root's gtid, which failed
// an assertion, crashed the caller or gave it another root's ICVs.
// MallocScribble fills freed memory on macOS, so that release builds fail the
// same way; without it they read the exited root's own window, which matches
// no other thread.
//
// Root threads register and exit while others look up their gtid. A search
// stops at the caller's own gtid, so the lookers take gtids above the ones that
// the exiting roots reuse. Each looker sets an nthreads-var of its own, which a
// lookup that finds another thread does not return.

#include <stdio.h>
#include "omp_testsuite.h"

#define MAX_LOOKERS 3
#define EXITING_ROOTS 4
#define ROUNDS 5000

static int holding, holders_go, looking, stop, failures;

static void wait_for(int *counter, int n) {
  int seen = 0;
  while (seen < n) {
#pragma omp atomic read
    seen = *counter;
  }
}

static void *exiting_root(void *arg) {
  (void)omp_get_level(); // registers the thread, which unregisters as it exits
  return arg;
}

static void *holder(void *arg) {
  int go = 0;
  (void)omp_get_level();
#pragma omp atomic update
  ++holding;
  while (!go) {
#pragma omp atomic read
    go = holders_go;
  }
  return arg;
}

static void *looker(void *arg) {
  int value = *(int *)arg, stopping = 0;
  omp_set_num_threads(value); // registers the thread
#pragma omp atomic update
  ++looking;
  while (!stopping) {
    if (omp_get_max_threads() != value) { // looks up the gtid
#pragma omp atomic update
      ++failures;
    }
#pragma omp atomic read
    stopping = stop;
  }
  return arg;
}

int main(void) {
  pthread_t holders[EXITING_ROOTS], lookers[MAX_LOOKERS], roots[EXITING_ROOTS];
  int values[MAX_LOOKERS];
  int i, round;
  // The lookers spin: leave a processor to the roots that register and exit.
  int num_lookers = omp_get_num_procs() - 1;
  if (num_lookers > MAX_LOOKERS)
    num_lookers = MAX_LOOKERS;
  if (num_lookers < 1)
    num_lookers = 1;

  // The initial thread takes gtid 0 and the holders the next ones, which the
  // exiting roots take after them, so that the lookers' gtids are above those.
  for (i = 0; i < num_lookers; ++i)
    values[i] = omp_get_max_threads() + 1 + i;
  for (i = 0; i < EXITING_ROOTS; ++i)
    pthread_create(&holders[i], NULL, holder, NULL);
  wait_for(&holding, EXITING_ROOTS);
  for (i = 0; i < num_lookers; ++i)
    pthread_create(&lookers[i], NULL, looker, &values[i]);
  wait_for(&looking, num_lookers);
#pragma omp atomic write
  holders_go = 1;
  for (i = 0; i < EXITING_ROOTS; ++i)
    pthread_join(holders[i], NULL);

  for (round = 0; round < ROUNDS; ++round) {
    for (i = 0; i < EXITING_ROOTS; ++i)
      pthread_create(&roots[i], NULL, exiting_root, NULL);
    for (i = 0; i < EXITING_ROOTS; ++i)
      pthread_join(roots[i], NULL);
  }

#pragma omp atomic write
  stop = 1;
  for (i = 0; i < num_lookers; ++i)
    pthread_join(lookers[i], NULL);
  if (failures) {
    printf("FAIL: %d lookups found another thread's gtid\n", failures);
    return EXIT_FAILURE;
  }
  printf("passed\n");
  return EXIT_SUCCESS;
}
