// RUN: %libomp-compile && env MallocScribble=1 %libomp-run
// The BSDs, Haiku, Hurd and WASI still search the stacks by default, so the
// test runs only where the gtid is in thread-local data or the key.
// REQUIRES: linux || darwin || aix || msvc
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
#include <string.h>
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

// Creates up to n threads, the i-th with &args[i] if args is not NULL, and
// returns how many it created; reports a failure.
static int create(pthread_t *threads, int n, void *(*start)(void *),
                  int *args) {
  int i, error;
  for (i = 0; i < n; ++i) {
    error = pthread_create(&threads[i], NULL, start, args ? &args[i] : NULL);
    if (error) {
      printf("FAIL: pthread_create: %s\n", strerror(error));
      break;
    }
  }
  return i;
}

int main(void) {
  pthread_t holders[EXITING_ROOTS], lookers[MAX_LOOKERS], roots[EXITING_ROOTS];
  int values[MAX_LOOKERS];
  int i, round, num_holders, num_roots, created = 0, complete;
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
  num_holders = create(holders, EXITING_ROOTS, holder, NULL);
  wait_for(&holding, num_holders);
  if (num_holders == EXITING_ROOTS)
    created = create(lookers, num_lookers, looker, values);
  wait_for(&looking, created);
#pragma omp atomic write
  holders_go = 1;
  for (i = 0; i < num_holders; ++i)
    pthread_join(holders[i], NULL);

  // Join only the threads that were created, and stop at a failure.
  complete = num_holders == EXITING_ROOTS && created == num_lookers;
  for (round = 0; complete && round < ROUNDS; ++round) {
    num_roots = create(roots, EXITING_ROOTS, exiting_root, NULL);
    for (i = 0; i < num_roots; ++i)
      pthread_join(roots[i], NULL);
    complete = num_roots == EXITING_ROOTS;
  }

#pragma omp atomic write
  stop = 1;
  for (i = 0; i < created; ++i)
    pthread_join(lookers[i], NULL);
  if (!complete)
    return EXIT_FAILURE;
  if (failures) {
    printf("FAIL: %d lookups found another thread's gtid\n", failures);
    return EXIT_FAILURE;
  }
  printf("passed\n");
  return EXIT_SUCCESS;
}
