// RUN: %libomp-compile
// RUN: env KMP_FORKJOIN_BARRIER_PATTERN=dist,dist KMP_TASKING=0 \
// RUN:     KMP_BLOCKTIME=1 %libomp-run
// RUN: env KMP_FORKJOIN_BARRIER_PATTERN=dist,dist KMP_TASKING=0 \
// RUN:     KMP_BLOCKTIME=0 %libomp-run
// RUN: env KMP_FORKJOIN_BARRIER_PATTERN=dist,dist KMP_TASKING=0 \
// RUN:     KMP_BLOCKTIME=infinite %libomp-run
// RUN: env KMP_FORKJOIN_BARRIER_PATTERN=dist,dist KMP_BLOCKTIME=1 %libomp-run
//
// With the distributed barrier, a worker that has just left the join barrier
// enters the release of the fork barrier still marked in use in the team
// (th_used_in_team is 1), so it reads th_team without waiting on its own
// location first. __kmp_free_team can free a team that is not hot between
// that check and the read: it marks the worker unused, and __kmp_free_thread
// clears th_team. The worker then read the barrier of a NULL team, which
// crashed a release build and failed an assertion with KMP_DEBUG.
//
// Two threads each run short nested regions of six threads, whose teams are
// not hot and are freed at their join, with one thread of each region late by
// a varying delay, for half a second or REGIONS regions each. The test fails
// on a crash, if a thread of a region did not run it, or on a hang (the
// watchdog). With tasking, __kmp_free_team first waits for each worker to be
// safe to reap, which hits the window less often, so most RUN lines turn
// tasking off. An argument sets the number of regions of each outer thread.

#include <omp.h>
#include <stdio.h>
#include <stdlib.h>

#if defined(_WIN32)
#include <windows.h>

static DWORD WINAPI watchdog(LPVOID unused) {
  (void)unused;
  Sleep(60000);
  ExitProcess(EXIT_FAILURE);
}
#else
#include <unistd.h>
#endif

#define OUTER 2
#define INNER 6
#define REGIONS 1000000
#define SECONDS 0.5

static void spin(int n) {
  // A sink of its own, so that the late threads of the two outer threads do
  // not write one variable at the same time.
  volatile int sink = 0;
  for (int i = 0; i < n; ++i)
    sink = i;
  (void)sink;
}

int main(int argc, char **argv) {
  int regions = argc > 1 ? atoi(argv[1]) : REGIONS;
  long run = 0, missed = 0;
#if defined(_WIN32)
  HANDLE watchdog_thread = CreateThread(NULL, 0, watchdog, NULL, 0, NULL);
  if (watchdog_thread == NULL) {
    puts("could not create watchdog thread");
    return EXIT_FAILURE;
  }
  CloseHandle(watchdog_thread);
#else
  alarm(60);
#endif
  omp_set_dynamic(0);
  omp_set_max_active_levels(2);
#pragma omp parallel num_threads(OUTER) reduction(+ : run, missed)
  {
    double end = omp_get_wtime() + SECONDS;
    unsigned seed = 12345u + 7919u * (unsigned)omp_get_thread_num();
    for (int r = 0; r < regions && omp_get_wtime() < end; ++r) {
      seed = seed * 1103515245u + 12345u;
      int late = (int)((seed >> 8) % INNER);
      int delay = (int)((seed >> 4) % 300);
      int arrived = 0, size = 0;
#pragma omp parallel num_threads(INNER) shared(arrived, size)
      {
        if (omp_get_thread_num() == 0)
          size = omp_get_num_threads();
        if (omp_get_thread_num() == late)
          spin(delay);
#pragma omp atomic
        ++arrived;
      }
      ++run;
      if (arrived != size)
        ++missed;
    }
  }
  if (missed != 0) {
    printf("failed: %ld of %ld regions were not run by all their threads\n",
           missed, run);
    return EXIT_FAILURE;
  }
  printf("passed: %ld regions of %d threads in %d threads\n", run, INNER,
         OUTER);
  return EXIT_SUCCESS;
}
