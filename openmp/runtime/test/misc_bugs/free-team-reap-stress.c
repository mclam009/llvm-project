// RUN: %libomp-compile
// RUN: env KMP_BLOCKTIME=infinite %libomp-run
// RUN: env KMP_BLOCKTIME=1 %libomp-run
// RUN: env KMP_BLOCKTIME=0 %libomp-run
// RUN: env OMP_WAIT_POLICY=passive %libomp-run
// RUN: env KMP_BLOCKTIME=1 KMP_FORKJOIN_BARRIER_PATTERN=dist,dist %libomp-run
// RUN: env KMP_BLOCKTIME=1 KMP_FORKJOIN_BARRIER_PATTERN=hier,hier %libomp-run
// RUN: env KMP_HOT_TEAMS_MAX_LEVEL=0 KMP_BLOCKTIME=infinite \
// RUN:     KMP_FORKJOIN_BARRIER_PATTERN=hier,hier %libomp-run flat
//
// __kmp_free_team frees the task teams of a team that is not hot once each
// worker is safe to reap (th_reap_state), and another team can take a freed
// task team from the free list and initialize it at once. A worker waits at
// the fork barrier meanwhile: it spins, sleeps, or wakes, and it looks at its
// task team until it has left it. A worker that was safe to reap while it
// still looked at the task team read it as another team initialized it, and
// one that found it active for the other team could have run that team's
// tasks; one that is never safe to reap hangs the free.
//
// Two threads each run nested regions of four threads, whose teams are not
// hot and are freed at their join. Some regions create tasks, so that some
// task teams found tasks and some did not, and a worker that arrives late at
// the join varies which workers spin, sleep or wake during the free. The test
// fails if a run hangs (the watchdog), if a task does not run, or if a thread
// outside a task's team runs it. In a libomp built with KMP_DEBUG, a worker
// that looks at a task team freed since it took it also fails an assertion
// (__kmp_task_team_not_freed), though not in every run. (ThreadSanitizer
// cannot tell: it reports the race of __kmp_task_team_init with the wait loop
// of __kmp_wait_template either way.) An argument sets the number of regions
// of each outer thread.
//
// With the argument flat, the initial thread runs the regions itself, at the
// first level. With KMP_HOT_TEAMS_MAX_LEVEL=0 their teams are not hot either,
// and with the hierarchical barrier and an infinite blocktime their workers
// wait at the fork barrier on bytes of the primary thread's flag (the on-core
// barrier) until __kmp_free_thread switches them to their own.

#include <omp.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#if defined(_WIN32)
#include <windows.h>

static DWORD WINAPI watchdog(LPVOID unused) {
  (void)unused;
  Sleep(120000);
  ExitProcess(EXIT_FAILURE);
}
#else
#include <unistd.h>
#endif

#define OUTER 2
#define INNER 4
#define REGIONS 3000

static volatile int sink;
// The region whose implicit task the thread runs, as a number unique to the
// region.
static _Thread_local long current_region;

static void spin(int n) {
  for (int i = 0; i < n; ++i)
    sink = i;
}

static void run_regions(int outer, int regions, long *tasks_run,
                        long *tasks_expected, long *tasks_foreign) {
  unsigned seed = 12345u + 7919u * (unsigned)outer;
  for (int r = 0; r < regions; ++r) {
    long region = (long)outer * regions + r + 1;
    seed = seed * 1103515245u + 12345u;
    int kind = (int)((seed >> 16) % 4);
    int late = (int)((seed >> 8) % INNER);
    int delay = (int)((seed >> 4) % 3000);
    long ran = 0, foreign = 0;
#pragma omp parallel num_threads(INNER) shared(ran, foreign)
    {
      int me = omp_get_thread_num();
      current_region = region;
      if (kind == 1 && me == 0) {
        for (int t = 0; t < 3; ++t) {
#pragma omp task firstprivate(region)
          {
            spin(200);
            if (current_region != region) {
#pragma omp atomic
              ++foreign;
            }
#pragma omp atomic
            ++ran;
          }
        }
      }
      if (kind == 2 && me == late) {
#pragma omp task firstprivate(region)
        {
          if (current_region != region) {
#pragma omp atomic
            ++foreign;
          }
#pragma omp atomic
          ++ran;
        }
      }
      if (kind == 3 || me == late)
        spin(delay);
    }
    *tasks_run += ran;
    *tasks_foreign += foreign;
    *tasks_expected += kind == 1 ? 3 : kind == 2 ? 1 : 0;
  }
}

int main(int argc, char **argv) {
  int regions = REGIONS, flat = 0;
  long tasks_run = 0, tasks_expected = 0, tasks_foreign = 0;
  for (int i = 1; i < argc; ++i) {
    if (strcmp(argv[i], "flat") == 0)
      flat = 1;
    else
      regions = atoi(argv[i]);
  }
#if defined(_WIN32)
  HANDLE watchdog_thread = CreateThread(NULL, 0, watchdog, NULL, 0, NULL);
  if (watchdog_thread == NULL) {
    puts("could not create watchdog thread");
    return EXIT_FAILURE;
  }
  CloseHandle(watchdog_thread);
#else
  alarm(120);
#endif
  if (flat) {
    run_regions(0, regions, &tasks_run, &tasks_expected, &tasks_foreign);
  } else {
    omp_set_max_active_levels(2);
#pragma omp parallel num_threads(OUTER)                                        \
    reduction(+ : tasks_run, tasks_expected, tasks_foreign)
    run_regions(omp_get_thread_num(), regions, &tasks_run, &tasks_expected,
                &tasks_foreign);
  }
  if (tasks_run != tasks_expected || tasks_foreign != 0) {
    printf("failed: %ld tasks ran, %ld expected, %ld by a thread outside "
           "their team\n",
           tasks_run, tasks_expected, tasks_foreign);
    return EXIT_FAILURE;
  }
  if (flat)
    printf("passed: %d regions of %d threads by the initial thread, ", regions,
           INNER);
  else
    printf("passed: %d regions of %d threads in each of %d threads, ", regions,
           INNER, OUTER);
  printf("%ld tasks\n", tasks_run);
  return EXIT_SUCCESS;
}
