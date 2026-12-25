// RUN: %libomp-compile
// RUN: env KMP_HOT_TEAMS_MAX_LEVEL=0 KMP_BLOCKTIME=infinite \
// RUN:     KMP_FORKJOIN_BARRIER_PATTERN=hier,hier %libomp-run
// RUN: env KMP_HOT_TEAMS_MAX_LEVEL=0 KMP_BLOCKTIME=infinite \
// RUN:     KMP_FORKJOIN_BARRIER_PATTERN=hier,hier KMP_TASKING=0 %libomp-run
// RUN: env KMP_BLOCKTIME=infinite KMP_FORKJOIN_BARRIER_PATTERN=hier,hier \
// RUN:     %libomp-run
//
// With the hierarchical barrier and an infinite blocktime, the leaf workers of
// a first-level team wait on bytes of their parent's b_go flag (the on-core
// barrier), and the parent releases them all with one store. A team that is
// not hot is freed at its join: __kmp_free_thread puts its workers in the
// pool, where they wait on their own b_go flags, but the primary thread kept
// its barrier data. When its next region took the same team from the team
// pool, the primary saw no change of team and released the workers that were
// its leaf children before on its own b_go flag, where none of them waited:
// the second region hung.
//
// A worker that began its on-core wait just after __kmp_free_thread had
// looked at it was not told to switch either, and hung once released on its
// own flag. A hot team that shrinks frees its extra threads with
// __kmp_free_thread too, so the last RUN line, with hot teams, guards that
// path; the window there is too narrow to fail every run without the fix.
//
// The initial thread runs regions whose sizes repeat, grow and shrink, so
// that the team from the pool keeps its size, gets smaller or is replaced by
// a larger one. Some regions create a task. The test fails if a thread of a
// region did not run it, or on a hang (the watchdog). An argument sets the
// number of regions.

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

#define REGIONS 3000

static const int sizes[] = {2, 2, 4, 4, 3, 8, 8, 2, 6, 6, 1, 4};
static volatile int sink;

int main(int argc, char **argv) {
  int regions = argc > 1 ? atoi(argv[1]) : REGIONS;
  long missed = 0;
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
  for (int r = 0; r < regions; ++r) {
    int n = sizes[r % (sizeof(sizes) / sizeof(sizes[0]))];
    int arrived = 0, size = 0;
#pragma omp parallel num_threads(n) shared(arrived, size)
    {
      if (omp_get_thread_num() == 0)
        size = omp_get_num_threads();
      if (r % 3 == 0 && omp_get_thread_num() == 0) {
#pragma omp task
        sink = r;
      }
#pragma omp atomic
      ++arrived;
    }
    if (arrived != size)
      ++missed;
  }
  if (missed != 0) {
    printf("failed: %ld of %d regions were not run by all their threads\n",
           missed, regions);
    return EXIT_FAILURE;
  }
  printf("passed: %d regions\n", regions);
  return EXIT_SUCCESS;
}
