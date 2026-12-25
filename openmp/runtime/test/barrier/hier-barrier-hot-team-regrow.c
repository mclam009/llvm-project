// RUN: %libomp-compile
// RUN: env KMP_HOT_TEAMS_MODE=1 KMP_BLOCKTIME=infinite \
// RUN:     KMP_FORKJOIN_BARRIER_PATTERN=hier,hier %libomp-run
// RUN: env KMP_HOT_TEAMS_MODE=1 KMP_BLOCKTIME=infinite \
// RUN:     KMP_FORKJOIN_BARRIER_PATTERN=hier,hier KMP_TASKING=0 %libomp-run
// RUN: env KMP_HOT_TEAMS_MODE=1 KMP_BLOCKTIME=infinite \
// RUN:     KMP_PLAIN_BARRIER_PATTERN=hier,hier %libomp-run
// RUN: env KMP_HOT_TEAMS_MODE=1 KMP_BLOCKTIME=infinite \
// RUN:     KMP_REDUCTION_BARRIER_PATTERN=hier,hier %libomp-run
//
// With KMP_HOT_TEAMS_MODE=1 a hot team that shrinks keeps its extra threads,
// which wait on their own b_go flags until the team grows again. The shrink
// set their leaf_kids to 0 but left the rest of their hierarchical barrier
// data. When the team grew back to the size that a kept thread had seen
// last, that thread found the same team, size and tid and did not set its
// data up again: a thread that heads a group of leaves (thread 4 of 8, with
// four threads to a group) kept no leaf children. With an infinite blocktime
// (the on-core barrier), each barrier with the hierarchical pattern then
// neither waited for its leaves nor released them: the fork and the join ran
// the region without them, an explicit barrier hung or let threads pass
// before all had arrived, and a reduction in the reduction barrier hung.
//
// The initial thread runs regions whose sizes shrink and grow back to the
// same size. Some regions create a task. Each thread of a region counts
// itself before an explicit barrier and checks the count after it, and adds
// 1 to a reduction (which libomp does in the reduction barrier for teams of
// more than four threads on 64-bit targets). The test fails if a thread of a
// region did not run it, if a thread passed the barrier before all had
// arrived, or on a hang (the watchdog). It does not check the sum: on a
// weakly ordered machine the on-core gather can read a leaf's reduction data
// before the leaf's stores are visible (another defect, which this test is
// not for), giving a wrong sum or a crash. By reading, that defect could
// also make a thread see a short count after a plain barrier and count as
// early; no run has shown it. An argument sets the number of regions.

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

static const int sizes[] = {8, 2, 8, 3, 8, 4, 8, 8, 6, 2, 6, 5, 1, 5, 7, 8};
static volatile int sink;

int main(int argc, char **argv) {
  int regions = argc > 1 ? atoi(argv[1]) : REGIONS;
  long missed = 0, early = 0;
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
    int arrived = 0, size = 0, sum = 0;
#pragma omp parallel num_threads(n) shared(arrived, size, early)               \
    reduction(+ : sum)
    {
      int seen;
      if (omp_get_thread_num() == 0)
        size = omp_get_num_threads();
      if (r % 3 == 0 && omp_get_thread_num() == 0) {
#pragma omp task
        sink = r;
      }
#pragma omp atomic
      ++arrived;
#pragma omp barrier
#pragma omp atomic read
      seen = arrived;
      if (seen != omp_get_num_threads()) {
#pragma omp atomic
        ++early;
      }
      sum += 1;
    }
    if (arrived != size)
      ++missed;
    sink = sum; // not checked, see above
  }
  if (missed != 0 || early != 0) {
    printf("failed: %ld of %d regions were not run by all their threads, %ld "
           "threads passed a barrier early\n",
           missed, regions, early);
    return EXIT_FAILURE;
  }
  printf("passed: %d regions\n", regions);
  return EXIT_SUCCESS;
}
