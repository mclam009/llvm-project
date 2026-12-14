/// @file
/// @brief Regression test for passive libomp worker teardown.
// RUN: %libomp-compile && env OMP_NUM_THREADS=4 OMP_DYNAMIC=FALSE \
// RUN:     OMP_WAIT_POLICY=PASSIVE KMP_BLOCKTIME=0 KMP_HOT_TEAMS_MAX_LEVEL=0 \
// RUN:     %libomp-run
//
// Repeated non-hot task teams exercise worker teardown while passive workers
// return to the fork barrier.

#include <omp.h>
#include <stdio.h>
#include <stdlib.h>

#if defined(_WIN32)
#include <windows.h>

static DWORD WINAPI watchdog(LPVOID unused) {
  (void)unused;
  Sleep(30000);
  ExitProcess(EXIT_FAILURE);
}
#else
#include <unistd.h>
#endif

#define NUM_REGIONS 1000

int main(void) {
  int region;
#if defined(_WIN32)
  HANDLE watchdog_thread = CreateThread(NULL, 0, watchdog, NULL, 0, NULL);
  if (watchdog_thread == NULL) {
    puts("could not create watchdog thread");
    return EXIT_FAILURE;
  }
  CloseHandle(watchdog_thread);
#else
  alarm(30);
#endif
  for (region = 0; region < NUM_REGIONS; ++region) {
    int tasks = 0;
#pragma omp parallel
    {
#pragma omp taskgroup
      {
#pragma omp task shared(tasks)
        {
#pragma omp atomic update
          ++tasks;
        }
      }
    }
    if (tasks != 4) {
      printf("region %d created %d tasks instead of 4\n", region, tasks);
      return EXIT_FAILURE;
    }
  }
  puts("passed");
  return EXIT_SUCCESS;
}
