// RUN: %libomp-compile && env KMP_FORKJOIN_BARRIER_PATTERN=dist,dist \
// RUN:     KMP_PLAIN_BARRIER_PATTERN=dist,dist \
// RUN:     KMP_REDUCTION_BARRIER_PATTERN=dist,dist KMP_BLOCKTIME=0 %libomp-run
//
// With the distributed barrier, a worker that a smaller team leaves out waits
// in its own thread structure until a team takes it back. That wait did not
// sleep after the blocktime as the other waits do, so the unused workers kept
// their processors busy while the program ran serially. Check the CPU time
// that the process uses while it sleeps after its team shrinks, then that the
// sleeping workers are woken when the team grows again, when a hard pause
// reaps them and at exit.

#include <omp.h>
#include <stdio.h>
#include <stdlib.h>

#if defined(_WIN32)
#include <windows.h>

static double cpu_seconds(void) {
  FILETIME creation, exit, kernel, user;
  ULARGE_INTEGER k, u;
  GetProcessTimes(GetCurrentProcess(), &creation, &exit, &kernel, &user);
  k.LowPart = kernel.dwLowDateTime;
  k.HighPart = kernel.dwHighDateTime;
  u.LowPart = user.dwLowDateTime;
  u.HighPart = user.dwHighDateTime;
  return (double)(k.QuadPart + u.QuadPart) / 1e7;
}

static void sleep_half_second(void) { Sleep(500); }

static DWORD WINAPI watchdog(LPVOID unused) {
  (void)unused;
  Sleep(60000);
  ExitProcess(EXIT_FAILURE);
}
#else
#include <sys/resource.h>
#include <time.h>
#include <unistd.h>

static double cpu_seconds(void) {
  struct rusage usage;
  getrusage(RUSAGE_SELF, &usage);
  return usage.ru_utime.tv_sec + usage.ru_utime.tv_usec / 1e6 +
         usage.ru_stime.tv_sec + usage.ru_stime.tv_usec / 1e6;
}

static void sleep_half_second(void) {
  struct timespec remaining = {0, 500000000};
  while (nanosleep(&remaining, &remaining) != 0) {
  }
}
#endif

// Returns whether every thread of the team saw the requested team size.
static int run_team(int nthreads) {
  int count = 0;
#pragma omp parallel num_threads(nthreads) reduction(+ : count)
  count += omp_get_num_threads() == nthreads;
  return count == nthreads;
}

// Returns whether the process used little CPU time while it slept for 0.5 s,
// which the unused workers do only if they sleep too.
static int workers_sleep(const char *when) {
  double before = cpu_seconds(), used;
  sleep_half_second();
  used = cpu_seconds() - before;
  if (used > 0.25) {
    printf("FAIL: %.2f s of CPU time while sleeping for 0.5 s %s\n", used,
           when);
    return 0;
  }
  return 1;
}

int main(void) {
  int i;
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
  if (!run_team(4) || !run_team(2)) {
    puts("FAIL: wrong team size");
    return EXIT_FAILURE;
  }
  // Two workers are unused now; they must sleep while the program does.
  if (!workers_sleep("after the team shrank"))
    return EXIT_FAILURE;
  // The first larger team takes them back while they sleep.
  for (i = 0; i < 1000; ++i) {
    if (!run_team(4) || !run_team(2)) {
      printf("FAIL: wrong team size in cycle %d\n", i);
      return EXIT_FAILURE;
    }
  }
  // A hard pause reaps all workers, two of them asleep outside the team.
  if (!workers_sleep("before the hard pause"))
    return EXIT_FAILURE;
  if (omp_pause_resource_all(omp_pause_hard) != 0) {
    puts("FAIL: hard pause");
    return EXIT_FAILURE;
  }
  if (!run_team(4) || !run_team(2)) {
    puts("FAIL: wrong team size after the hard pause");
    return EXIT_FAILURE;
  }
  puts("passed");
  return EXIT_SUCCESS;
}
