// RUN: %libomp-compile && env OMP_CANCELLATION=true %libomp-run
// One thread cancels the parallel region at once, and the other runs the
// region's nowait dynamically scheduled loops alone, which OpenMP allows once
// cancellation of the region has been requested. Only one of the two threads
// then counted itself done, so no thread retired the loops' dispatch buffers,
// and the loops of the next region that used them started from stale counters
// and steal flags: they lost iterations, failed the steal_flag assertion, or
// waited for the buffer forever. The explicit barrier pairs with the barrier
// that Clang's code calls on the cancelling thread's way out of the region, so
// that the other thread does not reach the join barrier while the cancelling
// thread waits in that barrier. A watchdog ends a hang.
#include <omp.h>
#include <stdio.h>
#ifndef _WIN32
#include <signal.h>
#include <unistd.h>
#endif

#define N 256
#define ROUNDS 10
#define PRAGMA(text) _Pragma(#text)

#ifndef _WIN32
static void on_alarm(int sig) {
  static const char message[] = "failed: a region after the cancelled one "
                                "did not end\n";
  (void)sig;
  (void)!write(1, message, sizeof message - 1);
  _exit(1);
}
#endif

// The cancelled region leaves two loops' buffers; the next region runs two
// loops on them and the one after a third loop.
#define DEFINE_TEST(name, type, schedule_clause)                               \
  static int name(int canceller) {                                             \
    int ran = 0, team = 0, count[3] = {0};                                     \
    PRAGMA(omp parallel num_threads(2))                                        \
    {                                                                          \
      if (omp_get_thread_num() == canceller) {                                 \
        PRAGMA(omp cancel parallel)                                            \
      }                                                                        \
      for (int pass = 0; pass < 2; ++pass) {                                   \
        PRAGMA(omp for schedule_clause nowait)                                 \
        for (type i = 0; i < N; ++i) {                                         \
          PRAGMA(omp atomic)                                                   \
          ran++;                                                               \
        }                                                                      \
      }                                                                        \
      PRAGMA(omp barrier)                                                      \
    }                                                                          \
    PRAGMA(omp parallel num_threads(2))                                        \
    {                                                                          \
      PRAGMA(omp atomic)                                                       \
      team++;                                                                  \
      for (int pass = 0; pass < 2; ++pass) {                                   \
        PRAGMA(omp for schedule_clause nowait)                                 \
        for (type i = 0; i < N; ++i) {                                         \
          PRAGMA(omp atomic)                                                   \
          count[pass]++;                                                       \
        }                                                                      \
      }                                                                        \
    }                                                                          \
    PRAGMA(omp parallel num_threads(2))                                        \
    {                                                                          \
      PRAGMA(omp for schedule_clause)                                          \
      for (type i = 0; i < N; ++i) {                                           \
        PRAGMA(omp atomic)                                                     \
        count[2]++;                                                            \
      }                                                                        \
    }                                                                          \
    (void)ran; /* a loop run by one thread need not run all iterations */      \
    int errors = team != 2;                                                    \
    for (int loop = 0; loop < 3; ++loop) {                                     \
      if (count[loop] != N) {                                                  \
        printf("%s, thread %d cancelled: loop %d after it ran %d of %d "       \
               "iterations\n",                                                 \
               #schedule_clause, canceller, loop + 1, count[loop], N);         \
        fflush(stdout); /* the next region may hang */                         \
        ++errors;                                                              \
      }                                                                        \
    }                                                                          \
    return errors;                                                             \
  }

// Static stealing, with 4-byte and 8-byte (lock-protected) chunk ranges
DEFINE_TEST(steal_4, int, schedule(nonmonotonic : dynamic, 4))
DEFINE_TEST(steal_8, unsigned long long, schedule(nonmonotonic : dynamic, 4))
DEFINE_TEST(dynamic_1, int, schedule(monotonic : dynamic, 1))
DEFINE_TEST(guided_8, long long, schedule(guided, 4))

int main() {
  if (!omp_get_cancellation()) {
    printf("cancellation is disabled\n");
    return 1;
  }
#ifndef _WIN32
  signal(SIGALRM, on_alarm);
  alarm(60);
#endif
  omp_set_dynamic(0);
  int errors = 0;
  for (int round = 0; round < ROUNDS; ++round) {
    // The primary thread or the worker cancels
    for (int canceller = 0; canceller < 2; ++canceller) {
      errors += steal_4(canceller);
      errors += steal_8(canceller);
      errors += dynamic_1(canceller);
      errors += guided_8(canceller);
    }
  }
  if (errors) {
    printf("failed: %d errors\n", errors);
    return 1;
  }
  printf("passed\n");
  return 0;
}
