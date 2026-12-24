// RUN: %libomp-compile && env OMP_CANCELLATION=true %libomp-run
// RUN: env OMP_CANCELLATION=true KMP_PLAIN_BARRIER_PATTERN=dist,dist \
// RUN:   KMP_FORKJOIN_BARRIER_PATTERN=dist,dist %libomp-run
// The barrier that Clang emits on the way out of a cancelled parallel region
// (__kmpc_cancel_barrier) was a plain barrier, which the other threads of the
// team had to enter too. A thread that had already reached the end of the
// region waited in the join barrier instead, so a thread that cancelled the
// region after that waited for ever. The other cases check that the threads
// waiting in an explicit barrier or at the implicit barrier of a loop leave for
// the end of the region, that a cancellation that comes after a barrier is
// still seen, and that the default barriers of a later region still work. A
// watchdog ends a hang.
// A thread that a completed barrier released can cancel the region while the
// others still wait for their release. They must not take that barrier for
// cancelled: a thread that did took back its arrival and kept the release that
// came after, so a later barrier of the team let it through early and then
// never completed. That race is rare, so its case runs many times.
#include <omp.h>
#include <stdio.h>
#include <stdlib.h>
#ifndef _WIN32
#include <signal.h>
#include <unistd.h>
#endif

#define ROUNDS 20
#define REPEATS 1000

#ifndef _WIN32
static void on_alarm(int sig) {
  static const char message[] = "failed: a cancelled region did not end\n";
  (void)sig;
  (void)!write(1, message, sizeof message - 1);
  _exit(1);
}
#endif

static int read_count(int *count) {
  int value;
#pragma omp atomic read
  value = *count;
  return value;
}

static void add_one(int *count) {
#pragma omp atomic
  ++*count;
}

// The last thread cancels the region once the others have finished it
static int late(int nthreads) {
  int finished = 0;
#pragma omp parallel num_threads(nthreads)
  {
    if (omp_get_thread_num() == nthreads - 1) {
      while (read_count(&finished) != nthreads - 1) {
      }
#pragma omp cancel parallel
    } else {
      add_one(&finished);
    }
  }
  return 0;
}

// The last thread cancels the region once the others are about to wait in an
// explicit barrier, which they must then leave for the end of the region
static int explicit_barrier(int nthreads) {
  int waiting = 0, after_barrier = 0;
#pragma omp parallel num_threads(nthreads)
  {
    if (omp_get_thread_num() == nthreads - 1) {
      while (read_count(&waiting) != nthreads - 1) {
      }
#pragma omp cancel parallel
    }
    add_one(&waiting);
#pragma omp barrier
    add_one(&after_barrier);
  }
  if (after_barrier != 0) {
    printf("explicit barrier, %d threads: %d threads went on after it\n",
           nthreads, after_barrier);
    return 1;
  }
  return 0;
}

// The same with the implicit barrier of a loop that the last thread does not
// reach
static int loop_barrier(int nthreads) {
  int waiting = 0, after_loop = 0;
#pragma omp parallel num_threads(nthreads)
  {
    if (omp_get_thread_num() == nthreads - 1) {
      while (read_count(&waiting) != nthreads - 1) {
      }
#pragma omp cancel parallel
    }
#pragma omp for schedule(static, 1)
    for (int i = 0; i < nthreads; ++i)
      add_one(&waiting); // the one iteration of each thread
    add_one(&after_loop);
  }
  if (after_loop != 0) {
    printf("loop barrier, %d threads: %d threads went on after it\n", nthreads,
           after_loop);
    return 1;
  }
  return 0;
}

// A thread cancels the region after an explicit barrier that all threads
// complete; the others see the cancellation at the next barrier
static int cancel_after_barrier(int nthreads, int canceller) {
  int after_second = 0;
#pragma omp parallel num_threads(nthreads)
  {
#pragma omp barrier
    if (omp_get_thread_num() == canceller) {
#pragma omp cancel parallel
    }
#pragma omp barrier
    add_one(&after_second);
  }
  if (after_second != 0) {
    printf("after a barrier, %d threads, thread %d cancels: %d threads went on "
           "after the next\n",
           nthreads, canceller, after_second);
    return 1;
  }
  return 0;
}

// The primary thread cancels, after it has released the others
static int after_barrier(int nthreads) {
  return cancel_after_barrier(nthreads, 0);
}

// The first worker that the barrier releases cancels, often before the last
// one is released
static int worker_after_barrier(int nthreads) {
  return cancel_after_barrier(nthreads, 1);
}

// A region without a cancel construct, whose barriers are the default ones of
// the runtime, after each case: the barriers of the cases must leave the
// barrier state of the team's threads as they found it
static int plain_barriers(int nthreads) {
  int arrived = 0, early = 0;
#pragma omp parallel num_threads(nthreads)
  {
    add_one(&arrived);
#pragma omp barrier
    if (read_count(&arrived) != nthreads)
      add_one(&early);
#pragma omp barrier
  }
  if (early != 0) {
    printf("plain barrier, %d threads: %d threads left it early\n", nthreads,
           early);
    return 1;
  }
  return 0;
}

// With an argument from 1 to 5, runs only that case
int main(int argc, char **argv) {
  int (*cases[])(int) = {late, explicit_barrier, loop_barrier, after_barrier,
                         worker_after_barrier};
  int only = argc > 1 ? atoi(argv[1]) : 0;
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
    for (int nthreads = 2; nthreads <= 4; nthreads += 2) {
      for (int c = 0; c < 5; ++c) {
        if (only == 0 || only == c + 1) {
          errors += cases[c](nthreads);
          errors += plain_barriers(nthreads);
        }
      }
    }
  }
  if (only == 0 || only == 5) {
    for (int repeat = 0; repeat < REPEATS; ++repeat) {
      errors += worker_after_barrier(4);
      errors += plain_barriers(4);
    }
  }
  if (errors) {
    printf("failed: %d errors\n", errors);
    return 1;
  }
  printf("passed\n");
  return 0;
}
