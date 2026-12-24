// RUN: %libomp-compile && env KMP_BLOCKTIME=0 %libomp-run
// RUN: env OMP_WAIT_POLICY=passive %libomp-run
// RUN: env KMP_BLOCKTIME=0 KMP_PLAIN_BARRIER_PATTERN=hier,hier %libomp-run
// RUN: env KMP_BLOCKTIME=0 KMP_PLAIN_BARRIER_PATTERN=dist,dist %libomp-run
// REQUIRES: multicpu
//
// With a blocktime of 0, the default on hybrid processors, a thread that finds
// no tasks at a barrier goes to sleep at once. The first task of a task team
// sets tt_found_tasks and then wakes the threads that are asleep at the
// barrier, those whose th_sleep_loc it finds set. A thread that had found no
// tasks before that store but set th_sleep_loc after that load slept with the
// task queued, until a thread that runs tasks woke it or the barrier ended:
// ompt/tasks/untied_task.c, whose primary thread waits for its task at no task
// scheduling point, hung now and then. OpenMP lets a task wait for its
// creator's next scheduling point, but libomp means the threads idle at a
// barrier to run it. A passive thread sleeps whenever it finds no task to run,
// and each queued task wakes one thread whose th_sleep_loc it finds set, with
// the same window between the thread's look and its th_sleep_loc.
//
// The primary thread creates a task and waits for the other thread, which is
// at the barrier, to run it, also at no scheduling point. It creates the task
// at a different moment of the other thread's arrival at the barrier in each
// round, so that some rounds fall into that window. A missed wakeup leaves the
// task queued until the primary thread reaches the barrier too, while a busy
// machine only delays the task, so a round whose task has not run after
// TIMEOUT seconds fails the test. Without the fix, on an Apple M2 Max, most
// runs had one in their first 700 rounds, at a step where the primary thread
// spins about as long as the other. The RUN lines cover the condition-variable
// sleep of active and of passive waits, and the flags of the hierarchical and
// the distributed barrier.

#include <stdio.h>
#include <stdlib.h>
#include <omp.h>

#define ROUNDS 20000
#define STEPS 200
#define TIMEOUT 30.0

static volatile int sink;
static int arrived, ran;

static void spin(long iterations) {
  long i;
  for (i = 0; i < iterations; ++i)
    sink = (int)i;
}

int main(void) {
  int missed = 0, team_size = 2;
  long per_us, worker_delay, step;
  double start, waited = 0;

  // The two threads spin for each other, which takes two processors; lit's
  // multicpu counts those of the machine, not those that the process may use.
  if (omp_get_num_procs() < 2) {
    printf("passed: skipped, %d processor\n", omp_get_num_procs());
    return EXIT_SUCCESS;
  }

  // Iterations of spin() per microsecond.
  start = omp_get_wtime();
  spin(50000000);
  per_us = (long)(50000000 / ((omp_get_wtime() - start) * 1e6)) + 1;
  // The other thread spins 2 us before the barrier, and the primary thread
  // 0 to 4 us before it creates the task, so that the task comes before the
  // other thread reaches the barrier in some rounds and after it sleeps there
  // in others.
  worker_delay = 2 * per_us;
  step = 4 * per_us / STEPS + 1;

#pragma omp parallel num_threads(2)
  {
    int round;
    // With one thread the primary thread would wait for the other forever.
    if (omp_get_num_threads() != 2) {
      team_size = omp_get_num_threads();
      round = ROUNDS;
    } else {
      round = 0;
    }
    while (++round <= ROUNDS) {
      if (omp_get_thread_num() != 0) {
#pragma omp atomic write
        arrived = round;
        spin(worker_delay);
      } else {
        int seen = 0, done = 0;
        double wait_start;
        while (seen != round) {
#pragma omp atomic read
          seen = arrived;
        }
        spin(step * (round % STEPS));
#pragma omp task firstprivate(round)
        {
#pragma omp atomic write
          ran = round;
        }
        // No task scheduling point: only the other thread can run the task.
        wait_start = omp_get_wtime();
        while (done != round && omp_get_wtime() - wait_start < TIMEOUT) {
#pragma omp atomic read
          done = ran;
        }
        if (done != round) {
          missed = round;
          waited = omp_get_wtime() - wait_start;
        }
      }
      // A scheduling point, where the primary thread runs a task that waited.
#pragma omp barrier
      if (missed)
        break;
    }
  }

  if (team_size != 2) {
    printf("FAIL: a team of %d threads instead of 2\n", team_size);
    return EXIT_FAILURE;
  }
  if (missed) {
    printf("FAIL: in round %d of %d the task waited %.1f s while the other "
           "thread was at the barrier\n",
           missed, ROUNDS, waited);
    return EXIT_FAILURE;
  }
  printf("passed: %d rounds\n", ROUNDS);
  return EXIT_SUCCESS;
}
