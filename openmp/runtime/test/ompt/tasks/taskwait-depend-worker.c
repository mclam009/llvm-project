// clang-format off
// RUN: %libomp-compile-and-run | %sort-threads | FileCheck %s
// REQUIRES: ompt

// taskwait with depend clause was introduced with gcc-9
// UNSUPPORTED: gcc-4, gcc-5, gcc-6, gcc-7, gcc-8

// icc does not yet support taskwait with depend clause
// XFAIL: icc

// support for taskwait with depend clause introduced in clang-14
// UNSUPPORTED: clang-5, clang-6, clang-6, clang-8, clang-9, clang-10, clang-11, clang-12, clang-13
// clang-format on

// The thread's OMPT task data holds the data of a taskwait with depend clause.
// It is not free when a worker's join barrier keeps the data of its implicit
// task there (for the task's end events), or when the thread runs the task
// while it waits in another taskwait with depend clause: the taskwait failed
// KMP_ASSERT(taskwait_task_data->ptr == NULL) under a tool that sets task data,
// as this test's tool does. A worker's join barrier reports the end of the
// implicit task with the data in the field, so a taskwait in a task that the
// worker runs there must leave the field as it found it. (The taskwait gives
// the field back, and __kmp_invoke_task restores it around the task as well.)

#include "callback.h"
#include <omp.h>

int main() {
  int x = 0, y = 0, z = 0, done = 0, w = 0;
  // Thread 1 is a worker that has left a join barrier.
#pragma omp parallel num_threads(2)
  { print_ids(0); }

#pragma omp parallel num_threads(2) shared(x, y, z)
  {
    if (omp_get_thread_num() == 1) {
#pragma omp task depend(out : x) shared(x)
      x = 1;
      // A task that this thread may run while it waits below, or in the join
      // barrier.
#pragma omp task shared(y, z)
      {
#pragma omp task depend(out : z) shared(z)
        z = 1;
#pragma omp taskwait depend(in : z)
        y = z;
      }
#pragma omp taskwait depend(in : x)
    }
  }

  // Thread 1 runs its task in the join barrier, as the primary thread waits
  // for the task outside the barrier and so cannot take it.
#pragma omp parallel num_threads(2) shared(done, w)
  {
    if (omp_get_thread_num() == 1) {
      printf("%" PRIu64 ": worker of the third region\n",
             ompt_get_thread_data()->value);
      print_ids(0);
#pragma omp task shared(done, w)
      {
#pragma omp task depend(out : w) shared(w)
        w = 1;
#pragma omp taskwait depend(in : w)
        OMPT_SIGNAL(done);
      }
    } else {
      OMPT_WAIT(done, 1);
    }
  }
  // The worker ends its implicit task in the barrier when it finds the
  // region's tasks done, with the data in the field. Give it the time: the end
  // of the program can release it first, and the end then comes from the tail
  // of its fork barrier, with the task's own data.
  delay(100000);
  printf("worker taskwait depend: x=%d y=%d w=%d\n", x, y, w);
  return 0;
}

// clang-format off
// CHECK: 0: NULL_POINTER=[[NULL:.*$]]
// CHECK: worker taskwait depend: x=1 y=1 w=1

// The end of the worker's implicit task in the third region has the data of
// its begin.
// CHECK: {{^}}[[WORKER:[0-9]+]]: worker of the third region
// CHECK: {{^}}[[WORKER]]: task level 0: parallel_id={{[0-f]+}}, task_id=[[WTASK:[0-f]+]]
// CHECK-NOT: {{^}}[[WORKER]]: ompt_event_implicit_task_end
// CHECK: {{^}}[[WORKER]]: ompt_event_implicit_task_end: parallel_id={{[0-f]+}}, task_id=[[WTASK]]
// clang-format on
