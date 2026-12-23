// clang-format off
// RUN: %libomp-compile-and-run | %sort-threads | FileCheck %s
// REQUIRES: ompt

// Checked with Clang, which sends a taskwait with depend clause and an
// undeferred task with depend clause to __kmpc_omp_taskwait_deps_51.
// UNSUPPORTED: gcc

// icc does not yet support taskwait with depend clause
// XFAIL: icc

// inoutset and omp_all_memory were introduced in clang-15
// UNSUPPORTED: clang-5, clang-6, clang-6, clang-8, clang-9, clang-10, clang-11, clang-12, clang-13, clang-14
// clang-format on

// The dependences of a taskwait with depend clause, and of an undeferred task
// with depend clause, that the tool gets: the runtime stored the types of
// mutexinoutset and inoutset one element past the end of the array, and gave
// omp_all_memory no type.

#include "callback.h"
#include <omp.h>

int main() {
  int x = 0, y = 0;
#pragma omp parallel num_threads(2)
  {
#pragma omp master
    {
      print_ids(0);
      printf("%" PRIu64 ": address of x: %p, address of y: %p\n",
             ompt_get_thread_data()->value, &x, &y);
#pragma omp task depend(out : x, y)
      {
        x++;
        y++;
      }
#pragma omp taskwait depend(inoutset : x)
#pragma omp task if (0) depend(mutexinoutset : y)
      { y++; }
#pragma omp task if (0) depend(in : x) depend(inoutset : y)
      { y++; }
#pragma omp task if (0) depend(inout : omp_all_memory)
      { x++; }
    }
  }
  printf("%" PRIu64 ": x=%d y=%d\n", ompt_get_thread_data()->value, x, y);
  return 0;
}

// clang-format off
// Check if libomp supports the callbacks for this test.
// CHECK-NOT: {{^}}0: Could not register callback 'ompt_callback_task_create'
// CHECK-NOT: {{^}}0: Could not register callback 'ompt_callback_dependences'

// CHECK: {{^}}0: NULL_POINTER=[[NULL:.*$]]

// CHECK: {{^}}[[MASTER_ID:[0-9]+]]: address of x: [[ADDRX:(0x)?[0-f]+]],
// CHECK-SAME: address of y: [[ADDRY:(0x)?[0-f]+]]

// Clang sends depend(out : ...) of a task as in and out, which is inout
// CHECK: {{^}}[[MASTER_ID]]: ompt_event_dependences:
// CHECK-SAME: deps=[([[ADDRX]], ompt_dependence_type_inout),
// CHECK-SAME: ([[ADDRY]], ompt_dependence_type_inout)], ndeps=2

// Each construct below has a taskwait task for its dependences; an undeferred
// task is then created (without dependences) and run.

// taskwait depend(inoutset : x)
// CHECK: {{^}}[[MASTER_ID]]: ompt_event_task_create: {{.*}}, new_task_id=[[TASKWAIT:[0-f]+]], codeptr_ra={{[^,]+}}, task_type=ompt_task_taskwait|
// CHECK: {{^}}[[MASTER_ID]]: ompt_event_dependences: task_id=[[TASKWAIT]],
// CHECK-SAME: deps=[([[ADDRX]], ompt_dependence_type_inoutset)], ndeps=1

// task if (0) depend(mutexinoutset : y)
// CHECK: {{^}}[[MASTER_ID]]: ompt_event_task_create: {{.*}}, new_task_id=[[MUTEX:[0-f]+]], codeptr_ra={{[^,]+}}, task_type=ompt_task_taskwait|
// CHECK: {{^}}[[MASTER_ID]]: ompt_event_dependences: task_id=[[MUTEX]],
// CHECK-SAME: deps=[([[ADDRY]], ompt_dependence_type_mutexinoutset)], ndeps=1

// task if (0) depend(in : x) depend(inoutset : y)
// CHECK: {{^}}[[MASTER_ID]]: ompt_event_task_create: {{.*}}, new_task_id=[[TWO:[0-f]+]], codeptr_ra={{[^,]+}}, task_type=ompt_task_taskwait|
// CHECK: {{^}}[[MASTER_ID]]: ompt_event_dependences: task_id=[[TWO]],
// CHECK-SAME: deps=[([[ADDRX]], ompt_dependence_type_in),
// CHECK-SAME: ([[ADDRY]], ompt_dependence_type_inoutset)], ndeps=2

// task if (0) depend(inout : omp_all_memory)
// CHECK: {{^}}[[MASTER_ID]]: ompt_event_task_create: {{.*}}, new_task_id=[[ALL:[0-f]+]], codeptr_ra={{[^,]+}}, task_type=ompt_task_taskwait|
// CHECK: {{^}}[[MASTER_ID]]: ompt_event_dependences: task_id=[[ALL]],
// CHECK-SAME: deps=[({{[^,]+}}, ompt_dependence_type_out_all_memory)], ndeps=1

// CHECK: {{^}}[[MASTER_ID]]: x=2 y=3
// clang-format on
