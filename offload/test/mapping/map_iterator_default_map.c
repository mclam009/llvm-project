// A variable that the map clauses of a target construct map only through list items with an iterator modifier, whose
// base it is: the list item stands for one list item per iteration, so 'map(iterator(it = 0 : 1), to : a[it])' is
// 'map(to : a[0])'. The variable is in a map clause and gets no implicit tofrom map: only the elements of the
// iterations are mapped, with the map type of the clause, and the region's a is the device's. Without an iteration
// there is no list item, and the variable is mapped tofrom as if it were in no map clause. The regions access only
// what is mapped; their stores to what is mapped 'to' stay on the device, which needs separate device memory: there
// is no run on the host.
//
// RUN: %libomptarget-compile-generic -fopenmp-version=51
// RUN: env OMP_TARGET_OFFLOAD=MANDATORY %libomptarget-run-generic | %fcheck-generic
// RUN: %libomptarget-compile-generic -fopenmp-version=52
// RUN: env OMP_TARGET_OFFLOAD=MANDATORY %libomptarget-run-generic | %fcheck-generic
// RUN: %libomptarget-compile-generic -fopenmp-version=60
// RUN: env OMP_TARGET_OFFLOAD=MANDATORY %libomptarget-run-generic | %fcheck-generic

#include <omp.h>
#include <stdio.h>

struct S {
  int x[4];
  int y;
};

int main(void) {
  // to: the device has the element's value, and nothing comes back.
  int a[8] = {3, 4, 5, 6, 7, 8, 9, 10};
  int seen = 0;
#pragma omp target map(iterator(it = 2 : 3), to : a[it]) map(from : seen)
  {
    seen = a[2];
    a[2] = 42;
  }
  // CHECK: to 5 5
  printf("to %d %d\n", seen, a[2]);

  // from: the element comes back.
  int b[8] = {0};
#pragma omp target map(iterator(it = 0 : 1), from : b[it])
  b[0] = 1;
  // CHECK: from 1 0
  printf("from %d %d\n", b[0], b[1]);

  // Members of a structure, with a bound known at run time: the device has their values, and nothing comes back.
  struct S s = {{1, 2, 3, 4}, 5};
  volatile int two = 2;
#pragma omp target map(iterator(it = 1 : two), to : s.x[it], s.y) map(from : seen)
  {
    seen = s.x[1] + s.y;
    s.x[1] = 0;
    s.y = 0;
  }
  // CHECK: member 7 2 5
  printf("member %d %d %d\n", seen, s.x[1], s.y);

  // No iteration: d is mapped tofrom.
  int d[4] = {1, 2, 3, 4};
  volatile int none = 0;
#pragma omp target map(iterator(it = 0 : none), to : d[it])
  d[3] += 7;
  // CHECK: none 11
  printf("none %d\n", d[3]);

  // Mapped before: the region finds the variable, and the end of the region does not unmap it.
#pragma omp target enter data map(to : a)
#pragma omp target map(iterator(it = 0 : 1), tofrom : a[it]) map(from : seen)
  seen = a[7];
  // CHECK: present 10 1
  printf("present %d %d\n", seen, omp_target_is_present(a, omp_get_default_device()));
#pragma omp target exit data map(delete : a)
  return 0;
}
