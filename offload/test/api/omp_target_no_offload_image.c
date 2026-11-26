// A program compiled for offloading whose device image is never registered: the
// host object alone (--offload-host-only), linked without the linker wrapper.
// Its target constructs call the __tgt_* entry points with no plugin manager,
// which crashed (checkDevice dereferenced it). They run on the host, unless
// offloading is mandatory, when the first one stops with a message.
//
// RUN: %clang %openmp_flags %cuda_flags %flags %flags_clang -fopenmp-targets=%target_triple --offload-host-only \
// RUN:   -c %s -o %t.o
// RUN: %clang %openmp_flags %flags %t.o -o %t -lomptarget
// RUN: %t | %fcheck-generic
// RUN: env OMP_TARGET_OFFLOAD=MANDATORY %not --crash %t 2>&1 | %fcheck-generic --check-prefix=MANDATORY

#include <omp.h>
#include <stdio.h>

int main(void) {
  int X = 0, A[4] = {0};
#pragma omp target enter data map(to : A)
#pragma omp target map(tofrom : X)
  X = omp_is_initial_device();
#pragma omp target update from(A)
#pragma omp target exit data map(delete : A)
#pragma omp target teams distribute parallel for map(tofrom : A)
  for (int I = 0; I < 4; ++I)
    A[I] = I;
#pragma omp target data map(tofrom : X)
  {
  }
#pragma omp target nowait map(tofrom : X)
  X += 1;
#pragma omp taskwait
  // CHECK: initial device 2 sum 6
  printf("initial device %d sum %d\n", X, A[0] + A[1] + A[2] + A[3]);
  return 0;
}

// MANDATORY: omptarget error: The program has registered no offload image.
// MANDATORY: omptarget fatal error 1: failure of target construct while offloading is mandatory
