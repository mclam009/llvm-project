// A section of a mapping that is already present is no new mapping. On macOS the offload runtime pads a new mapping
// of an array section by the distance from its base (array_section_host_indices.c) and refuses a distance over 1 GiB;
// a section that starts more than 1 GiB past its base inside a present mapping gets no allocation, so it needs no
// padding and must not be refused.
//
// RUN: %libomptarget-compile-generic
// RUN: env OMP_TARGET_OFFLOAD=MANDATORY %libomptarget-run-generic | %fcheck-generic
// REQUIRES: gpu

#include <stdio.h>

// 1.0625 GiB of ints: the last elements are more than 1 GiB past the base.
#define N ((1L << 28) + (1L << 24))
#define TAIL 16

static int a[N];

int main(void) {
  // Negative values: CuMetal rewrites each 8-byte word of a copy to the device that is an address in the CPU mapping
  // of a device buffer to the matching GPU address, and a pair of small ints can be one (2 and 3 are 0x300000002, and
  // the CPU mapping of a buffer of this size can start at 0x300000000).
  for (long i = N - TAIL; i < N; ++i)
    a[i] = (int)(N - TAIL - i) - 1;

#pragma omp target enter data map(alloc : a[0 : N])
#pragma omp target update to(a[N - TAIL : TAIL])
  // The region maps the tail of the present mapping.
#pragma omp target map(tofrom : a[N - TAIL : TAIL])
  for (long i = N - TAIL; i < N; ++i)
    a[i] += 100;
  // So does a data region, and a region inside it.
#pragma omp target data map(tofrom : a[N - 2 * TAIL : TAIL])
  {
#pragma omp target map(tofrom : a[N - 2 * TAIL : TAIL])
    for (long i = N - 2 * TAIL; i < N - TAIL; ++i)
      a[i] = 7;
  }
#pragma omp target update from(a[N - 2 * TAIL : 2 * TAIL])
#pragma omp target exit data map(delete : a[0 : N])

  int errors = 0;
  for (long i = N - 2 * TAIL; i < N - TAIL; ++i)
    errors += a[i] != 7;
  for (long i = N - TAIL; i < N; ++i)
    errors += a[i] != (int)(N - TAIL - i) + 99;
  // CHECK: errors 0
  printf("errors %d\n", errors);
  return errors != 0;
}
