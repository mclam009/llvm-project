// RUN: %libomptarget-compileopt-generic
// RUN: env OMP_TARGET_OFFLOAD=MANDATORY %libomptarget-run-generic

#include <omp.h>
#include <stdio.h>

int main(void) {
  enum { N = 8192 };
  long expected = 0;
  for (int i = 0; i < N; ++i)
    expected += i % 17 + 1;

  long serial = 0, parallel = 0, nested = 0;
  int on_host = 1;
  // OpenMPOpt may run this generic region in SPMD mode but only the
  // initial thread in each team reaches the reduction.
#pragma omp target teams distribute reduction(+ : serial) map(from : on_host)
  for (int i = 0; i < N; ++i) {
    serial += i % 17 + 1;
    if (i == 0)
      on_host = omp_is_initial_device();
  }

  // The combined construct still needs the entire workgroup.
#pragma omp target teams distribute parallel for num_teams(128) reduction(+ : parallel)
  for (int i = 0; i < N; ++i)
    parallel += i % 17 + 1;

#pragma omp target teams distribute num_teams(128) reduction(+ : nested)
  for (int row = 0; row < N / 32; ++row) {
    long row_sum = 0;
#pragma omp parallel for reduction(+ : row_sum)
    for (int col = 0; col < 32; ++col)
      row_sum += (row * 32 + col) % 17 + 1;
    nested += row_sum;
  }

  printf("initial device=%d, teams=%ld, combined=%ld, nested=%ld, expected=%ld\n",
         on_host, serial, parallel, nested, expected);
  return on_host || serial != expected || parallel != expected || nested != expected;
}
