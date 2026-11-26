// The CUDA plugin on macOS drives CuMetal, which has no cuCtxGetLimit or
// cuCtxSetLimit (dynamic_cuda/cuda.cpp gives the plugin stubs of them). Device
// initialization reads the stack and heap size limits through the stubs, and
// a stack or heap size that the user asks for is reported as ignored, not
// acknowledged; the program runs either way.
//
// RUN: %libomptarget-compile-generic
// RUN: env OMP_TARGET_OFFLOAD=MANDATORY %libomptarget-run-generic 2>&1 \
// RUN:   | %fcheck-generic --check-prefix=DEFAULT
// RUN: env OMP_TARGET_OFFLOAD=MANDATORY LIBOMPTARGET_STACK_SIZE=4096 \
// RUN:   LIBOMPTARGET_HEAP_SIZE=1048576 %libomptarget-run-generic 2>&1 \
// RUN:   | %fcheck-generic --check-prefix=SET
//
// REQUIRES: cumetal

#include <omp.h>
#include <stdio.h>

int main(void) {
  int sum = 0, on_device = 0;
#pragma omp target teams distribute parallel for reduction(+ : sum)            \
    map(tofrom : sum, on_device)
  for (int i = 0; i < 100; ++i) {
    sum += i;
    if (i == 0)
      on_device = !omp_is_initial_device();
  }
  printf("sum %d on the %s\n", sum, on_device ? "device" : "host");
  return 0;
}

// DEFAULT-NOT: is ignored
// DEFAULT: sum 4950 on the device
// DEFAULT-NOT: is ignored

// SET: CUDA message: {{.*}} LIBOMPTARGET_STACK_SIZE=4096 is ignored
// SET: CUDA message: {{.*}} LIBOMPTARGET_HEAP_SIZE=1048576 is ignored
// SET: sum 4950 on the device
