// A declare target global whose constructor and destructor the compiler cannot evaluate at compile time: both store
// through a volatile pointer. The device image therefore keeps the kernels nvptx$device$init and nvptx$device$fini and
// the __init_array_object_* and __fini_array_object_* variables, which the plugin must find and run (for a PTX image
// too, which has no symbol table). The constructors of ctor_dtor.cpp and global_constructor.cpp are folded into static
// initializers, so they pass with no constructor run.
//
// The device destructor runs when the runtime shuts down, when the host can no longer read the device copy, so the
// second run checks in the runtime's debug output that the plugin found the destructor's table and that running it
// did not fail.
//
// RUN: %libomptarget-compilexx-generic
// RUN: env OMP_TARGET_OFFLOAD=MANDATORY %libomptarget-run-generic | %fcheck-generic
// RUN: env OMP_TARGET_OFFLOAD=MANDATORY LIBOMPTARGET_DEBUG=1 %libomptarget-run-generic 2>&1 \
// RUN:   | %fcheck-generic -check-prefix=DEBUG
// RUN: %libomptarget-compileoptxx-generic
// RUN: env OMP_TARGET_OFFLOAD=MANDATORY %libomptarget-run-generic | %fcheck-generic
// RUN: env OMP_TARGET_OFFLOAD=MANDATORY LIBOMPTARGET_DEBUG=1 %libomptarget-run-generic 2>&1 \
// RUN:   | %fcheck-generic -check-prefix=DEBUG
// REQUIRES: gpu
// REQUIRES: libomptarget-debug

#include <cstdio>
#include <omp.h>

struct S {
  S() {
    volatile int *P = &I;
    *P = omp_is_initial_device() ? 1 : 2;
  }
  ~S() {
    volatile int *P = &I;
    *P = 3;
  }
  int I;
};

S s;
#pragma omp declare target(s)

int main() {
  int OnDevice = -1;
#pragma omp target map(from : OnDevice)
  OnDevice = s.I;

  // 2: the device constructor ran; 0: it did not; 1: the device copy came
  // from the host.
  // CHECK: host 1 device 2
  // DEBUG: global symbol '__init_array_object_
  // DEBUG: host 1 device 2
  printf("host %d device %d\n", s.I, OnDevice);
  fflush(stdout);
}

// DEBUG: global symbol '__fini_array_object_
// DEBUG-NOT: Failed to deinit
