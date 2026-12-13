// RUN: %clang-generic -O2 -dynamiclib -DKERNEL %s -o %t.dylib
// RUN: %clang %s -o %t
// RUN: env OMP_TARGET_OFFLOAD=MANDATORY /usr/bin/leaks --atExit -- %t %t.dylib > %t.log 2>&1
// RUN: %fcheck-generic < %t.log
// REQUIRES: darwin-leaks, nvidiagpu
// CHECK-DAG: 8 device runs completed
// CHECK-DAG: 0 leaks for 0 total leaked bytes

#ifdef KERNEL
#include <omp.h>

int run_kernel(void) {
  int value = 0;
#pragma omp target map(from : value)
  value = omp_is_initial_device() ? -1 : 42;
  return value == 42;
}
#else
#include <dlfcn.h>
#include <stdio.h>

int main(int argc, char **argv) {
  if (argc != 2)
    return 1;
  // Loading and unloading the sole image repeatedly makes leaks observable
  // even when a stale stack word retains the last plugin at process exit.
  for (int i = 0; i < 8; ++i) {
    void *lib = dlopen(argv[1], RTLD_NOW | RTLD_LOCAL);
    if (!lib) {
      fprintf(stderr, "%s\n", dlerror());
      return 1;
    }
    int (*run)(void) = (int (*)(void))dlsym(lib, "run_kernel");
    if (!run || !run() || dlclose(lib))
      return 1;
  }
  puts("8 device runs completed");
  return 0;
}
#endif
