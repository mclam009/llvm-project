// A targetsync interop object whose stream cannot be made is not made: init
// gives omp_interop_none and the program goes on. Before, libomptarget set the
// owner of the null object it got from the plugin (SIGSEGV), the plugin leaked
// the object it had allocated, and the stream pool kept the stream that it
// could not make as an empty entry, which the next object got.
//
// The CUDA driver is CuMetal with a cuStreamCreate that fails on request. The
// pool starts with one stream: the first object takes it, the second needs a
// new one, and so does the third, after the driver makes streams again.
//
// RUN: %clang -dynamiclib %S/Inputs/cumetal_failing_streams.c \
// RUN:   -o %t.driver.dylib -Wl,-reexport_library,%cumetal_library \
// RUN:   -Wl,-rpath,%cumetal_dir
// RUN: %libomptarget-compile-generic
// RUN: env OMP_TARGET_OFFLOAD=MANDATORY CUMETAL_LIBRARY=%t.driver.dylib \
// RUN:   LIBOMPTARGET_NUM_INITIAL_STREAMS=1 %libomptarget-run-generic 2>&1 \
// RUN:   | %fcheck-generic
//
// REQUIRES: cumetal

#include <dlfcn.h>
#include <omp.h>
#include <stdio.h>

static void *stream_of(omp_interop_t obj) {
  int rc = -1;
  void *stream = omp_get_interop_ptr(obj, omp_ipr_targetsync, &rc);
  return rc == omp_irc_success ? stream : NULL;
}

int main(void) {
  setvbuf(stdout, NULL, _IONBF, 0);
  int dev = omp_get_default_device();

  omp_interop_t first = omp_interop_none;
#pragma omp interop init(targetsync : first) device(dev)
  void *first_stream = stream_of(first);
  // CHECK: first stream 1
  printf("first stream %d\n", first_stream != NULL);

  void (*fail_streams)(int) =
      (void (*)(int))dlsym(RTLD_DEFAULT, "cumetal_fail_streams");
  // CHECK: driver control 1
  printf("driver control %d\n", fail_streams != NULL);
  if (!fail_streams)
    return 1;

  fail_streams(1);
  omp_interop_t failed = omp_interop_none;
#pragma omp interop init(targetsync : failed) device(dev)
  // CHECK: Failure to create interop object for device 0: {{.*}}cuStreamCreate
  // CHECK: failed init none 1
  printf("failed init none %d\n", failed == omp_interop_none);
  fail_streams(0);

  omp_interop_t later = omp_interop_none;
#pragma omp interop init(targetsync : later) device(dev)
  void *later_stream = stream_of(later);
  // CHECK: later stream 1, another 1
  printf("later stream %d, another %d\n", later_stream != NULL,
         later_stream != first_stream);
#pragma omp interop use(later)
#pragma omp interop destroy(later)
#pragma omp interop destroy(first)
  // CHECK: done
  printf("done\n");
  return 0;
}

// CHECK-NOT: {{[Ee]rror|Failure}}
