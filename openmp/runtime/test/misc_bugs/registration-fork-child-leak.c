// RUN: %libomp-compile -fsanitize=address
// RUN: env ASAN_OPTIONS=detect_leaks=1 %libomp-run 2>&1 | FileCheck %s
// REQUIRES: darwin
//
// A forked child that uses OpenMP registers the runtime again, in its middle
// initialization. The registration replaced the registration string that the
// child had from its parent without freeing it, and LeakSanitizer reported it
// when the child exited. The child abandons other state of its parent's
// runtime, which LeakSanitizer reports too, so the test checks only for the
// registration's allocation. LeakSanitizer runs on macOS and Linux, and Linux
// takes the same path, but this was tested only on macOS.

#include <omp.h>
#include <stdio.h>
#include <stdlib.h>
#include <sys/wait.h>
#include <unistd.h>

static int run_region(void) {
  int threads = 0;
#pragma omp parallel num_threads(2) reduction(+ : threads)
  threads += 1;
  return threads;
}

int main(void) {
  if (run_region() < 1)
    return 1;
  fflush(NULL);
  pid_t child = fork();
  if (child == -1) {
    perror("fork");
    return 1;
  }
  if (child == 0) {
    // exit(), not _exit(), so that LeakSanitizer checks the child.
    exit(run_region() >= 1 ? 0 : 1);
  }
  int status = 0;
  if (waitpid(child, &status, 0) != child || !WIFEXITED(status)) {
    fprintf(stderr, "the child did not exit\n");
    return 1;
  }
  // The child's exit status is LeakSanitizer's for the abandoned state.
  printf("child exited\n");
  return 0;
}

// CHECK-NOT: __kmp_register_library_startup
// CHECK: child exited
// CHECK-NOT: __kmp_register_library_startup
