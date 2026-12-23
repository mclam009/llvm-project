// RUN: %libomp-compile && env OMP_CANCELLATION=true %libomp-run
// A cancellation point checks for the cancellation of its own construct only.
// Here one thread meets a cancellation point, or a cancel construct, of one
// construct while the team has a request for another: a cancel parallel while
// it runs a loop or sections construct, and a cancel for of a loop that it has
// yet to reach. The runtime stopped with an assertion failure (or, for a cancel
// construct, a debug assertion failure) instead of going on.
#include <omp.h>
#include <stdio.h>
#include <stdlib.h>

// libomp's extension, with the values of kmp_cancel_kind_t
int kmp_get_cancellation_status(int kind);
enum { cancel_parallel = 1, cancel_loop = 2 };

static int read_flag(int *flag) {
  int value;
#pragma omp atomic read
  value = *flag;
  return value;
}

static void set_flag(int *flag) {
#pragma omp atomic write
  *flag = 1;
}

// Thread 0 cancels the region once thread 1 is in the loop, and so never
// reaches the loop, which OpenMP allows. Thread 1 then meets the loop's
// cancellation point: the loop is not cancelled, so it runs both of its
// iterations, and leaves the region at the loop's implicit barrier.
static int point_for(void) {
  int in_loop = 0, after_point = 0, iterations = 0;
#pragma omp parallel num_threads(2)
  {
    if (omp_get_thread_num() == 0) {
      while (!read_flag(&in_loop)) {
      }
#pragma omp cancel parallel
    }
#pragma omp for schedule(static, 1)
    for (int i = 0; i < 4; ++i) {
      if (i < 0) { // never: Clang emits a loop's cancellation points only with
#pragma omp cancel for // a cancel for in it
      }
      if (i == 1) { // thread 1's first iteration
        set_flag(&in_loop);
        while (!kmp_get_cancellation_status(cancel_parallel)) {
        }
      }
#pragma omp cancellation point for
      if (i == 1)
        set_flag(&after_point);
#pragma omp atomic
      ++iterations;
    }
  }
  if (after_point != 1 || iterations != 2) {
    printf("cancellation point for: went on %d, %d iterations (expected 1, "
           "2)\n",
           after_point, iterations);
    return 1;
  }
  return 0;
}

// The same with a sections construct; thread 1 may get either section
#define SECTION_BODY                                                           \
  {                                                                            \
    if (omp_get_thread_num() < 0) {                                            \
      _Pragma("omp cancel sections")                                           \
    }                                                                          \
    set_flag(&in_sections);                                                    \
    while (!kmp_get_cancellation_status(cancel_parallel)) {                    \
    }                                                                          \
    _Pragma("omp cancellation point sections")                                 \
    _Pragma("omp atomic")                                                      \
    ++after_point;                                                             \
  }

static int point_sections(void) {
  int in_sections = 0, after_point = 0;
#pragma omp parallel num_threads(2)
  {
    if (omp_get_thread_num() == 0) {
      while (!read_flag(&in_sections)) {
      }
#pragma omp cancel parallel
    }
#pragma omp sections
    {
#pragma omp section
      SECTION_BODY
#pragma omp section
      SECTION_BODY
    }
  }
  // Thread 1 runs the section, or both, that the construct gives it
  if (after_point < 1) {
    printf("cancellation point sections: went on %d times (expected 1 or "
           "2)\n",
           after_point);
    return 1;
  }
  return 0;
}

// Thread 0 cancels the loop, which thread 1 has yet to reach. Thread 1 meets a
// cancellation point of the region first: the region is not cancelled, so it
// goes on, and then runs its iteration of the loop.
static int point_parallel(void) {
  int after_point = 0;
#pragma omp parallel num_threads(2)
  {
    if (omp_get_thread_num() == 1) {
      while (!kmp_get_cancellation_status(cancel_loop)) {
      }
#pragma omp cancellation point parallel
      set_flag(&after_point);
    }
#pragma omp for schedule(static, 1)
    for (int i = 0; i < 2; ++i) {
      if (i == 0) { // thread 0
#pragma omp cancel for
      }
    }
    if (omp_get_thread_num() < 0) {
#pragma omp cancel parallel
    }
  }
  if (after_point != 1) {
    printf("cancellation point parallel: went on %d (expected 1)\n",
           after_point);
    return 1;
  }
  return 0;
}

// Thread 1 meets a cancel for while the region is cancelled. OpenMP leaves
// concurrent cancellation of a region and a nested one unspecified: the region
// must end, whether or not thread 1 goes on with the loop.
static int cancel_for(void) {
  int in_loop = 0;
#pragma omp parallel num_threads(2)
  {
    if (omp_get_thread_num() == 0) {
      while (!read_flag(&in_loop)) {
      }
#pragma omp cancel parallel
    }
#pragma omp for schedule(static, 1)
    for (int i = 0; i < 4; ++i) {
      if (i == 1) { // thread 1's first iteration
        set_flag(&in_loop);
        while (!kmp_get_cancellation_status(cancel_parallel)) {
        }
#pragma omp cancel for
      }
    }
  }
  return 0;
}

// With an argument from 1 to 4, runs only that case
int main(int argc, char **argv) {
  int (*cases[])(void) = {point_for, point_sections, point_parallel,
                          cancel_for};
  int only = argc > 1 ? atoi(argv[1]) : 0;
  if (!omp_get_cancellation()) {
    printf("cancellation is disabled\n");
    return 1;
  }
  omp_set_dynamic(0);
  int errors = 0;
  for (int round = 0; round < 10; ++round) {
    for (int c = 0; c < 4; ++c) {
      if (only == 0 || only == c + 1)
        errors += cases[c]();
    }
  }
  if (errors) {
    printf("failed: %d errors\n", errors);
    return 1;
  }
  printf("passed\n");
  return 0;
}
