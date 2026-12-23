// RUN: %libomp-compile && env OMP_CANCELLATION=true %libomp-run | FileCheck %s
// REQUIRES: ompt
// GCC schedules static loops without the runtime, so they have no work events
// UNSUPPORTED: gcc

// Every thread that begins a worksharing loop or sections construct ends it,
// also when it leaves the construct at a cancellation point. A thread that left
// a dynamically scheduled loop at a cancel or cancellation point construct got
// no work end event: the event came only when __kmp_dispatch_next returned 0.
// Clang's sections are statically scheduled, so their case is a control; the
// case of GCC's sections is not.

#include <omp-tools.h>
#include <omp.h>
#include <stdbool.h>
#include <stdio.h>

// GCC lowers a sections construct to these entry points, which run it through
// __kmp_dispatch_init as a dynamically scheduled loop. Clang schedules sections
// statically, so the test calls them directly.
unsigned GOMP_sections_start(unsigned count);
unsigned GOMP_sections_next(void);
bool GOMP_sections_end_cancel(void);
bool GOMP_cancel(int which, bool do_cancel);
bool GOMP_cancellation_point(int which);
#define GOMP_CANCEL_SECTIONS 4

#define N 1000

static int begins = 0;
static int ends = 0;

static void on_work(ompt_work_t type, ompt_scope_endpoint_t endpoint,
                    ompt_data_t *parallel_data, ompt_data_t *task_data,
                    uint64_t count, const void *codeptr_ra) {
  if (type == ompt_work_loop || type == ompt_work_loop_static ||
      type == ompt_work_loop_dynamic || type == ompt_work_loop_guided ||
      type == ompt_work_loop_other || type == ompt_work_sections)
    __atomic_fetch_add(endpoint == ompt_scope_begin ? &begins : &ends, 1,
                       __ATOMIC_RELAXED);
}

static int on_initialize(ompt_function_lookup_t lookup, int initial_device_num,
                         ompt_data_t *tool_data) {
  ompt_set_callback_t set_callback =
      (ompt_set_callback_t)lookup("ompt_set_callback");
  if (set_callback(ompt_callback_work, (ompt_callback_t)on_work) !=
      ompt_set_always)
    printf("could not register the work callback\n");
  return 1;
}

static void on_finalize(ompt_data_t *tool_data) {}

ompt_start_tool_result_t *ompt_start_tool(unsigned int omp_version,
                                          const char *runtime_version) {
  static ompt_start_tool_result_t result = {on_initialize, on_finalize, {0}};
  return &result;
}

static int errors = 0;

// Each of the region's threads began `constructs` constructs: as many ends
static void report(const char *what, int threads, int constructs) {
  int ok = begins == threads * constructs && ends == begins;
  printf("%s: %d threads, %d begins, %d ends: %s\n", what, threads, begins,
         ends, ok ? "ok" : "MISMATCH");
  errors += !ok;
  begins = 0;
  ends = 0;
}

// A loop that the thread that runs iteration 0 cancels; the other threads leave
// it at a cancellation point or when its iterations run out
#define CANCELLED_LOOP(schedule_clause)                                        \
  _Pragma(schedule_clause) for (int i = 0; i < N; i++) {                       \
    if (i == 0) {                                                              \
      _Pragma("omp cancel for")                                                \
    }                                                                          \
    _Pragma("omp cancellation point for")                                      \
  }

int main() {
  int threads = 0;
  if (!omp_get_cancellation()) {
    printf("cancellation is disabled\n");
    return 1;
  }
#pragma omp parallel num_threads(4) shared(threads)
  {
    if (omp_get_thread_num() == 0)
      threads = omp_get_num_threads();
    CANCELLED_LOOP("omp for schedule(dynamic, 1)")
  }
  report("dynamic", threads, 1);

#pragma omp parallel num_threads(4) shared(threads)
  {
    if (omp_get_thread_num() == 0)
      threads = omp_get_num_threads();
    CANCELLED_LOOP("omp for schedule(guided, 1)")
  }
  report("guided", threads, 1);

  // A serialized team
#pragma omp parallel num_threads(1) shared(threads)
  {
    if (omp_get_thread_num() == 0)
      threads = omp_get_num_threads();
    CANCELLED_LOOP("omp for schedule(dynamic, 1)")
  }
  report("serialized dynamic", threads, 1);

  // The cancellation of the static loop does not end the dynamic loop again
#pragma omp parallel num_threads(4) shared(threads)
  {
    if (omp_get_thread_num() == 0)
      threads = omp_get_num_threads();
    CANCELLED_LOOP("omp for schedule(dynamic, 1)")
    CANCELLED_LOOP("omp for schedule(static, 1)")
  }
  report("dynamic, then static", threads, 2);

#pragma omp parallel num_threads(4) shared(threads)
  {
    if (omp_get_thread_num() == 0)
      threads = omp_get_num_threads();
#pragma omp sections
    {
#pragma omp section
      {
#pragma omp cancel sections
      }
#pragma omp section
      {
#pragma omp cancellation point sections
      }
    }
  }
  report("sections", threads, 1);

  // GCC's sections; the thread that runs the first section cancels them
#pragma omp parallel num_threads(4) shared(threads)
  {
    if (omp_get_thread_num() == 0)
      threads = omp_get_num_threads();
    for (unsigned s = GOMP_sections_start(8); s != 0;
         s = GOMP_sections_next()) {
      if (s == 1 && GOMP_cancel(GOMP_CANCEL_SECTIONS, true))
        break;
      if (GOMP_cancellation_point(GOMP_CANCEL_SECTIONS))
        break;
    }
    GOMP_sections_end_cancel();
  }
  report("GCC's sections", threads, 1);
  return errors;
}

// CHECK-NOT: could not register
// CHECK: dynamic: {{[0-9]+}} threads, {{[0-9]+}} begins, {{[0-9]+}} ends: ok
// CHECK: guided: {{[0-9]+}} threads, {{[0-9]+}} begins, {{[0-9]+}} ends: ok
// CHECK: serialized dynamic: 1 threads, 1 begins, 1 ends: ok
// CHECK: dynamic, then static: {{[0-9]+}} threads, {{[0-9]+}} begins,
// CHECK-SAME: {{[0-9]+}} ends: ok
// CHECK: {{^}}sections: {{[0-9]+}} threads, {{[0-9]+}} begins, {{[0-9]+}} ends: ok
// CHECK: GCC's sections: {{[0-9]+}} threads, {{[0-9]+}} begins,
// CHECK-SAME: {{[0-9]+}} ends: ok
