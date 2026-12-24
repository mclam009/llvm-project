// RUN: %libomp-compile && env OMP_CANCELLATION=true %libomp-run | FileCheck %s
// REQUIRES: ompt

// __kmpc_sections_init, __kmpc_next_section and __kmpc_end_sections run a
// sections construct through the dispatch buffers (MSVC's code; Clang and GCC
// do not emit them, so the test calls them directly). In a team, a thread's
// part of such a construct had a work begin event but no end, also when it ran
// to the end of the construct.

#include <omp-tools.h>
#include <omp.h>
#include <stdio.h>

int __kmpc_global_thread_num(void *loc);
int __kmpc_sections_init(void *loc, int gtid);
int __kmpc_next_section(void *loc, int gtid, int sections);
void __kmpc_end_sections(void *loc, int gtid);
void __kmpc_barrier(void *loc, int gtid);
int __kmpc_cancel(void *loc, int gtid, int kind);
int __kmpc_cancellationpoint(void *loc, int gtid, int kind);
int __kmpc_cancel_barrier(void *loc, int gtid);
#define CANCEL_SECTIONS 3
#define SECTIONS 8

static int begins = 0;
static int ends = 0;

static void on_work(ompt_work_t type, ompt_scope_endpoint_t endpoint,
                    ompt_data_t *parallel_data, ompt_data_t *task_data,
                    uint64_t count, const void *codeptr_ra) {
  if (type == ompt_work_sections)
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

// A sections construct on `threads` threads; with `cancel`, the thread that
// gets the first section cancels the construct and the others leave it at a
// cancellation point
static void run(const char *what, int threads, int cancel) {
  int executed = 0, team = 0;
#pragma omp parallel num_threads(threads) shared(executed, team)
  {
    int gtid = __kmpc_global_thread_num(NULL);
    if (omp_get_thread_num() == 0)
      team = omp_get_num_threads();
    if (__kmpc_sections_init(NULL, gtid)) {
      for (int s = __kmpc_next_section(NULL, gtid, SECTIONS); s < SECTIONS;
           s = __kmpc_next_section(NULL, gtid, SECTIONS)) {
        if (cancel && s == 0 && __kmpc_cancel(NULL, gtid, CANCEL_SECTIONS))
          break;
        if (cancel && __kmpc_cancellationpoint(NULL, gtid, CANCEL_SECTIONS))
          break;
        __atomic_fetch_add(&executed, 1, __ATOMIC_RELAXED);
      }
    } else {
      // Not in a team: the thread runs every section
      __atomic_fetch_add(&executed, SECTIONS, __ATOMIC_RELAXED);
    }
    __kmpc_end_sections(NULL, gtid);
    if (cancel)
      __kmpc_cancel_barrier(NULL, gtid);
    else
      __kmpc_barrier(NULL, gtid);
  }
  int ok = begins == team && ends == begins && (cancel || executed == SECTIONS);
  printf("%s: %d threads, %d begins, %d ends, %d sections: %s\n", what, team,
         begins, ends, executed, ok ? "ok" : "MISMATCH");
  errors += !ok;
  begins = 0;
  ends = 0;
}

int main() {
  if (!omp_get_cancellation()) {
    printf("cancellation is disabled\n");
    return 1;
  }
  run("team", 4, 0);
  run("cancelled", 4, 1);
  run("serialized", 1, 0);
  return errors;
}

// CHECK-NOT: could not register
// CHECK: team: {{[0-9]+}} threads, {{[0-9]+}} begins, {{[0-9]+}} ends,
// CHECK-SAME: 8 sections: ok
// CHECK: cancelled: {{[0-9]+}} threads, {{[0-9]+}} begins, {{[0-9]+}} ends,
// CHECK-SAME: sections: ok
// CHECK: serialized: 1 threads, 1 begins, 1 ends, 8 sections: ok
