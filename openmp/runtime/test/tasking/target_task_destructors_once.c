// RUN: %libomp-compile -rdynamic && %libomp-run | FileCheck %s
// REQUIRES: linux || darwin

// A target nowait task whose device operations are still pending when its
// routine returns is enqueued again, and later runs query its async handle
// instead of running the routine. Its destructors thunk, which destroys its
// private copies, must run once, when the task completes, not at the end of
// every run.
//
// The task is built as the compiler builds one, with
// __kmpc_omp_target_task_alloc, which makes it untied, and the offload runtime
// is emulated: the routine leaves the task's async handle set, as libomptarget
// does, and __tgt_target_nowait_query, which libomp finds with dlsym (hence
// -rdynamic), completes the operations on the third query.

#include <stddef.h>
#include <stdio.h>
#include <omp.h>

// These need to match the implementation in libomp, in kmp.h.
typedef struct ident {
  int reserved_1;
  int flags;
  int reserved_2;
  int reserved_3;
  char const *psource;
} ident_t;

struct kmp_task;
typedef int (*kmp_routine_entry_t)(int, struct kmp_task *);

typedef union kmp_cmplrdata {
  int priority;
  kmp_routine_entry_t destructors;
} kmp_cmplrdata_t;

typedef struct kmp_task {
  void *shareds;
  kmp_routine_entry_t routine;
  int part_id;
  kmp_cmplrdata_t data1;
  kmp_cmplrdata_t data2;
} kmp_task_t;

#ifdef __cplusplus
extern "C" {
#endif
int __kmpc_global_thread_num(ident_t *);
kmp_task_t *__kmpc_omp_target_task_alloc(ident_t *, int gtid, int flags,
                                         size_t sizeof_kmp_task_t,
                                         size_t sizeof_shareds,
                                         kmp_routine_entry_t task_entry,
                                         long long device_id);
int __kmpc_omp_task(ident_t *, int gtid, kmp_task_t *);
void **__kmpc_omp_get_target_async_handle_ptr(int gtid);
void __tgt_target_nowait_query(void **handle);
#ifdef __cplusplus
}
#endif

// Tied, with a destructors thunk: the flags that the compiler passes for a
// target nowait task with a firstprivate variable of a class type. The runtime
// makes a target task untied.
#define TASK_FLAGS 9
#define DEVICE_ID -1
#define QUERIES 3

static int routine_runs, queries, destructor_runs;
static int pending;

static void query(void **handle) {
  int n;
#pragma omp atomic capture
  n = ++queries;
  if (n == QUERIES)
    *handle = NULL;
}

// The emulated offload runtime's query of a task's pending operations.
void __tgt_target_nowait_query(void **handle) { query(handle); }

static int routine(int gtid, kmp_task_t *task) {
  void **handle = __kmpc_omp_get_target_async_handle_ptr(gtid);
  if (*handle == NULL) {
#pragma omp atomic
    ++routine_runs;
    *handle = &pending;
  } else {
    // A libomp built without libomptarget support runs the routine again.
    query(handle);
  }
  return 0;
}

static int destructors(int gtid, kmp_task_t *task) {
#pragma omp atomic
  ++destructor_runs;
  return 0;
}

int main(void) {
#pragma omp parallel num_threads(2)
#pragma omp single
  {
    int gtid = __kmpc_global_thread_num(NULL);
    kmp_task_t *task = __kmpc_omp_target_task_alloc(
        NULL, gtid, TASK_FLAGS, sizeof(kmp_task_t), 0, routine, DEVICE_ID);
    task->data1.destructors = destructors;
    __kmpc_omp_task(NULL, gtid, task);
  }
  // CHECK: routine runs 1, queries 3, destructor runs 1
  printf("routine runs %d, queries %d, destructor runs %d\n", routine_runs,
         queries, destructor_runs);
  return destructor_runs != 1;
}
