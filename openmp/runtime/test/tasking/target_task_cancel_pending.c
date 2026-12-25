// clang-format off
// RUN: %libomp-compile -rdynamic && env OMP_CANCELLATION=true %libomp-run | FileCheck %s
// REQUIRES: linux || darwin
// clang-format on

// A target nowait task whose device operations are still pending when its
// routine returns is enqueued again, and later runs query its async handle
// until the operations complete. If its taskgroup is cancelled in between, the
// task has already started, so it must not be discarded: a discarded run did
// not query the handle, which stayed set, so the task was enqueued again for
// ever and the end of the taskgroup never came. A task that the cancelled
// taskgroup has not started is still discarded, and its destructors, which
// free what the compiler gave the task to own, still run.
//
// The task is built as the compiler builds one, with
// __kmpc_omp_target_task_alloc, which makes it untied, and the offload runtime
// is emulated: the routine leaves the task's async handle set, as libomptarget
// does, and __tgt_target_nowait_query, which libomp finds with dlsym (hence
// -rdynamic), completes the operations on the third query. The routine
// cancels the taskgroup in its first run, and creates a task in it.

#include <signal.h>
#include <stddef.h>
#include <stdio.h>
#include <unistd.h>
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
kmp_task_t *__kmpc_omp_task_alloc(ident_t *, int gtid, int flags,
                                  size_t sizeof_kmp_task_t,
                                  size_t sizeof_shareds,
                                  kmp_routine_entry_t task_entry);
kmp_task_t *__kmpc_omp_target_task_alloc(ident_t *, int gtid, int flags,
                                         size_t sizeof_kmp_task_t,
                                         size_t sizeof_shareds,
                                         kmp_routine_entry_t task_entry,
                                         long long device_id);
int __kmpc_omp_task(ident_t *, int gtid, kmp_task_t *);
int __kmpc_cancel(ident_t *, int gtid, int cncl_kind);
void **__kmpc_omp_get_target_async_handle_ptr(int gtid);
void __tgt_target_nowait_query(void **handle);
#ifdef __cplusplus
}
#endif

// Tied, with a destructors thunk: the flags that the compiler passes for a
// target nowait task with a firstprivate variable of a class type. The runtime
// makes a target task untied.
#define TARGET_TASK_FLAGS 9
#define DEVICE_ID -1
// The same flags for the other task, a task with a firstprivate variable of a
// class type.
#define TASK_FLAGS 9
#define CANCEL_TASKGROUP 4
#define QUERIES 3

static int routine_runs, queries, destructor_runs, cancelled, other_runs;
static int other_destructor_runs;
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

static int other(int gtid, kmp_task_t *task) {
#pragma omp atomic
  ++other_runs;
  return 0;
}

static int other_destructors(int gtid, kmp_task_t *task) {
#pragma omp atomic
  ++other_destructor_runs;
  return 0;
}

static int routine(int gtid, kmp_task_t *task) {
  void **handle = __kmpc_omp_get_target_async_handle_ptr(gtid);
  if (*handle == NULL) {
#pragma omp atomic
    ++routine_runs;
    *handle = &pending;
    cancelled = __kmpc_cancel(NULL, gtid, CANCEL_TASKGROUP);
    kmp_task_t *t = __kmpc_omp_task_alloc(NULL, gtid, TASK_FLAGS,
                                          sizeof(kmp_task_t), 0, other);
    t->data1.destructors = other_destructors;
    __kmpc_omp_task(NULL, gtid, t);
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

static void timed_out(int sig) {
  static const char message[] = "timed out\n";
  (void)!write(STDOUT_FILENO, message, sizeof(message) - 1);
  _exit(1);
}

int main(void) {
  // A run that does not end in time fails.
  signal(SIGALRM, timed_out);
  alarm(60);
#pragma omp parallel num_threads(2)
#pragma omp single
#pragma omp taskgroup
  {
    int gtid = __kmpc_global_thread_num(NULL);
    kmp_task_t *task =
        __kmpc_omp_target_task_alloc(NULL, gtid, TARGET_TASK_FLAGS,
                                     sizeof(kmp_task_t), 0, routine, DEVICE_ID);
    task->data1.destructors = destructors;
    __kmpc_omp_task(NULL, gtid, task);
  }
  // CHECK: cancellation 1, cancelled 1, routine runs 1, queries 3
  // CHECK-NEXT: destructor runs 1, other runs 0, other destructor runs 1
  printf("cancellation %d, cancelled %d, routine runs %d, queries %d\n",
         omp_get_cancellation(), cancelled, routine_runs, queries);
  printf("destructor runs %d, other runs %d, other destructor runs %d\n",
         destructor_runs, other_runs, other_destructor_runs);
  return !cancelled || queries != QUERIES || destructor_runs != 1 ||
         other_runs != 0 || other_destructor_runs != 1;
}
