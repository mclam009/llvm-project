// RUN: %clang_cc1 -verify -fopenmp -fopenmp-version=51 \
// RUN:   -fopenmp-targets=nvptx64-nvidia-cuda -triple x86_64-unknown-linux-gnu \
// RUN:   -emit-llvm %s -o - | FileCheck %s --check-prefix=HOST
// RUN: %clang_cc1 -verify -fopenmp -fopenmp-version=52 \
// RUN:   -fopenmp-targets=nvptx64-nvidia-cuda -triple x86_64-unknown-linux-gnu \
// RUN:   -emit-llvm %s -o - | FileCheck %s --check-prefix=HOST
// RUN: %clang_cc1 -verify -fopenmp -fopenmp-version=52 \
// RUN:   -fopenmp-targets=nvptx64-nvidia-cuda -triple x86_64-unknown-linux-gnu \
// RUN:   -emit-llvm-bc %s -o %t-host.bc
// RUN: %clang_cc1 -verify -fopenmp -fopenmp-version=52 -fopenmp-is-target-device \
// RUN:   -fopenmp-host-ir-file-path %t-host.bc -triple nvptx64-nvidia-cuda \
// RUN:   -aux-triple x86_64-unknown-linux-gnu -emit-llvm %s -o - \
// RUN:   | FileCheck %s --check-prefix=DEVICE \
// RUN:     --implicit-check-not=omp_iterator_mapper --implicit-check-not=@malloc
// expected-no-diagnostics

// The forms of a list item with an iterator modifier, compiled for an offload
// target, on the host and on the device: every construct that maps it, a
// target task (nowait, depend), a construct in a parallel region, a combined
// construct, a member, an if clause and two clauses. Without the iteration
// loops the host compilation of a map clause stopped in an assertions build
// ("DeclRefExpr for Decl not entered in LocalDeclMap?"), whatever the target,
// and a motion clause read an iterator that was never set. The device
// compilation only emits the regions, which do not see the iterators.

struct S {
  int n;
  int v[4];
};

// HOST-LABEL: define {{.*}}void @target_map(
// HOST: call ptr @malloc(
// HOST: iter.body:
// HOST: store ptr @.omp_iterator_mapper{{[.0-9]*}}, ptr
// HOST: call i32 @__tgt_target_kernel(
// HOST: call void @free(
void target_map(int *p) {
#pragma omp target map(iterator(i = 0:4), to: p[i:1])
  p[0] = 1;
}

// HOST-LABEL: define {{.*}}void @update_to(
// HOST: call ptr @malloc(
// HOST: iter.body:
// HOST: call void @__tgt_target_data_update_mapper(
// HOST: call void @free(
void update_to(int *p) {
#pragma omp target update to(iterator(i = 0:4): p[i:1])
}

// HOST-LABEL: define {{.*}}void @update_from(
// HOST: call ptr @malloc(
// HOST: iter.body:
// HOST: call void @__tgt_target_data_update_mapper(
// HOST: call void @free(
void update_from(int *p) {
#pragma omp target update from(iterator(i = 0:4): p[i:1])
}

// HOST-LABEL: define {{.*}}void @enter_exit(
// HOST: call ptr @malloc(
// HOST: call void @__tgt_target_data_begin_mapper(
// HOST: call void @free(
// HOST: call ptr @malloc(
// HOST: call void @__tgt_target_data_end_mapper(
// HOST: call void @free(
void enter_exit(int *p) {
#pragma omp target enter data map(iterator(i = 0:4), to: p[i:1])
#pragma omp target exit data map(iterator(i = 0:4), from: p[i:1])
}

// HOST-LABEL: define {{.*}}void @data_region(
// HOST: call ptr @malloc(
// HOST: call void @__tgt_target_data_begin_mapper(
// HOST: call void @__tgt_target_data_end_mapper(
// HOST: call void @free(
void data_region(int *p) {
#pragma omp target data map(iterator(i = 0:4), tofrom: p[i:1]) use_device_ptr(p)
  p[0] = 1;
}

// The buffer of a target task is freed by the task's destructors (flags 9:
// tied, with destructors), not in its body, which the runtime does not run for
// a task that it discards.
// HOST-LABEL: define {{.*}}void @target_nowait(
// HOST: call ptr @malloc(
// HOST: iter.body:
// HOST: call ptr @__kmpc_omp_target_task_alloc({{.*}}, i32 9, {{.*}}, ptr [[NOWAIT_ENTRY:@.omp_task_entry.[.0-9]*]],
// HOST-NOT: @free(
// HOST: store ptr [[NOWAIT_DESTRUCTORS:@.omp_task_destructor.[.0-9]*]], ptr
// HOST-NOT: @free(
// HOST: call i32 @__kmpc_omp_task(
// HOST-NOT: @free(
// HOST: define internal {{.*}}i32 [[NOWAIT_ENTRY]](
// HOST: call i32 @__tgt_target_kernel(
// HOST-NOT: @free(
// HOST: define internal {{.*}}i32 [[NOWAIT_DESTRUCTORS]](
// HOST: call void @free(
void target_nowait(int *p) {
#pragma omp target map(iterator(i = 0:4), to: p[i:1]) nowait
  p[0] = 1;
#pragma omp taskwait
}

// HOST-LABEL: define {{.*}}void @target_depend(
// HOST: call ptr @malloc(
// HOST: iter.body:
// HOST: call ptr @__kmpc_omp_task_alloc({{.*}}, i32 9, {{.*}}, ptr [[DEPEND_ENTRY:@.omp_task_entry.[.0-9]*]])
// HOST: store ptr [[DEPEND_DESTRUCTORS:@.omp_task_destructor.[.0-9]*]], ptr
// HOST: call void @__kmpc_omp_taskwait_deps_51(
// HOST-NOT: @free(
// HOST: define internal {{.*}}i32 [[DEPEND_ENTRY]](
// HOST: call i32 @__tgt_target_kernel(
// HOST-NOT: @free(
// HOST: define internal {{.*}}i32 [[DEPEND_DESTRUCTORS]](
// HOST: call void @free(
void target_depend(int *p) {
#pragma omp target map(iterator(i = 0:4), to: p[i:1]) depend(in: p[0])
  p[0] = 1;
}

// The destructors of a target task free the buffer of each clause, and clear
// its pointer, which the base pointers of the entries 2 and 3 point to (after
// p and r); a target task without an iterator modifier has none (flags 1:
// tied).
// HOST-LABEL: define {{.*}}void @two_clauses_nowait(
// HOST: call ptr @malloc(
// HOST: call ptr @malloc(
// HOST: call ptr @__kmpc_omp_target_task_alloc({{.*}}, i32 9, {{.*}}, ptr [[TWO_ENTRY:@.omp_task_entry.[.0-9]*]],
// HOST: store ptr [[TWO_DESTRUCTORS:@.omp_task_destructor.[.0-9]*]], ptr
// HOST-NOT: @free(
// HOST: define internal {{.*}}i32 [[TWO_ENTRY]](
// HOST-NOT: @free(
// HOST: define internal {{.*}}i32 [[TWO_DESTRUCTORS]](
// HOST: [[TWO_BPS:%.+]] = getelementptr inbounds nuw %struct..kmp_privates.t{{.*}}, ptr %{{.+}}, i32 0, i32 0
// HOST-NEXT: [[TWO_BP2:%.+]] = getelementptr ptr, ptr [[TWO_BPS]], i64 2
// HOST-NEXT: [[TWO_BUF2:%.+]] = load ptr, ptr [[TWO_BP2]]
// HOST-NEXT: call void @free(ptr [[TWO_BUF2]])
// HOST-NEXT: store ptr null, ptr [[TWO_BP2]]
// HOST-NEXT: [[TWO_BP3:%.+]] = getelementptr ptr, ptr [[TWO_BPS]], i64 3
// HOST-NEXT: [[TWO_BUF3:%.+]] = load ptr, ptr [[TWO_BP3]]
// HOST-NEXT: call void @free(ptr [[TWO_BUF3]])
// HOST-NEXT: store ptr null, ptr [[TWO_BP3]]
// HOST-NEXT: load
// HOST-NEXT: ret i32
// HOST-LABEL: define {{.*}}void @nowait_without_iterator(
// HOST: call ptr @__kmpc_omp_target_task_alloc({{.*}}, i32 1, {{.*}}, ptr [[PLAIN_ENTRY:@.omp_task_entry.[.0-9]*]],
// HOST-NOT: omp_task_destructor
// HOST: call i32 @__kmpc_omp_task(
void two_clauses_nowait(int *p, int *r) {
#pragma omp target map(iterator(i = 0:4), to: p[i]) map(iterator(k = 0:3), from: r[k]) nowait
  p[0] = r[0];
#pragma omp taskwait
}

void nowait_without_iterator(int *p) {
#pragma omp target map(to: p[0:4]) nowait
  p[0] = 1;
#pragma omp taskwait
}

// HOST-LABEL: define {{.*}}void @in_parallel(
// HOST: call void {{.*}}@__kmpc_fork_call(
// HOST: define internal void @in_parallel.omp_outlined(
// HOST: call ptr @malloc(
// HOST: iter.body:
// HOST: call i32 @__tgt_target_kernel(
// HOST: call void @free(
void in_parallel(int *p) {
#pragma omp parallel
#pragma omp target map(iterator(i = 0:4), to: p[i:1])
  p[0] = 1;
}

// HOST-LABEL: define {{.*}}void @combined(
// HOST: call ptr @malloc(
// HOST: iter.body:
// HOST: call i32 @__tgt_target_kernel(
// HOST: call void @free(
void combined(int *p) {
#pragma omp target teams distribute parallel for map(iterator(i = 0:4), to: p[i:1])
  for (int k = 0; k < 4; ++k)
    p[k] = 1;
}

// HOST-LABEL: define {{.*}}void @member(
// HOST: call ptr @malloc(
// HOST: iter.body:
// HOST: call i32 @__tgt_target_kernel(
// HOST: call void @free(
void member(struct S *s) {
#pragma omp target map(iterator(i = 0:4), tofrom: s->v[i])
  s->n = 1;
}

// HOST-LABEL: define {{.*}}void @with_if(
// HOST: call ptr @malloc(
// HOST: iter.body:
// HOST: call i32 @__tgt_target_kernel(
// HOST: call void @free(
void with_if(int *p, int n) {
#pragma omp target map(iterator(i = 0:n), to: p[i:1]) if(n > 2)
  p[0] = 1;
}

// One entry and one buffer per clause.
// HOST-LABEL: define {{.*}}void @two_clauses(
// HOST: call ptr @malloc(
// HOST: call ptr @malloc(
// HOST: call i32 @__tgt_target_kernel(
// HOST: call void @free(
// HOST: call void @free(
void two_clauses(int *p, int *r) {
#pragma omp target map(iterator(i = 0:2, j = 0:2), to: p[i * 2 + j]) map(iterator(k = 0:3), from: r[k])
  p[0] = r[0];
}

// The kernels, without the iterators' code.
// DEVICE-DAG: define {{.*}}void @__omp_offloading_{{.*}}_target_map_l{{[0-9]+}}(
// DEVICE-DAG: define {{.*}}void @__omp_offloading_{{.*}}_target_nowait_l{{[0-9]+}}(
// DEVICE-DAG: define {{.*}}void @__omp_offloading_{{.*}}_target_depend_l{{[0-9]+}}(
// DEVICE-DAG: define {{.*}}void @__omp_offloading_{{.*}}_in_parallel_l{{[0-9]+}}(
// DEVICE-DAG: define {{.*}}void @__omp_offloading_{{.*}}_combined_l{{[0-9]+}}(
// DEVICE-DAG: define {{.*}}void @__omp_offloading_{{.*}}_member_l{{[0-9]+}}(
// DEVICE-DAG: define {{.*}}void @__omp_offloading_{{.*}}_with_if_l{{[0-9]+}}(
// DEVICE-DAG: define {{.*}}void @__omp_offloading_{{.*}}_two_clauses_l{{[0-9]+}}(
