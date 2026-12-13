// RUN: %clang_cc1 -fopenmp -fopenmp-version=52 -verify -fsyntax-only %s
// RUN: %clang_cc1 -fopenmp -fopenmp-version=52 -triple x86_64-unknown-unknown \
// RUN:   -emit-llvm %s -o - | FileCheck %s
// expected-no-diagnostics

// The codegen RUN line has no offload target: the map and motion clauses only
// go through Sema there, while the depend and affinity clauses are lowered.
// Their iterator counts (3 and 8) differ from the element size (4).

template <typename T> void map_clause(T *p) {
#pragma omp target map(iterator(i = 0:4), to: p[i:1])
  p[0] = 1;
}
template void map_clause<int>(int *);

template <typename T> void update_clause(T *p) {
#pragma omp target update to(iterator(i = 0:4): p[i:1])
}
template void update_clause<int>(int *);

template <typename T> void update_from_clause(T *p) {
#pragma omp target update from(iterator(i = 0:4): p[i:1])
}
template void update_from_clause<int>(int *);

// CHECK-LABEL: define {{.*}}@_Z13depend_clauseIiEvPT_(
// CHECK: alloca %struct.kmp_depend_info, i64 3,
// CHECK: icmp slt i32 %{{.+}}, 3
// CHECK: call i32 @__kmpc_omp_task_with_deps({{.*}}, i32 3, ptr %{{.+}}, i32 0,
template <typename T> void depend_clause(T *p) {
#pragma omp task depend(iterator(i = 0:3), in: p[i])
  p[0] = 1;
}
template void depend_clause<int>(int *);

// CHECK-LABEL: define {{.*}}@_Z15affinity_clauseIiEvPT_(
// CHECK: alloca %struct.kmp_task_affinity_info_t, i64 3,
// CHECK: icmp slt i32 %{{.+}}, 3
// CHECK: call i32 @__kmpc_omp_reg_task_with_affinity({{.*}}, i32 3, ptr %
template <typename T> void affinity_clause(T *p) {
#pragma omp task affinity(iterator(i = 0:3): p[i])
  p[0] = 1;
}
template void affinity_clause<int>(int *);

template <typename T> void dependent_bound(T *p) {
#pragma omp target map(iterator(i = 0:sizeof(T)), to: p[i:1])
  p[0] = 1;
}
template void dependent_bound<int>(int *);

// CHECK-LABEL: define {{.*}}@_Z22dependent_depend_boundIiEvPT_(
// CHECK: alloca %struct.kmp_depend_info, i64 8,
// CHECK: icmp slt i32 %{{.+}}, 8
// CHECK: call i32 @__kmpc_omp_task_with_deps({{.*}}, i32 8, ptr %{{.+}}, i32 0,
template <typename T> void dependent_depend_bound(T *p) {
#pragma omp task depend(iterator(i = 0:2 * sizeof(T)), in: p[i])
  p[0] = 1;
}
template void dependent_depend_bound<int>(int *);
