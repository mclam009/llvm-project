// RUN: %clang_cc1 -verify -fopenmp -fopenmp-version=51 -fopenmp-targets=x86_64-pc-linux-gnu -triple x86_64-unknown-unknown -emit-llvm %s -o - | FileCheck %s
// RUN: %clang_cc1 -verify -fopenmp -fopenmp-version=52 -fopenmp-targets=x86_64-pc-linux-gnu -triple x86_64-unknown-unknown -emit-llvm %s -o - | FileCheck %s
// RUN: %clang_cc1 -verify -fopenmp -fopenmp-version=60 -fopenmp-targets=x86_64-pc-linux-gnu -triple x86_64-unknown-unknown -emit-llvm %s -o - | FileCheck %s
// RUN: %clang_cc1 -verify -fopenmp-simd -fopenmp-version=52 -fopenmp-targets=x86_64-pc-linux-gnu -triple x86_64-unknown-unknown -emit-llvm %s -o - | FileCheck --check-prefix SIMD-ONLY %s
// expected-no-diagnostics

// A variable that the map clauses of a target construct map only through list
// items with an iterator modifier whose base it is ('a[it]', 's.x[it]') is in
// a map clause, so it gets no implicit map: the list item stands for one list
// item per iteration (OpenMP 5.1), mapped with its own map type. The entry of
// the capture keeps the implicit map's type (tofrom, target_param, implicit:
// 547) for the region's argument, which the runtime finds from what the
// iterations map, but its size is 0 unless no clause that maps the variable
// has an iteration, when there is no list item and the implicit map applies.
// A variable that holds the pointer of a list item ('r[it][:1]') keeps its
// implicit map, which the attachment needs; a pointer ('p[it]') has the entry
// of size 0 of a pointer anyway; a plain list item gives the argument as
// without the modifier.

// SIMD-ONLY-NOT: {{__kmpc|__tgt|omp_iterator_mapper}}

struct S { int x[4]; int y; };

// CHECK-DAG: @.offload_sizes = private unnamed_addr constant [3 x i64] zeroinitializer
// CHECK-DAG: @.offload_maptypes = private unnamed_addr constant [3 x i64] [i64 547, i64 1, i64 288]
// CHECK-DAG: @.offload_sizes.1 = private unnamed_addr constant [4 x i64] zeroinitializer
// CHECK-DAG: @.offload_maptypes.2 = private unnamed_addr constant [4 x i64] [i64 547, i64 1, i64 2, i64 288]
// CHECK-DAG: @.offload_sizes.5 = private unnamed_addr constant [3 x i64] zeroinitializer
// CHECK-DAG: @.offload_maptypes.6 = private unnamed_addr constant [3 x i64] [i64 547, i64 2, i64 288]
// CHECK-DAG: @.offload_sizes.8 = private unnamed_addr constant [3 x i64] zeroinitializer
// CHECK-DAG: @.offload_maptypes.9 = private unnamed_addr constant [3 x i64] [i64 544, i64 3, i64 288]
// CHECK-DAG: @.offload_sizes.11 = private unnamed_addr constant [3 x i64] [i64 64, i64 0, i64 0]
// CHECK-DAG: @.offload_maptypes.12 = private unnamed_addr constant [3 x i64] [i64 547, i64 3, i64 288]
// CHECK-DAG: @.offload_sizes.14 = private unnamed_addr constant [3 x i64] [i64 4, i64 0, i64 0]
// CHECK-DAG: @.offload_maptypes.15 = private unnamed_addr constant [3 x i64] [i64 34, i64 1, i64 288]

// The size of a is 400 only without an iteration; the number of iterations is
// the one that sizes the buffer of records.
void array_only(int n) {
  int a[100];
#pragma omp target map(iterator(it = 0:n), to: a[it])
  a[0] = 1;
}
// CHECK-LABEL: define {{.*}}void @array_only(
// CHECK: [[N:%.+]] = sext i32 %{{.+}} to i64
// CHECK-NEXT: [[NONE:%.+]] = icmp eq i64 [[N]], 0
// CHECK-NEXT: [[SIZE:%.+]] = select i1 [[NONE]], i64 400, i64 0
// CHECK: call { i64, i1 } @llvm.umul.with.overflow.i64(i64 [[N]], i64 24)
// CHECK: call ptr @malloc(
// CHECK: [[S0:%.+]] = getelementptr inbounds [3 x i64], ptr %.offload_sizes, i32 0, i32 0
// CHECK-NEXT: store i64 [[SIZE]], ptr [[S0]]
// CHECK: call i32 @__tgt_target_kernel(

// Two clauses map s: its size is 20 only if neither has an iteration.
void member_only(int n, int m) {
  struct S s;
#pragma omp target map(iterator(it = 0:n), to: s.x[it]) map(iterator(jt = 0:m), from: s.x[jt])
  s.y = 1;
}
// CHECK-LABEL: define {{.*}}void @member_only(
// CHECK: [[N1:%.+]] = sext i32 %{{.+}} to i64
// CHECK-NEXT: [[NONE1:%.+]] = icmp eq i64 [[N1]], 0
// CHECK: [[N2:%.+]] = sext i32 %{{.+}} to i64
// CHECK-NEXT: [[NONE2:%.+]] = icmp eq i64 [[N2]], 0
// CHECK-NEXT: [[NONE:%.+]] = and i1 [[NONE1]], [[NONE2]]
// CHECK-NEXT: [[SIZE:%.+]] = select i1 [[NONE]], i64 20, i64 0
// CHECK: [[S0:%.+]] = getelementptr inbounds [4 x i64], ptr %.offload_sizes, i32 0, i32 0
// CHECK-NEXT: store i64 [[SIZE]], ptr [[S0]]
// CHECK: call i32 @__tgt_target_kernel(

// One iteration: the size is the constant 0 of @.offload_sizes.5.
void one_iteration(void) {
  int a[100];
#pragma omp target map(iterator(it = 0:1), from: a[it])
  a[0] = 1;
}
// CHECK-LABEL: define {{.*}}void @one_iteration(
// CHECK-NOT: select i1 {{.*}}, i64 400
// CHECK: call void @llvm.memcpy.p0.p0.i64(ptr align 8 %.offload_sizes, ptr align 8 @.offload_sizes.5, i64 24, i1 false)
// CHECK: call i32 @__tgt_target_kernel(

void pointer_base(int n) {
  int *p;
#pragma omp target map(iterator(it = 0:n), tofrom: p[it])
  p[0] = 1;
}

void attach_base(int n) {
  int *r[8];
#pragma omp target map(iterator(it = 0:n), tofrom: r[it][:1])
  r[0][0] = 1;
}

void with_plain(int n) {
  int a[100];
#pragma omp target map(iterator(it = 0:n), to: a[it]) map(from: a[5])
  a[0] = 1;
}
