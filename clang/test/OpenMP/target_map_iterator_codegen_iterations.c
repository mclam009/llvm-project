// RUN: %clang_cc1 -verify -fopenmp -fopenmp-version=51 -fopenmp-targets=x86_64-pc-linux-gnu -triple x86_64-unknown-unknown -emit-llvm %s -o - | FileCheck %s
// RUN: %clang_cc1 -verify -fopenmp -fopenmp-version=52 -fopenmp-targets=x86_64-pc-linux-gnu -triple x86_64-unknown-unknown -emit-llvm %s -o - | FileCheck %s
// RUN: %clang_cc1 -verify -fopenmp -fopenmp-version=60 -fopenmp-targets=x86_64-pc-linux-gnu -triple x86_64-unknown-unknown -emit-llvm %s -o - | FileCheck %s
// RUN: %clang_cc1 -verify -fopenmp-simd -fopenmp-version=52 -fopenmp-targets=x86_64-pc-linux-gnu -triple x86_64-unknown-unknown -emit-llvm %s -o - | FileCheck --check-prefix SIMD-ONLY %s
// expected-no-diagnostics

// The iterations of the list items of a clause with an iterator modifier. The
// list items of an iteration are mapped together, as those of a clause
// without the modifier are, and the number of iterations of an iterator is
// evaluated once, for the buffer and for the loops that fill it; it is 0 for
// an empty range.

// SIMD-ONLY-NOT: {{__kmpc|__tgt|omp_iterator_mapper}}

struct T { int n; int v[4]; };
struct T *ps[8];
int *rows[8];
int x;
int count(void);

// The captured x (implicit literal), one entry for both list items, dyn_ptr
// CHECK-DAG: @.offload_maptypes = private unnamed_addr constant [3 x i64] [i64 800, i64 3, i64 288]

// Two members through one pointer: one combined entry for the structure, its
// two members, which are MEMBER_OF it, and one attachment of the pointer. A
// list item each, with an attachment each, put the members into two blocks
// of device memory, and the pointer pointed into the last one only.
void members_through_pointer(int n) {
#pragma omp target map(iterator(it = 0:n), tofrom: ps[it]->n, ps[it]->v[0:4])
  x = 1;
}
// CHECK-LABEL: define {{.*}}void @members_through_pointer(
// Four components of 24 bytes per iteration
// CHECK: call { i64, i1 } @llvm.umul.with.overflow.i64(i64 %{{.+}}, i64 96)
// CHECK: call ptr @malloc(
// CHECK: store ptr [[MAPPER:@.omp_iterator_mapper]], ptr
// CHECK-NOT: store ptr @.omp_iterator_mapper
// CHECK: call i32 @__tgt_target_kernel(
// CHECK: define internal void [[MAPPER]](
// CHECK: [[NUM:%.+]] = call i64 @__tgt_mapper_num_components(
// CHECK: or i64 0, %
// CHECK: call void @__tgt_push_mapper_component(
// The MEMBER_OF field of a member: the index of its parent, counted from the
// components pushed so far, modulo 65535, plus one (never 0, which is no
// parent), as no sum wraps around
// CHECK: [[REM1:%.+]] = urem i64 [[NUM]], 65535
// CHECK: [[FIELD1:%.+]] = add nuw i64 [[REM1]], 1
// CHECK: [[SHIFTED1:%.+]] = shl i64 [[FIELD1]], 48
// CHECK: or i64 3, [[SHIFTED1]]
// CHECK: call void @__tgt_push_mapper_component(
// CHECK: [[REM2:%.+]] = urem i64 [[NUM]], 65535
// CHECK: [[FIELD2:%.+]] = add nuw i64 [[REM2]], 1
// CHECK: [[SHIFTED2:%.+]] = shl i64 [[FIELD2]], 48
// CHECK: or i64 3, [[SHIFTED2]]
// CHECK: call void @__tgt_push_mapper_component(
// CHECK: or i64 16384, %
// CHECK: call void @__tgt_push_mapper_component(
// CHECK-NOT: call void @__tgt_push_mapper_component(
// CHECK: ret void

// The number of iterations, and with it the end bound of a signed iterator, is
// evaluated once, even with a side effect: a second evaluation for the loops
// could give more iterations than the buffer has records for. (The begin and
// the step are evaluated again in every iteration, for the iterator's value,
// as in depend and affinity clauses, and the range check of an unsigned
// iterator evaluates its end again.)
void bound_once(void) {
#pragma omp target map(iterator(it = 0:count()), tofrom: rows[it][:1])
  x = 1;
}
// CHECK-LABEL: define {{.*}}void @bound_once(
// CHECK: call i32 @count()
// CHECK-NOT: call i32 @count()
// CHECK: call ptr @malloc(
// CHECK-NOT: call i32 @count()
// CHECK: call i32 @__tgt_target_kernel(

// The number of iterations of an unsigned iterator wraps around for an empty
// range (hi - lo with hi < lo): it is 0 when the end is not above the begin,
// for the buffer and for the loop.
void unsigned_range(unsigned lo, unsigned hi) {
#pragma omp target map(iterator(unsigned it = lo:hi), tofrom: rows[it][:1])
  x = 1;
}
// CHECK-LABEL: define {{.*}}void @unsigned_range(
// CHECK: [[COUNT:%.+]] = sub i32 %{{.+}}, %{{.+}}
// CHECK: [[EMPTY:%.+]] = icmp uge i32 %{{.+}}, %{{.+}}
// CHECK: [[N:%.+]] = select i1 [[EMPTY]], i32 0, i32 [[COUNT]]
// CHECK: [[N64:%.+]] = zext i32 [[N]] to i64
// CHECK: call { i64, i1 } @llvm.umul.with.overflow.i64(i64 [[N64]], i64 48)
// CHECK: call ptr @malloc(
// CHECK: iter.cont:
// CHECK: icmp ult i32 %{{.+}}, [[N]]
// CHECK: iter.body:
// CHECK: call i32 @__tgt_target_kernel(

// The members of two structures in one clause: those of the second are
// MEMBER_OF its combined entry, the fifth component of an iteration.
struct T *qs[8];
void members_of_two_structures(int n) {
#pragma omp target map(iterator(it = 0:n), tofrom: ps[it]->n, ps[it]->v[0:4], \
                       qs[it]->n, qs[it]->v[0:4])
  x = 1;
}
// CHECK-LABEL: define {{.*}}void @members_of_two_structures(
// Eight components of 24 bytes per iteration
// CHECK: call { i64, i1 } @llvm.umul.with.overflow.i64(i64 %{{.+}}, i64 192)
// CHECK: call ptr @malloc(
// CHECK: store ptr [[MAPPER:@.omp_iterator_mapper.[0-9]+]], ptr
// CHECK: call i32 @__tgt_target_kernel(
// CHECK: define internal void [[MAPPER]](
// CHECK: [[NUM:%.+]] = call i64 @__tgt_mapper_num_components(
// CHECK: urem i64 [[NUM]], 65535
// CHECK: urem i64 [[NUM]], 65535
// CHECK: or i64 16384, %
// CHECK: [[INDEX1:%.+]] = add i64 [[NUM]], 4
// CHECK: [[REM1:%.+]] = urem i64 [[INDEX1]], 65535
// CHECK: [[FIELD1:%.+]] = add nuw i64 [[REM1]], 1
// CHECK: [[SHIFTED1:%.+]] = shl i64 [[FIELD1]], 48
// CHECK: or i64 3, [[SHIFTED1]]
// CHECK: [[INDEX2:%.+]] = add i64 [[NUM]], 4
// CHECK: urem i64 [[INDEX2]], 65535
// CHECK: or i64 16384, %
// CHECK: ret void

// A component with a mapper before a structure with members: the mapper may
// push more than one component, so the index of the structure is read before
// it is pushed, and its members are MEMBER_OF that index, not the number of
// components before the iteration plus 1.
struct M { int *p; };
#pragma omp declare mapper(struct M m) map(tofrom: m, m.p[0:4])
struct M ms[8];
void mapper_before_parent(int n) {
#pragma omp target map(iterator(it = 0:n), tofrom: ms[it], ps[it]->n, ps[it]->v[0:4])
  x = 1;
}
// CHECK-LABEL: define {{.*}}void @mapper_before_parent(
// CHECK: store ptr [[MAPPER:@.omp_iterator_mapper.[0-9]+]], ptr
// CHECK: call i32 @__tgt_target_kernel(
// CHECK: define internal void [[MAPPER]](
// CHECK: call i64 @__tgt_mapper_num_components(
// CHECK: call void @.omp_mapper._ZTS1M.default(
// CHECK: [[PARENT:%.+]] = call i64 @__tgt_mapper_num_components(
// CHECK: call void @__tgt_push_mapper_component(
// CHECK: [[REM1:%.+]] = urem i64 [[PARENT]], 65535
// CHECK: [[FIELD1:%.+]] = add nuw i64 [[REM1]], 1
// CHECK: [[SHIFTED1:%.+]] = shl i64 [[FIELD1]], 48
// CHECK: or i64 3, [[SHIFTED1]]
// CHECK: call void @__tgt_push_mapper_component(
// CHECK: urem i64 [[PARENT]], 65535
// CHECK: call void @__tgt_push_mapper_component(
// CHECK: or i64 16384, %
// CHECK: call void @__tgt_push_mapper_component(
// CHECK: ret void
