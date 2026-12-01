// RUN: %clang_cc1 -verify -fopenmp -triple x86_64-unknown-unknown -emit-llvm -O0 %s -o - | FileCheck %s
// RUN: %clang_cc1 -verify -fopenmp -fopenmp-version=52 -triple x86_64-unknown-unknown -emit-llvm -O0 %s -o - | FileCheck %s
// expected-no-diagnostics

// The number of iterations of a worksharing loop with an inscan reduction
// sizes its scan buffer and bounds the loop that combines the buffer. Where
// the loop's precondition fails, the expression for that number counts
// nothing: it is n for 'for (long i = 0; i < n; ++i)', negative for n < 0, and
// a wrapped-around difference for an unsigned iteration variable. The number
// is 0 then: a temporary that only the precondition's true branch sets, or a
// constant 0 when the precondition folds to false.

void use(long);

void signed_trip_count(long n, long *in, long *out) {
  long x = 0;
#pragma omp parallel for reduction(inscan, +: x)
  for (long i = 0; i < n; ++i) {
    x += in[i];
#pragma omp scan inclusive(x)
    out[i] = x;
  }
  use(x);
}
// The buffer, before the parallel region, and the copy of its last element,
// after it
// CHECK-LABEL: define {{.*}}void @_Z17signed_trip_countlPlS_(
// CHECK: store i64 0, ptr [[COUNT:%omp.scan.num.iters[0-9]*]],
// CHECK: br i1 %{{.+}}, label %[[THEN:omp.scan.precond.then[0-9]*]], label %[[END:omp.scan.precond.end[0-9]*]]
// CHECK: [[THEN]]:
// CHECK-NEXT: store i64 %{{.+}}, ptr [[COUNT]],
// CHECK-NEXT: br label %[[END]]
// CHECK: [[END]]:
// CHECK-NEXT: [[N:%.+]] = load i64, ptr [[COUNT]],
// CHECK: = alloca i64, i64 [[N]],
// CHECK: call void {{.*}}@__kmpc_fork_call(
// CHECK: store i64 0, ptr [[COUNT2:%omp.scan.num.iters[0-9]*]],
// CHECK: br i1 %{{.+}}, label %omp.scan.precond.then{{[0-9]*}}, label %[[END2:omp.scan.precond.end[0-9]*]]
// CHECK: [[END2]]:
// CHECK-NEXT: [[N2:%.+]] = load i64, ptr [[COUNT2]],
// CHECK-NEXT: icmp ne i64 [[N2]], 0
// CHECK: call void @_Z3usel(
// The combine loop, in the region
// CHECK-LABEL: define internal void @_Z17signed_trip_countlPlS_.omp_outlined(
// CHECK: br i1 %{{.+}}, label %omp.scan.precond.then{{[0-9]*}}, label %[[OEND:omp.scan.precond.end[0-9]*]]
// CHECK: [[OEND]]:
// CHECK-NEXT: [[ON:%.+]] = load i64, ptr %omp.scan.num.iters
// CHECK: icmp ugt i64 [[ON]], 1

void unsigned_trip_count(unsigned long lo, unsigned long hi, long *in,
                         long *out) {
  long x = 0;
#pragma omp parallel for reduction(inscan, +: x)
  for (unsigned long i = lo; i < hi; ++i) {
    x += in[i - lo];
#pragma omp scan inclusive(x)
    out[i - lo] = x;
  }
  use(x);
}
// The buffer is sized by the guarded count: lo < hi, not the wrapped hi - lo
// CHECK-LABEL: define {{.*}}void @_Z19unsigned_trip_countmmPlS_(
// CHECK: store i64 0, ptr [[UCOUNT:%omp.scan.num.iters[0-9]*]],
// CHECK: icmp ult i64
// CHECK-NEXT: br i1 %{{.+}}, label %[[UTHEN:omp.scan.precond.then[0-9]*]], label %[[UEND:omp.scan.precond.end[0-9]*]]
// CHECK: [[UTHEN]]:
// CHECK-NEXT: store i64 %{{.+}}, ptr [[UCOUNT]],
// CHECK-NEXT: br label %[[UEND]]
// CHECK: [[UEND]]:
// CHECK-NEXT: [[UN:%.+]] = load i64, ptr [[UCOUNT]],
// CHECK: = alloca i64, i64 [[UN]],
// CHECK: call void {{.*}}@__kmpc_fork_call({{.*}}, i64 [[UN]], ptr %{{.+}})
// The copy of the last element after the region is guarded by the same count
// CHECK: store i64 0, ptr [[UCOUNT2:%omp.scan.num.iters[0-9]*]],
// CHECK: icmp ult i64
// CHECK-NEXT: br i1 %{{.+}}, label %omp.scan.precond.then{{[0-9]*}}, label %[[UEND2:omp.scan.precond.end[0-9]*]]
// CHECK: [[UEND2]]:
// CHECK-NEXT: [[UN2:%.+]] = load i64, ptr [[UCOUNT2]],
// CHECK-NEXT: icmp ne i64 [[UN2]], 0
// CHECK: call void @_Z3usel(

// A precondition that folds to false: no buffer, no combine loop and no copy
static long cx;
long cin[4], cout[4];
void orphaned_constant_no_iterations() {
#pragma omp for reduction(inscan, +: cx)
  for (int i = 5; i < 2; ++i) {
    cx += cin[i];
#pragma omp scan inclusive(cx)
    cout[i] = cx;
  }
}
// CHECK-LABEL: define {{.*}}void @_Z31orphaned_constant_no_iterationsv(
// CHECK-NOT: omp.scan.precond
// CHECK: = alloca i64, i64 0,
// CHECK: br i1 false, label %omp.outer.log.scan.body, label %omp.outer.log.scan.exit
// CHECK: br i1 false, label %omp.scan.finals.copy, label %omp.scan.finals.done
