// RUN: %clang_cc1 -verify -fopenmp -x c++ -triple x86_64-unknown-unknown -emit-llvm %s -o - | FileCheck %s
// RUN: %clang_cc1 -fopenmp-enable-irbuilder -verify -fopenmp -x c++ -triple x86_64-unknown-unknown -emit-llvm %s -o - | FileCheck %s --check-prefix=IRB
// expected-no-diagnostics

// A worksharing construct emits a barrier between the copies of its
// firstprivate variables and its loop when a variable is also lastprivate, or
// when it has linear variables, and before the final copies of lastprivate
// conditional variables. In a parallel region with a cancel construct that
// barrier is a cancellation point of the region: a thread that waits in it
// when another thread cancels the region leaves the region, destroying its
// copies on the way, instead of waiting for ever. It is no cancellation point
// of the construct itself (a combined construct's cancel construct cancels the
// loop), and without a cancel construct it stays a plain barrier.

struct C {
  C();
  C(const C &);
  C &operator=(const C &);
  ~C();
};
void body(int);

void for_fp_lp(int n, int flag) {
  C c;
#pragma omp parallel
  {
    if (flag) {
#pragma omp cancel parallel
    }
#pragma omp for firstprivate(c) lastprivate(c)
    for (int i = 0; i < n; ++i)
      body(i);
  }
}

void for_linear(int n, int flag) {
  int j = 0;
#pragma omp parallel
  {
    if (flag) {
#pragma omp cancel parallel
    }
#pragma omp for linear(j)
    for (int i = 0; i < n; ++i)
      body(j++);
  }
}

void sections_fp_lp(int flag) {
  int x = 0;
#pragma omp parallel
  {
    if (flag) {
#pragma omp cancel parallel
    }
#pragma omp sections firstprivate(x) lastprivate(x)
    {
#pragma omp section
      body(x);
#pragma omp section
      body(x + 1);
    }
  }
}

void for_lp_conditional(int n, int flag) {
  int x = 0;
#pragma omp parallel
  {
    if (flag) {
#pragma omp cancel parallel
    }
#pragma omp for lastprivate(conditional: x)
    for (int i = 0; i < n; ++i)
      if (i > 1)
        x = i;
  }
}

void combined_cancel_for(int n) {
  int x = 0;
#pragma omp parallel for firstprivate(x) lastprivate(x)
  for (int i = 0; i < n; ++i) {
#pragma omp cancel for if (i > 2)
    body(x);
  }
}

void no_cancel(int n) {
  int x = 0;
#pragma omp parallel
  {
#pragma omp for firstprivate(x) lastprivate(x)
    for (int i = 0; i < n; ++i)
      body(x);
  }
}

// CHECK-LABEL: define internal void @_Z9for_fp_lpii.omp_outlined(
// CHECK:       {{^}}omp.precond.then:
// CHECK:         call void @_ZN1CC1ERKS_(ptr {{.*}} %[[COPY:[a-z0-9]+]], ptr
// CHECK-NOT:     __kmpc_barrier
// CHECK:         [[RES:%.*]] = call i32 @__kmpc_cancel_barrier(
// CHECK-NEXT:    [[CMP:%.*]] = icmp ne i32 [[RES]], 0
// CHECK-NEXT:    br i1 [[CMP]], label %[[EXIT:.*]], label %[[CONT:.*]]
// CHECK:       [[EXIT]]:
// CHECK-NEXT:    store i32 [[DEST:[0-9]+]], ptr %cleanup.dest.slot
// CHECK-NEXT:    br label %[[CLEANUP:.*]]
// CHECK:       [[CONT]]:
// CHECK:         call void @__kmpc_for_static_init_4(
// CHECK:       {{^}}[[CLEANUP]]:
// CHECK-NEXT:    call void @_ZN1CD1Ev(ptr {{.*}} %[[COPY]])
// CHECK:         i32 [[DEST]], label %[[RET:.*]]
// CHECK:       {{^}}[[RET]]:
// CHECK-NEXT:    ret void

// CHECK-LABEL: define internal void @_Z10for_linearii.omp_outlined(
// CHECK:       {{^}}omp.precond.then:
// CHECK-NOT:     __kmpc_barrier
// CHECK:         [[RES:%.*]] = call i32 @__kmpc_cancel_barrier(
// CHECK-NEXT:    [[CMP:%.*]] = icmp ne i32 [[RES]], 0
// CHECK-NEXT:    br i1 [[CMP]], label %[[EXIT:.*]], label %[[CONT:.*]]
// CHECK:       [[EXIT]]:
// CHECK-NEXT:    br label %[[RET:.*]]
// CHECK:       [[CONT]]:
// CHECK:         call void @__kmpc_for_static_init_4(
// CHECK:       {{^}}[[RET]]:
// CHECK-NEXT:    ret void

// CHECK-LABEL: define internal void @_Z14sections_fp_lpi.omp_outlined(
// CHECK:       {{^}}if.end:
// CHECK-NOT:     __kmpc_barrier
// CHECK:         [[RES:%.*]] = call i32 @__kmpc_cancel_barrier(
// CHECK-NEXT:    [[CMP:%.*]] = icmp ne i32 [[RES]], 0
// CHECK-NEXT:    br i1 [[CMP]], label %[[EXIT:.*]], label %[[CONT:.*]]
// CHECK:       [[EXIT]]:
// CHECK-NEXT:    br label %[[RET:.*]]
// CHECK:       [[CONT]]:
// CHECK:         call void @__kmpc_for_static_init_4(
// CHECK:       {{^}}[[RET]]:
// CHECK-NEXT:    ret void

// The barrier before the final copies: a cancelled thread skips them.
// CHECK-LABEL: define internal void @_Z18for_lp_conditionalii.omp_outlined(
// CHECK:         call void @__kmpc_for_static_fini(
// CHECK-NOT:     __kmpc_barrier
// CHECK:         [[RES:%.*]] = call i32 @__kmpc_cancel_barrier(
// CHECK-NEXT:    [[CMP:%.*]] = icmp ne i32 [[RES]], 0
// CHECK-NEXT:    br i1 [[CMP]], label %[[EXIT:.*]], label %[[CONT:.*]]
// CHECK:       [[EXIT]]:
// CHECK-NEXT:    br label %[[RET:.*]]
// CHECK:       [[CONT]]:
// CHECK-NEXT:    br i1 %{{.*}}, label %.omp.lastprivate.then, label %.omp.lastprivate.done
// CHECK:       {{^}}[[RET]]:
// CHECK-NEXT:    ret void

// CHECK-LABEL: define internal void @_Z19combined_cancel_fori.omp_outlined(
// CHECK-NOT:     __kmpc_cancel_barrier
// CHECK:         call void @__kmpc_barrier(
// CHECK:         call void @__kmpc_for_static_init_4(
// CHECK:         call i32 @__kmpc_cancel(

// CHECK-LABEL: define internal void @_Z9no_canceli.omp_outlined(
// CHECK-NOT:     __kmpc_cancel
// CHECK:         call void @__kmpc_barrier(
// CHECK:         call void @__kmpc_for_static_init_4(
// CHECK-NOT:     __kmpc_cancel
// CHECK:         ret void

// With the OpenMPIRBuilder the exit goes through the destructor of the copy to
// the region's finalization.
// IRB-LABEL: define internal void @_Z9for_fp_lpii..omp_par(
// IRB:       {{^}}omp.precond.then:
// IRB:         call void @_ZN1CC1ERKS_(ptr {{.*}} %[[COPY:[a-z0-9]+]], ptr
// IRB-NOT:     __kmpc_barrier
// IRB:         [[RES:%.*]] = call i32 @__kmpc_cancel_barrier(
// IRB-NEXT:    [[CMP:%.*]] = icmp eq i32 [[RES]], 0
// IRB-NEXT:    br i1 [[CMP]], label %[[CONT:.*]], label %[[EXIT:.*]]
// IRB:       {{^}}[[EXIT]]:
// IRB-NEXT:    store i32 [[DEST:[0-9]+]], ptr %cleanup.dest.slot
// IRB-NEXT:    br label %[[CLEANUP:.*]]
// IRB:       {{^}}[[CLEANUP]]:
// IRB-NEXT:    call void @_ZN1CD1Ev(ptr {{.*}} %[[COPY]])
// IRB:         i32 [[DEST]], label %[[CANCEL_EXIT:.*]]
// IRB:       {{^}}[[CANCEL_EXIT]]:
// IRB-NEXT:    br label %.fini
// IRB:       {{^}}[[CONT]]:
// IRB:         call void @__kmpc_for_static_init_4(

// IRB-LABEL: define internal void @_Z9no_canceli..omp_par(
// IRB-NOT:     __kmpc_cancel
// IRB:         call void @__kmpc_barrier(
// IRB-NOT:     __kmpc_cancel
// IRB:         ret void
