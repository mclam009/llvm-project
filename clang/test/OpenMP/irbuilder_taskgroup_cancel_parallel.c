// RUN: %clang_cc1 -fopenmp-enable-irbuilder -verify -fopenmp -x c -triple x86_64-unknown-unknown -emit-llvm %s -o - | FileCheck %s
// expected-no-diagnostics

// In a parallel region with a cancel construct, a barrier in a taskgroup, and
// the implicit barrier of a worksharing loop in a taskgroup, are cancellation
// points of the region. A thread that leaves the region from them ends the
// taskgroup on its way to the region's finalization; with the OpenMPIRBuilder
// it used to leave without __kmpc_end_taskgroup.

void body(int);

void barrier_in_taskgroup(int n) {
#pragma omp parallel
  {
    if (n > 1) {
#pragma omp cancel parallel
    }
#pragma omp taskgroup
    {
      body(1);
#pragma omp barrier
      body(2);
    }
  }
}

void loop_in_taskgroup(int n) {
#pragma omp parallel
  {
    if (n > 1) {
#pragma omp cancel parallel
    }
#pragma omp taskgroup
    {
#pragma omp for
      for (int i = 0; i < n; ++i)
        body(i);
      body(n);
    }
  }
}

// The region's finalization (.fini) leads to the exit of the outlined region.

// CHECK-LABEL: define internal void @barrier_in_taskgroup..omp_par(
// CHECK:         call void @__kmpc_taskgroup(ptr @{{[0-9]+}}, i32 [[TID:%.*]])
// CHECK-NEXT:    call void @body(i32 noundef 1)
// CHECK-NEXT:    [[BTID:%.*]] = call i32 @__kmpc_global_thread_num(
// CHECK-NEXT:    [[RES:%.*]] = call i32 @__kmpc_cancel_barrier(ptr @{{[0-9]+}}, i32 [[BTID]])
// CHECK-NEXT:    [[CMP:%.*]] = icmp eq i32 [[RES]], 0
// CHECK-NEXT:    br i1 [[CMP]], label %[[CONT:.*]], label %[[CNCL:.*]]
// CHECK:       [[CNCL]]:
// CHECK-NEXT:    br label %[[TGFINI:.*]]
// CHECK:       [[TGFINI]]:
// CHECK-NEXT:    call void @__kmpc_end_taskgroup(ptr @{{[0-9]+}}, i32 [[TID]])
// CHECK-NEXT:    br label %.fini
// CHECK:       .fini:
// CHECK-NEXT:    br label %omp.par.exit.exitStub
// CHECK:       [[CONT]]:
// CHECK-NEXT:    call void @body(i32 noundef 2)
// CHECK:       taskgroup.exit:
// CHECK-NEXT:    call void @__kmpc_end_taskgroup(ptr @{{[0-9]+}}, i32 [[TID]])

// CHECK-LABEL: define internal void @loop_in_taskgroup..omp_par(
// CHECK:         call void @__kmpc_taskgroup(ptr @{{[0-9]+}}, i32 [[TID:%.*]])
// CHECK:       omp_loop.exit:
// CHECK-NEXT:    call void @__kmpc_for_static_fini(
// CHECK-NEXT:    [[BTID:%.*]] = call i32 @__kmpc_global_thread_num(
// CHECK-NEXT:    [[RES:%.*]] = call i32 @__kmpc_cancel_barrier(ptr @{{[0-9]+}}, i32 [[BTID]])
// CHECK-NEXT:    [[CMP:%.*]] = icmp eq i32 [[RES]], 0
// CHECK-NEXT:    br i1 [[CMP]], label %omp_loop.after, label %omp_loop.exit.cncl
// CHECK:       omp_loop.exit.cncl:
// CHECK-NEXT:    br label %[[TGFINI:.*]]
// CHECK:       [[TGFINI]]:
// CHECK-NEXT:    call void @__kmpc_end_taskgroup(ptr @{{[0-9]+}}, i32 [[TID]])
// CHECK-NEXT:    br label %.fini
// CHECK:       taskgroup.exit:
// CHECK-NEXT:    call void @__kmpc_end_taskgroup(ptr @{{[0-9]+}}, i32 [[TID]])
