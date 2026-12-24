// RUN: %clang_cc1 -verify -fopenmp -x c -triple x86_64-unknown-unknown -emit-llvm %s -o - | FileCheck %s
// expected-no-diagnostics

// In a parallel region with a cancel construct, a barrier is a cancellation
// point of the region also inside a taskgroup or target data construct: a
// thread that waits in it when another thread cancels the region leaves the
// region, ending the taskgroup on the way, instead of running the code after
// the barrier. This holds for explicit barriers and for the implicit barriers
// of worksharing loops, sections and single constructs, and in nested
// taskgroups. A region without a cancel construct keeps a plain barrier.

void body(int);

void loop(int n, int flag) {
#pragma omp parallel
  {
    if (flag) {
#pragma omp cancel parallel
    }
#pragma omp taskgroup
    {
#pragma omp for
      for (int i = 0; i < n; ++i)
        body(i);
      body(-1);
    }
  }
}

void barrier(int flag) {
#pragma omp parallel
  {
    if (flag) {
#pragma omp cancel parallel
    }
#pragma omp taskgroup
    {
#pragma omp barrier
      body(-1);
    }
  }
}

void sections(int flag) {
#pragma omp parallel
  {
    if (flag) {
#pragma omp cancel parallel
    }
#pragma omp taskgroup
    {
#pragma omp sections
      {
#pragma omp section
        body(0);
#pragma omp section
        body(1);
      }
      body(-1);
    }
  }
}

void single(int flag) {
#pragma omp parallel
  {
    if (flag) {
#pragma omp cancel parallel
    }
#pragma omp taskgroup
    {
#pragma omp single
      body(0);
      body(-1);
    }
  }
}

void nested(int n, int flag) {
#pragma omp parallel
  {
    if (flag) {
#pragma omp cancel parallel
    }
#pragma omp taskgroup
    {
#pragma omp taskgroup
      {
#pragma omp for
        for (int i = 0; i < n; ++i)
          body(i);
        body(-1);
      }
    }
  }
}

void target_data(int n, int *a, int flag) {
#pragma omp parallel
  {
    if (flag) {
#pragma omp cancel parallel
    }
#pragma omp target data map(tofrom : a[0 : n])
    {
#pragma omp barrier
      body(-1);
    }
  }
}

void no_cancel(int n) {
#pragma omp parallel
  {
#pragma omp taskgroup
    {
#pragma omp for
      for (int i = 0; i < n; ++i)
        body(i);
#pragma omp barrier
      body(-1);
    }
  }
}

// The barrier's result decides: a cancelled thread goes through the end of the
// taskgroup to the end of the region, the others run the code after the
// barrier.

// CHECK-LABEL: define internal void @loop.omp_outlined(
// CHECK:         call void @__kmpc_taskgroup(
// CHECK:         call void @__kmpc_for_static_fini(
// CHECK:         [[RES:%.*]] = call i32 @__kmpc_cancel_barrier(
// CHECK-NEXT:    [[CMP:%.*]] = icmp ne i32 [[RES]], 0
// CHECK-NEXT:    br i1 [[CMP]], label %[[EXIT:.*]], label %[[CONT:.*]]
// CHECK:       [[EXIT]]:
// CHECK:         br label %[[CLEANUP:.*]]
// CHECK:       [[CONT]]:
// CHECK-NEXT:    call void @body(i32 noundef -1)
// CHECK:       [[CLEANUP]]:
// CHECK-NEXT:    call void @__kmpc_end_taskgroup(

// CHECK-LABEL: define internal void @barrier.omp_outlined(
// CHECK:         call void @__kmpc_taskgroup(
// CHECK:         [[RES:%.*]] = call i32 @__kmpc_cancel_barrier(
// CHECK-NEXT:    [[CMP:%.*]] = icmp ne i32 [[RES]], 0
// CHECK-NEXT:    br i1 [[CMP]], label %[[EXIT:.*]], label %[[CONT:.*]]
// CHECK:       [[EXIT]]:
// CHECK:         br label %[[CLEANUP:.*]]
// CHECK:       [[CONT]]:
// CHECK-NEXT:    call void @body(i32 noundef -1)
// CHECK:       [[CLEANUP]]:
// CHECK-NEXT:    call void @__kmpc_end_taskgroup(

// CHECK-LABEL: define internal void @sections.omp_outlined(
// CHECK:         call void @__kmpc_taskgroup(
// CHECK:         call void @__kmpc_for_static_fini(
// CHECK:         [[RES:%.*]] = call i32 @__kmpc_cancel_barrier(
// CHECK-NEXT:    [[CMP:%.*]] = icmp ne i32 [[RES]], 0
// CHECK-NEXT:    br i1 [[CMP]], label %[[EXIT:.*]], label %[[CONT:.*]]
// CHECK:       [[EXIT]]:
// CHECK:         br label %[[CLEANUP:.*]]
// CHECK:       [[CONT]]:
// CHECK-NEXT:    call void @body(i32 noundef -1)
// CHECK:       [[CLEANUP]]:
// CHECK-NEXT:    call void @__kmpc_end_taskgroup(

// CHECK-LABEL: define internal void @single.omp_outlined(
// CHECK:         call void @__kmpc_taskgroup(
// CHECK:         call void @__kmpc_end_single(
// CHECK:         [[RES:%.*]] = call i32 @__kmpc_cancel_barrier(
// CHECK-NEXT:    [[CMP:%.*]] = icmp ne i32 [[RES]], 0
// CHECK-NEXT:    br i1 [[CMP]], label %[[EXIT:.*]], label %[[CONT:.*]]
// CHECK:       [[EXIT]]:
// CHECK:         br label %[[CLEANUP:.*]]
// CHECK:       [[CONT]]:
// CHECK-NEXT:    call void @body(i32 noundef -1)
// CHECK:       [[CLEANUP]]:
// CHECK-NEXT:    call void @__kmpc_end_taskgroup(

// Both taskgroups end on the way out.
// CHECK-LABEL: define internal void @nested.omp_outlined(
// CHECK:         call void @__kmpc_taskgroup(
// CHECK:         call void @__kmpc_taskgroup(
// CHECK:         call void @__kmpc_for_static_fini(
// CHECK:         [[RES:%.*]] = call i32 @__kmpc_cancel_barrier(
// CHECK-NEXT:    [[CMP:%.*]] = icmp ne i32 [[RES]], 0
// CHECK-NEXT:    br i1 [[CMP]], label %[[EXIT:.*]], label %[[CONT:.*]]
// CHECK:       [[EXIT]]:
// CHECK:         br label %[[CLEANUP:.*]]
// CHECK:       [[CONT]]:
// CHECK-NEXT:    call void @body(i32 noundef -1)
// CHECK:       [[CLEANUP]]:
// CHECK-NEXT:    call void @__kmpc_end_taskgroup(
// CHECK:         call void @__kmpc_end_taskgroup(

// CHECK-LABEL: define internal void @target_data.omp_outlined(
// CHECK:         call i32 @__kmpc_cancel(
// CHECK:       {{^}}if.end:
// CHECK:         [[RES:%.*]] = call i32 @__kmpc_cancel_barrier(
// CHECK-NEXT:    [[CMP:%.*]] = icmp ne i32 [[RES]], 0
// CHECK-NEXT:    br i1 [[CMP]], label %[[EXIT:.*]], label %[[CONT:.*]]
// CHECK:       [[CONT]]:
// CHECK-NEXT:    call void @body(i32 noundef -1)

// CHECK-LABEL: define internal void @no_cancel.omp_outlined(
// CHECK-NOT:     __kmpc_cancel
// CHECK:         call void @__kmpc_taskgroup(
// CHECK:         call void @__kmpc_barrier(
// CHECK:         call void @__kmpc_barrier(
// CHECK-NEXT:    call void @body(i32 noundef -1)
// CHECK-NEXT:    call void @__kmpc_end_taskgroup(
// CHECK-NOT:     __kmpc_cancel
// CHECK:         ret void
