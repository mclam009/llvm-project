// RUN: %clang_cc1 -verify -fopenmp -x c++ -triple x86_64-unknown-unknown -emit-llvm %s -o - | FileCheck %s
// expected-no-diagnostics

// In a parallel region with a cancel construct, a barrier in a scope construct
// is a cancellation point of the region, as in a taskgroup: a thread that waits
// in it when another thread cancels the region leaves the region, running the
// destructors of the scope's private copies on the way, instead of running the
// code after the barrier. This holds for explicit barriers and for the
// implicit barriers of worksharing loops and single constructs in the scope,
// in a scope without a barrier of its own, and in a scope and a taskgroup
// nested in each other. A region without a cancel construct keeps a plain
// barrier.

struct C {
  C();
  ~C();
};
void body(int);

void barrier(int flag) {
#pragma omp parallel
  {
    if (flag) {
#pragma omp cancel parallel
    }
#pragma omp scope
    {
#pragma omp barrier
      body(-1);
    }
  }
}

void loop(int n, int flag) {
#pragma omp parallel
  {
    if (flag) {
#pragma omp cancel parallel
    }
#pragma omp scope
    {
#pragma omp for
      for (int i = 0; i < n; ++i)
        body(i);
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
#pragma omp scope
    {
#pragma omp single
      body(0);
      body(-1);
    }
  }
}

void private_copy(int flag) {
  C c;
#pragma omp parallel
  {
    if (flag) {
#pragma omp cancel parallel
    }
#pragma omp scope private(c)
    {
#pragma omp barrier
      body(-1);
    }
  }
}

void nowait(int flag) {
#pragma omp parallel
  {
    if (flag) {
#pragma omp cancel parallel
    }
#pragma omp scope nowait
    {
#pragma omp barrier
      body(-1);
    }
  }
}

void scope_in_taskgroup(int flag) {
#pragma omp parallel
  {
    if (flag) {
#pragma omp cancel parallel
    }
#pragma omp taskgroup
    {
#pragma omp scope
      {
#pragma omp barrier
        body(-1);
      }
    }
  }
}

void taskgroup_in_scope(int flag) {
#pragma omp parallel
  {
    if (flag) {
#pragma omp cancel parallel
    }
#pragma omp scope
    {
#pragma omp taskgroup
      {
#pragma omp barrier
        body(-1);
      }
    }
  }
}

void no_cancel() {
#pragma omp parallel
  {
#pragma omp scope
    {
#pragma omp barrier
      body(-1);
    }
  }
}

// The barrier's result decides: a cancelled thread goes to the end of the
// region, the others run the code after the barrier. The scope's own barrier
// at its end was already a cancellation point.

// CHECK-LABEL: define internal void @_Z7barrieri.omp_outlined(
// CHECK:         call i32 @__kmpc_cancel(
// CHECK:       {{^}}if.end:
// CHECK-NOT:     __kmpc_barrier
// CHECK:         [[RES:%.*]] = call i32 @__kmpc_cancel_barrier(
// CHECK-NEXT:    [[CMP:%.*]] = icmp ne i32 [[RES]], 0
// CHECK-NEXT:    br i1 [[CMP]], label %[[EXIT:.*]], label %[[CONT:.*]]
// CHECK:       [[EXIT]]:
// CHECK-NEXT:    br label %[[RET:.*]]
// CHECK:       [[CONT]]:
// CHECK-NEXT:    call void @_Z4bodyi(i32 noundef -1)
// CHECK:         call i32 @__kmpc_cancel_barrier(
// CHECK:       [[RET]]:
// CHECK-NEXT:    ret void

// CHECK-LABEL: define internal void @_Z4loopii.omp_outlined(
// CHECK:       {{^}}if.end:
// CHECK-NOT:     __kmpc_barrier
// CHECK:         call void @__kmpc_for_static_fini(
// CHECK-NOT:     __kmpc_barrier
// CHECK:         [[RES:%.*]] = call i32 @__kmpc_cancel_barrier(
// CHECK-NEXT:    [[CMP:%.*]] = icmp ne i32 [[RES]], 0
// CHECK-NEXT:    br i1 [[CMP]], label %[[EXIT:.*]], label %[[CONT:.*]]
// CHECK:       [[EXIT]]:
// CHECK-NEXT:    br label %[[RET:.*]]
// CHECK:       [[CONT]]:
// CHECK-NEXT:    call void @_Z4bodyi(i32 noundef -1)
// CHECK:         call i32 @__kmpc_cancel_barrier(
// CHECK:       [[RET]]:
// CHECK-NEXT:    ret void

// CHECK-LABEL: define internal void @_Z6singlei.omp_outlined(
// CHECK:       {{^}}if.end:
// CHECK-NOT:     __kmpc_barrier
// CHECK:         call void @__kmpc_end_single(
// CHECK-NOT:     __kmpc_barrier
// CHECK:         [[RES:%.*]] = call i32 @__kmpc_cancel_barrier(
// CHECK-NEXT:    [[CMP:%.*]] = icmp ne i32 [[RES]], 0
// CHECK-NEXT:    br i1 [[CMP]], label %[[EXIT:.*]], label %[[CONT:.*]]
// CHECK:       [[EXIT]]:
// CHECK-NEXT:    br label %[[RET:.*]]
// CHECK:       [[CONT]]:
// CHECK-NEXT:    call void @_Z4bodyi(i32 noundef -1)
// CHECK:         call i32 @__kmpc_cancel_barrier(
// CHECK:       [[RET]]:
// CHECK-NEXT:    ret void

// A cancelled thread destroys its private copy on the way out.
// CHECK-LABEL: define internal void @_Z12private_copyi.omp_outlined(
// CHECK:       {{^}}if.end:
// CHECK-NEXT:    call void @_ZN1CC1Ev(ptr {{.*}} %[[C:[a-z0-9.]+]])
// CHECK-NOT:     __kmpc_barrier
// CHECK:         [[RES:%.*]] = call i32 @__kmpc_cancel_barrier(
// CHECK-NEXT:    [[CMP:%.*]] = icmp ne i32 [[RES]], 0
// CHECK-NEXT:    br i1 [[CMP]], label %[[EXIT:.*]], label %[[CONT:.*]]
// CHECK:       [[EXIT]]:
// CHECK-NEXT:    store i32 [[DEST:[0-9]+]], ptr %cleanup.dest.slot
// CHECK-NEXT:    br label %[[CLEANUP:.*]]
// CHECK:       [[CONT]]:
// CHECK-NEXT:    call void @_Z4bodyi(i32 noundef -1)
// CHECK:       [[CLEANUP]]:
// CHECK-NEXT:    call void @_ZN1CD1Ev(ptr {{.*}} %[[C]])
// CHECK:         i32 [[DEST]], label %[[RET:.*]]
// CHECK:       [[RET]]:
// CHECK-NEXT:    ret void

// CHECK-LABEL: define internal void @_Z6nowaiti.omp_outlined(
// CHECK:       {{^}}if.end:
// CHECK-NOT:     __kmpc_barrier
// CHECK:         [[RES:%.*]] = call i32 @__kmpc_cancel_barrier(
// CHECK-NEXT:    [[CMP:%.*]] = icmp ne i32 [[RES]], 0
// CHECK-NEXT:    br i1 [[CMP]], label %[[EXIT:.*]], label %[[CONT:.*]]
// CHECK:       [[EXIT]]:
// CHECK-NEXT:    br label %[[RET:.*]]
// CHECK:       [[CONT]]:
// CHECK-NEXT:    call void @_Z4bodyi(i32 noundef -1)
// CHECK-NOT:     barrier
// CHECK:       [[RET]]:
// CHECK-NEXT:    ret void

// A scope in a taskgroup and a taskgroup in a scope: the cancelled thread ends
// the taskgroup on the way out.
// CHECK-LABEL: define internal void @_Z18scope_in_taskgroupi.omp_outlined(
// CHECK:       {{^}}if.end:
// CHECK:         call void @__kmpc_taskgroup(
// CHECK-NOT:     __kmpc_barrier
// CHECK:         [[RES:%.*]] = call i32 @__kmpc_cancel_barrier(
// CHECK-NEXT:    [[CMP:%.*]] = icmp ne i32 [[RES]], 0
// CHECK-NEXT:    br i1 [[CMP]], label %[[EXIT:.*]], label %[[CONT:.*]]
// CHECK:       [[EXIT]]:
// CHECK-NEXT:    store i32 [[DEST:[0-9]+]], ptr %cleanup.dest.slot
// CHECK-NEXT:    br label %[[CLEANUP:.*]]
// CHECK:       [[CONT]]:
// CHECK-NEXT:    call void @_Z4bodyi(i32 noundef -1)
// CHECK-NOT:     __kmpc_barrier
// CHECK:       {{^}}[[CLEANUP]]:
// CHECK-NEXT:    call void @__kmpc_end_taskgroup(
// CHECK:         i32 [[DEST]], label %[[RET:.*]]
// CHECK:       {{^}}[[RET]]:
// CHECK-NEXT:    ret void

// CHECK-LABEL: define internal void @_Z18taskgroup_in_scopei.omp_outlined(
// CHECK:       {{^}}if.end:
// CHECK:         call void @__kmpc_taskgroup(
// CHECK-NOT:     __kmpc_barrier
// CHECK:         [[RES:%.*]] = call i32 @__kmpc_cancel_barrier(
// CHECK-NEXT:    [[CMP:%.*]] = icmp ne i32 [[RES]], 0
// CHECK-NEXT:    br i1 [[CMP]], label %[[EXIT:.*]], label %[[CONT:.*]]
// CHECK:       [[EXIT]]:
// CHECK-NEXT:    store i32 [[DEST:[0-9]+]], ptr %cleanup.dest.slot
// CHECK-NEXT:    br label %[[CLEANUP:.*]]
// CHECK:       [[CONT]]:
// CHECK-NEXT:    call void @_Z4bodyi(i32 noundef -1)
// CHECK:       {{^}}[[CLEANUP]]:
// CHECK-NEXT:    call void @__kmpc_end_taskgroup(
// CHECK:         i32 [[DEST]], label %[[RET:.*]]
// CHECK-NOT:     __kmpc_barrier
// CHECK:       {{^}}[[RET]]:
// CHECK-NEXT:    ret void

// CHECK-LABEL: define internal void @_Z9no_cancelv.omp_outlined(
// CHECK-NOT:     __kmpc_cancel
// CHECK:         call void @__kmpc_barrier(
// CHECK-NEXT:    call void @_Z4bodyi(i32 noundef -1)
// CHECK-NEXT:    call void @__kmpc_barrier(
// CHECK-NOT:     __kmpc_cancel
// CHECK:         ret void
