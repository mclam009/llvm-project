// RUN: %clang_cc1 -fopenmp-enable-irbuilder -verify -fopenmp -x c++ -triple x86_64-unknown-unknown -emit-llvm %s -o - | FileCheck %s
// expected-no-diagnostics

// With the OpenMPIRBuilder, a cancellation point construct in a parallel
// region or a sections construct that has a cancel construct asks the runtime
// whether the construct was cancelled, and leaves it if so, through the
// destructors of the locals whose scopes it leaves, as Clang's own lowering
// does. In a construct without a cancel construct it does nothing. The
// construct was dropped.

struct C {
  C();
  ~C();
};
void body(int);

void parallel_point(int n) {
#pragma omp parallel
  {
    if (n > 1) {
#pragma omp cancel parallel
    }
    C c;
#pragma omp cancellation point parallel
    body(1);
  }
}

void sections_point(int n) {
#pragma omp parallel
#pragma omp sections
  {
#pragma omp section
    {
#pragma omp cancel sections
    }
#pragma omp section
    {
#pragma omp cancellation point sections
      body(2);
    }
  }
}

void no_cancel(int n) {
#pragma omp parallel
  {
#pragma omp cancellation point parallel
    body(3);
  }
}

// The cancellation point leaves through the destructor of c to the region's
// finalization (.fini).

// CHECK-LABEL: define internal void @_Z14parallel_pointi..omp_par(
// CHECK:         call void @_ZN1CC1Ev(ptr {{.*}} %c)
// CHECK-NEXT:    %[[TID:.*]] = call i32 @__kmpc_global_thread_num(ptr @1)
// CHECK-NEXT:    %[[RES:.*]] = call i32 @__kmpc_cancellationpoint(ptr @1, i32 %[[TID]], i32 1)
// CHECK-NEXT:    %[[CMP:.*]] = icmp eq i32 %[[RES]], 0
// CHECK-NEXT:    br i1 %[[CMP]], label %[[CONT:.*]], label %[[CNCL:.*]]
// CHECK:       [[CNCL]]:
// CHECK-NEXT:    store i32 [[EXIT:[0-9]+]], ptr %cleanup.dest.slot
// CHECK-NEXT:    br label %[[CLEANUP:.*]]
// CHECK:       [[CLEANUP]]:
// CHECK-NEXT:    call void @_ZN1CD1Ev(ptr {{.*}} %c)
// CHECK-NEXT:    %[[DEST:.*]] = load i32, ptr %cleanup.dest.slot
// CHECK-NEXT:    switch i32 %[[DEST]], label %{{.*}} [
// CHECK-NEXT:      i32 0, label %{{.*}}
// CHECK-NEXT:      i32 [[EXIT]], label %omp.cancel.exit
// CHECK-NEXT:    ]
// CHECK:       omp.cancel.exit:
// CHECK-NEXT:    br label %.fini
// CHECK:       [[CONT]]:
// CHECK-NEXT:    call void @_Z4bodyi(i32 noundef 1)

// The cancellation point leaves the sections loop.

// CHECK-LABEL: define internal void @_Z14sections_pointi..omp_par(
// CHECK:       omp_section_loop.body.case{{[0-9]+}}:
// CHECK-NEXT:    %[[STID:.*]] = call i32 @__kmpc_global_thread_num(ptr @1)
// CHECK-NEXT:    %[[SRES:.*]] = call i32 @__kmpc_cancellationpoint(ptr @1, i32 %[[STID]], i32 3)
// CHECK-NEXT:    %[[SCMP:.*]] = icmp eq i32 %[[SRES]], 0
// CHECK-NEXT:    br i1 %[[SCMP]], label %[[SCONT:.*]], label %[[SCNCL:.*]]
// CHECK:       [[SCNCL]]:
// CHECK-NEXT:    br label %[[SFINI:.*]]
// CHECK:       [[SFINI]]:
// CHECK-NEXT:    br label %omp_section_loop.exit
// CHECK:       [[SCONT]]:
// CHECK-NEXT:    call void @_Z4bodyi(i32 noundef 2)

// Without a cancel construct, nothing.

// CHECK-LABEL: define internal void @_Z9no_canceli..omp_par(
// CHECK-NOT:     __kmpc_cancel
// CHECK:         call void @_Z4bodyi(i32 noundef 3)
// CHECK-NOT:     __kmpc_cancel
// CHECK:         ret void
