// RUN: %clang_cc1 -fopenmp-enable-irbuilder -verify -fopenmp -x c -triple x86_64-unknown-unknown -emit-llvm %s -o - | FileCheck %s
// expected-no-diagnostics

// With the OpenMPIRBuilder, the condition of the if clause of a cancel
// construct is converted to bool before createCancel branches on it: in C it
// has type int, and the branch on the int was invalid IR.

void body(int);

void cancel_parallel(int n) {
#pragma omp parallel
  {
#pragma omp cancel parallel if (n > 1)
    body(n);
  }
}

void cancel_sections(int n) {
#pragma omp parallel
#pragma omp sections
  {
#pragma omp section
    {
#pragma omp cancel sections if (n)
      body(n);
    }
  }
}

// The cancel branches on the i1 of the comparison; where the condition is
// false, the construct is a cancellation point.

// CHECK-LABEL: define internal void @cancel_parallel..omp_par(
// CHECK:       omp.par.region:
// CHECK:         [[COND:%.*]] = icmp sgt i32 %{{.*}}, 1
// CHECK-NEXT:    br i1 [[COND]], label %[[THEN:.*]], label %[[ELSE:.*]]
// CHECK:       {{^}}[[ELSE]]:
// CHECK:         call i32 @__kmpc_cancellationpoint(ptr @{{[0-9]+}}, i32 %{{.*}}, i32 1)
// CHECK:       {{^}}[[THEN]]:
// CHECK:         call i32 @__kmpc_cancel(ptr @{{[0-9]+}}, i32 %{{.*}}, i32 1)

// CHECK-LABEL: define internal void @cancel_sections..omp_par(
// CHECK:       omp_section_loop.body.case:
// CHECK:         [[COND:%.*]] = icmp ne i32 %{{.*}}, 0
// CHECK-NEXT:    br i1 [[COND]], label %[[THEN:.*]], label %[[ELSE:.*]]
// CHECK:       {{^}}[[ELSE]]:
// CHECK:         call i32 @__kmpc_cancellationpoint(ptr @{{[0-9]+}}, i32 %{{.*}}, i32 3)
// CHECK:       {{^}}[[THEN]]:
// CHECK:         call i32 @__kmpc_cancel(ptr @{{[0-9]+}}, i32 %{{.*}}, i32 3)
