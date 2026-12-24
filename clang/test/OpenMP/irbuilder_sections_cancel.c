// RUN: %clang_cc1 -fopenmp-enable-irbuilder -verify -fopenmp -x c -triple x86_64-unknown-unknown -emit-llvm %s -o - | FileCheck %s
// expected-no-diagnostics

// A cancel sections construct in a section leaves the sections construct, not
// just the section: its thread runs none of the later sections assigned to it.
// With the OpenMPIRBuilder, the cancellation went to the finalization that the
// section shares with its normal exit, and from there to the next section.

void body(int);

void cancel_sections(int n) {
#pragma omp parallel
#pragma omp sections
  {
#pragma omp section
    body(0);
#pragma omp section
    {
      if (n > 1) {
#pragma omp cancel sections
      }
      body(1);
    }
#pragma omp section
    {
#pragma omp cancel sections
      body(2);
    }
  }
}

// Both cancellations go to the end of the sections loop, which ends the
// worksharing of the sections and holds their barrier.

// CHECK-LABEL: define internal void @cancel_sections..omp_par(
// CHECK:       omp_section_loop.exit:
// CHECK-NEXT:    call void @__kmpc_for_static_fini(
// CHECK-NEXT:    [[TID:%.*]] = call i32 @__kmpc_global_thread_num(
// CHECK-NEXT:    call void @__kmpc_barrier(ptr @{{[0-9]+}}, i32 [[TID]])
// CHECK:       omp_section_loop.body.case6:
// CHECK:         [[RES2:%.*]] = call i32 @__kmpc_cancel(ptr @{{[0-9]+}}, i32 %{{.*}}, i32 3)
// CHECK-NEXT:    [[CMP2:%.*]] = icmp eq i32 [[RES2]], 0
// CHECK-NEXT:    br i1 [[CMP2]], label %omp_section_loop.body.case6.split, label %omp_section_loop.body.case6.cncl
// CHECK:       omp_section_loop.body.case6.cncl:
// CHECK-NEXT:    br label %[[FINI2:.*]]
// CHECK:       [[FINI2]]:
// CHECK-NEXT:    br label %omp_section_loop.exit
// CHECK:       omp_section_loop.body.case6.split:
// CHECK-NEXT:    call void @body(i32 noundef 2)
// CHECK:       if.then:
// CHECK:         [[RES1:%.*]] = call i32 @__kmpc_cancel(ptr @{{[0-9]+}}, i32 %{{.*}}, i32 3)
// CHECK-NEXT:    [[CMP1:%.*]] = icmp eq i32 [[RES1]], 0
// CHECK-NEXT:    br i1 [[CMP1]], label %if.then.split, label %if.then.cncl
// CHECK:       if.then.cncl:
// CHECK-NEXT:    br label %[[FINI1:.*]]
// CHECK:       [[FINI1]]:
// CHECK-NEXT:    br label %omp_section_loop.exit
