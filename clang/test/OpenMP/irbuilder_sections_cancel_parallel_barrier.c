// RUN: %clang_cc1 -fopenmp-enable-irbuilder -verify -fopenmp -fopenmp-version=45 -x c -triple x86_64-unknown-unknown -emit-llvm %s -o - | FileCheck %s
// expected-no-diagnostics

// In a parallel region with a cancel construct, the implicit barrier of a
// sections construct is a cancellation point of the region: a thread that
// waits in it when another thread cancels the region leaves the region instead
// of running the code after the sections. This holds when the sections can be
// cancelled themselves. A region without a cancel construct keeps a plain
// barrier, and nowait sections have none.

void body(int);

void cancel_parallel(int flag) {
#pragma omp parallel
  {
    if (flag) {
#pragma omp cancel parallel
    }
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

void cancel_sections(int flag) {
#pragma omp parallel
  {
    if (flag) {
#pragma omp cancel parallel
    }
#pragma omp sections
    {
#pragma omp section
      {
        if (flag > 1) {
#pragma omp cancel sections
        }
        body(0);
      }
#pragma omp section
      body(1);
    }
    body(-1);
  }
}

void no_cancel(void) {
#pragma omp parallel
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

void cancel_nowait(int flag) {
#pragma omp parallel
  {
    if (flag) {
#pragma omp cancel parallel
    }
#pragma omp sections nowait
    {
#pragma omp section
      body(0);
#pragma omp section
      body(1);
    }
    body(-1);
  }
}

// The barrier's result decides: a cancelled region is left through the
// region's finalization (.fini), otherwise the code after the sections runs.

// CHECK-LABEL: define internal void @cancel_parallel..omp_par(
// CHECK:       omp_section_loop.exit:
// CHECK-NEXT:    call void @__kmpc_for_static_fini(
// CHECK-NEXT:    [[TID:%.*]] = call i32 @__kmpc_global_thread_num(
// CHECK-NEXT:    [[RES:%.*]] = call i32 @__kmpc_cancel_barrier(ptr @{{[0-9]+}}, i32 [[TID]])
// CHECK-NEXT:    [[CMP:%.*]] = icmp eq i32 [[RES]], 0
// CHECK-NEXT:    br i1 [[CMP]], label %omp_section_loop.after, label %omp_section_loop.exit.cncl
// CHECK:       omp_section_loop.exit.cncl:
// CHECK-NEXT:    br label %.fini
// CHECK:       .fini:
// CHECK-NEXT:    br label %omp.par.exit.exitStub
// CHECK:       omp_section_loop.after:
// CHECK-SAME:    ; preds = %omp_section_loop.exit{{$}}
// CHECK-NEXT:    call void @body(i32 noundef -1)

// CHECK-LABEL: define internal void @cancel_sections..omp_par(
// CHECK:       omp_section_loop.exit:
// CHECK-NEXT:    call void @__kmpc_for_static_fini(
// CHECK-NEXT:    [[TID:%.*]] = call i32 @__kmpc_global_thread_num(
// CHECK-NEXT:    [[RES:%.*]] = call i32 @__kmpc_cancel_barrier(ptr @{{[0-9]+}}, i32 [[TID]])
// CHECK-NEXT:    [[CMP:%.*]] = icmp eq i32 [[RES]], 0
// CHECK-NEXT:    br i1 [[CMP]], label %omp_section_loop.after, label %omp_section_loop.exit.cncl
// CHECK:       omp_section_loop.exit.cncl:
// CHECK-NEXT:    br label %.fini
// CHECK:       .fini:
// CHECK-NEXT:    br label %omp.par.exit.exitStub
// CHECK:       omp_section_loop.after:
// CHECK-SAME:    ; preds = %omp_section_loop.exit{{$}}
// CHECK-NEXT:    call void @body(i32 noundef -1)
// CHECK:         call i32 @__kmpc_cancel(ptr @{{[0-9]+}}, i32 %{{.*}}, i32 3)

// CHECK-LABEL: define internal void @no_cancel..omp_par(
// CHECK-NOT:     __kmpc_cancel
// CHECK:       omp_section_loop.exit:
// CHECK-NEXT:    call void @__kmpc_for_static_fini(
// CHECK-NEXT:    [[TID:%.*]] = call i32 @__kmpc_global_thread_num(
// CHECK-NEXT:    call void @__kmpc_barrier(ptr @{{[0-9]+}}, i32 [[TID]])
// CHECK-NEXT:    br label %omp_section_loop.after
// CHECK-NOT:     __kmpc_cancel
// CHECK:         ret void

// CHECK-LABEL: define internal void @cancel_nowait..omp_par(
// CHECK:       omp_section_loop.exit:
// CHECK-NEXT:    call void @__kmpc_for_static_fini(
// CHECK-NEXT:    br label %omp_section_loop.after
// CHECK-NOT:     barrier
// CHECK:         ret void
