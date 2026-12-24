// RUN: %clang_cc1 -fopenmp-enable-irbuilder -verify -fopenmp -fopenmp-version=45 -x c -triple x86_64-unknown-unknown -emit-llvm %s -o - | FileCheck %s
// expected-no-diagnostics

// In a parallel region with a cancel construct, the implicit barrier of a
// worksharing loop is a cancellation point of the region: a thread that waits
// in it when another thread cancels the region leaves the region instead of
// running the code after the loop. This holds for the static, static chunked
// and dynamic lowerings. A region without a cancel construct keeps a plain
// barrier, and a nowait loop has none.

void body(int);

void cancel_static(int n, int flag) {
#pragma omp parallel
  {
    if (flag) {
#pragma omp cancel parallel
    }
#pragma omp for
    for (int i = 0; i < n; ++i)
      body(i);
    body(-1);
  }
}

void cancel_static_chunked(int n, int flag) {
#pragma omp parallel
  {
    if (flag) {
#pragma omp cancel parallel
    }
#pragma omp for schedule(static, 2)
    for (int i = 0; i < n; ++i)
      body(i);
    body(-1);
  }
}

void cancel_dynamic(int n, int flag) {
#pragma omp parallel
  {
    if (flag) {
#pragma omp cancel parallel
    }
#pragma omp for schedule(dynamic)
    for (int i = 0; i < n; ++i)
      body(i);
    body(-1);
  }
}

void no_cancel(int n) {
#pragma omp parallel
  {
#pragma omp for
    for (int i = 0; i < n; ++i)
      body(i);
    body(-1);
  }
}

void cancel_nowait(int n, int flag) {
#pragma omp parallel
  {
    if (flag) {
#pragma omp cancel parallel
    }
#pragma omp for nowait
    for (int i = 0; i < n; ++i)
      body(i);
    body(-1);
  }
}

// The barrier's result decides: a cancelled region is left through the
// region's finalization (.fini), otherwise the code after the loop runs. The
// barrier's block remains the only predecessor of the block after the loop.

// CHECK-LABEL: define internal void @cancel_static..omp_par(
// CHECK:       omp_loop.exit:
// CHECK-NEXT:    call void @__kmpc_for_static_fini(
// CHECK-NEXT:    [[TID:%.*]] = call i32 @__kmpc_global_thread_num(
// CHECK-NEXT:    [[RES:%.*]] = call i32 @__kmpc_cancel_barrier(ptr @{{[0-9]+}}, i32 [[TID]])
// CHECK-NEXT:    [[CMP:%.*]] = icmp eq i32 [[RES]], 0
// CHECK-NEXT:    br i1 [[CMP]], label %omp_loop.after, label %omp_loop.exit.cncl
// CHECK:       omp_loop.exit.cncl:
// CHECK-NEXT:    br label %.fini
// CHECK:       .fini:
// CHECK-NEXT:    br label %omp.par.exit.exitStub
// CHECK:       omp_loop.after:
// CHECK-SAME:    ; preds = %omp_loop.exit{{$}}
// CHECK-NEXT:    call void @body(i32 noundef -1)

// CHECK-LABEL: define internal void @cancel_static_chunked..omp_par(
// CHECK:       omp_dispatch.exit:
// CHECK-NEXT:    call void @__kmpc_for_static_fini(
// CHECK-NEXT:    [[TID:%.*]] = call i32 @__kmpc_global_thread_num(
// CHECK-NEXT:    [[RES:%.*]] = call i32 @__kmpc_cancel_barrier(ptr @{{[0-9]+}}, i32 [[TID]])
// CHECK-NEXT:    [[CMP:%.*]] = icmp eq i32 [[RES]], 0
// CHECK-NEXT:    br i1 [[CMP]], label %omp_dispatch.after, label %omp_dispatch.exit.cncl
// CHECK:       omp_dispatch.exit.cncl:
// CHECK-NEXT:    br label %.fini
// CHECK:       .fini:
// CHECK-NEXT:    br label %omp.par.exit.exitStub
// CHECK:       omp_dispatch.after:
// CHECK-SAME:    ; preds = %omp_dispatch.exit{{$}}
// CHECK-NEXT:    br label %omp_loop.after
// CHECK:       omp_loop.after:
// CHECK-NEXT:    call void @body(i32 noundef -1)

// CHECK-LABEL: define internal void @cancel_dynamic..omp_par(
// CHECK:         call void @__kmpc_dispatch_init_4u(
// CHECK:       omp_loop.exit:
// CHECK-NEXT:    [[TID:%.*]] = call i32 @__kmpc_global_thread_num(
// CHECK-NEXT:    [[RES:%.*]] = call i32 @__kmpc_cancel_barrier(ptr @{{[0-9]+}}, i32 [[TID]])
// CHECK-NEXT:    [[CMP:%.*]] = icmp eq i32 [[RES]], 0
// CHECK-NEXT:    br i1 [[CMP]], label %omp_loop.after, label %omp_loop.exit.cncl
// CHECK:       omp_loop.exit.cncl:
// CHECK-NEXT:    br label %.fini
// CHECK:       .fini:
// CHECK-NEXT:    br label %omp.par.exit.exitStub
// CHECK:       omp_loop.after:
// CHECK-SAME:    ; preds = %omp_loop.exit{{$}}
// CHECK-NEXT:    call void @body(i32 noundef -1)

// CHECK-LABEL: define internal void @no_cancel..omp_par(
// CHECK-NOT:     __kmpc_cancel
// CHECK:       omp_loop.exit:
// CHECK-NEXT:    call void @__kmpc_for_static_fini(
// CHECK-NEXT:    [[TID:%.*]] = call i32 @__kmpc_global_thread_num(
// CHECK-NEXT:    call void @__kmpc_barrier(ptr @{{[0-9]+}}, i32 [[TID]])
// CHECK-NEXT:    br label %omp_loop.after
// CHECK-NOT:     __kmpc_cancel
// CHECK:         ret void

// CHECK-LABEL: define internal void @cancel_nowait..omp_par(
// CHECK:       omp_loop.exit:
// CHECK-NEXT:    call void @__kmpc_for_static_fini(
// CHECK-NEXT:    br label %omp_loop.after
// CHECK-NOT:     barrier
// CHECK:         ret void
