// RUN: mlir-translate --mlir-to-llvmir %s | FileCheck %s

// In a parallel region with a cancel construct, the implicit barriers of single
// and scope are cancellation points of the region: a thread that waits in one
// when another thread cancels the region leaves the region through its
// finalization (.fini) instead of running the code after the construct. A
// nowait construct has no barrier, and a region without a cancel construct
// keeps a plain barrier.

llvm.func @body()

llvm.func @cancel_parallel_single() {
  omp.parallel {
    omp.cancel cancellation_construct_type(parallel)
    omp.single {
      llvm.call @body() : () -> ()
      omp.terminator
    }
    llvm.call @body() : () -> ()
    omp.terminator
  }
  llvm.return
}
// CHECK-LABEL: define internal void @cancel_parallel_single..omp_par
// CHECK:       .fini:
// CHECK-NEXT:    %[[FINI_TID:.*]] = call i32 @__kmpc_global_thread_num(ptr @1)
// CHECK-NEXT:    %{{.*}} = call i32 @__kmpc_cancel_barrier(ptr @2, i32 %[[FINI_TID]])
// CHECK-NEXT:    br label %omp.par.exit.exitStub
// CHECK:       omp_region.end:
// CHECK-NEXT:    %[[TID:.*]] = call i32 @__kmpc_global_thread_num(ptr @1)
// CHECK-NEXT:    %[[RES:.*]] = call i32 @__kmpc_cancel_barrier(ptr @2, i32 %[[TID]])
// CHECK-NEXT:    %[[CMP:.*]] = icmp eq i32 %[[RES]], 0
// CHECK-NEXT:    br i1 %[[CMP]], label %omp_region.end.cont, label %omp_region.end.cncl
// CHECK:       omp_region.end.cncl:
// CHECK-NEXT:    br label %.fini
// CHECK:       omp_region.end.cont:
// CHECK-NEXT:    call void @body()
// CHECK:       omp_region.finalize:
// CHECK-NEXT:    call void @__kmpc_end_single(
// CHECK-NEXT:    br label %omp_region.end

llvm.func @cancel_parallel_scope() {
  omp.parallel {
    omp.cancel cancellation_construct_type(parallel)
    omp.scope {
      llvm.call @body() : () -> ()
      omp.terminator
    }
    llvm.call @body() : () -> ()
    omp.terminator
  }
  llvm.return
}
// CHECK-LABEL: define internal void @cancel_parallel_scope..omp_par
// CHECK:       omp.scope.region:
// CHECK-NEXT:    call void @body()
// CHECK:       omp_region.finalize:
// CHECK-NEXT:    %[[TID:.*]] = call i32 @__kmpc_global_thread_num(ptr @1)
// CHECK-NEXT:    %[[RES:.*]] = call i32 @__kmpc_cancel_barrier(ptr @2, i32 %[[TID]])
// CHECK-NEXT:    %[[CMP:.*]] = icmp eq i32 %[[RES]], 0
// CHECK-NEXT:    br i1 %[[CMP]], label %omp_region.finalize.cont, label %omp_region.finalize.cncl
// CHECK:       omp_region.finalize.cncl:
// CHECK-NEXT:    br label %.fini
// CHECK:       omp_region.finalize.cont:
// CHECK-NEXT:    call void @body()

llvm.func @cancel_parallel_single_nowait() {
  omp.parallel {
    omp.cancel cancellation_construct_type(parallel)
    omp.single nowait {
      llvm.call @body() : () -> ()
      omp.terminator
    }
    llvm.call @body() : () -> ()
    omp.terminator
  }
  llvm.return
}
// CHECK-LABEL: define internal void @cancel_parallel_single_nowait..omp_par
// CHECK:         call i32 @__kmpc_single(
// CHECK:       omp_region.end:
// CHECK-NEXT:    call void @body()
// CHECK-NOT:     __kmpc_cancel_barrier
// CHECK:       omp_region.finalize:
// CHECK-NEXT:    call void @__kmpc_end_single(

llvm.func @parallel_single() {
  omp.parallel {
    omp.single {
      llvm.call @body() : () -> ()
      omp.terminator
    }
    llvm.call @body() : () -> ()
    omp.terminator
  }
  llvm.return
}
// CHECK-LABEL: define internal void @parallel_single..omp_par
// CHECK-NOT:     __kmpc_cancel
// CHECK:       omp_region.end:
// CHECK-NEXT:    %[[TID:.*]] = call i32 @__kmpc_global_thread_num(ptr @1)
// CHECK-NEXT:    call void @__kmpc_barrier(ptr @2, i32 %[[TID]])
// CHECK-NEXT:    call void @body()
// CHECK-NOT:     __kmpc_cancel
// CHECK:         ret void
