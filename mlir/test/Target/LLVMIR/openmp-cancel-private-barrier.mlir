// RUN: mlir-translate --mlir-to-llvmir %s | FileCheck %s

// In a parallel region with a cancel construct, the barrier after the
// firstprivate copies of a construct (private_barrier) is a cancellation point
// of the region, whose check ends the block of the copies: the body of the
// construct is generated after the check. The translation broke when it went
// on in the block of the copies. The parallel region's own barrier has no
// check: it comes before the region's reductions are initialized. Without a
// cancel construct the barrier stays a plain barrier.

llvm.func @body()

omp.private {type = firstprivate} @fpriv : i32 copy {
^bb0(%arg0: !llvm.ptr, %arg1: !llvm.ptr):
  %0 = llvm.load %arg0 : !llvm.ptr -> i32
  llvm.store %0, %arg1 : i32, !llvm.ptr
  omp.yield(%arg1 : !llvm.ptr)
}

llvm.func @wsloop_private_barrier(%lb : i32, %ub : i32, %step : i32, %x : !llvm.ptr) {
  omp.parallel {
    omp.cancel cancellation_construct_type(parallel)
    omp.wsloop private(@fpriv %x -> %px : !llvm.ptr) private_barrier {
      omp.loop_nest (%iv) : i32 = (%lb) to (%ub) step (%step) {
        llvm.call @body() : () -> ()
        omp.yield
      }
    }
    omp.terminator
  }
  llvm.return
}

llvm.func @parallel_private_barrier(%x : !llvm.ptr) {
  omp.parallel private(@fpriv %x -> %px : !llvm.ptr) private_barrier {
    omp.cancel cancellation_construct_type(parallel)
    llvm.call @body() : () -> ()
    omp.terminator
  }
  llvm.return
}

// A thread that left the parallel region at its own barrier would clean up a
// reduction copy that is not initialized yet. (The cleanup region has two
// blocks: with one, the translation of a parallel region with a cancel
// construct fails.)
llvm.func @red_cleanup(!llvm.ptr)

omp.declare_reduction @add_byref : !llvm.ptr alloc {
  %c1 = llvm.mlir.constant(1 : i64) : i64
  %0 = llvm.alloca %c1 x i32 : (i64) -> !llvm.ptr
  omp.yield(%0 : !llvm.ptr)
} init {
^bb0(%arg0: !llvm.ptr, %arg1: !llvm.ptr):
  %0 = llvm.mlir.constant(0 : i32) : i32
  llvm.store %0, %arg1 : i32, !llvm.ptr
  omp.yield(%arg1 : !llvm.ptr)
} combiner {
^bb0(%arg0: !llvm.ptr, %arg1: !llvm.ptr):
  %0 = llvm.load %arg0 : !llvm.ptr -> i32
  %1 = llvm.load %arg1 : !llvm.ptr -> i32
  %2 = llvm.add %0, %1 : i32
  llvm.store %2, %arg0 : i32, !llvm.ptr
  omp.yield(%arg0 : !llvm.ptr)
} cleanup {
^bb0(%arg0: !llvm.ptr):
  llvm.br ^bb1
^bb1:
  llvm.call @red_cleanup(%arg0) : (!llvm.ptr) -> ()
  omp.yield
}

llvm.func @parallel_private_barrier_reduction(%x : !llvm.ptr, %r : !llvm.ptr) {
  omp.parallel private(@fpriv %x -> %px : !llvm.ptr) private_barrier
      reduction(byref @add_byref %r -> %pr : !llvm.ptr) {
    omp.cancel cancellation_construct_type(parallel)
    llvm.call @body() : () -> ()
    omp.terminator
  }
  llvm.return
}

// A thread that leaves from the barrier after the copies of a worksharing loop
// frees its copies on the way out.
llvm.func @priv_dealloc(!llvm.ptr)

omp.private {type = firstprivate} @fpriv_dealloc : i32 copy {
^bb0(%arg0: !llvm.ptr, %arg1: !llvm.ptr):
  %0 = llvm.load %arg0 : !llvm.ptr -> i32
  llvm.store %0, %arg1 : i32, !llvm.ptr
  omp.yield(%arg1 : !llvm.ptr)
} dealloc {
^bb0(%arg0: !llvm.ptr):
  llvm.call @priv_dealloc(%arg0) : (!llvm.ptr) -> ()
  omp.yield
}

llvm.func @wsloop_private_barrier_dealloc(%lb : i32, %ub : i32, %step : i32, %x : !llvm.ptr) {
  omp.parallel {
    omp.cancel cancellation_construct_type(parallel)
    omp.wsloop private(@fpriv_dealloc %x -> %px : !llvm.ptr) private_barrier {
      omp.loop_nest (%iv) : i32 = (%lb) to (%ub) step (%step) {
        llvm.call @body() : () -> ()
        omp.yield
      }
    }
    omp.terminator
  }
  llvm.return
}

llvm.func @wsloop_private_barrier_nocancel(%lb : i32, %ub : i32, %step : i32, %x : !llvm.ptr) {
  omp.parallel {
    omp.wsloop private(@fpriv %x -> %px : !llvm.ptr) private_barrier {
      omp.loop_nest (%iv) : i32 = (%lb) to (%ub) step (%step) {
        llvm.call @body() : () -> ()
        omp.yield
      }
    }
    omp.terminator
  }
  llvm.return
}

// A cancelled thread leaves the region at the barrier after the copies; the
// others go on to the construct's body.

// CHECK-LABEL: define internal void @wsloop_private_barrier..omp_par(
// CHECK:       omp.private.copy:
// CHECK:         store i32 %{{.*}}, ptr %omp.private.alloc
// CHECK:         [[RES:%.*]] = call i32 @__kmpc_cancel_barrier(
// CHECK-NEXT:    [[CMP:%.*]] = icmp eq i32 [[RES]], 0
// CHECK-NEXT:    br i1 [[CMP]], label %[[CONT:.*]], label %[[CNCL:.*]]
// CHECK:       [[CNCL]]:
// CHECK-NEXT:    br label %.fini
// CHECK:       [[CONT]]:
// CHECK-NEXT:    br label %omp.wsloop.region
// CHECK:       omp.wsloop.region:
// CHECK:         call void @__kmpc_for_static_init_4u(
// CHECK:         call void @body()
// CHECK:         ret void

// The parallel region's own barrier is a cancel barrier without a check: every
// thread goes on to the region's body.
// CHECK-LABEL: define internal void @parallel_private_barrier..omp_par(
// CHECK:       omp.private.copy:
// CHECK:         store i32 %{{.*}}, ptr %omp.private.alloc
// CHECK:         call i32 @__kmpc_cancel_barrier(
// CHECK-NEXT:    br label %[[BODY:.*]]
// CHECK:       [[BODY]]:
// CHECK:         call i32 @__kmpc_cancel(
// CHECK:         call void @body()
// CHECK:         ret void

// No thread leaves before the reduction copy is initialized; the region's exit
// cleans it up.
// CHECK-LABEL: define internal void @parallel_private_barrier_reduction..omp_par(
// CHECK:       omp.private.copy:
// CHECK:         store i32 %{{.*}}, ptr %omp.private.alloc
// CHECK:         call i32 @__kmpc_cancel_barrier(
// CHECK-NEXT:    br label %omp.reduction.init
// CHECK:       omp.reduction.init:
// CHECK-NEXT:    store ptr %[[RED:[0-9]+]], ptr %[[REF:[0-9]+]]
// CHECK-NEXT:    store i32 0, ptr %[[RED]]
// CHECK:         call i32 @__kmpc_cancel(
// CHECK:       {{^}}.fini:
// CHECK-NEXT:    [[P:%.*]] = load ptr, ptr %[[REF]]
// CHECK:         call void @red_cleanup(ptr [[P]])
// CHECK:         ret void

// CHECK-LABEL: define internal void @wsloop_private_barrier_dealloc..omp_par(
// CHECK:       omp.private.copy:
// CHECK:         store i32 %{{.*}}, ptr %[[PRIV:omp.private.alloc]], align 4
// CHECK:         [[RES:%.*]] = call i32 @__kmpc_cancel_barrier(
// CHECK-NEXT:    [[CMP:%.*]] = icmp eq i32 [[RES]], 0
// CHECK-NEXT:    br i1 [[CMP]], label %[[CONT:.*]], label %[[CNCL:.*]]
// CHECK:       [[CNCL]]:
// CHECK-NEXT:    br label %[[COPY_FINI:.fini.*]]
// CHECK:       [[COPY_FINI]]:
// CHECK-NEXT:    call void @priv_dealloc(ptr %[[PRIV]])
// CHECK-NEXT:    br label %.fini
// CHECK:       [[CONT]]:
// CHECK-NEXT:    br label %omp.wsloop.region
// CHECK:         call void @body()
// CHECK:         ret void

// CHECK-LABEL: define internal void @wsloop_private_barrier_nocancel..omp_par(
// CHECK-NOT:     __kmpc_cancel
// CHECK:       omp.private.copy:
// CHECK:         store i32 %{{.*}}, ptr %omp.private.alloc
// CHECK:         call void @__kmpc_barrier(
// CHECK-NEXT:    br label %omp.wsloop.region
// CHECK-NOT:     __kmpc_cancel
// CHECK:         ret void
