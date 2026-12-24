// RUN: mlir-translate --mlir-to-llvmir %s | FileCheck %s

// In a parallel region with a cancel construct, a barrier in the body of a
// scope construct, and the implicit barrier of a worksharing loop in it, are
// cancellation points of the region: a thread that waits in one when another
// thread cancels the region leaves the region through the scope's
// finalization, which frees its private copies, then through the finalization
// of the private reduction copies of the scope and the region's finalization
// (.fini). Without a cancel construct the barrier stays a plain barrier.

llvm.func @body()
llvm.func @priv_dealloc(!llvm.ptr)
llvm.func @red_cleanup(!llvm.ptr)

omp.private {type = private} @priv : i32 dealloc {
^bb0(%arg0: !llvm.ptr):
  llvm.call @priv_dealloc(%arg0) : (!llvm.ptr) -> ()
  omp.yield
}

omp.declare_reduction @red : !llvm.ptr alloc {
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
  llvm.call @red_cleanup(%arg0) : (!llvm.ptr) -> ()
  omp.yield
}

llvm.func @scope_barrier() {
  omp.parallel {
    omp.cancel cancellation_construct_type(parallel)
    omp.scope {
      omp.barrier
      llvm.call @body() : () -> ()
      omp.terminator
    }
    omp.terminator
  }
  llvm.return
}
// CHECK-LABEL: define internal void @scope_barrier..omp_par
// CHECK:       .fini:
// CHECK-NEXT:    %[[FINI_TID:.*]] = call i32 @__kmpc_global_thread_num(ptr @1)
// CHECK-NEXT:    %{{.*}} = call i32 @__kmpc_cancel_barrier(ptr @2, i32 %[[FINI_TID]])
// CHECK-NEXT:    br label %omp.par.exit.exitStub
// CHECK:       omp.scope.region:
// CHECK-NEXT:    %[[TID:.*]] = call i32 @__kmpc_global_thread_num(ptr @1)
// CHECK-NEXT:    %[[RES:.*]] = call i32 @__kmpc_cancel_barrier(ptr @{{.*}}, i32 %[[TID]])
// CHECK-NEXT:    %[[CMP:.*]] = icmp eq i32 %[[RES]], 0
// CHECK-NEXT:    br i1 %[[CMP]], label %omp.scope.region.cont, label %omp.scope.region.cncl
// CHECK:       omp.scope.region.cncl:
// CHECK-NEXT:    br label %[[SCOPE_FINI:.fini.*]]
// CHECK:       [[SCOPE_FINI]]:
// CHECK-NEXT:    br label %.fini
// CHECK:       omp.scope.region.cont:
// CHECK-NEXT:    call void @body()
// CHECK-NOT:     call void @__kmpc_barrier(

llvm.func @scope_barrier_private(%x : !llvm.ptr, %r : !llvm.ptr) {
  omp.parallel {
    omp.cancel cancellation_construct_type(parallel)
    omp.scope private(@priv %x -> %px : !llvm.ptr) reduction(byref @red %r -> %pr : !llvm.ptr) {
      omp.barrier
      llvm.call @body() : () -> ()
      omp.terminator
    }
    omp.terminator
  }
  llvm.return
}
// CHECK-LABEL: define internal void @scope_barrier_private..omp_par
// CHECK:       omp.scope.region:
// CHECK-NEXT:    %[[TID:.*]] = call i32 @__kmpc_global_thread_num(ptr @1)
// CHECK-NEXT:    %[[RES:.*]] = call i32 @__kmpc_cancel_barrier(ptr @{{.*}}, i32 %[[TID]])
// CHECK-NEXT:    %[[CMP:.*]] = icmp eq i32 %[[RES]], 0
// CHECK-NEXT:    br i1 %[[CMP]], label %omp.scope.region.cont, label %omp.scope.region.cncl
// CHECK:       omp.scope.region.cncl:
// CHECK-NEXT:    br label %[[SCOPE_FINI:.fini.*]]
// CHECK:       [[SCOPE_FINI]]:
// CHECK-NEXT:    call void @priv_dealloc(ptr %{{.*}})
// CHECK-NEXT:    br label %[[RED_FINI:.fini.*]]
// CHECK:       [[RED_FINI]]:
// CHECK-NEXT:    %[[RED:.*]] = load ptr, ptr %{{.*}}, align 8
// CHECK-NEXT:    call void @red_cleanup(ptr %[[RED]])
// CHECK-NEXT:    br label %.fini
// CHECK:       omp.scope.region.cont:
// CHECK-NEXT:    call void @body()
// CHECK-NOT:     call void @__kmpc_barrier(

llvm.func @scope_wsloop(%lb : i32, %ub : i32, %step : i32, %x : !llvm.ptr) {
  omp.parallel {
    omp.cancel cancellation_construct_type(parallel)
    omp.scope private(@priv %x -> %px : !llvm.ptr) {
      omp.wsloop {
        omp.loop_nest (%iv) : i32 = (%lb) to (%ub) step (%step) {
          llvm.call @body() : () -> ()
          omp.yield
        }
      }
      omp.terminator
    }
    omp.terminator
  }
  llvm.return
}
// CHECK-LABEL: define internal void @scope_wsloop..omp_par
// CHECK:       omp_loop.exit:
// CHECK-NEXT:    call void @__kmpc_for_static_fini(
// CHECK-NEXT:    %[[TID:.*]] = call i32 @__kmpc_global_thread_num(ptr @1)
// CHECK-NEXT:    %[[RES:.*]] = call i32 @__kmpc_cancel_barrier(ptr @2, i32 %[[TID]])
// CHECK-NEXT:    %[[CMP:.*]] = icmp eq i32 %[[RES]], 0
// CHECK-NEXT:    br i1 %[[CMP]], label %omp_loop.after, label %omp_loop.exit.cncl
// CHECK:       omp_loop.exit.cncl:
// CHECK-NEXT:    br label %[[SCOPE_FINI:.fini.*]]
// CHECK:       [[SCOPE_FINI]]:
// CHECK-NEXT:    call void @priv_dealloc(ptr %{{.*}})
// CHECK-NEXT:    br label %.fini
// CHECK:       omp_region.finalize:
// CHECK-NEXT:    call void @priv_dealloc(ptr %{{.*}})
// CHECK-NEXT:    %[[TID2:.*]] = call i32 @__kmpc_global_thread_num(ptr @1)
// CHECK-NEXT:    %{{.*}} = call i32 @__kmpc_cancel_barrier(ptr @2, i32 %[[TID2]])

// The barrier after the firstprivate copies of the scope (private_barrier) is
// a cancellation point too, and the body is generated after its check.
omp.private {type = firstprivate} @fpriv : i32 copy {
^bb0(%arg0: !llvm.ptr, %arg1: !llvm.ptr):
  %0 = llvm.load %arg0 : !llvm.ptr -> i32
  llvm.store %0, %arg1 : i32, !llvm.ptr
  omp.yield(%arg1 : !llvm.ptr)
} dealloc {
^bb0(%arg0: !llvm.ptr):
  llvm.call @priv_dealloc(%arg0) : (!llvm.ptr) -> ()
  omp.yield
}

llvm.func @scope_private_barrier(%x : !llvm.ptr) {
  omp.parallel {
    omp.cancel cancellation_construct_type(parallel)
    omp.scope private(@fpriv %x -> %px : !llvm.ptr) private_barrier {
      llvm.call @body() : () -> ()
      omp.terminator
    }
    omp.terminator
  }
  llvm.return
}
// CHECK-LABEL: define internal void @scope_private_barrier..omp_par
// CHECK:       omp.private.copy:
// CHECK:         store i32 %{{.*}}, ptr %[[PRIV:omp.private.alloc]], align 4
// CHECK-NEXT:    %[[TID:.*]] = call i32 @__kmpc_global_thread_num(ptr @1)
// CHECK-NEXT:    %[[RES:.*]] = call i32 @__kmpc_cancel_barrier(ptr @{{.*}}, i32 %[[TID]])
// CHECK-NEXT:    %[[CMP:.*]] = icmp eq i32 %[[RES]], 0
// CHECK-NEXT:    br i1 %[[CMP]], label %[[CONT:.*]], label %[[CNCL:.*]]
// CHECK:       [[CNCL]]:
// CHECK-NEXT:    br label %[[SCOPE_FINI:.fini.*]]
// CHECK:       [[SCOPE_FINI]]:
// CHECK-NEXT:    call void @priv_dealloc(ptr %[[PRIV]])
// CHECK-NEXT:    br label %.fini
// CHECK:       [[CONT]]:
// CHECK-NEXT:    br label %omp.scope.region
// CHECK:       omp.scope.region:
// CHECK-NEXT:    call void @body()
// CHECK:       omp_region.finalize:
// CHECK-NEXT:    call void @priv_dealloc(ptr %[[PRIV]])
// CHECK-NEXT:    %[[TID2:.*]] = call i32 @__kmpc_global_thread_num(ptr @1)
// CHECK-NEXT:    %{{.*}} = call i32 @__kmpc_cancel_barrier(ptr @2, i32 %[[TID2]])

// A barrier in a scope without a barrier of its own.
llvm.func @scope_nowait_barrier(%x : !llvm.ptr) {
  omp.parallel {
    omp.cancel cancellation_construct_type(parallel)
    omp.scope nowait private(@priv %x -> %px : !llvm.ptr) {
      omp.barrier
      llvm.call @body() : () -> ()
      omp.terminator
    }
    omp.terminator
  }
  llvm.return
}
// CHECK-LABEL: define internal void @scope_nowait_barrier..omp_par
// CHECK:       omp.scope.region:
// CHECK-NEXT:    %[[TID:.*]] = call i32 @__kmpc_global_thread_num(ptr @1)
// CHECK-NEXT:    %[[RES:.*]] = call i32 @__kmpc_cancel_barrier(ptr @{{.*}}, i32 %[[TID]])
// CHECK-NEXT:    %[[CMP:.*]] = icmp eq i32 %[[RES]], 0
// CHECK-NEXT:    br i1 %[[CMP]], label %omp.scope.region.cont, label %omp.scope.region.cncl
// CHECK:       omp.scope.region.cncl:
// CHECK-NEXT:    br label %[[SCOPE_FINI:.fini.*]]
// CHECK:       [[SCOPE_FINI]]:
// CHECK-NEXT:    call void @priv_dealloc(ptr %{{.*}})
// CHECK-NEXT:    br label %.fini
// CHECK:       omp.scope.region.cont:
// CHECK-NEXT:    call void @body()
// CHECK:       omp_region.finalize:
// CHECK-NEXT:    call void @priv_dealloc(ptr %{{.*}})
// CHECK-NEXT:    br label %omp.region.cont
// CHECK-NOT:     barrier
// CHECK:         ret void

// A barrier in a taskgroup in a scope leaves through the end of the taskgroup
// and the scope's finalization.
llvm.func @taskgroup_in_scope(%x : !llvm.ptr) {
  omp.parallel {
    omp.cancel cancellation_construct_type(parallel)
    omp.scope private(@priv %x -> %px : !llvm.ptr) {
      omp.taskgroup {
        omp.barrier
        llvm.call @body() : () -> ()
        omp.terminator
      }
      omp.terminator
    }
    omp.terminator
  }
  llvm.return
}
// CHECK-LABEL: define internal void @taskgroup_in_scope..omp_par
// CHECK:       omp.taskgroup.region:
// CHECK-NEXT:    %[[TID:.*]] = call i32 @__kmpc_global_thread_num(ptr @1)
// CHECK-NEXT:    %[[RES:.*]] = call i32 @__kmpc_cancel_barrier(ptr @{{.*}}, i32 %[[TID]])
// CHECK-NEXT:    %[[CMP:.*]] = icmp eq i32 %[[RES]], 0
// CHECK-NEXT:    br i1 %[[CMP]], label %omp.taskgroup.region.cont, label %omp.taskgroup.region.cncl
// CHECK:       omp.taskgroup.region.cncl:
// CHECK-NEXT:    br label %[[TG_FINI:.fini.*]]
// CHECK:       [[TG_FINI]]:
// CHECK-NEXT:    call void @__kmpc_end_taskgroup(
// CHECK-NEXT:    br label %[[SCOPE_FINI:.fini.*]]
// CHECK:       [[SCOPE_FINI]]:
// CHECK-NEXT:    call void @priv_dealloc(ptr %{{.*}})
// CHECK-NEXT:    br label %.fini
// CHECK:       omp.taskgroup.region.cont:
// CHECK-NEXT:    call void @body()

// A barrier in a scope in a scope frees the private copies of both.
llvm.func @scope_in_scope(%x : !llvm.ptr, %y : !llvm.ptr) {
  omp.parallel {
    omp.cancel cancellation_construct_type(parallel)
    omp.scope private(@priv %x -> %px : !llvm.ptr) {
      omp.scope private(@priv %y -> %py : !llvm.ptr) {
        omp.barrier
        llvm.call @body() : () -> ()
        omp.terminator
      }
      omp.terminator
    }
    omp.terminator
  }
  llvm.return
}
// CHECK-LABEL: define internal void @scope_in_scope..omp_par
// CHECK:         %[[OUTER:omp.private.alloc]] = alloca i32
// CHECK-NEXT:    %[[INNER:omp.private.alloc[0-9]+]] = alloca i32
// CHECK:       [[INNER_REGION:omp.scope.region[0-9]+]]:
// CHECK-NEXT:    %[[TID:.*]] = call i32 @__kmpc_global_thread_num(ptr @1)
// CHECK-NEXT:    %[[RES:.*]] = call i32 @__kmpc_cancel_barrier(ptr @{{.*}}, i32 %[[TID]])
// CHECK-NEXT:    %[[CMP:.*]] = icmp eq i32 %[[RES]], 0
// CHECK-NEXT:    br i1 %[[CMP]], label %[[INNER_REGION]].cont, label %[[INNER_REGION]].cncl
// CHECK:       [[INNER_REGION]].cncl:
// CHECK-NEXT:    br label %[[INNER_FINI:.fini.*]]
// CHECK:       [[INNER_FINI]]:
// CHECK-NEXT:    call void @priv_dealloc(ptr %[[INNER]])
// CHECK-NEXT:    br label %[[OUTER_FINI:.fini.*]]
// CHECK:       [[OUTER_FINI]]:
// CHECK-NEXT:    call void @priv_dealloc(ptr %[[OUTER]])
// CHECK-NEXT:    br label %.fini
// CHECK:       [[INNER_REGION]].cont:
// CHECK-NEXT:    call void @body()

llvm.func @parallel_scope_barrier() {
  omp.parallel {
    omp.scope {
      omp.barrier
      llvm.call @body() : () -> ()
      omp.terminator
    }
    omp.terminator
  }
  llvm.return
}
// CHECK-LABEL: define internal void @parallel_scope_barrier..omp_par
// CHECK-NOT:     __kmpc_cancel
// CHECK:       omp.scope.region:
// CHECK-NEXT:    %[[TID:.*]] = call i32 @__kmpc_global_thread_num(ptr @1)
// CHECK-NEXT:    call void @__kmpc_barrier(ptr @{{.*}}, i32 %[[TID]])
// CHECK-NEXT:    call void @body()
// CHECK-NOT:     __kmpc_cancel
// CHECK:         ret void
