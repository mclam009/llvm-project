// RUN: mlir-translate --mlir-to-llvmir %s | FileCheck %s

// In a parallel region with a cancel construct, the implicit barriers of a
// worksharing loop, sections and scope, and the barrier of their reductions,
// are cancellation points of the region. A thread that leaves the region from
// them must still do what the code after the barrier does for the construct:
// close the task-reduction scope, run the cleanup of the private reduction
// copies and the deallocation of the private copies. It does that on its way
// to the region's finalization (.fini). A scope deallocates its private copies
// at the end of its region, before its barrier.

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

omp.declare_reduction @add_i32 : i32 init {
^bb0(%arg0: i32):
  %0 = llvm.mlir.constant(0 : i32) : i32
  omp.yield(%0 : i32)
} combiner {
^bb0(%arg0: i32, %arg1: i32):
  %0 = llvm.add %arg0, %arg1 : i32
  omp.yield(%0 : i32)
}

llvm.func @wsloop(%lb : i32, %ub : i32, %step : i32, %x : !llvm.ptr, %r : !llvm.ptr) {
  omp.parallel {
    omp.cancel cancellation_construct_type(parallel)
    omp.wsloop private(@priv %x -> %px : !llvm.ptr) reduction(byref @red %r -> %pr : !llvm.ptr) {
      omp.loop_nest (%iv) : i32 = (%lb) to (%ub) step (%step) {
        llvm.call @body() : () -> ()
        omp.yield
      }
    }
    omp.terminator
  }
  llvm.return
}
// CHECK-LABEL: define internal void @wsloop..omp_par
// CHECK:       .fini:
// CHECK-NEXT:    %[[FINI_TID:.*]] = call i32 @__kmpc_global_thread_num(ptr @1)
// CHECK-NEXT:    %{{.*}} = call i32 @__kmpc_cancel_barrier(ptr @2, i32 %[[FINI_TID]])
// CHECK-NEXT:    br label %omp.par.exit.exitStub
// CHECK:       omp.private.init:
// CHECK:       omp.reduction.init:
// CHECK:       omp_loop.exit:
// CHECK-NEXT:    call void @__kmpc_for_static_fini(
// CHECK-NEXT:    %[[TID:.*]] = call i32 @__kmpc_global_thread_num(ptr @1)
// CHECK-NEXT:    %[[RES:.*]] = call i32 @__kmpc_cancel_barrier(ptr @2, i32 %[[TID]])
// CHECK-NEXT:    %[[CMP:.*]] = icmp eq i32 %[[RES]], 0
// CHECK-NEXT:    br i1 %[[CMP]], label %omp_loop.after, label %omp_loop.exit.cncl
// CHECK:       omp_loop.exit.cncl:
// CHECK-NEXT:    br label %[[CLEANUP:.fini.*]]
// CHECK:       [[CLEANUP]]:
// CHECK-SAME:    ; preds = %reduce.finalize.cncl, %omp_loop.exit.cncl
// CHECK-NEXT:    %[[RED:.*]] = load ptr, ptr %{{.*}}, align 8
// CHECK-NEXT:    call void @red_cleanup(ptr %[[RED]])
// CHECK-NEXT:    call void @priv_dealloc(ptr %{{.*}})
// CHECK-NEXT:    br label %.fini
// CHECK:       reduce.finalize:
// CHECK:         %[[RES2:.*]] = call i32 @__kmpc_cancel_barrier(
// CHECK-NEXT:    %[[CMP2:.*]] = icmp eq i32 %[[RES2]], 0
// CHECK-NEXT:    br i1 %[[CMP2]], label %reduce.finalize.cont, label %reduce.finalize.cncl
// CHECK:       reduce.finalize.cncl:
// CHECK-NEXT:    br label %[[CLEANUP]]
// CHECK:       reduce.finalize.cont:
// CHECK-NEXT:    %[[RED2:.*]] = load ptr, ptr %{{.*}}, align 8
// CHECK-NEXT:    call void @red_cleanup(ptr %[[RED2]])
// CHECK-NEXT:    call void @priv_dealloc(ptr %{{.*}})

// A nowait loop has no barrier of its own: the barrier of its reductions is
// the first cancellation point after it.
llvm.func @wsloop_nowait(%lb : i32, %ub : i32, %step : i32, %x : !llvm.ptr, %r : !llvm.ptr) {
  omp.parallel {
    omp.cancel cancellation_construct_type(parallel)
    omp.wsloop nowait private(@priv %x -> %px : !llvm.ptr) reduction(byref @red %r -> %pr : !llvm.ptr) {
      omp.loop_nest (%iv) : i32 = (%lb) to (%ub) step (%step) {
        llvm.call @body() : () -> ()
        omp.yield
      }
    }
    omp.terminator
  }
  llvm.return
}
// CHECK-LABEL: define internal void @wsloop_nowait..omp_par
// CHECK:       omp_loop.exit:
// CHECK-NEXT:    call void @__kmpc_for_static_fini(
// CHECK-NEXT:    br label %omp_loop.after
// CHECK:       reduce.finalize:
// CHECK:         %[[RES:.*]] = call i32 @__kmpc_cancel_barrier(
// CHECK-NEXT:    %[[CMP:.*]] = icmp eq i32 %[[RES]], 0
// CHECK-NEXT:    br i1 %[[CMP]], label %reduce.finalize.cont, label %reduce.finalize.cncl
// CHECK:       reduce.finalize.cncl:
// CHECK-NEXT:    br label %[[CLEANUP:.fini.*]]
// CHECK:       [[CLEANUP]]:
// CHECK-NEXT:    %[[RED:.*]] = load ptr, ptr %{{.*}}, align 8
// CHECK-NEXT:    call void @red_cleanup(ptr %[[RED]])
// CHECK-NEXT:    call void @priv_dealloc(ptr %{{.*}})
// CHECK-NEXT:    br label %.fini

// With the task reduction modifier, the loop's barrier comes before the end of
// the task-reduction scope, and the barrier of the reductions after it.
llvm.func @wsloop_task_reduction(%lb : i32, %ub : i32, %step : i32, %r : !llvm.ptr) {
  omp.parallel {
    omp.cancel cancellation_construct_type(parallel)
    omp.wsloop reduction(mod: task, @add_i32 %r -> %pr : !llvm.ptr) {
      omp.loop_nest (%iv) : i32 = (%lb) to (%ub) step (%step) {
        llvm.call @body() : () -> ()
        omp.yield
      }
    }
    omp.terminator
  }
  llvm.return
}
// CHECK-LABEL: define internal void @wsloop_task_reduction..omp_par
// CHECK:         call ptr @__kmpc_taskred_modifier_init(
// CHECK:       omp_loop.exit:
// CHECK:         %[[RES:.*]] = call i32 @__kmpc_cancel_barrier(
// CHECK-NEXT:    %[[CMP:.*]] = icmp eq i32 %[[RES]], 0
// CHECK-NEXT:    br i1 %[[CMP]], label %omp_loop.after, label %omp_loop.exit.cncl
// CHECK:       omp_loop.exit.cncl:
// CHECK-NEXT:    br label %[[CLOSE:.fini.*]]
// CHECK:       [[CLOSE]]:
// CHECK-SAME:    ; preds = %omp_loop.exit.cncl{{$}}
// CHECK:         call void @__kmpc_task_reduction_modifier_fini(ptr @{{.*}}, i32 %{{.*}}, i32 1)
// CHECK-NEXT:    br label %.fini
// CHECK:       omp_loop.after:
// CHECK:         call void @__kmpc_task_reduction_modifier_fini(ptr @{{.*}}, i32 %{{.*}}, i32 1)
// CHECK:       reduce.finalize:
// CHECK:         %[[RES2:.*]] = call i32 @__kmpc_cancel_barrier(
// CHECK-NEXT:    %[[CMP2:.*]] = icmp eq i32 %[[RES2]], 0
// CHECK-NEXT:    br i1 %[[CMP2]], label %reduce.finalize.cont, label %reduce.finalize.cncl
// CHECK:       reduce.finalize.cncl:
// CHECK-NEXT:    br label %[[NOCLOSE:.fini.*]]
// CHECK:       [[NOCLOSE]]:
// CHECK-NEXT:    br label %.fini

llvm.func @scope(%x : !llvm.ptr, %r : !llvm.ptr) {
  omp.parallel {
    omp.cancel cancellation_construct_type(parallel)
    omp.scope private(@priv %x -> %px : !llvm.ptr) reduction(byref @red %r -> %pr : !llvm.ptr) {
      llvm.call @body() : () -> ()
      omp.terminator
    }
    omp.terminator
  }
  llvm.return
}
// CHECK-LABEL: define internal void @scope..omp_par
// CHECK:       omp_region.finalize:
// CHECK-NEXT:    call void @priv_dealloc(ptr %{{.*}})
// CHECK-NEXT:    %[[TID:.*]] = call i32 @__kmpc_global_thread_num(ptr @1)
// CHECK-NEXT:    %[[RES:.*]] = call i32 @__kmpc_cancel_barrier(ptr @{{.*}}, i32 %[[TID]])
// CHECK-NEXT:    %[[CMP:.*]] = icmp eq i32 %[[RES]], 0
// CHECK-NEXT:    br i1 %[[CMP]], label %omp_region.finalize.cont, label %omp_region.finalize.cncl
// CHECK:       omp_region.finalize.cncl:
// CHECK-NEXT:    br label %[[CLEANUP:.fini.*]]
// CHECK:       [[CLEANUP]]:
// CHECK-SAME:    ; preds = %reduce.finalize.cncl, %omp_region.finalize.cncl
// CHECK-NEXT:    %[[RED:.*]] = load ptr, ptr %{{.*}}, align 8
// CHECK-NEXT:    call void @red_cleanup(ptr %[[RED]])
// CHECK-NEXT:    br label %.fini
// CHECK:       reduce.finalize.cncl:
// CHECK-NEXT:    br label %[[CLEANUP]]
// CHECK:       reduce.finalize.cont:
// CHECK-NEXT:    %[[RED2:.*]] = load ptr, ptr %{{.*}}, align 8
// CHECK-NEXT:    call void @red_cleanup(ptr %[[RED2]])

llvm.func @sections(%r : !llvm.ptr) {
  omp.parallel {
    omp.cancel cancellation_construct_type(parallel)
    omp.sections reduction(byref @red %r -> %pr : !llvm.ptr) {
      omp.section {
      ^bb0(%a: !llvm.ptr):
        llvm.call @body() : () -> ()
        omp.terminator
      }
      omp.terminator
    }
    omp.terminator
  }
  llvm.return
}
// CHECK-LABEL: define internal void @sections..omp_par
// CHECK:       omp_section_loop.exit:
// CHECK-NEXT:    call void @__kmpc_for_static_fini(
// CHECK-NEXT:    %[[TID:.*]] = call i32 @__kmpc_global_thread_num(ptr @1)
// CHECK-NEXT:    %[[RES:.*]] = call i32 @__kmpc_cancel_barrier(ptr @2, i32 %[[TID]])
// CHECK-NEXT:    %[[CMP:.*]] = icmp eq i32 %[[RES]], 0
// CHECK-NEXT:    br i1 %[[CMP]], label %omp_section_loop.after, label %omp_section_loop.exit.cncl
// CHECK:       omp_section_loop.exit.cncl:
// CHECK-NEXT:    br label %[[CLEANUP:.fini.*]]
// CHECK:       [[CLEANUP]]:
// CHECK-SAME:    ; preds = %reduce.finalize.cncl, %omp_section_loop.exit.cncl
// CHECK-NEXT:    %[[RED:.*]] = load ptr, ptr %{{.*}}, align 8
// CHECK-NEXT:    call void @red_cleanup(ptr %[[RED]])
// CHECK-NEXT:    br label %.fini

// A loop without a reduction or private copy to clean up keeps its direct
// branch to the region's finalization.
llvm.func @wsloop_no_cleanup(%lb : i32, %ub : i32, %step : i32, %r : !llvm.ptr) {
  omp.parallel {
    omp.cancel cancellation_construct_type(parallel)
    omp.wsloop reduction(@add_i32 %r -> %pr : !llvm.ptr) {
      omp.loop_nest (%iv) : i32 = (%lb) to (%ub) step (%step) {
        llvm.call @body() : () -> ()
        omp.yield
      }
    }
    omp.terminator
  }
  llvm.return
}
// CHECK-LABEL: define internal void @wsloop_no_cleanup..omp_par
// CHECK:       omp_loop.exit.cncl:
// CHECK-NEXT:    br label %.fini{{$}}
// CHECK:       reduce.finalize.cncl:
// CHECK-NEXT:    br label %.fini{{$}}
