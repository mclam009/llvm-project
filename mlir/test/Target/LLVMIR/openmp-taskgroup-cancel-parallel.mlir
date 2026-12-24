// RUN: mlir-translate --mlir-to-llvmir %s | FileCheck %s

// In a parallel region with a cancel construct, a barrier in a taskgroup, and
// the implicit barrier of a worksharing loop in a taskgroup, are cancellation
// points of the region. A thread that leaves the region from them ends the
// taskgroup on its way to the region's finalization (.fini), after the cleanup
// of the loop's private copies. A region without a cancel construct keeps a
// plain barrier.

llvm.func @body()
llvm.func @priv_dealloc(!llvm.ptr)

omp.private {type = private} @priv : i32 dealloc {
^bb0(%arg0: !llvm.ptr):
  llvm.call @priv_dealloc(%arg0) : (!llvm.ptr) -> ()
  omp.yield
}

llvm.func @barrier_in_taskgroup() {
  omp.parallel {
    omp.cancel cancellation_construct_type(parallel)
    omp.taskgroup {
      llvm.call @body() : () -> ()
      omp.barrier
      llvm.call @body() : () -> ()
      omp.terminator
    }
    omp.terminator
  }
  llvm.return
}
// CHECK-LABEL: define internal void @barrier_in_taskgroup..omp_par
// CHECK:       .fini:
// CHECK-NEXT:    %[[FINI_TID:.*]] = call i32 @__kmpc_global_thread_num(ptr @1)
// CHECK-NEXT:    %{{.*}} = call i32 @__kmpc_cancel_barrier(ptr @2, i32 %[[FINI_TID]])
// CHECK-NEXT:    br label %omp.par.exit.exitStub
// CHECK:         call void @__kmpc_taskgroup(ptr @1, i32 %[[TID:.*]])
// CHECK:         call void @body()
// CHECK-NEXT:    %[[BTID:.*]] = call i32 @__kmpc_global_thread_num(ptr @1)
// CHECK-NEXT:    %[[RES:.*]] = call i32 @__kmpc_cancel_barrier(ptr @{{.*}}, i32 %[[BTID]])
// CHECK-NEXT:    %[[CMP:.*]] = icmp eq i32 %[[RES]], 0
// CHECK-NEXT:    br i1 %[[CMP]], label %[[CONT:.*]], label %[[CNCL:.*]]
// CHECK:       [[CNCL]]:
// CHECK-NEXT:    br label %[[TGFINI:.fini.*]]
// CHECK:       [[TGFINI]]:
// CHECK-NEXT:    call void @__kmpc_end_taskgroup(ptr @1, i32 %[[TID]])
// CHECK-NEXT:    br label %.fini
// CHECK:       [[CONT]]:
// CHECK-NEXT:    call void @body()
// CHECK:       taskgroup.exit:
// CHECK-NEXT:    call void @__kmpc_end_taskgroup(ptr @1, i32 %[[TID]])

llvm.func @loop_in_taskgroup(%lb : i32, %ub : i32, %step : i32, %x : !llvm.ptr) {
  omp.parallel {
    omp.cancel cancellation_construct_type(parallel)
    omp.taskgroup {
      omp.wsloop private(@priv %x -> %px : !llvm.ptr) {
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
// CHECK-LABEL: define internal void @loop_in_taskgroup..omp_par
// CHECK:         call void @__kmpc_taskgroup(ptr @1, i32 %[[TID:.*]])
// CHECK:       omp_loop.exit:
// CHECK-NEXT:    call void @__kmpc_for_static_fini(
// CHECK-NEXT:    %[[BTID:.*]] = call i32 @__kmpc_global_thread_num(ptr @1)
// CHECK-NEXT:    %[[RES:.*]] = call i32 @__kmpc_cancel_barrier(ptr @2, i32 %[[BTID]])
// CHECK-NEXT:    %[[CMP:.*]] = icmp eq i32 %[[RES]], 0
// CHECK-NEXT:    br i1 %[[CMP]], label %omp_loop.after, label %omp_loop.exit.cncl
// CHECK:       omp_loop.exit.cncl:
// CHECK-NEXT:    br label %[[LOOPFINI:.fini.*]]
// CHECK:       [[LOOPFINI]]:
// CHECK-NEXT:    call void @priv_dealloc(ptr %{{.*}})
// CHECK-NEXT:    br label %[[TGFINI:.fini.*]]
// CHECK:       [[TGFINI]]:
// CHECK-NEXT:    call void @__kmpc_end_taskgroup(ptr @1, i32 %[[TID]])
// CHECK-NEXT:    br label %.fini
// CHECK:       omp_loop.after:
// CHECK:         call void @priv_dealloc(ptr %{{.*}})
// CHECK:       taskgroup.exit:
// CHECK-NEXT:    call void @__kmpc_end_taskgroup(ptr @1, i32 %[[TID]])

llvm.func @no_cancel(%lb : i32, %ub : i32, %step : i32) {
  omp.parallel {
    omp.taskgroup {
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
// CHECK-LABEL: define internal void @no_cancel..omp_par
// CHECK-NOT:     __kmpc_cancel
// CHECK:       omp_loop.exit:
// CHECK-NEXT:    call void @__kmpc_for_static_fini(
// CHECK-NEXT:    %[[TID:.*]] = call i32 @__kmpc_global_thread_num(
// CHECK-NEXT:    call void @__kmpc_barrier(ptr @{{.*}}, i32 %[[TID]])
// CHECK-NOT:     __kmpc_cancel
// CHECK:         call void @__kmpc_end_taskgroup(
// CHECK-NOT:     __kmpc_end_taskgroup
// CHECK:         ret void
