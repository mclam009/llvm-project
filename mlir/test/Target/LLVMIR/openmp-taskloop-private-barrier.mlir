// RUN: mlir-translate -mlir-to-llvmir %s | FileCheck %s

// A taskloop needs no barrier after its firstprivate copies, even with
// private_barrier (which Flang sets for a variable that is both firstprivate
// and lastprivate): the encountering thread makes the copies before it creates
// the tasks, and the task duplication function copies them into each task, once
// for each task. The other threads of the team need not encounter the taskloop:
// a barrier in either place hung an orphaned taskloop called from a single
// construct.

omp.private {type = firstprivate} @fpriv : i32 copy {
^bb0(%arg0: !llvm.ptr, %arg1: !llvm.ptr):
  %0 = llvm.load %arg0 : !llvm.ptr -> i32
  llvm.store %0, %arg1 : i32, !llvm.ptr
  omp.yield(%arg1 : !llvm.ptr)
}

llvm.func @body(i32)

llvm.func @taskloop_first_last(%x : !llvm.ptr) {
  %lb = llvm.mlir.constant(1 : i32) : i32
  %ub = llvm.mlir.constant(100 : i32) : i32
  %step = llvm.mlir.constant(1 : i32) : i32
  omp.taskloop.context private(@fpriv %x -> %px : !llvm.ptr) private_barrier {
    omp.taskloop.wrapper {
      omp.loop_nest (%iv) : i32 = (%lb) to (%ub) inclusive step (%step) {
        %v = llvm.load %px : !llvm.ptr -> i32
        llvm.call @body(%v) : (i32) -> ()
        omp.yield
      }
    }
    omp.terminator
  } {omp.combined}
  llvm.return
}

// CHECK-LABEL: define void @taskloop_first_last(
// CHECK:         [[V:%.*]] = load i32, ptr %{{[0-9]+}}
// CHECK-NEXT:    store i32 [[V]], ptr
// CHECK-NEXT:    br label %omp.taskloop.wrapper.start
// CHECK-NOT:     barrier
// CHECK:         call void @__kmpc_taskloop(
// CHECK-NOT:     barrier
// CHECK:         ret void

// CHECK-LABEL: define internal void @omp_taskloop_dup(
// CHECK:       omp.private.copy:
// CHECK-NEXT:    [[V:%.*]] = load i32, ptr
// CHECK-NEXT:    store i32 [[V]], ptr
// CHECK-NEXT:    ret void
