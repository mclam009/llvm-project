// RUN: mlir-translate --mlir-to-llvmir %s | FileCheck %s

// In a parallel region with a cancel construct, the implicit barriers of
// worksharing loops (static, static chunked and dynamic schedules) and of
// sections are cancellation points of the region: a thread that waits in one
// when another thread cancels the region leaves the region through its
// finalization (.fini) instead of running the code after the construct. The
// loop's and the sections' own finalization entries, which the cancellation
// constructs of their bodies need, do not hide the region from the barrier. A
// cancelled loop or sections construct still reaches its barrier, which resets
// the construct's request and returns 0. A nowait loop has no barrier, and a
// region without a cancel construct keeps a plain barrier.

llvm.func @body()

llvm.func @cancel_parallel_wsloop(%lb : i32, %ub : i32, %step : i32) {
  omp.parallel {
    omp.cancel cancellation_construct_type(parallel)
    omp.wsloop {
      omp.loop_nest (%iv) : i32 = (%lb) to (%ub) step (%step) {
        llvm.call @body() : () -> ()
        omp.yield
      }
    }
    llvm.call @body() : () -> ()
    omp.terminator
  }
  llvm.return
}
// CHECK-LABEL: define internal void @cancel_parallel_wsloop..omp_par
// CHECK:       .fini:
// CHECK-NEXT:    %[[FINI_TID:.*]] = call i32 @__kmpc_global_thread_num(ptr @1)
// CHECK-NEXT:    %{{.*}} = call i32 @__kmpc_cancel_barrier(ptr @2, i32 %[[FINI_TID]])
// CHECK-NEXT:    br label %omp.par.exit.exitStub
// CHECK:       omp_loop.exit:
// CHECK-NEXT:    call void @__kmpc_for_static_fini(
// CHECK-NEXT:    %[[TID:.*]] = call i32 @__kmpc_global_thread_num(ptr @1)
// CHECK-NEXT:    %[[RES:.*]] = call i32 @__kmpc_cancel_barrier(ptr @2, i32 %[[TID]])
// CHECK-NEXT:    %[[CMP:.*]] = icmp eq i32 %[[RES]], 0
// CHECK-NEXT:    br i1 %[[CMP]], label %omp_loop.after, label %omp_loop.exit.cncl
// CHECK:       omp_loop.exit.cncl:
// CHECK-NEXT:    br label %.fini
// CHECK:       omp_loop.after:
// CHECK-SAME:    ; preds = %omp_loop.exit{{$}}
// CHECK-NEXT:    br label %[[CONT:.*]]
// CHECK:       [[CONT]]:
// CHECK-NEXT:    call void @body()

llvm.func @cancel_parallel_wsloop_chunked(%lb : i32, %ub : i32, %step : i32, %chunk : i32) {
  omp.parallel {
    omp.cancel cancellation_construct_type(parallel)
    omp.wsloop schedule(static = %chunk : i32) {
      omp.loop_nest (%iv) : i32 = (%lb) to (%ub) step (%step) {
        llvm.call @body() : () -> ()
        omp.yield
      }
    }
    llvm.call @body() : () -> ()
    omp.terminator
  }
  llvm.return
}
// CHECK-LABEL: define internal void @cancel_parallel_wsloop_chunked..omp_par
// CHECK:       omp_dispatch.exit:
// CHECK-NEXT:    call void @__kmpc_for_static_fini(
// CHECK-NEXT:    %[[TID:.*]] = call i32 @__kmpc_global_thread_num(ptr @1)
// CHECK-NEXT:    %[[RES:.*]] = call i32 @__kmpc_cancel_barrier(ptr @2, i32 %[[TID]])
// CHECK-NEXT:    %[[CMP:.*]] = icmp eq i32 %[[RES]], 0
// CHECK-NEXT:    br i1 %[[CMP]], label %omp_dispatch.after, label %omp_dispatch.exit.cncl
// CHECK:       omp_dispatch.exit.cncl:
// CHECK-NEXT:    br label %.fini
// CHECK:       omp_dispatch.after:
// CHECK-SAME:    ; preds = %omp_dispatch.exit{{$}}
// CHECK-NEXT:    br label %omp_loop.after

llvm.func @cancel_parallel_wsloop_dynamic(%lb : i32, %ub : i32, %step : i32) {
  omp.parallel {
    omp.cancel cancellation_construct_type(parallel)
    omp.wsloop schedule(dynamic) {
      omp.loop_nest (%iv) : i32 = (%lb) to (%ub) step (%step) {
        llvm.call @body() : () -> ()
        omp.yield
      }
    }
    llvm.call @body() : () -> ()
    omp.terminator
  }
  llvm.return
}
// CHECK-LABEL: define internal void @cancel_parallel_wsloop_dynamic..omp_par
// CHECK:         call void @__kmpc_dispatch_init_4u(
// CHECK:       omp_loop.exit:
// CHECK-NEXT:    %[[TID:.*]] = call i32 @__kmpc_global_thread_num(ptr @1)
// CHECK-NEXT:    %[[RES:.*]] = call i32 @__kmpc_cancel_barrier(ptr @2, i32 %[[TID]])
// CHECK-NEXT:    %[[CMP:.*]] = icmp eq i32 %[[RES]], 0
// CHECK-NEXT:    br i1 %[[CMP]], label %omp_loop.after, label %omp_loop.exit.cncl
// CHECK:       omp_loop.exit.cncl:
// CHECK-NEXT:    br label %.fini
// CHECK:       omp_loop.after:
// CHECK-SAME:    ; preds = %omp_loop.exit{{$}}

// A thread that cancels the loop goes to the loop's exit, and so to the
// barrier.
llvm.func @cancel_loop_wsloop(%lb : i32, %ub : i32, %step : i32, %cond : i1) {
  omp.parallel {
    omp.cancel cancellation_construct_type(parallel) if(%cond)
    omp.wsloop {
      omp.loop_nest (%iv) : i32 = (%lb) to (%ub) step (%step) {
        omp.cancel cancellation_construct_type(loop) if(%cond)
        omp.yield
      }
    }
    llvm.call @body() : () -> ()
    omp.terminator
  }
  llvm.return
}
// CHECK-LABEL: define internal void @cancel_loop_wsloop..omp_par
// CHECK:       omp_loop.exit:
// CHECK-SAME:    ; preds = %[[LOOP_FINI:.fini[0-9]+]], %omp_loop.cond
// CHECK-NEXT:    call void @__kmpc_for_static_fini(
// CHECK-NEXT:    %[[TID:.*]] = call i32 @__kmpc_global_thread_num(ptr @1)
// CHECK-NEXT:    %[[RES:.*]] = call i32 @__kmpc_cancel_barrier(ptr @2, i32 %[[TID]])
// CHECK-NEXT:    %[[CMP:.*]] = icmp eq i32 %[[RES]], 0
// CHECK-NEXT:    br i1 %[[CMP]], label %omp_loop.after, label %omp_loop.exit.cncl
// CHECK:       omp_loop.exit.cncl:
// CHECK-NEXT:    br label %.fini
// CHECK:         call i32 @__kmpc_cancellationpoint(ptr @1, i32 %{{.*}}, i32 2)
// CHECK:       [[LOOP_FINI]]:
// CHECK-NEXT:    br label %omp_loop.exit
// CHECK:         call i32 @__kmpc_cancel(ptr @1, i32 %{{.*}}, i32 2)

llvm.func @cancel_parallel_wsloop_nowait(%lb : i32, %ub : i32, %step : i32) {
  omp.parallel {
    omp.cancel cancellation_construct_type(parallel)
    omp.wsloop nowait {
      omp.loop_nest (%iv) : i32 = (%lb) to (%ub) step (%step) {
        llvm.call @body() : () -> ()
        omp.yield
      }
    }
    llvm.call @body() : () -> ()
    omp.terminator
  }
  llvm.return
}
// CHECK-LABEL: define internal void @cancel_parallel_wsloop_nowait..omp_par
// CHECK:       omp_loop.exit:
// CHECK-NEXT:    call void @__kmpc_for_static_fini(
// CHECK-NEXT:    br label %omp_loop.after

llvm.func @parallel_wsloop(%lb : i32, %ub : i32, %step : i32) {
  omp.parallel {
    omp.wsloop {
      omp.loop_nest (%iv) : i32 = (%lb) to (%ub) step (%step) {
        llvm.call @body() : () -> ()
        omp.yield
      }
    }
    llvm.call @body() : () -> ()
    omp.terminator
  }
  llvm.return
}
// CHECK-LABEL: define internal void @parallel_wsloop..omp_par
// CHECK-NOT:     __kmpc_cancel
// CHECK:       omp_loop.exit:
// CHECK-NEXT:    call void @__kmpc_for_static_fini(
// CHECK-NEXT:    %[[TID:.*]] = call i32 @__kmpc_global_thread_num(ptr @1)
// CHECK-NEXT:    call void @__kmpc_barrier(ptr @2, i32 %[[TID]])
// CHECK-NEXT:    br label %omp_loop.after
// CHECK-NOT:     __kmpc_cancel
// CHECK:         ret void

llvm.func @cancel_parallel_sections() {
  omp.parallel {
    omp.cancel cancellation_construct_type(parallel)
    omp.sections {
      omp.section {
        llvm.call @body() : () -> ()
        omp.terminator
      }
      omp.section {
        llvm.call @body() : () -> ()
        omp.terminator
      }
      omp.terminator
    }
    llvm.call @body() : () -> ()
    omp.terminator
  }
  llvm.return
}
// CHECK-LABEL: define internal void @cancel_parallel_sections..omp_par
// CHECK:       omp_section_loop.exit:
// CHECK-NEXT:    call void @__kmpc_for_static_fini(
// CHECK-NEXT:    %[[TID:.*]] = call i32 @__kmpc_global_thread_num(ptr @1)
// CHECK-NEXT:    %[[RES:.*]] = call i32 @__kmpc_cancel_barrier(ptr @2, i32 %[[TID]])
// CHECK-NEXT:    %[[CMP:.*]] = icmp eq i32 %[[RES]], 0
// CHECK-NEXT:    br i1 %[[CMP]], label %omp_section_loop.after, label %omp_section_loop.exit.cncl
// CHECK:       omp_section_loop.exit.cncl:
// CHECK-NEXT:    br label %.fini
// CHECK:       omp_section_loop.after:
// CHECK-SAME:    ; preds = %omp_section_loop.exit{{$}}
// CHECK-NEXT:    call void @body()

// A thread that cancels the sections goes to their loop's exit, and so to the
// barrier.
llvm.func @cancel_sections(%cond : i1) {
  omp.parallel {
    omp.cancel cancellation_construct_type(parallel) if(%cond)
    omp.sections {
      omp.section {
        omp.cancel cancellation_construct_type(sections) if(%cond)
        omp.terminator
      }
      omp.section {
        llvm.call @body() : () -> ()
        omp.terminator
      }
      omp.terminator
    }
    llvm.call @body() : () -> ()
    omp.terminator
  }
  llvm.return
}
// CHECK-LABEL: define internal void @cancel_sections..omp_par
// CHECK:       omp_section_loop.exit:
// CHECK-SAME:    ; preds = %[[CNCL1:.*]], %[[CNCL2:.*]], %omp_section_loop.cond
// CHECK-NEXT:    call void @__kmpc_for_static_fini(
// CHECK-NEXT:    %[[TID:.*]] = call i32 @__kmpc_global_thread_num(ptr @1)
// CHECK-NEXT:    %[[RES:.*]] = call i32 @__kmpc_cancel_barrier(ptr @2, i32 %[[TID]])
// CHECK-NEXT:    %[[CMP:.*]] = icmp eq i32 %[[RES]], 0
// CHECK-NEXT:    br i1 %[[CMP]], label %omp_section_loop.after, label %omp_section_loop.exit.cncl
// CHECK:       omp_section_loop.exit.cncl:
// CHECK-NEXT:    br label %.fini
// CHECK:         call i32 @__kmpc_cancellationpoint(ptr @1, i32 %{{.*}}, i32 3)
// CHECK:       [[CNCL1]]:
// CHECK-NEXT:    br label %omp_section_loop.exit
// CHECK:         call i32 @__kmpc_cancel(ptr @1, i32 %{{.*}}, i32 3)
// CHECK:       [[CNCL2]]:
// CHECK-NEXT:    br label %omp_section_loop.exit
