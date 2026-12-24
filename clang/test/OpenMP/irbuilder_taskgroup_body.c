// RUN: %clang_cc1 -fopenmp-enable-irbuilder -verify -fopenmp -x c -triple x86_64-unknown-unknown -O1 -disable-llvm-passes -emit-llvm %s -o - | FileCheck %s
// RUN: %clang_cc1 -fopenmp-enable-irbuilder -verify -fopenmp -x c -triple x86_64-unknown-unknown -emit-llvm %s -o /dev/null
// expected-no-diagnostics

// With the OpenMPIRBuilder, the body of a taskgroup gets a block of its own,
// which ends in a branch to the end of the taskgroup. Control flow and cleanups
// in the body, such as the lifetime markers of local variables at -O1, a
// worksharing loop and a nested taskgroup, used to be emitted in front of that
// branch, in a block that already had its terminator.

void body(int);

void loop(int n) {
#pragma omp parallel
  {
#pragma omp taskgroup
    {
#pragma omp for
      for (int i = 0; i < n; ++i)
        body(i);
    }
    body(-1);
  }
}

void control_flow(int n) {
#pragma omp parallel
  {
#pragma omp taskgroup
    {
      int local = n * 2;
      if (n > 1)
        body(local);
    }
    body(-1);
  }
}

void nested(int n) {
#pragma omp parallel
  {
#pragma omp taskgroup
    {
#pragma omp taskgroup
      {
        int local = n * 2;
        body(local);
      }
      body(0);
    }
    body(-1);
  }
}

// An orphaned taskgroup gives its body the CapturedStmtInfo that its captured
// variables need for the time of the body only. It used to leave it in place,
// pointing to a dead stack object, which the next taskgroup read when it looked
// up the variables that it captures (AddressSanitizer: stack-use-after-return).
void orphaned(int n) {
  int x = n;
#pragma omp taskgroup
  body(x);
#pragma omp taskgroup
  body(x + 1);
}

// CHECK-LABEL: define internal void @loop..omp_par(
// CHECK:         call void @__kmpc_taskgroup(ptr @{{[0-9]+}}, i32 [[TID:%.*]])
// CHECK-NEXT:    call void @llvm.lifetime.start.p0(ptr [[I:%.*]])
// CHECK:         br label %omp_loop.preheader
// CHECK:       omp_loop.after:
// CHECK-NEXT:    call void @llvm.lifetime.end.p0(ptr [[I]])
// CHECK-NEXT:    br label %[[AFTER:.*]]
// CHECK:       [[AFTER]]:
// CHECK-NEXT:    br label %taskgroup.exit
// CHECK:       taskgroup.exit:
// CHECK-NEXT:    call void @__kmpc_end_taskgroup(ptr @{{[0-9]+}}, i32 [[TID]])
// CHECK-NEXT:    call void @body(i32 noundef -1)

// CHECK-LABEL: define internal void @control_flow..omp_par(
// CHECK:         call void @__kmpc_taskgroup(ptr @{{[0-9]+}}, i32 [[TID:%.*]])
// CHECK-NEXT:    call void @llvm.lifetime.start.p0(ptr [[LOCAL:%.*]])
// CHECK:         br i1 %{{.*}}, label %if.then, label %if.end
// CHECK:       if.end:
// CHECK-NEXT:    call void @llvm.lifetime.end.p0(ptr [[LOCAL]])
// CHECK-NEXT:    br label %[[AFTER:.*]]
// CHECK:       [[AFTER]]:
// CHECK-NEXT:    br label %taskgroup.exit
// CHECK:       taskgroup.exit:
// CHECK-NEXT:    call void @__kmpc_end_taskgroup(ptr @{{[0-9]+}}, i32 [[TID]])
// CHECK-NEXT:    call void @body(i32 noundef -1)
// CHECK:       if.then:
// CHECK:         call void @body(
// CHECK-NEXT:    br label %if.end

// CHECK-LABEL: define internal void @nested..omp_par(
// CHECK:         call void @__kmpc_taskgroup(ptr @{{[0-9]+}}, i32 [[TID:%.*]])
// CHECK:         call void @__kmpc_taskgroup(ptr @{{[0-9]+}}, i32 [[TID2:%.*]])
// CHECK-NEXT:    call void @llvm.lifetime.start.p0(ptr [[LOCAL:%.*]])
// CHECK:         call void @body(
// CHECK-NEXT:    call void @llvm.lifetime.end.p0(ptr [[LOCAL]])
// CHECK-NEXT:    br label %[[AFTER2:.*]]
// CHECK:       [[AFTER2]]:
// CHECK-NEXT:    br label %[[EXIT2:taskgroup.exit[0-9]+]]
// CHECK:       [[EXIT2]]:
// CHECK-NEXT:    call void @__kmpc_end_taskgroup(ptr @{{[0-9]+}}, i32 [[TID2]])
// CHECK-NEXT:    call void @body(i32 noundef 0)
// CHECK-NEXT:    br label %[[AFTER:.*]]
// CHECK:       [[AFTER]]:
// CHECK-NEXT:    br label %taskgroup.exit
// CHECK:       taskgroup.exit:
// CHECK-NEXT:    call void @__kmpc_end_taskgroup(ptr @{{[0-9]+}}, i32 [[TID]])
// CHECK-NEXT:    call void @body(i32 noundef -1)

// CHECK-LABEL: define dso_local void @orphaned(
// CHECK:         call void @__kmpc_taskgroup(ptr @{{[0-9]+}}, i32 [[TID:%.*]])
// CHECK-NEXT:    [[X:%.*]] = load i32, ptr %x
// CHECK-NEXT:    call void @body(i32 noundef [[X]])
// CHECK:       taskgroup.exit:
// CHECK-NEXT:    call void @__kmpc_end_taskgroup(ptr @{{[0-9]+}}, i32 [[TID]])
// CHECK-NEXT:    [[TID2:%.*]] = call i32 @__kmpc_global_thread_num(
// CHECK-NEXT:    call void @__kmpc_taskgroup(ptr @{{[0-9]+}}, i32 [[TID2]])
// CHECK-NEXT:    [[X2:%.*]] = load i32, ptr %x
// CHECK-NEXT:    [[ADD:%.*]] = add nsw i32 [[X2]], 1
// CHECK-NEXT:    call void @body(i32 noundef [[ADD]])
// CHECK:       taskgroup.exit2:
// CHECK-NEXT:    call void @__kmpc_end_taskgroup(ptr @{{[0-9]+}}, i32 [[TID2]])
