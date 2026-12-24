// RUN: %clang_cc1 -fopenmp-enable-irbuilder -verify -fopenmp -x c++ -triple x86_64-unknown-unknown -emit-llvm %s -o - | FileCheck %s
// expected-no-diagnostics

// With the OpenMPIRBuilder, a thread that leaves a cancelled parallel region,
// or a cancelled sections construct, from a cancellation point runs the
// destructors of the locals whose scopes it leaves, as Clang's own lowering
// does. The cancellation points all branched to one finalization block,
// created at the first of them, and none ran a destructor.

struct C {
  C();
  ~C();
};
void body(int);

// The cancel construct and the barrier leave the scope of C.
void cancel_parallel(int n) {
#pragma omp parallel
  {
    C c;
#pragma omp cancel parallel if (n > 1)
#pragma omp barrier
    body(1);
  }
}

// The region's finalization block is created at a cancellation point outside
// any scope with a cleanup, which keeps its plain branch; a later one, at the
// implicit barrier of a loop, leaves the scope of C.
void loop_barrier(int n) {
#pragma omp parallel
  {
    if (n > 1) {
#pragma omp cancel parallel
    }
    C c;
#pragma omp for
    for (int i = 0; i < n; ++i)
      body(i);
  }
}

// A barrier in a taskgroup: the thread destroys d, ends the taskgroup, then
// destroys c.
void taskgroup_barrier(int n) {
#pragma omp parallel
  {
    C c;
    if (n > 1) {
#pragma omp cancel parallel
    }
#pragma omp taskgroup
    {
      C d;
#pragma omp barrier
      body(2);
    }
  }
}

// The function and the region both branch through cleanups: the region has a
// cleanup destination slot and an unreachable block of its own, which the
// outlining moves with it. With those of the function, the outlining failed.
void own_slot(int n) {
  for (int i = 0; i < n; ++i) {
    C c;
    if (i == 1)
      break;
    body(i);
  }
#pragma omp parallel
  {
    for (int i = 0; i < n; ++i) {
      C c;
      if (i == 1)
        break;
      body(i);
    }
    C d;
#pragma omp cancel parallel if (n > 1)
    body(n);
  }
}

// A cancel sections construct in a section: the thread destroys s and goes to
// the end of the sections loop.
void cancel_section(int n) {
#pragma omp parallel
#pragma omp sections
  {
#pragma omp section
    {
      C s;
#pragma omp cancel sections if (n > 1)
      body(3);
    }
#pragma omp section
    body(4);
  }
}

// Each cancellation block stores the exit's destination and goes to the
// destructor of c; from there the exit goes on to the region's finalization
// (.fini), and the end of the body to the code after it.

// CHECK-LABEL: define internal void @_Z15cancel_paralleli..omp_par(
// CHECK:         %c = alloca %struct.C
// CHECK:         %cleanup.dest.slot = alloca i32
// CHECK:         call void @_ZN1CC1Ev(ptr {{.*}} %c)
// CHECK:         call i32 @__kmpc_cancellationpoint(
// CHECK-NEXT:    icmp eq i32
// CHECK-NEXT:    br i1 %{{.*}}, label %{{.*}}, label %[[CNCL1:.*]]
// CHECK:       [[CNCL1]]:
// CHECK-NEXT:    store i32 [[EXIT:[0-9]+]], ptr %cleanup.dest.slot
// CHECK-NEXT:    br label %[[CLEANUP:.*]]
// CHECK:       [[CLEANUP]]:
// CHECK-NEXT:    call void @_ZN1CD1Ev(ptr {{.*}} %c)
// CHECK-NEXT:    %cleanup.dest = load i32, ptr %cleanup.dest.slot
// CHECK-NEXT:    switch i32 %cleanup.dest, label %unreachable [
// CHECK-NEXT:      i32 0, label %[[CONT:.*]]
// CHECK-NEXT:      i32 [[EXIT]], label %[[EXITBB:omp.cancel.exit.*]]
// CHECK-NEXT:    ]
// CHECK:       [[EXITBB]]:
// CHECK-NEXT:    br label %.fini
// CHECK:       .fini:
// CHECK-NEXT:    br label %omp.par.exit.exitStub
// CHECK:       [[CONT]]:
// CHECK-NEXT:    br label %omp.par.region.parallel.after
// CHECK:       unreachable:
// CHECK-NEXT:    unreachable
// CHECK:         call i32 @__kmpc_cancel_barrier(
// CHECK-NEXT:    icmp eq i32
// CHECK-NEXT:    br i1 %{{.*}}, label %{{.*}}, label %[[CNCL2:.*]]
// CHECK:       [[CNCL2]]:
// CHECK-NEXT:    store i32 [[EXIT]], ptr %cleanup.dest.slot
// CHECK-NEXT:    br label %[[CLEANUP]]
// CHECK:         call i32 @__kmpc_cancel(
// CHECK-NEXT:    icmp eq i32
// CHECK-NEXT:    br i1 %{{.*}}, label %{{.*}}, label %[[CNCL3:.*]]
// CHECK:       [[CNCL3]]:
// CHECK-NEXT:    store i32 [[EXIT]], ptr %cleanup.dest.slot
// CHECK-NEXT:    br label %[[CLEANUP]]

// The cancel construct, before c, branches straight to .fini, which it
// created; the loop's barrier leaves through the destructor of c.

// CHECK-LABEL: define internal void @_Z12loop_barrieri..omp_par(
// CHECK:         call void @_ZN1CC1Ev(ptr {{.*}} %c)
// CHECK:         call void @__kmpc_for_static_fini(
// CHECK:         call i32 @__kmpc_cancel_barrier(
// CHECK-NEXT:    icmp eq i32
// CHECK-NEXT:    br i1 %{{.*}}, label %{{.*}}, label %[[LCNCL:.*]]
// CHECK:       [[LCNCL]]:
// CHECK-NEXT:    store i32 [[LEXIT:[0-9]+]], ptr %cleanup.dest.slot
// CHECK-NEXT:    br label %[[LCLEANUP:.*]]
// CHECK:       [[LCLEANUP]]:
// CHECK-NEXT:    call void @_ZN1CD1Ev(ptr {{.*}} %c)
// CHECK-NEXT:    %cleanup.dest = load i32, ptr %cleanup.dest.slot
// CHECK-NEXT:    switch i32 %cleanup.dest, label %unreachable [
// CHECK-NEXT:      i32 0, label %{{.*}}
// CHECK-NEXT:      i32 [[LEXIT]], label %[[LEXITBB:omp.cancel.exit.*]]
// CHECK-NEXT:    ]
// CHECK:       [[LEXITBB]]:
// CHECK-NEXT:    br label %.fini
// CHECK:       .fini:
// CHECK-NEXT:    br label %omp.par.exit.exitStub
// CHECK:         call i32 @__kmpc_cancel(
// CHECK-NEXT:    icmp eq i32
// CHECK-NEXT:    br i1 %{{.*}}, label %{{.*}}, label %[[LCNCL2:.*]]
// CHECK:       [[LCNCL2]]:
// CHECK-NEXT:    br label %.fini

// The barrier in the taskgroup leaves through the destructor of d, the end of
// the taskgroup and the destructor of c, in that order; the cancel construct
// through the destructor of c.

// CHECK-LABEL: define internal void @_Z17taskgroup_barrieri..omp_par(
// CHECK:         call void @_ZN1CC1Ev(ptr {{.*}} %c)
// CHECK:         call void @__kmpc_taskgroup(ptr @{{[0-9]+}}, i32 [[TID:%.*]])
// CHECK-NEXT:    call void @_ZN1CC1Ev(ptr {{.*}} %d)
// CHECK:         call i32 @__kmpc_cancel_barrier(
// CHECK-NEXT:    icmp eq i32
// CHECK-NEXT:    br i1 %{{.*}}, label %{{.*}}, label %[[TCNCL:.*]]
// CHECK:       [[TCNCL]]:
// CHECK-NEXT:    store i32 [[TEXIT:[0-9]+]], ptr %cleanup.dest.slot
// CHECK-NEXT:    br label %[[DCLEANUP:.*]]
// CHECK:       [[DCLEANUP]]:
// CHECK-NEXT:    call void @_ZN1CD1Ev(ptr {{.*}} %d)
// CHECK-NEXT:    %cleanup.dest = load i32, ptr %cleanup.dest.slot
// CHECK-NEXT:    switch i32 %cleanup.dest, label %unreachable [
// CHECK-NEXT:      i32 0, label %{{.*}}
// CHECK-NEXT:      i32 [[TEXIT]], label %[[TEXITBB:omp.cancel.exit.*]]
// CHECK-NEXT:    ]
// CHECK:       [[TEXITBB]]:
// CHECK-NEXT:    br label %[[TGFINI:.*]]
// CHECK:       [[TGFINI]]:
// CHECK-NEXT:    call void @__kmpc_end_taskgroup(ptr @{{[0-9]+}}, i32 [[TID]])
// CHECK-NEXT:    store i32 [[REXIT:[0-9]+]], ptr %cleanup.dest.slot
// CHECK-NEXT:    br label %[[CCLEANUP:.*]]
// CHECK:       [[CCLEANUP]]:
// CHECK-NEXT:    call void @_ZN1CD1Ev(ptr {{.*}} %c)
// CHECK-NEXT:    %[[DEST:.*]] = load i32, ptr %cleanup.dest.slot
// CHECK-NEXT:    switch i32 %[[DEST]], label %unreachable [
// CHECK-NEXT:      i32 0, label %{{.*}}
// CHECK-NEXT:      i32 [[REXIT]], label %[[REXITBB:omp.cancel.exit.*]]
// CHECK-NEXT:    ]
// CHECK:       [[REXITBB]]:
// CHECK-NEXT:    br label %[[RFINI:.fini.*]]
// CHECK:       [[RFINI]]:
// CHECK-NEXT:    br label %omp.par.exit.exitStub
// CHECK:       taskgroup.exit:
// CHECK-NEXT:    call void @__kmpc_end_taskgroup(ptr @{{[0-9]+}}, i32 [[TID]])
// CHECK-NEXT:    store i32 0, ptr %cleanup.dest.slot
// CHECK-NEXT:    br label %[[CCLEANUP]]
// CHECK:         call i32 @__kmpc_cancel(
// CHECK-NEXT:    icmp eq i32
// CHECK-NEXT:    br i1 %{{.*}}, label %{{.*}}, label %[[TCNCL2:.*]]
// CHECK:       [[TCNCL2]]:
// CHECK-NEXT:    store i32 [[REXIT]], ptr %cleanup.dest.slot
// CHECK-NEXT:    br label %[[CCLEANUP]]

// The function and the outlined region have a cleanup destination slot and an
// unreachable block each; the region gets only n from the function.

// CHECK-LABEL: define dso_local void @_Z8own_sloti(
// CHECK:         %cleanup.dest.slot = alloca i32
// CHECK:         switch i32 %cleanup.dest, label %[[FUNREACHABLE:.*]] [
// CHECK:         store ptr %n.addr, ptr %gep_n.addr
// CHECK-NEXT:    call void (ptr, i32, ptr, ...) @__kmpc_fork_call(ptr @{{[0-9]+}}, i32 1, ptr @_Z8own_sloti..omp_par, ptr %structArg)
// CHECK:       [[FUNREACHABLE]]:
// CHECK-NEXT:    unreachable
// CHECK-NEXT:  }
// CHECK-LABEL: define internal void @_Z8own_sloti..omp_par(ptr noalias %tid.addr, ptr noalias %zero.addr, ptr %0)
// CHECK:         %[[SLOT:cleanup.dest.slot.*]] = alloca i32
// CHECK:         store i32 [[OEXIT:[0-9]+]], ptr %[[SLOT]]
// CHECK-NEXT:    br label %[[OCLEANUP:.*]]
// CHECK:       [[OCLEANUP]]:
// CHECK-NEXT:    call void @_ZN1CD1Ev(ptr {{.*}} %d)
// CHECK-NEXT:    %[[ODEST:.*]] = load i32, ptr %[[SLOT]]
// CHECK-NEXT:    switch i32 %[[ODEST]], label %[[RUNREACHABLE:.*]] [
// CHECK-NEXT:      i32 0, label %{{.*}}
// CHECK-NEXT:      i32 [[OEXIT]], label %omp.cancel.exit
// CHECK-NEXT:    ]
// CHECK:       [[RUNREACHABLE]]:
// CHECK-NEXT:    unreachable
// CHECK:         switch i32 %{{.*}}, label %[[RUNREACHABLE]] [

// The cancel sections construct leaves through the destructor of s to the end
// of the sections loop.

// CHECK-LABEL: define internal void @_Z14cancel_sectioni..omp_par(
// CHECK:       omp_section_loop.exit:
// CHECK-NEXT:    call void @__kmpc_for_static_fini(
// CHECK:       omp_section_loop.body.case:
// CHECK-NEXT:    call void @_ZN1CC1Ev(ptr {{.*}} %s)
// CHECK:         call i32 @__kmpc_cancellationpoint(ptr @{{[0-9]+}}, i32 %{{.*}}, i32 3)
// CHECK-NEXT:    icmp eq i32
// CHECK-NEXT:    br i1 %{{.*}}, label %{{.*}}, label %[[SCNCL:.*]]
// CHECK:       [[SCNCL]]:
// CHECK-NEXT:    store i32 [[SEXIT:[0-9]+]], ptr %cleanup.dest.slot
// CHECK-NEXT:    br label %[[SCLEANUP:.*]]
// CHECK:       [[SCLEANUP]]:
// CHECK-NEXT:    call void @_ZN1CD1Ev(ptr {{.*}} %s)
// CHECK-NEXT:    %cleanup.dest = load i32, ptr %cleanup.dest.slot
// CHECK-NEXT:    switch i32 %cleanup.dest, label %unreachable [
// CHECK-NEXT:      i32 0, label %{{.*}}
// CHECK-NEXT:      i32 [[SEXIT]], label %[[SEXITBB:omp.cancel.exit.*]]
// CHECK-NEXT:    ]
// CHECK:       [[SEXITBB]]:
// CHECK-NEXT:    br label %[[SFINI:.fini.*]]
// CHECK:       [[SFINI]]:
// CHECK-NEXT:    br label %omp_section_loop.exit
// CHECK:         call i32 @__kmpc_cancel(ptr @{{[0-9]+}}, i32 %{{.*}}, i32 3)
// CHECK-NEXT:    icmp eq i32
// CHECK-NEXT:    br i1 %{{.*}}, label %{{.*}}, label %[[SCNCL2:.*]]
// CHECK:       [[SCNCL2]]:
// CHECK-NEXT:    store i32 [[SEXIT]], ptr %cleanup.dest.slot
// CHECK-NEXT:    br label %[[SCLEANUP]]
