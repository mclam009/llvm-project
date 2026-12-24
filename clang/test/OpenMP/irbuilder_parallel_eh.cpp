// RUN: %clang_cc1 -fopenmp-enable-irbuilder -verify -fopenmp -x c++ -triple x86_64-unknown-unknown -fexceptions -fcxx-exceptions -emit-llvm %s -o - | FileCheck %s
// RUN: %clang_cc1 -fopenmp-enable-irbuilder -verify -fopenmp -x c++ -triple x86_64-unknown-unknown -ftrapv -O1 -disable-llvm-passes -emit-llvm %s -o - | FileCheck %s --check-prefix=TRAP
// expected-no-diagnostics

// With the OpenMPIRBuilder, a parallel region is generated in the enclosing
// function and outlined afterwards, so it must not share the function's
// exception handling: its landing pads, the slots that they fill and the
// blocks that they and its cleanups go to are its own, and an exception that
// leaves its body terminates the program, as with Clang's own lowering. The
// same holds for the trap blocks of -ftrapv. The outlining failed when the
// function had landing pads or trap blocks of its own.

struct C {
  C();
  ~C();
};
void body(int);

// The function's landing pad and resume block come before the region.
void host_first() {
  {
    C c;
    body(0);
  }
#pragma omp parallel
  {
    C c;
    body(1);
  }
}

// The region's come first.
void region_first() {
  {
#pragma omp parallel
    {
      C c;
      body(1);
    }
  }
  C c;
  body(0);
}

// A local of the function encloses the region: a call in the region does not
// unwind to the function's cleanup.
void enclosing() {
  C c;
  body(0);
#pragma omp parallel
  body(1);
}

int trap(int a, int b) {
  int r = a + b;
#pragma omp parallel
  r = a * b + r;
  return r + a;
}

// CHECK-LABEL: define dso_local void @_Z10host_firstv()
// CHECK:         invoke void @_Z4bodyi(i32 noundef 0)
// CHECK-NEXT:      to label %{{.*}} unwind label %[[HLPAD:.*]]
// CHECK:         call void (ptr, i32, ptr, ...) @__kmpc_fork_call(ptr @{{[0-9]+}}, i32 0, ptr @_Z10host_firstv..omp_par)
// CHECK:       [[HLPAD]]:
// CHECK-NEXT:    landingpad { ptr, i32 }
// CHECK-NEXT:      cleanup
// CHECK:         br label %eh.resume
// CHECK:       eh.resume:
// CHECK:         resume { ptr, i32 }
// CHECK-NEXT:  }
// CHECK-LABEL: define internal void @_Z10host_firstv..omp_par(
// CHECK-SAME:    personality ptr @__gxx_personality_v0
// CHECK:         invoke void @_ZN1CC1Ev(ptr {{.*}} %[[C:.*]])
// CHECK-NEXT:      to label %{{.*}} unwind label %terminate.lpad
// CHECK:       terminate.lpad:
// CHECK-NEXT:    %[[EXN:.*]] = landingpad { ptr, i32 }
// CHECK-NEXT:      catch ptr null
// CHECK-NEXT:    %[[PTR:.*]] = extractvalue { ptr, i32 } %[[EXN]], 0
// CHECK-NEXT:    call void @__clang_call_terminate(ptr %[[PTR]])
// CHECK-NEXT:    unreachable
// CHECK:         invoke void @_Z4bodyi(i32 noundef 1)
// CHECK-NEXT:      to label %{{.*}} unwind label %terminate.lpad
// CHECK-NOT:     resume
// CHECK:         ret void
// CHECK-NEXT:  }

// CHECK-LABEL: define dso_local void @_Z12region_firstv()
// CHECK:         call void (ptr, i32, ptr, ...) @__kmpc_fork_call(ptr @{{[0-9]+}}, i32 0, ptr @_Z12region_firstv..omp_par)
// CHECK:         invoke void @_Z4bodyi(i32 noundef 0)
// CHECK-NEXT:      to label %{{.*}} unwind label %[[RLPAD:.*]]
// CHECK:       [[RLPAD]]:
// CHECK-NEXT:    landingpad { ptr, i32 }
// CHECK-NEXT:      cleanup
// CHECK:       eh.resume:
// CHECK:         resume { ptr, i32 }
// CHECK-NEXT:  }
// CHECK-LABEL: define internal void @_Z12region_firstv..omp_par(
// CHECK:         invoke void @_Z4bodyi(i32 noundef 1)
// CHECK-NEXT:      to label %{{.*}} unwind label %terminate.lpad
// CHECK-NOT:     resume
// CHECK:         ret void
// CHECK-NEXT:  }

// CHECK-LABEL: define dso_local void @_Z9enclosingv()
// CHECK:         invoke void @_Z4bodyi(i32 noundef 0)
// CHECK-NEXT:      to label %{{.*}} unwind label %[[ELPAD:.*]]
// CHECK:         call void (ptr, i32, ptr, ...) @__kmpc_fork_call(ptr @{{[0-9]+}}, i32 0, ptr @_Z9enclosingv..omp_par)
// CHECK-NEXT:    br label %omp.par.exit
// CHECK:       omp.par.exit:
// CHECK-NEXT:    call void @_ZN1CD1Ev(
// CHECK:       [[ELPAD]]:
// CHECK-NEXT:    landingpad { ptr, i32 }
// CHECK-NEXT:      cleanup
// CHECK-LABEL: define internal void @_Z9enclosingv..omp_par(
// CHECK:         invoke void @_Z4bodyi(i32 noundef 1)
// CHECK-NEXT:      to label %{{.*}} unwind label %terminate.lpad
// CHECK:       terminate.lpad:
// CHECK-NEXT:    landingpad { ptr, i32 }
// CHECK-NEXT:      catch ptr null
// CHECK-NOT:     _ZN1CD1Ev
// CHECK:         ret void
// CHECK-NEXT:  }

// The function and the region have trap blocks of their own for the checks of
// the additions.

// TRAP-LABEL: define dso_local noundef i32 @_Z4trapii(
// TRAP:         br i1 %{{.*}}, label %{{.*}}, label %[[FTRAP:.*]], !prof
// TRAP:       [[FTRAP]]:
// TRAP-NEXT:    call void @llvm.ubsantrap(i8 0)
// TRAP:         call void (ptr, i32, ptr, ...) @__kmpc_fork_call(
// TRAP:         br i1 %{{.*}}, label %{{.*}}, label %[[FTRAP]], !prof
// TRAP-LABEL: define internal void @_Z4trapii..omp_par(
// TRAP:         call void @llvm.ubsantrap(i8 12)
// TRAP:         br i1 %{{.*}}, label %{{.*}}, label %[[RTRAP:.*]], !prof
// TRAP:       [[RTRAP]]:
// TRAP-NEXT:    call void @llvm.ubsantrap(i8 0)
// TRAP:         ret void
// TRAP-NEXT:  }
