// RUN: %clang_cc1 -fopenmp-enable-irbuilder -verify -fopenmp -fblocks -x c++ -triple x86_64-unknown-unknown -emit-llvm %s -o - | FileCheck %s
// expected-no-diagnostics

// Clang generates the function of a target or task region, or of a block
// literal, while it generates the body of the OpenMPIRBuilder parallel region
// around it. The region does not enclose the code of that function: a barrier
// there is no cancellation point of the region and must not branch to the
// region's finalization, which is in another function. The outlining of the
// region failed, or with a C++ local in the region its destructor was called
// from the wrong function.

struct C {
  C();
  ~C();
};
void body(int);

// A barrier in a target region (the host version) in a parallel region with a
// cancel construct.
void target_barrier(int n) {
#pragma omp parallel
  {
    C a;
#pragma omp cancel parallel if (n > 1)
#pragma omp target
    {
#pragma omp barrier
      body(1);
    }
  }
}

// The same without a local in the region.
void target_barrier_nolocal(int n) {
#pragma omp parallel
  {
#pragma omp cancel parallel if (n > 1)
#pragma omp target
    {
#pragma omp barrier
      body(1);
    }
  }
}

// A barrier in a taskgroup in a task in such a region (Clang accepts it).
void task_taskgroup_barrier(int n) {
#pragma omp parallel
  {
    C a;
#pragma omp cancel parallel if (n > 1)
#pragma omp task
    {
#pragma omp taskgroup
      {
#pragma omp barrier
        body(2);
      }
    }
  }
}

// An orphaned barrier in a block literal in such a region.
void call(void (^)(void));
void block_barrier(int n) {
#pragma omp parallel
  {
    C a;
#pragma omp cancel parallel if (n > 1)
    call(^{
#pragma omp barrier
      body(3);
    });
  }
}

// The region calls the target function and destroys its local in its own
// cleanup; the target function has a plain barrier and no branch.

// CHECK-LABEL: define internal void @_Z14target_barrieri..omp_par(
// CHECK:       {{^}}cleanup:
// CHECK-NEXT:    call void @_ZN1CD1Ev(
// CHECK:         call void @__omp_offloading_{{.*}}_Z14target_barrieri_l{{[0-9]+}}(ptr null)
// CHECK-NEXT:    store i32 0, ptr %cleanup.dest.slot
// CHECK-NEXT:    br label %cleanup
// CHECK:         ret void

// CHECK-LABEL: define internal void @__omp_offloading_{{.*}}_Z14target_barrieri_l{{[0-9]+}}(
// CHECK-NEXT:  entry:
// CHECK-NOT:     br
// CHECK:         call void @__kmpc_barrier(
// CHECK-NEXT:    call void @_Z4bodyi(i32 noundef 1)
// CHECK-NEXT:    ret void

// CHECK-LABEL: define internal void @_Z22target_barrier_nolocali..omp_par(
// CHECK:         call void @__omp_offloading_{{.*}}_Z22target_barrier_nolocali_l{{[0-9]+}}(ptr null)
// CHECK:         ret void

// CHECK-LABEL: define internal void @__omp_offloading_{{.*}}_Z22target_barrier_nolocali_l{{[0-9]+}}(
// CHECK-NEXT:  entry:
// CHECK-NOT:     br
// CHECK:         call void @__kmpc_barrier(
// CHECK-NEXT:    call void @_Z4bodyi(i32 noundef 1)
// CHECK-NEXT:    ret void

// CHECK-LABEL: define internal void @_Z22task_taskgroup_barrieri..omp_par(
// CHECK:       {{^}}cleanup:
// CHECK-NEXT:    call void @_ZN1CD1Ev(
// CHECK:         call i32 @__kmpc_omp_task(
// CHECK-NEXT:    store i32 0, ptr %cleanup.dest.slot
// CHECK-NEXT:    br label %cleanup
// CHECK:         ret void

// CHECK-LABEL: define internal noundef i32 @.omp_task_entry.(
// CHECK-NOT:     br
// CHECK:         call void @__kmpc_taskgroup(
// CHECK-NOT:     br
// CHECK:         call void @__kmpc_barrier(
// CHECK-NEXT:    call void @_Z4bodyi(i32 noundef 2)
// CHECK-NEXT:    call void @__kmpc_end_taskgroup(
// CHECK-NEXT:    ret i32 0

// CHECK-LABEL: define internal void @_Z13block_barrieri..omp_par(
// CHECK:       {{^}}cleanup:
// CHECK-NEXT:    call void @_ZN1CD1Ev(
// CHECK:         call void @_Z4callU13block_pointerFvvE(ptr noundef @__block_literal_global)
// CHECK:         ret void

// CHECK-LABEL: define internal void @___Z13block_barrieri_block_invoke(
// CHECK-NOT:     br
// CHECK:         call void @__kmpc_barrier(
// CHECK-NEXT:    call void @_Z4bodyi(i32 noundef 3)
// CHECK-NEXT:    ret void
