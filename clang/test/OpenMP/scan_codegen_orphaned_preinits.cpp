// RUN: %clang_cc1 -verify -fopenmp -x c++ -triple x86_64-unknown-unknown -emit-llvm %s -o - | FileCheck %s
// RUN: %clang_cc1 -verify -fopenmp-simd -x c++ -triple x86_64-unknown-unknown -emit-llvm %s -o - | FileCheck %s --check-prefix=SIMD
// expected-no-diagnostics

// A worksharing loop with an inscan reduction that is not combined with the
// parallel construct (in a parallel region, orphaned in a function, or a 'for
// simd'), whose trip count is not a constant: the loop's pre-initializations
// (the captured bound) are emitted for the scan buffers, for each of the two
// loops, and for the finals. The second loop left them in the function's map
// of local declarations, so the finals emitted a variable that was already
// there (an assertion: "Decl already exists in LocalDeclMap!"); without
// assertions the finals stored the bound into a new variable and read the
// second loop's. The finals must read the variable that they store.

long in[100], out[100];

// CHECK-LABEL: define {{.*}}@_Z15for_in_parallell(
// CHECK: call void {{.*}}@__kmpc_fork_call(
// CHECK-LABEL: define internal void @_Z15for_in_parallell.omp_outlined(
// CHECK: call void @__kmpc_for_static_init_8(
// CHECK: call void @__kmpc_for_static_init_8(
// CHECK: call void @__kmpc_for_static_fini(
// CHECK-NOT: call void @__kmpc_for_static_fini(
// CHECK: store i64 %{{.+}}, ptr [[CAP:%\.capture_expr\.[0-9]*]], align 8
// CHECK-NEXT: load i64, ptr [[CAP]], align 8
// CHECK: omp.scan.finals.copy
// SIMD-LABEL: define {{.*}}@_Z15for_in_parallell(
// SIMD-NOT: __kmpc
long for_in_parallel(long n) {
  long x = 42;
#pragma omp parallel
#pragma omp for reduction(inscan, + : x)
  for (long i = 0; i < n; ++i) {
    x += in[i];
#pragma omp scan inclusive(x)
    out[i] = x;
  }
  return x;
}

// The same loop orphaned in a function; its reduction variable is shared in
// the parallel region that calls it.
long shared_x;

// CHECK-LABEL: define {{.*}}@_Z12orphaned_forl(
// CHECK: call void @__kmpc_for_static_init_8(
// CHECK: call void @__kmpc_for_static_init_8(
// CHECK: call void @__kmpc_for_static_fini(
// CHECK-NOT: call void @__kmpc_for_static_fini(
// CHECK: store i64 %{{.+}}, ptr [[CAP2:%\.capture_expr\.[0-9]*]], align 8
// CHECK-NEXT: load i64, ptr [[CAP2]], align 8
// CHECK: omp.scan.finals.copy
// SIMD-LABEL: define {{.*}}@_Z12orphaned_forl(
// SIMD-NOT: __kmpc
void orphaned_for(long n) {
#pragma omp for reduction(inscan, + : shared_x)
  for (long i = 0; i < n; ++i) {
    shared_x += in[i];
#pragma omp scan inclusive(shared_x)
    out[i] = shared_x;
  }
}

// The same with 'for simd', which is emitted the same way.
// CHECK-LABEL: define {{.*}}@_Z17orphaned_for_simdl(
// CHECK: call void @__kmpc_for_static_init_8(
// CHECK: call void @__kmpc_for_static_init_8(
// CHECK: call void @__kmpc_for_static_fini(
// CHECK-NOT: call void @__kmpc_for_static_fini(
// CHECK: store i64 %{{.+}}, ptr [[CAP3:%\.capture_expr\.[0-9]*]], align 8
// CHECK-NEXT: load i64, ptr [[CAP3]], align 8
// CHECK: omp.scan.finals.copy
// SIMD-LABEL: define {{.*}}@_Z17orphaned_for_simdl(
// SIMD-NOT: __kmpc
void orphaned_for_simd(long n) {
#pragma omp for simd reduction(inscan, + : shared_x)
  for (long i = 0; i < n; ++i) {
    shared_x += in[i];
#pragma omp scan inclusive(shared_x)
    out[i] = shared_x;
  }
}
