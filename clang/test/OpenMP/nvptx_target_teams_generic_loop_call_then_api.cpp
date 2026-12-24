// RUN: %clang_cc1 -verify -fopenmp -x c++ -triple x86_64-unknown-unknown -fopenmp-targets=nvptx64-nvidia-cuda -emit-llvm-bc %s -o %t-host.bc
// RUN: %clang_cc1 -verify -fopenmp -x c++ -triple nvptx64-unknown-unknown -fopenmp-targets=nvptx64-nvidia-cuda -emit-llvm %s -fopenmp-is-target-device -fopenmp-host-ir-file-path %t-host.bc -o - | FileCheck %s
// expected-no-diagnostics

// A 'target teams loop' whose body calls a function that is not an OpenMP
// routine cannot be a 'parallel for' (the function may contain OpenMP
// constructs) and is emitted as a plain 'distribute'. A call to an OpenMP
// routine after that call, or after a nested 'loop bind(parallel)', must not
// make it a 'parallel for' again.

extern "C" int omp_get_thread_num(void);
void bar();

void call_then_api(int n, int *c) {
#pragma omp target teams loop map(tofrom : c[0 : n])
  for (int i = 0; i < n; ++i) {
    bar();
    c[i] = omp_get_thread_num();
  }
}
// CHECK-LABEL: define {{[^@]+}}@{{.*}}__Z13call_then_apiiPi_l{{[0-9]+}}_omp_outlined(
// CHECK: call void @__kmpc_distribute_static_init_4(ptr @{{.+}}, i32 %{{.+}}, i32 92,
// CHECK-NOT: call void @__kmpc_parallel_60(
// CHECK: call void @__kmpc_distribute_static_fini(

void api_then_call(int n, int *c) {
#pragma omp target teams loop map(tofrom : c[0 : n])
  for (int i = 0; i < n; ++i) {
    c[i] = omp_get_thread_num();
    bar();
  }
}
// CHECK-LABEL: define {{[^@]+}}@{{.*}}__Z13api_then_calliPi_l{{[0-9]+}}_omp_outlined(
// CHECK: call void @__kmpc_distribute_static_init_4(ptr @{{.+}}, i32 %{{.+}}, i32 92,
// CHECK-NOT: call void @__kmpc_parallel_60(
// CHECK: call void @__kmpc_distribute_static_fini(

void bind_parallel_then_api(int n, int *c) {
#pragma omp target teams loop map(tofrom : c[0 : n])
  for (int i = 0; i < n; ++i) {
#pragma omp parallel
#pragma omp loop bind(parallel)
    for (int j = 0; j < 4; ++j)
      c[i] += j;
    c[i] += omp_get_thread_num();
  }
}
// The nested 'parallel' forks its own region; a 'distribute parallel for'
// would use the combined schedule (91) instead.
// CHECK-LABEL: define {{[^@]+}}@{{.*}}__Z22bind_parallel_then_apiiPi_l{{[0-9]+}}_omp_outlined(
// CHECK: call void @__kmpc_distribute_static_init_4(ptr @{{.+}}, i32 %{{.+}}, i32 92,
// CHECK: call void @__kmpc_distribute_static_fini(

// Calls to OpenMP routines alone keep the 'parallel for'.
void api_only(int n, int *c) {
#pragma omp target teams loop map(tofrom : c[0 : n])
  for (int i = 0; i < n; ++i)
    c[i] = omp_get_thread_num();
}
// CHECK-LABEL: define {{[^@]+}}@{{.*}}__Z8api_onlyiPi_l{{[0-9]+}}_omp_outlined(
// CHECK: call void @__kmpc_parallel_60(
