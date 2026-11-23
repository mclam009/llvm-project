// Test target codegen - host bc file has to be created first.
// RUN: %clang_cc1 -verify -fopenmp -x c++ -triple x86_64-unknown-unknown -fopenmp-targets=nvptx64-nvidia-cuda -emit-llvm-bc %s -o %t-host.bc
// RUN: %clang_cc1 -verify -fopenmp -x c++ -triple nvptx64-unknown-unknown -fopenmp-targets=nvptx64-nvidia-cuda -emit-llvm %s -fopenmp-is-target-device -fopenmp-host-ir-file-path %t-host.bc -o - | FileCheck %s
// expected-no-diagnostics

// Device code of 'teams loop'.
//
// A standalone 'teams loop' in a target region makes an SPMD kernel, in which
// every thread of a team runs the teams region, so the loop is a distribute
// loop whose chunks a parallel worksharing loop shares among the threads, as
// in a 'target teams loop' that can be a 'parallel for'. Emitted as a plain
// distribute loop, every thread ran its team's whole chunk.
//
// A 'target teams loop' that cannot be a 'parallel for' (it calls a function)
// is a plain distribute loop, with its own bounds and without the fused GPU
// schedule (93) of a combined 'distribute parallel for' with a reduction,
// which ran only the first iteration of every chunk.

void square(int n, int *c) {
#pragma omp target map(tofrom : c[0 : n])
#pragma omp teams loop
  for (int i = 0; i < n; ++i)
    c[i] = c[i] * c[i];
}
// CHECK-LABEL: define {{[^@]+}}@{{.*}}__Z6squareiPi_l{{[0-9]+}}_omp_outlined(
// CHECK: call void @__kmpc_distribute_static_init_4(
// CHECK: call void @__kmpc_parallel_60({{.*}}, ptr @{{.*}}__Z6squareiPi_l{{[0-9]+}}_omp_outlined_omp_outlined,
// CHECK: call void @__kmpc_distribute_static_fini(
// CHECK-LABEL: define {{[^@]+}}@{{.*}}__Z6squareiPi_l{{[0-9]+}}_omp_outlined_omp_outlined(
// CHECK: call void @__kmpc_for_static_init_4(
// CHECK: call void @__kmpc_for_static_fini(

void bar();

int sum_with_call(int n, const int *c) {
  int s = 0;
#pragma omp target teams loop reduction(+ : s) map(to : c[0 : n])
  for (int i = 0; i < n; ++i) {
    bar();
    s += c[i];
  }
  return s;
}
// CHECK-LABEL: define {{[^@]+}}@{{.*}}__Z13sum_with_calliPKi_l{{[0-9]+}}_omp_outlined(
// CHECK-NOT: call void @__kmpc_for_static_init_4(
// CHECK: call void @__kmpc_distribute_static_init_4(ptr @{{.+}}, i32 %{{.+}}, i32 92,
// CHECK-NOT: call void @__kmpc_parallel_60(
// CHECK: call void @__kmpc_distribute_static_fini(

// A standalone 'teams loop' with a reduction is a 'distribute parallel for'
// that may take the fused schedule (93): its inner worksharing loop covers the
// iteration space.
long sum_standalone(int n, const int *c) {
  long s = 0;
#pragma omp target map(tofrom : s) map(to : c[0 : n])
#pragma omp teams loop reduction(+ : s)
  for (int i = 0; i < n; ++i)
    s += c[i];
  return s;
}
// CHECK-LABEL: define {{[^@]+}}@{{.*}}__Z14sum_standaloneiPKi_l{{[0-9]+}}_omp_outlined(
// CHECK-NOT: call void @__kmpc_distribute_static_init_4(
// CHECK: call void @__kmpc_parallel_60({{.*}}, ptr @{{.*}}sum_standalone{{.*}}_omp_outlined_omp_outlined,
// CHECK: call i32 @__kmpc_{{.*}}reduce_nowait
// CHECK-LABEL: define {{[^@]+}}@{{.*}}__Z14sum_standaloneiPKi_l{{[0-9]+}}_omp_outlined_omp_outlined(
// CHECK: call void @__kmpc_for_static_init_4(ptr @{{.+}}, i32 %{{.+}}, i32 93,
// CHECK: call void @__kmpc_for_static_fini(
// CHECK: call i32 @__kmpc_nvptx_parallel_reduce_nowait_v2(

// A standalone 'teams loop' whose body calls a function is still a
// 'distribute parallel for': the call does not make it a plain distribute, as
// it does a 'target teams loop'.
void call_standalone(int n, int *c) {
#pragma omp target map(tofrom : c[0 : n])
#pragma omp teams loop
  for (int i = 0; i < n; ++i) {
    bar();
    c[i] = c[i] * c[i];
  }
}
// CHECK-LABEL: define {{[^@]+}}@{{.*}}__Z15call_standaloneiPi_l{{[0-9]+}}_omp_outlined(
// CHECK: call void @__kmpc_distribute_static_init_4(ptr @{{.+}}, i32 %{{.+}}, i32 91,
// CHECK: call void @__kmpc_parallel_60({{.*}}, ptr @{{.*}}call_standalone{{.*}}_omp_outlined_omp_outlined,
// CHECK: call void @__kmpc_distribute_static_fini(
// CHECK-LABEL: define {{[^@]+}}@{{.*}}__Z15call_standaloneiPi_l{{[0-9]+}}_omp_outlined_omp_outlined(
// CHECK: call void @__kmpc_for_static_init_4(ptr @{{.+}}, i32 %{{.+}}, i32 33,
// CHECK: call void @_Z3barv()
// CHECK: call void @__kmpc_for_static_fini(

// collapse(2): the collapsed iteration space is distributed and each chunk is
// shared.
void collapse_standalone(int *c) {
#pragma omp target map(tofrom : c[0 : 96])
#pragma omp teams loop collapse(2)
  for (int i = 0; i < 8; ++i)
    for (int j = 0; j < 12; ++j)
      c[i * 12 + j] = c[i * 12 + j] * c[i * 12 + j];
}
// CHECK-LABEL: define {{[^@]+}}@{{.*}}__Z19collapse_standalonePi_l{{[0-9]+}}_omp_outlined(
// CHECK: call void @__kmpc_distribute_static_init_4(ptr @{{.+}}, i32 %{{.+}}, i32 91,
// CHECK: call void @__kmpc_parallel_60({{.*}}, ptr @{{.*}}collapse_standalone{{.*}}_omp_outlined_omp_outlined,
// CHECK: call void @__kmpc_distribute_static_fini(
// CHECK-LABEL: define {{[^@]+}}@{{.*}}__Z19collapse_standalonePi_l{{[0-9]+}}_omp_outlined_omp_outlined(
// CHECK: call void @__kmpc_for_static_init_4(ptr @{{.+}}, i32 %{{.+}}, i32 33,
// CHECK: call void @__kmpc_for_static_fini(

// lastprivate of the loop variable: the thread that runs the last iteration of
// the last chunk writes it back.
int lastprivate_standalone(int n, int *c) {
  int i;
#pragma omp target map(tofrom : c[0 : n], i)
#pragma omp teams loop lastprivate(i)
  for (i = 0; i < n; ++i)
    c[i] = c[i] * c[i];
  return i;
}
// CHECK-LABEL: define {{[^@]+}}@{{.*}}__Z22lastprivate_standaloneiPi_l{{[0-9]+}}_omp_outlined(
// CHECK: call void @__kmpc_distribute_static_init_4(ptr @{{.+}}, i32 %{{.+}}, i32 91,
// CHECK: call void @__kmpc_parallel_60({{.*}}, ptr @{{.*}}lastprivate_standalone{{.*}}_omp_outlined_omp_outlined,
// CHECK: call void @__kmpc_distribute_static_fini(
// CHECK-LABEL: define {{[^@]+}}@{{.*}}__Z22lastprivate_standaloneiPi_l{{[0-9]+}}_omp_outlined_omp_outlined(
// CHECK: call void @__kmpc_for_static_init_4(ptr @{{.+}}, i32 %{{.+}}, i32 33, ptr %.omp.is_last,
// CHECK: call void @__kmpc_for_static_fini(
// CHECK: load i32, ptr %.omp.is_last
// CHECK: .omp.lastprivate.then:
