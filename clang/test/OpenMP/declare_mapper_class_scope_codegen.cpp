// RUN: %clang_cc1 -verify -fopenmp -fopenmp-version=52 -x c++ -std=c++17 \
// RUN:   -fopenmp-targets=nvptx64-nvidia-cuda -triple x86_64-unknown-linux-gnu \
// RUN:   -emit-llvm %s -o - | FileCheck %s --check-prefix=HOST
// RUN: %clang_cc1 -verify -fopenmp -fopenmp-version=52 -x c++ -std=c++17 \
// RUN:   -fopenmp-targets=nvptx64-nvidia-cuda -triple x86_64-unknown-linux-gnu \
// RUN:   -emit-llvm-bc %s -o %t-host.bc
// RUN: %clang_cc1 -verify -fopenmp -fopenmp-version=52 -x c++ -std=c++17 \
// RUN:   -fopenmp-is-target-device -fopenmp-host-ir-file-path %t-host.bc \
// RUN:   -triple nvptx64-nvidia-cuda -aux-triple x86_64-unknown-linux-gnu \
// RUN:   -emit-llvm %s -o - | FileCheck %s --check-prefix=DEVICE \
// RUN:     --implicit-check-not=omp_mapper
// expected-no-diagnostics

// A declare mapper at class scope, the default one and a named one, when
// compiling for an offload target. The device compilation took it for a variable when
// the class was complete, and stopped in an assertions build ("cast<Ty>()
// argument of incompatible type!" in emitTargetGlobalVariable). It is a
// function of the host, as a declare reduction at class scope, so the device
// compilation emits it as it does one at namespace scope: not.

struct C {
  int n;
  int *v;
#pragma omp declare mapper(C c) map(c, c.v[0 : c.n])
#pragma omp declare mapper(id : C c) map(c)
  static void use(C &c) {
#pragma omp target map(tofrom : c)
    c.n = 1;
#pragma omp target enter data map(mapper(id), to : c)
  }
};

void call(C &c) { C::use(c); }

// HOST-LABEL: define {{.*}}void @_ZN1C3useERS_(
// HOST: store ptr @.omp_mapper._ZTS1C.default, ptr
// HOST: call i32 @__tgt_target_kernel(
// HOST: store ptr @.omp_mapper._ZTS1C.id, ptr
// HOST: call void @__tgt_target_data_begin_mapper(
// HOST-DAG: define {{.*}}void @.omp_mapper._ZTS1C.default(
// HOST-DAG: define {{.*}}void @.omp_mapper._ZTS1C.id(

// DEVICE: define {{.*}}void @__omp_offloading_{{.*}}__ZN1C3useERS__l{{[0-9]+}}(
