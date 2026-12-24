// An iterator modifier whose iterators do not depend on a template parameter, in a function template: the
// instantiation declares the iterators anew, as it does for one that depends on a template parameter, and generates
// the code of a plain function of the same body. The instantiation kept the expression, whose iterators then had no
// instantiation for the list items that refer to them (an assertion in an assertions build: "declaration not
// instantiated in this scope"), in a map clause of a construct, a depend clause of a task and a declare mapper.
//
// RUN: %clang_cc1 -verify -fopenmp -fopenmp-version=52 -fopenmp-targets=x86_64-unknown-linux-gnu -x c++ -std=c++17 \
// RUN:   -triple x86_64-unknown-linux-gnu -emit-llvm -disable-llvm-passes %s -o - | FileCheck %s
// RUN: %clang_cc1 -fopenmp -fopenmp-version=52 -fopenmp-targets=x86_64-unknown-linux-gnu -x c++ -std=c++17 \
// RUN:   -triple x86_64-unknown-linux-gnu -emit-pch -disable-llvm-passes -o %t %s
// RUN: %clang_cc1 -fopenmp -fopenmp-version=52 -fopenmp-targets=x86_64-unknown-linux-gnu -x c++ -std=c++17 \
// RUN:   -triple x86_64-unknown-linux-gnu -disable-llvm-passes -include-pch %t -verify %s -emit-llvm -o - \
// RUN:   | FileCheck %s
//
// For a GPU, on the host and on the device, which only emits the regions.
// RUN: %clang_cc1 -verify -fopenmp -fopenmp-version=52 -fopenmp-targets=nvptx64-nvidia-cuda -x c++ -std=c++17 \
// RUN:   -triple x86_64-unknown-linux-gnu -emit-llvm -disable-llvm-passes %s -o - | FileCheck %s
// RUN: %clang_cc1 -verify -fopenmp -fopenmp-version=52 -fopenmp-targets=nvptx64-nvidia-cuda -x c++ -std=c++17 \
// RUN:   -triple x86_64-unknown-linux-gnu -emit-llvm-bc -disable-llvm-passes %s -o %t-host.bc
// RUN: %clang_cc1 -verify -fopenmp -fopenmp-version=52 -fopenmp-is-target-device -x c++ -std=c++17 \
// RUN:   -fopenmp-host-ir-file-path %t-host.bc -triple nvptx64-nvidia-cuda -aux-triple x86_64-unknown-linux-gnu \
// RUN:   -emit-llvm -disable-llvm-passes %s -o - | FileCheck %s --check-prefix=DEVICE \
// RUN:   --implicit-check-not=omp_mapper --implicit-check-not=omp_iterator --implicit-check-not=@malloc
// expected-no-diagnostics

#ifndef HEADER
#define HEADER

struct C {
  int n;
  int v[4];
  int *w[4];
};

void plain_map(C *p) {
#pragma omp target map(iterator(it = 0 : 4), tofrom : p->v[it])
  p->v[0] += 1;
}

template <typename T> void tmpl_map(T *p) {
#pragma omp target map(iterator(it = 0 : 4), tofrom : p->v[it])
  p->v[0] += 1;
}

void plain_depend(C *p) {
#pragma omp task depend(iterator(it = 0 : 4), in : p->v[it])
  p->n = 1;
}

template <typename T> void tmpl_depend(T *p) {
#pragma omp task depend(iterator(it = 0 : 4), in : p->v[it])
  p->n = 1;
}

void plain_mapper(C *p) {
#pragma omp declare mapper(C x) map(x) map(iterator(i = 0 : 4), from : x.w[i][0 : 1])
#pragma omp target enter data map(to : p[0 : 1])
}

template <typename T> void tmpl_mapper(T *p) {
#pragma omp declare mapper(C x) map(x) map(iterator(i = 0 : 4), from : x.w[i][0 : 1])
#pragma omp target enter data map(to : p[0 : 1])
}

// A target update and an affinity clause take their iterator modifiers the same way.
template <typename T> void tmpl_update_affinity(T *p) {
#pragma omp target update to(iterator(it = 0 : 4) : p->v[it])
#pragma omp task affinity(iterator(it = 0 : 4) : p->v[it])
  p->n = 1;
}

void use(C *p) {
  plain_map(p);
  tmpl_map(p);
  plain_depend(p);
  tmpl_depend(p);
  plain_mapper(p);
  tmpl_mapper(p);
  tmpl_update_affinity(p);
}

#endif // HEADER

// The plain functions, then the instantiations, which come after use(): in each the loop over the iterations stores
// the iterator, whose value is the subscript of the list item.

// CHECK-LABEL: define dso_local void @_Z9plain_mapP1C(
// CHECK: [[IT:%it]] = alloca i32
// CHECK: [[CNT:%counter.addr]] = alloca i32
// CHECK: icmp slt i32 %{{.+}}, 4
// CHECK: [[C:%.+]] = load i32, ptr [[CNT]]
// CHECK: [[VAL:%.+]] = add nsw i32 0, [[C]]
// CHECK: store i32 [[VAL]], ptr [[IT]]
// CHECK: [[I:%.+]] = load i32, ptr [[IT]]
// CHECK: [[IDX:%.+]] = sext i32 [[I]] to i64
// CHECK: getelementptr inbounds [4 x i32], ptr %{{.+}}, i64 0, i64 [[IDX]]
// CHECK: call i32 @__tgt_target_kernel(

// CHECK-LABEL: define dso_local void @_Z12plain_dependP1C(
// CHECK: [[IT:%it]] = alloca i32
// CHECK: [[CNT:%counter.addr]] = alloca i32
// CHECK: icmp slt i32 %{{.+}}, 4
// CHECK: [[C:%.+]] = load i32, ptr [[CNT]]
// CHECK: [[VAL:%.+]] = add nsw i32 0, [[C]]
// CHECK: store i32 [[VAL]], ptr [[IT]]
// CHECK: [[I:%.+]] = load i32, ptr [[IT]]
// CHECK: [[IDX:%.+]] = sext i32 [[I]] to i64
// CHECK: getelementptr inbounds [4 x i32], ptr %{{.+}}, i64 0, i64 [[IDX]]
// CHECK: call i32 @__kmpc_omp_task_with_deps(ptr @{{.+}}, i32 %{{.+}}, ptr %{{.+}}, i32 4, ptr %{{.+}}, i32 0,

// CHECK-LABEL: define dso_local void @_Z12plain_mapperP1C(
// CHECK: store ptr [[PM:@.omp_mapper._ZTS1C.default]], ptr
// CHECK: call void @__tgt_target_data_begin_mapper(
// CHECK: define internal void [[PM]](
// CHECK: call void [[PI:@.omp_mapper_iterations[.0-9]*]](
// CHECK: define internal void [[PI]](
// CHECK: %i = alloca i32
// CHECK: icmp slt i32 %{{.+}}, 4
// CHECK: or i64 18, %{{.+}}

// CHECK-LABEL: define linkonce_odr void @_Z8tmpl_mapI1CEvPT_(
// CHECK: [[IT:%it]] = alloca i32
// CHECK: [[CNT:%counter.addr]] = alloca i32
// CHECK: icmp slt i32 %{{.+}}, 4
// CHECK: [[C:%.+]] = load i32, ptr [[CNT]]
// CHECK: [[VAL:%.+]] = add nsw i32 0, [[C]]
// CHECK: store i32 [[VAL]], ptr [[IT]]
// CHECK: [[I:%.+]] = load i32, ptr [[IT]]
// CHECK: [[IDX:%.+]] = sext i32 [[I]] to i64
// CHECK: getelementptr inbounds [4 x i32], ptr %{{.+}}, i64 0, i64 [[IDX]]
// CHECK: call i32 @__tgt_target_kernel(

// CHECK-LABEL: define linkonce_odr void @_Z11tmpl_dependI1CEvPT_(
// CHECK: [[IT:%it]] = alloca i32
// CHECK: [[CNT:%counter.addr]] = alloca i32
// CHECK: icmp slt i32 %{{.+}}, 4
// CHECK: [[C:%.+]] = load i32, ptr [[CNT]]
// CHECK: [[VAL:%.+]] = add nsw i32 0, [[C]]
// CHECK: store i32 [[VAL]], ptr [[IT]]
// CHECK: [[I:%.+]] = load i32, ptr [[IT]]
// CHECK: [[IDX:%.+]] = sext i32 [[I]] to i64
// CHECK: getelementptr inbounds [4 x i32], ptr %{{.+}}, i64 0, i64 [[IDX]]
// CHECK: call i32 @__kmpc_omp_task_with_deps(ptr @{{.+}}, i32 %{{.+}}, ptr %{{.+}}, i32 4, ptr %{{.+}}, i32 0,

// CHECK-LABEL: define linkonce_odr void @_Z11tmpl_mapperI1CEvPT_(
// CHECK: store ptr [[TM:@.omp_mapper._ZTS1C.default[.0-9]+]], ptr
// CHECK: call void @__tgt_target_data_begin_mapper(

// CHECK-LABEL: define linkonce_odr void @_Z20tmpl_update_affinityI1CEvPT_(
// CHECK: [[IT:%it]] = alloca i32
// CHECK: [[IT1:%it1]] = alloca i32
// CHECK: store i32 %{{.+}}, ptr [[IT]]
// CHECK: load i32, ptr [[IT]]
// CHECK: call void @__tgt_target_data_update_mapper(
// CHECK: store i32 %{{.+}}, ptr [[IT1]]
// CHECK: load i32, ptr [[IT1]]
// CHECK: call i32 @__kmpc_omp_reg_task_with_affinity(ptr @{{.+}}, i32 %{{.+}}, ptr %{{.+}}, i32 4,

// CHECK: define internal void [[TM]](
// CHECK: call void [[TI:@.omp_mapper_iterations[.0-9]*]](
// CHECK: define internal void [[TI]](
// CHECK: %i = alloca i32
// CHECK: icmp slt i32 %{{.+}}, 4
// CHECK: or i64 18, %{{.+}}

// DEVICE: define {{.*}}void @__omp_offloading_{{.*}}__Z9plain_mapP1C_l{{[0-9]+}}(
// DEVICE: define {{.*}}void @__omp_offloading_{{.*}}__Z8tmpl_mapI1CEvPT__l{{[0-9]+}}(
