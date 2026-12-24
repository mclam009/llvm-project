// A list item with an iterator modifier in a declare mapper at namespace scope, at class scope and in a function
// template (see declare_mapper_iterator_codegen.c): the iterators are variables of the declare mapper, and the
// function that maps the iterations of an element has its own. At class scope the iterator was a member without an
// access specifier.
//
// RUN: %clang_cc1 -verify -fopenmp -fopenmp-version=52 -fopenmp-targets=x86_64-unknown-linux-gnu -x c++ -std=c++17 -triple x86_64-unknown-linux-gnu -emit-llvm -femit-all-decls -disable-llvm-passes %s -o - | FileCheck %s
// RUN: %clang_cc1 -fopenmp -fopenmp-version=52 -fopenmp-targets=x86_64-unknown-linux-gnu -x c++ -std=c++17 -triple x86_64-unknown-linux-gnu -emit-pch -femit-all-decls -disable-llvm-passes -o %t %s
// RUN: %clang_cc1 -fopenmp -fopenmp-version=52 -fopenmp-targets=x86_64-unknown-linux-gnu -x c++ -std=c++17 -triple x86_64-unknown-linux-gnu -femit-all-decls -disable-llvm-passes -include-pch %t -verify %s -emit-llvm -o - | FileCheck %s
// RUN: %clang_cc1 -fopenmp -fopenmp-version=52 -fopenmp-targets=nvptx64-nvidia-cuda -x c++ -std=c++17 -triple x86_64-unknown-linux-gnu -emit-llvm-bc -disable-llvm-passes %s -o %t-host.bc
// RUN: %clang_cc1 -verify -fopenmp -fopenmp-version=52 -fopenmp-is-target-device -fopenmp-host-ir-file-path %t-host.bc -x c++ -std=c++17 -triple nvptx64-nvidia-cuda -aux-triple x86_64-unknown-linux-gnu -emit-llvm -disable-llvm-passes %s -o - | FileCheck --check-prefix DEVICE --implicit-check-not=omp_mapper %s
// expected-no-diagnostics

// The device compilation does not emit the mappers, also the one at class scope.
// DEVICE: target triple = "nvptx64-nvidia-cuda"

#ifndef HEADER
#define HEADER

namespace ns {
struct R {
  int n;
  int *row[4];
};
#pragma omp declare mapper(R r) map(r) map(iterator(i = 0 : r.n), tofrom : r.row[i][0 : 1])
} // namespace ns

struct C {
  int n;
  int *v[4];
#pragma omp declare mapper(C c) map(c) map(iterator(i = 0 : c.n), to : c.v[i][0 : 1])
};

void use(ns::R &r, C &c) {
#pragma omp target enter data map(to : r, c)
}

// A declare mapper in a function template: the instantiation substitutes the
// iterator modifier before the list items, which refer to its iterators (it
// crashed: "declaration not instantiated in this scope").
struct TT {
  int n;
  int *v[4];
};

template <int M> void tmpl(TT &t) {
#pragma omp declare mapper(TT x) map(x) map(iterator(i = 0 : M), from : x.v[i][0 : 1])
#pragma omp target enter data map(to : t)
}

void use_tmpl(TT &t) { tmpl<3>(t); }

// No global for an iterator, and no static data member.
// CHECK-NOT: global i32

// CHECK-LABEL: define internal void @.omp_mapper._ZTSN2ns1RE.default(
// CHECK: add nuw i64 3, %{{.+}}
// CHECK: call void [[R:@.omp_mapper_iterations[.0-9]*]](ptr %{{.+}}, ptr [[REL:%.+]], ptr [[REL]], i64 40, i64 %{{.+}}, ptr null)
// CHECK: define internal void [[R]](
// CHECK: %i = alloca i32
// CHECK: getelementptr inbounds nuw %"struct.ns::R", ptr %{{.+}}, i32 0, i32 0
// CHECK: call i64 @__tgt_mapper_num_components(
// CHECK: or i64 19, %{{.+}}

// CHECK-LABEL: define internal void @.omp_mapper._ZTS1C.default(
// CHECK: add nuw i64 1, %{{.+}}
// CHECK: call void [[C:@.omp_mapper_iterations[.0-9]*]](ptr %{{.+}}, ptr [[CEL:%.+]], ptr [[CEL]], i64 40, i64 %{{.+}}, ptr null)
// CHECK: define internal void [[C]](
// CHECK: %i = alloca i32
// CHECK: getelementptr inbounds nuw %struct.C, ptr %{{.+}}, i32 0, i32 0
// CHECK: or i64 17, %{{.+}}

// CHECK-LABEL: define internal void @.omp_mapper._ZTS2TT.default(
// CHECK: call void [[T:@.omp_mapper_iterations[.0-9]*]](ptr %{{.+}}, ptr [[TEL:%.+]], ptr [[TEL]], i64 40,
// CHECK-SAME: i64 %{{.+}}, ptr null)
// CHECK: define internal void [[T]](
// CHECK: %i = alloca i32
// CHECK: icmp slt i32 %{{.+}}, 3
// CHECK: or i64 18, %{{.+}}

#endif // HEADER
