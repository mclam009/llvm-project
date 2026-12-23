// A list item with an iterator modifier in a declare mapper (OpenMP 5.2) stands for one list item per iteration, as
// on a construct. The iterations depend on the element that the mapper maps (r.n), so a function of their own, which
// the mapper function calls for every element, maps them: it takes the element as its begin argument, runs the loops
// over the iterators and pushes the components of each iteration. The iterators are variables of the declare mapper
// and of that function: at file scope they were variables with linkage, which nothing set (in C an undefined symbol).
//
// RUN: %clang_cc1 -verify -fopenmp -fopenmp-version=52 -fopenmp-targets=x86_64-unknown-linux-gnu -triple x86_64-unknown-linux-gnu -emit-llvm -femit-all-decls -disable-llvm-passes %s -o - | FileCheck %s
// RUN: %clang_cc1 -verify -fopenmp -fopenmp-version=60 -fopenmp-targets=x86_64-unknown-linux-gnu -triple x86_64-unknown-linux-gnu -emit-llvm -femit-all-decls -disable-llvm-passes %s -o - | FileCheck %s
// RUN: %clang_cc1 -fopenmp -fopenmp-version=52 -fopenmp-targets=x86_64-unknown-linux-gnu -triple x86_64-unknown-linux-gnu -emit-pch -femit-all-decls -disable-llvm-passes -o %t %s
// RUN: %clang_cc1 -fopenmp -fopenmp-version=52 -fopenmp-targets=x86_64-unknown-linux-gnu -triple x86_64-unknown-linux-gnu -femit-all-decls -disable-llvm-passes -include-pch %t -verify %s -emit-llvm -o - | FileCheck %s
// RUN: %clang_cc1 -verify -fopenmp-simd -fopenmp-version=52 -fopenmp-targets=x86_64-unknown-linux-gnu -triple x86_64-unknown-linux-gnu -emit-llvm -femit-all-decls -disable-llvm-passes %s -o - | FileCheck --check-prefix SIMD-ONLY %s
// RUN: %clang_cc1 -fopenmp -fopenmp-version=52 -triple x86_64-unknown-linux-gnu -ast-dump %s | FileCheck --check-prefix AST %s
// RUN: %clang_cc1 -fopenmp -fopenmp-version=52 -fopenmp-targets=nvptx64-nvidia-cuda -triple x86_64-unknown-linux-gnu -emit-llvm -femit-all-decls -disable-llvm-passes %s -o - | FileCheck %s
// RUN: %clang_cc1 -fopenmp -fopenmp-version=52 -fopenmp-targets=nvptx64-nvidia-cuda -triple x86_64-unknown-linux-gnu -emit-llvm-bc -femit-all-decls -disable-llvm-passes %s -o %t-host.bc
// RUN: %clang_cc1 -verify -fopenmp -fopenmp-version=52 -fopenmp-is-target-device -fopenmp-host-ir-file-path %t-host.bc -triple nvptx64-nvidia-cuda -aux-triple x86_64-unknown-linux-gnu -emit-llvm -femit-all-decls -disable-llvm-passes %s -o - | FileCheck --check-prefix DEVICE %s
// expected-no-diagnostics

// SIMD-ONLY-NOT: {{__kmpc|__tgt}}

// On a GPU too the iterators are variables of the functions.
// DEVICE-NOT: global i32
// DEVICE: define internal void @"_omp_mapper$_ZTS1R$default"(
// DEVICE: call void [[DROWS:@_omp_mapper_iterations[0-9]*]](
// DEVICE: define internal void [[DROWS]](
// DEVICE: %i = alloca i32
// DEVICE: define {{.*}}void @__omp_offloading_{{.*}}_grid_l{{[0-9]+}}(

#ifndef HEADER
#define HEADER

struct R {
  int n;
  int *row[4];
};

#pragma omp declare mapper(struct R r) map(to : r) map(iterator(i = 0 : r.n), tofrom : r.row[i][0 : 1])

// AST: OMPDeclareMapperDecl {{.*}} <line:[[@LINE-2]]:28>
// AST: OMPMapClause
// AST: OMPMapClause
// AST: VarDecl {{.*}} used r 'struct R'
// AST-NEXT: VarDecl {{.*}} implicit used i 'int'{{$}}
// AST-NEXT: VarDecl {{.*}} implicit used 'int'{{$}}

// No global for an iterator.
// CHECK-NOT: global i32

void enter(struct R *p) {
#pragma omp target enter data map(to : p[0])
}

// The mapper function: r, then the iterations of r.row[i][0:1] with the TO and FROM bits of their clause.
// CHECK-LABEL: define internal void @.omp_mapper._ZTS1R.default(
// CHECK: [[EL:%.+]] = phi ptr
// CHECK: call void @__tgt_push_mapper_component(ptr [[H:%.+]], ptr [[EL]], ptr [[EL]], i64 40, i64 %{{.+}}, ptr null)
// CHECK: add nuw i64 3, %{{.+}}
// CHECK: call void [[ROWS:@.omp_mapper_iterations[.0-9]*]](ptr [[H]], ptr [[EL]], ptr [[EL]], i64 40, i64 %{{.+}}, ptr null)
// CHECK: ret void

// The iterations of element r, i = 0:r.n: for each the combined entry of r, the member r.row[i] and its element
// r.row[i][0] (PTR_AND_OBJ), whose MEMBER_OF fields count from the components pushed before the iteration.
// CHECK: define internal void [[ROWS]](ptr noundef %{{.+}}, ptr noundef %{{.+}}, ptr noundef %{{.+}}, i64 noundef %{{.+}}, i64 noundef %{{.+}}, ptr noundef %{{.+}})
// CHECK: [[I:%i]] = alloca i32
// CHECK: [[CNT:%counter.addr]] = alloca i32
// CHECK: [[HANDLE:%.+]] = load ptr, ptr %{{.+}}
// CHECK: [[TYPE:%.+]] = load i64, ptr %{{.+}}
// CHECK: [[TF:%.+]] = and i64 [[TYPE]], 3
// CHECK: [[KEEP:%.+]] = or i64 [[TF]], -4
// CHECK: [[INHERITED:%.+]] = and i64 [[TYPE]], -281474976710656
// CHECK: [[R:%.+]] = load ptr, ptr %{{.+}}
// CHECK: [[RN:%.+]] = getelementptr inbounds nuw %struct.R, ptr [[R]], i32 0, i32 0
// CHECK: [[N:%.+]] = load i32, ptr [[RN]]
// CHECK: [[SUB:%.+]] = sub nsw i32 [[N]], 0
// CHECK: [[NEG:%.+]] = icmp slt i32 [[SUB]], 0
// CHECK: [[COUNT:%.+]] = select i1 [[NEG]], i32 0, i32 [[SUB]]
// CHECK: store i32 0, ptr [[CNT]]
// CHECK: iter.cont:
// CHECK: icmp slt i32 %{{.+}}, [[COUNT]]
// CHECK: iter.body:
// CHECK: store i32 %{{.+}}, ptr [[I]]
// CHECK: [[ROWI:%.+]] = getelementptr inbounds [4 x ptr], ptr %{{.+}}, i64 0, i64 %{{.+}}
// CHECK: [[NUM:%.+]] = call i64 @__tgt_mapper_num_components(ptr [[HANDLE]])
// CHECK: [[COMBINED:%.+]] = or i64 0, [[INHERITED]]
// CHECK: [[COMBINEDTYPE:%.+]] = and i64 [[COMBINED]], [[KEEP]]
// CHECK: call void @__tgt_push_mapper_component(ptr [[HANDLE]], ptr [[R]], ptr [[ROWI]], i64 %{{.+}}, i64 [[COMBINEDTYPE]], ptr null)
// CHECK: [[PARENT:%.+]] = urem i64 [[NUM]], 65535
// CHECK: [[FIELD:%.+]] = add nuw i64 [[PARENT]], 1
// CHECK: [[MEMBEROF:%.+]] = shl i64 [[FIELD]], 48
// CHECK: [[MEMBER:%.+]] = or i64 3, [[MEMBEROF]]
// CHECK: [[MEMBERTYPE:%.+]] = and i64 [[MEMBER]], [[KEEP]]
// CHECK: call void @__tgt_push_mapper_component(ptr [[HANDLE]], ptr [[R]], ptr [[ROWI]], i64 8, i64 [[MEMBERTYPE]], ptr null)
// CHECK: [[PTEE:%.+]] = or i64 19, %{{.+}}
// CHECK: [[PTEETYPE:%.+]] = and i64 [[PTEE]], [[KEEP]]
// CHECK: call void @__tgt_push_mapper_component(ptr [[HANDLE]], ptr [[ROWI]], ptr %{{.+}}, i64 4, i64 [[PTEETYPE]], ptr null)
// CHECK: iter.exit:
// CHECK-NEXT: ret void

struct G {
  int n, m;
  int *cell[2][3];
};

// Two iterators: the loops are nested, and the map type of the clause, from, is that of the components.
#pragma omp declare mapper(grid : struct G g) map(iterator(i = 0 : g.n, j = 0 : g.m), from : g.cell[i][j][0 : 1])

void grid(struct G *g) {
#pragma omp target map(mapper(grid), tofrom : g[0])
  ;
}

// CHECK-LABEL: define internal void @.omp_mapper._ZTS1G.grid(
// CHECK: [[GEL:%.+]] = phi ptr
// CHECK: add nuw i64 2, %{{.+}}
// CHECK: call void [[CELLS:@.omp_mapper_iterations[.0-9]*]](ptr %{{.+}}, ptr [[GEL]], ptr [[GEL]], i64 56, i64 %{{.+}}, ptr null)
// CHECK: ret void

// CHECK: define internal void [[CELLS]](
// CHECK: [[GI:%i]] = alloca i32
// CHECK: [[GCNTI:%counter.addr]] = alloca i32
// CHECK: [[GJ:%j]] = alloca i32
// CHECK: [[GCNTJ:%counter.addr.+]] = alloca i32
// CHECK: getelementptr inbounds nuw %struct.G, ptr [[GV:%.+]], i32 0, i32 0
// CHECK: getelementptr inbounds nuw %struct.G, ptr [[GV]], i32 0, i32 1
// CHECK: store i32 0, ptr [[GCNTI]]
// CHECK: store i32 0, ptr [[GCNTJ]]
// CHECK: store i32 %{{.+}}, ptr [[GJ]]
// CHECK: call i64 @__tgt_mapper_num_components(
// CHECK: or i64 18, %{{.+}}
// CHECK: call void @__tgt_push_mapper_component(
// CHECK: iter.exit{{.*}}:
// CHECK: iter.exit{{.*}}:
// CHECK-NEXT: ret void

// A declare mapper in a function: its iterator was a local variable already.
void local(void) {
  struct L {
    int n;
    int *v[2];
  } l;
#pragma omp declare mapper(struct L x) map(iterator(k = 0 : x.n), to : x.v[k][0 : 2])
#pragma omp target enter data map(to : l)
}

// CHECK-LABEL: define internal void @.omp_mapper._ZTSZ5localE1L.default(
// CHECK: add nuw i64 1, %{{.+}}
// CHECK: call void [[VS:@.omp_mapper_iterations[.0-9]*]](
// CHECK: define internal void [[VS]](
// CHECK: %k = alloca i32
// CHECK: or i64 17, %{{.+}}
// CHECK: call void @__tgt_push_mapper_component(ptr %{{.+}}, ptr %{{.+}}, ptr %{{.+}}, i64 8, i64 %{{.+}}, ptr null)

#endif // HEADER
