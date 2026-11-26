// RUN: %clang_cc1 -verify -fopenmp -fopenmp-version=51 -fopenmp-targets=x86_64-pc-linux-gnu -triple x86_64-unknown-unknown -emit-llvm %s -o - | FileCheck %s --check-prefixes=CHECK,CHECK64
// RUN: %clang_cc1 -verify -fopenmp -fopenmp-version=52 -fopenmp-targets=x86_64-pc-linux-gnu -triple x86_64-unknown-unknown -emit-llvm %s -o - | FileCheck %s --check-prefixes=CHECK,CHECK64
// RUN: %clang_cc1 -verify -fopenmp -fopenmp-version=51 -fopenmp-targets=i386-pc-linux-gnu -triple i386-unknown-unknown -emit-llvm %s -o - | FileCheck %s --check-prefixes=CHECK,CHECK32
// expected-no-diagnostics

// The buffer of records of a clause with an iterator modifier has the number
// of iterations times the size of the records of an iteration. Where that
// product, or a count of iterations of a type wider than 64 bits, does not
// fit in 64 bits (or in a size_t), the buffer is not allocated, and where
// malloc returns null for a size that is not 0, the program stops (a trap)
// before the loops write past the buffer. A plain product wrapped around, or
// was poison: 'iterator(i = 0:n, j = 0:n)' with n = 1L << 32 allocated 0 bytes
// and wrote 2^64 records.

int x;
int *rows[8];
int mat[8][8];

void two_counts(long long n, long long m) {
#pragma omp target map(iterator(long long i = 0:n, long long j = 0:m), tofrom: mat[i][j:1])
  x = 1;
}
// CHECK-LABEL: define {{.*}}void @two_counts(
// CHECK: [[N:%.+]] = select i1 %{{.+}}, i64 0, i64 %{{.+}}
// CHECK: [[M:%.+]] = select i1 %{{.+}}, i64 0, i64 %{{.+}}
// CHECK: [[ITERS:%.+]] = call { i64, i1 } @llvm.umul.with.overflow.i64(i64 [[N]], i64 [[M]])
// CHECK: [[COUNT:%.+]] = extractvalue { i64, i1 } [[ITERS]], 0
// CHECK: [[OV1:%.+]] = extractvalue { i64, i1 } [[ITERS]], 1
// CHECK64: [[MUL:%.+]] = call { i64, i1 } @llvm.umul.with.overflow.i64(i64 [[COUNT]], i64 24)
// CHECK32: [[MUL:%.+]] = call { i64, i1 } @llvm.umul.with.overflow.i64(i64 [[COUNT]], i64 16)
// CHECK: [[BYTES:%.+]] = extractvalue { i64, i1 } [[MUL]], 0
// CHECK: [[OV2:%.+]] = extractvalue { i64, i1 } [[MUL]], 1
// CHECK: [[OV:%.+]] = or i1 [[OV1]], [[OV2]]
// A size_t of 32 bits
// CHECK32: [[BIG:%.+]] = icmp ugt i64 [[BYTES]], 4294967295
// CHECK32: [[OVS:%.+]] = or i1 [[OV]], [[BIG]]
// CHECK32: [[SEL:%.+]] = select i1 [[OVS]], i64 0, i64 [[BYTES]]
// CHECK32: [[SIZE:%.+]] = trunc i64 [[SEL]] to i32
// CHECK32: [[BUF:%.+]] = call ptr @malloc(i32 [[SIZE]])
// CHECK32: icmp ne i32 [[SIZE]], 0
// CHECK64: [[SIZE:%.+]] = select i1 [[OV]], i64 0, i64 [[BYTES]]
// CHECK64: [[BUF:%.+]] = call ptr @malloc(i64 [[SIZE]])
// CHECK64: icmp ne i64 [[SIZE]], 0
// CHECK: br i1 %{{.+}}, label %[[FAIL:omp.iterator.map.alloc.fail]], label %[[CONT:omp.iterator.map.alloc.cont]]
// CHECK: [[FAIL]]:
// CHECK-NEXT: call void @llvm.trap()
// CHECK-NEXT: unreachable
// CHECK: [[CONT]]:
// CHECK-NEXT: store i64 0, ptr %.omp.iterator.map.counter
// CHECK: iter.body:
// CHECK: call i32 @__tgt_target_kernel(

// A count of 128 bits that does not fit in 64
#ifdef __SIZEOF_INT128__
void wide_count(__int128 n) {
#pragma omp target map(iterator(__int128 i = 0:n), tofrom: rows[i][:1])
  x = 1;
}
#endif
// CHECK64-LABEL: define {{.*}}void @wide_count(
// CHECK64: [[N:%.+]] = select i1 %{{.+}}, i128 0, i128 %{{.+}}
// CHECK64: [[WIDE:%.+]] = icmp ugt i128 [[N]], 18446744073709551615
// CHECK64: [[N64:%.+]] = trunc i128 [[N]] to i64
// CHECK64: [[MUL:%.+]] = call { i64, i1 } @llvm.umul.with.overflow.i64(i64 [[N64]], i64 48)
// CHECK64: [[OV:%.+]] = extractvalue { i64, i1 } [[MUL]], 1
// CHECK64: or i1 [[WIDE]], [[OV]]
// CHECK64: call ptr @malloc(
// CHECK64: call void @llvm.trap()

// A constant count is folded; only the result of malloc is checked
void constant_count(void) {
#pragma omp target map(iterator(i = 0:4), tofrom: rows[i][:1])
  x = 1;
}
// CHECK-LABEL: define {{.*}}void @constant_count(
// CHECK-NOT: umul.with.overflow
// CHECK64: [[BUF:%.+]] = call ptr @malloc(i64 192)
// CHECK32: [[BUF:%.+]] = call ptr @malloc(i32 128)
// CHECK: [[NULL:%.+]] = icmp eq ptr [[BUF]], null
// CHECK-NEXT: br i1 [[NULL]], label %omp.iterator.map.alloc.fail, label %omp.iterator.map.alloc.cont
// CHECK: call void @llvm.trap()
// CHECK: call i32 @__tgt_target_kernel(
