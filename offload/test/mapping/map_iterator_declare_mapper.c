// A list item with an iterator modifier in a declare mapper (OpenMP 5.2) stands for one list item per iteration, as
// on a construct: the mapper of struct R maps the first element of as many rows as the element that it maps has (its
// n), on target enter data, a target region, target update and target exit data, for an element and for each element
// of an array. The list items of the iterations of the named mapper of struct T have a mapper of their own, that of
// struct V, which maps the data of each vector.
//
// RUN: %libomptarget-compile-generic -fopenmp-version=52
// RUN: env OMP_TARGET_OFFLOAD=MANDATORY %libomptarget-run-generic | %fcheck-generic
// RUN: env OMP_TARGET_OFFLOAD=DISABLED %libomptarget-run-generic | %fcheck-generic
// RUN: %libomptarget-compile-generic -fopenmp-version=60
// RUN: env OMP_TARGET_OFFLOAD=MANDATORY %libomptarget-run-generic | %fcheck-generic

#include <omp.h>
#include <stdio.h>
#include <stdlib.h>

#define N 4

struct R {
  int n;
  int *row[N];
};
#pragma omp declare mapper(struct R r) map(to : r) map(iterator(i = 0 : r.n), tofrom : r.row[i][0 : 1])

struct V {
  int len;
  int *data;
};
#pragma omp declare mapper(struct V v) map(to : v) map(tofrom : v.data[0 : v.len])

struct T {
  int n;
  struct V *vec[N];
};
#pragma omp declare mapper(tab : struct T t) map(to : t) map(iterator(i = 0 : t.n), tofrom : t.vec[i][0 : 1])

static void fill(struct R *r, int n, int base) {
  r->n = n;
  for (int i = 0; i < N; ++i) {
    r->row[i] = (int *)malloc(sizeof(int));
    *r->row[i] = base + 10 * i;
  }
}

int main(void) {
  int dev = omp_get_default_device();

  // Every row is present after target enter data, and its data comes back with target exit data.
  struct R r;
  fill(&r, N, 0);
#pragma omp target enter data map(to : r)
  int present = 0;
  for (int i = 0; i < N; ++i)
    present += omp_target_is_present(r.row[i], dev);
  // CHECK: present 4
  printf("present %d\n", present);
#pragma omp target
  for (int i = 0; i < r.n; ++i)
    *r.row[i] += 1;
#pragma omp target update from(r)
  // CHECK: update 1 11 21 31
  printf("update %d %d %d %d\n", *r.row[0], *r.row[1], *r.row[2], *r.row[3]);
#pragma omp target
  for (int i = 0; i < r.n; ++i)
    *r.row[i] += 1;
#pragma omp target exit data map(from : r)
  // CHECK: exit 2 12 22 32
  printf("exit %d %d %d %d\n", *r.row[0], *r.row[1], *r.row[2], *r.row[3]);

  // The element's n is the number of iterations: two rows in a target region, which change and come back.
  struct R two;
  fill(&two, 2, 1);
#pragma omp target map(tofrom : two)
  for (int i = 0; i < two.n; ++i)
    *two.row[i] *= 3;
  // CHECK: two rows 3 33 21 31
  printf("two rows %d %d %d %d\n", *two.row[0], *two.row[1], *two.row[2], *two.row[3]);

  // An array: the iterations of each element, one row of the first and three of the second.
  struct R rs[2];
  fill(&rs[0], 1, 100);
  fill(&rs[1], 3, 200);
#pragma omp target map(tofrom : rs)
  for (int e = 0; e < 2; ++e)
    for (int i = 0; i < rs[e].n; ++i)
      *rs[e].row[i] += 5;
  // CHECK: array 105 110 120 130 205 215 225 230
  printf("array %d %d %d %d %d %d %d %d\n", *rs[0].row[0], *rs[0].row[1], *rs[0].row[2], *rs[0].row[3],
         *rs[1].row[0], *rs[1].row[1], *rs[1].row[2], *rs[1].row[3]);

  // A mapper in the iterations: that of struct V maps the data of the first three vectors.
  struct T t;
  t.n = 3;
  for (int i = 0; i < N; ++i) {
    t.vec[i] = (struct V *)malloc(sizeof(struct V));
    t.vec[i]->len = 2;
    t.vec[i]->data = (int *)malloc(2 * sizeof(int));
    t.vec[i]->data[0] = i;
    t.vec[i]->data[1] = 10 * i;
  }
#pragma omp target map(mapper(tab), tofrom : t)
  for (int i = 0; i < t.n; ++i)
    for (int j = 0; j < t.vec[i]->len; ++j)
      t.vec[i]->data[j] += 1000;
  // CHECK: vectors 1000 1000 1001 1010 1002 1020 3 30
  printf("vectors %d %d %d %d %d %d %d %d\n", t.vec[0]->data[0], t.vec[0]->data[1], t.vec[1]->data[0],
         t.vec[1]->data[1], t.vec[2]->data[0], t.vec[2]->data[1], t.vec[3]->data[0], t.vec[3]->data[1]);
  return 0;
}
