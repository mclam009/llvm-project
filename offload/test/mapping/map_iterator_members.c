// The list items of a map clause with an iterator modifier that are members of
// one structure through one pointer: the list items of an iteration are mapped
// together, as without the modifier, into one block of device memory that the
// pointer is attached to. Clang mapped each list item on its own, with an
// attachment each, and the last attachment won: on a device the region read
// the first member out of the second member's block. The number of
// iterations of an iterator is evaluated once: an end bound with a side
// effect, evaluated again for the loops, gave more iterations than the buffer
// had records for.
//
// RUN: %libomptarget-compile-generic -fopenmp-version=51
// RUN: env OMP_TARGET_OFFLOAD=MANDATORY %libomptarget-run-generic | %fcheck-generic
// RUN: env OMP_TARGET_OFFLOAD=DISABLED %libomptarget-run-generic | %fcheck-generic
// RUN: %libomptarget-compile-generic -fopenmp-version=52
// RUN: env OMP_TARGET_OFFLOAD=MANDATORY %libomptarget-run-generic | %fcheck-generic
// RUN: %libomptarget-compile-generic -fopenmp-version=60
// RUN: env OMP_TARGET_OFFLOAD=MANDATORY %libomptarget-run-generic | %fcheck-generic

#include <stdio.h>
#include <stdlib.h>

#define M 2

struct S {
  int n;
  int v[4];
};

static struct S s[M] = {{10, {3, 0, 0, 0}}, {20, {3, 0, 0, 0}}};
static struct S *ps[M] = {&s[0], &s[1]};

// M the first time, one more every time after it.
static int calls;
static int count(void) { return M + calls++; }

int main(void) {
  // A target region.
#pragma omp target map(iterator(it = 0 : M), tofrom : ps[it]->n,              \
                           ps[it]->v[0 : 4]) map(to : ps)
  for (int k = 0; k < M; ++k) {
    ps[k]->n += ps[k]->v[0];
    ps[k]->v[3] = ps[k]->n + 1;
  }
  // CHECK: target 13 23 14 24
  printf("target %d %d %d %d\n", s[0].n, s[1].n, s[0].v[3], s[1].v[3]);

  // Enter data, a region that uses the attached pointers, update and exit
  // data with the same list items (target update takes no two members
  // through one array element in its clauses: one update for each).
#pragma omp target enter data map(to : ps)                                     \
    map(iterator(it = 0 : M), to : ps[it]->n, ps[it]->v[0 : 4])
#pragma omp target
  for (int k = 0; k < M; ++k) {
    ps[k]->v[1] = 2 * ps[k]->n;
    ps[k]->n += 1;
  }
#pragma omp target update from(iterator(it = 0 : M) : ps[it]->n)
#pragma omp target update from(iterator(it = 0 : M) : ps[it]->v[0 : 4])
#pragma omp target exit data                                                   \
    map(iterator(it = 0 : M), release : ps[it]->n, ps[it]->v[0 : 4])           \
    map(release : ps)
  // CHECK: data 14 24 26 46
  printf("data %d %d %d %d\n", s[0].n, s[1].n, s[0].v[1], s[1].v[1]);

  // An end bound with a side effect: count() is called once, and M rows are
  // mapped (a third row exists for the second call that used to be made).
  int *rows[M + 1];
  for (int i = 0; i <= M; ++i) {
    rows[i] = malloc(sizeof(int));
    rows[i][0] = 10 * i;
  }
#pragma omp target map(iterator(it = 0 : count()), tofrom : rows[it][:1])      \
    map(to : rows)
  for (int k = 0; k < M; ++k)
    rows[k][0] += 1;
  // CHECK: bound calls 1 rows 1 11 20
  printf("bound calls %d rows %d %d %d\n", calls, rows[0][0], rows[1][0],
         rows[2][0]);
  for (int i = 0; i <= M; ++i)
    free(rows[i]);
  return 0;
}
