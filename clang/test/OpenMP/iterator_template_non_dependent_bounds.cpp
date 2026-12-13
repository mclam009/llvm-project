// RUN: %clang_cc1 -fopenmp -fopenmp-version=52 -verify -fsyntax-only %s
// expected-no-diagnostics

template <typename T> void map_clause(T *p) {
#pragma omp target map(iterator(i = 0:4), to: p[i:1])
  p[0] = 1;
}
template void map_clause<int>(int *);

template <typename T> void update_clause(T *p) {
#pragma omp target update to(iterator(i = 0:4): p[i:1])
}
template void update_clause<int>(int *);

template <typename T> void depend_clause(T *p) {
#pragma omp task depend(iterator(i = 0:4), in: p[i])
  p[0] = 1;
}
template void depend_clause<int>(int *);

template <typename T> void dependent_bound(T *p) {
#pragma omp target map(iterator(i = 0:sizeof(T)), to: p[i:1])
  p[0] = 1;
}
template void dependent_bound<int>(int *);
