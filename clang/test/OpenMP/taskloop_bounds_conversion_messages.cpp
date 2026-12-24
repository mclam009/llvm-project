// RUN: %clang_cc1 -triple x86_64-unknown-linux-gnu -verify -fopenmp -fsyntax-only -Wall -Wextra -Wconversion -Wsign-conversion -Wshorten-64-to-32 -Wold-style-cast %s
// RUN: %clang_cc1 -triple i386-unknown-linux-gnu -verify -fopenmp -fsyntax-only -Wall -Wextra -Wconversion -Wsign-conversion -Wshorten-64-to-32 -Wold-style-cast %s

// A taskloop's bounds and stride have the types of the runtime's, unsigned and
// signed 64-bit, whatever type the iteration variable has. The conversions
// between them are the compiler's and are not diagnosed; those the user wrote
// still are.

template <typename T> void dependent(T n) {
#pragma omp taskloop
  for (T i = 0; i < n; ++i) {
  }
}

void loops(long long sll, unsigned long long ull, long sl, unsigned long ul,
           int si, unsigned ui, signed char sc, short ss, int *b, int *e) {
#pragma omp taskloop
  for (long long i = 0; i < sll; ++i) {
  }
#pragma omp taskloop
  for (unsigned long long i = 0; i < ull; ++i) {
  }
#pragma omp taskloop
  for (long i = 0; i < sl; ++i) {
  }
#pragma omp taskloop
  for (unsigned long i = 0; i < ul; ++i) {
  }
#pragma omp taskloop
  for (int i = 0; i < si; ++i) {
  }
#pragma omp taskloop
  for (unsigned i = 0; i < ui; ++i) {
  }
#pragma omp taskloop
  for (signed char i = 0; i < sc; ++i) {
  }
#pragma omp taskloop
  for (short i = ss; i >= 0; --i) {
  }
#pragma omp taskloop
  for (int *p = b; p < e; ++p) {
  }
#pragma omp taskloop grainsize(4) lastprivate(si)
  for (long i = sl; i > 0; i -= 2) {
  }
#pragma omp taskloop simd num_tasks(8)
  for (int i = 0; i <= si; i += 3) {
  }
#pragma omp masked taskloop
  for (unsigned i = ui; i > 0; --i) {
  }
#pragma omp parallel masked taskloop simd collapse(2)
  for (int i = 0; i < si; ++i)
    for (long j = 0; j < sl; ++j) {
    }
  dependent(sll);
  dependent(ul);
  dependent(si);
  dependent(ui);
  dependent(sc);
}

void user_written(long long sll, unsigned ui, int si) {
#pragma omp taskloop
  for (int i = 0; i < ui; ++i) { // expected-warning {{comparison of integers of different signs: 'int' and 'unsigned int'}}
  }
  // Twice, as for every loop directive: also in the initialization of the
  // loop's private counter.
#pragma omp taskloop
  for (int i = sll; i < si; ++i) { // expected-warning 2 {{implicit conversion loses integer precision: 'long long' to 'int'}}
  }
#pragma omp taskloop
  for (int i = 0; i < si; ++i) {
    unsigned u = i; // expected-warning {{implicit conversion changes signedness: 'int' to 'unsigned int'}}
    (void)u;
  }
}
