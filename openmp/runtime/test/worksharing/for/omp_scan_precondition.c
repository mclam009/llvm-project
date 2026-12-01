// clang-format off
// RUN: %libomp-compile && %libomp-run
// clang-format on

// Worksharing loops with an inscan reduction whose precondition fails: a
// signed bound below the start, where the expression for the number of
// iterations is negative, and an unsigned one, where it wraps around. The
// scan buffer was sized, and the loop that combines it run, with that number
// (the programs crashed). The loops have no iterations: the variable keeps
// its value (42) and nothing is written.

#include <stdio.h>

#define MAXN 8
#define GUARD 7777

static long in[MAXN], out[MAXN];

static void reset(void) {
  for (int i = 0; i < MAXN; ++i) {
    in[i] = i + 1;
    out[i] = GUARD;
  }
}

static int check(const char *what, long bound, long x) {
  int errors = 0;
  if (x != 42) {
    printf("%s %ld: the variable is %ld after the loop, expected 42\n", what,
           bound, x);
    ++errors;
  }
  for (int i = 0; i < MAXN; ++i)
    if (out[i] != GUARD) {
      printf("%s %ld: out[%d] was written\n", what, bound, i);
      ++errors;
    }
  return errors;
}

static long parallel_for(int n) {
  long x = 42;
#pragma omp parallel for reduction(inscan, + : x)
  for (int i = 0; i < n; ++i) {
    x += in[i];
#pragma omp scan inclusive(x)
    out[i] = x;
  }
  return x;
}

static long parallel_for_long_exclusive(long n) {
  long x = 42;
#pragma omp parallel for reduction(inscan, + : x)
  for (long i = 0; i < n; ++i) {
    out[i] = x;
#pragma omp scan exclusive(x)
    x += in[i];
  }
  return x;
}

static long parallel_for_simd(int n) {
  long x = 42;
#pragma omp parallel for simd reduction(inscan, + : x)
  for (int i = 0; i < n; ++i) {
    x += in[i];
#pragma omp scan inclusive(x)
    out[i] = x;
  }
  return x;
}

// A worksharing loop in a parallel region
static long for_in_parallel(int n) {
  long x = 42;
#pragma omp parallel
#pragma omp for reduction(inscan, + : x)
  for (int i = 0; i < n; ++i) {
    x += in[i];
#pragma omp scan inclusive(x)
    out[i] = x;
  }
  return x;
}

// An orphaned worksharing loop, in a function that a parallel region calls;
// its reduction variable is shared there
static long orphaned_x;

static void orphaned_for_body(int n) {
#pragma omp for reduction(inscan, + : orphaned_x)
  for (int i = 0; i < n; ++i) {
    orphaned_x += in[i];
#pragma omp scan inclusive(orphaned_x)
    out[i] = orphaned_x;
  }
}

static long orphaned_for(int n) {
  orphaned_x = 42;
#pragma omp parallel
  orphaned_for_body(n);
  return orphaned_x;
}

// From lo up to hi < lo: hi - lo wraps around
static long parallel_for_unsigned(unsigned lo, unsigned hi) {
  long x = 42;
#pragma omp parallel for reduction(inscan, + : x)
  for (unsigned i = lo; i < hi; ++i) {
    x += in[i - lo];
#pragma omp scan inclusive(x)
    out[i - lo] = x;
  }
  return x;
}

int main(void) {
  int errors = 0;
  static const int counts[] = {-1, -2, -5, -1000};
  for (unsigned c = 0; c < sizeof counts / sizeof counts[0]; ++c) {
    int n = counts[c];
    reset();
    errors += check("parallel for", n, parallel_for(n));
    reset();
    errors += check("parallel for (long) exclusive", n,
                    parallel_for_long_exclusive(n));
    reset();
    errors += check("parallel for simd", n, parallel_for_simd(n));
    reset();
    errors += check("for in parallel", n, for_in_parallel(n));
    reset();
    errors += check("orphaned for", n, orphaned_for(n));
  }
  static const unsigned los[] = {1, 5, 100};
  for (unsigned c = 0; c < sizeof los / sizeof los[0]; ++c) {
    reset();
    errors += check("parallel for (unsigned) from", los[c],
                    parallel_for_unsigned(los[c], los[c] - 1));
  }

  if (errors) {
    printf("FAIL: %d errors\n", errors);
    return 1;
  }
  printf("PASS\n");
  return 0;
}
