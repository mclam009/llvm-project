// RUN: %libomp-compile-and-run
//
// A thread that executes the sequentially last iteration can still have
// peers with earlier chunks to steal. Exercise both the 32-bit (CAS) and
// 64-bit (lock) dispatch paths without requiring a particular chunk order.

#include <omp.h>
#include <stdio.h>

int main(void) {
  int wrong32 = 0, wrong64 = 0;
  omp_set_dynamic(0);
  omp_set_num_threads(4);
  for (int run = 0; run < 100; ++run) {
    int last32 = -1, count32 = 0, count64 = 0;
    long long last64 = -1;
#pragma omp parallel reduction(+ : count32)
    {
#pragma omp for schedule(nonmonotonic : dynamic, 3) lastprivate(last32)
      for (int i = 0; i < 67; ++i) {
        last32 = i;
        ++count32;
      }
    }
#pragma omp parallel for schedule(nonmonotonic : dynamic, 3)                   \
    lastprivate(last64) reduction(+ : count64)
    for (long long i = 133; i > 0; i -= 2) {
      last64 = i;
      ++count64;
    }
    if (count32 != 67 || count64 != 67) {
      fprintf(stderr, "Wrong iteration counts: %d, %d (expected 67 each)\n",
              count32, count64);
      return 1;
    }
    wrong32 += last32 != 66;
    wrong64 += last64 != 1;
  }
  if (wrong32 || wrong64) {
    fprintf(stderr, "Wrong lastprivate values: 32-bit %d/100, 64-bit %d/100\n",
            wrong32, wrong64);
    return 1;
  }
  return 0;
}
