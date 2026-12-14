// RUN: %libomp-compile-and-run
// REQUIRES: darwin || linux
// REQUIRES: multicpu

#include <omp.h>
#include <stdio.h>

extern size_t __kmp_shared_workers_test_borrowed_bget_allocation_count(void);
extern size_t __kmp_shared_workers_test_borrowed_bget_free_count(void);

// A native helper's allocation must survive the join without being counted
// as borrowed, including when the provider was compiled out of libomp.
int main(void) {
  int *block = NULL;
  omp_set_dynamic(0);
#pragma omp parallel num_threads(2)
  {
    if (omp_get_thread_num() == 1) {
      block = kmp_malloc(sizeof(*block));
      if (block)
        *block = 42;
    }
  }
  if (!block) {
    fprintf(stderr, "Native helper did not allocate a block\n");
    return 1;
  }
  int *grown = kmp_realloc(block, 2 * sizeof(*block));
  if (!grown || *grown != 42) {
    fprintf(stderr, "Native remote realloc failed or lost data\n");
    kmp_free(grown ? grown : block);
    return 1;
  }
  kmp_free(grown);
  if (__kmp_shared_workers_test_borrowed_bget_allocation_count() ||
      __kmp_shared_workers_test_borrowed_bget_free_count()) {
    fprintf(stderr, "Native allocation or free counted as borrowed\n");
    return 1;
  }
  return 0;
}
