// use_device_ptr and use_device_addr of what only a list item with an iterator
// modifier of the same target data construct maps. The runtime takes the
// entries in order, and a use_device_ptr or use_device_addr list item that no
// entry maps is looked up in an entry of its own: clang put those lookups
// before the entries of the list items with an iterator modifier, so that
// they missed, and the region got the host address. The addresses that the
// region gets are compared with omp_get_mapped_ptr, and a target region
// writes through them.
//
// RUN: %libomptarget-compile-generic -fopenmp-version=51
// RUN: env OMP_TARGET_OFFLOAD=MANDATORY %libomptarget-run-generic | %fcheck-generic
// RUN: env OMP_TARGET_OFFLOAD=DISABLED %libomptarget-run-generic | %fcheck-generic

#include <omp.h>
#include <stdio.h>

int main(void) {
  int dev = omp_get_default_device();
  int a[4] = {1, 2, 3, 4};
  int b[4] = {10, 20, 30, 40};
  int *p = a, *hb = b;
  int ptr_ok = 0, addr_ok = 0;

#pragma omp target data map(iterator(it = 0 : 1), tofrom : p[it : 4])         \
    use_device_ptr(p)
  {
    ptr_ok = p == omp_get_mapped_ptr(a, dev);
#pragma omp target is_device_ptr(p)
    for (int k = 0; k < 4; ++k)
      p[k] += 1;
  }
  // CHECK: use_device_ptr 1 2 3 4 5
  printf("use_device_ptr %d %d %d %d %d\n", ptr_ok, a[0], a[1], a[2], a[3]);

#pragma omp target data map(iterator(it = 0 : 1), tofrom : b[4 * it : 4])     \
    use_device_addr(b)
  {
    addr_ok = &b[0] == omp_get_mapped_ptr(hb, dev);
#pragma omp target has_device_addr(b)
    for (int k = 0; k < 4; ++k)
      b[k] += 1;
  }
  // CHECK: use_device_addr 1 11 21 31 41
  printf("use_device_addr %d %d %d %d %d\n", addr_ok, b[0], b[1], b[2], b[3]);
  return 0;
}
