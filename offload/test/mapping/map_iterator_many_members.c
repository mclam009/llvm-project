// The members of 22000 structures in one clause with an iterator modifier:
// 66000 components, three per structure (the structure's combined entry, then
// its two members), past the 65535 that the 16-bit MEMBER_OF field of a
// member, the index of its parent plus one, can count. Clang added the number
// of components pushed before an iteration to the field, which wrapped around:
// the members of structure 21845 got a field of 0, so they were no members,
// and each added a reference to the structure, so that a target exit data of
// that structure alone left it mapped. The field holds the index modulo
// 65535, plus one, now.
//
// The runtime compares the field with the index of the entry before a member
// modulo 65535 too. It pads the device copy of a structure, so that a member
// that starts at 4 in an 8-byte aligned structure starts at 4 modulo 8 on the
// device too, and with the plain comparison it padded no structure past index
// 65534. CuMetal's plugin pads every new mapping itself, so that on a Mac this
// check passes either way.
//
// RUN: %libomptarget-compile-generic -fopenmp-version=51
// RUN: env OMP_TARGET_OFFLOAD=MANDATORY %libomptarget-run-generic | %fcheck-generic

#include <omp.h>
#include <stdint.h>
#include <stdio.h>

#define N 22000

struct S {
  int a;
  int pad;
  int b;
};

struct P {
  int x;
  int a;
  long long d;
};

static struct S s[N];
static struct P p[N];

int main(void) {
  int dev = omp_get_default_device();
  int wrong = 0, first = -1;

#pragma omp target enter data map(iterator(it = 0 : N), alloc : s[it].a, s[it].b)
  // Structures released on their own, without an iterator: each is unmapped.
  const int some[] = {0, 21844, 21845, 21846, N - 1};
  for (int k = 0; k < 5; ++k) {
    int i = some[k];
#pragma omp target exit data map(release : s[i].a, s[i].b)
    if (omp_target_is_present(&s[i].a, dev)) {
      if (first < 0)
        first = i;
      ++wrong;
    }
  }
#pragma omp target exit data map(iterator(it = 0 : N), release : s[it].a,     \
                                     s[it].b)
  for (int i = 0; i < N; ++i)
    if (omp_target_is_present(&s[i].a, dev)) {
      if (first < 0)
        first = i;
      ++wrong;
    }
  // CHECK: members of 22000 structures: 0 wrong
  printf("members of %d structures: %d wrong (the first: %d)\n", N, wrong,
         first);

  wrong = 0;
  first = -1;
#pragma omp target enter data map(iterator(it = 0 : N), alloc : p[it].a, p[it].d)
  for (int i = 0; i < N; ++i) {
    uintptr_t host = (uintptr_t)&p[i].a;
    uintptr_t device = (uintptr_t)omp_get_mapped_ptr(&p[i].a, dev);
    if (!device || (device - host) % _Alignof(struct P) != 0) {
      if (first < 0)
        first = i;
      ++wrong;
    }
  }
#pragma omp target exit data map(iterator(it = 0 : N), release : p[it].a,     \
                                     p[it].d)
  // CHECK: padded copies of 22000 structures: 0 wrong
  printf("padded copies of %d structures: %d wrong (the first: %d)\n", N,
         wrong, first);
  return 0;
}
