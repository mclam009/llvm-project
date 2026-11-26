// RUN: %clang_cc1 -verify -fopenmp -fopenmp-version=51 -triple x86_64-unknown-unknown -fsyntax-only %s
// RUN: %clang_cc1 -verify -fopenmp -fopenmp-version=52 -triple x86_64-unknown-unknown -fsyntax-only %s
// RUN: %clang_cc1 -verify -fopenmp -fopenmp-version=60 -triple x86_64-unknown-unknown -fsyntax-only %s
// RUN: %clang_cc1 -verify -fopenmp -fopenmp-version=52 -triple x86_64-unknown-unknown -fsyntax-only -x c++ %s
// RUN: %clang_cc1 -verify=quiet -fopenmp -fopenmp-version=52 -triple x86_64-unknown-unknown -fsyntax-only \
// RUN:   -Wno-openmp-mapping %s
// RUN: %clang_cc1 -verify=quiet -fopenmp -fopenmp-version=52 -triple x86_64-unknown-unknown -fsyntax-only \
// RUN:   -Wno-openmp-mapping -x c++ %s
// RUN: %clang_cc1 -verify=quiet -fopenmp-simd -fopenmp-version=52 -triple x86_64-unknown-unknown -fsyntax-only %s
// RUN: %clang_cc1 -fopenmp -fopenmp-version=52 -triple x86_64-unknown-unknown -fsyntax-only %s 2>&1 \
// RUN:   | FileCheck --check-prefix=TEXT %s
// quiet-no-diagnostics

// TEXT: warning: members of the structure that 'ps[j]' points to are mapped separately by different map clauses,
// TEXT-SAME: at least one with an iterator modifier; the structure may not see all of them on the device
// TEXT-SAME: [-Wopenmp-mapping]
// TEXT-NEXT: #pragma omp target map(iterator(i = 0 : 4), tofrom : ps[i]->a) map(iterator(j = 0 : 4), tofrom : ps[j]->b)
// TEXT: note: other member of the structure mapped here

// The list items of each iteration of a map clause with an iterator modifier
// are mapped together, but apart from those of the other map clauses of the
// construct. Members of one structure in such a clause and in another map
// clause are mapped into a block of device memory each, and the structure, or
// the pointer to it, is in one of them: a warning. Members of one structure in
// one clause, members of different structures, the same member, a structure
// and its member, and clauses without the modifier do not warn, nor do target
// exit data and target update, which map nothing to a device.

struct S {
  int a;
  int b;
  int x[4];
};

struct In {
  int a;
  int b[2];
};

struct Out {
  struct In in;
  int c;
};

void warn(struct S **ps, struct S s, struct S *as, struct Out o) {
  // Two clauses with an iterator modifier each.
  // expected-warning@+2 {{members of the structure that 'ps[j]' points to are mapped separately}}
  // expected-note@+1 {{other member of the structure mapped here}}
#pragma omp target map(iterator(i = 0 : 4), tofrom : ps[i]->a) map(iterator(j = 0 : 4), tofrom : ps[j]->b)
  ;
  // A clause without the modifier and one with it, in either order.
  // expected-warning@+2 {{members of the structure that 'ps[j]' points to are mapped separately}}
  // expected-note@+1 {{other member of the structure mapped here}}
#pragma omp target map(tofrom : ps[0]->a) map(iterator(j = 0 : 1), tofrom : ps[j]->b)
  ;
  // expected-warning@+2 {{members of the structure that 'ps[j]' points to are mapped separately}}
  // expected-note@+1 {{other member of the structure mapped here}}
#pragma omp target map(iterator(j = 0 : 1), tofrom : ps[j]->b) map(tofrom : ps[0]->a)
  ;
  // A structure, an element of an array of structures, a nested structure.
  // expected-warning@+2 {{members of the structure 's' are mapped separately}}
  // expected-note@+1 {{other member of the structure mapped here}}
#pragma omp target map(to : s.a) map(iterator(it = 0 : 4), to : s.x[it])
  ;
  // expected-warning@+2 {{members of the structure 'as[it]' are mapped separately}}
  // expected-note@+1 {{other member of the structure mapped here}}
#pragma omp target map(from : as[1].a) map(iterator(it = 0 : 4), to : as[it].b)
  ;
  // expected-warning@+2 {{members of the structure 'o.in' are mapped separately}}
  // expected-note@+1 {{other member of the structure mapped here}}
#pragma omp target map(to : o.in.a) map(iterator(it = 0 : 2), to : o.in.b[it])
  ;
  // expected-warning@+2 {{members of the structure 'o' are mapped separately}}
  // expected-note@+1 {{other member of the structure mapped here}}
#pragma omp target map(to : o.c) map(iterator(it = 0 : 2), to : o.in.b[it])
  ;
  // One warning for each list item with the modifier, at the first other list
  // item of the structure in another clause.
  // expected-note@+3 3 {{other member of the structure mapped here}}
  // expected-warning@+2 {{members of the structure 's' are mapped separately}}
  // expected-warning@+2 2 {{members of the structure 's' are mapped separately}}
#pragma omp target map(to : s.a) map(iterator(it = 0 : 4), to : s.x[it])                                          \
    map(iterator(k = 0 : 1), from : s.b, s.x[k])
  ;
  // Other constructs that map to a device.
  // expected-warning@+2 {{members of the structure 's' are mapped separately}}
  // expected-note@+1 {{other member of the structure mapped here}}
#pragma omp target enter data map(to : s.a) map(iterator(it = 0 : 4), to : s.x[it])
  // expected-warning@+2 {{members of the structure 's' are mapped separately}}
  // expected-note@+1 {{other member of the structure mapped here}}
#pragma omp target data map(tofrom : s.a) map(iterator(it = 0 : 4), tofrom : s.x[it])
  ;
  // expected-warning@+2 {{members of the structure that 'ps[j]' points to are mapped separately}}
  // expected-note@+1 {{other member of the structure mapped here}}
#pragma omp target teams distribute parallel for map(tofrom : ps[0]->a) map(iterator(j = 0 : 1), tofrom : ps[j]->b)
  for (int k = 0; k < 4; ++k)
    ;
}

void nowarn(struct S **ps, struct S **qs, struct S s, struct S t, struct S *as, struct Out o) {
  // Members of one structure in one clause.
#pragma omp target map(iterator(i = 0 : 4), tofrom : ps[i]->a, ps[i]->b) map(to : ps)
  ;
#pragma omp target map(iterator(it = 0 : 4), to : s.a, s.x[it])
  ;
  // Members of different structures.
#pragma omp target map(iterator(i = 0 : 4), tofrom : ps[i]->a) map(tofrom : qs[0]->b)
  ;
#pragma omp target map(to : t.a) map(iterator(it = 0 : 4), to : s.x[it])
  ;
#pragma omp target map(from : as[0].a) map(iterator(it = 0 : 4), to : as[1].x[it])
  ;
  // The same member, a structure and its member.
#pragma omp target map(tofrom : ps[0]->a) map(iterator(j = 0 : 1), to : ps[j]->a)
  ;
#pragma omp target map(to : s.x[0]) map(iterator(it = 1 : 2), to : s.x[it])
  ;
#pragma omp target map(tofrom : s) map(iterator(it = 0 : 4), to : s.x[it])
  ;
#pragma omp target map(to : o.in) map(iterator(it = 0 : 2), to : o.in.b[it])
  ;
  // No clause with the modifier.
#pragma omp target map(to : s.a) map(from : s.b) map(tofrom : ps[0]->a) map(tofrom : ps[0]->b)
  ;
  // Constructs that map nothing to a device.
#pragma omp target exit data map(from : s.a) map(iterator(it = 0 : 4), from : s.x[it])
#pragma omp target update to(s.a) to(iterator(it = 0 : 4) : s.x[it])
}

#ifdef __cplusplus
struct C {
  int n;
  int v[4];
  void member() {
    // expected-warning@+2 {{members of the structure that 'this' points to are mapped separately}}
    // expected-note@+1 {{other member of the structure mapped here}}
#pragma omp target map(from : n) map(iterator(it = 0 : 4), to : v[it])
    n = v[0];
  }
};

// Once in the instantiation, not in the template.
template <typename T, int N> void tmpl(T *p) {
  // expected-warning@+2 {{members of the structure that 'p' points to are mapped separately}}
  // expected-note@+1 {{other member of the structure mapped here}}
#pragma omp target map(from : p->n) map(iterator(it = 0 : N), to : p->v[it])
  p->n = p->v[0];
}

// expected-note@+1 {{in instantiation of function template specialization 'tmpl<C, 4>' requested here}}
void use(C *p) { tmpl<C, 4>(p); }
#endif
