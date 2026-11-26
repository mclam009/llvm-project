//===----------------------------------------------------------------------===//
//
// Part of the LLVM Project, under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//
//===----------------------------------------------------------------------===//

// UNSUPPORTED: c++03, c++11, c++14
// UNSUPPORTED: libcpp-has-no-incomplete-pstl
// REQUIRES: has-fopenmp
// ADDITIONAL_COMPILE_FLAGS: -fopenmp -D_LIBCPP_PSTL_BACKEND_OPENMP

// <algorithm>, <numeric>

// The OpenMP backend copies and constructs no element that the algorithms only refer to or assign, with every policy,
// with ranges that it runs serially and that it splits, from serial code and from a parallel region:
// - transform_reduce and reduce with a transform that returns a reference to an element that can be moved but not
//   copied, which must reach the reduction as that reference ([transform.reduce]), or to one that counts its copies,
//   as [algorithms.parallel.exec] allows copies of trivially copyable elements only, or to a volatile trivial
//   element, which cannot be copied from that reference, or to a trivial element whose copy constructor is explicit,
//   which cannot be copy-initialized;
// - transforms that return a reference to a temporary of their call, a proxy that the iterator returns by value or an
//   argument converted for a const reference, which must be combined before the temporary ends;
// - move, replace_copy and replace_copy_if of elements that can be assigned but neither copied nor moved
//   ([alg.move], [alg.replace]), and replace_copy_if with a replacement that has no common type with the elements.
// libc++'s shared code returns transforms' results by value, and constructs a temporary from every element that move
// and replace_copy_if assign, so that none of these compile with it, or they copy.

#include <algorithm>
#include <atomic>
#include <cassert>
#include <cstddef>
#include <execution>
#include <functional>
#include <iterator>
#include <memory>
#include <numeric>
#include <omp.h>
#include <vector>

#include "test_macros.h"

struct NoCopy {
  long v;
  explicit NoCopy(long x) : v(x) {}
  NoCopy(NoCopy&&)      = default;
  NoCopy(const NoCopy&) = delete;
};

static std::atomic<long> copies{0};

struct Counted {
  long v;
  explicit Counted(long x) : v(x) {}
  Counted(const Counted& c) : v(c.v) { copies.fetch_add(1, std::memory_order_relaxed); }
};

// A trivial element, which the algorithms may copy, but not from a volatile reference: its copy constructor takes a
// const Trivial&.
struct Trivial {
  long v;
};

// A trivially copyable element that a return by value cannot copy: its copy constructor is explicit.
struct ExplicitCopy {
  long v                                       = 0;
  ExplicitCopy()                               = default;
  explicit ExplicitCopy(const ExplicitCopy&)   = default;
  ExplicitCopy& operator=(const ExplicitCopy&) = default;
};

// An int that the iterator below returns by value, as a proxy.
struct Proxy {
  const int* p;
};

struct Sum {
  static long value(long x) { return x; }
  static long value(const NoCopy& x) { return x.v; }
  static long value(const Counted& x) { return x.v; }
  static long value(const Proxy& x) { return *x.p; }
  static long value(const volatile Trivial& x) { return x.v; }
  static long value(const ExplicitCopy& x) { return x.v; }
  template <class X, class Y>
  long operator()(const X& x, const Y& y) const {
    return value(x) + value(y);
  }
};

// A random-access iterator over ints whose reference is a Proxy.
struct ProxyIterator {
  using iterator_category = std::random_access_iterator_tag;
  using value_type        = int;
  using difference_type   = std::ptrdiff_t;
  using pointer           = void;
  using reference         = Proxy;

  const int* p_;
  ProxyIterator() = default;
  explicit ProxyIterator(const int* p) : p_(p) {}
  reference operator*() const { return Proxy{p_}; }
  reference operator[](difference_type n) const { return Proxy{p_ + n}; }
  ProxyIterator& operator++() {
    ++p_;
    return *this;
  }
  ProxyIterator operator++(int) {
    ProxyIterator t = *this;
    ++p_;
    return t;
  }
  ProxyIterator& operator--() {
    --p_;
    return *this;
  }
  ProxyIterator operator--(int) {
    ProxyIterator t = *this;
    --p_;
    return t;
  }
  ProxyIterator& operator+=(difference_type n) {
    p_ += n;
    return *this;
  }
  ProxyIterator& operator-=(difference_type n) {
    p_ -= n;
    return *this;
  }
  friend ProxyIterator operator+(ProxyIterator it, difference_type n) { return it += n; }
  friend ProxyIterator operator+(difference_type n, ProxyIterator it) { return it += n; }
  friend ProxyIterator operator-(ProxyIterator it, difference_type n) { return it -= n; }
  friend difference_type operator-(ProxyIterator a, ProxyIterator b) { return a.p_ - b.p_; }
  friend bool operator==(ProxyIterator a, ProxyIterator b) { return a.p_ == b.p_; }
  friend bool operator!=(ProxyIterator a, ProxyIterator b) { return a.p_ != b.p_; }
  friend bool operator<(ProxyIterator a, ProxyIterator b) { return a.p_ < b.p_; }
  friend bool operator>(ProxyIterator a, ProxyIterator b) { return a.p_ > b.p_; }
  friend bool operator<=(ProxyIterator a, ProxyIterator b) { return a.p_ <= b.p_; }
  friend bool operator>=(ProxyIterator a, ProxyIterator b) { return a.p_ >= b.p_; }
};

struct AssignOnly {
  long v                        = 0;
  AssignOnly()                  = default;
  AssignOnly(const AssignOnly&) = delete;
  AssignOnly(AssignOnly&&)      = delete;
  AssignOnly& operator=(const AssignOnly& x) {
    v = x.v;
    return *this;
  }
  AssignOnly& operator=(AssignOnly&& x) noexcept {
    v   = x.v;
    x.v = -1;
    return *this;
  }
  friend bool operator==(const AssignOnly& x, const AssignOnly& y) { return x.v == y.v; }
};

struct Tag {
  int t;
};

struct Either {
  long v = 0;
  Either& operator=(int x) {
    v = x;
    return *this;
  }
  Either& operator=(const Tag& x) {
    v = -1000 - x.t;
    return *this;
  }
};

template <class Policy>
static void test(const Policy& policy, long n) {
  const long sum = n * (n - 1) / 2;
  {
    std::vector<NoCopy> v;
    v.reserve(n);
    for (long i = 0; i < n; ++i)
      v.emplace_back(i);
    const auto same  = [](const NoCopy& x) -> const NoCopy& { return x; };
    const auto first = [](const NoCopy& x, const NoCopy&) -> const NoCopy& { return x; };
    assert(std::transform_reduce(policy, v.begin(), v.end(), 7L, Sum(), same) == 7 + sum);
    assert(std::transform_reduce(policy, v.begin(), v.end(), v.begin(), 7L, Sum(), first) == 7 + sum);
    assert(std::reduce(policy, v.begin(), v.end(), 7L, Sum()) == 7 + sum);
  }
  {
    std::vector<Counted> v;
    v.reserve(n);
    for (long i = 0; i < n; ++i)
      v.emplace_back(i);
    const auto same  = [](const Counted& x) -> const Counted& { return x; };
    const auto first = [](const Counted& x, const Counted&) -> const Counted& { return x; };
    copies           = 0;
    assert(std::transform_reduce(policy, v.begin(), v.end(), 7L, Sum(), same) == 7 + sum);
    assert(std::transform_reduce(policy, v.begin(), v.end(), v.begin(), 7L, Sum(), first) == 7 + sum);
    assert(std::reduce(policy, v.begin(), v.end(), 7L, Sum()) == 7 + sum);
    assert(copies == 0);
  }
  {
    std::vector<Trivial> v(n);
    for (long i = 0; i < n; ++i)
      v[i].v = i;
    const auto same     = [](Trivial& x) -> const volatile Trivial& { return x; };
    const auto writable = [](Trivial& x) -> volatile Trivial& { return x; };
    const auto first    = [](Trivial& x, Trivial&) -> const volatile Trivial& { return x; };
    assert(std::transform_reduce(policy, v.begin(), v.end(), 7L, Sum(), same) == 7 + sum);
    assert(std::transform_reduce(policy, v.begin(), v.end(), 7L, Sum(), writable) == 7 + sum);
    assert(std::transform_reduce(policy, v.begin(), v.end(), v.begin(), 7L, Sum(), first) == 7 + sum);
  }
  {
    std::vector<ExplicitCopy> v(n);
    for (long i = 0; i < n; ++i)
      v[i].v = i;
    const auto same  = [](const ExplicitCopy& x) -> const ExplicitCopy& { return x; };
    const auto first = [](const ExplicitCopy& x, const ExplicitCopy&) -> const ExplicitCopy& { return x; };
    assert(std::transform_reduce(policy, v.begin(), v.end(), 7L, Sum(), same) == 7 + sum);
    assert(std::transform_reduce(policy, v.begin(), v.end(), v.begin(), 7L, Sum(), first) == 7 + sum);
  }
  {
    std::vector<int> v(n);
    std::iota(v.begin(), v.end(), 0);
    const ProxyIterator pb(v.data()), pe(v.data() + n);
    assert(std::transform_reduce(policy, pb, pe, 7L, Sum(), [](const Proxy& x) -> const Proxy& { return x; }) ==
           7 + sum);
    assert(std::transform_reduce(policy, v.begin(), v.end(), 7L, std::plus<>(), [](const long& x) -> const long& {
             return x;
           }) == 7 + sum);
  }
  {
    const std::unique_ptr<AssignOnly[]> in(new AssignOnly[n]), out(new AssignOnly[n]);
    const auto reset = [&] {
      for (long i = 0; i < n; ++i) {
        in[i].v  = i;
        out[i].v = -2;
      }
    };
    reset();
    assert(std::move(policy, in.get(), in.get() + n, out.get()) == out.get() + n);
    for (long i = 0; i < n; ++i)
      assert(out[i].v == i && in[i].v == -1);
    AssignOnly replacement;
    replacement.v = -5;
    reset();
    std::replace_copy_if(
        policy, in.get(), in.get() + n, out.get(), [](const AssignOnly& x) { return x.v % 3 == 0; }, replacement);
    for (long i = 0; i < n; ++i)
      assert(out[i].v == (i % 3 == 0 ? -5 : i) && in[i].v == i);
    reset();
    std::replace_copy(policy, in.get(), in.get() + n, out.get(), AssignOnly(), replacement);
    for (long i = 0; i < n; ++i)
      assert(out[i].v == (i == 0 ? -5 : i));
  }
  {
    std::vector<int> v(n);
    std::iota(v.begin(), v.end(), 0);
    std::vector<Either> out(n);
    std::replace_copy_if(policy, v.begin(), v.end(), out.begin(), [](int x) { return x % 3 == 0; }, Tag{4});
    for (long i = 0; i < n; ++i)
      assert(out[i].v == (i % 3 == 0 ? -1004 : i));
  }
}

template <class Policy>
static void test_sizes(const Policy& policy) {
  for (long n : {0L, 1L, 2L, 3L, 5L, 1000L, 100003L})
    test(policy, n);
}

static void test_in_region() {
  for (long n : {1000L, 100003L})
    test(std::execution::par, n);
}

int main(int, char**) {
  test_sizes(std::execution::seq);
  test_sizes(std::execution::par);
  test_sizes(std::execution::par_unseq);
#if TEST_STD_VER >= 20
  test_sizes(std::execution::unseq);
#endif
#pragma omp parallel num_threads(4)
#pragma omp single
  test_in_region();
  return 0;
}
