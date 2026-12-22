// RUN: %libomp-cxx-compile-and-run
// Exercise the dispatch ABI directly so a 64-bit trip count needs just
// three calls returning work, not 2^64-1 executions of a loop body.
// A team of one takes the serialized dispatcher whatever the schedule, so the
// static chunked, greedy and balanced chunked cases need a team of two.
#include <omp.h>
#include <cstdint>
#include <cstdio>
#include <limits>

extern "C" {
int __kmpc_global_thread_num(void *);
void __kmpc_dispatch_init_4u(void *, int, int, uint32_t, uint32_t, int32_t,
                             int32_t);
int __kmpc_dispatch_next_4u(void *, int, int *, uint32_t *, uint32_t *,
                            int32_t *);
void __kmpc_dispatch_init_8u(void *, int, int, uint64_t, uint64_t, int64_t,
                             int64_t);
int __kmpc_dispatch_next_8u(void *, int, int *, uint64_t *, uint64_t *,
                            int64_t *);
}

enum {
  static_chunked = 33,
  static_greedy = 40,
  static_balanced_chunked = 45, // schedule(simd : static)
  static_steal = (1 << 30) | 35, // nonmonotonic dynamic
  nomerge_dynamic = 163,
};

// The largest signed chunk splits 0 .. max - 1 into three chunks, the last
// one of a single iteration.
template <class U, class S>
static bool check(int n, int schedule,
                  void (*init)(void *, int, int, U, U, S, S),
                  int (*next)(void *, int, int *, U *, U *, S *)) {
  const U end = std::numeric_limits<U>::max() - 1;
  const S chunk = std::numeric_limits<S>::max();
  int first = 0, second = 0, tail = 0, bad = 0;
#pragma omp parallel num_threads(n) reduction(+ : first, second, tail, bad)
  {
    const int gtid = __kmpc_global_thread_num(nullptr);
    init(nullptr, gtid, schedule, 0, end, 1, chunk);
    U lo, hi;
    S stride;
    int last;
    if (omp_get_num_threads() != n)
      ++bad;
    while (next(nullptr, gtid, &last, &lo, &hi, &stride)) {
      if (lo == 0 && hi == U(chunk - 1) && !last)
        ++first;
      else if (lo == U(chunk) && hi == end - 1 && !last)
        ++second;
      else if (lo == end && hi == end && last)
        ++tail;
      else
        ++bad;
      if (first + second + tail + bad > 3)
        break;
    }
  }
  if (first == 1 && second == 1 && tail == 1 && !bad)
    return true;
  std::printf("unsigned %zu-byte dispatch, schedule %d, team %d: "
              "chunks %d %d %d, bad %d\n",
              sizeof(U), schedule, n, first, second, tail, bad);
  return false;
}

// Static greedy gives each of two threads one half of 0 .. max - 1: the
// lower 2^(w-1) iterations, and the upper ones as the last chunk. Static
// balanced chunked rounds the half up to a multiple of the chunk (1 here) and
// then dispatches as static greedy.
template <class U, class S>
static bool check_greedy(int schedule,
                         void (*init)(void *, int, int, U, U, S, S),
                         int (*next)(void *, int, int *, U *, U *, S *)) {
  const U end = std::numeric_limits<U>::max() - 1;
  const U half = U(1) << (8 * sizeof(U) - 1);
  int lower = 0, upper = 0, bad = 0;
#pragma omp parallel num_threads(2) reduction(+ : lower, upper, bad)
  {
    const int gtid = __kmpc_global_thread_num(nullptr);
    init(nullptr, gtid, schedule, 0, end, 1, 1);
    U lo, hi;
    S stride;
    int last;
    int chunks = 0;
    if (omp_get_num_threads() != 2)
      ++bad;
    while (next(nullptr, gtid, &last, &lo, &hi, &stride)) {
      if (lo == 0 && hi == half - 1 && !last)
        ++lower;
      else if (lo == half && hi == end && last)
        ++upper;
      else
        ++bad;
      if (++chunks > 1)
        break;
    }
  }
  if (lower == 1 && upper == 1 && !bad)
    return true;
  std::printf("unsigned %zu-byte dispatch, schedule %d, team 2: "
              "halves %d %d, bad %d\n",
              sizeof(U), schedule, lower, upper, bad);
  return false;
}

int main() {
  omp_set_dynamic(0);
  int failed = 0;
  failed += !check(1, nomerge_dynamic, __kmpc_dispatch_init_4u,
                   __kmpc_dispatch_next_4u);
  failed += !check(1, nomerge_dynamic, __kmpc_dispatch_init_8u,
                   __kmpc_dispatch_next_8u);
  failed += !check(2, static_steal, __kmpc_dispatch_init_4u,
                   __kmpc_dispatch_next_4u);
  failed += !check(2, static_steal, __kmpc_dispatch_init_8u,
                   __kmpc_dispatch_next_8u);
  failed += !check(2, static_chunked, __kmpc_dispatch_init_4u,
                   __kmpc_dispatch_next_4u);
  failed += !check(2, static_chunked, __kmpc_dispatch_init_8u,
                   __kmpc_dispatch_next_8u);
  failed += !check_greedy(static_greedy, __kmpc_dispatch_init_4u,
                          __kmpc_dispatch_next_4u);
  failed += !check_greedy(static_greedy, __kmpc_dispatch_init_8u,
                          __kmpc_dispatch_next_8u);
  failed += !check_greedy(static_balanced_chunked, __kmpc_dispatch_init_4u,
                          __kmpc_dispatch_next_4u);
  failed += !check_greedy(static_balanced_chunked, __kmpc_dispatch_init_8u,
                          __kmpc_dispatch_next_8u);
  return failed != 0;
}
