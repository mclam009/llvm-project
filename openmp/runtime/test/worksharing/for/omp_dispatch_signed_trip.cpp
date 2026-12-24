// RUN: %libomp-cxx-compile-and-run
// A signed loop over min .. max - 1 of its type has 2^w - 1 iterations, which
// the dispatcher's trip count must hold in the unsigned type: in the loop's
// own type it was -1, so a chunked schedule handed out the whole range as one
// chunk, and static balanced dispatch handed out nothing. The test drives the
// dispatch ABI directly, so that a 64-bit range takes three chunks rather than
// 2^64 - 1 executions of a loop body, in a team of two (a team of one takes
// the serialized dispatcher). Without the fix a dispatcher can also hand out
// chunks for ever; a watchdog ends that.
#include <omp.h>
#include <cstdint>
#include <cstdio>
#include <limits>
#ifndef _WIN32
#include <signal.h>
#include <unistd.h>

static void on_alarm(int sig) {
  static const char message[] = "failed: a dispatch did not end\n";
  (void)sig;
  (void)!write(1, message, sizeof message - 1);
  _exit(1);
}
#endif

extern "C" {
int __kmpc_global_thread_num(void *);
void __kmpc_dispatch_init_4(void *, int, int, int32_t, int32_t, int32_t,
                            int32_t);
int __kmpc_dispatch_next_4(void *, int, int *, int32_t *, int32_t *, int32_t *);
void __kmpc_dispatch_init_8(void *, int, int, int64_t, int64_t, int64_t,
                            int64_t);
int __kmpc_dispatch_next_8(void *, int, int *, int64_t *, int64_t *, int64_t *);
}

enum {
  static_chunked = 33,
  dynamic_chunked = 35,
  guided_chunked = 36,
  static_balanced = 41,
  static_steal = (1 << 30) | 35, // nonmonotonic dynamic
};

// Chunks of the largest chunk size split min .. max - 1 into three, the last
// one of a single iteration; static balanced splits it into two halves, the
// upper one last.
template <class S>
static bool check(int schedule, void (*init)(void *, int, int, S, S, S, S),
                  int (*next)(void *, int, int *, S *, S *, S *)) {
  const S lb = std::numeric_limits<S>::min();
  const S max = std::numeric_limits<S>::max();
  const S ub = max - 1;
  int first = 0, second = 0, third = 0, bad = 0;
#pragma omp parallel num_threads(2) reduction(+ : first, second, third, bad)
  {
    const int gtid = __kmpc_global_thread_num(nullptr);
    init(nullptr, gtid, schedule, lb, ub, 1, max);
    S lo, hi, stride;
    int last;
    if (omp_get_num_threads() != 2)
      ++bad;
    while (next(nullptr, gtid, &last, &lo, &hi, &stride)) {
      if (schedule == static_balanced) {
        if (lo == lb && hi == -1 && !last)
          ++first;
        else if (lo == 0 && hi == ub && last)
          ++third;
        else
          ++bad;
      } else {
        // lb + max - 1 and lb + max, without signed overflow
        if (lo == lb && hi == S(lb + (max - 1)) && !last)
          ++first;
        else if (lo == S(lb + (max - 1) + 1) && hi == ub - 1 && !last)
          ++second;
        else if (lo == ub && hi == ub && last)
          ++third;
        else
          ++bad;
      }
      if (first + second + third + bad > 3)
        break;
    }
  }
  const int seconds = schedule == static_balanced ? 0 : 1;
  if (first == 1 && second == seconds && third == 1 && !bad)
    return true;
  std::printf("signed %zu-byte dispatch, schedule %d: chunks %d %d %d, "
              "bad %d\n",
              sizeof(S), schedule, first, second, third, bad);
  std::fflush(stdout); // the next case may not end
  return false;
}

int main() {
#ifndef _WIN32
  signal(SIGALRM, on_alarm);
  alarm(60);
#endif
  omp_set_dynamic(0);
  const int schedules[] = {static_chunked, dynamic_chunked, guided_chunked,
                           static_steal, static_balanced};
  int failed = 0;
  for (int schedule : schedules) {
    failed += !check(schedule, __kmpc_dispatch_init_4, __kmpc_dispatch_next_4);
    failed += !check(schedule, __kmpc_dispatch_init_8, __kmpc_dispatch_next_8);
  }
  return failed != 0;
}
