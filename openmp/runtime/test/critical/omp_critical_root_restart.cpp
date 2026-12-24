// RUN: %libomp-cxx-compile-and-run
// A reduction that takes the critical section of its reduction name.
// RUN: env KMP_FORCE_REDUCTION=critical %libomp-run

// The runtime makes the lock of a critical construct, and of a reduction, the
// first time that the program needs it and keeps it in the construct's name,
// which the program cannot reset; an omp_lock_t refers to the runtime's lock
// table too. A static libomp ends the runtime when its last root thread ends,
// and starts it again for the next thread that uses OpenMP, which must find
// those locks working; so do the static destructors that run after its atexit
// handler. (A shared libomp keeps the runtime until the library is unloaded,
// after the program's static destructors, so the test passes there either
// way.) Rounds 0 to 2 run on new threads, each after the previous one ended,
// round 3 on the initial thread, and round 4 in a static destructor after the
// end of main.

#include <omp.h>

#include <cstdio>
#include <cstdlib>
#include <thread>

#define N 4

static omp_lock_t lock;
static int failures;

static void check(int found, int expected, const char *what, int round) {
  if (found != expected) {
    std::printf("failed: round %d: %s: found %d, expected %d\n", round, what,
                found, expected);
    ++failures;
  }
}

static void run(int round) {
  if (round == 0)
    omp_init_lock(&lock);
  int count = 0, named = 0, locked = 0, sum = 0;
#pragma omp parallel num_threads(N) reduction(+ : sum)
  {
#pragma omp critical
    ++count;
#pragma omp critical(omp_critical_root_restart_name)
    ++named;
    omp_set_lock(&lock);
    ++locked;
    omp_unset_lock(&lock);
    sum += 1;
  }
  check(count, N, "an unnamed critical construct", round);
  check(named, N, "a named critical construct", round);
  check(locked, N, "an omp_lock_t from the first round", round);
  check(sum, N, "a reduction", round);
}

// Constructed before main, so destroyed after the atexit handler that a static
// libomp registers when it first starts.
struct late_round {
  ~late_round() {
    run(4);
    std::printf("%s after main\n", failures ? "failed" : "passed");
    std::fflush(stdout);
    if (failures)
      std::_Exit(1);
  }
} late;

int main() {
  for (int round = 0; round < 3; ++round)
    std::thread(run, round).join();
  run(3);
  if (failures) {
    std::printf("failed: %d checks\n", failures);
    return 1;
  }
  std::printf("passed in main\n");
  std::fflush(stdout);
  return 0;
}
