// RUN: %libomp-cxx-compile -fnoopenmp-use-tls && %libomp-run
// The roots end through the gtid lookup; check each kind.
// RUN: env KMP_GTID_MODE=1 %libomp-run
// RUN: env KMP_GTID_MODE=2 %libomp-run
// -fnoopenmp-use-tls is Clang's.
// UNSUPPORTED: gcc
// Clang's default, a native thread-local variable, must pass the same checks.
// RUN: %libomp-cxx-compile-and-run

// With -fnoopenmp-use-tls (and with Flang), libomp keeps the threadprivate
// copies itself. A root thread's copy must be destroyed, on that thread, when
// the thread ends, as a worker's copy is when the worker ends.

#include <omp.h>

#include <atomic>
#include <cstdio>
#include <thread>

static std::atomic<int> constructed{0};
static std::atomic<int> destroyed{0};
static std::atomic<int> destroyed_elsewhere{0};

struct counted {
  counted() { constructed.fetch_add(1); }
  counted(const counted &other) : value(other.value) {
    constructed.fetch_add(1);
  }
  ~counted() {
    destroyed.fetch_add(1);
    if (owner != std::this_thread::get_id())
      destroyed_elsewhere.fetch_add(1);
  }
  int value = -1;
  std::thread::id owner = std::this_thread::get_id();
};

counted tp;
#pragma omp threadprivate(tp)

static int failures;

static void check(bool ok, const char *what, int found, int expected) {
  if (!ok) {
    std::printf("failed: %s: found %d, expected %d\n", what, found, expected);
    ++failures;
  }
}

__attribute__((noinline)) static int exchange(int value) {
  int found = tp.value;
  tp.value = value;
  return found;
}

int main() {
  omp_set_dynamic(0);
  exchange(5); // registers the initial thread, whose copy is tp itself
  const int built = constructed.load();

  // A root's copy is destroyed when the thread ends; so is the next root's.
  for (int round = 1; round <= 2; ++round) {
    int found = 0;
    std::thread([&] { found = exchange(6 + round); }).join();
    check(found == -1, "a new root's copy", found, -1);
    check(constructed.load() - built == round, "constructions for the roots",
          constructed.load() - built, round);
    check(destroyed.load() == round, "destructions after the roots ended",
          destroyed.load(), round);
  }
  check(destroyed_elsewhere.load() == 0,
        "copies destroyed on a thread other than their own",
        destroyed_elsewhere.load(), 0);

  if (failures) {
    std::printf("failed: %d checks\n", failures);
    return 1;
  }
  std::printf("passed\n");
  return 0;
}
