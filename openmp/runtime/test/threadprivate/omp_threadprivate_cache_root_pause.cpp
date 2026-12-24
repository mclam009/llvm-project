// RUN: %libomp-cxx-compile -fnoopenmp-use-tls && %libomp-run
// The roots end through the gtid lookup; check each kind.
// RUN: env KMP_GTID_MODE=1 %libomp-run
// RUN: env KMP_GTID_MODE=2 %libomp-run
// -fnoopenmp-use-tls is Clang's.
// UNSUPPORTED: gcc

// With -fnoopenmp-use-tls (and with Flang), libomp keeps the threadprivate
// copies itself. A root's hard pause unregisters only that root, as the initial
// thread keeps the runtime: the pause must destroy the root's copy, on the
// root, and the root, registered again when it uses OpenMP, must get a new one,
// which is destroyed when the thread ends. (A native thread-local copy belongs
// to the thread, not to the runtime: no native RUN line.)
//
// The root's use of OpenMP after its own hard pause needs a runtime that
// forgets the root's gtid at the pause (llvm-23.1.8 stops with an assertion in
// __kmp_unregister_root_current_thread when the thread ends).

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

// Not inlined: Clang asks for the gtid once per function, and a hard pause
// leaves the gtid of the function that paused stale.
__attribute__((noinline)) static int exchange(int value) {
  int found = tp.value;
  tp.value = value;
  return found;
}

int main() {
  omp_set_dynamic(0);
  exchange(5); // registers the initial thread, whose copy is tp itself
  const int built = constructed.load();

  int before_pause = 0, after_pause = 0, destroyed_by_pause = 0, status = 0;
  std::thread([&] {
    before_pause = exchange(8);
    const int destroyed_before = destroyed.load();
    status = omp_pause_resource_all(omp_pause_hard);
    destroyed_by_pause = destroyed.load() - destroyed_before;
    after_pause = exchange(9);
  }).join();
  check(before_pause == -1, "the root's copy", before_pause, -1);
  check(status == 0, "the root's hard pause", status, 0);
  check(destroyed_by_pause == 1, "destructions by the root's hard pause",
        destroyed_by_pause, 1);
  check(after_pause == -1, "the root's copy after its hard pause", after_pause,
        -1);
  check(constructed.load() - built == 2, "constructions for the two copies",
        constructed.load() - built, 2);
  check(destroyed.load() == 2, "destructions after the root ended",
        destroyed.load(), 2);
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
