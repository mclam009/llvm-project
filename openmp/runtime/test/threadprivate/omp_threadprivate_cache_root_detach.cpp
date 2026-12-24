// RUN: %libomp-cxx-compile -fnoopenmp-use-tls && %libomp-run
// -fnoopenmp-use-tls is Clang's.
// UNSUPPORTED: gcc

// With -fnoopenmp-use-tls (and with Flang), libomp keeps the threadprivate
// copies itself and destroys a root thread's copies when the root ends. A root
// that ends while one of its tasks still depends on a detached task waits, at
// its end, for the detached task to be fulfilled, and then runs the dependent
// task itself. That task must find the root's copy alive, and the copy must be
// destroyed after it, once. (A native thread-local copy is destroyed by the
// thread's exit in no fixed order with libomp's end of the thread.)

#include <omp.h>

#include <atomic>
#include <chrono>
#include <cstdio>
#include <thread>

static std::atomic<int> constructed{0};
static std::atomic<int> destroyed{0};

struct counted {
  counted() { constructed.fetch_add(1); }
  counted(const counted &other) : value(other.value) {
    constructed.fetch_add(1);
  }
  ~counted() {
    alive = 0;
    destroyed.fetch_add(1);
  }
  int value = -1;
  int alive = 1;
};

counted tp;
#pragma omp threadprivate(tp)

static int dependence; // only its address matters
static omp_event_handle_t event;
static std::atomic<bool> event_ready{false};
static std::atomic<int> ran{0};
static int found_value, found_alive, destroyed_when_ran;
static std::thread::id ran_on;

static int failures;

static void check(bool ok, const char *what, int found, int expected) {
  if (!ok) {
    std::printf("failed: %s: found %d, expected %d\n", what, found, expected);
    ++failures;
  }
}

int main() {
  omp_set_dynamic(0);
  tp.value = 5; // registers the initial thread, whose copy is tp itself
  const int built = constructed.load();

  std::thread root([] {
    tp.value = 7;
    omp_event_handle_t ev;
#pragma omp task detach(ev) depend(out : dependence)
    {
    }
#pragma omp task depend(in : dependence)
    {
      found_value = tp.value;
      found_alive = tp.alive;
      destroyed_when_ran = destroyed.load();
      ran_on = std::this_thread::get_id();
      ran.fetch_add(1);
    }
    event = ev;
    event_ready.store(true);
    // The root has no task scheduling point left: the dependent task runs at
    // the root's end, after omp_fulfill_event.
  });
  const std::thread::id root_id = root.get_id();
  while (!event_ready.load())
    std::this_thread::yield();
  // Not needed for the order, but fulfil the event while the root waits.
  std::this_thread::sleep_for(std::chrono::milliseconds(100));
  omp_fulfill_event(event);
  root.join();

  check(ran.load() == 1, "runs of the dependent task", ran.load(), 1);
  check(ran_on == root_id, "the dependent task ran on the root", 0, 1);
  check(found_value == 7, "the root's value in the dependent task", found_value,
        7);
  check(found_alive == 1, "the root's copy was alive in the dependent task",
        found_alive, 1);
  check(destroyed_when_ran == 0, "destructions before the dependent task",
        destroyed_when_ran, 0);
  check(constructed.load() - built == 1, "constructions for the root",
        constructed.load() - built, 1);
  check(destroyed.load() == 1, "destructions after the root ended",
        destroyed.load(), 1);

  if (failures) {
    std::printf("failed: %d checks\n", failures);
    return 1;
  }
  std::printf("passed\n");
  return 0;
}
