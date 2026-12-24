// RUN: %libomp-cxx-compile -fnoopenmp-use-tls && %libomp-run
// -fnoopenmp-use-tls is Clang's.
// UNSUPPORTED: gcc

// With -fnoopenmp-use-tls (and with Flang), libomp keeps the threadprivate
// copies itself and destroys a root thread's copies when the root ends, after
// it has waited for its detached tasks. Here the copy's destructor itself makes
// a detached task and a task that depends on it: the root must wait for those
// too, after its destructors, and run the dependent task itself once another
// thread fulfils the event, before it ends.

#include <omp.h>

#include <atomic>
#include <chrono>
#include <cstdio>
#include <thread>

static int dependence; // only its address matters
static omp_event_handle_t event;
static std::atomic<bool> event_ready{false};
static std::atomic<int> destructions{0};
static std::atomic<int> dependent_runs{0};
static std::thread::id dependent_on;

struct makes_tasks {
  int value = -1;
  ~makes_tasks() {
    if (value == 0)
      return; // the initial thread's, which is the original, at exit
    destructions.fetch_add(1);
    omp_event_handle_t ev;
#pragma omp task detach(ev) depend(out : dependence)
    {
    }
#pragma omp task depend(in : dependence)
    {
      dependent_on = std::this_thread::get_id();
      dependent_runs.fetch_add(1);
    }
    event = ev;
    event_ready.store(true);
  }
};

makes_tasks tp;
#pragma omp threadprivate(tp)

static int failures;

static void check(bool ok, const char *what, int found, int expected) {
  if (!ok) {
    std::printf("failed: %s: found %d, expected %d\n", what, found, expected);
    ++failures;
  }
}

int main() {
  tp.value = 0; // registers the initial thread, whose copy is tp itself
  std::thread root([] { tp.value = 7; });
  const std::thread::id root_id = root.get_id();
  // The root's end runs the destructor; give up after 30 seconds.
  const auto deadline =
      std::chrono::steady_clock::now() + std::chrono::seconds(30);
  while (!event_ready.load() && std::chrono::steady_clock::now() < deadline)
    std::this_thread::sleep_for(std::chrono::milliseconds(1));
  int before_fulfil = -1;
  if (event_ready.load()) {
    // Fulfil the event while the root waits for it.
    std::this_thread::sleep_for(std::chrono::milliseconds(100));
    before_fulfil = dependent_runs.load();
    omp_fulfill_event(event);
  }
  root.join();

  check(destructions.load() == 1, "destructions of the root's copy",
        destructions.load(), 1);
  check(before_fulfil == 0, "runs of the dependent task before the event",
        before_fulfil, 0);
  check(dependent_runs.load() == 1, "runs of the dependent task",
        dependent_runs.load(), 1);
  check(dependent_on == root_id, "the dependent task ran on the root", 0, 1);

  if (failures) {
    std::printf("failed: %d checks\n", failures);
    return 1;
  }
  std::printf("passed\n");
  return 0;
}
