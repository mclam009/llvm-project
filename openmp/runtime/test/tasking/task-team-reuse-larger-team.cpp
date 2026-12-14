// RUN: %libomp-cxx-compile-and-run
//
// Workers of a small team that executed tasks can still be reading its task
// team in the next fork barrier when a larger team reaches its first barrier.
// That barrier must not reinitialize the task team for the larger team before
// those workers have arrived: they would combine the new team size with the
// small team's thread data and read past its end.
// https://github.com/llvm/llvm-project/issues/176451

#include <atomic>
#include <chrono>
#include <condition_variable>
#include <cstdio>
#include <cstdlib>
#include <mutex>
#include <omp.h>
#include <thread>

constexpr int num_roots = 4;
constexpr int num_pairs = 1000;
constexpr int small_team = 2;
constexpr int large_team = 8;

static void spin_for(std::chrono::microseconds duration) {
  auto end = std::chrono::steady_clock::now() + duration;
  while (std::chrono::steady_clock::now() < end) {
  }
}

static void run_pairs() {
  for (int pair = 0; pair < num_pairs; ++pair) {
    std::atomic<int> tasks{0};
#pragma omp parallel num_threads(small_team) shared(tasks)
    {
#pragma omp task shared(tasks)
      tasks.fetch_add(1, std::memory_order_relaxed);
      // Keep the worker spinning in the fork barrier on this task team.
      if (omp_get_thread_num() == 0)
        spin_for(std::chrono::microseconds(50));
    }
    std::atomic<int> arrived{0};
#pragma omp parallel num_threads(large_team) shared(arrived)
    {
#pragma omp barrier
      arrived.fetch_add(1, std::memory_order_relaxed);
    }
    if (tasks.load() != small_team || arrived.load() != large_team) {
      std::fprintf(stderr, "pair %d: %d tasks, %d threads\n", pair,
                   tasks.load(), arrived.load());
      std::abort();
    }
  }
}

int main() {
  omp_set_dynamic(0);
  std::mutex mutex;
  std::condition_variable done;
  bool finished = false;
  std::thread watchdog([&] {
    std::unique_lock<std::mutex> lock(mutex);
    if (!done.wait_for(lock, std::chrono::seconds(60),
                       [&] { return finished; })) {
      std::fprintf(stderr, "timed out\n");
      std::abort();
    }
  });
  std::thread roots[num_roots];
  for (auto &root : roots)
    root = std::thread(run_pairs);
  for (auto &root : roots)
    root.join();
  {
    std::lock_guard<std::mutex> lock(mutex);
    finished = true;
  }
  done.notify_one();
  watchdog.join();
  std::puts("passed");
  return EXIT_SUCCESS;
}
