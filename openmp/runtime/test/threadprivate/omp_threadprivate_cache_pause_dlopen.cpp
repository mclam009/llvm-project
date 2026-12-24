// RUN: %clangXX %flags -std=c++17 -DLIBRARY -shared -fPIC %s -o %t.lib.so
// RUN: %clangXX %openmp_flags %flags -std=c++17 -DPLUGIN -shared -fPIC %s \
// RUN:   -o %t.plugin.so %t.lib.so
// RUN: %libomp-cxx-compile -fnoopenmp-use-tls %t.lib.so %if linux %{ -ldl %}
// RUN: %libomp-run %t.plugin.so
// -fnoopenmp-use-tls is Clang's; dlopen() is POSIX's.
// REQUIRES: linux || darwin
// UNSUPPORTED: gcc

// With -fnoopenmp-use-tls, libomp keeps the threadprivate copies itself, in a
// cache for each variable, and must find out at the end of the runtime whether
// the image that holds the compiler's pointer to a cache is still loaded
// before it clears the pointer. Here a hard pause ends the runtime while
// another thread is inside dlopen, whose constructor makes its first OpenMP
// call and so waits for the runtime's locks that the pause holds: libomp must
// not ask the loader in a way that waits for that dlopen. glibc's dlopen holds
// the loader's lock while it runs constructors, and its dladdr waits for that
// lock, so a dladdr then deadlocks; its dl_iterate_phdr does not wait, and nor
// does macOS's dladdr.
//
// The hard pause ends the workers, which destroy their copies of the variable
// (counted) with the runtime's locks held; the first destructor has the other
// thread load the plugin and waits until its constructor runs. The plugin's
// OpenMP call then waits for the pause, and the pause's end of the runtime runs
// while the other thread is inside dlopen. SIGALRM ends a deadlocked run.

#if defined(LIBRARY)

#include <atomic>

std::atomic<int> plugin_ctor_runs{0};

extern "C" void plugin_ctor_entered() { plugin_ctor_runs.store(1); }

#elif defined(PLUGIN)

#include <omp.h>

extern "C" void plugin_ctor_entered();

int plugin_threads = -1;

// The first OpenMP call on the thread that loads the plugin.
__attribute__((constructor)) static void plugin_ctor() {
  plugin_ctor_entered();
  plugin_threads = omp_get_max_threads();
}

#else // the executable

#include <omp.h>

#include <atomic>
#include <chrono>
#include <csignal>
#include <cstdio>
#include <cstring>
#include <thread>

#include <dlfcn.h>
#include <unistd.h>

#define N 4

extern std::atomic<int> plugin_ctor_runs;

static std::atomic<int> armed{0}, load_plugin{0}, quit{0};

static void wait_for(std::atomic<int> &flag) {
  while (!flag.load() && !quit.load())
    std::this_thread::sleep_for(std::chrono::milliseconds(1));
}

struct counted {
  counted() : value(-1) {}
  ~counted() {
    // A worker's copy, which the pause destroys with the runtime's locks held.
    if (armed.exchange(0)) {
      load_plugin.store(1);
      wait_for(plugin_ctor_runs);
    }
  }
  int value;
};

counted tp;
#pragma omp threadprivate(tp)

__attribute__((noinline)) static int workers_sum(int store) {
  int sum = 0;
#pragma omp parallel num_threads(N) reduction(+ : sum)
  {
    if (omp_get_thread_num() != 0)
      sum += tp.value;
    tp.value = store;
  }
  return sum;
}

static void on_alarm(int) {
  const char message[] = "failed: deadlock (no progress in 30 s)\n";
  (void)write(2, message, sizeof(message) - 1);
  _exit(1);
}

static int failures;

static void check(int found, int expected, const char *what) {
  if (found != expected) {
    std::printf("failed: %s: found %d, expected %d\n", what, found, expected);
    ++failures;
  }
}

int main(int argc, char **argv) {
  if (argc < 2) {
    std::printf("usage: %s PLUGIN\n", argv[0]);
    return 2;
  }
  std::signal(SIGALRM, on_alarm);
  alarm(30);
  omp_set_dynamic(0);
  check(workers_sum(100), -(N - 1), "the workers' copies, first");
  void *plugin = nullptr;
  const char *error = "not loaded";
  std::thread opener([&] {
    wait_for(load_plugin);
    if (!quit.load() && !(plugin = dlopen(argv[1], RTLD_NOW | RTLD_LOCAL)))
      error = dlerror();
  });
  armed.store(1);
  check(omp_pause_resource_all(omp_pause_hard), 0, "the hard pause");
  check(armed.load(), 0, "a worker's copy destroyed in the pause");
  quit.store(1);
  opener.join();
  if (!plugin) {
    std::printf("failed: dlopen: %s\n", error);
    return 1;
  }
  check(workers_sum(200), -(N - 1), "after the pause: new copies");
  if (failures)
    return 1;
  std::printf("passed\n");
  return 0;
}

#endif
