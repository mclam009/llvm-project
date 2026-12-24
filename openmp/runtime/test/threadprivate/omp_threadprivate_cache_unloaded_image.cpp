// RUN: %clangXX %openmp_flags %flags -std=c++17 -fnoopenmp-use-tls -DLIBRARY \
// RUN:   -shared -fPIC %s -o %t.lib.so
// RUN: %clangXX %openmp_flags %flags -std=c++17 -fnoopenmp-use-tls -DPLUGIN \
// RUN:   -shared -fPIC %s -o %t.plugin.so %t.lib.so
// RUN: %libomp-cxx-compile -fnoopenmp-use-tls %t.lib.so %if linux %{ -ldl %}
// RUN: %libomp-run %t.plugin.so plugin-first exit
// RUN: %libomp-run %t.plugin.so plugin-last exit
// RUN: %libomp-run %t.plugin.so plugin-first pause
// RUN: %libomp-run %t.plugin.so plugin-last pause
// RUN: %libomp-run %t.plugin.so plugin-first fork
// RUN: %libomp-run %t.plugin.so plugin-last fork
// RUN: env KMP_DEVICE_THREAD_LIMIT=8 \
// RUN:   %libomp-run %t.plugin.so plugin-first resize
// RUN: env KMP_DEVICE_THREAD_LIMIT=8 \
// RUN:   %libomp-run %t.plugin.so plugin-last resize
// -fnoopenmp-use-tls is Clang's; dlopen() and fork() are POSIX's.
// REQUIRES: linux || darwin
// UNSUPPORTED: gcc

// With -fnoopenmp-use-tls, libomp keeps the threadprivate copies itself, in a
// cache for each variable, to which the compiler keeps a pointer in each image
// that uses the variable. Here a plugin, loaded with dlopen, uses a variable
// that the executable uses too (it is defined in a third image, a shared
// library), and is unloaded with dlclose: its pointer, which libomp was given
// first (plugin-first) or last (plugin-last), is then gone with it. libomp must
// not read or write it when the library ends at exit, at a hard pause, in a
// forked child and when it resizes the cache (KMP_DEVICE_THREAD_LIMIT=8 starts
// with 8 slots; 12 root threads are alive at once), and must still clear and
// move the executable's.

#include <omp.h>

#include <cstdio>

struct counted {
  counted() : value(-1) {}
  int value;
};

#define N 4

#if defined(LIBRARY)

counted tp;
#pragma omp threadprivate(tp)

#elif defined(PLUGIN)

extern counted tp;
#pragma omp threadprivate(tp)

// The sum of what ranks 1..N-1 of a team find; then each stores `store`.
extern "C" int plugin_workers_sum(int store) {
  int sum = 0;
#pragma omp parallel num_threads(N) reduction(+ : sum)
  {
    if (omp_get_thread_num() != 0)
      sum += tp.value;
    tp.value = store;
  }
  return sum;
}

#else // the executable

#include <atomic>
#include <cstring>
#include <thread>
#include <vector>

#include <dlfcn.h>
#include <sys/wait.h>
#include <unistd.h>

extern counted tp;
#pragma omp threadprivate(tp)

__attribute__((noinline)) static int exe_workers_sum(int store) {
  int sum = 0;
#pragma omp parallel num_threads(N) reduction(+ : sum)
  {
    if (omp_get_thread_num() != 0)
      sum += tp.value;
    tp.value = store;
  }
  return sum;
}

__attribute__((noinline)) static int exe_exchange(int store) {
  const int found = tp.value;
  tp.value = store;
  return found;
}

__attribute__((noinline)) static int exe_value() { return tp.value; }

static int failures;

static void check(int found, int expected, const char *what) {
  if (found != expected) {
    std::printf("failed: %s: found %d, expected %d\n", what, found, expected);
    std::fflush(stdout);
    ++failures;
  }
}

static int finish() {
  if (failures) {
    std::printf("failed: %d checks\n", failures);
    return 1;
  }
  std::printf("passed\n");
  return 0;
}

static int test_fork() {
  const pid_t child = fork();
  if (child == 0) {
    check(exe_workers_sum(300), -(N - 1), "child: new copies");
    std::fflush(stdout);
    _exit(failures ? 1 : 0);
  }
  int status = -1;
  waitpid(child, &status, 0);
  check(WIFEXITED(status) ? WEXITSTATUS(status) : -1, 0,
        "parent: the child's exit status");
  check(exe_workers_sum(500), 200 * (N - 1), "parent: the copies are kept");
  return finish();
}

static int test_pause() {
  check(omp_pause_resource_all(omp_pause_hard), 0, "the hard pause");
  check(exe_workers_sum(300), -(N - 1), "after the pause: new copies");
  return finish();
}

static int test_resize() {
  const int roots = 12;
  std::atomic<int> registered{0}, stored{0};
  std::vector<int> first(roots), own(roots);
  std::vector<std::thread> threads;
  for (int i = 0; i < roots; ++i)
    threads.emplace_back([&, i] {
      (void)omp_get_thread_num(); // registers the root
      registered.fetch_add(1);
      while (registered.load() < roots)
        std::this_thread::yield();
      first[i] = exe_exchange(1000 + i);
      stored.fetch_add(1);
      while (stored.load() < roots)
        std::this_thread::yield();
      own[i] = exe_value();
    });
  for (std::thread &thread : threads)
    thread.join();
  for (int i = 0; i < roots; ++i) {
    check(first[i], -1, "a root's new copy");
    check(own[i], 1000 + i, "a root's own value");
  }
  return finish();
}

int main(int argc, char **argv) {
  if (argc < 4) {
    std::printf("usage: %s PLUGIN plugin-first|plugin-last "
                "exit|pause|fork|resize\n",
                argv[0]);
    return 2;
  }
  omp_set_dynamic(0);
  void *plugin = dlopen(argv[1], RTLD_NOW | RTLD_LOCAL);
  if (!plugin) {
    std::printf("failed: dlopen: %s\n", dlerror());
    return 1;
  }
  auto plugin_workers_sum = (int (*)(int))dlsym(plugin, "plugin_workers_sum");
  if (!plugin_workers_sum) {
    std::printf("failed: dlsym: %s\n", dlerror());
    return 1;
  }
  // Both images' pointers; the workers of the second image find the copies
  // that the first stored.
  if (std::strcmp(argv[2], "plugin-first") == 0) {
    check(plugin_workers_sum(100), -(N - 1), "the plugin's workers, first");
    check(exe_workers_sum(200), 100 * (N - 1), "the executable's workers");
  } else {
    check(exe_workers_sum(100), -(N - 1), "the executable's workers, first");
    check(plugin_workers_sum(200), 100 * (N - 1), "the plugin's workers");
  }
  check(dlclose(plugin), 0, "dlclose");
  void *still = dlopen(argv[1], RTLD_NOW | RTLD_NOLOAD);
  check(still != NULL, 0, "the plugin is unloaded");
  if (still)
    dlclose(still);
  std::fflush(stdout);
  switch (argv[3][0]) {
  case 'e': // the library's end at exit
    return finish();
  case 'p':
    return test_pause();
  case 'f':
    return test_fork();
  case 'r':
    return test_resize();
  }
  std::printf("failed: unknown test %s\n", argv[3]);
  return 1;
}

#endif
