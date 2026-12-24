// RUN: %clangXX %openmp_flags %flags -std=c++17 -fnoopenmp-use-tls -DLIBRARY \
// RUN:   -shared -fPIC %s -o %t.lib.so
// RUN: %libomp-cxx-compile -fnoopenmp-use-tls %t.lib.so
// RUN: %libomp-run fork
// After a hard pause, a cache pointer left behind points into a freed cache,
// which an allocator that unmaps (Guard Malloc) or fills freed memory catches.
// RUN: %if darwin %{ env DYLD_INSERT_LIBRARIES=/usr/lib/libgmalloc.dylib %} \
// RUN:   %else %{ env MALLOC_PERTURB_=85 %} %libomp-run pause
// RUN: env KMP_DEVICE_THREAD_LIMIT=8 %libomp-run resize
// -fnoopenmp-use-tls is Clang's; fork() is POSIX's.
// REQUIRES: linux || darwin
// UNSUPPORTED: gcc

// With -fnoopenmp-use-tls (and with Flang), libomp keeps the threadprivate
// copies itself, in a cache for each variable, with one slot per gtid, to which
// the compiler keeps a pointer in each image that uses the variable. Here the
// variable is defined in a shared library and also used by the executable: the
// two images share one cache through two pointers, which libomp must clear
// when a forked child starts its runtime again and when a hard pause frees the
// cache, and must move to a larger cache, when more threads are alive than the
// cache has slots for (KMP_DEVICE_THREAD_LIMIT=8 starts with 8). The
// executable uses the variable first, so that its pointer is not the last one
// that libomp was given.

#include <omp.h>

#include <cstdio>

struct counted {
  counted() : value(-1) {}
  int value;
};

#ifdef LIBRARY

counted tp;
#pragma omp threadprivate(tp)

// The sum of what ranks 1..N-1 of a team find; then each stores `store`.
extern "C" __attribute__((noinline)) int lib_workers_sum(int n, int store) {
  int sum = 0;
#pragma omp parallel num_threads(n) reduction(+ : sum)
  {
    if (omp_get_thread_num() != 0)
      sum += tp.value;
    tp.value = store;
  }
  return sum;
}

extern "C" __attribute__((noinline)) int lib_value() { return tp.value; }

#else // the executable

#include <atomic>
#include <thread>
#include <vector>

#include <sys/wait.h>
#include <unistd.h>

extern counted tp;
#pragma omp threadprivate(tp)

extern "C" int lib_workers_sum(int n, int store);
extern "C" int lib_value();

#define N 4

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

// What the workers of a team find, through each image, after libomp started
// again: new copies through the executable, and then the same copies through
// the library.
static void check_new_copies(const char *when) {
  char what[96];
  std::snprintf(what, sizeof what, "%s: the executable's workers", when);
  check(exe_workers_sum(300), -(N - 1), what);
  std::snprintf(what, sizeof what, "%s: the library's workers", when);
  check(lib_workers_sum(N, 400), 300 * (N - 1), what);
}

static int test_fork() {
  const pid_t child = fork();
  if (child == 0) {
    check_new_copies("child");
    std::fflush(stdout);
    _exit(failures ? 1 : 0);
  }
  int status = -1;
  waitpid(child, &status, 0);
  check(WIFEXITED(status) ? WEXITSTATUS(status) : -1, 0,
        "parent: the child's exit status");
  // The parent's copies are unchanged.
  check(exe_workers_sum(500), 200 * (N - 1),
        "parent: the executable's workers");
  return finish();
}

static int test_pause() {
  check(omp_pause_resource_all(omp_pause_hard), 0, "the hard pause");
  check_new_copies("after the pause");
  return finish();
}

// 12 root threads alive at once: the caches are replaced by larger ones, and
// each root must find a copy of its own through both images.
static int test_resize() {
  const int roots = 12;
  std::atomic<int> registered{0}, stored{0};
  std::vector<int> first(roots), own(roots), through_library(roots);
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
      through_library[i] = lib_value();
    });
  for (std::thread &thread : threads)
    thread.join();
  for (int i = 0; i < roots; ++i) {
    check(first[i], -1, "a root's new copy, through the executable");
    check(own[i], 1000 + i, "a root's own value, through the executable");
    check(through_library[i], 1000 + i, "a root's value, through the library");
  }
  return finish();
}

int main(int argc, char **argv) {
  omp_set_dynamic(0);
  tp.value = 5; // the initial thread's copy is tp itself
  // The executable's pointer first, then the library's.
  check(exe_workers_sum(100), -(N - 1), "the executable's workers, first");
  check(lib_workers_sum(N, 200), 100 * (N - 1),
        "the library's workers, which share the executable's copies");
  std::fflush(stdout);
  const char *test = argc > 1 ? argv[1] : "";
  if (test[0] == 'f')
    return test_fork();
  if (test[0] == 'p')
    return test_pause();
  if (test[0] == 'r')
    return test_resize();
  std::printf("usage: %s fork|pause|resize\n", argv[0]);
  return 2;
}

#endif
