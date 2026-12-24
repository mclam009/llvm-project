// RUN: %clangXX %openmp_flags %flags -std=c++17 -fnoopenmp-use-tls -DLIBRARY \
// RUN:   -shared -fPIC %s -o %t.lib.so
// RUN: %clangXX %openmp_flags %flags -std=c++17 -fnoopenmp-use-tls -DPLUGIN \
// RUN:   -shared -fPIC %s -o %t.plugin.so %t.lib.so
// RUN: %libomp-cxx-compile -fnoopenmp-use-tls %t.lib.so %if linux %{ -ldl %}
// RUN: %libomp-run %t.plugin.so unload
// RUN: %libomp-run %t.plugin.so reload
// -fnoopenmp-use-tls is Clang's; dlopen() is POSIX's.
// REQUIRES: linux || darwin
// UNSUPPORTED: gcc

// With -fnoopenmp-use-tls, libomp keeps the threadprivate copies itself, in a
// cache for each variable, to which the compiler keeps a pointer in each image
// that uses the variable; the end of the runtime clears the pointers of the
// images that are still loaded. Here a plugin, loaded with dlopen, uses a
// variable that the executable uses too (it is defined in a third image, a
// shared library), and a hard pause ends the runtime. The pause ends the
// workers, which destroy their copies of another variable (closer) before
// libomp clears the pointers, and the first destructor changes what is loaded:
// - unload: it unloads the plugin with dlclose. libomp must then not read or
//   write the plugin's pointer, which is gone with it.
// - reload: the plugin was unloaded before the pause, and the destructor loads
//   it again and uses the variable, which gives libomp the new image's pointer
//   at the same address as the old one if the loader places the plugin where
//   it was, as it usually does. libomp must clear that pointer, as the cache is
//   freed.
// Both then check that the threads find new copies after the pause.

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

// The calling thread's copy, found through the plugin's pointer.
extern "C" counted *plugin_copy() { return &tp; }

#else // the executable

#include <atomic>
#include <cstring>

#include <dlfcn.h>

extern counted tp;
#pragma omp threadprivate(tp)

static const char *plugin_path;
static std::atomic<int> armed{0};
// unload: the plugin, and what dlclose returned in the pause.
static void *plugin_to_unload;
static int unloaded_in_pause = -1;
// reload: the plugin, loaded again in the pause, and its pointer once used.
static void *plugin_reloaded;
static void **pointer_in_pause;

// An image's pointer to the cache of tp, which Clang names after the variable.
static void ***compiler_pointer(void *image) {
  return (void ***)dlsym(image, "tp.cache.");
}

struct closer {
  ~closer() {
    // A worker's copy, which the pause destroys before libomp clears the
    // compiler's pointers.
    if (!armed.exchange(0))
      return;
    if (plugin_to_unload) {
      unloaded_in_pause = dlclose(plugin_to_unload);
      return;
    }
    plugin_reloaded = dlopen(plugin_path, RTLD_NOW | RTLD_LOCAL);
    if (!plugin_reloaded)
      return;
    auto plugin_copy = (counted * (*)()) dlsym(plugin_reloaded, "plugin_copy");
    void ***pointer = compiler_pointer(plugin_reloaded);
    if (plugin_copy && pointer) {
      (void)plugin_copy();
      pointer_in_pause = *pointer;
    }
  }
  int used = 0;
};

closer cl;
#pragma omp threadprivate(cl)

__attribute__((noinline)) static int exe_workers_sum(int store) {
  int sum = 0;
#pragma omp parallel num_threads(N) reduction(+ : sum)
  {
    cl.used = 1; // each worker has a copy, which the pause destroys
    if (omp_get_thread_num() != 0)
      sum += tp.value;
    tp.value = store;
  }
  return sum;
}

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

int main(int argc, char **argv) {
  if (argc < 3) {
    std::printf("usage: %s PLUGIN unload|reload\n", argv[0]);
    return 2;
  }
  plugin_path = argv[1];
  const bool unload = std::strcmp(argv[2], "unload") == 0;
  omp_set_dynamic(0);
  void *plugin = dlopen(plugin_path, RTLD_NOW | RTLD_LOCAL);
  if (!plugin) {
    std::printf("failed: dlopen: %s\n", dlerror());
    return 1;
  }
  auto plugin_workers_sum = (int (*)(int))dlsym(plugin, "plugin_workers_sum");
  void ***first_pointer = compiler_pointer(plugin);
  if (!plugin_workers_sum || !first_pointer) {
    std::printf("failed: dlsym: %s\n", dlerror());
    return 1;
  }
  check(exe_workers_sum(100), -(N - 1), "the executable's workers, first");
  check(plugin_workers_sum(200), 100 * (N - 1), "the plugin's workers");
  if (unload) {
    plugin_to_unload = plugin;
  } else {
    check(dlclose(plugin), 0, "dlclose before the pause");
    void *still = dlopen(plugin_path, RTLD_NOW | RTLD_NOLOAD);
    check(still != NULL, 0, "the plugin is unloaded before the pause");
    if (still)
      dlclose(still);
  }
  std::fflush(stdout);
  armed.store(1);
  check(omp_pause_resource_all(omp_pause_hard), 0, "the hard pause");
  check(armed.load(), 0, "a worker's copy destroyed in the pause");
  if (unload) {
    check(unloaded_in_pause, 0, "dlclose in the pause");
    void *still = dlopen(plugin_path, RTLD_NOW | RTLD_NOLOAD);
    check(still != NULL, 0, "the plugin is unloaded");
    if (still)
      dlclose(still);
    check(exe_workers_sum(300), -(N - 1), "after the pause: new copies");
    return finish();
  }
  if (!plugin_reloaded) {
    std::printf("failed: dlopen in the pause: %s\n", dlerror());
    return 1;
  }
  void ***pointer = compiler_pointer(plugin_reloaded);
  if (!pointer) {
    std::printf("failed: dlsym after the pause: %s\n", dlerror());
    return 1;
  }
  check(pointer_in_pause != NULL, 1, "the plugin's pointer, used in the pause");
  if (pointer != first_pointer)
    std::printf("note: the plugin was loaded again elsewhere\n");
  check(*pointer != NULL, 0, "after the pause: the plugin's pointer cleared");
  plugin_workers_sum =
      (int (*)(int))dlsym(plugin_reloaded, "plugin_workers_sum");
  check(plugin_workers_sum(300), -(N - 1), "after the pause: new copies");
  check(exe_workers_sum(400), 300 * (N - 1),
        "after the pause: the plugin's copies");
  return finish();
}

#endif
