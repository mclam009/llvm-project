// libomp's device routines in a program whose references bind to libomp, not
// to libomptarget: on macOS a program linked without -lomptarget before -lomp,
// or one that loads an offloading library. libomp answers them through
// libomptarget, which it does not link (the two-level namespace: RTLD_NEXT
// does not reach it), or keeps the ICV that libomptarget reads (the default
// device). The routines are called through libomp's own image; elsewhere the
// test checks the default device only, as the lookup depends on the load order.
//
// RUN: %libomptarget-compile-generic
// RUN: env OMP_TARGET_OFFLOAD=MANDATORY %libomptarget-run-generic \
// RUN:   | %fcheck-generic
// REQUIRES: gpu

#include <dlfcn.h>
#include <omp.h>
#include <stdint.h>
#include <stdio.h>

#ifdef __APPLE__
// libomp's definition of name, looked up in libomp's image.
static void *libomp_symbol(const char *name) {
  Dl_info omp, found;
  if (!dladdr((void *)&omp_get_thread_num, &omp))
    return NULL;
  void *handle = dlopen(omp.dli_fname, RTLD_LAZY | RTLD_NOLOAD);
  if (!handle)
    return NULL;
  void *symbol = dlsym(handle, name);
  dlclose(handle);
  if (!symbol || !dladdr(symbol, &found) || found.dli_fbase != omp.dli_fbase)
    return NULL;
  return symbol;
}

static int check_libomp(void) {
  int (*num_devices)(void) =
      (int (*)(void))libomp_symbol("omp_get_num_devices");
  int (*initial_device)(void) =
      (int (*)(void))libomp_symbol("omp_get_initial_device");
  intptr_t (*interop_int)(omp_interop_t, omp_interop_property_t, int *) =
      (intptr_t(*)(omp_interop_t, omp_interop_property_t, int *))libomp_symbol(
          "omp_get_interop_int");
  if (!num_devices || !initial_device || !interop_int) {
    printf("libomp routines not found\n");
    return 0;
  }
  int ok = 1;
  if (num_devices() != omp_get_num_devices()) {
    printf("libomp num_devices %d, libomptarget %d\n", num_devices(),
           omp_get_num_devices());
    ok = 0;
  }
  if (initial_device() != omp_get_initial_device()) {
    printf("libomp initial_device %d, libomptarget %d\n", initial_device(),
           omp_get_initial_device());
    ok = 0;
  }
  omp_interop_t obj = omp_interop_none;
#pragma omp interop init(targetsync : obj)
  int err = 0, mine = 0;
  intptr_t want = omp_get_interop_int(obj, omp_ipr_fr_id, &err);
  intptr_t got = interop_int(obj, omp_ipr_fr_id, &mine);
  if (got != want || mine != err) {
    printf("libomp interop fr_id %ld (%d), libomptarget %ld (%d)\n", (long)got,
           mine, (long)want, err);
    ok = 0;
  }
#pragma omp interop destroy(obj)
  return ok;
}
#else
static int check_libomp(void) { return 1; }
#endif

int main(void) {
  // CHECK: libomp routines ok
  if (check_libomp())
    printf("libomp routines ok\n");

  int initial = omp_get_initial_device(), on_host = -1;
  omp_set_default_device(initial);
  if (omp_get_default_device() != initial)
    printf("default device %d, set to %d\n", omp_get_default_device(), initial);
#pragma omp target map(from : on_host)
  on_host = omp_is_initial_device();
  // CHECK: default device initial: on host 1
  printf("default device initial: on host %d\n", on_host);

  omp_set_default_device(0);
  if (omp_get_default_device() != 0)
    printf("default device %d, set to 0\n", omp_get_default_device());
#pragma omp target map(from : on_host)
  on_host = omp_is_initial_device();
  // CHECK: default device 0: on host 0
  printf("default device 0: on host %d\n", on_host);
  return 0;
}
