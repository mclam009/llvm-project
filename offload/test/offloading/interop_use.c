// '#pragma omp interop use(obj)' waits for the stream of a targetsync object,
// and destroy releases it. The CUDA plugin did not implement the barrier that
// use needs, so every use was fatal ("sync_barrier not supported"). A use after
// work was queued on the stream returns after that work has finished, also on a
// thread other than the one that made the object.
//
// RUN: %libomptarget-compile-generic -ldl
// RUN: env OMP_TARGET_OFFLOAD=MANDATORY %libomptarget-run-generic \
// RUN:   | %fcheck-generic
//
// The other plugins make no targetsync objects (AMDGPU and the host plugin
// select tgt_fr_none), as in interop.c. The work queued on the stream itself is
// a memset of the CUDA driver (CuMetal on macOS), which the plugin has loaded;
// only a Level Zero object skips that part. dlsym needs libdl before glibc
// 2.34, and RTLD_DEFAULT needs _GNU_SOURCE with glibc.
// XFAIL: !(intelgpu || nvidiagpu)

#define _GNU_SOURCE
#include <dlfcn.h>
#include <omp.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>

// cuMemsetD32Async(CUdeviceptr, unsigned int, size_t, CUstream)
typedef int (*memset32_t)(unsigned long long, unsigned int, size_t, void *);
// cuStreamQuery(CUstream): CUDA_SUCCESS (0) when the work queued on the stream
// has finished, CUDA_ERROR_NOT_READY (600) while it runs
typedef int (*query_t)(void *);

enum { N = 1 << 22 };

// Queues a memset of N words of the device buffer buf to value on stream.
static int queue_memset(void *buf, unsigned value, void *stream) {
  memset32_t memset32 = (memset32_t)dlsym(RTLD_DEFAULT, "cuMemsetD32Async");
  if (!memset32)
    return -1;
  return memset32((unsigned long long)(uintptr_t)buf, value, N, stream);
}

// The number of words of the device buffer buf that are not value.
static int count_other(void *buf, unsigned value, int dev) {
  unsigned *host = malloc(N * sizeof(unsigned));
  if (!host || omp_target_memcpy(host, buf, N * sizeof(unsigned), 0, 0,
                                 omp_get_initial_device(), dev)) {
    free(host);
    return -1;
  }
  int other = 0;
  for (int i = 0; i < N; ++i)
    other += host[i] != value;
  free(host);
  return other;
}

int main(void) {
  setvbuf(stdout, NULL, _IONBF, 0);
  int dev = omp_get_default_device();

  omp_interop_t obj = omp_interop_none;
#pragma omp interop init(targetsync : obj) device(dev)
  // CHECK: init object
  printf("init %s\n", obj != omp_interop_none ? "object" : "none");

  int rc = -1;
  void *stream = omp_get_interop_ptr(obj, omp_ipr_targetsync, &rc);
  // CHECK: stream 1 0
  printf("stream %d %d\n", stream != NULL, rc);

  // use with nothing queued, and again
#pragma omp interop use(obj)
#pragma omp interop use(obj)
  // CHECK: use done
  printf("use done\n");

  // with work queued on the stream itself: the use returns after it, so the
  // stream is idle when it returns and the buffer is set
  // CHECK: queued {{0, stream query 0, 0 words left|skipped: Level Zero}}
  if (omp_get_interop_int(obj, omp_ipr_fr_id, NULL) == omp_ifr_level_zero) {
    printf("queued skipped: Level Zero\n");
  } else {
    void *buf = omp_target_alloc(N * sizeof(unsigned), dev);
    query_t query = (query_t)dlsym(RTLD_DEFAULT, "cuStreamQuery");
    int queued = query ? queue_memset(buf, 0x2a2a2a2a, stream) : -1;
#pragma omp interop use(obj)
    int busy = query ? query(stream) : -1;
    printf("queued %d, stream query %d, %d words left\n", queued, busy,
           count_other(buf, 0x2a2a2a2a, dev));
    omp_target_free(buf, dev);
  }

  // with a target construct in between
  int v = 1;
#pragma omp target map(tofrom : v)
  v += 41;
#pragma omp interop use(obj)
  // CHECK: after target 42
  printf("after target %d\n", v);

#pragma omp interop destroy(obj)
  // CHECK: destroyed
  printf("destroyed\n");

  // a second object on the same device, used with a dependence
  omp_interop_t second = omp_interop_none;
  int dep = 0;
#pragma omp interop init(targetsync : second) device(dev)
  int rc2 = -1;
  void *stream2 = omp_get_interop_ptr(second, omp_ipr_targetsync, &rc2);
#pragma omp interop use(second) depend(in : dep)
#pragma omp interop destroy(second) depend(in : dep)
  // CHECK: second 1 0
  printf("second %d %d\n", stream2 != NULL, rc2);

  // a use and a destroy on a worker thread, where the device's context is not
  // current: the barrier makes it current first
  omp_interop_t third = omp_interop_none;
#pragma omp interop init(targetsync : third) device(dev)
  int worker = 0;
#pragma omp parallel num_threads(2)
  if (omp_get_thread_num() == 1) {
#pragma omp interop use(third)
#pragma omp interop destroy(third)
    worker = 1;
  }
  // CHECK: worker 1
  printf("worker %d\n", worker);
  return 0;
}
