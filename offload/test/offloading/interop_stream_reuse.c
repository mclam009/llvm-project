// A targetsync interop object of the CUDA plugin takes a stream of the
// device's pool, which destroying the object returns, once, after the work
// queued on it: the next object gets the same stream, two objects that live
// at the same time get two, and repeated init and destroy do not create a
// stream each (they did, as the stream was never returned).
//
// RUN: %libomptarget-compile-generic -ldl
// RUN: env OMP_TARGET_OFFLOAD=MANDATORY %libomptarget-run-generic \
// RUN:   | %fcheck-generic
//
// The work queued on the stream itself is a memset of the CUDA driver, which
// the plugin has loaded. dlsym needs libdl before glibc 2.34, and RTLD_DEFAULT
// needs _GNU_SOURCE with glibc.
// REQUIRES: nvidiagpu

#define _GNU_SOURCE
#include <dlfcn.h>
#include <omp.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>

// cuMemsetD32Async(CUdeviceptr, unsigned int, size_t, CUstream)
typedef int (*memset32_t)(unsigned long long, unsigned int, size_t, void *);

enum { N = 1 << 22, ROUNDS = 64 };

static void *stream_of(omp_interop_t obj) {
  int rc = -1;
  void *stream = omp_get_interop_ptr(obj, omp_ipr_targetsync, &rc);
  return rc == omp_irc_success ? stream : NULL;
}

int main(void) {
  setvbuf(stdout, NULL, _IONBF, 0);
  int dev = omp_get_default_device();
  memset32_t memset32 = NULL;

  // work queued on the stream of an object, then the object destroyed: the
  // work is done when destroy returns
  unsigned *host = malloc(N * sizeof(unsigned));
  void *buf = omp_target_alloc(N * sizeof(unsigned), dev);
  omp_interop_t obj = omp_interop_none;
#pragma omp interop init(targetsync : obj) device(dev)
  void *first = stream_of(obj);
  memset32 = (memset32_t)dlsym(RTLD_DEFAULT, "cuMemsetD32Async");
  int queued =
      first && memset32 && buf
          ? memset32((unsigned long long)(uintptr_t)buf, 0x2a2a2a2a, N, first)
          : -1;
#pragma omp interop destroy(obj)
  int left = -1;
  if (host && !omp_target_memcpy(host, buf, N * sizeof(unsigned), 0, 0,
                                 omp_get_initial_device(), dev)) {
    left = 0;
    for (int i = 0; i < N; ++i)
      left += host[i] != 0x2a2a2a2au;
  }
  // CHECK: queued 0, 0 words left
  printf("queued %d, %d words left\n", queued, left);

  // the next object gets the stream back, and work queued on it runs
  omp_interop_t next = omp_interop_none;
#pragma omp interop init(targetsync : next) device(dev)
  void *again = stream_of(next);
  queued = again && memset32 ? memset32((unsigned long long)(uintptr_t)buf,
                                        0x15151515, N, again)
                             : -1;
#pragma omp interop use(next)
  left = -1;
  if (host && !omp_target_memcpy(host, buf, N * sizeof(unsigned), 0, 0,
                                 omp_get_initial_device(), dev)) {
    left = 0;
    for (int i = 0; i < N; ++i)
      left += host[i] != 0x15151515u;
  }
  // CHECK: same stream 1, queued 0, 0 words left
  printf("same stream %d, queued %d, %d words left\n",
         again != NULL && again == first, queued, left);

  // an object that lives at the same time as that one gets another stream:
  // the stream was returned once, not twice
  omp_interop_t other = omp_interop_none;
#pragma omp interop init(targetsync : other) device(dev)
  void *second = stream_of(other);
  // CHECK: two streams 1
  printf("two streams %d\n", second != NULL && second != again);
#pragma omp interop destroy(other)
#pragma omp interop destroy(next)

  // repeated init and destroy reuse the pool's streams; a round without a
  // stream (a failed init) does not count as reuse
  void *seen[ROUNDS];
  int distinct = 0, none = 0;
  for (int r = 0; r < ROUNDS; ++r) {
    omp_interop_t round = omp_interop_none;
#pragma omp interop init(targetsync : round) device(dev)
    void *stream = stream_of(round);
#pragma omp interop destroy(round)
    if (!stream) {
      ++none;
      continue;
    }
    int known = 0;
    for (int i = 0; i < distinct; ++i)
      known |= seen[i] == stream;
    if (!known)
      seen[distinct++] = stream;
  }
  // CHECK: rounds reuse streams 1, 0 without one
  printf("rounds reuse streams %d, %d without one (%d distinct of %d)\n",
         none == 0 && distinct <= 2, none, distinct, ROUNDS);

  omp_target_free(buf, dev);
  free(host);
  return 0;
}
