// RUN: %libomp-compile -fsanitize=address && env ASAN_OPTIONS=detect_leaks=1 %libomp-run
// REQUIRES: darwin
//
// Without /dev/shm (macOS) the runtime registers itself in a file under /tmp
// that is named after the process id. A file that a dead process with the same
// id left behind is removed and the registration tried again; the second pass
// leaked the file name that the first one had allocated, which LeakSanitizer
// reports when the program exits.

#include <fcntl.h>
#include <omp.h>
#include <stdio.h>
#include <string.h>
#include <unistd.h>

#define REGISTRATION_SIZE 1024 // the size of the runtime's registration file

int main(void) {
  char path[64];
  snprintf(path, sizeof(path), "/tmp/__KMP_REGISTERED_LIB_%d", (int)getpid());

  // What the runtime of a dead process wrote: the address of its registration
  // flag, the flag's value and its library's name. Nothing is mapped at 0x10
  // (the first 4 GB of a 64-bit macOS process are not), so that process is
  // dead.
  char stale[REGISTRATION_SIZE] = {0};
  snprintf(stale, sizeof(stale), "%p-%lx-%s", (void *)0x10, 0xcafe0000UL,
           "libomp.dylib");
  int fd = open(path, O_CREAT | O_TRUNC | O_WRONLY, 0600);
  if (fd == -1 || write(fd, stale, sizeof(stale)) != (ssize_t)sizeof(stale) ||
      close(fd) != 0) {
    perror(path);
    return 1;
  }

  int threads = 0;
#pragma omp parallel reduction(+ : threads)
  threads += 1;

  // The runtime replaced the stale registration with its own.
  char now[REGISTRATION_SIZE] = {0};
  fd = open(path, O_RDONLY);
  if (fd == -1 || read(fd, now, sizeof(now) - 1) <= 0 || close(fd) != 0) {
    perror(path);
    return 1;
  }
  if (strcmp(now, stale) == 0) {
    fprintf(stderr, "the stale registration was not replaced\n");
    return 1;
  }
  printf("%d threads\n", threads);
  return threads >= 1 ? 0 : 1;
}
