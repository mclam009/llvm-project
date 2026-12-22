// RUN: %libomp-cxx-compile-and-run

#include <omp.h>

#include <cstdio>
#include <thread>

static int failures;

static void check(bool ok, const char *what) {
  if (!ok) {
    std::printf("failed: %s\n", what);
    ++failures;
  }
}

// A num_threads clause would pass the caller's cached GTID, which a pause that
// shuts the runtime down invalidates, so the team size is set by an API call.
static int team_size() {
  int size = 0;
  omp_set_num_threads(2);
#pragma omp parallel shared(size)
#pragma omp single
  size = omp_get_num_threads();
  return size;
}

int main() {
  omp_set_dynamic(0);
  check(team_size() == 2, "first team");

  // The only root shuts the runtime down. An API call starts it again without
  // a parallel region, and the next pause must still be accepted.
  check(omp_pause_resource_all(omp_pause_hard) == 0, "first hard pause");
  check(omp_get_max_threads() > 0, "API call after the pause");
  check(omp_pause_resource_all(omp_pause_hard) == 0,
        "hard pause after the API call");
  check(team_size() == 2, "team after the second pause");

  // A sibling root's hard pause only unregisters that root, because this one
  // keeps the runtime running. Later pauses from any root must be accepted.
  std::thread sibling([] {
    check(omp_get_max_threads() > 0, "sibling root registers");
    check(omp_pause_resource_all(omp_pause_hard) == 0, "sibling hard pause");
    check(team_size() == 2, "sibling team after its pause");
  });
  sibling.join();
  check(omp_pause_resource_all(omp_pause_soft) == 0,
        "soft pause after the sibling's pause");
  check(team_size() == 2, "team after the soft pause");
  check(omp_pause_resource_all(omp_pause_hard) == 0,
        "hard pause after the sibling's pause");
  check(team_size() == 2, "team after the last pause");

  if (failures) {
    std::printf("failed: %d checks\n", failures);
    return 1;
  }
  std::printf("passed\n");
  return 0;
}
