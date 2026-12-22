// RUN: %libomp-cxx-compile-and-run
// The default lookup is thread-local data on Linux; check the others as well.
// RUN: env KMP_GTID_MODE=1 %libomp-run
// RUN: env KMP_GTID_MODE=2 %libomp-run

#include <omp.h>

#include <cstdio>
#include <thread>

static int failures;

static void pause_from_root() {
  int team_size = 0;
  int sum = 0;

  if (omp_get_max_threads() < 1)
    ++failures;
  if (omp_pause_resource_all(omp_pause_hard) != 0) {
    ++failures;
    return;
  }

  // Hard pause unregisters this root; the next OpenMP entry must register it
  // again rather than use the descriptor that the pause just freed.
  if (omp_get_max_threads() < 1 || omp_get_thread_num() != 0)
    ++failures;
  omp_set_num_threads(2);
#pragma omp parallel reduction(+ : sum) shared(team_size)
  {
#pragma omp single
    team_size = omp_get_num_threads();
    sum += omp_get_thread_num();
  }
  if (team_size != 2 || sum != 1)
    ++failures;
}

int main() {
  // Keep the runtime initialized while the sibling root pauses.
  (void)omp_get_max_threads();
  std::thread thread(pause_from_root);
  thread.join();

  if (failures) {
    std::printf("failed: %d checks\n", failures);
    return 1;
  }
  std::printf("passed\n");
  return 0;
}
