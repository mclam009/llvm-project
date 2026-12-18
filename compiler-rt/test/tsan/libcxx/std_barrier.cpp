// RUN: %clangxx_tsan -std=c++20 -O1 %s %link_libcxx_tsan -o %t && %run %t 2>&1 | FileCheck %s
// RUN: %deflake %run %t race 2>&1 | FileCheck %s --check-prefix=RACE

// Every arrival at a std::barrier happens before the phase's completion step, and the completion step
// happens before the returns of the waits it unblocks ([thread.barrier.class]). libc++ runs the arrival
// algorithm in the dylib, so without annotations ThreadSanitizer saw only the last arrival: it reported
// accesses that the barrier orders whenever the thread that made the earlier one was not the last to
// arrive. The TSan-invisible barrier makes the main thread arrive last.

#include "../test.h"
#include <barrier>
#include <string.h>
#include <thread>

// One variable per case, each in its own shadow word: after a report TSan no longer checks reads of the word.
alignas(64) static int completion_data;
alignas(64) static int handoff_data;
alignas(64) static int race_data;

// A worker's write before arriving, read by the completion step of the main thread's last arrival.
static void completion_reads_earlier_arrival() {
  int seen = 0;
  std::barrier sync(2, [&]() noexcept { seen = completion_data; });
  std::thread worker([&] {
    completion_data = 1;
    auto token = sync.arrive();
    barrier_wait(&barrier);
    sync.wait(std::move(token));
  });
  barrier_wait(&barrier);
  sync.arrive_and_wait();
  worker.join();
  if (seen != 1)
    fprintf(stderr, "completion step saw %d\n", seen);
}

// A worker reads the old value and arrives; the main thread arrives last, writes between the two phases,
// and the worker reads the new value after the second.
static void two_phase_handoff() {
  std::barrier sync(2);
  int old_value = 0, new_value = 0;
  std::thread worker([&] {
    old_value = handoff_data;
    auto token = sync.arrive();
    barrier_wait(&barrier);
    sync.wait(std::move(token));
    sync.arrive_and_wait();
    new_value = handoff_data;
  });
  barrier_wait(&barrier);
  sync.arrive_and_wait();
  handoff_data = 2;
  sync.arrive_and_wait();
  worker.join();
  if (old_value != 0 || new_value != 2)
    fprintf(stderr, "two phases saw %d and %d\n", old_value, new_value);
}

// One phase orders nothing between the accesses that follow it: this race must still be reported.
static void one_phase_race() {
  std::barrier sync(2);
  int seen = 0;
  std::thread worker([&] {
    sync.arrive_and_wait();
    seen = race_data;
  });
  sync.arrive_and_wait();
  race_data = 3;
  worker.join();
  fprintf(stderr, "one phase saw %d\n", seen);
}

int main(int argc, char **argv) {
  barrier_init(&barrier, 2);
  if (argc > 1 && !strcmp(argv[1], "race")) {
    one_phase_race();
  } else {
    completion_reads_earlier_arrival();
    two_phase_handoff();
  }
  fprintf(stderr, "DONE\n");
  return 0;
}

// CHECK-NOT: ThreadSanitizer: data race
// CHECK-NOT: saw
// CHECK: DONE

// RACE: WARNING: ThreadSanitizer: data race
// RACE: DONE
