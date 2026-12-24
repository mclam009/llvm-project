// fork() is POSIX's; -fnoopenmp-use-tls is Clang's.
// REQUIRES: linux || darwin
// UNSUPPORTED: gcc
// RUN: %libomp-cxx-compile -fnoopenmp-use-tls && %libomp-run
// Clang's default, a native thread-local variable, must pass the same checks.
// RUN: %libomp-cxx-compile-and-run

// After fork(), libomp starts again in the child, whose OpenMP workers are new
// threads: each must get a threadprivate copy of its own, made by the
// constructor, and not the copy of the parent's worker that had its gtid.
// With -fnoopenmp-use-tls (and with Flang) libomp keeps the copies itself.
// The initial thread's copy is the original object, which the child inherits,
// and the parent's workers keep their copies.

#include <omp.h>
#include <sys/wait.h>
#include <unistd.h>

#include <atomic>
#include <cstdio>

static std::atomic<int> constructed{0};

struct counted {
  counted() { constructed.fetch_add(1); }
  counted(const counted &other) : value(other.value) {
    constructed.fetch_add(1);
  }
  int value = -1;
};

counted tp;
#pragma omp threadprivate(tp)

static int failures;

static void check(bool ok, const char *who, const char *what, int found,
                  int expected) {
  if (!ok) {
    std::printf("failed: %s: %s: found %d, expected %d\n", who, what, found,
                expected);
    ++failures;
  }
}

// A team of 4 that stores store + rank in each copy: checks that the primary
// found primary_found and each worker workers_found + rank.
__attribute__((noinline)) static void team(const char *who, int store,
                                           int primary_found, int workers_found,
                                           int add_rank) {
  int found[4] = {0, 0, 0, 0};
  int ranks = 0;
#pragma omp parallel num_threads(4) reduction(+ : ranks)
  {
    found[omp_get_thread_num()] = tp.value;
    tp.value = store + omp_get_thread_num();
    ranks = 1;
  }
  check(ranks == 4, who, "threads in the team", ranks, 4);
  check(found[0] == primary_found, who, "the primary's value", found[0],
        primary_found);
  for (int rank = 1; rank < 4; ++rank)
    check(found[rank] == workers_found + add_rank * rank, who,
          "a worker's value", found[rank], workers_found + add_rank * rank);
}

int main() {
  omp_set_dynamic(0);
  tp.value = 5;
  int built = constructed.load();
  team("parent", 100, 5, -1, 0);
  check(constructed.load() - built == 3, "parent", "constructions",
        constructed.load() - built, 3);
  std::fflush(stdout);

  const pid_t child = fork();
  if (child < 0) {
    std::printf("failed: fork\n");
    return 1;
  }
  if (child == 0) {
    built = constructed.load();
    team("child", 200, 100, -1, 0);
    check(constructed.load() - built == 3, "child", "constructions",
          constructed.load() - built, 3);
    std::fflush(stdout);
    return failures ? 1 : 0;
  }
  int status = 0;
  waitpid(child, &status, 0);
  const int child_exit = WIFEXITED(status) ? WEXITSTATUS(status) : -1;
  check(child_exit == 0, "parent", "the child's exit status", child_exit, 0);

  // The fork changes nothing in the parent: its workers keep their copies.
  built = constructed.load();
  team("parent after the fork", 300, 100, 100, 1);
  check(constructed.load() - built == 0, "parent after the fork",
        "constructions", constructed.load() - built, 0);

  if (failures) {
    std::printf("failed: %d checks\n", failures);
    return 1;
  }
  std::printf("passed\n");
  return 0;
}
