// RUN: %libomp-cxx-compile -fnoopenmp-use-tls && %libomp-run | FileCheck %s
// -fnoopenmp-use-tls is Clang's.
// UNSUPPORTED: gcc

// With -fnoopenmp-use-tls (and with Flang), libomp keeps the threadprivate
// copies itself. A root thread that calls exit() ends the program, and libomp
// ends in its library destructor or exit handler, which may come after the
// program's static objects were destroyed. libomp must not run the destructors
// of that root's copies there: they may use those objects. (With native
// thread-local storage, exit() destroys the calling thread's thread-local
// objects first, before the static ones.)

#include <omp.h>
#include <unistd.h>

#include <cstdlib>
#include <cstring>
#include <thread>

static void say(const char *text) { (void)!write(1, text, std::strlen(text)); }

struct registry {
  bool alive = true;
  ~registry() { alive = false; }
};
static registry objects; // a static object that the destructor below uses

struct counted {
  int value = -1;
  ~counted() {
    if (value == 0)
      return; // the original, tp itself
    say(objects.alive ? "a copy was destroyed before the static objects\n"
                      : "a copy was destroyed after the static objects\n");
  }
};

counted tp;
#pragma omp threadprivate(tp)

int main() {
  tp.value = 0;
  std::thread([] {
    tp.value = 7;
    say("the root calls exit()\n");
    std::exit(0);
  }).join();
  return 1;
}

// CHECK: the root calls exit()
// CHECK-NOT: after the static objects
