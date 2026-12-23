// RUN: %libomp-compile && env OMP_CANCELLATION=true %libomp-run
// A thread that leaves a cancelled dynamically scheduled loop at a
// cancellation point does not count itself done, so no thread retired the
// loop's dispatch buffer. The next loop that used the buffer, in the same
// parallel region or a later one, then started from stale counters and steal
// flags: it lost iterations, failed the steal_flag assertion, or waited for
// the buffer forever. GCC's sections construct runs through the buffers too,
// and skipped sections.
#include <omp.h>
#include <stdbool.h>
#include <stdio.h>

#define N 512
#define ROUNDS 20
#define PRAGMA(text) _Pragma(#text)

// Cancel a loop at iteration cancel_at, then count the iterations of `more`
// loops in the region (with the default seven dispatch buffers, the seventh
// reuses the cancelled loop's buffer) and of a loop in the next region.
#define DEFINE_TEST(name, type, schedule_clause)                               \
  static int name(type cancel_at, int more) {                                  \
    int count[8] = {0};                                                        \
    PRAGMA(omp parallel num_threads(4))                                        \
    {                                                                          \
      PRAGMA(omp for schedule_clause)                                          \
      for (type i = 0; i < N; ++i) {                                           \
        if (i == cancel_at) {                                                  \
          PRAGMA(omp cancel for)                                               \
        }                                                                      \
        PRAGMA(omp cancellation point for)                                     \
      }                                                                        \
      for (int pass = 0; pass < more; ++pass) {                                \
        PRAGMA(omp for schedule_clause)                                        \
        for (type i = 0; i < N; ++i) {                                         \
          PRAGMA(omp atomic)                                                   \
          count[pass]++;                                                       \
        }                                                                      \
      }                                                                        \
    }                                                                          \
    PRAGMA(omp parallel num_threads(4))                                        \
    {                                                                          \
      PRAGMA(omp for schedule_clause)                                          \
      for (type i = 0; i < N; ++i) {                                           \
        PRAGMA(omp atomic)                                                     \
        count[7]++;                                                            \
      }                                                                        \
    }                                                                          \
    int errors = 0;                                                            \
    for (int loop = 0; loop < 8; ++loop) {                                     \
      if ((loop < more || loop == 7) && count[loop] != N) {                    \
        printf("%s, cancelled at %d: loop %d ran %d of %d iterations\n",       \
               #schedule_clause, (int)cancel_at, loop + 1, count[loop], N);    \
        fflush(stdout); /* the next region may hang */                         \
        ++errors;                                                              \
      }                                                                        \
    }                                                                          \
    return errors;                                                             \
  }

// Static stealing, with 4-byte and 8-byte (lock-protected) chunk ranges
DEFINE_TEST(steal_4, int, schedule(nonmonotonic : dynamic, 4))
DEFINE_TEST(steal_8, unsigned long long, schedule(nonmonotonic : dynamic, 4))
// Too few chunks to steal: dynamic chunks
DEFINE_TEST(steal_few, int, schedule(nonmonotonic : dynamic, 200))
DEFINE_TEST(dynamic_4, int, schedule(monotonic : dynamic, 4))
DEFINE_TEST(guided_8, long long, schedule(guided, 4))

// GCC lowers a sections construct to these entry points, called here directly
unsigned GOMP_sections_start(unsigned count);
unsigned GOMP_sections_next(void);
void GOMP_sections_end(void);
void GOMP_sections_end_nowait(void);
bool GOMP_sections_end_cancel(void);
bool GOMP_cancel(int which, bool do_cancel);
bool GOMP_cancellation_point(int which);
#define GOMP_CANCEL_SECTIONS 4
#define SECTIONS 16

// The same for GCC's sections: cancel a sections construct at section
// cancel_at, then count the sections of `more` nowait sections constructs in
// the region and of one in the next region.
static int gomp_sections(int cancel_at, int more) {
  int count[8] = {0};
#pragma omp parallel num_threads(4)
  {
    for (unsigned s = GOMP_sections_start(SECTIONS); s != 0;
         s = GOMP_sections_next()) {
      if ((int)s - 1 == cancel_at && GOMP_cancel(GOMP_CANCEL_SECTIONS, true))
        break;
      if (GOMP_cancellation_point(GOMP_CANCEL_SECTIONS))
        break;
    }
    GOMP_sections_end_cancel();
    for (int pass = 0; pass < more; ++pass) {
      for (unsigned s = GOMP_sections_start(SECTIONS); s != 0;
           s = GOMP_sections_next()) {
#pragma omp atomic
        count[pass]++;
      }
      GOMP_sections_end_nowait();
    }
  }
#pragma omp parallel num_threads(4)
  {
    for (unsigned s = GOMP_sections_start(SECTIONS); s != 0;
         s = GOMP_sections_next()) {
#pragma omp atomic
      count[7]++;
    }
    GOMP_sections_end();
  }
  int errors = 0;
  for (int c = 0; c < 8; ++c) {
    if ((c < more || c == 7) && count[c] != SECTIONS) {
      printf("GCC sections, cancelled at %d: construct %d ran %d of %d "
             "sections\n",
             cancel_at, c + 1, count[c], SECTIONS);
      fflush(stdout); /* the next region may hang */
      ++errors;
    }
  }
  return errors;
}

int main() {
  if (!omp_get_cancellation()) {
    printf("cancellation is disabled\n");
    return 1;
  }
  const int positions[] = {0, N / 2, N - 1};
  const int sections[] = {0, SECTIONS / 2, SECTIONS - 1};
  // First the loop in the next region alone, which is more likely to report
  // the lost iterations than to wait forever.
  for (int more = 0; more <= 7; more += 7) {
    int errors = 0;
    for (int round = 0; round < ROUNDS; ++round) {
      for (int p = 0; p < 3; ++p) {
        errors += steal_4(positions[p], more);
        errors += steal_8(positions[p], more);
        errors += steal_few(positions[p], more);
        errors += dynamic_4(positions[p], more);
        errors += guided_8(positions[p], more);
        errors += gomp_sections(sections[p], more);
      }
    }
    if (errors) {
      printf("failed: %d constructs lost iterations\n", errors);
      return 1;
    }
  }
  printf("passed\n");
  return 0;
}
