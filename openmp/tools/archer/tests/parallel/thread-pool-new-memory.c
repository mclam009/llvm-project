/*
 * thread-pool-new-memory.c -- Archer testcase
 */

//===----------------------------------------------------------------------===//
//
// Part of the LLVM Project, under the Apache License v2.0 with LLVM Exceptions.
//
// See tools/archer/LICENSE.txt for details.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//
//===----------------------------------------------------------------------===//

// RUN: %libarcher-compile-and-run | FileCheck %s
// REQUIRES: tsan
// The program's AnnotateNewMemory takes the place of TSan's, as Archer looks
// it up with dlsym; with the static TSan runtime of Linux the two would clash
// at link time.
// UNSUPPORTED: linux

// Archer marks each data pool that it creates for a thread as new memory for
// TSan. It passed the size of the pool's pointer, not of the pool.

#include <omp.h>
#include <stddef.h>
#include <stdio.h>

static size_t calls = 0;
static size_t smallest = (size_t)-1;

void AnnotateNewMemory(const char *file, int line, const volatile void *mem,
                       size_t size) {
  __atomic_fetch_add(&calls, 1, __ATOMIC_RELAXED);
  size_t old = __atomic_load_n(&smallest, __ATOMIC_RELAXED);
  while (size < old &&
         !__atomic_compare_exchange_n(&smallest, &old, size, 0,
                                      __ATOMIC_RELAXED, __ATOMIC_RELAXED))
    ;
}

int main(int argc, char *argv[]) {
#pragma omp parallel num_threads(2)
  {}
  printf("pools marked: %s, the smallest %s\n", calls ? "yes" : "no",
         smallest > sizeof(void *) ? "larger than a pointer"
                                   : "the size of a pointer");
  return 0;
}

// CHECK: pools marked: yes, the smallest larger than a pointer
