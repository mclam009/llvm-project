//===----------------------------------------------------------------------===//
//
// Part of the LLVM Project, under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//
//===----------------------------------------------------------------------===//

// pstl.openmp.requires_fopenmp.verify.cpp puts this directory first on the include path: an <omp.h> that a compiler
// without OpenMP may not have. libc++'s OpenMP backend must not include it without -fopenmp.
#error "<omp.h> was included without -fopenmp"
