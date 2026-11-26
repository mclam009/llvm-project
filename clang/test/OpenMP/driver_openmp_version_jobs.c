// An unknown -fopenmp-version is diagnosed once for a compilation, whatever
// its jobs: also with --offload-device-only, which has no host job, and with
// several inputs or offload devices, which have a job each; and for any
// OpenMP runtime, also -fopenmp=libgomp.

// RUN: not %clang -fopenmp -fopenmp-targets=x86_64-pc-linux-gnu --offload-device-only -fopenmp-version=99 -c %s -### 2>&1 \
// RUN:   | FileCheck --check-prefix=BAD-99 --implicit-check-not=error: %s
// RUN: not %clang -fopenmp -fopenmp-targets=x86_64-pc-linux-gnu,aarch64-unknown-linux-gnu --offload-device-only \
// RUN:   -fopenmp-version=99 -c %s -### 2>&1 | FileCheck --check-prefix=BAD-99 --implicit-check-not=error: %s
// RUN: not %clang -fopenmp -fopenmp-targets=x86_64-pc-linux-gnu -fopenmp-version=99 -c %s -### 2>&1 \
// RUN:   | FileCheck --check-prefix=BAD-99 --implicit-check-not=error: %s
// RUN: not %clang -fopenmp -fopenmp-version=99 -c %s %s -### 2>&1 \
// RUN:   | FileCheck --check-prefix=BAD-99 --implicit-check-not=error: %s
// RUN: not %clang -fopenmp-simd -fopenmp-version=99 -c %s %s -### 2>&1 \
// RUN:   | FileCheck --check-prefix=BAD-99 --implicit-check-not=error: %s
// RUN: not %clang -fopenmp=libgomp -fopenmp-version=99 -c %s -### 2>&1 \
// RUN:   | FileCheck --check-prefix=BAD-99 --implicit-check-not=error: %s
// BAD-99: error: invalid value '99' in '-fopenmp-version=99', expected one of: 31, 40, 45, 50, 51, 52, 60, 61

// A known version reaches the device job of --offload-device-only.
// RUN: %clang -fopenmp -fopenmp-targets=x86_64-pc-linux-gnu --offload-device-only -fopenmp-version=52 -c %s -### 2>&1 \
// RUN:   | FileCheck --check-prefix=DEVICE-52 --implicit-check-not=error: %s
// DEVICE-52: "-cc1" "-triple" "x86_64-pc-linux-gnu"{{.*}} "-fopenmp-version=52"{{.*}} "-fopenmp-is-target-device"

// Without OpenMP the flag is not checked.
// RUN: %clang -fopenmp-version=99 -c %s %s -### 2>&1 | FileCheck --check-prefix=NO-OPENMP %s
// NO-OPENMP-NOT: error:
