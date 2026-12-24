// UNSUPPORTED: system-windows
// REQUIRES: aarch64-registered-target
// REQUIRES: nvptx-registered-target

// The command line of the linker wrapper on a Mach-O host (macOS), as the Darwin driver gives it:
//  - ld64's "-lto_library <path>" is an option with a value, not the library "to_library" (it is passed on),
//  - a library that the search cannot find is not an error: Darwin links against the SDK's stubs (-lSystem, -lc++,
//    ...), which carry no device code and which the search does not know,
//  - libraries are found as lib<name>.dylib, and a dynamic library is not searched for offload binaries.
// On an ELF host a library that is not found is still an error.
// In each -L directory the search takes the file that the host linker takes: lib<name>.tbd, .dylib, .so, then .a on
// a Mach-O host, lib<name>.so, then .a on an ELF one. So an offloading archive is linked on an ELF host when a Darwin
// library of the same name is next to it, and not on a Mach-O host, where the Darwin library (a dylib, or a text stub
// of one) hides it.

// RUN: %clang -cc1 %s -triple arm64-apple-macosx -emit-obj -o %t.dev.o
// RUN: llvm-offload-binary -o %t.out --image=file=%t.dev.o,kind=openmp,triple=nvptx64-nvidia-cuda,arch=sm_70
// RUN: %clang -cc1 %s -triple arm64-apple-macosx -emit-obj -o %t.o -fembed-offload-object=%t.out
// RUN: rm -rf %t.dir && mkdir %t.dir
// RUN: yaml2obj %S/Inputs/macho-dylib.yaml -o %t.dir/libfoo.dylib

// RUN: clang-linker-wrapper --dry-run --host-triple=arm64-apple-macosx --linker-path=/usr/bin/ld %t.o \
// RUN:   -lto_library /nonexistent/libLTO.dylib -o a.out 2>&1 | FileCheck %s --check-prefix=LTO
// LTO: "/usr/bin/ld" {{.*}} -lto_library /nonexistent/libLTO.dylib {{.*}}-o a.out
// LTO-NOT: to_library

// RUN: clang-linker-wrapper --dry-run --host-triple=arm64-apple-macosx --linker-path=/usr/bin/ld %t.o \
// RUN:   -lSystem -lc++ -o a.out 2>&1 | FileCheck %s --check-prefix=STUBS
// STUBS: "/usr/bin/ld" {{.*}}-l System -l c++ {{.*}}-o a.out

// Without --host-triple the host is the default target, as for the other uses of the option.
// RUN: %if target={{.*-darwin.*}} %{ clang-linker-wrapper --dry-run --linker-path=/usr/bin/ld %t.o \
// RUN:   -lSystem -lc++ -o a.out 2>&1 | FileCheck %s --check-prefix=STUBS %}

// RUN: clang-linker-wrapper --dry-run --host-triple=arm64-apple-macosx --linker-path=/usr/bin/ld %t.o \
// RUN:   -L%t.dir -lfoo -lnothere -o a.out 2>&1 | FileCheck %s --check-prefix=DYLIB
// DYLIB: "/usr/bin/ld" {{.*}}-l foo -l nothere {{.*}}-o a.out

// RUN: not clang-linker-wrapper --dry-run --host-triple=x86_64-unknown-linux-gnu --linker-path=/usr/bin/ld %t.o \
// RUN:   -lSystem -o a.out 2>&1 | FileCheck %s --check-prefix=ELF
// ELF: error: unable to find library -lSystem

// An ELF linker does not take lib<name>.dylib: a library that is there only as a dylib is not found.
// RUN: not clang-linker-wrapper --dry-run --host-triple=aarch64-unknown-linux-gnu --linker-path=/usr/bin/ld %t.o \
// RUN:   -L%t.dir -lfoo -o a.out 2>&1 | FileCheck %s --check-prefix=ELF-DYLIB
// ELF-DYLIB: error: unable to find library -lfoo

// Archives whose member has the device code for sm_89 (an ELF member for the ELF host, a Mach-O one for the Mach-O
// host), each next to a Darwin library of the same name: libfoo.a with libfoo.dylib, libbar.a with libbar.tbd, and
// libbaz.a alone.
// RUN: llvm-offload-binary -o %t.lib.out --image=file=%t.dev.o,kind=openmp,triple=nvptx64-nvidia-cuda,arch=sm_89
// RUN: %clang -cc1 %s -triple aarch64-unknown-linux-gnu -emit-obj -o %t.elf.o
// RUN: %clang -cc1 %s -triple aarch64-unknown-linux-gnu -emit-obj -o %t.elf-lib.o -fembed-offload-object=%t.lib.out
// RUN: %clang -cc1 %s -triple arm64-apple-macosx -emit-obj -o %t.macho-lib.o -fembed-offload-object=%t.lib.out
// RUN: rm -rf %t.elf-libs %t.macho-libs && mkdir %t.elf-libs %t.macho-libs
// RUN: cp %t.dir/libfoo.dylib %t.elf-libs/libfoo.dylib
// RUN: llvm-ar rcs %t.elf-libs/libfoo.a %t.elf-lib.o
// RUN: cp %t.dir/libfoo.dylib %t.macho-libs/libfoo.dylib
// RUN: llvm-ar rcs %t.macho-libs/libfoo.a %t.macho-lib.o
// RUN: cp %S/Inputs/macho-stub.tbd %t.macho-libs/libbar.tbd
// RUN: llvm-ar rcs %t.macho-libs/libbar.a %t.macho-lib.o
// RUN: llvm-ar rcs %t.macho-libs/libbaz.a %t.macho-lib.o

// The ELF host links the archive's device code.
// RUN: clang-linker-wrapper --dry-run --host-triple=aarch64-unknown-linux-gnu --linker-path=/usr/bin/ld %t.elf.o \
// RUN:   -L%t.elf-libs --whole-archive -lfoo --no-whole-archive -o a.out 2>&1 \
// RUN:   | FileCheck %s --check-prefix=ELF-ARCHIVE
// ELF-ARCHIVE: clang{{.*}} --target=nvptx64-nvidia-cuda -march=sm_89

// The Mach-O host takes libfoo.dylib and libbar.tbd, and links no device code from libfoo.a and libbar.a; libbaz.a,
// which no Darwin library hides, it links.
// RUN: clang-linker-wrapper --dry-run --host-triple=arm64-apple-macosx --linker-path=/usr/bin/ld %t.o \
// RUN:   -L%t.macho-libs --whole-archive -lfoo -lbar --no-whole-archive -o a.out 2>&1 \
// RUN:   | FileCheck %s --check-prefix=MACHO-HIDDEN
// MACHO-HIDDEN-NOT: sm_89
// MACHO-HIDDEN: clang{{.*}} --target=nvptx64-nvidia-cuda -march=sm_70
// MACHO-HIDDEN-NOT: sm_89
// MACHO-HIDDEN: "/usr/bin/ld" {{.*}}-l foo -l bar {{.*}}-o a.out
// RUN: clang-linker-wrapper --dry-run --host-triple=arm64-apple-macosx --linker-path=/usr/bin/ld %t.o \
// RUN:   -L%t.macho-libs --whole-archive -lbaz --no-whole-archive -o a.out 2>&1 \
// RUN:   | FileCheck %s --check-prefix=MACHO-ARCHIVE
// MACHO-ARCHIVE: clang{{.*}} --target=nvptx64-nvidia-cuda -march=sm_89

// After -Bstatic (or -static, -dn, -non_shared) an ELF linker takes only lib<name>.a, and after -Bdynamic (-dy,
// -call_shared) lib<name>.so again; --push-state and --pop-state save and restore that and --whole-archive. libqux.a,
// with the device code, is next to a shared libqux.so.
// RUN: rm -rf %t.elf-static && mkdir %t.elf-static
// RUN: yaml2obj %S/Inputs/elf-shared.yaml -o %t.elf-static/libqux.so
// RUN: llvm-ar rcs %t.elf-static/libqux.a %t.elf-lib.o
// The host linker gets each switch as it was spelled.
// RUN: clang-linker-wrapper --dry-run --host-triple=aarch64-unknown-linux-gnu --linker-path=/usr/bin/ld %t.elf.o \
// RUN:   -L%t.elf-static --whole-archive -lqux --no-whole-archive -o a.out 2>&1 \
// RUN:   | FileCheck %s --check-prefix=ELF-SO
// RUN: clang-linker-wrapper --dry-run --host-triple=aarch64-unknown-linux-gnu --linker-path=/usr/bin/ld %t.elf.o \
// RUN:   -L%t.elf-static -Bstatic --whole-archive -lqux --no-whole-archive -o a.out 2>&1 \
// RUN:   | FileCheck %s --check-prefix=ELF-STATIC -DFLAGS=-Bstatic
// RUN: clang-linker-wrapper --dry-run --host-triple=aarch64-unknown-linux-gnu --linker-path=/usr/bin/ld %t.elf.o \
// RUN:   -L%t.elf-static -static --whole-archive -lqux --no-whole-archive -o a.out 2>&1 \
// RUN:   | FileCheck %s --check-prefix=ELF-STATIC -DFLAGS=-static
// RUN: clang-linker-wrapper --dry-run --host-triple=aarch64-unknown-linux-gnu --linker-path=/usr/bin/ld %t.elf.o \
// RUN:   -L%t.elf-static -dn --whole-archive -lqux --no-whole-archive -o a.out 2>&1 \
// RUN:   | FileCheck %s --check-prefix=ELF-STATIC -DFLAGS=-dn
// RUN: clang-linker-wrapper --dry-run --host-triple=aarch64-unknown-linux-gnu --linker-path=/usr/bin/ld %t.elf.o \
// RUN:   -L%t.elf-static --non_shared --whole-archive -lqux --no-whole-archive -o a.out 2>&1 \
// RUN:   | FileCheck %s --check-prefix=ELF-STATIC -DFLAGS=--non_shared
// RUN: clang-linker-wrapper --dry-run --host-triple=aarch64-unknown-linux-gnu --linker-path=/usr/bin/ld %t.elf.o \
// RUN:   -L%t.elf-static -Bstatic -Bdynamic --whole-archive -lqux --no-whole-archive -o a.out 2>&1 \
// RUN:   | FileCheck %s --check-prefix=ELF-SHARED '-DFLAGS=-Bstatic -Bdynamic'
// RUN: clang-linker-wrapper --dry-run --host-triple=aarch64-unknown-linux-gnu --linker-path=/usr/bin/ld %t.elf.o \
// RUN:   -L%t.elf-static -static -dy --whole-archive -lqux --no-whole-archive -o a.out 2>&1 \
// RUN:   | FileCheck %s --check-prefix=ELF-SHARED '-DFLAGS=-static -dy'
// RUN: clang-linker-wrapper --dry-run --host-triple=aarch64-unknown-linux-gnu --linker-path=/usr/bin/ld %t.elf.o \
// RUN:   -L%t.elf-static -Bstatic -call_shared --whole-archive -lqux --no-whole-archive -o a.out 2>&1 \
// RUN:   | FileCheck %s --check-prefix=ELF-SHARED '-DFLAGS=-Bstatic -call_shared'
// RUN: clang-linker-wrapper --dry-run --host-triple=aarch64-unknown-linux-gnu --linker-path=/usr/bin/ld %t.elf.o \
// RUN:   -L%t.elf-static --push-state -Bstatic --pop-state --whole-archive -lqux --no-whole-archive -o a.out 2>&1 \
// RUN:   | FileCheck %s --check-prefix=ELF-SHARED '-DFLAGS=--push-state -Bstatic --pop-state'
// RUN: clang-linker-wrapper --dry-run --host-triple=aarch64-unknown-linux-gnu --linker-path=/usr/bin/ld %t.elf.o \
// RUN:   -L%t.elf-static -Bstatic -push-state -Bdynamic -pop-state --whole-archive -lqux --no-whole-archive -o a.out \
// RUN:   2>&1 | FileCheck %s --check-prefix=ELF-STATIC '-DFLAGS=-Bstatic -push-state -Bdynamic -pop-state'
// RUN: clang-linker-wrapper --dry-run --host-triple=aarch64-unknown-linux-gnu --linker-path=/usr/bin/ld %t.elf.o \
// RUN:   -L%t.elf-static --push-state --whole-archive --pop-state -Bstatic -lqux -o a.out 2>&1 \
// RUN:   | FileCheck %s --check-prefix=ELF-POP-WHOLE
// ELF-SO-NOT: sm_89
// ELF-SO: "/usr/bin/ld" {{.*}}-l qux {{.*}}-o a.out
// ELF-STATIC: clang{{.*}} --target=nvptx64-nvidia-cuda -march=sm_89
// ELF-STATIC: "/usr/bin/ld" {{.*}} [[FLAGS]] --whole-archive -l qux --no-whole-archive -o a.out
// ELF-SHARED-NOT: sm_89
// ELF-SHARED: "/usr/bin/ld" {{.*}} [[FLAGS]] --whole-archive -l qux --no-whole-archive -o a.out
// ELF-POP-WHOLE-NOT: sm_89
// ELF-POP-WHOLE: "/usr/bin/ld" {{.*}} --push-state --whole-archive --pop-state -Bstatic -l qux -o a.out

// ld64 takes only lib<name>.a for every -l when the last of its output kinds is -static, -preload, -kext or
// -dylinker, wherever that is on the line, and not when it is -dylib or -bundle; -dynamic does not undo -static. The
// archives libfoo.a and libbar.a are linked then, which libfoo.dylib and libbar.tbd hide otherwise.
// RUN: clang-linker-wrapper --dry-run --host-triple=arm64-apple-macosx --linker-path=/usr/bin/ld %t.o \
// RUN:   -L%t.macho-libs -static --whole-archive -lfoo --no-whole-archive -o a.out 2>&1 \
// RUN:   | FileCheck %s --check-prefix=MACHO-STATIC -DFLAGS=-static -DLIB=foo
// RUN: clang-linker-wrapper --dry-run --host-triple=arm64-apple-macosx --linker-path=/usr/bin/ld %t.o \
// RUN:   -L%t.macho-libs -static --whole-archive -lbar --no-whole-archive -o a.out 2>&1 \
// RUN:   | FileCheck %s --check-prefix=MACHO-STATIC -DFLAGS=-static -DLIB=bar
// RUN: clang-linker-wrapper --dry-run --host-triple=arm64-apple-macosx --linker-path=/usr/bin/ld %t.o \
// RUN:   -L%t.macho-libs -preload --whole-archive -lfoo --no-whole-archive -o a.out 2>&1 \
// RUN:   | FileCheck %s --check-prefix=MACHO-STATIC -DFLAGS=-preload -DLIB=foo
// RUN: clang-linker-wrapper --dry-run --host-triple=arm64-apple-macosx --linker-path=/usr/bin/ld %t.o \
// RUN:   -L%t.macho-libs -kext --whole-archive -lfoo --no-whole-archive -o a.out 2>&1 \
// RUN:   | FileCheck %s --check-prefix=MACHO-STATIC -DFLAGS=-kext -DLIB=foo
// RUN: clang-linker-wrapper --dry-run --host-triple=arm64-apple-macosx --linker-path=/usr/bin/ld %t.o \
// RUN:   -L%t.macho-libs -dylinker --whole-archive -lfoo --no-whole-archive -o a.out 2>&1 \
// RUN:   | FileCheck %s --check-prefix=MACHO-STATIC -DFLAGS=-dylinker -DLIB=foo
// RUN: clang-linker-wrapper --dry-run --host-triple=arm64-apple-macosx --linker-path=/usr/bin/ld %t.o \
// RUN:   -L%t.macho-libs -dylib -static --whole-archive -lfoo --no-whole-archive -o a.out 2>&1 \
// RUN:   | FileCheck %s --check-prefix=MACHO-STATIC '-DFLAGS=-dylib -static' -DLIB=foo
// RUN: clang-linker-wrapper --dry-run --host-triple=arm64-apple-macosx --linker-path=/usr/bin/ld %t.o \
// RUN:   -L%t.macho-libs -static -dynamic --whole-archive -lfoo --no-whole-archive -o a.out 2>&1 \
// RUN:   | FileCheck %s --check-prefix=MACHO-STATIC '-DFLAGS=-static -dynamic' -DLIB=foo
// RUN: clang-linker-wrapper --dry-run --host-triple=arm64-apple-macosx --linker-path=/usr/bin/ld %t.o \
// RUN:   -L%t.macho-libs --whole-archive -lfoo --no-whole-archive -static -o a.out 2>&1 \
// RUN:   | FileCheck %s --check-prefix=MACHO-STATIC-AFTER
// RUN: clang-linker-wrapper --dry-run --host-triple=arm64-apple-macosx --linker-path=/usr/bin/ld %t.o \
// RUN:   -L%t.macho-libs -static -dylib --whole-archive -lfoo --no-whole-archive -o a.out 2>&1 \
// RUN:   | FileCheck %s --check-prefix=MACHO-DYNAMIC '-DFLAGS=-static -dylib'
// RUN: clang-linker-wrapper --dry-run --host-triple=arm64-apple-macosx --linker-path=/usr/bin/ld %t.o \
// RUN:   -L%t.macho-libs -static -bundle --whole-archive -lfoo --no-whole-archive -o a.out 2>&1 \
// RUN:   | FileCheck %s --check-prefix=MACHO-DYNAMIC '-DFLAGS=-static -bundle'
// MACHO-STATIC: clang{{.*}} --target=nvptx64-nvidia-cuda -march=sm_89
// MACHO-STATIC: "/usr/bin/ld" {{.*}} [[FLAGS]] --whole-archive -l [[LIB]] --no-whole-archive -o a.out
// MACHO-STATIC-AFTER: clang{{.*}} --target=nvptx64-nvidia-cuda -march=sm_89
// MACHO-STATIC-AFTER: "/usr/bin/ld" {{.*}} --whole-archive -l foo --no-whole-archive -static -o a.out
// MACHO-DYNAMIC-NOT: sm_89
// MACHO-DYNAMIC: "/usr/bin/ld" {{.*}} [[FLAGS]] --whole-archive -l foo --no-whole-archive -o a.out
