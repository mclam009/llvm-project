// A cubin for an architecture-specific target (sm_90a, sm_100a: the
// accelerator flag of its ELF header) runs only on that architecture. The CUDA
// plugin offered it to the later minor versions of the same major one too, as
// it does a cubin for a generic target.
//
// The program registers one cubin, an ELF header with no code (it is never
// loaded), and prints the number of devices it was registered for. The CUDA
// driver is CuMetal with the compute capability of the run.
//
// RUN: %clang -dynamiclib %S/Inputs/cumetal_compute_capability.c \
// RUN:   -o %t.driver.dylib -Wl,-reexport_library,%cumetal_library \
// RUN:   -Wl,-rpath,%cumetal_dir
// RUN: %clang %openmp_flags %flags %s -o %t -lomptarget
// RUN: env CUMETAL_LIBRARY=%t.driver.dylib \
// RUN:   CUMETAL_TEST_COMPUTE_CAPABILITY=10.3 %t 2 100 a \
// RUN:   | %fcheck-generic --check-prefix=A-LATER
// RUN: env CUMETAL_LIBRARY=%t.driver.dylib \
// RUN:   CUMETAL_TEST_COMPUTE_CAPABILITY=10.0 %t 2 100 a \
// RUN:   | %fcheck-generic --check-prefix=A-SAME
// RUN: env CUMETAL_LIBRARY=%t.driver.dylib \
// RUN:   CUMETAL_TEST_COMPUTE_CAPABILITY=10.3 %t 2 100 - \
// RUN:   | %fcheck-generic --check-prefix=GENERIC-LATER
// RUN: env CUMETAL_LIBRARY=%t.driver.dylib \
// RUN:   CUMETAL_TEST_COMPUTE_CAPABILITY=9.2 %t 1 90 a \
// RUN:   | %fcheck-generic --check-prefix=V1-A-LATER
// RUN: env CUMETAL_LIBRARY=%t.driver.dylib \
// RUN:   CUMETAL_TEST_COMPUTE_CAPABILITY=9.0 %t 1 90 a \
// RUN:   | %fcheck-generic --check-prefix=V1-A-SAME
// RUN: env CUMETAL_LIBRARY=%t.driver.dylib \
// RUN:   CUMETAL_TEST_COMPUTE_CAPABILITY=9.2 %t 1 90 - \
// RUN:   | %fcheck-generic --check-prefix=V1-GENERIC-LATER
//
// REQUIRES: cumetal

#include <omp.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

// The registration interface of libomptarget (omptarget.h, Shared/APITypes.h).
typedef struct {
  uint64_t Reserved;
  uint16_t Version;
  uint16_t Kind;
  uint32_t Flags;
  void *Address;
  char *SymbolName;
  uint64_t Size;
  uint64_t Data;
  void *AuxAddr;
} entry_t;
typedef struct {
  void *ImageStart, *ImageEnd;
  entry_t *EntriesBegin, *EntriesEnd;
} device_image_t;
typedef struct {
  int32_t NumDeviceImages;
  device_image_t *DeviceImages;
  entry_t *HostEntriesBegin, *HostEntriesEnd;
} bin_desc_t;
void __tgt_register_lib(bin_desc_t *Desc);
void __tgt_unregister_lib(bin_desc_t *Desc);

// An ELF64 header, the whole image.
typedef struct {
  unsigned char Ident[16];
  uint16_t Type, Machine;
  uint32_t Version;
  uint64_t Entry, PhOff, ShOff;
  uint32_t Flags;
  uint16_t EhSize, PhEntSize, PhNum, ShEntSize, ShNum, ShStrNdx;
} elf_header_t;

// main ABI SM a|-: a cubin of the CUDA ELF ABI version 1 (up to sm_90a: the
// SM in the low byte, 64-bit addressing, the accelerator flag 0x800) or 2
// (sm_100 and later: the SM in the second byte, the accelerator flag 0x8).
int main(int argc, char **argv) {
  if (argc != 4)
    return 2;
  int ABI = atoi(argv[1]);
  unsigned SM = (unsigned)atoi(argv[2]);
  int Arch = argv[3][0] == 'a';

  static elf_header_t Header;
  memcpy(Header.Ident, "\177ELF", 4);
  Header.Ident[4] = 2;                  // ELFCLASS64
  Header.Ident[5] = 1;                  // ELFDATA2LSB
  Header.Ident[6] = 1;                  // EV_CURRENT
  Header.Ident[7] = ABI == 1 ? 51 : 41; // ELFOSABI_CUDA, _CUDA_V2
  Header.Ident[8] = ABI == 1 ? 7 : 8;   // ELFABIVERSION_CUDA_V1, _V2
  Header.Type = 2;                      // ET_EXEC
  Header.Machine = 190;                 // EM_CUDA
  Header.Version = 1;
  Header.EhSize = sizeof(Header);
  Header.Flags =
      ABI == 1 ? SM | 0x400 | (Arch ? 0x800 : 0) : SM << 8 | (Arch ? 0x8 : 0);

  static entry_t NoEntries[1];
  device_image_t Image = {&Header, &Header + 1, NoEntries, NoEntries};
  bin_desc_t Desc = {1, &Image, NoEntries, NoEntries};
  __tgt_register_lib(&Desc);
  // A-LATER: sm_100a cubin on 10.3: 0 devices
  // A-SAME: sm_100a cubin on 10.0: 1 devices
  // GENERIC-LATER: sm_100 cubin on 10.3: 1 devices
  // V1-A-LATER: sm_90a cubin on 9.2: 0 devices
  // V1-A-SAME: sm_90a cubin on 9.0: 1 devices
  // V1-GENERIC-LATER: sm_90 cubin on 9.2: 1 devices
  printf("sm_%u%s cubin on %s: %d devices\n", SM, Arch ? "a" : "",
         getenv("CUMETAL_TEST_COMPUTE_CAPABILITY"), omp_get_num_devices());
  __tgt_unregister_lib(&Desc);
  return 0;
}
