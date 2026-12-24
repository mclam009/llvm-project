// A CUDA driver for the CUDA plugin: CuMetal (linked with -reexport_library),
// except that its devices report the compute capability that the environment
// variable CUMETAL_TEST_COMPUTE_CAPABILITY gives ("10.3"), if it is set.
#include <dlfcn.h>
#include <stdio.h>
#include <stdlib.h>

typedef int CUresult;
typedef int CUdevice;

enum {
  CUDA_ERROR_INVALID_VALUE = 1,
  CU_DEVICE_ATTRIBUTE_COMPUTE_CAPABILITY_MAJOR = 75,
  CU_DEVICE_ATTRIBUTE_COMPUTE_CAPABILITY_MINOR = 76
};

CUresult cuDeviceGetAttribute(int *Value, int Attribute, CUdevice Device) {
  static CUresult (*Real)(int *, int, CUdevice);
  const char *CC = getenv("CUMETAL_TEST_COMPUTE_CAPABILITY");
  int Major, Minor;
  if (Value && CC && sscanf(CC, "%d.%d", &Major, &Minor) == 2) {
    if (Attribute == CU_DEVICE_ATTRIBUTE_COMPUTE_CAPABILITY_MAJOR) {
      *Value = Major;
      return 0;
    }
    if (Attribute == CU_DEVICE_ATTRIBUTE_COMPUTE_CAPABILITY_MINOR) {
      *Value = Minor;
      return 0;
    }
  }
  if (!Real)
    Real = (CUresult (*)(int *, int, CUdevice))dlsym(RTLD_NEXT,
                                                     "cuDeviceGetAttribute");
  return Real ? Real(Value, Attribute, Device) : CUDA_ERROR_INVALID_VALUE;
}
