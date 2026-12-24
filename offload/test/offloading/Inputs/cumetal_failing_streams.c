// A CUDA driver for the CUDA plugin: CuMetal (linked with -reexport_library),
// except cuStreamCreate, which fails while the program has asked for it
// (cumetal_fail_streams(1), found with dlsym in the driver that the plugin has
// loaded).
#include <dlfcn.h>

typedef int CUresult;
typedef void *CUstream;

enum { CUDA_ERROR_OUT_OF_MEMORY = 2 };

static int Fail;

void cumetal_fail_streams(int On) { Fail = On; }

CUresult cuStreamCreate(CUstream *Stream, unsigned int Flags) {
  static CUresult (*Real)(CUstream *, unsigned int);
  if (Fail)
    return CUDA_ERROR_OUT_OF_MEMORY;
  if (!Real)
    Real = (CUresult (*)(CUstream *, unsigned int))dlsym(RTLD_NEXT,
                                                         "cuStreamCreate");
  return Real ? Real(Stream, Flags) : CUDA_ERROR_OUT_OF_MEMORY;
}
