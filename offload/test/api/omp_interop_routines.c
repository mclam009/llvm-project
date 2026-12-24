// The interop routines that libomp forwards to libomptarget: libomptarget
// defines them under their C names and answers them, for an interop object
// and for omp_interop_none, and on macOS libomp's definitions give the same
// answers (elsewhere libomp reaches libomptarget only if it is loaded first,
// see omp_device_routines_libomp.c). libomp looked up a misspelled
// omp_get_interop_rc_desc; libomptarget defined it with a property where the
// return code belongs (so under a C++ name) and did not define
// omp_get_num_interop_properties; its omp_get_interop_name, _type_desc and
// _rc_desc always returned NULL, and its omp_get_interop_int, _ptr and _str
// dereferenced omp_interop_none.
//
// RUN: %libomptarget-compile-generic
// RUN: env OMP_TARGET_OFFLOAD=MANDATORY %libomptarget-run-generic \
// RUN:   | %fcheck-generic
// REQUIRES: gpu

#define _GNU_SOURCE
#include <dlfcn.h>
#include <omp.h>
#include <stdint.h>
#include <stdio.h>
#include <string.h>

void __tgt_register_lib(void *);

typedef int (*num_properties_t)(const omp_interop_t);
typedef const char *(*name_t)(const omp_interop_t, omp_interop_property_t);
typedef const char *(*rc_desc_t)(const omp_interop_t, omp_interop_rc_t);
typedef omp_intptr_t (*int_t)(const omp_interop_t, omp_interop_property_t,
                              int *);

struct routines {
  num_properties_t num_properties;
  name_t name, type_desc;
  rc_desc_t rc_desc;
  int_t get_int;
};

// The definition of name in the image of the library that defines anchor, or
// NULL (a handle's lookup also searches the library's dependencies).
static void *image_symbol(void *anchor, const char *name) {
  Dl_info lib, found;
  if (!dladdr(anchor, &lib))
    return NULL;
  void *handle = dlopen(lib.dli_fname, RTLD_LAZY | RTLD_NOLOAD);
  if (!handle)
    return NULL;
  void *symbol = dlsym(handle, name);
  dlclose(handle);
  if (!symbol || !dladdr(symbol, &found) || found.dli_fbase != lib.dli_fbase)
    return NULL;
  return symbol;
}

static struct routines image_routines(void *anchor) {
  struct routines r;
  r.num_properties =
      (num_properties_t)image_symbol(anchor, "omp_get_num_interop_properties");
  r.name = (name_t)image_symbol(anchor, "omp_get_interop_name");
  r.type_desc = (name_t)image_symbol(anchor, "omp_get_interop_type_desc");
  r.rc_desc = (rc_desc_t)image_symbol(anchor, "omp_get_interop_rc_desc");
  r.get_int = (int_t)image_symbol(anchor, "omp_get_interop_int");
  return r;
}

static const char *str(const char *s) { return s ? s : "(null)"; }

// The answers of r for obj and omp_interop_none, a line each, in out.
static void answers(const struct routines *r, omp_interop_t obj, char *out,
                    size_t size) {
  if (!r->num_properties || !r->name || !r->type_desc || !r->rc_desc ||
      !r->get_int) {
    snprintf(out, size, "missing%s%s%s%s%s\n",
             r->num_properties ? "" : " omp_get_num_interop_properties",
             r->name ? "" : " omp_get_interop_name",
             r->type_desc ? "" : " omp_get_interop_type_desc",
             r->rc_desc ? "" : " omp_get_interop_rc_desc",
             r->get_int ? "" : " omp_get_interop_int");
    return;
  }
  int err = omp_irc_success;
  omp_intptr_t fr = r->get_int(omp_interop_none, omp_ipr_fr_id, &err);
  snprintf(out, size,
           "num_properties %d %d\n"
           "name %s %s %s %s\n"
           "type_desc %s, %s, %s, %s\n"
           "rc_desc %s\n"
           "rc_desc %s\n"
           "rc_desc %s\n"
           "none fr_id %ld: %s\n",
           r->num_properties(obj), r->num_properties(omp_interop_none),
           str(r->name(obj, omp_ipr_fr_id)),
           str(r->name(omp_interop_none, omp_ipr_targetsync)),
           str(r->name(obj, (omp_interop_property_t)0)),
           str(r->name(obj, (omp_interop_property_t)(omp_ipr_first - 1))),
           str(r->type_desc(obj, omp_ipr_fr_id)),
           str(r->type_desc(obj, omp_ipr_vendor_name)),
           str(r->type_desc(obj, omp_ipr_targetsync)),
           str(r->type_desc(omp_interop_none, omp_ipr_fr_id)),
           str(r->rc_desc(obj, omp_irc_success)),
           str(r->rc_desc(omp_interop_none, omp_irc_empty)),
           str(r->rc_desc(obj, (omp_interop_rc_t)42)), (long)fr,
           str(r->rc_desc(omp_interop_none, (omp_interop_rc_t)err)));
}

int main(void) {
  setvbuf(stdout, NULL, _IONBF, 0);
  omp_interop_t obj = omp_interop_none;
#pragma omp interop init(targetsync : obj)
  // CHECK: interop object
  printf("interop %s\n", obj == omp_interop_none ? "none" : "object");

  // The program's own references, which bind to either library.
  struct routines program = {omp_get_num_interop_properties,
                             omp_get_interop_name, omp_get_interop_type_desc,
                             omp_get_interop_rc_desc, omp_get_interop_int};
  char buffer[1024];
  answers(&program, obj, buffer, sizeof(buffer));
  // CHECK-NEXT: num_properties 0 0
  // CHECK-NEXT: name fr_id targetsync (null) (null)
  // CHECK-NEXT: type_desc omp_interop_fr_t, const char *, void *, (null)
  // CHECK-NEXT: rc_desc successful
  // CHECK-NEXT: rc_desc the interop object is omp_interop_none
  // CHECK-NEXT: rc_desc (null)
  // CHECK-NEXT: none fr_id 0: the interop object is omp_interop_none
  printf("%s", buffer);

  // CHECK-NEXT: libomptarget agrees
  struct routines target = image_routines((void *)&__tgt_register_lib);
  char target_buffer[1024];
  answers(&target, obj, target_buffer, sizeof(target_buffer));
  if (strcmp(target_buffer, buffer))
    printf("libomptarget:\n%s", target_buffer);
  else
    printf("libomptarget agrees\n");

  // CHECK-NEXT: libomp agrees
#ifdef __APPLE__
  struct routines omp = image_routines((void *)&omp_get_thread_num);
  answers(&omp, obj, buffer, sizeof(buffer));
  if (strcmp(target_buffer, buffer))
    printf("libomp:\n%s", buffer);
  else
#endif
    printf("libomp agrees\n");
#pragma omp interop destroy(obj)
  return 0;
}
