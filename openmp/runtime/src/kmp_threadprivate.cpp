/*
 * kmp_threadprivate.cpp -- OpenMP threadprivate support library
 */

//===----------------------------------------------------------------------===//
//
// Part of the LLVM Project, under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//
//===----------------------------------------------------------------------===//

#include "kmp.h"
#include "kmp_i18n.h"
#include "kmp_itt.h"

// __kmp_compiler_cache_image asks dl_iterate_phdr on ELF systems. A build may
// set this to compile that query elsewhere, with a <link.h> of its own.
#ifndef KMP_TP_DL_ITERATE_PHDR
#define KMP_TP_DL_ITERATE_PHDR                                                 \
  (KMP_OS_UNIX && !KMP_OS_DARWIN && !KMP_OS_WASI && !KMP_OS_AIX)
#endif
#if KMP_TP_DL_ITERATE_PHDR
#include <link.h>
#endif

#define USE_CHECKS_COMMON

#define KMP_INLINE_SUBR 1

void kmp_threadprivate_insert_private_data(int gtid, void *pc_addr,
                                           void *data_addr, size_t pc_size);
struct private_common *kmp_threadprivate_insert(int gtid, void *pc_addr,
                                                void *data_addr,
                                                size_t pc_size);

struct shared_table __kmp_threadprivate_d_table;

static
#ifdef KMP_INLINE_SUBR
    __forceinline
#endif
    struct private_common *
    __kmp_threadprivate_find_task_common(struct common_table *tbl, int gtid,
                                         void *pc_addr)

{
  struct private_common *tn;

#ifdef KMP_TASK_COMMON_DEBUG
  KC_TRACE(10, ("__kmp_threadprivate_find_task_common: thread#%d, called with "
                "address %p\n",
                gtid, pc_addr));
  dump_list();
#endif

  for (tn = tbl->data[KMP_HASH(pc_addr)]; tn; tn = tn->next) {
    if (tn->gbl_addr == pc_addr) {
#ifdef KMP_TASK_COMMON_DEBUG
      KC_TRACE(10, ("__kmp_threadprivate_find_task_common: thread#%d, found "
                    "node %p on list\n",
                    gtid, pc_addr));
#endif
      return tn;
    }
  }
  return 0;
}

static
#ifdef KMP_INLINE_SUBR
    __forceinline
#endif
    struct shared_common *
    __kmp_find_shared_task_common(struct shared_table *tbl, int gtid,
                                  void *pc_addr) {
  struct shared_common *tn;

  for (tn = tbl->data[KMP_HASH(pc_addr)]; tn; tn = tn->next) {
    if (tn->gbl_addr == pc_addr) {
#ifdef KMP_TASK_COMMON_DEBUG
      KC_TRACE(
          10,
          ("__kmp_find_shared_task_common: thread#%d, found node %p on list\n",
           gtid, pc_addr));
#endif
      return tn;
    }
  }
  return 0;
}

// Create a template for the data initialized storage. Either the template is
// NULL indicating zero fill, or the template is a copy of the original data.
static struct private_data *__kmp_init_common_data(void *pc_addr,
                                                   size_t pc_size) {
  struct private_data *d;
  size_t i;
  char *p;

  d = (struct private_data *)__kmp_allocate(sizeof(struct private_data));
  /*
      d->data = 0;  // AC: commented out because __kmp_allocate zeroes the
     memory
      d->next = 0;
  */
  d->size = pc_size;
  d->more = 1;

  p = (char *)pc_addr;

  for (i = pc_size; i > 0; --i) {
    if (*p++ != '\0') {
      d->data = __kmp_allocate(pc_size);
      KMP_MEMCPY(d->data, pc_addr, pc_size);
      break;
    }
  }

  return d;
}

// Initialize the data area from the template.
static void __kmp_copy_common_data(void *pc_addr, struct private_data *d) {
  char *addr = (char *)pc_addr;

  for (size_t offset = 0; d != 0; d = d->next) {
    for (int i = d->more; i > 0; --i) {
      if (d->data == 0)
        memset(&addr[offset], '\0', d->size);
      else
        KMP_MEMCPY(&addr[offset], d->data, d->size);
      offset += d->size;
    }
  }
}

/* we are called from __kmp_serial_initialize() with __kmp_initz_lock held. */
void __kmp_common_initialize(void) {
  if (!TCR_4(__kmp_init_common)) {
#ifdef KMP_DEBUG
    int q;
    int gtid;
#endif

    __kmp_threadpriv_cache_list = NULL;

#ifdef KMP_DEBUG
    /* verify the uber masters were initialized */
    for (gtid = 0; gtid < __kmp_threads_capacity; gtid++)
      if (__kmp_root[gtid]) {
        KMP_DEBUG_ASSERT(__kmp_root[gtid]->r.r_uber_thread);
        for (q = 0; q < KMP_HASH_TABLE_SIZE; ++q)
          KMP_DEBUG_ASSERT(
              !__kmp_root[gtid]->r.r_uber_thread->th.th_pri_common->data[q]);
        /*                    __kmp_root[ gitd ]-> r.r_uber_thread ->
         * th.th_pri_common -> data[ q ] = 0;*/
      }
#endif /* KMP_DEBUG */

    // Keep __kmp_threadprivate_d_table: it starts empty, and what it holds
    // belongs to the program, not to this instance of the runtime. The
    // compiler registers a variable's constructor and destructor once, at
    // static initialization, so a table cleared here after a hard pause would
    // make the next copies without the constructor (as bitwise copies of the
    // original) and destroy none of them.

    TCW_4(__kmp_init_common, TRUE);
  }
}

/* Call all destructors for threadprivate data belonging to all threads.
   Currently unused! */
void __kmp_common_destroy(void) {
  if (TCR_4(__kmp_init_common)) {
    int q;

    TCW_4(__kmp_init_common, FALSE);

    for (q = 0; q < KMP_HASH_TABLE_SIZE; ++q) {
      int gtid;
      struct private_common *tn;
      struct shared_common *d_tn;

      /* C++ destructors need to be called once per thread before exiting.
         Don't call destructors for primary thread though unless we used copy
         constructor */

      for (d_tn = __kmp_threadprivate_d_table.data[q]; d_tn;
           d_tn = d_tn->next) {
        if (d_tn->is_vec) {
          if (d_tn->dt.dtorv != 0) {
            for (gtid = 0; gtid < __kmp_all_nth; ++gtid) {
              if (__kmp_threads[gtid]) {
                if ((__kmp_foreign_tp) ? (!KMP_INITIAL_GTID(gtid))
                                       : (!KMP_UBER_GTID(gtid))) {
                  tn = __kmp_threadprivate_find_task_common(
                      __kmp_threads[gtid]->th.th_pri_common, gtid,
                      d_tn->gbl_addr);
                  if (tn) {
                    (*d_tn->dt.dtorv)(tn->par_addr, d_tn->vec_len);
                  }
                }
              }
            }
            if (d_tn->obj_init != 0) {
              (*d_tn->dt.dtorv)(d_tn->obj_init, d_tn->vec_len);
            }
          }
        } else {
          if (d_tn->dt.dtor != 0) {
            for (gtid = 0; gtid < __kmp_all_nth; ++gtid) {
              if (__kmp_threads[gtid]) {
                if ((__kmp_foreign_tp) ? (!KMP_INITIAL_GTID(gtid))
                                       : (!KMP_UBER_GTID(gtid))) {
                  tn = __kmp_threadprivate_find_task_common(
                      __kmp_threads[gtid]->th.th_pri_common, gtid,
                      d_tn->gbl_addr);
                  if (tn) {
                    (*d_tn->dt.dtor)(tn->par_addr);
                  }
                }
              }
            }
            if (d_tn->obj_init != 0) {
              (*d_tn->dt.dtor)(d_tn->obj_init);
            }
          }
        }
      }
      __kmp_threadprivate_d_table.data[q] = 0;
    }
  }
}

/* Call all destructors for threadprivate data belonging to this thread */
void __kmp_common_destroy_gtid(int gtid) {
  struct private_common *tn;
  struct shared_common *d_tn;

  if (!TCR_4(__kmp_init_gtid)) {
    // This is possible when one of multiple roots initiates early library
    // termination in a sequential region while other teams are active, and its
    // child threads are about to end.
    return;
  }

  KC_TRACE(10, ("__kmp_common_destroy_gtid: T#%d called\n", gtid));
  if ((__kmp_foreign_tp) ? (!KMP_INITIAL_GTID(gtid)) : (!KMP_UBER_GTID(gtid))) {

    if (TCR_4(__kmp_init_common)) {

      /* Cannot do this here since not all threads have destroyed their data */
      /* TCW_4(__kmp_init_common, FALSE); */

      for (tn = __kmp_threads[gtid]->th.th_pri_head; tn; tn = tn->link) {

        d_tn = __kmp_find_shared_task_common(&__kmp_threadprivate_d_table, gtid,
                                             tn->gbl_addr);
        if (d_tn == NULL)
          continue;
        if (d_tn->is_vec) {
          if (d_tn->dt.dtorv != 0) {
            (void)(*d_tn->dt.dtorv)(tn->par_addr, d_tn->vec_len);
            if (d_tn->obj_init != 0) {
              (void)(*d_tn->dt.dtorv)(d_tn->obj_init, d_tn->vec_len);
            }
          }
        } else {
          if (d_tn->dt.dtor != 0) {
            (void)(*d_tn->dt.dtor)(tn->par_addr);
            if (d_tn->obj_init != 0) {
              (void)(*d_tn->dt.dtor)(d_tn->obj_init);
            }
          }
        }
      }
      KC_TRACE(30, ("__kmp_common_destroy_gtid: T#%d threadprivate destructors "
                    "complete\n",
                    gtid));
    }
  }
}

/* Free the threadprivate copies of a root thread that is unregistering, after
   __kmp_common_destroy_gtid has destroyed them (a copy that one of their
   destructors made is freed without its destructor), and clear the thread's
   slot in every cache of __kmpc_threadprivate_cached, so that the next thread
   with this gtid gets copies of its own instead of finding this one's. A worker
   that the runtime started frees its gtid only when the runtime ends, and the
   caches go with it. Called with __kmp_forkjoin_lock held, just before the
   thread is reaped, which frees th_pri_common. */
void __kmp_common_free_gtid(int gtid) {
  struct private_common *tn = __kmp_threads[gtid]->th.th_pri_head;

  KC_TRACE(10, ("__kmp_common_free_gtid: T#%d called\n", gtid));
  __kmp_acquire_bootstrap_lock(&__kmp_tp_cached_lock);
  for (kmp_cached_addr_t *ptr = __kmp_threadpriv_cache_list; ptr;
       ptr = ptr->next) {
    // Caches that a resize replaced stay on the list, where they may still be
    // in use; each has the capacity at which it was allocated, since its
    // kmp_cached_addr_t follows its last slot.
    int capacity = (int)((void **)ptr - ptr->addr);
    if (gtid < capacity)
      TCW_PTR(ptr->addr[gtid], NULL);
  }
  __kmp_release_bootstrap_lock(&__kmp_tp_cached_lock);

  while (tn) {
    struct private_common *next = tn->link;
    if (tn->par_addr != tn->gbl_addr)
      __kmp_free(tn->par_addr);
    __kmp_free(tn);
    tn = next;
  }
}

#ifdef KMP_TASK_COMMON_DEBUG
static void dump_list(void) {
  int p, q;

  for (p = 0; p < __kmp_all_nth; ++p) {
    if (!__kmp_threads[p])
      continue;
    for (q = 0; q < KMP_HASH_TABLE_SIZE; ++q) {
      if (__kmp_threads[p]->th.th_pri_common->data[q]) {
        struct private_common *tn;

        KC_TRACE(10, ("\tdump_list: gtid:%d addresses\n", p));

        for (tn = __kmp_threads[p]->th.th_pri_common->data[q]; tn;
             tn = tn->next) {
          KC_TRACE(10,
                   ("\tdump_list: THREADPRIVATE: Serial %p -> Parallel %p\n",
                    tn->gbl_addr, tn->par_addr));
        }
      }
    }
  }
}
#endif /* KMP_TASK_COMMON_DEBUG */

// NOTE: this routine is to be called only from the serial part of the program.
void kmp_threadprivate_insert_private_data(int gtid, void *pc_addr,
                                           void *data_addr, size_t pc_size) {
  struct shared_common **lnk_tn, *d_tn;
  KMP_DEBUG_ASSERT(__kmp_threads[gtid] &&
                   __kmp_threads[gtid]->th.th_root->r.r_active == 0);

  d_tn = __kmp_find_shared_task_common(&__kmp_threadprivate_d_table, gtid,
                                       pc_addr);

  if (d_tn == 0) {
    d_tn = (struct shared_common *)__kmp_allocate(sizeof(struct shared_common));

    d_tn->gbl_addr = pc_addr;
    d_tn->pod_init = __kmp_init_common_data(data_addr, pc_size);
    /*
            d_tn->obj_init = 0;  // AC: commented out because __kmp_allocate
       zeroes the memory
            d_tn->ct.ctor = 0;
            d_tn->cct.cctor = 0;;
            d_tn->dt.dtor = 0;
            d_tn->is_vec = FALSE;
            d_tn->vec_len = 0L;
    */
    d_tn->cmn_size = pc_size;

    __kmp_acquire_lock(&__kmp_global_lock, gtid);

    lnk_tn = &(__kmp_threadprivate_d_table.data[KMP_HASH(pc_addr)]);

    d_tn->next = *lnk_tn;
    *lnk_tn = d_tn;

    __kmp_release_lock(&__kmp_global_lock, gtid);
  }
}

struct private_common *kmp_threadprivate_insert(int gtid, void *pc_addr,
                                                void *data_addr,
                                                size_t pc_size) {
  struct private_common *tn, **tt;
  struct shared_common *d_tn;

  /* +++++++++ START OF CRITICAL SECTION +++++++++ */
  __kmp_acquire_lock(&__kmp_global_lock, gtid);

  tn = (struct private_common *)__kmp_allocate(sizeof(struct private_common));

  tn->gbl_addr = pc_addr;

  d_tn = __kmp_find_shared_task_common(
      &__kmp_threadprivate_d_table, gtid,
      pc_addr); /* Only the MASTER data table exists. */

  if (d_tn != 0) {
    /* This threadprivate variable has already been seen. */

    if (d_tn->pod_init == 0 && d_tn->obj_init == 0) {
      d_tn->cmn_size = pc_size;

      if (d_tn->is_vec) {
        if (d_tn->ct.ctorv != 0) {
          /* Construct from scratch so no prototype exists */
          d_tn->obj_init = 0;
        } else if (d_tn->cct.cctorv != 0) {
          /* Now data initialize the prototype since it was previously
           * registered */
          d_tn->obj_init = (void *)__kmp_allocate(d_tn->cmn_size);
          (void)(*d_tn->cct.cctorv)(d_tn->obj_init, pc_addr, d_tn->vec_len);
        } else {
          d_tn->pod_init = __kmp_init_common_data(data_addr, d_tn->cmn_size);
        }
      } else {
        if (d_tn->ct.ctor != 0) {
          /* Construct from scratch so no prototype exists */
          d_tn->obj_init = 0;
        } else if (d_tn->cct.cctor != 0) {
          /* Now data initialize the prototype since it was previously
             registered */
          d_tn->obj_init = (void *)__kmp_allocate(d_tn->cmn_size);
          (void)(*d_tn->cct.cctor)(d_tn->obj_init, pc_addr);
        } else {
          d_tn->pod_init = __kmp_init_common_data(data_addr, d_tn->cmn_size);
        }
      }
    }
  } else {
    struct shared_common **lnk_tn;

    d_tn = (struct shared_common *)__kmp_allocate(sizeof(struct shared_common));
    d_tn->gbl_addr = pc_addr;
    d_tn->cmn_size = pc_size;
    d_tn->pod_init = __kmp_init_common_data(data_addr, pc_size);
    /*
            d_tn->obj_init = 0;  // AC: commented out because __kmp_allocate
       zeroes the memory
            d_tn->ct.ctor = 0;
            d_tn->cct.cctor = 0;
            d_tn->dt.dtor = 0;
            d_tn->is_vec = FALSE;
            d_tn->vec_len = 0L;
    */
    lnk_tn = &(__kmp_threadprivate_d_table.data[KMP_HASH(pc_addr)]);

    d_tn->next = *lnk_tn;
    *lnk_tn = d_tn;
  }

  tn->cmn_size = d_tn->cmn_size;

  if ((__kmp_foreign_tp) ? (KMP_INITIAL_GTID(gtid)) : (KMP_UBER_GTID(gtid))) {
    tn->par_addr = (void *)pc_addr;
  } else {
    tn->par_addr = (void *)__kmp_allocate(tn->cmn_size);
  }

  __kmp_release_lock(&__kmp_global_lock, gtid);
  /* +++++++++ END OF CRITICAL SECTION +++++++++ */

#ifdef USE_CHECKS_COMMON
  if (pc_size > d_tn->cmn_size) {
    KC_TRACE(
        10, ("__kmp_threadprivate_insert: THREADPRIVATE: %p (%" KMP_UINTPTR_SPEC
             " ,%" KMP_UINTPTR_SPEC ")\n",
             pc_addr, pc_size, d_tn->cmn_size));
    KMP_FATAL(TPCommonBlocksInconsist);
  }
#endif /* USE_CHECKS_COMMON */

  tt = &(__kmp_threads[gtid]->th.th_pri_common->data[KMP_HASH(pc_addr)]);

#ifdef KMP_TASK_COMMON_DEBUG
  if (*tt != 0) {
    KC_TRACE(
        10,
        ("__kmp_threadprivate_insert: WARNING! thread#%d: collision on %p\n",
         gtid, pc_addr));
  }
#endif
  tn->next = *tt;
  *tt = tn;

#ifdef KMP_TASK_COMMON_DEBUG
  KC_TRACE(10,
           ("__kmp_threadprivate_insert: thread#%d, inserted node %p on list\n",
            gtid, pc_addr));
  dump_list();
#endif

  /* Link the node into a simple list */

  tn->link = __kmp_threads[gtid]->th.th_pri_head;
  __kmp_threads[gtid]->th.th_pri_head = tn;

  if ((__kmp_foreign_tp) ? (KMP_INITIAL_GTID(gtid)) : (KMP_UBER_GTID(gtid)))
    return tn;

  /* if C++ object with copy constructor, use it;
   * else if C++ object with constructor, use it for the non-primary thread
     copies only;
   * else use pod_init and memcpy
   *
   * C++ constructors need to be called once for each non-primary thread on
   * allocate
   * C++ copy constructors need to be called once for each thread on allocate */

  /* C++ object with constructors/destructors; don't call constructors for
     primary thread though */
  if (d_tn->is_vec) {
    if (d_tn->ct.ctorv != 0) {
      (void)(*d_tn->ct.ctorv)(tn->par_addr, d_tn->vec_len);
    } else if (d_tn->cct.cctorv != 0) {
      (void)(*d_tn->cct.cctorv)(tn->par_addr, d_tn->obj_init, d_tn->vec_len);
    } else if (tn->par_addr != tn->gbl_addr) {
      __kmp_copy_common_data(tn->par_addr, d_tn->pod_init);
    }
  } else {
    if (d_tn->ct.ctor != 0) {
      (void)(*d_tn->ct.ctor)(tn->par_addr);
    } else if (d_tn->cct.cctor != 0) {
      (void)(*d_tn->cct.cctor)(tn->par_addr, d_tn->obj_init);
    } else if (tn->par_addr != tn->gbl_addr) {
      __kmp_copy_common_data(tn->par_addr, d_tn->pod_init);
    }
  }
  /* !BUILD_OPENMP_C
      if (tn->par_addr != tn->gbl_addr)
          __kmp_copy_common_data( tn->par_addr, d_tn->pod_init ); */

  return tn;
}

/* ------------------------------------------------------------------------ */
/* We are currently parallel, and we know the thread id.                    */
/* ------------------------------------------------------------------------ */

/*!
 @ingroup THREADPRIVATE

 @param loc source location information
 @param data  pointer to data being privatized
 @param ctor  pointer to constructor function for data
 @param cctor  pointer to copy constructor function for data
 @param dtor  pointer to destructor function for data

 Register constructors and destructors for thread private data.
 This function is called when executing in parallel, when we know the thread id.
*/
void __kmpc_threadprivate_register(ident_t *loc, void *data, kmpc_ctor ctor,
                                   kmpc_cctor cctor, kmpc_dtor dtor) {
  struct shared_common *d_tn, **lnk_tn;

  KC_TRACE(10, ("__kmpc_threadprivate_register: called\n"));

#ifdef USE_CHECKS_COMMON
  /* copy constructor must be zero for current code gen (Nov 2002 - jph) */
  KMP_ASSERT(cctor == 0);
#endif /* USE_CHECKS_COMMON */

  /* Only the global data table exists. */
  d_tn = __kmp_find_shared_task_common(&__kmp_threadprivate_d_table, -1, data);

  if (d_tn == 0) {
    d_tn = (struct shared_common *)__kmp_allocate(sizeof(struct shared_common));
    d_tn->gbl_addr = data;

    d_tn->ct.ctor = ctor;
    d_tn->cct.cctor = cctor;
    d_tn->dt.dtor = dtor;
    /*
            d_tn->is_vec = FALSE;  // AC: commented out because __kmp_allocate
       zeroes the memory
            d_tn->vec_len = 0L;
            d_tn->obj_init = 0;
            d_tn->pod_init = 0;
    */
    lnk_tn = &(__kmp_threadprivate_d_table.data[KMP_HASH(data)]);

    d_tn->next = *lnk_tn;
    *lnk_tn = d_tn;
  }
}

void *__kmpc_threadprivate(ident_t *loc, kmp_int32 global_tid, void *data,
                           size_t size) {
  void *ret;
  struct private_common *tn;

  KC_TRACE(10, ("__kmpc_threadprivate: T#%d called\n", global_tid));

#ifdef USE_CHECKS_COMMON
  if (!__kmp_init_serial)
    KMP_FATAL(RTLNotInitialized);
#endif /* USE_CHECKS_COMMON */

  if (!__kmp_threads[global_tid]->th.th_root->r.r_active && !__kmp_foreign_tp) {
    /* The parallel address will NEVER overlap with the data_address */
    /* dkp: 3rd arg to kmp_threadprivate_insert_private_data() is the
     * data_address; use data_address = data */

    KC_TRACE(20, ("__kmpc_threadprivate: T#%d inserting private data\n",
                  global_tid));
    kmp_threadprivate_insert_private_data(global_tid, data, data, size);

    ret = data;
  } else {
    KC_TRACE(
        50,
        ("__kmpc_threadprivate: T#%d try to find private data at address %p\n",
         global_tid, data));
    tn = __kmp_threadprivate_find_task_common(
        __kmp_threads[global_tid]->th.th_pri_common, global_tid, data);

    if (tn) {
      KC_TRACE(20, ("__kmpc_threadprivate: T#%d found data\n", global_tid));
#ifdef USE_CHECKS_COMMON
      if ((size_t)size > tn->cmn_size) {
        KC_TRACE(10, ("THREADPRIVATE: %p (%" KMP_UINTPTR_SPEC
                      " ,%" KMP_UINTPTR_SPEC ")\n",
                      data, size, tn->cmn_size));
        KMP_FATAL(TPCommonBlocksInconsist);
      }
#endif /* USE_CHECKS_COMMON */
    } else {
      /* The parallel address will NEVER overlap with the data_address */
      /* dkp: 3rd arg to kmp_threadprivate_insert() is the data_address; use
       * data_address = data */
      KC_TRACE(20, ("__kmpc_threadprivate: T#%d inserting data\n", global_tid));
      tn = kmp_threadprivate_insert(global_tid, data, data, size);
    }

    ret = tn->par_addr;
  }
  KC_TRACE(10, ("__kmpc_threadprivate: T#%d exiting; return value = %p\n",
                global_tid, ret));

  return ret;
}

static kmp_cached_addr_t *__kmp_find_cache(void *data) {
  kmp_cached_addr_t *ptr = __kmp_threadpriv_cache_list;
  while (ptr && ptr->data != data)
    ptr = ptr->next;
  return ptr;
}

#if KMP_TP_DL_ITERATE_PHDR
struct kmp_image_search {
  kmp_uintptr_t addr;
  void *image;
};

// dl_iterate_phdr's callback: the image whose loadable segments hold the
// address, named by the start of its lowest one.
static int __kmp_find_image(struct dl_phdr_info *info, size_t, void *data) {
  kmp_image_search *search = (kmp_image_search *)data;
  kmp_uintptr_t start = ~(kmp_uintptr_t)0;
  bool found = false;
  for (int i = 0; i < info->dlpi_phnum; ++i) {
    if (info->dlpi_phdr[i].p_type != PT_LOAD)
      continue;
    kmp_uintptr_t segment =
        (kmp_uintptr_t)info->dlpi_addr + info->dlpi_phdr[i].p_vaddr;
    if (segment < start)
      start = segment;
    if (search->addr - segment < info->dlpi_phdr[i].p_memsz)
      found = true;
  }
  if (!found)
    return 0;
  search->image = (void *)start;
  return 1;
}
#endif

// The image (the executable, a shared library) that holds a compiler's pointer
// to a cache. An image that is unloaded (dlclose, FreeLibrary) while the
// runtime lives leaves its pointer behind, which a resize, the end of the
// runtime and fork() must then not read or write. NULL if no image holds it
// (code compiled at run time), or where the loader is not asked (WASI, AIX):
// such a pointer is always written. A constructor or destructor that dlopen or
// dlclose runs, with the loader's lock held, may wait for the runtime's locks.
// The registration and fork() (__kmp_threadprivate_find_unloaded) ask with none
// of them held. A resize asks with them held (the fork/join and threadprivate
// locks), and so does the end of the runtime when it clears the pointers, after
// the destructors that it runs, which may themselves load or unload an image.
// So each query here waits for no dlopen or dlclose: VirtualQuery is a system
// call; glibc's dl_iterate_phdr takes the lock that only changes to its list of
// objects hold, not the constructors and destructors, while its dladdr waits
// for them; macOS's dladdr does not wait.
static void *__kmp_compiler_cache_image(void ***compiler_cache) {
#if KMP_OS_WINDOWS
  MEMORY_BASIC_INFORMATION info;
  if (VirtualQuery(compiler_cache, &info, sizeof(info)) == sizeof(info) &&
      info.State == MEM_COMMIT && info.Type == MEM_IMAGE)
    return info.AllocationBase; // the image's HMODULE
#elif KMP_TP_DL_ITERATE_PHDR
  kmp_image_search search = {(kmp_uintptr_t)compiler_cache, NULL};
  dl_iterate_phdr(__kmp_find_image, &search);
  return search.image;
#elif KMP_OS_DARWIN
  Dl_info info;
  if (dladdr(compiler_cache, &info))
    return info.dli_fbase;
#endif
  return NULL;
}

// Whether a compiler's pointer may be read: the image that held it when the
// runtime was given it (image) is still loaded at the same address, or no image
// held it. An image unloaded at the same time, by another thread, is not seen.
static bool __kmp_compiler_cache_loaded(void ***compiler_cache, void *image) {
  if (!image || __kmp_compiler_cache_image(compiler_cache) == image)
    return true;
  KC_TRACE(50, ("__kmp_compiler_cache_loaded: skipping compiler cache %p, "
                "whose image %p is unloaded\n",
                compiler_cache, image));
  return false;
}

// The compiler's pointers whose images __kmp_threadprivate_find_unloaded found
// unloaded before fork(), ended by a NULL compiler_cache, for the fork child.
// Replaced and freed with __kmp_initz_lock held. fork() keeps that lock from
// the replacement until its parent and child handlers release it, so that no
// end of the runtime frees the list before the child has it; an end of the
// runtime frees it unread.
typedef struct kmp_unloaded_cache {
  void ***compiler_cache;
  void *image;
} kmp_unloaded_cache_t;
static kmp_unloaded_cache_t *__kmp_unloaded_caches = NULL;

// Asks the loader which of the compiler's pointers belong to unloaded images,
// before fork() takes the runtime's locks, for the child, which then clears the
// pointers and asks no loader (see __kmp_atfork_child). The pointers are copied
// with __kmp_initz_lock (the end of the runtime frees the caches with it) and
// __kmp_tp_cached_lock held, and the loader is asked with no lock held. Returns
// with __kmp_initz_lock held, which it takes again to install the answers, for
// fork() to keep: an end of the runtime that ran between the installation and
// fork() would free them, and the child would then ask the loader. A pointer
// given to the runtime after the copy is of a loaded image; an image that
// another thread unloads, or loads again, after the question is not seen.
void __kmp_threadprivate_find_unloaded() {
  kmp_unloaded_cache_t *pointers;
  int count = 0;
  __kmp_acquire_bootstrap_lock(&__kmp_initz_lock);
  __kmp_acquire_bootstrap_lock(&__kmp_tp_cached_lock);
  for (kmp_cached_addr_t *ptr = __kmp_threadpriv_cache_list; ptr;
       ptr = ptr->next) {
    count += ptr->compiler_cache_image != NULL;
    for (kmp_compiler_cache_t *other = ptr->other_compiler_caches; other;
         other = other->next)
      count += other->image != NULL;
  }
  // Made even if no pointer is unloaded: the list is what tells the fork child
  // that its loader was asked (see __kmp_compiler_cache_unloaded).
  pointers = (kmp_unloaded_cache_t *)__kmp_allocate(
      sizeof(kmp_unloaded_cache_t) * (count + 1));
  int i = 0;
  for (kmp_cached_addr_t *ptr = __kmp_threadpriv_cache_list; ptr;
       ptr = ptr->next) {
    if (ptr->compiler_cache_image)
      pointers[i++] = {ptr->compiler_cache, ptr->compiler_cache_image};
    for (kmp_compiler_cache_t *other = ptr->other_compiler_caches; other;
         other = other->next)
      if (other->image)
        pointers[i++] = {other->compiler_cache, other->image};
  }
  __kmp_release_bootstrap_lock(&__kmp_tp_cached_lock);
  __kmp_release_bootstrap_lock(&__kmp_initz_lock);
  int unloaded = 0;
  for (i = 0; i < count; ++i)
    if (!__kmp_compiler_cache_loaded(pointers[i].compiler_cache,
                                     pointers[i].image))
      pointers[unloaded++] = pointers[i];
  pointers[unloaded].compiler_cache = NULL;
  // Released by fork()'s handlers (see above).
  __kmp_acquire_bootstrap_lock(&__kmp_initz_lock);
  kmp_unloaded_cache_t *old = __kmp_unloaded_caches;
  __kmp_unloaded_caches = pointers;
  if (old)
    __kmp_free(old);
}

// Whether a compiler's pointer, which the runtime was given with its image,
// belongs to an unloaded image. The fork child finds it in the list that
// __kmp_threadprivate_find_unloaded made before fork(), and asks no loader. The
// end of the runtime, which frees any such list first, asks the loader with its
// locks held: a destructor that the end ran may have loaded or unloaded the
// image since any earlier question.
static bool __kmp_compiler_cache_unloaded(void ***compiler_cache, void *image) {
  if (!__kmp_unloaded_caches)
    return !__kmp_compiler_cache_loaded(compiler_cache, image);
  if (image)
    for (kmp_unloaded_cache_t *p = __kmp_unloaded_caches; p->compiler_cache;
         ++p)
      if (p->compiler_cache == compiler_cache && p->image == image) {
        KC_TRACE(50, ("__kmp_compiler_cache_unloaded: skipping compiler cache "
                      "%p, whose image %p is unloaded\n",
                      compiler_cache, image));
        return true;
      }
  return false;
}

// Points a compiler's pointer at the resized cache. It is moved only if it
// still points at the old one: an image loaded where an unloaded one was holds
// other data at its address, which may be read-only.
static void __kmp_move_compiler_cache(void ***compiler_cache, void *image,
                                      void **old_cache, void **new_cache) {
  if (__kmp_compiler_cache_loaded(compiler_cache, image) &&
      TCR_PTR(*compiler_cache) == old_cache)
    (void)KMP_COMPARE_AND_STORE_PTR(compiler_cache, old_cache, new_cache);
}

static void __kmp_clear_compiler_cache(void ***compiler_cache, void *image,
                                       void **cache, bool clear_images) {
  if (image && !clear_images)
    return;
  if (!__kmp_compiler_cache_unloaded(compiler_cache, image) &&
      TCR_PTR(*compiler_cache) == cache) {
    KC_TRACE(50, ("__kmp_clear_compiler_cache: zeroing compiler cache %p\n",
                  compiler_cache));
    TCW_PTR(*compiler_cache, NULL);
  }
}

// Clears the compiler's pointers to the cache of tp_cache_addr, of each image
// that uses the variable, when the cache is freed (the end of the runtime) or
// abandoned (fork()), so that the next use asks __kmpc_threadprivate_cached for
// a new one. Unless clear_images, only those that no image holds. A pointer
// whose image is unloaded is skipped (__kmp_compiler_cache_unloaded), and so is
// one that no longer points at this cache (see __kmp_move_compiler_cache).
// Called with __kmp_initz_lock held, or in the fork child.
void __kmp_clear_compiler_caches(kmp_cached_addr_t *tp_cache_addr,
                                 bool clear_images) {
  void **cache = tp_cache_addr->addr;
  __kmp_clear_compiler_cache(tp_cache_addr->compiler_cache,
                             tp_cache_addr->compiler_cache_image, cache,
                             clear_images);
  for (kmp_compiler_cache_t *other = tp_cache_addr->other_compiler_caches;
       other; other = other->next)
    __kmp_clear_compiler_cache(other->compiler_cache, other->image, cache,
                               clear_images);
}

// Records another compiler's pointer to the cache of tp_cache_addr: each image
// (the executable, a shared library) that uses the variable has its own, which
// a resize must move and the end of the runtime and fork() must clear. A
// pointer that the runtime has is given again with its image: an image loaded
// where an unloaded one was may have its pointer at the same address. Called
// with __kmp_tp_cached_lock held.
static void __kmp_add_compiler_cache(kmp_cached_addr_t *tp_cache_addr,
                                     void ***cache, void *image) {
  if (tp_cache_addr->compiler_cache == cache) {
    tp_cache_addr->compiler_cache_image = image;
    return;
  }
  for (kmp_compiler_cache_t *other = tp_cache_addr->other_compiler_caches;
       other; other = other->next)
    if (other->compiler_cache == cache) {
      other->image = image;
      return;
    }
  kmp_compiler_cache_t *other =
      (kmp_compiler_cache_t *)__kmp_allocate(sizeof(kmp_compiler_cache_t));
  other->compiler_cache = cache;
  other->image = image;
  other->next = tp_cache_addr->other_compiler_caches;
  tp_cache_addr->other_compiler_caches = other;
}

/*!
 @ingroup THREADPRIVATE
 @param loc source location information
 @param global_tid  global thread number
 @param data  pointer to data to privatize
 @param size  size of data to privatize
 @param cache  pointer to cache
 @return pointer to private storage

 Allocate private storage for threadprivate data.
*/
void *
__kmpc_threadprivate_cached(ident_t *loc,
                            kmp_int32 global_tid, // gtid.
                            void *data, // Pointer to original global variable.
                            size_t size, // Size of original global variable.
                            void ***cache) {
  KC_TRACE(10, ("__kmpc_threadprivate_cached: T#%d called with cache: %p, "
                "address: %p, size: %" KMP_SIZE_T_SPEC "\n",
                global_tid, *cache, data, size));

  if (TCR_PTR(*cache) == 0) {
    // Found before the runtime's locks are taken, as the loader may take its
    // own, which it holds while it runs constructors that may use OpenMP.
    void *image = __kmp_compiler_cache_image(cache);
    __kmp_acquire_lock(&__kmp_global_lock, global_tid);

    if (TCR_PTR(*cache) == 0) {
      __kmp_acquire_bootstrap_lock(&__kmp_tp_cached_lock);
      // Compiler often passes in NULL cache, even if it's already been created
      void **my_cache;
      kmp_cached_addr_t *tp_cache_addr;
      // Look for an existing cache
      tp_cache_addr = __kmp_find_cache(data);
      if (!tp_cache_addr) { // Cache was never created; do it now
        __kmp_tp_cached = 1;
        KMP_ITT_IGNORE(my_cache = (void **)__kmp_allocate(
                           sizeof(void *) * __kmp_tp_capacity +
                           sizeof(kmp_cached_addr_t)););
        // No need to zero the allocated memory; __kmp_allocate does that.
        KC_TRACE(50, ("__kmpc_threadprivate_cached: T#%d allocated cache at "
                      "address %p\n",
                      global_tid, my_cache));
        /* TODO: free all this memory in __kmp_common_destroy using
         * __kmp_threadpriv_cache_list */
        /* Add address of mycache to linked list for cleanup later  */
        tp_cache_addr = (kmp_cached_addr_t *)&my_cache[__kmp_tp_capacity];
        tp_cache_addr->addr = my_cache;
        tp_cache_addr->data = data;
        tp_cache_addr->compiler_cache = cache;
        tp_cache_addr->compiler_cache_image = image;
        tp_cache_addr->next = __kmp_threadpriv_cache_list;
        __kmp_threadpriv_cache_list = tp_cache_addr;
      } else { // A cache was already created; use it
        my_cache = tp_cache_addr->addr;
        __kmp_add_compiler_cache(tp_cache_addr, cache, image);
      }
      KMP_MB();

      TCW_PTR(*cache, my_cache);
      __kmp_release_bootstrap_lock(&__kmp_tp_cached_lock);

      KMP_MB();
    }
    __kmp_release_lock(&__kmp_global_lock, global_tid);
  }

  void *ret;
  if ((ret = TCR_PTR((*cache)[global_tid])) == 0) {
    ret = __kmpc_threadprivate(loc, global_tid, data, (size_t)size);

    TCW_PTR((*cache)[global_tid], ret);
  }
  KC_TRACE(10,
           ("__kmpc_threadprivate_cached: T#%d exiting; return value = %p\n",
            global_tid, ret));
  return ret;
}

// This function should only be called when both __kmp_tp_cached_lock and
// kmp_forkjoin_lock are held.
void __kmp_threadprivate_resize_cache(int newCapacity) {
  KC_TRACE(10, ("__kmp_threadprivate_resize_cache: called with size: %d\n",
                newCapacity));

  kmp_cached_addr_t *ptr = __kmp_threadpriv_cache_list;

  while (ptr) {
    if (ptr->data) { // this location has an active cache; resize it
      void **my_cache;
      KMP_ITT_IGNORE(my_cache =
                         (void **)__kmp_allocate(sizeof(void *) * newCapacity +
                                                 sizeof(kmp_cached_addr_t)););
      // No need to zero the allocated memory; __kmp_allocate does that.
      KC_TRACE(50, ("__kmp_threadprivate_resize_cache: allocated cache at %p\n",
                    my_cache));
      // Now copy old cache into new cache
      void **old_cache = ptr->addr;
      for (int i = 0; i < __kmp_tp_capacity; ++i) {
        my_cache[i] = old_cache[i];
      }

      // Add address of new my_cache to linked list for cleanup later
      kmp_cached_addr_t *tp_cache_addr;
      tp_cache_addr = (kmp_cached_addr_t *)&my_cache[newCapacity];
      tp_cache_addr->addr = my_cache;
      tp_cache_addr->data = ptr->data;
      tp_cache_addr->compiler_cache = ptr->compiler_cache;
      tp_cache_addr->compiler_cache_image = ptr->compiler_cache_image;
      tp_cache_addr->other_compiler_caches = ptr->other_compiler_caches;
      ptr->other_compiler_caches = NULL;
      tp_cache_addr->next = __kmp_threadpriv_cache_list;
      __kmp_threadpriv_cache_list = tp_cache_addr;

      // Copy new cache to compiler's location: We can copy directly
      // to (*compiler_cache) if compiler guarantees it will keep
      // using the same location for the cache. This is not yet true
      // for some compilers, in which case we have to check if
      // compiler_cache is still pointing at old cache, and if so, we
      // can point it at the new cache with an atomic compare&swap
      // operation. (Old method will always work, but we should shift
      // to new method (commented line below) when Intel and Clang
      // compilers use new method.) A pointer whose image is unloaded is
      // skipped.
      __kmp_move_compiler_cache(tp_cache_addr->compiler_cache,
                                tp_cache_addr->compiler_cache_image, old_cache,
                                my_cache);
      // TCW_PTR(*(tp_cache_addr->compiler_cache), my_cache);
      // The same for the other images' pointers to the cache.
      for (kmp_compiler_cache_t *other = tp_cache_addr->other_compiler_caches;
           other; other = other->next)
        __kmp_move_compiler_cache(other->compiler_cache, other->image,
                                  old_cache, my_cache);

      // If the store doesn't happen here, the compiler's old behavior will
      // inevitably call __kmpc_threadprivate_cache with a new location for the
      // cache, and that function will store the resized cache there at that
      // point.

      // Nullify old cache's data pointer so we skip it next time
      ptr->data = NULL;
    }
    ptr = ptr->next;
  }
  // After all caches are resized, update __kmp_tp_capacity to the new size
  *(volatile int *)&__kmp_tp_capacity = newCapacity;
}

/*!
 @ingroup THREADPRIVATE
 @param loc source location information
 @param data  pointer to data being privatized
 @param ctor  pointer to constructor function for data
 @param cctor  pointer to copy constructor function for data
 @param dtor  pointer to destructor function for data
 @param vector_length length of the vector (bytes or elements?)
 Register vector constructors and destructors for thread private data.
*/
void __kmpc_threadprivate_register_vec(ident_t *loc, void *data,
                                       kmpc_ctor_vec ctor, kmpc_cctor_vec cctor,
                                       kmpc_dtor_vec dtor,
                                       size_t vector_length) {
  struct shared_common *d_tn, **lnk_tn;

  KC_TRACE(10, ("__kmpc_threadprivate_register_vec: called\n"));

#ifdef USE_CHECKS_COMMON
  /* copy constructor must be zero for current code gen (Nov 2002 - jph) */
  KMP_ASSERT(cctor == 0);
#endif /* USE_CHECKS_COMMON */

  d_tn = __kmp_find_shared_task_common(
      &__kmp_threadprivate_d_table, -1,
      data); /* Only the global data table exists. */

  if (d_tn == 0) {
    d_tn = (struct shared_common *)__kmp_allocate(sizeof(struct shared_common));
    d_tn->gbl_addr = data;

    d_tn->ct.ctorv = ctor;
    d_tn->cct.cctorv = cctor;
    d_tn->dt.dtorv = dtor;
    d_tn->is_vec = TRUE;
    d_tn->vec_len = (size_t)vector_length;
    // d_tn->obj_init = 0;  // AC: __kmp_allocate zeroes the memory
    // d_tn->pod_init = 0;
    lnk_tn = &(__kmp_threadprivate_d_table.data[KMP_HASH(data)]);

    d_tn->next = *lnk_tn;
    *lnk_tn = d_tn;
  }
}

// Frees the caches, and clears the compiler's pointers to them: those that
// images hold only if clear_images, not when the library is unloaded, after
// which no image uses them, so that the loader is not asked about images
// unloaded before. Those that no image holds (code compiled at run time, which
// may outlive the library) need no loader and are always cleared.
void __kmp_cleanup_threadprivate_caches(bool clear_images) {
  kmp_cached_addr_t *ptr = __kmp_threadpriv_cache_list;

  // A list that fork() left is not for the end, which asks the loader itself.
  if (__kmp_unloaded_caches) {
    __kmp_free(__kmp_unloaded_caches);
    __kmp_unloaded_caches = NULL;
  }
  while (ptr) {
    void **cache = ptr->addr;
    __kmp_threadpriv_cache_list = ptr->next;
    // The compiler's pointers to the cache, which is freed below.
    __kmp_clear_compiler_caches(ptr, clear_images);
    ptr->compiler_cache = NULL;
    kmp_compiler_cache_t *other = ptr->other_compiler_caches;
    while (other) {
      kmp_compiler_cache_t *next = other->next;
      __kmp_free(other);
      other = next;
    }
    ptr->other_compiler_caches = NULL;
    ptr->data = NULL;
    ptr->addr = NULL;
    ptr->next = NULL;
    // Threadprivate data pointed at by cache entries are destroyed at end of
    // __kmp_launch_thread with __kmp_common_destroy_gtid.
    __kmp_free(cache); // implicitly frees ptr too
    ptr = __kmp_threadpriv_cache_list;
  }
}
