#include "nanowasm.h"

#include <stdlib.h>
#include <string.h>

#define NW_PAGE_SIZE         65536u
#define NW_GC_COMMIT_CHUNK   (256u * 1024u)
#define NW_GC_INIT_THRESHOLD (2u * 1024u * 1024u)
#define NW_GC_STACK_SLOTS    32768u

/* ---------- Linear Memory ---------- */

int nw_mem_init(NwVM *vm, uint32_t initial_pages, uint32_t max_pages) {
    uint64_t limit_bytes = vm->limits.max_memory_bytes;
    uint64_t mod_max_bytes = (uint64_t)max_pages * NW_PAGE_SIZE;
    if (mod_max_bytes < limit_bytes) limit_bytes = mod_max_bytes;
    if (limit_bytes < NW_PAGE_SIZE) limit_bytes = NW_PAGE_SIZE;
    limit_bytes = (limit_bytes + NW_PAGE_SIZE - 1ULL) & ~((uint64_t)NW_PAGE_SIZE - 1ULL);

    uint64_t init_bytes = (uint64_t)initial_pages * NW_PAGE_SIZE;
    if (init_bytes > limit_bytes) {
        nw_set_error(vm, "initial linear memory exceeds max_memory_bytes");
        return 0;
    }
#if UINTPTR_MAX <= 0xFFFFFFFFu
    /* Keep 32-bit virtual reservations bounded so multiple VMs fit in 32-bit address space. */
    uint64_t max_32_mem = 32ULL * 1024 * 1024;
    if (init_bytes > max_32_mem) max_32_mem = init_bytes;
    if (max_32_mem > 512ULL * 1024 * 1024) {
        nw_set_error(vm, "initial linear memory exceeds 32-bit address space limit");
        return 0;
    }
    if (limit_bytes > max_32_mem) limit_bytes = max_32_mem;
#endif
    void *base = nw_vmem_reserve((size_t)limit_bytes);
#if UINTPTR_MAX <= 0xFFFFFFFFu
    while (!base && limit_bytes > init_bytes && limit_bytes > 4ULL * 1024 * 1024) {
        uint64_t next = limit_bytes / 2ULL;
        if (next < init_bytes) next = init_bytes;
        if (next < NW_PAGE_SIZE) next = NW_PAGE_SIZE;
        next = (next + NW_PAGE_SIZE - 1ULL) & ~((uint64_t)NW_PAGE_SIZE - 1ULL);
        if (next >= limit_bytes) break;
        limit_bytes = next;
        base = nw_vmem_reserve((size_t)limit_bytes);
    }
#endif
    if (!base) {
        nw_set_error(vm, "failed to reserve linear memory");
        return 0;
    }
    if (init_bytes > 0 && !nw_vmem_commit_rw(base, (size_t)init_bytes)) {
        nw_vmem_release(base, (size_t)limit_bytes);
        nw_set_error(vm, "failed to commit initial linear memory");
        return 0;
    }
    vm->mem_base = (uint8_t *)base;
    vm->mem_size = init_bytes;
    vm->mem_committed = init_bytes;
    vm->mem_max_bytes = limit_bytes;
    vm->has_memory = 1;
    return 1;
}

void nw_mem_destroy(NwVM *vm) {
    if (vm->mem_base) {
        nw_vmem_release(vm->mem_base, (size_t)vm->mem_max_bytes);
        vm->mem_base = NULL;
        vm->mem_size = 0;
        vm->mem_committed = 0;
        vm->mem_max_bytes = 0;
        vm->has_memory = 0;
    }
}

int32_t nw_mem_grow(NwVM *vm, uint32_t delta_pages) {
    if (!vm->has_memory) return -1;
    uint32_t old_pages = (uint32_t)(vm->mem_size / NW_PAGE_SIZE);
    if (delta_pages == 0) return (int32_t)old_pages;
    if ((uint64_t)delta_pages > (vm->mem_max_bytes - vm->mem_size) / NW_PAGE_SIZE) return -1;
    uint64_t new_size = vm->mem_size + (uint64_t)delta_pages * NW_PAGE_SIZE;
    if (new_size > vm->mem_committed) {
        if (!nw_vmem_commit_rw(vm->mem_base + vm->mem_committed, (size_t)(new_size - vm->mem_committed))) {
            return -1;
        }
        vm->mem_committed = new_size;
    }
    vm->mem_size = new_size;
    return (int32_t)old_pages;
}

int nw_vm_mem_read(NwVM *vm, uint32_t offset, uint8_t *dst, size_t len) {
    if (!vm->has_memory || (uint64_t)offset + len > vm->mem_size) {
        nw_set_error(vm, "linear memory read out of bounds");
        return 0;
    }
    if (len > 0) memcpy(dst, vm->mem_base + offset, len);
    return 1;
}

int nw_vm_mem_write(NwVM *vm, uint32_t offset, const uint8_t *src, size_t len) {
    if (!vm->has_memory || (uint64_t)offset + len > vm->mem_size) {
        nw_set_error(vm, "linear memory write out of bounds");
        return 0;
    }
    if (len > 0) memcpy(vm->mem_base + offset, src, len);
    return 1;
}

/* ---------- Compact 32-bit Cheney Semi-Space GC ---------- */

static int gc_ensure_committed(NwVM *vm, uint32_t half, uint32_t needed_in_half) {
    if (needed_in_half <= vm->gc_committed[half]) return 1;
    if (needed_in_half > vm->gc_space_size) return 0;
    uint32_t target = (needed_in_half + NW_GC_COMMIT_CHUNK - 1u) & ~(NW_GC_COMMIT_CHUNK - 1u);
    if (target > vm->gc_space_size) target = vm->gc_space_size;
    uint32_t base_off = half * vm->gc_space_size;
    uint32_t prev = vm->gc_committed[half];
    if (!nw_vmem_commit_rw(vm->gc_base + base_off + prev, target - prev)) return 0;
    vm->gc_committed[half] = target;
    return 1;
}

int nw_gc_init(NwVM *vm) {
    uint64_t cap = vm->limits.max_gc_bytes;
    if (cap < 4ULL * 1024 * 1024) cap = 4ULL * 1024 * 1024;
#if UINTPTR_MAX <= 0xFFFFFFFFu
    /* Keep 32-bit GC semispace reservations bounded (2x 32 MiB max) and back off under fragmentation. */
    if (cap > 32ULL * 1024 * 1024) cap = 32ULL * 1024 * 1024;
#else
    if (cap > 512ULL * 1024 * 1024) cap = 512ULL * 1024 * 1024;
#endif
    uint32_t space = (uint32_t)((cap + NW_GC_COMMIT_CHUNK - 1ULL) & ~((uint64_t)NW_GC_COMMIT_CHUNK - 1ULL));

    void *arena = nw_vmem_reserve((size_t)space * 2u);
#if UINTPTR_MAX <= 0xFFFFFFFFu
    while (!arena && space > 4u * 1024u * 1024u) {
        uint32_t next = (space / 2u) & ~(NW_GC_COMMIT_CHUNK - 1u);
        if (next < 4u * 1024u * 1024u) next = 4u * 1024u * 1024u;
        if (next >= space) break;
        space = next;
        arena = nw_vmem_reserve((size_t)space * 2u);
    }
#endif
    if (!arena) {
        nw_set_error(vm, "failed to reserve GC arena");
        return 0;
    }
    vm->gc_base = (uint8_t *)arena;
    vm->gc_space_size = space;
    vm->gc_active_half = 0;
    vm->gc_committed[0] = 0;
    vm->gc_committed[1] = 0;
    uint32_t init_thresh = NW_GC_INIT_THRESHOLD;
    if (init_thresh > space) init_thresh = space;
    vm->gc_threshold = init_thresh;

    if (!gc_ensure_committed(vm, 0, init_thresh)) {
        nw_vmem_release(arena, (size_t)space * 2u);
        vm->gc_base = NULL;
        return 0;
    }
    vm->gc_bump = 8u;
    vm->gc_limit = vm->gc_threshold;

    size_t gcs_bytes = (size_t)NW_GC_STACK_SLOTS * sizeof(uint32_t);
    void *gcs = nw_vmem_alloc_rw(gcs_bytes);
    if (!gcs) {
        nw_vmem_release(arena, (size_t)space * 2u);
        vm->gc_base = NULL;
        return 0;
    }
    vm->gc_stack_base = (uint32_t *)gcs;
    vm->gc_stack_limit = vm->gc_stack_base + NW_GC_STACK_SLOTS;
    return 1;
}

void nw_gc_destroy(NwVM *vm) {
    if (vm->gc_base) {
        nw_vmem_release(vm->gc_base, (size_t)vm->gc_space_size * 2u);
        vm->gc_base = NULL;
    }
    if (vm->gc_stack_base) {
        nw_vmem_free_rw(vm->gc_stack_base, (size_t)NW_GC_STACK_SLOTS * sizeof(uint32_t));
        vm->gc_stack_base = NULL;
        vm->gc_stack_limit = NULL;
    }
}

static uint32_t gc_object_size(const NwVM *vm, const NwObjHeader *hdr) {
    uint32_t tid = hdr->type_word & NW_TYPE_ID_MASK;
    if (tid == NW_TYPE_EXN_BOX) return (uint32_t)sizeof(NwExnBox);
    const NwCanonType *ct = &vm->types[tid];
    if (nw_ct_kind(ct) == NW_TYPE_STRUCT) return ct->size_bytes;
    uint64_t bytes = (uint64_t)NW_OBJ_HDR_BYTES + (uint64_t)hdr->len_or_aux * ct->count;
    return (uint32_t)((bytes + 7ULL) & ~7ULL);
}

static uint32_t gc_evacuate(NwVM *vm, uint32_t old_ref, uint32_t to_half, uint32_t *to_bump) {
    if (!NW_REF_IS_HEAP(old_ref)) return old_ref;
    uint32_t to_base = to_half * vm->gc_space_size;
    if (old_ref >= to_base && old_ref < to_base + vm->gc_space_size) return old_ref;

    NwObjHeader *old_hdr = (NwObjHeader *)(vm->gc_base + old_ref);
    if (old_hdr->type_word & NW_TYPE_FWD_MASK) return old_hdr->len_or_aux;

    uint32_t sz = gc_object_size(vm, old_hdr);
    uint32_t new_ref = *to_bump;
    uint32_t needed = (new_ref - to_base) + sz;
    if (!gc_ensure_committed(vm, to_half, needed)) nw_vm_trap(vm, NW_TRAP_OOM);
    memcpy(vm->gc_base + new_ref, old_hdr, sz);
    *to_bump = new_ref + sz;

    old_hdr->type_word |= NW_TYPE_FWD_MASK;
    old_hdr->len_or_aux = new_ref;
    return new_ref;
}

void nw_gc_collect(NwVM *vm, uint32_t *cur_gc_sp) {
    uint32_t from_half = vm->gc_active_half;
    uint32_t to_half = from_half ^ 1u;
    uint32_t from_base = from_half * vm->gc_space_size;
    uint32_t to_base = to_half * vm->gc_space_size;

    uint32_t to_bump = to_base + 8u;
    uint32_t scan = to_bump;

    for (uint32_t i = 0; i < vm->ref_global_count; i++) {
        uint32_t gid = vm->ref_global_ids[i];
        uint32_t r = (uint32_t)vm->globals[gid];
        if (NW_REF_IS_HEAP(r)) {
            vm->globals[gid] = gc_evacuate(vm, r, to_half, &to_bump);
        }
    }
    if (cur_gc_sp && cur_gc_sp > vm->gc_stack_base) {
        for (uint32_t *p = vm->gc_stack_base; p < cur_gc_sp; p++) {
            uint32_t r = *p;
            if (NW_REF_IS_HEAP(r)) *p = gc_evacuate(vm, r, to_half, &to_bump);
        }
    }
    if (NW_REF_IS_HEAP(vm->caught_val0)) vm->caught_val0 = gc_evacuate(vm, vm->caught_val0, to_half, &to_bump);
    if (NW_REF_IS_HEAP(vm->caught_val1)) vm->caught_val1 = gc_evacuate(vm, vm->caught_val1, to_half, &to_bump);
    if (NW_REF_IS_HEAP(vm->uncaught_exn_ref)) vm->uncaught_exn_ref = gc_evacuate(vm, vm->uncaught_exn_ref, to_half, &to_bump);

    while (scan < to_bump) {
        NwObjHeader *hdr = (NwObjHeader *)(vm->gc_base + scan);
        uint32_t tid = hdr->type_word & NW_TYPE_ID_MASK;
        if (tid == NW_TYPE_EXN_BOX) {
            NwExnBox *eb = (NwExnBox *)hdr;
            if (NW_REF_IS_HEAP(eb->payload_ref)) {
                eb->payload_ref = gc_evacuate(vm, eb->payload_ref, to_half, &to_bump);
            }
            scan += (uint32_t)sizeof(NwExnBox);
            continue;
        }
        const NwCanonType *ct = &vm->types[tid];
        if (nw_ct_kind(ct) == NW_TYPE_STRUCT) {
            if (nw_ct_has_refs(ct)) {
                const NwFieldDesc *fs = &vm->fields[ct->data_off];
                for (uint16_t f = 0; f < ct->count; f++) {
                    if (fs[f].kind == NW_VAL_REF) {
                        uint32_t *slot = (uint32_t *)((uint8_t *)hdr + fs[f].offset);
                        if (NW_REF_IS_HEAP(*slot)) *slot = gc_evacuate(vm, *slot, to_half, &to_bump);
                    }
                }
            }
            scan += ct->size_bytes;
        } else {
            uint32_t len = hdr->len_or_aux;
            if (ct->size_bytes == NW_VAL_REF) {
                uint32_t *elems = (uint32_t *)((uint8_t *)hdr + NW_OBJ_HDR_BYTES);
                for (uint32_t j = 0; j < len; j++) {
                    if (NW_REF_IS_HEAP(elems[j])) elems[j] = gc_evacuate(vm, elems[j], to_half, &to_bump);
                }
            }
            uint64_t bytes = (uint64_t)NW_OBJ_HDR_BYTES + (uint64_t)len * ct->count;
            scan += (uint32_t)((bytes + 7ULL) & ~7ULL);
        }
    }

    uint32_t live_bytes = to_bump - (to_base + 8u);
    vm->gc_active_half = to_half;
    vm->gc_bump = to_bump;
    vm->gc_last_live_bytes = live_bytes;
    vm->gc_collections++;

    uint32_t next_thresh = live_bytes * 2u + 1024u * 1024u;
    if (next_thresh < NW_GC_INIT_THRESHOLD) next_thresh = NW_GC_INIT_THRESHOLD;
    if (next_thresh > vm->gc_space_size) next_thresh = vm->gc_space_size;
    vm->gc_threshold = next_thresh;

    /* Retain a modest working set in the inactive semispace during active execution so
     * back-to-back GC flips do not thrash madvise/mprotect/page-faults; nw_vm_trim_idle
     * reclaims the entire inactive semispace once the VM becomes idle. */
#if UINTPTR_MAX <= 0xFFFFFFFFu
    uint32_t retain_floor = 4u * 1024u * 1024u;
#else
    uint32_t retain_floor = 8u * 1024u * 1024u;
#endif
    uint32_t retain = next_thresh > retain_floor ? next_thresh : retain_floor;
    retain = (retain + NW_GC_COMMIT_CHUNK - 1u) & ~(NW_GC_COMMIT_CHUNK - 1u);
    if (retain > vm->gc_space_size) retain = vm->gc_space_size;
    if (vm->gc_committed[from_half] > retain) {
        nw_vmem_decommit(vm->gc_base + from_base + retain, vm->gc_committed[from_half] - retain);
        vm->gc_committed[from_half] = retain;
    }

    uint32_t target_limit = next_thresh;
    if (vm->gc_committed[to_half] < target_limit) target_limit = vm->gc_committed[to_half];
    vm->gc_limit = to_base + target_limit;
}

uint32_t nw_gc_alloc_slow(
    NwVM *vm,
    uint32_t size_bytes,
    uint32_t type_word,
    uint32_t len_or_aux,
    uint32_t *cur_gc_sp
) {
    size_bytes = (size_bytes + 7u) & ~7u;
    if (size_bytes > vm->gc_space_size - 8u) nw_vm_trap(vm, NW_TRAP_OOM);
    uint32_t half = vm->gc_active_half;
    uint32_t base_off = half * vm->gc_space_size;
    uint32_t used = vm->gc_bump - base_off;

    if (used + size_bytes <= vm->gc_threshold && gc_ensure_committed(vm, half, used + size_bytes)) {
        uint32_t lim = vm->gc_committed[half];
        if (lim > vm->gc_threshold) lim = vm->gc_threshold;
        vm->gc_limit = base_off + lim;
        uint32_t ref = vm->gc_bump;
        vm->gc_bump = ref + size_bytes;
        vm->gc_total_alloc_bytes += size_bytes;
        NwObjHeader *h = (NwObjHeader *)(vm->gc_base + ref);
        h->type_word = type_word;
        h->len_or_aux = len_or_aux;
        if (size_bytes > NW_OBJ_HDR_BYTES) memset((uint8_t *)h + NW_OBJ_HDR_BYTES, 0, size_bytes - NW_OBJ_HDR_BYTES);
        return ref;
    }

    nw_gc_collect(vm, cur_gc_sp);
    half = vm->gc_active_half;
    base_off = half * vm->gc_space_size;
    used = vm->gc_bump - base_off;
    if (used + size_bytes > vm->gc_space_size || !gc_ensure_committed(vm, half, used + size_bytes)) {
        nw_vm_trap(vm, NW_TRAP_OOM);
    }
    if (used + size_bytes > vm->gc_threshold) {
        uint32_t nt = used + size_bytes + 1024u * 1024u;
        if (nt > vm->gc_space_size) nt = vm->gc_space_size;
        vm->gc_threshold = nt;
    }
    uint32_t lim = vm->gc_committed[half];
    if (lim > vm->gc_threshold) lim = vm->gc_threshold;
    vm->gc_limit = base_off + lim;

    uint32_t ref = vm->gc_bump;
    vm->gc_bump = ref + size_bytes;
    vm->gc_total_alloc_bytes += size_bytes;
    NwObjHeader *h = (NwObjHeader *)(vm->gc_base + ref);
    h->type_word = type_word;
    h->len_or_aux = len_or_aux;
    if (size_bytes > NW_OBJ_HDR_BYTES) memset((uint8_t *)h + NW_OBJ_HDR_BYTES, 0, size_bytes - NW_OBJ_HDR_BYTES);
    return ref;
}

uint32_t nw_gc_alloc_array(NwVM *vm, uint32_t canon_type_id, uint32_t len, uint32_t *cur_gc_sp) {
    if (canon_type_id >= vm->type_count) nw_vm_trap(vm, NW_TRAP_COMPILE_ERR);
    const NwCanonType *ct = &vm->types[canon_type_id];
    if (nw_ct_kind(ct) != NW_TYPE_ARRAY) nw_vm_trap(vm, NW_TRAP_COMPILE_ERR);
    uint64_t bytes = (uint64_t)NW_OBJ_HDR_BYTES + (uint64_t)len * ct->count;
    if (bytes > vm->gc_space_size - 16u) nw_vm_trap(vm, NW_TRAP_OOM);
    uint32_t sz = (uint32_t)((bytes + 7ULL) & ~7ULL);
    if (vm->gc_limit >= vm->gc_bump && vm->gc_limit - vm->gc_bump >= sz) {
        uint32_t ref = vm->gc_bump;
        vm->gc_bump = ref + sz;
        vm->gc_total_alloc_bytes += sz;
        NwObjHeader *h = (NwObjHeader *)(vm->gc_base + ref);
        h->type_word = canon_type_id;
        h->len_or_aux = len;
        if (sz > NW_OBJ_HDR_BYTES) memset((uint8_t *)h + NW_OBJ_HDR_BYTES, 0, sz - NW_OBJ_HDR_BYTES);
        return ref;
    }
    return nw_gc_alloc_slow(vm, sz, canon_type_id, len, cur_gc_sp);
}

uint32_t nw_gc_alloc_array_data(
    NwVM *vm,
    uint32_t mod_id,
    uint32_t canon_type_id,
    uint32_t data_idx,
    uint32_t data_off,
    uint32_t len,
    uint32_t *cur_gc_sp
) {
    if (mod_id >= vm->module_count || canon_type_id >= vm->type_count) nw_vm_trap(vm, NW_TRAP_COMPILE_ERR);
    const NwModule *mod = &vm->modules[mod_id];
    if (data_idx >= mod->data_seg_count) nw_vm_trap(vm, NW_TRAP_OOB_ARRAY);
    const NwDataSeg *seg = &mod->data_segs[data_idx];
    const NwCanonType *ct = &vm->types[canon_type_id];
    if (nw_ct_kind(ct) != NW_TYPE_ARRAY || ct->size_bytes == NW_VAL_REF) nw_vm_trap(vm, NW_TRAP_COMPILE_ERR);
    uint64_t byte_len = (uint64_t)len * ct->count;
    if (seg->dropped) {
        if (byte_len != 0 || data_off != 0) nw_vm_trap(vm, NW_TRAP_OOB_ARRAY);
    } else if ((uint64_t)data_off + byte_len > seg->len) {
        nw_vm_trap(vm, NW_TRAP_OOB_ARRAY);
    }
    uint32_t ref = nw_gc_alloc_array(vm, canon_type_id, len, cur_gc_sp);
    if (byte_len > 0) {
        memcpy(vm->gc_base + ref + NW_OBJ_HDR_BYTES, mod->wasm + seg->off + data_off, (size_t)byte_len);
    }
    return ref;
}

int nw_gc_array_copy(
    NwVM *vm,
    uint32_t dst_ref, uint32_t dst_i,
    uint32_t src_ref, uint32_t src_i,
    uint32_t len, uint32_t dst_type_id
) {
    if (dst_type_id >= vm->type_count) return NW_TRAP_COMPILE_ERR;
    const NwCanonType *dct = &vm->types[dst_type_id];
    if (nw_ct_kind(dct) != NW_TYPE_ARRAY) return NW_TRAP_COMPILE_ERR;
    if (dst_ref == NW_REF_NULL || src_ref == NW_REF_NULL) return NW_TRAP_NULL_REF;
    if (!NW_REF_IS_HEAP(dst_ref) || !NW_REF_IS_HEAP(src_ref)) return NW_TRAP_BAD_CAST;
    NwObjHeader *dh = (NwObjHeader *)(vm->gc_base + dst_ref);
    NwObjHeader *sh = (NwObjHeader *)(vm->gc_base + src_ref);
    uint32_t dtid = dh->type_word & NW_TYPE_ID_MASK;
    uint32_t stid = sh->type_word & NW_TYPE_ID_MASK;
    if (dtid >= vm->type_count || stid >= vm->type_count) return NW_TRAP_BAD_CAST;
    if (!nw_type_is_subtype(vm, dtid, dst_type_id)) return NW_TRAP_BAD_CAST;
    const NwCanonType *sct = &vm->types[stid];
    if (nw_ct_kind(sct) != NW_TYPE_ARRAY || sct->size_bytes != dct->size_bytes || sct->count != dct->count) {
        return NW_TRAP_BAD_CAST;
    }
    if ((uint64_t)dst_i + len > dh->len_or_aux || (uint64_t)src_i + len > sh->len_or_aux) return NW_TRAP_OOB_ARRAY;
    if (len > 0) {
        uint32_t esz = dct->count;
        uint8_t *dp = (uint8_t *)dh + NW_OBJ_HDR_BYTES + (size_t)dst_i * esz;
        const uint8_t *sp = (const uint8_t *)sh + NW_OBJ_HDR_BYTES + (size_t)src_i * esz;
        memmove(dp, sp, (size_t)len * esz);
    }
    return NW_TRAP_NONE;
}

void nw_vm_trim_idle(NwVM *vm, int evict_jit) {
    if (!vm) return;
    vm->caught_val0 = 0;
    vm->caught_val1 = 0;
    vm->uncaught_exn_ref = 0;
    nw_gc_collect(vm, vm->gc_stack_base);

    size_t page = nw_os_page_size();
    uint32_t half = vm->gc_active_half;
    uint32_t base_off = half * vm->gc_space_size;
    uint32_t used = vm->gc_bump - base_off;
    uint32_t keep = (uint32_t)(((size_t)used + page - 1u) & ~(page - 1u));
    if (keep < page) keep = (uint32_t)page;
    uint32_t idle_half = half ^ 1u;
    if (vm->gc_committed[idle_half] > 0) {
        nw_vmem_decommit(vm->gc_base + idle_half * vm->gc_space_size, vm->gc_committed[idle_half]);
        vm->gc_committed[idle_half] = 0;
    }
    if (vm->gc_committed[half] > keep) {
        nw_vmem_dontneed(vm->gc_base + base_off + keep, vm->gc_committed[half] - keep);
    }
    size_t gcs_bytes = (size_t)NW_GC_STACK_SLOTS * sizeof(uint32_t);
    if (gcs_bytes > page) {
        nw_vmem_dontneed((uint8_t *)vm->gc_stack_base + page, gcs_bytes - page);
    }
    for (uint32_t i = 0; i < vm->module_count; i++) {
        if (vm->modules[i].wasm_ownership == 1 && vm->modules[i].wasm) {
            nw_vmem_dontneed((void *)vm->modules[i].wasm, vm->modules[i].wasm_len);
        }
    }
    if (vm->nwm_is_mapped_file && vm->nwm_img && vm->nwm_img_len > 0) {
        nw_vmem_dontneed(vm->nwm_img, vm->nwm_img_len);
    }
    if (evict_jit) {
        nw_exec_evict_idle(vm);
    }
    nw_malloc_trim();
}

/* ---------- Subtyping & ref.test / ref.cast ---------- */

int nw_type_is_subtype(const NwVM *vm, uint32_t actual_id, uint32_t expected_id) {
    if (actual_id == expected_id) return 1;
    if (actual_id >= vm->type_count || expected_id >= vm->type_count) return 0;
    const NwCanonType *exp_t = &vm->types[expected_id];
    if (nw_ct_final(exp_t)) return 0;
    uint8_t exp_depth = exp_t->depth;
    uint32_t cur = actual_id;
    while (cur != NW_SUPER_NONE && vm->types[cur].depth > exp_depth) {
        cur = vm->types[cur].super_id;
    }
    return cur == expected_id;
}

int nw_ref_test_heap(const NwVM *vm, uint32_t ref, int32_t target_ht, int nullable) {
    if (ref == NW_REF_NULL) return nullable ? 1 : 0;
    if (target_ht < 0) {
        switch (target_ht) {
            case NW_HT_ANY:
            case NW_HT_EQ:
                if (NW_REF_IS_I31(ref)) return 1;
                if (!NW_REF_IS_HEAP(ref)) return 0;
                return (((NwObjHeader *)(vm->gc_base + ref))->type_word & NW_TYPE_ID_MASK) != NW_TYPE_EXN_BOX;
            case NW_HT_I31:
                return NW_REF_IS_I31(ref) ? 1 : 0;
            case NW_HT_STRUCT:
                if (!NW_REF_IS_HEAP(ref)) return 0;
                {
                    uint32_t tid = ((NwObjHeader *)(vm->gc_base + ref))->type_word & NW_TYPE_ID_MASK;
                    return tid != NW_TYPE_EXN_BOX && nw_ct_kind(&vm->types[tid]) == NW_TYPE_STRUCT;
                }
            case NW_HT_ARRAY:
                if (!NW_REF_IS_HEAP(ref)) return 0;
                {
                    uint32_t tid = ((NwObjHeader *)(vm->gc_base + ref))->type_word & NW_TYPE_ID_MASK;
                    return tid != NW_TYPE_EXN_BOX && nw_ct_kind(&vm->types[tid]) == NW_TYPE_ARRAY;
                }
            case NW_HT_FUNC:
                return NW_REF_IS_FUNC(ref) ? 1 : 0;
            case NW_HT_EXN:
                if (!NW_REF_IS_HEAP(ref)) return 0;
                return (((NwObjHeader *)(vm->gc_base + ref))->type_word & NW_TYPE_ID_MASK) == NW_TYPE_EXN_BOX;
            case NW_HT_EXTERN:
                return 1;
            default:
                return 0;
        }
    }
    uint32_t exp_tid = (uint32_t)target_ht;
    if (NW_REF_IS_FUNC(ref)) {
        uint32_t fid = NW_FUNC_ID(ref);
        if (fid >= vm->func_count) return 0;
        return nw_type_is_subtype(vm, vm->funcs[fid].type_id, exp_tid);
    }
    if (!NW_REF_IS_HEAP(ref)) return 0;
    uint32_t tid = ((NwObjHeader *)(vm->gc_base + ref))->type_word & NW_TYPE_ID_MASK;
    if (tid == NW_TYPE_EXN_BOX) return 0;
    return nw_type_is_subtype(vm, tid, exp_tid);
}

/* ---------- Lazy Immutable Global Initializer Evaluator ---------- */

static uint32_t read_uleb_s(NwVM *vm, const uint8_t *b, size_t *p, size_t end) {
    uint32_t r = 0; unsigned s = 0;
    for (int i = 0; i < 5; i++) {
        if (*p >= end) nw_vm_trap(vm, NW_TRAP_COMPILE_ERR);
        uint8_t c = b[(*p)++];
        r |= (uint32_t)(c & 0x7Fu) << s;
        if (!(c & 0x80u)) return r;
        s += 7;
    }
    nw_vm_trap(vm, NW_TRAP_COMPILE_ERR);
}

static int64_t read_sleb_s(NwVM *vm, const uint8_t *b, size_t *p, size_t end) {
    uint64_t r = 0; unsigned s = 0;
    for (int i = 0; i < 10; i++) {
        if (*p >= end) nw_vm_trap(vm, NW_TRAP_COMPILE_ERR);
        uint8_t c = b[(*p)++];
        r |= (uint64_t)(c & 0x7Fu) << s;
        s += 7;
        if (!(c & 0x80u)) {
            if (s < 64 && (c & 0x40u)) r |= (~0ULL << s);
            return (int64_t)r;
        }
    }
    nw_vm_trap(vm, NW_TRAP_COMPILE_ERR);
}

typedef struct {
    uint64_t val;
    uint8_t  is_ref;
    uint32_t gc_slot_idx;
} ConstSlot;

static void write_field_val(uint8_t *dst, uint8_t kind, uint64_t val) {
    switch (kind) {
        case NW_VAL_I8:  *dst = (uint8_t)val; break;
        case NW_VAL_I16: { uint16_t v = (uint16_t)val; memcpy(dst, &v, 2); break; }
        case NW_VAL_I32: case NW_VAL_F32: case NW_VAL_REF: { uint32_t v = (uint32_t)val; memcpy(dst, &v, 4); break; }
        case NW_VAL_I64: case NW_VAL_F64: memcpy(dst, &val, 8); break;
        default: break;
    }
}

static inline void lazy_push_ref(NwVM *vm, ConstSlot *st, size_t *sp, uint32_t *cur_gc_sp, uint32_t **gsp, uint32_t r) {
    if (*sp >= 512u || *gsp >= vm->gc_stack_limit) nw_vm_trap(vm, NW_TRAP_STACK_OVERFLOW);
    **gsp = r;
    st[(*sp)++] = (ConstSlot){ r, 1, (uint32_t)(*gsp - cur_gc_sp) };
    (*gsp)++;
}

static uint32_t eval_lazy_global_depth(NwVM *vm, uint32_t global_id, uint32_t *cur_gc_sp, uint32_t depth) {
    if (depth > 64u) nw_vm_trap(vm, NW_TRAP_STACK_OVERFLOW);
    if (global_id >= vm->global_count) nw_vm_trap(vm, NW_TRAP_COMPILE_ERR);
    uint64_t cur = vm->globals[global_id];
    if (cur != NW_REF_UNINIT) return (uint32_t)cur;

    const NwGlobalMeta *gm = &vm->global_metas[global_id];
    if (gm->mod_id >= vm->module_count) nw_vm_trap(vm, NW_TRAP_COMPILE_ERR);
    const NwModule *mod = &vm->modules[gm->mod_id];
    const uint8_t *b = mod->wasm;
    size_t end = mod->wasm_len;
    size_t p = gm->init_off;

    ConstSlot st[512];
    size_t sp = 0;
    uint32_t *gsp = cur_gc_sp;

    while (1) {
        if (p >= end) nw_vm_trap(vm, NW_TRAP_COMPILE_ERR);
        uint8_t op = b[p++];
        if (op == 0x0B) break;
        if (op == 0x41) {
            if (sp >= 512u) nw_vm_trap(vm, NW_TRAP_STACK_OVERFLOW);
            st[sp++] = (ConstSlot){ (uint32_t)(int32_t)read_sleb_s(vm, b, &p, end), 0, 0 };
        } else if (op == 0x42) {
            if (sp >= 512u) nw_vm_trap(vm, NW_TRAP_STACK_OVERFLOW);
            st[sp++] = (ConstSlot){ (uint64_t)read_sleb_s(vm, b, &p, end), 0, 0 };
        } else if (op == 0x43) {
            if (sp >= 512u || p + 4 > end) nw_vm_trap(vm, NW_TRAP_COMPILE_ERR);
            uint32_t v = 0; memcpy(&v, b + p, 4); p += 4;
            st[sp++] = (ConstSlot){ v, 0, 0 };
        } else if (op == 0x44) {
            if (sp >= 512u || p + 8 > end) nw_vm_trap(vm, NW_TRAP_COMPILE_ERR);
            uint64_t v = 0; memcpy(&v, b + p, 8); p += 8;
            st[sp++] = (ConstSlot){ v, 0, 0 };
        } else if (op == 0xD0) {
            (void)read_sleb_s(vm, b, &p, end);
            lazy_push_ref(vm, st, &sp, cur_gc_sp, &gsp, NW_REF_NULL);
        } else if (op == 0xD2) {
            uint32_t fi = read_uleb_s(vm, b, &p, end);
            if (fi >= mod->func_count) nw_vm_trap(vm, NW_TRAP_COMPILE_ERR);
            lazy_push_ref(vm, st, &sp, cur_gc_sp, &gsp, NW_MAKE_FUNC(mod->func_map[fi]));
        } else if (op == 0x23) {
            uint32_t gi = read_uleb_s(vm, b, &p, end);
            if (gi >= mod->global_count) nw_vm_trap(vm, NW_TRAP_COMPILE_ERR);
            uint32_t ggid = mod->global_map[gi];
            uint64_t gv = vm->globals[ggid];
            if (gv == NW_REF_UNINIT && (vm->global_metas[ggid].flags & 2u)) {
                gv = eval_lazy_global_depth(vm, ggid, gsp, depth + 1u);
            }
            if (vm->global_metas[ggid].kind == NW_VAL_REF) {
                lazy_push_ref(vm, st, &sp, cur_gc_sp, &gsp, (uint32_t)gv);
            } else {
                if (sp >= 512u) nw_vm_trap(vm, NW_TRAP_STACK_OVERFLOW);
                st[sp++] = (ConstSlot){ gv, 0, 0 };
            }
        } else if (op == 0x6A || op == 0x6B || op == 0x6C || op == 0x7C || op == 0x7D || op == 0x7E) {
            if (sp < 2 || st[sp - 1].is_ref || st[sp - 2].is_ref) nw_vm_trap(vm, NW_TRAP_COMPILE_ERR);
            uint64_t r = st[--sp].val;
            if (op == 0x6A) st[sp - 1].val = (uint32_t)((uint32_t)st[sp - 1].val + (uint32_t)r);
            else if (op == 0x6B) st[sp - 1].val = (uint32_t)((uint32_t)st[sp - 1].val - (uint32_t)r);
            else if (op == 0x6C) st[sp - 1].val = (uint32_t)((uint32_t)st[sp - 1].val * (uint32_t)r);
            else if (op == 0x7C) st[sp - 1].val += r;
            else if (op == 0x7D) st[sp - 1].val -= r;
            else st[sp - 1].val *= r;
        } else if (op == 0xFB) {
            uint32_t sub = read_uleb_s(vm, b, &p, end);
            if (sub == 0 || sub == 1) {
                uint32_t ltid = read_uleb_s(vm, b, &p, end);
                if (ltid >= mod->type_count) nw_vm_trap(vm, NW_TRAP_COMPILE_ERR);
                uint32_t ctid = mod->type_map[ltid];
                const NwCanonType *ct = &vm->types[ctid];
                if (nw_ct_kind(ct) != NW_TYPE_STRUCT) nw_vm_trap(vm, NW_TRAP_COMPILE_ERR);
                uint32_t nf = (sub == 0) ? ct->count : 0;
                if (sp < nf) nw_vm_trap(vm, NW_TRAP_COMPILE_ERR);
                const NwFieldDesc *fs = &vm->fields[ct->data_off];
                size_t base_sp = sp - nf;
                for (uint32_t i = 0; i < nf; i++) {
                    if ((fs[i].kind == NW_VAL_REF) != (st[base_sp + i].is_ref != 0)) {
                        nw_vm_trap(vm, NW_TRAP_COMPILE_ERR);
                    }
                }
                uint32_t ref = nw_gc_alloc_slow(vm, ct->size_bytes, ctid, 0, gsp);
                if (sub == 0) {
                    uint8_t *obj = vm->gc_base + ref;
                    for (uint32_t i = 0; i < nf; i++) {
                        uint64_t fv = st[base_sp + i].is_ref
                            ? (uint64_t)cur_gc_sp[st[base_sp + i].gc_slot_idx]
                            : st[base_sp + i].val;
                        write_field_val(obj + fs[i].offset, fs[i].kind, fv);
                    }
                    for (size_t i = sp; i > base_sp; i--) if (st[i - 1].is_ref) gsp--;
                    sp = base_sp;
                }
                lazy_push_ref(vm, st, &sp, cur_gc_sp, &gsp, ref);
            } else if (sub == 6 || sub == 7) {
                uint32_t ltid = read_uleb_s(vm, b, &p, end);
                if (ltid >= mod->type_count) nw_vm_trap(vm, NW_TRAP_COMPILE_ERR);
                uint32_t ctid = mod->type_map[ltid];
                const NwCanonType *ct = &vm->types[ctid];
                if (nw_ct_kind(ct) != NW_TYPE_ARRAY) nw_vm_trap(vm, NW_TRAP_COMPILE_ERR);
                int has_init = (sub == 6);
                if (sp < (has_init ? 2u : 1u) || st[sp - 1].is_ref) nw_vm_trap(vm, NW_TRAP_COMPILE_ERR);
                uint32_t alen = (uint32_t)st[--sp].val;
                ConstSlot init_s = has_init ? st[sp - 1] : (ConstSlot){0, 0, 0};
                if (has_init && (ct->size_bytes == NW_VAL_REF) != (init_s.is_ref != 0)) {
                    nw_vm_trap(vm, NW_TRAP_COMPILE_ERR);
                }
                uint32_t ref = nw_gc_alloc_array(vm, ctid, alen, gsp);
                if (has_init) {
                    uint64_t iv = init_s.is_ref ? (uint64_t)cur_gc_sp[init_s.gc_slot_idx] : init_s.val;
                    uint8_t *elems = vm->gc_base + ref + NW_OBJ_HDR_BYTES;
                    for (uint32_t i = 0; i < alen; i++) {
                        write_field_val(elems + (size_t)i * ct->count, (uint8_t)ct->size_bytes, iv);
                    }
                    if (init_s.is_ref) gsp--;
                    sp--;
                }
                lazy_push_ref(vm, st, &sp, cur_gc_sp, &gsp, ref);
            } else if (sub == 8) {
                uint32_t ltid = read_uleb_s(vm, b, &p, end);
                uint32_t alen = read_uleb_s(vm, b, &p, end);
                if (ltid >= mod->type_count || alen > sp) nw_vm_trap(vm, NW_TRAP_COMPILE_ERR);
                uint32_t ctid = mod->type_map[ltid];
                const NwCanonType *ct = &vm->types[ctid];
                if (nw_ct_kind(ct) != NW_TYPE_ARRAY) nw_vm_trap(vm, NW_TRAP_COMPILE_ERR);
                size_t base_sp = sp - alen;
                for (uint32_t i = 0; i < alen; i++) {
                    if ((ct->size_bytes == NW_VAL_REF) != (st[base_sp + i].is_ref != 0)) {
                        nw_vm_trap(vm, NW_TRAP_COMPILE_ERR);
                    }
                }
                uint32_t ref = nw_gc_alloc_array(vm, ctid, alen, gsp);
                uint8_t *elems = vm->gc_base + ref + NW_OBJ_HDR_BYTES;
                for (uint32_t i = 0; i < alen; i++) {
                    uint64_t ev = st[base_sp + i].is_ref
                        ? (uint64_t)cur_gc_sp[st[base_sp + i].gc_slot_idx]
                        : st[base_sp + i].val;
                    write_field_val(elems + (size_t)i * ct->count, (uint8_t)ct->size_bytes, ev);
                }
                for (size_t i = sp; i > base_sp; i--) if (st[i - 1].is_ref) gsp--;
                sp = base_sp;
                lazy_push_ref(vm, st, &sp, cur_gc_sp, &gsp, ref);
            } else if (sub == 28) {
                if (sp < 1 || st[sp - 1].is_ref) nw_vm_trap(vm, NW_TRAP_COMPILE_ERR);
                uint32_t v = NW_MAKE_I31((uint32_t)st[--sp].val);
                lazy_push_ref(vm, st, &sp, cur_gc_sp, &gsp, v);
            } else {
                nw_vm_trap(vm, NW_TRAP_COMPILE_ERR);
            }
        } else {
            nw_vm_trap(vm, NW_TRAP_COMPILE_ERR);
        }
    }

    if (sp == 0 || !st[sp - 1].is_ref) nw_vm_trap(vm, NW_TRAP_COMPILE_ERR);
    uint32_t result = cur_gc_sp[st[sp - 1].gc_slot_idx];
    vm->globals[global_id] = result;
    return result;
}

uint32_t nw_eval_lazy_global(NwVM *vm, uint32_t global_id, uint32_t *cur_gc_sp) {
    return eval_lazy_global_depth(vm, global_id, cur_gc_sp, 0);
}
