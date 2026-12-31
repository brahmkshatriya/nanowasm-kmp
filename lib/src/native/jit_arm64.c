#include "nanowasm.h"
#include "jit_arm64_emit.h"

#if NW_BACKEND_ARM64

#include <stddef.h>
#include <stdlib.h>
#include <string.h>

/* ============================================================================
 * Cross-Platform ARM64 (AArch64) Lazy Baseline JIT (Linux/Android/macOS ARM64)
 *   - x19 = NwVM *vm (constant)
 *   - x20 = uint32_t *gc_sp (exact GC ref root top, synced at safepoints)
 *   - x21 = uint32_t *fn_gc_base (pinned per-function GC ref local/temp base)
 *   - x22 = uint8_t *gc_base (constant 2x semispace base)
 *   - x29 = FP, x30 = LR, SP always 16-byte aligned; x18 NEVER touched (Apple)
 *   - VLOC_X0: 1-register Top-of-Stack accumulator cache
 *   - All shared stubs in page 0 reachable by 4-byte B/BL rel26 (±128 MiB!)
 * ============================================================================ */

#define NW_JIT_ARENA_MAX   (16u * 1024u * 1024u)
#define NW_JIT_COMMIT_STEP (64u * 1024u)

typedef enum {
    NW_STUB_CALL_DISPATCH = 0,
    NW_STUB_INTERRUPT     = 1,
    NW_STUB_STRUCT_ALLOC  = 2,
    NW_STUB_LAZY_GLOBAL   = 3,
    NW_STUB_TRAP_UNREACH  = 4,
    NW_STUB_TRAP_OOB_MEM  = 5,
    NW_STUB_TRAP_NULL_REF = 6,
    NW_STUB_TRAP_BAD_CAST = 7,
    NW_STUB_TRAP_OOB_ARR  = 8,
    NW_STUB_TRAP_DIV_ZERO = 9,
    NW_STUB_TRAP_INT_OVF  = 10,
    NW_STUB_TRAP_STK_OVF  = 11,
    NW_STUB_PROLOGUE      = 12,
    NW_STUB_REF_TEST      = 13,
    NW_STUB_REF_CAST      = 14,
    NW_STUB_ARRAY_ALLOC   = 15,
    NW_STUB_ARRAY_DATA    = 16,
    NW_STUB_ARRAY_COPY    = 17,
    NW_STUB_ARRAY_FILL    = 18,
    NW_STUB_PUSH_EXN      = 19,
    NW_STUB_THROW         = 20,
    NW_STUB_THROW_REF     = 21,
    NW_STUB_TABLE_LOOKUP  = 22,
    NW_STUB_CALL_REF_LKP  = 23,
    NW_STUB_CHECK_OBJ     = 24,
    NW_STUB_ARRAY_LEN     = 25,
    NW_STUB_TABLE_SET     = 26,
    NW_STUB_COUNT         = 27,
} NwStubId;

typedef struct ClauseChunk {
    NwCatchClause      *base;
    size_t              used;
    size_t              cap;
    struct ClauseChunk *next;
} ClauseChunk;

struct NwJitArena {
    uint8_t     *base;
    size_t       used;
    size_t       committed;
    size_t       reserve_size;
    size_t       evict_base;
    ClauseChunk *clause_head;
    void        *stubs[NW_STUB_COUNT];
    int        (*enter_stub)(NwVM *vm, void *fn, const uint64_t *args, size_t arg_count, uint64_t *res_out);
    void       (*unwind_stub)(void *rip, uint64_t rbp, uint64_t rsp, uint32_t *gc_sp, NwVM *vm);
};

static void *nw_jit_compile_func(NwVM *vm, uint32_t func_id);
static void *nw_jit_compile_func_inner(NwVM *vm, uint32_t func_id);

static int a64_grow(A64Buf *c, size_t need) {
    if (c->oom) return 0;
    size_t ncap = c->cap ? c->cap * 2 : 128;
    while (ncap < c->len + need) ncap *= 2;
    uint32_t *nb = (uint32_t *)realloc(c->buf, ncap * sizeof(uint32_t));
    if (!nb) { c->oom = 1; return 0; }
    c->buf = nb;
    c->cap = ncap;
    return 1;
}

static void *jit_alloc_code(NwVM *vm, size_t bytes) {
    NwJitArena *a = vm->jit;
    size_t page = nw_os_page_size();
    bytes = (bytes + 3u) & ~3u;
    if (a->used + bytes > a->reserve_size) return NULL;
    if (a->used + bytes > a->committed) {
        size_t step = (a->evict_base == 0) ? page : NW_JIT_COMMIT_STEP;
        size_t target = (a->used + bytes + step - 1u) & ~(step - 1u);
        if (target > a->reserve_size) target = a->reserve_size;
        if (!nw_jit_vmem_commit(a->base, a->committed, target - a->committed)) return NULL;
        a->committed = target;
    }
    void *ptr = a->base + a->used;
    a->used += bytes;
    vm->jit_code_bytes += bytes;
    return ptr;
}

static NwCatchClause *jit_alloc_clauses(NwVM *vm, size_t count) {
    if (count == 0) return NULL;
    ClauseChunk *ch = vm->jit->clause_head;
    if (!ch || ch->used + count > ch->cap) {
        size_t cap = count > 256 ? count : 256;
        NwCatchClause *mem = (NwCatchClause *)calloc(cap, sizeof(NwCatchClause));
        if (!mem) return NULL;
        ClauseChunk *nc = (ClauseChunk *)malloc(sizeof(ClauseChunk));
        if (!nc) { free(mem); return NULL; }
        nc->base = mem; nc->used = 0; nc->cap = cap;
        nc->next = vm->jit->clause_head;
        vm->jit->clause_head = nc;
        ch = nc;
    }
    NwCatchClause *ptr = ch->base + ch->used;
    ch->used += count;
    return ptr;
}

static void *copy_stub(NwVM *vm, A64Buf *cb) {
    if (cb->oom) { free(cb->buf); memset(cb, 0, sizeof(*cb)); return NULL; }
    size_t bytes = cb->len * 4u;
    void *code = jit_alloc_code(vm, bytes);
    if (code) {
        if (!nw_jit_write_begin(code, bytes)) {
            free(cb->buf);
            memset(cb, 0, sizeof(*cb));
            return NULL;
        }
        memcpy(code, cb->buf, bytes);
        if (!nw_jit_write_end(code, bytes)) {
            free(cb->buf);
            memset(cb, 0, sizeof(*cb));
            return NULL;
        }
        nw_jit_flush_icache(code, bytes);
    }
    free(cb->buf);
    memset(cb, 0, sizeof(*cb));
    return code;
}

/* ---------- Shared Compact Stubs (Page 0 of JIT Arena) ---------- */

/* Call dispatch: w16 = func_id (zero-extended in x16); tail-jumps to compiled fn */
static void *emit_call_dispatch_stub(NwVM *vm) {
    A64Buf cb = {0};
    a64_ldr(&cb, 1, A64_X9, A64_VM, (int32_t)offsetof(NwVM, func_offs));
    a64_ldr_idx(&cb, 0, A64_X9, A64_X9, A64_X16, 1); /* w9 = func_offs[x16] */
    size_t slow = a64_cbz(&cb, 0, A64_X9);
    a64_ldr(&cb, 1, A64_X10, A64_VM, (int32_t)offsetof(NwVM, jit_base));
    a64_add_rr(&cb, 1, A64_X9, A64_X10, A64_X9);
    a64_br(&cb, A64_X9);

    /* Slow path: compile func_id in w16 while preserving x0..x7 and x29/x30 */
    a64_patch_b19(&cb, slow, cb.len);
    a64_stp_pre(&cb, A64_FP, A64_LR, A64_SP, -16);
    a64_stp_pre(&cb, A64_X0, A64_X1, A64_SP, -16);
    a64_stp_pre(&cb, A64_X2, A64_X3, A64_SP, -16);
    a64_stp_pre(&cb, A64_X4, A64_X5, A64_SP, -16);
    a64_stp_pre(&cb, A64_X6, A64_X7, A64_SP, -16);
    a64_mov_rr(&cb, 1, A64_X0, A64_VM);
    a64_mov_rr(&cb, 0, A64_X1, A64_X16);
    a64_call_abs(&cb, (void *)nw_jit_compile_func);
    a64_mov_rr(&cb, 1, A64_X9, A64_X0);
    a64_ldp_post(&cb, A64_X6, A64_X7, A64_SP, 16);
    a64_ldp_post(&cb, A64_X4, A64_X5, A64_SP, 16);
    a64_ldp_post(&cb, A64_X2, A64_X3, A64_SP, 16);
    a64_ldp_post(&cb, A64_X0, A64_X1, A64_SP, 16);
    a64_ldp_post(&cb, A64_FP, A64_LR, A64_SP, 16);
    a64_br(&cb, A64_X9);
    return copy_stub(vm, &cb);
}

static void *emit_interrupt_stub(NwVM *vm) {
    A64Buf cb = {0};
    a64_stp_pre(&cb, A64_FP, A64_LR, A64_SP, -16);
    a64_mov_rr(&cb, 1, A64_X0, A64_VM);
    a64_call_abs(&cb, (void *)nw_vm_check_interrupt);
    a64_ldp_post(&cb, A64_FP, A64_LR, A64_SP, 16);
    a64_ret(&cb);
    return copy_stub(vm, &cb);
}

/* Struct alloc: w1 = size_bytes, w2 = ctid, w3 = zero_fields, x20 = gc_sp -> w0 = ref */
static void *emit_struct_alloc_stub(NwVM *vm) {
    A64Buf cb = {0};
    a64_ldr(&cb, 0, A64_X0, A64_VM, (int32_t)offsetof(NwVM, gc_bump));
    a64_add_rr(&cb, 0, A64_X9, A64_X0, A64_X1);
    a64_ldr(&cb, 0, A64_X10, A64_VM, (int32_t)offsetof(NwVM, gc_limit));
    a64_cmp_rr(&cb, 0, A64_X9, A64_X10);
    size_t slow = a64_bcond(&cb, A64_HI);

    a64_str(&cb, 0, A64_X9, A64_VM, (int32_t)offsetof(NwVM, gc_bump));
    a64_add_rr(&cb, 1, A64_X11, A64_HEAP, A64_X0);
    a64_str(&cb, 0, A64_X2, A64_X11, 0);
    a64_str(&cb, 0, A64_ZR, A64_X11, 4);

    size_t no_zero = a64_cbz(&cb, 0, A64_X3);
    a64_add_imm(&cb, 1, A64_X12, A64_X11, 8);
    a64_add_rr(&cb, 1, A64_X13, A64_HEAP, A64_X9);
    size_t zloop = cb.len;
    a64_cmp_rr(&cb, 1, A64_X12, A64_X13);
    size_t zdone = a64_bcond(&cb, A64_HS);
    a64_str(&cb, 1, A64_ZR, A64_X12, 0);
    a64_add_imm(&cb, 1, A64_X12, A64_X12, 8);
    size_t zback = a64_b(&cb);
    a64_patch_b(&cb, zback, zloop);
    a64_patch_b19(&cb, zdone, cb.len);
    a64_patch_b19(&cb, no_zero, cb.len);
    a64_ret(&cb);

    a64_patch_b19(&cb, slow, cb.len);
    a64_stp_pre(&cb, A64_FP, A64_LR, A64_SP, -16);
    a64_mov_rr(&cb, 1, A64_X0, A64_VM);
    a64_mov_imm32(&cb, A64_X3, 0);
    a64_mov_rr(&cb, 1, A64_X4, A64_GC_SP);
    a64_call_abs(&cb, (void *)nw_gc_alloc_slow);
    a64_ldp_post(&cb, A64_FP, A64_LR, A64_SP, 16);
    a64_ret(&cb);
    return copy_stub(vm, &cb);
}

/* Lazy global: w1 = global_id, x20 = gc_sp -> w0 = ref */
static void *emit_lazy_global_stub(NwVM *vm) {
    A64Buf cb = {0};
    a64_stp_pre(&cb, A64_FP, A64_LR, A64_SP, -16);
    a64_mov_rr(&cb, 1, A64_X0, A64_VM);
    a64_mov_rr(&cb, 1, A64_X2, A64_GC_SP);
    a64_call_abs(&cb, (void *)nw_eval_lazy_global);
    a64_ldp_post(&cb, A64_FP, A64_LR, A64_SP, 16);
    a64_ret(&cb);
    return copy_stub(vm, &cb);
}

static void *emit_trap_stub(NwVM *vm, uint32_t trap_code) {
    A64Buf cb = {0};
    a64_mov_rr(&cb, 1, A64_X0, A64_VM);
    a64_mov_imm32(&cb, A64_X1, trap_code);
    a64_call_abs(&cb, (void *)nw_vm_trap);
    return copy_stub(vm, &cb);
}

static void *emit_c_stub(NwVM *vm, void *fn) {
    A64Buf cb = {0};
    a64_mov_imm64(&cb, A64_X17, (uint64_t)(uintptr_t)fn);
    a64_br(&cb, A64_X17);
    return copy_stub(vm, &cb);
}

/* Prologue guard: w11 = gc_bytes; preserves x0..x7, x19..x22, x29 */
static void *emit_prologue_stub(NwVM *vm) {
    A64Buf cb = {0};
    a64_ldr(&cb, 1, A64_X9, A64_VM, (int32_t)offsetof(NwVM, stack_limit));
    a64_cmp_sp(&cb, A64_X9);
    size_t ovf1 = a64_bcond(&cb, A64_LO);

    a64_add_rr(&cb, 1, A64_X10, A64_GC_BASE, A64_X11);
    a64_ldr(&cb, 1, A64_X9, A64_VM, (int32_t)offsetof(NwVM, gc_stack_limit));
    a64_cmp_rr(&cb, 1, A64_X10, A64_X9);
    size_t ovf2 = a64_bcond(&cb, A64_HI);

    a64_ldr(&cb, 0, A64_X9, A64_VM, (int32_t)offsetof(NwVM, interrupt_ctr));
    a64_subs_imm(&cb, 0, A64_X9, A64_X9, 1);
    a64_str(&cb, 0, A64_X9, A64_VM, (int32_t)offsetof(NwVM, interrupt_ctr));
    size_t intr = a64_bcond(&cb, A64_LE);
    a64_ret(&cb);

    a64_patch_b19(&cb, ovf1, cb.len);
    a64_patch_b19(&cb, ovf2, cb.len);
    a64_mov_rr(&cb, 1, A64_X0, A64_VM);
    a64_mov_imm32(&cb, A64_X1, NW_TRAP_STACK_OVERFLOW);
    a64_call_abs(&cb, (void *)nw_vm_trap);

    a64_patch_b19(&cb, intr, cb.len);
    a64_stp_pre(&cb, A64_FP, A64_LR, A64_SP, -16);
    a64_stp_pre(&cb, A64_X0, A64_X1, A64_SP, -16);
    a64_stp_pre(&cb, A64_X2, A64_X3, A64_SP, -16);
    a64_stp_pre(&cb, A64_X4, A64_X5, A64_SP, -16);
    a64_stp_pre(&cb, A64_X6, A64_X7, A64_SP, -16);
    a64_mov_rr(&cb, 1, A64_X0, A64_VM);
    a64_call_abs(&cb, (void *)nw_vm_check_interrupt);
    a64_ldp_post(&cb, A64_X6, A64_X7, A64_SP, 16);
    a64_ldp_post(&cb, A64_X4, A64_X5, A64_SP, 16);
    a64_ldp_post(&cb, A64_X2, A64_X3, A64_SP, 16);
    a64_ldp_post(&cb, A64_X0, A64_X1, A64_SP, 16);
    a64_ldp_post(&cb, A64_FP, A64_LR, A64_SP, 16);
    a64_ret(&cb);
    return copy_stub(vm, &cb);
}

/* Fast ref.test: w1 = ref, w2 = target_ht, w3 = nullable -> w0 = 0/1 */
static void *emit_ref_test_stub(NwVM *vm) {
    A64Buf cb = {0};
    a64_mov_rr(&cb, 0, A64_X1, A64_X1);
    size_t is_null = a64_cbz(&cb, 0, A64_X1);
    a64_mov_imm32(&cb, A64_X9, 7);
    a64_tst_rr(&cb, 0, A64_X1, A64_X9);
    size_t slow1 = a64_bcond(&cb, A64_NE);
    a64_ldr_idx(&cb, 0, A64_X9, A64_HEAP, A64_X1, 0);
    a64_cmp_rr(&cb, 0, A64_X9, A64_X2);
    size_t slow2 = a64_bcond(&cb, A64_NE);
    a64_mov_imm32(&cb, A64_X0, 1);
    a64_ret(&cb);

    a64_patch_b19(&cb, is_null, cb.len);
    a64_mov_rr(&cb, 0, A64_X0, A64_X3);
    a64_ret(&cb);

    a64_patch_b19(&cb, slow1, cb.len);
    a64_patch_b19(&cb, slow2, cb.len);
    a64_mov_rr(&cb, 1, A64_X0, A64_VM);
    a64_mov_imm64(&cb, A64_X17, (uint64_t)(uintptr_t)nw_ref_test_heap);
    a64_br(&cb, A64_X17);
    return copy_stub(vm, &cb);
}

/* Fast ref.cast: w1 = ref, w2 = target_ht, w3 = nullable -> w0 = ref (or traps BAD_CAST) */
static void *emit_ref_cast_stub(NwVM *vm) {
    A64Buf cb = {0};
    a64_mov_rr(&cb, 0, A64_X1, A64_X1);
    size_t is_null = a64_cbz(&cb, 0, A64_X1);
    a64_mov_imm32(&cb, A64_X9, 7);
    a64_tst_rr(&cb, 0, A64_X1, A64_X9);
    size_t slow1 = a64_bcond(&cb, A64_NE);
    a64_ldr_idx(&cb, 0, A64_X9, A64_HEAP, A64_X1, 0);
    a64_cmp_rr(&cb, 0, A64_X9, A64_X2);
    size_t slow2 = a64_bcond(&cb, A64_NE);
    a64_mov_rr(&cb, 0, A64_X0, A64_X1);
    a64_ret(&cb);

    a64_patch_b19(&cb, is_null, cb.len);
    size_t bad1 = a64_cbz(&cb, 0, A64_X3);
    a64_mov_imm32(&cb, A64_X0, 0);
    a64_ret(&cb);

    a64_patch_b19(&cb, slow1, cb.len);
    a64_patch_b19(&cb, slow2, cb.len);
    a64_stp_pre(&cb, A64_FP, A64_LR, A64_SP, -16);
    a64_stp_pre(&cb, A64_X1, A64_X2, A64_SP, -16);
    a64_mov_rr(&cb, 1, A64_X0, A64_VM);
    a64_call_abs(&cb, (void *)nw_ref_test_heap);
    size_t bad2 = a64_cbz(&cb, 0, A64_X0);
    a64_ldp_post(&cb, A64_X0, A64_X2, A64_SP, 16);
    a64_ldp_post(&cb, A64_FP, A64_LR, A64_SP, 16);
    a64_ret(&cb);

    a64_patch_b19(&cb, bad1, cb.len);
    a64_patch_b19(&cb, bad2, cb.len);
    a64_mov_rr(&cb, 1, A64_X0, A64_VM);
    a64_mov_imm32(&cb, A64_X1, NW_TRAP_BAD_CAST);
    a64_call_abs(&cb, (void *)nw_vm_trap);
    return copy_stub(vm, &cb);
}

/* Cold subtype check: w16 = ref, w17 = expected_ctid, x19 = vm; preserves x0..x15! */
static void *emit_check_obj_type_stub(NwVM *vm) {
    A64Buf cb = {0};
    a64_stp_pre(&cb, A64_FP, A64_LR, A64_SP, -16);
    a64_stp_pre(&cb, A64_X0, A64_X1, A64_SP, -16);
    a64_stp_pre(&cb, A64_X2, A64_X3, A64_SP, -16);
    a64_stp_pre(&cb, A64_X4, A64_X5, A64_SP, -16);
    a64_stp_pre(&cb, A64_X6, A64_X7, A64_SP, -16);
    a64_stp_pre(&cb, A64_X8, A64_X9, A64_SP, -16);
    a64_stp_pre(&cb, A64_X10, A64_X11, A64_SP, -16);
    a64_stp_pre(&cb, A64_X12, A64_X13, A64_SP, -16);
    a64_stp_pre(&cb, A64_X14, A64_X15, A64_SP, -16);
    a64_mov_rr(&cb, 1, A64_X0, A64_VM);
    a64_mov_rr(&cb, 0, A64_X1, A64_X16);
    a64_mov_rr(&cb, 0, A64_X2, A64_X17);
    a64_call_abs(&cb, (void *)nw_hlp_check_obj_type);
    a64_ldp_post(&cb, A64_X14, A64_X15, A64_SP, 16);
    a64_ldp_post(&cb, A64_X12, A64_X13, A64_SP, 16);
    a64_ldp_post(&cb, A64_X10, A64_X11, A64_SP, 16);
    a64_ldp_post(&cb, A64_X8, A64_X9, A64_SP, 16);
    a64_ldp_post(&cb, A64_X6, A64_X7, A64_SP, 16);
    a64_ldp_post(&cb, A64_X4, A64_X5, A64_SP, 16);
    a64_ldp_post(&cb, A64_X2, A64_X3, A64_SP, 16);
    a64_ldp_post(&cb, A64_X0, A64_X1, A64_SP, 16);
    a64_ldp_post(&cb, A64_FP, A64_LR, A64_SP, 16);
    a64_ret(&cb);
    return copy_stub(vm, &cb);
}

static void *emit_unwind_stub(NwVM *vm) {
    /* void unwind_stub(void *rip [x0], uint64_t rbp [x1], uint64_t rsp [x2], uint32_t *gc_sp [x3], NwVM *vm [x4]) */
    A64Buf cb = {0};
    a64_mov_rr(&cb, 1, A64_VM, A64_X4);
    a64_ldr(&cb, 1, A64_HEAP, A64_VM, (int32_t)offsetof(NwVM, gc_base));
    a64_mov_rr(&cb, 1, A64_GC_SP, A64_X3);
    a64_mov_rr(&cb, 1, A64_FP, A64_X1);
    a64_mov_sp(&cb, A64_SP, A64_X2);
    a64_ldr(&cb, 1, A64_GC_BASE, A64_FP, -8);
    a64_br(&cb, A64_X0);
    return copy_stub(vm, &cb);
}

static void *emit_enter_stub(NwVM *vm) {
    /* int enter_stub(NwVM *vm [x0], void *fn [x1], const uint64_t *args [x2], size_t arg_count [x3], uint64_t *res_out [x4]) */
    A64Buf cb = {0};
    a64_stp_pre(&cb, A64_FP, A64_LR, A64_SP, -16);
    a64_mov_sp(&cb, A64_FP, A64_SP);
    a64_stp_pre(&cb, A64_X19, A64_X20, A64_SP, -16);
    a64_stp_pre(&cb, A64_X21, A64_X22, A64_SP, -16);
    a64_stp_pre(&cb, A64_X23, A64_X24, A64_SP, -16);
    a64_stp_pre(&cb, A64_X25, A64_X26, A64_SP, -16);
    a64_stp_pre(&cb, A64_X27, A64_X28, A64_SP, -16);
    a64_stp_d_pre(&cb, 8, 9, A64_SP, -16);
    a64_stp_d_pre(&cb, 10, 11, A64_SP, -16);
    a64_stp_d_pre(&cb, 12, 13, A64_SP, -16);
    a64_stp_d_pre(&cb, 14, 15, A64_SP, -16);

    a64_mov_rr(&cb, 1, A64_VM, A64_X0);
    a64_mov_rr(&cb, 1, A64_X9, A64_X1);
    a64_mov_rr(&cb, 1, A64_X10, A64_X2);
    a64_mov_rr(&cb, 1, A64_X11, A64_X3);
    a64_mov_rr(&cb, 1, A64_X23, A64_X4);

    a64_ldr(&cb, 1, A64_GC_SP, A64_VM, (int32_t)offsetof(NwVM, gc_stack_base));
    a64_mov_rr(&cb, 1, A64_GC_BASE, A64_GC_SP);
    a64_ldr(&cb, 1, A64_HEAP, A64_VM, (int32_t)offsetof(NwVM, gc_base));

    a64_str(&cb, 1, A64_FP, A64_VM, (int32_t)offsetof(NwVM, entry_rbp));
    a64_mov_sp(&cb, A64_X12, A64_SP);
    a64_str(&cb, 1, A64_X12, A64_VM, (int32_t)offsetof(NwVM, entry_rsp));
    a64_mov_imm32(&cb, A64_X13, 768 * 1024);
    a64_sub_rr(&cb, 1, A64_X12, A64_X12, A64_X13);
    a64_str(&cb, 1, A64_X12, A64_VM, (int32_t)offsetof(NwVM, stack_limit));

    size_t rip_patch = a64_adr(&cb, A64_X12);
    a64_str(&cb, 1, A64_X12, A64_VM, (int32_t)offsetof(NwVM, entry_unwind_rip));

    /* Handle overflow args (arg_count > 8) */
    a64_subs_imm(&cb, 1, A64_ZR, A64_X11, 8);
    size_t no_ovf = a64_bcond(&cb, A64_LS);
    a64_sub_imm(&cb, 1, A64_X12, A64_X11, 8); /* x12 = ovf count */
    a64_add_imm(&cb, 1, A64_X13, A64_X12, 1);
    a64_lsr_imm(&cb, 1, A64_X13, A64_X13, 1);
    a64_lsl_imm(&cb, 1, A64_X13, A64_X13, 4); /* 16-byte aligned bytes */
    a64_sub_ext(&cb, 1, A64_SP, A64_SP, A64_X13);
    a64_add_imm(&cb, 1, A64_X14, A64_X10, 64);
    a64_mov_sp(&cb, A64_X15, A64_SP);
    a64_mov_imm32(&cb, A64_X16, 0);
    size_t cpy_loop = cb.len;
    a64_cmp_rr(&cb, 1, A64_X16, A64_X12);
    size_t cpy_done = a64_bcond(&cb, A64_HS);
    a64_ldr_idx(&cb, 1, A64_X17, A64_X14, A64_X16, 1);
    a64_str_idx(&cb, 1, A64_X17, A64_X15, A64_X16, 1);
    a64_add_imm(&cb, 1, A64_X16, A64_X16, 1);
    size_t cpy_back = a64_b(&cb);
    a64_patch_b(&cb, cpy_back, cpy_loop);
    a64_patch_b19(&cb, cpy_done, cb.len);
    a64_patch_b19(&cb, no_ovf, cb.len);

    /* Load up to 8 register args x0..x7 */
    size_t arg_done[8];
    for (int i = 0; i < 8; i++) {
        a64_subs_imm(&cb, 1, A64_ZR, A64_X11, (uint32_t)(i + 1));
        arg_done[i] = a64_bcond(&cb, A64_LO);
        a64_ldr(&cb, 1, i, A64_X10, i * 8);
    }
    for (int i = 0; i < 8; i++) a64_patch_b19(&cb, arg_done[i], cb.len);

    a64_blr(&cb, A64_X9);

    a64_ldr(&cb, 1, A64_X12, A64_VM, (int32_t)offsetof(NwVM, entry_rsp));
    a64_mov_sp(&cb, A64_SP, A64_X12);
    size_t skip = a64_cbz(&cb, 1, A64_X23);
    a64_str(&cb, 1, A64_X0, A64_X23, 0);
    a64_patch_b19(&cb, skip, cb.len);
    a64_mov_imm32(&cb, A64_X0, 1);
    size_t done = a64_b(&cb);

    a64_patch_adr(&cb, rip_patch, cb.len);
    a64_mov_imm32(&cb, A64_X0, 0);

    a64_patch_b(&cb, done, cb.len);
    a64_ldp_d_post(&cb, 14, 15, A64_SP, 16);
    a64_ldp_d_post(&cb, 12, 13, A64_SP, 16);
    a64_ldp_d_post(&cb, 10, 11, A64_SP, 16);
    a64_ldp_d_post(&cb, 8, 9, A64_SP, 16);
    a64_ldp_post(&cb, A64_X27, A64_X28, A64_SP, 16);
    a64_ldp_post(&cb, A64_X25, A64_X26, A64_SP, 16);
    a64_ldp_post(&cb, A64_X23, A64_X24, A64_SP, 16);
    a64_ldp_post(&cb, A64_X21, A64_X22, A64_SP, 16);
    a64_ldp_post(&cb, A64_X19, A64_X20, A64_SP, 16);
    a64_ldp_post(&cb, A64_FP, A64_LR, A64_SP, 16);
    a64_ret(&cb);
    return copy_stub(vm, &cb);
}

static uint32_t emit_host_thunk(NwVM *vm, int is_custom, NwBuiltinHostFn builtin_fn, uint32_t custom_idx, uint32_t nargs) {
    if (nargs > 16) return 0;
    A64Buf cb = {0};
    a64_stp_pre(&cb, A64_FP, A64_LR, A64_SP, -16);
    a64_mov_sp(&cb, A64_FP, A64_SP);
    a64_sub_imm(&cb, 1, A64_SP, A64_SP, 128);

    for (uint32_t i = 0; i < nargs && i < 8; i++) {
        a64_str(&cb, 1, (int)i, A64_SP, (int32_t)(i * 8u));
    }
    for (uint32_t i = 8; i < nargs; i++) {
        a64_ldr(&cb, 1, A64_X9, A64_FP, (int32_t)(16u + (i - 8u) * 8u));
        a64_str(&cb, 1, A64_X9, A64_SP, (int32_t)(i * 8u));
    }

    if (!is_custom) {
        a64_mov_rr(&cb, 1, A64_X0, A64_VM);
        a64_mov_sp(&cb, A64_X1, A64_SP);
        a64_call_abs(&cb, (void *)builtin_fn);
    } else {
        a64_mov_rr(&cb, 1, A64_X0, A64_VM);
        a64_mov_imm32(&cb, A64_X1, custom_idx);
        a64_mov_sp(&cb, A64_X2, A64_SP);
        a64_call_abs(&cb, (void *)nw_host_invoke_custom);
    }

    a64_mov_sp(&cb, A64_SP, A64_FP);
    a64_ldp_post(&cb, A64_FP, A64_LR, A64_SP, 16);
    a64_ret(&cb);

    void *p = copy_stub(vm, &cb);
    if (!p) return 0;
    return (uint32_t)((uint8_t *)p - vm->jit_base);
}

/* ---------- Backend Public Interface ---------- */

int nw_exec_init(NwVM *vm) {
    NwJitArena *a = (NwJitArena *)calloc(1, sizeof(NwJitArena));
    if (!a) return 0;
    void *mem = nw_jit_vmem_reserve(NW_JIT_ARENA_MAX);
    if (!mem) { free(a); return 0; }
    a->base = (uint8_t *)mem;
    a->reserve_size = NW_JIT_ARENA_MAX;
    vm->jit = a;
    vm->jit_base = a->base;

    a->stubs[NW_STUB_CALL_DISPATCH] = emit_call_dispatch_stub(vm);
    a->stubs[NW_STUB_INTERRUPT]     = emit_interrupt_stub(vm);
    a->stubs[NW_STUB_STRUCT_ALLOC]  = emit_struct_alloc_stub(vm);
    a->stubs[NW_STUB_LAZY_GLOBAL]   = emit_lazy_global_stub(vm);
    a->stubs[NW_STUB_TRAP_UNREACH]  = emit_trap_stub(vm, NW_TRAP_UNREACHABLE);
    a->stubs[NW_STUB_TRAP_OOB_MEM]  = emit_trap_stub(vm, NW_TRAP_OOB_MEMORY);
    a->stubs[NW_STUB_TRAP_NULL_REF] = emit_trap_stub(vm, NW_TRAP_NULL_REF);
    a->stubs[NW_STUB_TRAP_BAD_CAST] = emit_trap_stub(vm, NW_TRAP_BAD_CAST);
    a->stubs[NW_STUB_TRAP_OOB_ARR]  = emit_trap_stub(vm, NW_TRAP_OOB_ARRAY);
    a->stubs[NW_STUB_TRAP_DIV_ZERO] = emit_trap_stub(vm, NW_TRAP_DIV_ZERO);
    a->stubs[NW_STUB_TRAP_INT_OVF]  = emit_trap_stub(vm, NW_TRAP_INT_OVERFLOW);
    a->stubs[NW_STUB_TRAP_STK_OVF]  = emit_trap_stub(vm, NW_TRAP_STACK_OVERFLOW);
    a->stubs[NW_STUB_PROLOGUE]      = emit_prologue_stub(vm);
    a->stubs[NW_STUB_REF_TEST]      = emit_ref_test_stub(vm);
    a->stubs[NW_STUB_REF_CAST]      = emit_ref_cast_stub(vm);
    a->stubs[NW_STUB_ARRAY_ALLOC]   = emit_c_stub(vm, (void *)nw_gc_alloc_array);
    a->stubs[NW_STUB_ARRAY_DATA]    = emit_c_stub(vm, (void *)nw_gc_alloc_array_data);
    a->stubs[NW_STUB_ARRAY_COPY]    = emit_c_stub(vm, (void *)nw_hlp_array_copy);
    a->stubs[NW_STUB_ARRAY_FILL]    = emit_c_stub(vm, (void *)nw_hlp_array_fill);
    a->stubs[NW_STUB_PUSH_EXN]      = emit_c_stub(vm, (void *)nw_hlp_push_exn_frame);
    a->stubs[NW_STUB_THROW]         = emit_c_stub(vm, (void *)nw_vm_throw);
    a->stubs[NW_STUB_THROW_REF]     = emit_c_stub(vm, (void *)nw_vm_throw_ref);
    a->stubs[NW_STUB_TABLE_LOOKUP]  = emit_c_stub(vm, (void *)nw_hlp_table_lookup);
    a->stubs[NW_STUB_CALL_REF_LKP]  = emit_c_stub(vm, (void *)nw_hlp_call_ref_lookup);
    a->stubs[NW_STUB_CHECK_OBJ]     = emit_check_obj_type_stub(vm);
    a->stubs[NW_STUB_ARRAY_LEN]     = emit_c_stub(vm, (void *)nw_hlp_array_len);
    a->stubs[NW_STUB_TABLE_SET]     = emit_c_stub(vm, (void *)nw_hlp_table_set);

    a->unwind_stub = (void (*)(void *, uint64_t, uint64_t, uint32_t *, NwVM *))emit_unwind_stub(vm);
    a->enter_stub  = (int (*)(NwVM *, void *, const uint64_t *, size_t, uint64_t *))emit_enter_stub(vm);

    for (int i = 0; i < NW_STUB_COUNT; i++) {
        if (!a->stubs[i]) { nw_exec_destroy(vm); return 0; }
    }
    if (!a->unwind_stub || !a->enter_stub) { nw_exec_destroy(vm); return 0; }
    return 1;
}

uint32_t nw_exec_bind_builtin_host(NwVM *vm, uint32_t func_id, NwBuiltinHostFn fn, uint32_t nargs) {
    (void)func_id;
    return emit_host_thunk(vm, 0, fn, 0, nargs);
}

uint32_t nw_exec_bind_custom_host(NwVM *vm, uint32_t func_id, uint32_t custom_idx, uint32_t nargs) {
    (void)func_id;
    return emit_host_thunk(vm, 1, NULL, custom_idx, nargs);
}

void nw_exec_mark_evict_base(NwVM *vm) {
    if (!vm || !vm->jit) return;
    NwJitArena *a = vm->jit;
    size_t page = nw_os_page_size();
    size_t eb = (a->used + page - 1u) & ~(page - 1u);
    if (eb < page) eb = page;
    a->used = eb;
    a->evict_base = eb;
}

static void free_clause_chunks(NwJitArena *a) {
    ClauseChunk *cc = a->clause_head;
    while (cc) {
        ClauseChunk *nx = cc->next;
        free(cc->base);
        free(cc);
        cc = nx;
    }
    a->clause_head = NULL;
}

void nw_exec_evict_idle(NwVM *vm) {
    if (!vm || !vm->jit || vm->jit->evict_base == 0) return;
    NwJitArena *a = vm->jit;
    if (a->used > a->evict_base) {
        if (a->committed > a->evict_base) {
            nw_jit_vmem_decommit(a->base, a->evict_base, a->committed - a->evict_base);
            a->committed = a->evict_base;
        }
        a->used = a->evict_base;
        vm->jit_code_bytes = a->evict_base;
        vm->jit_compiled_count = 0;
    }
    free_clause_chunks(a);
    if (vm->func_offs && vm->func_offs_len > 0) {
        memset(vm->func_offs, 0, vm->func_offs_len);
        nw_vmem_dontneed(vm->func_offs, vm->func_offs_len);
        for (uint32_t i = 0; i < vm->host_slot_count; i++) {
            vm->func_offs[vm->host_slots[i].func_id] = vm->host_slots[i].tramp_off;
        }
    }
}

void nw_exec_destroy(NwVM *vm) {
    if (!vm || !vm->jit) return;
    if (vm->jit->base) nw_jit_vmem_release(vm->jit->base, vm->jit->reserve_size);
    free_clause_chunks(vm->jit);
    free(vm->jit);
    vm->jit = NULL;
    vm->jit_base = NULL;
}

void nw_exec_unwind(NwVM *vm, void *rip, uint64_t rbp, uint64_t rsp, uint32_t *gc_sp) {
    vm->jit->unwind_stub(rip, rbp, rsp, gc_sp, vm);
    __builtin_unreachable();
}

int nw_exec_enter(NwVM *vm, uint32_t func_id, const uint64_t *args, size_t arg_count, uint64_t *res_out) {
    uint32_t foff = vm->func_offs[func_id];
    void *fn = foff ? (void *)(vm->jit_base + foff) : nw_jit_compile_func_inner(vm, func_id);
    if (!fn) return 0;
    return vm->jit->enter_stub(vm, fn, args, arg_count, res_out);
}

/* ============================================================================
 * Single-Pass Validating Lazy ARM64 Baseline Compiler
 * ============================================================================ */

enum {
    VLOC_IMM   = 0,
    VLOC_LOCAL = 1,
    VLOC_FRAME = 2,
    VLOC_GC    = 3,
    VLOC_X0    = 4,
};

typedef struct {
    uint8_t  kind;
    uint8_t  loc;
    uint16_t slot;
    uint64_t imm;
} VSlot;

enum { CTRL_FUNC = 0, CTRL_BLOCK = 1, CTRL_LOOP = 2, CTRL_IF = 3, CTRL_TRY = 4 };

typedef struct {
    uint8_t  kind, res_kind, unreachable, has_else;
    uint32_t entry_sp, entry_g_slots, entry_exn_depth;
    size_t   loop_idx, if_false_patch;
    size_t  *br_patches;
    uint32_t br_count, br_cap;
} CtrlBlock;

typedef struct {
    NwCatchClause *clauses;
    uint32_t clause_idx, target_ctrl_idx, target_g_slot;
    size_t   pad_idx, target_idx;
    uint8_t  kind, has_target;
} PendingPad;

typedef struct { size_t insn_idx; NwStubId stub_id; } StubReloc;
typedef struct { uint8_t kind; uint16_t slot; } LocalMap;

typedef struct {
    NwVM              *vm;
    const NwModule    *mod;
    uint32_t           func_id;
    const NwCanonType *fn_type;
    const uint8_t     *code;
    size_t             pos, end;
    A64Buf             cb;

    LocalMap          *locals;
    uint32_t           local_count, n_scalar_locals, n_ref_locals, n_ref_params;

    VSlot             *vs;
    uint32_t           sp, vs_cap, max_sp;
    int32_t            x0_idx;

    uint32_t           g_slots, max_g_slots;
    uint8_t           *g_live;
    uint32_t           g_live_cap;

    CtrlBlock         *ctrl;
    uint32_t           ctrl_sp, ctrl_cap, exn_depth;

    PendingPad        *pads;
    uint32_t           pad_count, pad_cap;

    StubReloc         *relocs;
    uint32_t           reloc_count, reloc_cap;

    int                err;
} Jit;

static inline int32_t scalar_off(uint32_t slot) { return -32 - (int32_t)(slot * 8u); }
static inline int32_t temp_scalar_off(const Jit *j, uint32_t sp_idx) { return scalar_off(j->n_scalar_locals + sp_idx); }

static uint32_t j_uleb32(Jit *j) {
    uint32_t res = 0; unsigned s = 0;
    for (int i = 0; i < 5; i++) {
        if (j->pos >= j->end) { j->err = 1; return 0; }
        uint8_t b = j->code[j->pos++];
        res |= (uint32_t)(b & 0x7Fu) << s;
        if (!(b & 0x80u)) return res;
        s += 7;
    }
    j->err = 1; return 0;
}

static int32_t j_sleb32(Jit *j) {
    uint32_t res = 0; unsigned s = 0;
    for (int i = 0; i < 5; i++) {
        if (j->pos >= j->end) { j->err = 1; return 0; }
        uint8_t b = j->code[j->pos++];
        res |= (uint32_t)(b & 0x7Fu) << s; s += 7;
        if (!(b & 0x80u)) { if (s < 32 && (b & 0x40u)) res |= (~0u << s); return (int32_t)res; }
    }
    j->err = 1; return 0;
}

static int64_t j_sleb64(Jit *j) {
    uint64_t res = 0; unsigned s = 0;
    for (int i = 0; i < 10; i++) {
        if (j->pos >= j->end) { j->err = 1; return 0; }
        uint8_t b = j->code[j->pos++];
        res |= (uint64_t)(b & 0x7Fu) << s; s += 7;
        if (!(b & 0x80u)) { if (s < 64 && (b & 0x40u)) res |= (~0ULL << s); return (int64_t)res; }
    }
    j->err = 1; return 0;
}

static uint8_t j_valtype(Jit *j) {
    if (j->pos >= j->end) { j->err = 1; return NW_VAL_I32; }
    uint8_t b = j->code[j->pos++];
    switch (b) {
        case 0x7F: return NW_VAL_I32; case 0x7E: return NW_VAL_I64;
        case 0x7D: return NW_VAL_F32; case 0x7C: return NW_VAL_F64; case 0x7B: return NW_VAL_I64;
        case 0x63: case 0x64: (void)j_sleb32(j); return NW_VAL_REF;
        default: if (b >= 0x69 && b <= 0x74) return NW_VAL_REF; j->err = 1; return NW_VAL_I32;
    }
}

static uint8_t j_blocktype(Jit *j) {
    if (j->pos >= j->end) { j->err = 1; return NW_VAL_VOID; }
    uint8_t b = j->code[j->pos];
    if (b == 0x40) { j->pos++; return NW_VAL_VOID; }
    if (b == 0x7F || b == 0x7E || b == 0x7D || b == 0x7C || b == 0x63 || b == 0x64 || (b >= 0x69 && b <= 0x74)) {
        return j_valtype(j);
    }
    int32_t ti = j_sleb32(j);
    if (j->err || ti < 0 || (uint32_t)ti >= j->mod->type_count) { j->err = 1; return NW_VAL_VOID; }
    const NwCanonType *bt = &j->vm->types[j->mod->type_map[ti]];
    if (nw_ct_kind(bt) != NW_TYPE_FUNC || bt->count != 0) { j->err = 1; return NW_VAL_VOID; }
    return (uint8_t)bt->size_bytes;
}

static uint32_t j_type_id(Jit *j, uint32_t ltid, uint8_t want_kind) {
    if (j->err || ltid >= j->mod->type_count) { j->err = 1; return 0; }
    uint32_t ctid = j->mod->type_map[ltid];
    if (ctid >= j->vm->type_count || nw_ct_kind(&j->vm->types[ctid]) != want_kind) {
        j->err = 1; return 0;
    }
    return ctid;
}

static int32_t j_heap_type(Jit *j, int32_t ht) {
    if (ht < 0) return ht;
    if (j->err || (uint32_t)ht >= j->mod->type_count) { j->err = 1; return 0; }
    return (int32_t)j->mod->type_map[ht];
}

static void add_stub_reloc(Jit *j, size_t insn_idx, NwStubId id) {
    if (j->reloc_count >= j->reloc_cap) {
        uint32_t nc = j->reloc_cap ? j->reloc_cap * 2 : 32;
        StubReloc *nr = (StubReloc *)realloc(j->relocs, nc * sizeof(StubReloc));
        if (!nr) { j->err = 1; return; }
        j->relocs = nr; j->reloc_cap = nc;
    }
    j->relocs[j->reloc_count++] = (StubReloc){ insn_idx, id };
}

static void emit_call_stub(Jit *j, NwStubId id) { add_stub_reloc(j, a64_bl(&j->cb), id); }
static void emit_jmp_stub(Jit *j, NwStubId id)  { add_stub_reloc(j, a64_b(&j->cb), id); }
static void emit_bcond_stub(Jit *j, int cond, NwStubId id) { add_stub_reloc(j, a64_bcond_long(&j->cb, cond), id); }
static void emit_cbz_stub(Jit *j, int sf, int reg, NwStubId id) {
    size_t skip = a64_cbnz(&j->cb, sf, reg);
    emit_jmp_stub(j, id);
    a64_patch_b19(&j->cb, skip, j->cb.len);
}

static int ensure_g_live(Jit *j, uint32_t need) {
    if (need <= j->g_live_cap) return 1;
    uint32_t nc = j->g_live_cap ? j->g_live_cap * 2 : 128;
    while (nc < need) nc *= 2;
    uint8_t *p = (uint8_t *)realloc(j->g_live, nc);
    if (!p) { j->err = 1; return 0; }
    memset(p + j->g_live_cap, 0, nc - j->g_live_cap);
    j->g_live = p; j->g_live_cap = nc; return 1;
}

static uint16_t alloc_gc_slot(Jit *j) {
    if (j->g_slots >= 4096u) { j->err = 1; return 0; }
    uint32_t slot = j->g_slots++;
    if (j->g_slots > j->max_g_slots) j->max_g_slots = j->g_slots;
    if (ensure_g_live(j, j->g_slots)) j->g_live[slot] = 1;
    return (uint16_t)slot;
}

static void free_gc_slot(Jit *j, uint16_t slot) {
    if (slot >= j->g_slots) return;
    j->g_live[slot] = 0;
    if ((uint32_t)slot + 1u == j->g_slots) {
        while (j->g_slots > j->n_ref_locals && !j->g_live[j->g_slots - 1u]) j->g_slots--;
    }
}

static void flush_x0(Jit *j) {
    if (j->x0_idx < 0) return;
    uint32_t idx = (uint32_t)j->x0_idx;
    j->x0_idx = -1;
    if (idx >= j->sp) return;
    VSlot *v = &j->vs[idx];
    if (v->loc != VLOC_X0) return;
    if (v->kind == NW_VAL_REF) {
        uint16_t gs = alloc_gc_slot(j);
        a64_str(&j->cb, 0, A64_X0, A64_GC_BASE, (int32_t)(gs * 4u));
        v->loc = VLOC_GC; v->slot = gs;
    } else {
        int sf = (v->kind == NW_VAL_I64 || v->kind == NW_VAL_F64) ? 1 : 0;
        a64_str(&j->cb, sf, A64_X0, A64_FP, temp_scalar_off(j, idx));
        v->loc = VLOC_FRAME; v->slot = (uint16_t)idx;
    }
}

static void emit_sync_gc_sp(Jit *j) {
    flush_x0(j);
    for (uint32_t i = j->n_ref_locals; i < j->g_slots; i++) {
        if (i < j->g_live_cap && !j->g_live[i]) a64_str(&j->cb, 0, A64_ZR, A64_GC_BASE, (int32_t)(i * 4u));
    }
    a64_add_signed(&j->cb, A64_GC_SP, A64_GC_BASE, (int32_t)(j->g_slots * 4u));
}

static void push_vs(Jit *j, VSlot v) {
    if (j->sp >= 4096u) { j->err = 1; return; }
    if (j->sp >= j->vs_cap) {
        uint32_t nc = j->vs_cap ? j->vs_cap * 2 : 128;
        VSlot *nv = (VSlot *)realloc(j->vs, nc * sizeof(VSlot));
        if (!nv) { j->err = 1; return; }
        j->vs = nv; j->vs_cap = nc;
    }
    j->vs[j->sp++] = v;
    if (j->sp > j->max_sp) j->max_sp = j->sp;
}

static VSlot pop_vs(Jit *j) {
    if (j->ctrl_sp == 0 || j->sp <= j->ctrl[j->ctrl_sp - 1u].entry_sp) {
        j->err = 1;
        return (VSlot){ NW_VAL_I32, VLOC_IMM, 0, 0 };
    }
    uint32_t idx = --j->sp;
    VSlot v = j->vs[idx];
    if (j->x0_idx == (int32_t)idx) j->x0_idx = -1;
    if (v.loc == VLOC_GC) free_gc_slot(j, v.slot);
    return v;
}

static VSlot pop_scalar(Jit *j) {
    VSlot v = pop_vs(j);
    if (v.kind == NW_VAL_REF) j->err = 1;
    return v;
}

static VSlot pop_ref(Jit *j) {
    VSlot v = pop_vs(j);
    if (v.kind != NW_VAL_REF) j->err = 1;
    return v;
}

static VSlot pop_typed(Jit *j, int want_ref) {
    VSlot v = pop_vs(j);
    if ((v.kind == NW_VAL_REF) != (want_ref != 0)) j->err = 1;
    return v;
}

static VSlot peek_vs(Jit *j) {
    if (j->ctrl_sp == 0 || j->sp <= j->ctrl[j->ctrl_sp - 1u].entry_sp) {
        j->err = 1;
        return (VSlot){ NW_VAL_I32, VLOC_IMM, 0, 0 };
    }
    return j->vs[j->sp - 1u];
}

static void emit_check_obj_type(Jit *j, int reg, uint32_t ctid) {
    a64_mov_rr(&j->cb, 0, reg, reg);
    emit_cbz_stub(j, 0, reg, NW_STUB_TRAP_NULL_REF);
    a64_mov_imm32(&j->cb, A64_X16, 7);
    a64_tst_rr(&j->cb, 0, reg, A64_X16);
    emit_bcond_stub(j, A64_NE, NW_STUB_TRAP_BAD_CAST);
    a64_ldr_idx(&j->cb, 0, A64_X16, A64_HEAP, reg, 0);
    a64_mov_imm32(&j->cb, A64_X17, ctid);
    a64_cmp_rr(&j->cb, 0, A64_X16, A64_X17);
    size_t ok = a64_bcond(&j->cb, A64_EQ);
    a64_mov_rr(&j->cb, 0, A64_X16, reg);
    emit_call_stub(j, NW_STUB_CHECK_OBJ);
    a64_patch_b19(&j->cb, ok, j->cb.len);
}

static void load_vslot(Jit *j, const VSlot *v, int reg) {
    int sf = (v->kind == NW_VAL_I64 || v->kind == NW_VAL_F64) ? 1 : 0;
    if (v->loc == VLOC_X0) {
        if (reg != A64_X0) a64_mov_rr(&j->cb, sf, reg, A64_X0);
    } else if (v->loc == VLOC_IMM) {
        if (sf) a64_mov_imm64(&j->cb, reg, v->imm);
        else a64_mov_imm32(&j->cb, reg, (uint32_t)v->imm);
    } else if (v->loc == VLOC_LOCAL) {
        LocalMap lm = j->locals[v->slot];
        if (lm.kind == NW_VAL_REF) a64_ldr(&j->cb, 0, reg, A64_GC_BASE, (int32_t)(lm.slot * 4u));
        else a64_ldr(&j->cb, sf, reg, A64_FP, scalar_off(lm.slot));
    } else if (v->loc == VLOC_FRAME) {
        a64_ldr(&j->cb, sf, reg, A64_FP, temp_scalar_off(j, v->slot));
    } else {
        a64_ldr(&j->cb, 0, reg, A64_GC_BASE, (int32_t)(v->slot * 4u));
    }
}

static void load_pair(Jit *j, const VSlot *a, int ra, const VSlot *b, int rb) {
    if (b->loc == VLOC_X0 && ra == A64_X0) {
        load_vslot(j, b, rb);
        load_vslot(j, a, ra);
    } else {
        load_vslot(j, a, ra);
        load_vslot(j, b, rb);
    }
}

static void push_reg(Jit *j, uint8_t kind, int reg) {
    flush_x0(j);
    if (reg != A64_X0) {
        int sf = (kind == NW_VAL_I64 || kind == NW_VAL_F64) ? 1 : 0;
        a64_mov_rr(&j->cb, sf, A64_X0, reg);
    }
    j->x0_idx = (int32_t)j->sp;
    push_vs(j, (VSlot){ kind, VLOC_X0, 0, 0 });
}

static void materialize_at(Jit *j, uint32_t idx) {
    VSlot *v = &j->vs[idx];
    if (v->loc == VLOC_FRAME || v->loc == VLOC_GC) return;
    if (v->loc == VLOC_X0) { flush_x0(j); return; }
    flush_x0(j);
    load_vslot(j, v, A64_X0);
    if (v->kind == NW_VAL_REF) {
        uint16_t gs = alloc_gc_slot(j);
        a64_str(&j->cb, 0, A64_X0, A64_GC_BASE, (int32_t)(gs * 4u));
        v->loc = VLOC_GC; v->slot = gs;
    } else {
        int sf = (v->kind == NW_VAL_I64 || v->kind == NW_VAL_F64) ? 1 : 0;
        a64_str(&j->cb, sf, A64_X0, A64_FP, temp_scalar_off(j, idx));
        v->loc = VLOC_FRAME; v->slot = (uint16_t)idx;
    }
}

static void flush_local_refs(Jit *j, uint32_t li) {
    for (uint32_t i = 0; i < j->sp; i++) {
        if (j->vs[i].loc == VLOC_LOCAL && j->vs[i].slot == li) materialize_at(j, i);
    }
}

static void flush_all_locals(Jit *j) {
    flush_x0(j);
    for (uint32_t i = 0; i < j->sp; i++) {
        if (j->vs[i].loc == VLOC_LOCAL) materialize_at(j, i);
    }
}

static void emit_interrupt_check(Jit *j) {
    a64_ldr(&j->cb, 0, A64_X9, A64_VM, (int32_t)offsetof(NwVM, interrupt_ctr));
    a64_subs_imm(&j->cb, 0, A64_X9, A64_X9, 1);
    a64_str(&j->cb, 0, A64_X9, A64_VM, (int32_t)offsetof(NwVM, interrupt_ctr));
    size_t skip = a64_bcond(&j->cb, A64_GT);
    emit_call_stub(j, NW_STUB_INTERRUPT);
    a64_patch_b19(&j->cb, skip, j->cb.len);
}

static void add_br_patch(CtrlBlock *b, size_t insn_idx) {
    if (b->br_count >= b->br_cap) {
        uint32_t nc = b->br_cap ? b->br_cap * 2 : 8;
        size_t *np = (size_t *)realloc(b->br_patches, nc * sizeof(size_t));
        if (!np) return;
        b->br_patches = np; b->br_cap = nc;
    }
    b->br_patches[b->br_count++] = insn_idx;
}

static void push_ctrl(Jit *j, CtrlBlock b) {
    if (j->ctrl_sp >= 4096u) { j->err = 1; return; }
    if (j->ctrl_sp >= j->ctrl_cap) {
        uint32_t nc = j->ctrl_cap ? j->ctrl_cap * 2 : 32;
        CtrlBlock *nb = (CtrlBlock *)realloc(j->ctrl, nc * sizeof(CtrlBlock));
        if (!nb) { j->err = 1; return; }
        j->ctrl = nb; j->ctrl_cap = nc;
    }
    j->ctrl[j->ctrl_sp++] = b;
}

static void reset_g_slots_to(Jit *j, uint32_t target_g) {
    for (uint32_t i = target_g; i < j->g_slots; i++) if (i < j->g_live_cap) j->g_live[i] = 0;
    j->g_slots = target_g;
}

static void store_block_result(Jit *j, const CtrlBlock *tgt, const VSlot *val) {
    if (tgt->kind == CTRL_LOOP || tgt->res_kind == NW_VAL_VOID) return;
    if ((tgt->res_kind == NW_VAL_REF) != (val->kind == NW_VAL_REF)) { j->err = 1; return; }
    if (tgt->kind == CTRL_FUNC) { load_vslot(j, val, A64_X0); return; }
    if (tgt->res_kind == NW_VAL_REF) {
        if (val->loc == VLOC_GC && val->slot == tgt->entry_g_slots) return;
        load_vslot(j, val, A64_X0);
        a64_str(&j->cb, 0, A64_X0, A64_GC_BASE, (int32_t)(tgt->entry_g_slots * 4u));
        if (tgt->entry_g_slots + 1u > j->max_g_slots) j->max_g_slots = tgt->entry_g_slots + 1u;
    } else {
        if (val->loc == VLOC_FRAME && val->slot == tgt->entry_sp) return;
        load_vslot(j, val, A64_X0);
        int sf = (tgt->res_kind == NW_VAL_I64 || tgt->res_kind == NW_VAL_F64) ? 1 : 0;
        a64_str(&j->cb, sf, A64_X0, A64_FP, temp_scalar_off(j, tgt->entry_sp));
        if (tgt->entry_sp + 1u > j->max_sp) j->max_sp = tgt->entry_sp + 1u;
    }
}

static void emit_exn_unwind_to(Jit *j, uint32_t target_exn_depth) {
    if (j->exn_depth > target_exn_depth) {
        a64_ldr(&j->cb, 0, A64_X9, A64_VM, (int32_t)offsetof(NwVM, exn_sp));
        a64_sub_imm(&j->cb, 0, A64_X9, A64_X9, j->exn_depth - target_exn_depth);
        a64_str(&j->cb, 0, A64_X9, A64_VM, (int32_t)offsetof(NwVM, exn_sp));
    }
}

static void emit_branch_to(Jit *j, uint32_t label, int consume_val) {
    if (label >= j->ctrl_sp) { j->err = 1; return; }
    CtrlBlock *tgt = &j->ctrl[j->ctrl_sp - 1u - label];
    if (tgt->kind != CTRL_LOOP && tgt->res_kind != NW_VAL_VOID) {
        VSlot v = consume_val ? pop_typed(j, tgt->res_kind == NW_VAL_REF) : peek_vs(j);
        if (j->err) return;
        store_block_result(j, tgt, &v);
        if (j->err) return;
    }
    emit_exn_unwind_to(j, tgt->entry_exn_depth);
    if (tgt->kind == CTRL_LOOP) {
        emit_interrupt_check(j);
        size_t p = a64_b(&j->cb);
        a64_patch_b(&j->cb, p, tgt->loop_idx);
    } else {
        add_br_patch(tgt, a64_b(&j->cb));
    }
}

/* call_mode: 0 = direct, 1 = call_ref, 2 = call_indirect */
static void emit_call_with_sig(Jit *j, uint32_t canon_tid, int call_mode, int32_t direct_func_id) {
    if (canon_tid >= j->vm->type_count || nw_ct_kind(&j->vm->types[canon_tid]) != NW_TYPE_FUNC) {
        j->err = 1; return;
    }
    const NwCanonType *ct = &j->vm->types[canon_tid];
    uint32_t n_params = ct->count;
    const uint8_t *pkinds = &j->vm->sig_bytes[ct->data_off];
    uint8_t ret_kind = (uint8_t)ct->size_bytes;

    flush_x0(j);
    if (call_mode == 1) {
        VSlot fr = pop_ref(j);
        if (j->err) return;
        load_vslot(j, &fr, A64_X1);
        a64_mov_rr(&j->cb, 1, A64_X0, A64_VM);
        a64_mov_imm32(&j->cb, A64_X2, canon_tid);
        emit_call_stub(j, NW_STUB_CALL_REF_LKP);
        a64_mov_rr(&j->cb, 0, A64_X16, A64_X0);
    } else if (call_mode == 2) {
        VSlot tidx = pop_scalar(j);
        if (j->err) return;
        load_vslot(j, &tidx, A64_X1);
        a64_mov_rr(&j->cb, 1, A64_X0, A64_VM);
        a64_mov_imm32(&j->cb, A64_X2, canon_tid);
        emit_call_stub(j, NW_STUB_TABLE_LOOKUP);
        a64_mov_rr(&j->cb, 0, A64_X16, A64_X0);
    } else {
        a64_mov_imm32(&j->cb, A64_X16, (uint32_t)direct_func_id);
    }

    uint32_t call_gc_base = j->g_slots;
    if (j->ctrl_sp == 0 || j->sp < j->ctrl[j->ctrl_sp - 1u].entry_sp + n_params) { j->err = 1; return; }
    uint32_t arg_base = j->sp - n_params;

    uint32_t n_ref_args = 0, n_scalar_args = 0;
    for (uint32_t i = 0; i < n_params; i++) {
        if ((pkinds[i] == NW_VAL_REF) != (j->vs[arg_base + i].kind == NW_VAL_REF)) { j->err = 1; return; }
        if (pkinds[i] == NW_VAL_REF) n_ref_args++; else n_scalar_args++;
    }
    if (call_gc_base + n_ref_args > j->max_g_slots) j->max_g_slots = call_gc_base + n_ref_args;

    for (uint32_t i = j->n_ref_locals; i < call_gc_base; i++) {
        if (i < j->g_live_cap && !j->g_live[i]) a64_str(&j->cb, 0, A64_ZR, A64_GC_BASE, (int32_t)(i * 4u));
    }
    if (n_ref_args > 0) {
        uint32_t ri = 0;
        for (uint32_t i = 0; i < n_params; i++) {
            if (pkinds[i] != NW_VAL_REF) continue;
            load_vslot(j, &j->vs[arg_base + i], A64_X9);
            a64_str(&j->cb, 0, A64_X9, A64_GC_BASE, (int32_t)((call_gc_base + ri) * 4u));
            ri++;
        }
    }
    a64_add_signed(&j->cb, A64_GC_SP, A64_GC_BASE, (int32_t)((call_gc_base + n_ref_args) * 4u));

    uint32_t overflow = n_scalar_args > 8 ? (n_scalar_args - 8) : 0;
    uint32_t stack_bytes = ((overflow + 1u) & ~1u) * 8u;
    if (stack_bytes > 0) {
        a64_add_signed(&j->cb, A64_SP, A64_SP, -(int32_t)stack_bytes);
        uint32_t si = 0;
        for (uint32_t i = 0; i < n_params; i++) {
            if (pkinds[i] == NW_VAL_REF) continue;
            if (si >= 8) {
                load_vslot(j, &j->vs[arg_base + i], A64_X9);
                a64_str(&j->cb, 1, A64_X9, A64_SP, (int32_t)((si - 8u) * 8u));
            }
            si++;
        }
    }
    uint32_t si = 0;
    for (uint32_t i = 0; i < n_params && si < 8; i++) {
        if (pkinds[i] == NW_VAL_REF) continue;
        load_vslot(j, &j->vs[arg_base + i], (int)si++);
    }

    emit_call_stub(j, NW_STUB_CALL_DISPATCH);

    if (stack_bytes > 0) a64_add_signed(&j->cb, A64_SP, A64_SP, (int32_t)stack_bytes);
    while (j->sp > arg_base) (void)pop_vs(j);
    if (ret_kind != NW_VAL_VOID) push_reg(j, ret_kind, A64_X0);
}

static void emit_mem_op(Jit *j, uint8_t op) {
    (void)j_uleb32(j);
    uint32_t mem_off = j_uleb32(j);
    int is_store = (op >= 0x36);

    VSlot val_s = {0};
    if (is_store) val_s = pop_scalar(j);
    VSlot addr_s = pop_scalar(j);
    if (j->err) return;
    flush_x0(j);

    uint32_t width = 4;
    if (op == 0x2C || op == 0x2D || op == 0x30 || op == 0x31 || op == 0x3A || op == 0x3C) width = 1;
    else if (op == 0x2E || op == 0x2F || op == 0x32 || op == 0x33 || op == 0x3B || op == 0x3D) width = 2;
    else if (op == 0x29 || op == 0x2B || op == 0x37 || op == 0x39) width = 8;

    if (is_store) load_pair(j, &addr_s, A64_X9, &val_s, A64_X10);
    else load_vslot(j, &addr_s, A64_X9);
    /* Zero-extend 32-bit addr into x9 cleanly */
    a64_mov_rr(&j->cb, 0, A64_X9, A64_X9);

    if (mem_off > 0) {
        a64_mov_imm64(&j->cb, A64_X11, (uint64_t)mem_off);
        a64_add_rr(&j->cb, 1, A64_X9, A64_X9, A64_X11);
    }
    a64_add_imm(&j->cb, 1, A64_X11, A64_X9, width);
    a64_ldr(&j->cb, 1, A64_X12, A64_VM, (int32_t)offsetof(NwVM, mem_size));
    a64_cmp_rr(&j->cb, 1, A64_X11, A64_X12);
    emit_bcond_stub(j, A64_HI, NW_STUB_TRAP_OOB_MEM);

    a64_ldr(&j->cb, 1, A64_X12, A64_VM, (int32_t)offsetof(NwVM, mem_base));
    a64_add_rr(&j->cb, 1, A64_X11, A64_X12, A64_X9);

    if (!is_store) {
        uint8_t rk = NW_VAL_I32;
        switch (op) {
            case 0x28: a64_ldr(&j->cb, 0, A64_X0, A64_X11, 0); rk = NW_VAL_I32; break;
            case 0x29: a64_ldr(&j->cb, 1, A64_X0, A64_X11, 0); rk = NW_VAL_I64; break;
            case 0x2A: a64_ldr(&j->cb, 0, A64_X0, A64_X11, 0); rk = NW_VAL_F32; break;
            case 0x2B: a64_ldr(&j->cb, 1, A64_X0, A64_X11, 0); rk = NW_VAL_F64; break;
            case 0x2C: a64_ldrsb(&j->cb, 0, A64_X0, A64_X11, 0); rk = NW_VAL_I32; break;
            case 0x2D: a64_ldrb(&j->cb, A64_X0, A64_X11, 0); rk = NW_VAL_I32; break;
            case 0x2E: a64_ldrsh(&j->cb, 0, A64_X0, A64_X11, 0); rk = NW_VAL_I32; break;
            case 0x2F: a64_ldrh(&j->cb, A64_X0, A64_X11, 0); rk = NW_VAL_I32; break;
            case 0x30: a64_ldrsb(&j->cb, 1, A64_X0, A64_X11, 0); rk = NW_VAL_I64; break;
            case 0x31: a64_ldrb(&j->cb, A64_X0, A64_X11, 0); rk = NW_VAL_I64; break;
            case 0x32: a64_ldrsh(&j->cb, 1, A64_X0, A64_X11, 0); rk = NW_VAL_I64; break;
            case 0x33: a64_ldrh(&j->cb, A64_X0, A64_X11, 0); rk = NW_VAL_I64; break;
            case 0x34: a64_ldrsw(&j->cb, A64_X0, A64_X11, 0); rk = NW_VAL_I64; break;
            case 0x35: a64_ldr(&j->cb, 0, A64_X0, A64_X11, 0); rk = NW_VAL_I64; break;
        }
        push_reg(j, rk, A64_X0);
    } else {
        if (width == 1) a64_strb(&j->cb, A64_X10, A64_X11, 0);
        else if (width == 2) a64_strh(&j->cb, A64_X10, A64_X11, 0);
        else if (width == 4) a64_str(&j->cb, 0, A64_X10, A64_X11, 0);
        else a64_str(&j->cb, 1, A64_X10, A64_X11, 0);
    }
}

static void emit_div_rem(Jit *j, int sf, int is_signed, int is_rem) {
    VSlot rhs = pop_scalar(j), lhs = pop_scalar(j);
    if (j->err) return;
    flush_x0(j);
    load_pair(j, &lhs, A64_X9, &rhs, A64_X10);
    emit_cbz_stub(j, sf, A64_X10, NW_STUB_TRAP_DIV_ZERO);

    if (is_signed) {
        if (sf) a64_mov_imm64(&j->cb, A64_X11, UINT64_MAX);
        else a64_mov_imm32(&j->cb, A64_X11, UINT32_MAX);
        a64_cmp_rr(&j->cb, sf, A64_X10, A64_X11);
        size_t not_m1 = a64_bcond(&j->cb, A64_NE);
        if (sf) a64_mov_imm64(&j->cb, A64_X11, 0x8000000000000000ULL);
        else a64_mov_imm32(&j->cb, A64_X11, 0x80000000u);
        a64_cmp_rr(&j->cb, sf, A64_X9, A64_X11);
        if (is_rem) {
            size_t not_min = a64_bcond(&j->cb, A64_NE);
            a64_mov_imm32(&j->cb, A64_X0, 0);
            size_t done = a64_b(&j->cb);
            a64_patch_b19(&j->cb, not_m1, j->cb.len);
            a64_patch_b19(&j->cb, not_min, j->cb.len);
            a64_sdiv(&j->cb, sf, A64_X11, A64_X9, A64_X10);
            a64_msub(&j->cb, sf, A64_X0, A64_X11, A64_X10, A64_X9);
            a64_patch_b(&j->cb, done, j->cb.len);
        } else {
            emit_bcond_stub(j, A64_EQ, NW_STUB_TRAP_INT_OVF);
            a64_patch_b19(&j->cb, not_m1, j->cb.len);
            a64_sdiv(&j->cb, sf, A64_X0, A64_X9, A64_X10);
        }
    } else {
        if (is_rem) {
            a64_udiv(&j->cb, sf, A64_X11, A64_X9, A64_X10);
            a64_msub(&j->cb, sf, A64_X0, A64_X11, A64_X10, A64_X9);
        } else {
            a64_udiv(&j->cb, sf, A64_X0, A64_X9, A64_X10);
        }
    }
    push_reg(j, sf ? NW_VAL_I64 : NW_VAL_I32, A64_X0);
}

static void emit_fp_cmp(Jit *j, int is_f64, int cc_kind) {
    /* cc_kind: 0=eq, 1=ne, 2=lt, 3=gt, 4=le, 5=ge */
    static const int a64_cc[6] = { A64_EQ, A64_NE, A64_MI, A64_GT, A64_LS, A64_GE };
    VSlot rhs = pop_scalar(j), lhs = pop_scalar(j);
    if (j->err) return;
    flush_x0(j);
    load_pair(j, &lhs, A64_X9, &rhs, A64_X10);
    a64_fmov_to_fp(&j->cb, is_f64, 0, A64_X9);
    a64_fmov_to_fp(&j->cb, is_f64, 1, A64_X10);
    a64_fcmp(&j->cb, is_f64, 0, 1);
    a64_cset(&j->cb, A64_X0, a64_cc[cc_kind]);
    push_reg(j, NW_VAL_I32, A64_X0);
}

static void emit_unary_helper(Jit *j, uint8_t rk, void *fn, int pass_vm) {
    VSlot a = pop_scalar(j);
    if (j->err) return;
    flush_x0(j);
    if (pass_vm) {
        load_vslot(j, &a, A64_X1);
        a64_mov_rr(&j->cb, 1, A64_X0, A64_VM);
    } else {
        load_vslot(j, &a, A64_X0);
    }
    a64_call_abs(&j->cb, fn);
    push_reg(j, rk, A64_X0);
}

static void emit_binary_helper(Jit *j, uint8_t rk, void *fn) {
    VSlot b = pop_scalar(j), a = pop_scalar(j);
    if (j->err) return;
    flush_x0(j);
    load_pair(j, &a, A64_X0, &b, A64_X1);
    a64_call_abs(&j->cb, fn);
    push_reg(j, rk, A64_X0);
}

static void emit_numeric_op(Jit *j, uint8_t op) {
    if (op == 0x45 || op == 0x50) {
        int sf = (op == 0x50);
        VSlot a = pop_scalar(j); flush_x0(j);
        load_vslot(j, &a, A64_X9);
        a64_cmp_rr(&j->cb, sf, A64_X9, A64_ZR);
        a64_cset(&j->cb, A64_X0, A64_EQ);
        push_reg(j, NW_VAL_I32, A64_X0);
        return;
    }
    if ((op >= 0x46 && op <= 0x4F) || (op >= 0x51 && op <= 0x5A)) {
        int sf = (op >= 0x51);
        static const int ccs[10] = { A64_EQ, A64_NE, A64_LT, A64_LO, A64_GT, A64_HI, A64_LE, A64_LS, A64_GE, A64_HS };
        VSlot rhs = pop_scalar(j), lhs = pop_scalar(j); flush_x0(j);
        load_pair(j, &lhs, A64_X9, &rhs, A64_X10);
        a64_cmp_rr(&j->cb, sf, A64_X9, A64_X10);
        a64_cset(&j->cb, A64_X0, ccs[sf ? (op - 0x51) : (op - 0x46)]);
        push_reg(j, NW_VAL_I32, A64_X0);
        return;
    }
    if (op >= 0x5B && op <= 0x60) { emit_fp_cmp(j, 0, op - 0x5B); return; }
    if (op >= 0x61 && op <= 0x66) { emit_fp_cmp(j, 1, op - 0x61); return; }

    if (op == 0x67 || op == 0x79) {
        int sf = (op == 0x79);
        VSlot a = pop_scalar(j); flush_x0(j); load_vslot(j, &a, A64_X9);
        a64_clz(&j->cb, sf, A64_X0, A64_X9);
        push_reg(j, sf ? NW_VAL_I64 : NW_VAL_I32, A64_X0); return;
    }
    if (op == 0x68) { emit_unary_helper(j, NW_VAL_I32, (void *)nw_hlp_i32_ctz, 0); return; }
    if (op == 0x69) { emit_unary_helper(j, NW_VAL_I32, (void *)nw_hlp_i32_popcnt, 0); return; }
    if (op == 0x7A) { emit_unary_helper(j, NW_VAL_I64, (void *)nw_hlp_i64_ctz, 0); return; }
    if (op == 0x7B) { emit_unary_helper(j, NW_VAL_I64, (void *)nw_hlp_i64_popcnt, 0); return; }

    if ((op >= 0x6A && op <= 0x78) || (op >= 0x7C && op <= 0x8A)) {
        int sf = (op >= 0x7C);
        uint8_t base = sf ? (uint8_t)(op - 0x7C) : (uint8_t)(op - 0x6A);
        uint8_t rk = sf ? NW_VAL_I64 : NW_VAL_I32;
        if (base == 3) { emit_div_rem(j, sf, 1, 0); return; }
        if (base == 4) { emit_div_rem(j, sf, 0, 0); return; }
        if (base == 5) { emit_div_rem(j, sf, 1, 1); return; }
        if (base == 6) { emit_div_rem(j, sf, 0, 1); return; }

        VSlot rhs = pop_scalar(j), lhs = pop_scalar(j);
        if (lhs.loc == VLOC_IMM && rhs.loc == VLOC_IMM && base <= 9) {
            uint64_t a = lhs.imm, b = rhs.imm, r = 0;
            if (base == 0) r = a + b; else if (base == 1) r = a - b; else if (base == 2) r = a * b;
            else if (base == 7) r = a & b; else if (base == 8) r = a | b; else r = a ^ b;
            push_vs(j, (VSlot){ rk, VLOC_IMM, 0, sf ? r : (uint32_t)r });
            return;
        }
        flush_x0(j);
        load_pair(j, &lhs, A64_X9, &rhs, A64_X10);
        switch (base) {
            case 0: a64_add_rr(&j->cb, sf, A64_X0, A64_X9, A64_X10); break;
            case 1: a64_sub_rr(&j->cb, sf, A64_X0, A64_X9, A64_X10); break;
            case 2: a64_mul(&j->cb, sf, A64_X0, A64_X9, A64_X10); break;
            case 7: a64_and_rr(&j->cb, sf, A64_X0, A64_X9, A64_X10); break;
            case 8: a64_orr_rr(&j->cb, sf, A64_X0, A64_X9, A64_X10); break;
            case 9: a64_eor_rr(&j->cb, sf, A64_X0, A64_X9, A64_X10); break;
            case 10: a64_lslv(&j->cb, sf, A64_X0, A64_X9, A64_X10); break;
            case 11: a64_asrv(&j->cb, sf, A64_X0, A64_X9, A64_X10); break;
            case 12: a64_lsrv(&j->cb, sf, A64_X0, A64_X9, A64_X10); break;
            case 13: a64_sub_rr(&j->cb, sf, A64_X10, A64_ZR, A64_X10); a64_rorv(&j->cb, sf, A64_X0, A64_X9, A64_X10); break;
            case 14: a64_rorv(&j->cb, sf, A64_X0, A64_X9, A64_X10); break;
        }
        push_reg(j, rk, A64_X0);
        return;
    }

    if (op >= 0x8B && op <= 0xA6) {
        int is_f64 = (op >= 0x99);
        uint8_t base = is_f64 ? (uint8_t)(op - 0x99) : (uint8_t)(op - 0x8B);
        uint8_t rk = is_f64 ? NW_VAL_F64 : NW_VAL_F32;
        switch (base) {
            case 0: {
                VSlot a = pop_scalar(j); flush_x0(j); load_vslot(j, &a, A64_X9);
                if (is_f64) a64_mov_imm64(&j->cb, A64_X10, 0x7FFFFFFFFFFFFFFFULL);
                else a64_mov_imm32(&j->cb, A64_X10, 0x7FFFFFFFu);
                a64_and_rr(&j->cb, is_f64, A64_X0, A64_X9, A64_X10);
                push_reg(j, rk, A64_X0); return;
            }
            case 1: {
                VSlot a = pop_scalar(j); flush_x0(j); load_vslot(j, &a, A64_X9);
                if (is_f64) a64_mov_imm64(&j->cb, A64_X10, 0x8000000000000000ULL);
                else a64_mov_imm32(&j->cb, A64_X10, 0x80000000u);
                a64_eor_rr(&j->cb, is_f64, A64_X0, A64_X9, A64_X10);
                push_reg(j, rk, A64_X0); return;
            }
            case 2: emit_unary_helper(j, rk, is_f64 ? (void *)nw_hlp_f64_ceil : (void *)nw_hlp_f32_ceil, 0); return;
            case 3: emit_unary_helper(j, rk, is_f64 ? (void *)nw_hlp_f64_floor : (void *)nw_hlp_f32_floor, 0); return;
            case 4: emit_unary_helper(j, rk, is_f64 ? (void *)nw_hlp_f64_trunc : (void *)nw_hlp_f32_trunc, 0); return;
            case 5: emit_unary_helper(j, rk, is_f64 ? (void *)nw_hlp_f64_nearest : (void *)nw_hlp_f32_nearest, 0); return;
            case 6: {
                VSlot a = pop_scalar(j); flush_x0(j); load_vslot(j, &a, A64_X9);
                a64_fmov_to_fp(&j->cb, is_f64, 0, A64_X9);
                a64_fsqrt(&j->cb, is_f64, 0, 0);
                a64_fmov_from_fp(&j->cb, is_f64, A64_X0, 0);
                push_reg(j, rk, A64_X0); return;
            }
            case 7: case 8: case 9: case 10: {
                VSlot b = pop_scalar(j), a = pop_scalar(j); flush_x0(j);
                load_pair(j, &a, A64_X9, &b, A64_X10);
                a64_fmov_to_fp(&j->cb, is_f64, 0, A64_X9);
                a64_fmov_to_fp(&j->cb, is_f64, 1, A64_X10);
                if (base == 7) a64_fadd(&j->cb, is_f64, 0, 0, 1);
                else if (base == 8) a64_fsub(&j->cb, is_f64, 0, 0, 1);
                else if (base == 9) a64_fmul(&j->cb, is_f64, 0, 0, 1);
                else a64_fdiv(&j->cb, is_f64, 0, 0, 1);
                a64_fmov_from_fp(&j->cb, is_f64, A64_X0, 0);
                push_reg(j, rk, A64_X0); return;
            }
            case 11: emit_binary_helper(j, rk, is_f64 ? (void *)nw_hlp_f64_min : (void *)nw_hlp_f32_min); return;
            case 12: emit_binary_helper(j, rk, is_f64 ? (void *)nw_hlp_f64_max : (void *)nw_hlp_f32_max); return;
            case 13: {
                VSlot b = pop_scalar(j), a = pop_scalar(j); flush_x0(j);
                load_pair(j, &a, A64_X9, &b, A64_X10);
                if (is_f64) {
                    a64_mov_imm64(&j->cb, A64_X11, 0x7FFFFFFFFFFFFFFFULL); a64_and_rr(&j->cb, 1, A64_X9, A64_X9, A64_X11);
                    a64_mov_imm64(&j->cb, A64_X11, 0x8000000000000000ULL); a64_and_rr(&j->cb, 1, A64_X10, A64_X10, A64_X11);
                    a64_orr_rr(&j->cb, 1, A64_X0, A64_X9, A64_X10);
                } else {
                    a64_mov_imm32(&j->cb, A64_X11, 0x7FFFFFFFu); a64_and_rr(&j->cb, 0, A64_X9, A64_X9, A64_X11);
                    a64_mov_imm32(&j->cb, A64_X11, 0x80000000u); a64_and_rr(&j->cb, 0, A64_X10, A64_X10, A64_X11);
                    a64_orr_rr(&j->cb, 0, A64_X0, A64_X9, A64_X10);
                }
                push_reg(j, rk, A64_X0); return;
            }
        }
    }

    switch (op) {
        case 0xA7: { VSlot a = pop_scalar(j); flush_x0(j); load_vslot(j, &a, A64_X9); a64_mov_rr(&j->cb, 0, A64_X0, A64_X9); push_reg(j, NW_VAL_I32, A64_X0); return; }
        case 0xA8: emit_unary_helper(j, NW_VAL_I32, (void *)nw_hlp_i32_trunc_f32_s, 1); return;
        case 0xA9: emit_unary_helper(j, NW_VAL_I32, (void *)nw_hlp_i32_trunc_f32_u, 1); return;
        case 0xAA: emit_unary_helper(j, NW_VAL_I32, (void *)nw_hlp_i32_trunc_f64_s, 1); return;
        case 0xAB: emit_unary_helper(j, NW_VAL_I32, (void *)nw_hlp_i32_trunc_f64_u, 1); return;
        case 0xAC: { VSlot a = pop_scalar(j); flush_x0(j); load_vslot(j, &a, A64_X9); a64_sxtw(&j->cb, A64_X0, A64_X9); push_reg(j, NW_VAL_I64, A64_X0); return; }
        case 0xAD: { VSlot a = pop_scalar(j); flush_x0(j); load_vslot(j, &a, A64_X9); a64_mov_rr(&j->cb, 0, A64_X0, A64_X9); push_reg(j, NW_VAL_I64, A64_X0); return; }
        case 0xAE: emit_unary_helper(j, NW_VAL_I64, (void *)nw_hlp_i64_trunc_f32_s, 1); return;
        case 0xAF: emit_unary_helper(j, NW_VAL_I64, (void *)nw_hlp_i64_trunc_f32_u, 1); return;
        case 0xB0: emit_unary_helper(j, NW_VAL_I64, (void *)nw_hlp_i64_trunc_f64_s, 1); return;
        case 0xB1: emit_unary_helper(j, NW_VAL_I64, (void *)nw_hlp_i64_trunc_f64_u, 1); return;
        case 0xB2: case 0xB3: case 0xB4: case 0xB5:
        case 0xB7: case 0xB8: case 0xB9: case 0xBA: {
            int is_f64 = (op >= 0xB7);
            int is_unsigned = (op == 0xB3 || op == 0xB5 || op == 0xB8 || op == 0xBA);
            int sf = (op == 0xB4 || op == 0xB5 || op == 0xB9 || op == 0xBA);
            VSlot a = pop_scalar(j); flush_x0(j); load_vslot(j, &a, A64_X9);
            if (is_unsigned) a64_ucvtf(&j->cb, is_f64, sf, 0, A64_X9);
            else a64_scvtf(&j->cb, is_f64, sf, 0, A64_X9);
            a64_fmov_from_fp(&j->cb, is_f64, A64_X0, 0);
            push_reg(j, is_f64 ? NW_VAL_F64 : NW_VAL_F32, A64_X0); return;
        }
        case 0xB6: { VSlot a = pop_scalar(j); flush_x0(j); load_vslot(j, &a, A64_X9); a64_fmov_to_fp(&j->cb, 1, 0, A64_X9); a64_fcvt_s_d(&j->cb, 0, 0); a64_fmov_from_fp(&j->cb, 0, A64_X0, 0); push_reg(j, NW_VAL_F32, A64_X0); return; }
        case 0xBB: { VSlot a = pop_scalar(j); flush_x0(j); load_vslot(j, &a, A64_X9); a64_fmov_to_fp(&j->cb, 0, 0, A64_X9); a64_fcvt_d_s(&j->cb, 0, 0); a64_fmov_from_fp(&j->cb, 1, A64_X0, 0); push_reg(j, NW_VAL_F64, A64_X0); return; }
        case 0xBC: case 0xBD: case 0xBE: case 0xBF: {
            static const uint8_t rks[4] = { NW_VAL_I32, NW_VAL_I64, NW_VAL_F32, NW_VAL_F64 };
            VSlot a = pop_scalar(j); flush_x0(j); load_vslot(j, &a, A64_X0); push_reg(j, rks[op - 0xBC], A64_X0); return;
        }
        case 0xC0: case 0xC1: case 0xC2: case 0xC3: case 0xC4: {
            VSlot a = pop_scalar(j); flush_x0(j); load_vslot(j, &a, A64_X9);
            if (op == 0xC0) { a64_sxtb(&j->cb, 0, A64_X0, A64_X9); push_reg(j, NW_VAL_I32, A64_X0); }
            else if (op == 0xC1) { a64_sxth(&j->cb, 0, A64_X0, A64_X9); push_reg(j, NW_VAL_I32, A64_X0); }
            else if (op == 0xC2) { a64_sxtb(&j->cb, 1, A64_X0, A64_X9); push_reg(j, NW_VAL_I64, A64_X0); }
            else if (op == 0xC3) { a64_sxth(&j->cb, 1, A64_X0, A64_X9); push_reg(j, NW_VAL_I64, A64_X0); }
            else { a64_sxtw(&j->cb, A64_X0, A64_X9); push_reg(j, NW_VAL_I64, A64_X0); }
            return;
        }
        default: j->err = 1; return;
    }
}

/* ---------- WasmGC (0xFB) ---------- */

static void emit_store_typed_field(Jit *j, uint8_t k, int addr_reg, int src_reg) {
    if (k == NW_VAL_I8) a64_strb(&j->cb, src_reg, addr_reg, 0);
    else if (k == NW_VAL_I16) a64_strh(&j->cb, src_reg, addr_reg, 0);
    else if (k == NW_VAL_I64 || k == NW_VAL_F64) a64_str(&j->cb, 1, src_reg, addr_reg, 0);
    else a64_str(&j->cb, 0, src_reg, addr_reg, 0);
}

static void emit_load_typed_field(Jit *j, uint8_t k, int sx, int dst_reg, int addr_reg, uint8_t *rk) {
    if (k == NW_VAL_I8) {
        if (sx) a64_ldrsb(&j->cb, 0, dst_reg, addr_reg, 0);
        else a64_ldrb(&j->cb, dst_reg, addr_reg, 0);
        *rk = NW_VAL_I32;
    } else if (k == NW_VAL_I16) {
        if (sx) a64_ldrsh(&j->cb, 0, dst_reg, addr_reg, 0);
        else a64_ldrh(&j->cb, dst_reg, addr_reg, 0);
        *rk = NW_VAL_I32;
    } else if (k == NW_VAL_I64 || k == NW_VAL_F64) {
        a64_ldr(&j->cb, 1, dst_reg, addr_reg, 0); *rk = k;
    } else {
        a64_ldr(&j->cb, 0, dst_reg, addr_reg, 0); *rk = k;
    }
}

static void emit_ref_test_code(Jit *j, int32_t raw_ht, int nullable, int reg_ref, int reg_out) {
    int32_t target_ht = j_heap_type(j, raw_ht);
    if (j->err) return;
    if (reg_ref != A64_X1) a64_mov_rr(&j->cb, 0, A64_X1, reg_ref);
    a64_mov_imm32(&j->cb, A64_X2, (uint32_t)target_ht);
    a64_mov_imm32(&j->cb, A64_X3, (uint32_t)nullable);
    emit_call_stub(j, NW_STUB_REF_TEST);
    if (reg_out != A64_X0) a64_mov_rr(&j->cb, 0, reg_out, A64_X0);
}

static void emit_gc_op(Jit *j) {
    uint32_t sub = j_uleb32(j);
    if (j->err) return;
    switch (sub) {
        case 0: case 1: {
            uint32_t ltid = j_uleb32(j);
            uint32_t ctid = j_type_id(j, ltid, NW_TYPE_STRUCT);
            if (j->err) return;
            const NwCanonType *ct = &j->vm->types[ctid];
            uint32_t nf = (sub == 0) ? ct->count : 0;
            if (j->ctrl_sp == 0 || j->sp < j->ctrl[j->ctrl_sp - 1u].entry_sp + nf) { j->err = 1; return; }
            uint32_t base_sp = j->sp - nf;
            const NwFieldDesc *fs = &j->vm->fields[ct->data_off];
            for (uint32_t i = 0; i < nf; i++) {
                if ((fs[i].kind == NW_VAL_REF) != (j->vs[base_sp + i].kind == NW_VAL_REF)) { j->err = 1; return; }
            }

            emit_sync_gc_sp(j);
            a64_mov_imm32(&j->cb, A64_X1, ct->size_bytes);
            a64_mov_imm32(&j->cb, A64_X2, ctid);
            a64_mov_imm32(&j->cb, A64_X3, sub == 1 ? 1u : 0u);
            emit_call_stub(j, NW_STUB_STRUCT_ALLOC);

            if (sub == 0 && nf > 0) {
                a64_mov_rr(&j->cb, 0, A64_X10, A64_X0);
                a64_add_rr(&j->cb, 1, A64_X11, A64_HEAP, A64_X10);
                for (uint32_t i = 0; i < nf; i++) {
                    load_vslot(j, &j->vs[base_sp + i], A64_X12);
                    a64_add_signed(&j->cb, A64_X13, A64_X11, fs[i].offset);
                    emit_store_typed_field(j, fs[i].kind, A64_X13, A64_X12);
                }
                a64_mov_rr(&j->cb, 0, A64_X0, A64_X10);
            }
            while (j->sp > base_sp) (void)pop_vs(j);
            push_reg(j, NW_VAL_REF, A64_X0);
            return;
        }
        case 2: case 3: case 4: {
            uint32_t ltid = j_uleb32(j), fidx = j_uleb32(j);
            uint32_t ctid = j_type_id(j, ltid, NW_TYPE_STRUCT);
            if (j->err) return;
            const NwCanonType *ct = &j->vm->types[ctid];
            if (fidx >= ct->count) { j->err = 1; return; }
            NwFieldDesc fd = j->vm->fields[ct->data_off + fidx];
            VSlot obj = pop_ref(j);
            if (j->err) return;
            flush_x0(j);
            load_vslot(j, &obj, A64_X9);
            emit_check_obj_type(j, A64_X9, ctid);
            a64_add_rr(&j->cb, 1, A64_X10, A64_HEAP, A64_X9);
            a64_add_signed(&j->cb, A64_X10, A64_X10, fd.offset);
            uint8_t rk = NW_VAL_I32;
            emit_load_typed_field(j, fd.kind, sub == 3, A64_X0, A64_X10, &rk);
            push_reg(j, rk, A64_X0);
            return;
        }
        case 5: {
            uint32_t ltid = j_uleb32(j), fidx = j_uleb32(j);
            uint32_t ctid = j_type_id(j, ltid, NW_TYPE_STRUCT);
            if (j->err) return;
            const NwCanonType *ct = &j->vm->types[ctid];
            if (fidx >= ct->count) { j->err = 1; return; }
            NwFieldDesc fd = j->vm->fields[ct->data_off + fidx];
            VSlot val = pop_typed(j, fd.kind == NW_VAL_REF), obj = pop_ref(j);
            if (j->err) return;
            flush_x0(j);
            load_pair(j, &obj, A64_X9, &val, A64_X10);
            emit_check_obj_type(j, A64_X9, ctid);
            a64_add_rr(&j->cb, 1, A64_X11, A64_HEAP, A64_X9);
            a64_add_signed(&j->cb, A64_X11, A64_X11, fd.offset);
            emit_store_typed_field(j, fd.kind, A64_X11, A64_X10);
            return;
        }
        case 6: case 7: {
            uint32_t ltid = j_uleb32(j);
            uint32_t ctid = j_type_id(j, ltid, NW_TYPE_ARRAY);
            if (j->err) return;
            const NwCanonType *ct = &j->vm->types[ctid];
            VSlot len_s = pop_scalar(j);
            if (j->err) return;
            if (sub == 6) {
                VSlot top = peek_vs(j);
                if (j->err || (ct->size_bytes == NW_VAL_REF) != (top.kind == NW_VAL_REF)) { j->err = 1; return; }
            }
            emit_sync_gc_sp(j);
            load_vslot(j, &len_s, A64_X2);
            a64_mov_rr(&j->cb, 1, A64_X0, A64_VM);
            a64_mov_imm32(&j->cb, A64_X1, ctid);
            a64_mov_rr(&j->cb, 1, A64_X3, A64_GC_SP);
            emit_call_stub(j, NW_STUB_ARRAY_ALLOC);
            if (sub == 6) {
                VSlot init_s = pop_typed(j, ct->size_bytes == NW_VAL_REF);
                a64_stp_pre(&j->cb, A64_X0, A64_X0, A64_SP, -16);
                a64_mov_rr(&j->cb, 0, A64_X10, A64_X0);
                load_vslot(j, &init_s, A64_X3);
                a64_add_rr(&j->cb, 1, A64_X11, A64_HEAP, A64_X10);
                a64_ldr(&j->cb, 0, A64_X4, A64_X11, 4); /* len */
                a64_mov_rr(&j->cb, 1, A64_X0, A64_VM);
                a64_mov_rr(&j->cb, 0, A64_X1, A64_X10);
                a64_mov_imm32(&j->cb, A64_X2, 0);
                a64_mov_imm32(&j->cb, A64_X5, ctid);
                emit_call_stub(j, NW_STUB_ARRAY_FILL);
                a64_ldp_post(&j->cb, A64_X0, A64_X10, A64_SP, 16);
            }
            push_reg(j, NW_VAL_REF, A64_X0);
            return;
        }
        case 8: {
            uint32_t ltid = j_uleb32(j), alen = j_uleb32(j);
            uint32_t ctid = j_type_id(j, ltid, NW_TYPE_ARRAY);
            if (j->err || alen > 4096u) { j->err = 1; return; }
            const NwCanonType *ct = &j->vm->types[ctid];
            if (j->ctrl_sp == 0 || j->sp < j->ctrl[j->ctrl_sp - 1u].entry_sp + alen) { j->err = 1; return; }
            uint32_t base_sp = j->sp - alen;
            for (uint32_t i = 0; i < alen; i++) {
                if ((ct->size_bytes == NW_VAL_REF) != (j->vs[base_sp + i].kind == NW_VAL_REF)) { j->err = 1; return; }
            }
            emit_sync_gc_sp(j);
            a64_mov_rr(&j->cb, 1, A64_X0, A64_VM);
            a64_mov_imm32(&j->cb, A64_X1, ctid);
            a64_mov_imm32(&j->cb, A64_X2, alen);
            a64_mov_rr(&j->cb, 1, A64_X3, A64_GC_SP);
            emit_call_stub(j, NW_STUB_ARRAY_ALLOC);
            a64_mov_rr(&j->cb, 0, A64_X10, A64_X0);
            a64_add_rr(&j->cb, 1, A64_X11, A64_HEAP, A64_X10);
            for (uint32_t i = 0; i < alen; i++) {
                load_vslot(j, &j->vs[base_sp + i], A64_X12);
                a64_add_signed(&j->cb, A64_X13, A64_X11, (int32_t)(NW_OBJ_HDR_BYTES + i * ct->count));
                emit_store_typed_field(j, (uint8_t)ct->size_bytes, A64_X13, A64_X12);
            }
            while (j->sp > base_sp) (void)pop_vs(j);
            push_reg(j, NW_VAL_REF, A64_X10);
            return;
        }
        case 9: {
            uint32_t ltid = j_uleb32(j), didx = j_uleb32(j);
            uint32_t ctid = j_type_id(j, ltid, NW_TYPE_ARRAY);
            if (j->err || j->vm->types[ctid].size_bytes == NW_VAL_REF) { j->err = 1; return; }
            VSlot len_s = pop_scalar(j), off_s = pop_scalar(j);
            if (j->err) return;
            emit_sync_gc_sp(j);
            load_vslot(j, &off_s, A64_X4);
            load_vslot(j, &len_s, A64_X5);
            a64_mov_rr(&j->cb, 1, A64_X0, A64_VM);
            a64_mov_imm32(&j->cb, A64_X1, j->vm->funcs[j->func_id].mod_id);
            a64_mov_imm32(&j->cb, A64_X2, ctid);
            a64_mov_imm32(&j->cb, A64_X3, didx);
            a64_mov_rr(&j->cb, 1, A64_X6, A64_GC_SP);
            emit_call_stub(j, NW_STUB_ARRAY_DATA);
            push_reg(j, NW_VAL_REF, A64_X0);
            return;
        }
        case 11: case 12: case 13: {
            uint32_t ltid = j_uleb32(j);
            uint32_t ctid = j_type_id(j, ltid, NW_TYPE_ARRAY);
            if (j->err) return;
            const NwCanonType *ct = &j->vm->types[ctid];
            VSlot idx_s = pop_scalar(j), arr_s = pop_ref(j);
            if (j->err) return;
            flush_x0(j);
            load_pair(j, &arr_s, A64_X9, &idx_s, A64_X10);
            emit_check_obj_type(j, A64_X9, ctid);
            a64_mov_rr(&j->cb, 0, A64_X10, A64_X10);
            a64_add_rr(&j->cb, 1, A64_X11, A64_HEAP, A64_X9);
            a64_ldr(&j->cb, 0, A64_X12, A64_X11, 4);
            a64_cmp_rr(&j->cb, 0, A64_X10, A64_X12);
            emit_bcond_stub(j, A64_HS, NW_STUB_TRAP_OOB_ARR);
            a64_add_imm(&j->cb, 1, A64_X11, A64_X11, NW_OBJ_HDR_BYTES);
            uint32_t sh = ct->count == 1 ? 0 : (ct->count == 2 ? 1 : (ct->count == 4 ? 2 : 3));
            a64_add_rr_lsl(&j->cb, 1, A64_X11, A64_X11, A64_X10, sh);
            uint8_t rk = NW_VAL_I32;
            emit_load_typed_field(j, (uint8_t)ct->size_bytes, sub == 12, A64_X0, A64_X11, &rk);
            push_reg(j, rk, A64_X0);
            return;
        }
        case 14: {
            uint32_t ltid = j_uleb32(j);
            uint32_t ctid = j_type_id(j, ltid, NW_TYPE_ARRAY);
            if (j->err) return;
            const NwCanonType *ct = &j->vm->types[ctid];
            flush_x0(j);
            VSlot val_s = pop_typed(j, ct->size_bytes == NW_VAL_REF);
            VSlot idx_s = pop_scalar(j), arr_s = pop_ref(j);
            if (j->err) return;
            load_vslot(j, &arr_s, A64_X9);
            emit_check_obj_type(j, A64_X9, ctid);
            load_vslot(j, &idx_s, A64_X10);
            a64_mov_rr(&j->cb, 0, A64_X10, A64_X10);
            a64_add_rr(&j->cb, 1, A64_X11, A64_HEAP, A64_X9);
            a64_ldr(&j->cb, 0, A64_X12, A64_X11, 4);
            a64_cmp_rr(&j->cb, 0, A64_X10, A64_X12);
            emit_bcond_stub(j, A64_HS, NW_STUB_TRAP_OOB_ARR);
            a64_add_imm(&j->cb, 1, A64_X11, A64_X11, NW_OBJ_HDR_BYTES);
            uint32_t sh = ct->count == 1 ? 0 : (ct->count == 2 ? 1 : (ct->count == 4 ? 2 : 3));
            a64_add_rr_lsl(&j->cb, 1, A64_X11, A64_X11, A64_X10, sh);
            load_vslot(j, &val_s, A64_X12);
            emit_store_typed_field(j, (uint8_t)ct->size_bytes, A64_X11, A64_X12);
            return;
        }
        case 15: {
            VSlot arr_s = pop_ref(j);
            if (j->err) return;
            flush_x0(j);
            load_vslot(j, &arr_s, A64_X1);
            a64_mov_rr(&j->cb, 1, A64_X0, A64_VM);
            emit_call_stub(j, NW_STUB_ARRAY_LEN);
            push_reg(j, NW_VAL_I32, A64_X0);
            return;
        }
        case 16: {
            uint32_t ltid = j_uleb32(j);
            uint32_t ctid = j_type_id(j, ltid, NW_TYPE_ARRAY);
            if (j->err) return;
            const NwCanonType *ct = &j->vm->types[ctid];
            flush_x0(j);
            VSlot l = pop_scalar(j), v = pop_typed(j, ct->size_bytes == NW_VAL_REF);
            VSlot idx = pop_scalar(j), arr = pop_ref(j);
            if (j->err) return;
            load_vslot(j, &arr, A64_X1); load_vslot(j, &idx, A64_X2); load_vslot(j, &v, A64_X3); load_vslot(j, &l, A64_X4);
            a64_mov_rr(&j->cb, 1, A64_X0, A64_VM); a64_mov_imm32(&j->cb, A64_X5, ctid);
            emit_call_stub(j, NW_STUB_ARRAY_FILL); return;
        }
        case 17: {
            uint32_t dlt = j_uleb32(j), slt = j_uleb32(j);
            uint32_t dct = j_type_id(j, dlt, NW_TYPE_ARRAY);
            uint32_t sct = j_type_id(j, slt, NW_TYPE_ARRAY);
            if (j->err || j->vm->types[dct].size_bytes != j->vm->types[sct].size_bytes ||
                j->vm->types[dct].count != j->vm->types[sct].count) { j->err = 1; return; }
            flush_x0(j);
            VSlot len = pop_scalar(j), si = pop_scalar(j), sr = pop_ref(j), di = pop_scalar(j), dr = pop_ref(j);
            if (j->err) return;
            load_vslot(j, &dr, A64_X1); load_vslot(j, &di, A64_X2); load_vslot(j, &sr, A64_X3);
            load_vslot(j, &si, A64_X4); load_vslot(j, &len, A64_X5);
            a64_mov_rr(&j->cb, 1, A64_X0, A64_VM); a64_mov_imm32(&j->cb, A64_X6, dct);
            emit_call_stub(j, NW_STUB_ARRAY_COPY); return;
        }
        case 20: case 21: {
            int32_t ht = j_sleb32(j);
            VSlot r = pop_ref(j);
            if (j->err) return;
            flush_x0(j);
            load_vslot(j, &r, A64_X1);
            emit_ref_test_code(j, ht, sub == 21, A64_X1, A64_X0);
            push_reg(j, NW_VAL_I32, A64_X0); return;
        }
        case 22: case 23: {
            int32_t ht = j_sleb32(j);
            int32_t target_ht = j_heap_type(j, ht);
            VSlot r = pop_ref(j);
            if (j->err) return;
            flush_x0(j);
            load_vslot(j, &r, A64_X1);
            a64_mov_imm32(&j->cb, A64_X2, (uint32_t)target_ht);
            a64_mov_imm32(&j->cb, A64_X3, sub == 23 ? 1u : 0u);
            emit_call_stub(j, NW_STUB_REF_CAST);
            push_reg(j, NW_VAL_REF, A64_X0); return;
        }
        case 24: case 25: {
            if (j->pos >= j->end) { j->err = 1; return; }
            uint8_t flags = j->code[j->pos++];
            uint32_t label = j_uleb32(j); (void)j_sleb32(j); int32_t ht2 = j_sleb32(j);
            if (j->err || flags > 3u) { j->err = 1; return; }
            VSlot r = pop_ref(j);
            if (j->err) return;
            flush_x0(j);
            load_vslot(j, &r, A64_X9);
            a64_stp_pre(&j->cb, A64_X9, A64_X9, A64_SP, -16);
            emit_ref_test_code(j, ht2, (flags & 2u) != 0, A64_X9, A64_X0);
            a64_ldp_post(&j->cb, A64_X9, A64_X10, A64_SP, 16);
            a64_mov_rr(&j->cb, 0, A64_X11, A64_X0);
            push_reg(j, NW_VAL_REF, A64_X9);
            flush_x0(j);
            a64_cmp_rr(&j->cb, 0, A64_X11, A64_ZR);
            size_t skip = a64_bcond_long(&j->cb, sub == 24 ? A64_EQ : A64_NE);
            emit_branch_to(j, label, 0);
            a64_patch_b(&j->cb, skip, j->cb.len); return;
        }
        case 26: case 27: {
            VSlot top = peek_vs(j);
            if (j->err || top.kind != NW_VAL_REF) { j->err = 1; return; }
            return;
        }
        case 28: {
            VSlot v = pop_scalar(j);
            if (j->err) return;
            flush_x0(j); load_vslot(j, &v, A64_X9);
            a64_lsl_imm(&j->cb, 0, A64_X9, A64_X9, 1);
            a64_mov_imm32(&j->cb, A64_X10, 1);
            a64_orr_rr(&j->cb, 0, A64_X0, A64_X9, A64_X10);
            push_reg(j, NW_VAL_REF, A64_X0); return;
        }
        case 29: case 30: {
            VSlot r = pop_ref(j);
            if (j->err) return;
            flush_x0(j); load_vslot(j, &r, A64_X9);
            emit_cbz_stub(j, 0, A64_X9, NW_STUB_TRAP_NULL_REF);
            a64_mov_imm32(&j->cb, A64_X10, 1);
            a64_tst_rr(&j->cb, 0, A64_X9, A64_X10);
            emit_bcond_stub(j, A64_EQ, NW_STUB_TRAP_BAD_CAST);
            if (sub == 29) a64_asr_imm(&j->cb, 0, A64_X0, A64_X9, 1);
            else a64_lsr_imm(&j->cb, 0, A64_X0, A64_X9, 1);
            push_reg(j, NW_VAL_I32, A64_X0); return;
        }
        default: j->err = 1; return;
    }
}

/* ---------- Misc (0xFC) ---------- */

static void emit_misc_op(Jit *j) {
    uint32_t sub = j_uleb32(j);
    if (j->err) return;
    switch (sub) {
        case 0: emit_unary_helper(j, NW_VAL_I32, (void *)nw_hlp_i32_trunc_sat_f32_s, 0); return;
        case 1: emit_unary_helper(j, NW_VAL_I32, (void *)nw_hlp_i32_trunc_sat_f32_u, 0); return;
        case 2: emit_unary_helper(j, NW_VAL_I32, (void *)nw_hlp_i32_trunc_sat_f64_s, 0); return;
        case 3: emit_unary_helper(j, NW_VAL_I32, (void *)nw_hlp_i32_trunc_sat_f64_u, 0); return;
        case 4: emit_unary_helper(j, NW_VAL_I64, (void *)nw_hlp_i64_trunc_sat_f32_s, 0); return;
        case 5: emit_unary_helper(j, NW_VAL_I64, (void *)nw_hlp_i64_trunc_sat_f32_u, 0); return;
        case 6: emit_unary_helper(j, NW_VAL_I64, (void *)nw_hlp_i64_trunc_sat_f64_s, 0); return;
        case 7: emit_unary_helper(j, NW_VAL_I64, (void *)nw_hlp_i64_trunc_sat_f64_u, 0); return;
        case 8: {
            uint32_t didx = j_uleb32(j);
            if (j->err || j->pos >= j->end || j->code[j->pos++] != 0) { j->err = 1; return; }
            flush_x0(j); VSlot l = pop_scalar(j), s = pop_scalar(j), d = pop_scalar(j);
            if (j->err) return;
            load_vslot(j, &d, A64_X3); load_vslot(j, &s, A64_X4); load_vslot(j, &l, A64_X5);
            a64_mov_rr(&j->cb, 1, A64_X0, A64_VM);
            a64_mov_imm32(&j->cb, A64_X1, j->vm->funcs[j->func_id].mod_id);
            a64_mov_imm32(&j->cb, A64_X2, didx);
            a64_call_abs(&j->cb, (void *)nw_hlp_mem_init); return;
        }
        case 9: {
            uint32_t didx = j_uleb32(j);
            if (j->err) return;
            flush_x0(j);
            a64_mov_rr(&j->cb, 1, A64_X0, A64_VM);
            a64_mov_imm32(&j->cb, A64_X1, j->vm->funcs[j->func_id].mod_id);
            a64_mov_imm32(&j->cb, A64_X2, didx);
            a64_call_abs(&j->cb, (void *)nw_hlp_data_drop); return;
        }
        case 10: {
            if (j->pos + 2 > j->end || j->code[j->pos] != 0 || j->code[j->pos + 1] != 0) { j->err = 1; return; }
            j->pos += 2;
            flush_x0(j); VSlot l = pop_scalar(j), s = pop_scalar(j), d = pop_scalar(j);
            if (j->err) return;
            load_vslot(j, &d, A64_X1); load_vslot(j, &s, A64_X2); load_vslot(j, &l, A64_X3);
            a64_mov_rr(&j->cb, 1, A64_X0, A64_VM);
            a64_call_abs(&j->cb, (void *)nw_hlp_mem_copy); return;
        }
        case 11: {
            if (j->pos >= j->end || j->code[j->pos++] != 0) { j->err = 1; return; }
            flush_x0(j); VSlot l = pop_scalar(j), v = pop_scalar(j), d = pop_scalar(j);
            if (j->err) return;
            load_vslot(j, &d, A64_X1); load_vslot(j, &v, A64_X2); load_vslot(j, &l, A64_X3);
            a64_mov_rr(&j->cb, 1, A64_X0, A64_VM);
            a64_call_abs(&j->cb, (void *)nw_hlp_mem_fill); return;
        }
        case 16: {
            uint32_t tidx = j_uleb32(j);
            if (j->err || tidx != 0) { j->err = 1; return; }
            flush_x0(j);
            a64_ldr(&j->cb, 0, A64_X0, A64_VM, (int32_t)offsetof(NwVM, table_size));
            push_reg(j, NW_VAL_I32, A64_X0); return;
        }
        default: j->err = 1; return;
    }
}

static void skip_unreachable_op(Jit *j, uint8_t op) {
    if (op == 0xFB) {
        uint32_t sub = j_uleb32(j);
        if (sub <= 1 || sub == 6 || sub == 7 || (sub >= 11 && sub <= 14) || sub == 16) (void)j_uleb32(j);
        else if ((sub >= 2 && sub <= 5) || (sub >= 8 && sub <= 10) || (sub >= 17 && sub <= 19)) { (void)j_uleb32(j); (void)j_uleb32(j); }
        else if (sub >= 20 && sub <= 23) (void)j_sleb32(j);
        else if (sub == 24 || sub == 25) { if (j->pos < j->end) j->pos++; else j->err = 1; (void)j_uleb32(j); (void)j_sleb32(j); (void)j_sleb32(j); }
    } else if (op == 0xFC) {
        uint32_t sub = j_uleb32(j);
        if (sub == 8) { (void)j_uleb32(j); if (j->pos < j->end) j->pos++; else j->err = 1; }
        else if (sub == 9 || sub == 13 || (sub >= 15 && sub <= 17)) (void)j_uleb32(j);
        else if (sub == 10) { if (j->pos + 2 <= j->end) j->pos += 2; else j->err = 1; }
        else if (sub == 11) { if (j->pos < j->end) j->pos++; else j->err = 1; }
        else if (sub == 12 || sub == 14) { (void)j_uleb32(j); (void)j_uleb32(j); }
    } else if (op == 0x02 || op == 0x03 || op == 0x04) {
        uint8_t rk = j_blocktype(j);
        push_ctrl(j, (CtrlBlock){ op == 0x02 ? CTRL_BLOCK : (op == 0x03 ? CTRL_LOOP : CTRL_IF), rk, 1, 0, j->sp, j->g_slots, j->exn_depth, 0, 0, NULL, 0, 0 });
    } else if (op == 0x1F) {
        uint8_t rk = j_blocktype(j);
        uint32_t nc = j_uleb32(j);
        if (j->err || nc > j->end - j->pos || nc > 1024u) { j->err = 1; return; }
        for (uint32_t i = 0; i < nc && !j->err; i++) {
            if (j->pos >= j->end) { j->err = 1; return; }
            uint8_t ck = j->code[j->pos++];
            if (ck <= 1) (void)j_uleb32(j);
            (void)j_uleb32(j);
        }
        push_ctrl(j, (CtrlBlock){ CTRL_TRY, rk, 1, 0, j->sp, j->g_slots, j->exn_depth, 0, 0, NULL, 0, 0 });
    } else if (op == 0x08 || op == 0x0C || op == 0x0D || op == 0x10 || op == 0x12 || op == 0x14 || op == 0x15 ||
               (op >= 0x20 && op <= 0x26) || op == 0xD2 || op == 0xD5 || op == 0xD6) (void)j_uleb32(j);
    else if (op == 0x0E) {
        uint32_t n = j_uleb32(j);
        if (j->err || n > j->end - j->pos || n > 65536u) { j->err = 1; return; }
        for (uint32_t i = 0; i <= n && !j->err; i++) (void)j_uleb32(j);
    } else if (op == 0x11 || op == 0x13) { (void)j_uleb32(j); (void)j_uleb32(j); }
    else if (op == 0x1C) {
        uint32_t n = j_uleb32(j);
        if (j->err || n > j->end - j->pos || n > 64u) { j->err = 1; return; }
        for (uint32_t i = 0; i < n && !j->err; i++) (void)j_valtype(j);
    } else if (op >= 0x28 && op <= 0x3E) { (void)j_uleb32(j); (void)j_uleb32(j); }
    else if (op == 0x3F || op == 0x40) { if (j->pos < j->end) j->pos++; else j->err = 1; }
    else if (op == 0x41 || op == 0xD0) (void)j_sleb32(j);
    else if (op == 0x42) (void)j_sleb64(j);
    else if (op == 0x43) { if (j->pos + 4 <= j->end) j->pos += 4; else j->err = 1; }
    else if (op == 0x44) { if (j->pos + 8 <= j->end) j->pos += 8; else j->err = 1; }
}

static void compile_one_op(Jit *j, uint8_t op) {
    CtrlBlock *cur = &j->ctrl[j->ctrl_sp - 1u];

    if (op == 0x05) {
        if (cur->kind != CTRL_IF || cur->has_else) { j->err = 1; return; }
        int parent_unreach = (j->ctrl_sp >= 2 && j->ctrl[j->ctrl_sp - 2u].unreachable);
        if (!cur->unreachable) {
            if (cur->res_kind != NW_VAL_VOID) {
                VSlot v = pop_typed(j, cur->res_kind == NW_VAL_REF);
                if (j->err) return;
                store_block_result(j, cur, &v);
            }
            if (j->sp != cur->entry_sp) { j->err = 1; return; }
            add_br_patch(cur, a64_b(&j->cb));
        }
        if (!parent_unreach) a64_patch_b(&j->cb, cur->if_false_patch, j->cb.len);
        j->sp = cur->entry_sp; j->x0_idx = -1;
        reset_g_slots_to(j, cur->entry_g_slots);
        j->exn_depth = cur->entry_exn_depth;
        cur->unreachable = (uint8_t)parent_unreach;
        cur->has_else = 1;
        return;
    }

    if (op == 0x0B) {
        uint32_t cidx = j->ctrl_sp - 1u;
        CtrlBlock b = j->ctrl[cidx];
        int parent_unreach = (cidx > 0 && j->ctrl[cidx - 1u].unreachable);

        if (b.kind == CTRL_IF && !b.has_else && b.res_kind != NW_VAL_VOID) {
            free(b.br_patches);
            j->ctrl[cidx].br_patches = NULL;
            j->err = 1; return;
        }
        if (!b.unreachable) {
            if (b.kind == CTRL_TRY) {
                a64_ldr(&j->cb, 0, A64_X9, A64_VM, (int32_t)offsetof(NwVM, exn_sp));
                a64_sub_imm(&j->cb, 0, A64_X9, A64_X9, 1);
                a64_str(&j->cb, 0, A64_X9, A64_VM, (int32_t)offsetof(NwVM, exn_sp));
            }
            if (b.res_kind != NW_VAL_VOID) {
                VSlot v = pop_typed(j, b.res_kind == NW_VAL_REF);
                if (j->err) { free(b.br_patches); j->ctrl[cidx].br_patches = NULL; return; }
                if (b.kind == CTRL_FUNC) load_vslot(j, &v, A64_X0);
                else { CtrlBlock tmp = b; tmp.kind = CTRL_BLOCK; store_block_result(j, &tmp, &v); }
            }
            if (j->sp != b.entry_sp) { free(b.br_patches); j->ctrl[cidx].br_patches = NULL; j->err = 1; return; }
        }
        if (b.kind == CTRL_IF && !b.has_else && !parent_unreach) a64_patch_b(&j->cb, b.if_false_patch, j->cb.len);
        for (uint32_t i = 0; i < b.br_count; i++) a64_patch_b(&j->cb, b.br_patches[i], j->cb.len);
        free(b.br_patches);

        for (uint32_t i = 0; i < j->pad_count; i++) {
            if (j->pads[i].target_ctrl_idx == cidx && !j->pads[i].has_target) {
                j->pads[i].target_idx = (b.kind == CTRL_LOOP) ? b.loop_idx : j->cb.len;
                j->pads[i].has_target = 1;
            }
        }

        j->ctrl_sp--; j->sp = b.entry_sp; j->x0_idx = -1;
        reset_g_slots_to(j, b.entry_g_slots);
        j->exn_depth = b.entry_exn_depth;

        if (b.kind != CTRL_FUNC && b.res_kind != NW_VAL_VOID) {
            if (b.res_kind == NW_VAL_REF) push_vs(j, (VSlot){ NW_VAL_REF, VLOC_GC, alloc_gc_slot(j), 0 });
            else push_vs(j, (VSlot){ b.res_kind, VLOC_FRAME, (uint16_t)j->sp, 0 });
        }
        return;
    }

    if (cur->unreachable) { skip_unreachable_op(j, op); return; }

    switch (op) {
        case 0x00: emit_jmp_stub(j, NW_STUB_TRAP_UNREACH); cur->unreachable = 1; return;
        case 0x01: return;
        case 0x02: case 0x03: {
            uint8_t rk = j_blocktype(j);
            if (j->err) return;
            flush_all_locals(j);
            push_ctrl(j, (CtrlBlock){ op == 0x02 ? CTRL_BLOCK : CTRL_LOOP, rk, 0, 0, j->sp, j->g_slots, j->exn_depth, j->cb.len, 0, NULL, 0, 0 });
            return;
        }
        case 0x04: {
            uint8_t rk = j_blocktype(j);
            VSlot cond = pop_scalar(j);
            if (j->err) return;
            if (cond.loc == VLOC_X0) {
                a64_mov_rr(&j->cb, 0, A64_X9, A64_X0);
                flush_all_locals(j);
            } else {
                flush_all_locals(j);
                load_vslot(j, &cond, A64_X9);
            }
            a64_cmp_rr(&j->cb, 0, A64_X9, A64_ZR);
            size_t fp = a64_bcond_long(&j->cb, A64_EQ);
            push_ctrl(j, (CtrlBlock){ CTRL_IF, rk, 0, 0, j->sp, j->g_slots, j->exn_depth, 0, fp, NULL, 0, 0 });
            return;
        }
        case 0x1F: {
            uint8_t rk = j_blocktype(j);
            uint32_t nc = j_uleb32(j);
            if (j->err || nc > j->end - j->pos || nc > 1024u) { j->err = 1; return; }
            flush_all_locals(j);
            NwCatchClause *clauses = nc ? jit_alloc_clauses(j->vm, nc) : NULL;
            if (nc && !clauses) { j->err = 1; return; }
            for (uint32_t i = 0; i < nc; i++) {
                if (j->pos >= j->end) { j->err = 1; return; }
                uint8_t ck = j->code[j->pos++];
                if (ck > 3u) { j->err = 1; return; }
                uint32_t tid = 0;
                int has_payload = 0;
                if (ck <= 1) {
                    uint32_t lt = j_uleb32(j);
                    if (j->err || lt >= j->mod->tag_count) { j->err = 1; return; }
                    tid = j->mod->tag_map[lt];
                    if (tid >= j->vm->tag_count) { j->err = 1; return; }
                    if (j->vm->types[j->vm->tag_types[tid]].count > 0) has_payload = 1;
                    if (ck == 1 && has_payload) { j->err = 1; return; }
                }
                uint32_t lbl = j_uleb32(j);
                if (j->err || lbl >= j->ctrl_sp) { j->err = 1; return; }
                uint32_t ti = j->ctrl_sp - 1u - lbl;
                CtrlBlock *tgt = &j->ctrl[ti];
                int pushes_ref = (ck == 0 && has_payload) || (ck == 1) || (ck == 3);
                if (pushes_ref && (tgt->kind == CTRL_LOOP || tgt->res_kind != NW_VAL_REF)) { j->err = 1; return; }
                if (!pushes_ref && tgt->kind != CTRL_LOOP && tgt->res_kind != NW_VAL_VOID) { j->err = 1; return; }
                clauses[i].kind = ck; clauses[i].tag_id = tid;
                clauses[i].target_gc_slots = tgt->entry_g_slots;
                clauses[i].target_exn_depth = tgt->entry_exn_depth;
                if (j->pad_count >= j->pad_cap) {
                    uint32_t ncap = j->pad_cap ? j->pad_cap * 2 : 16;
                    PendingPad *np = (PendingPad *)realloc(j->pads, ncap * sizeof(PendingPad));
                    if (!np) { j->err = 1; return; }
                    j->pads = np; j->pad_cap = ncap;
                }
                if (pushes_ref && tgt->entry_g_slots + 1u > j->max_g_slots) j->max_g_slots = tgt->entry_g_slots + 1u;
                j->pads[j->pad_count++] = (PendingPad){ clauses, i, ti, tgt->entry_g_slots, 0, 0, (uint8_t)(pushes_ref ? (ck == 1 ? 1u : 3u) : 2u), 0 };
            }
            a64_mov_rr(&j->cb, 1, A64_X0, A64_VM);
            a64_mov_rr(&j->cb, 1, A64_X1, A64_FP);
            a64_mov_sp(&j->cb, A64_X2, A64_SP);
            a64_mov_rr(&j->cb, 1, A64_X3, A64_GC_BASE);
            a64_mov_imm64(&j->cb, A64_X4, (uint64_t)(uintptr_t)clauses);
            a64_ldr(&j->cb, 0, A64_X5, A64_FP, -24);
            a64_mov_imm64(&j->cb, A64_X9, (uint64_t)nc << 32);
            a64_orr_rr(&j->cb, 1, A64_X5, A64_X5, A64_X9);
            emit_call_stub(j, NW_STUB_PUSH_EXN);
            push_ctrl(j, (CtrlBlock){ CTRL_TRY, rk, 0, 0, j->sp, j->g_slots, j->exn_depth, 0, 0, NULL, 0, 0 });
            j->exn_depth++;
            return;
        }
        case 0x08: {
            uint32_t lt = j_uleb32(j);
            if (j->err || lt >= j->mod->tag_count) { j->err = 1; return; }
            uint32_t gtid = j->mod->tag_map[lt];
            if (gtid >= j->vm->tag_count) { j->err = 1; return; }
            const NwCanonType *tt = &j->vm->types[j->vm->tag_types[gtid]];
            VSlot pl = {0};
            if (tt->count > 0) { pl = pop_ref(j); if (j->err) return; }
            emit_sync_gc_sp(j);
            if (tt->count > 0) load_vslot(j, &pl, A64_X2); else a64_mov_imm32(&j->cb, A64_X2, NW_REF_NULL);
            a64_mov_rr(&j->cb, 1, A64_X0, A64_VM);
            a64_mov_imm32(&j->cb, A64_X1, gtid);
            a64_mov_rr(&j->cb, 1, A64_X3, A64_GC_SP);
            emit_call_stub(j, NW_STUB_THROW);
            cur->unreachable = 1; return;
        }
        case 0x0A: {
            VSlot exn = pop_ref(j);
            if (j->err) return;
            flush_x0(j);
            load_vslot(j, &exn, A64_X1); a64_mov_rr(&j->cb, 1, A64_X0, A64_VM);
            emit_call_stub(j, NW_STUB_THROW_REF);
            cur->unreachable = 1; return;
        }
        case 0x0C: { uint32_t lbl = j_uleb32(j); if (j->err) return; emit_branch_to(j, lbl, 1); cur->unreachable = 1; return; }
        case 0x0D: {
            uint32_t lbl = j_uleb32(j);
            VSlot cond = pop_scalar(j);
            if (j->err) return;
            if (cond.loc == VLOC_X0) {
                a64_cmp_rr(&j->cb, 0, A64_X0, A64_ZR);
            } else {
                flush_x0(j);
                load_vslot(j, &cond, A64_X9);
                a64_cmp_rr(&j->cb, 0, A64_X9, A64_ZR);
            }
            size_t skip = a64_bcond_long(&j->cb, A64_EQ);
            emit_branch_to(j, lbl, 0);
            a64_patch_b(&j->cb, skip, j->cb.len);
            return;
        }
        case 0x0E: {
            uint32_t n = j_uleb32(j);
            if (j->err || n > j->end - j->pos || n > 65536u) { j->err = 1; return; }
            uint32_t *lbls = (uint32_t *)malloc((size_t)(n + 1u) * sizeof(uint32_t));
            if (!lbls) { j->err = 1; return; }
            for (uint32_t i = 0; i <= n && !j->err; i++) lbls[i] = j_uleb32(j);
            if (j->err) { free(lbls); return; }
            VSlot idx = pop_scalar(j);
            if (j->err) { free(lbls); return; }
            flush_x0(j);
            load_vslot(j, &idx, A64_X9);
            a64_mov_rr(&j->cb, 0, A64_X9, A64_X9);
            if (n < 8) {
                for (uint32_t i = 0; i < n && !j->err; i++) {
                    a64_mov_imm32(&j->cb, A64_X10, i);
                    a64_cmp_rr(&j->cb, 0, A64_X9, A64_X10);
                    size_t nx = a64_bcond_long(&j->cb, A64_NE);
                    emit_branch_to(j, lbls[i], 0);
                    a64_patch_b(&j->cb, nx, j->cb.len);
                }
                if (!j->err) emit_branch_to(j, lbls[n], 1);
            } else {
                /* Compact O(1) 4-byte-per-entry relative jump table! */
                a64_mov_imm32(&j->cb, A64_X10, n);
                a64_cmp_rr(&j->cb, 0, A64_X9, A64_X10);
                size_t def_j = a64_bcond_long(&j->cb, A64_HS);
                size_t tbl_adr = a64_adr(&j->cb, A64_X10);
                /* ldrsw x11, [x10, x9, lsl #2] -> 0xB8A9794B */
                a64_emit(&j->cb, 0xB8A07800u | ((uint32_t)A64_X9 << 16) | ((uint32_t)A64_X10 << 5) | A64_X11);
                a64_add_rr(&j->cb, 1, A64_X11, A64_X10, A64_X11);
                a64_br(&j->cb, A64_X11);
                size_t tbl_start = j->cb.len;
                a64_patch_adr(&j->cb, tbl_adr, tbl_start);
                for (uint32_t i = 0; i < n; i++) a64_emit(&j->cb, 0);
                for (uint32_t i = 0; i < n && !j->err && !j->cb.oom; i++) {
                    int32_t existing = -1;
                    for (uint32_t k = 0; k < i; k++) if (lbls[k] == lbls[i]) { existing = (int32_t)k; break; }
                    if (existing >= 0) {
                        j->cb.buf[tbl_start + i] = j->cb.buf[tbl_start + (size_t)existing];
                    } else {
                        j->cb.buf[tbl_start + i] = (uint32_t)((int32_t)(j->cb.len - tbl_start) * 4);
                        emit_branch_to(j, lbls[i], 0);
                    }
                }
                a64_patch_b(&j->cb, def_j, j->cb.len);
                if (!j->err) emit_branch_to(j, lbls[n], 1);
            }
            free(lbls); cur->unreachable = 1; return;
        }
        case 0x0F: emit_branch_to(j, j->ctrl_sp - 1u, 1); cur->unreachable = 1; return;
        case 0x10: case 0x12: {
            uint32_t lfi = j_uleb32(j);
            if (j->err || lfi >= j->mod->func_count) { j->err = 1; return; }
            uint32_t gfi = j->mod->func_map[lfi];
            emit_call_with_sig(j, j->vm->funcs[gfi].type_id, 0, (int32_t)gfi);
            if (!j->err && op == 0x12) { emit_branch_to(j, j->ctrl_sp - 1u, 1); cur->unreachable = 1; }
            return;
        }
        case 0x11: case 0x13: {
            uint32_t lti = j_uleb32(j), tab = j_uleb32(j);
            uint32_t ctid = j_type_id(j, lti, NW_TYPE_FUNC);
            if (j->err || tab != 0) { j->err = 1; return; }
            emit_call_with_sig(j, ctid, 2, -1);
            if (!j->err && op == 0x13) { emit_branch_to(j, j->ctrl_sp - 1u, 1); cur->unreachable = 1; }
            return;
        }
        case 0x14: case 0x15: {
            uint32_t lti = j_uleb32(j);
            uint32_t ctid = j_type_id(j, lti, NW_TYPE_FUNC);
            if (j->err) return;
            emit_call_with_sig(j, ctid, 1, -1);
            if (!j->err && op == 0x15) { emit_branch_to(j, j->ctrl_sp - 1u, 1); cur->unreachable = 1; }
            return;
        }
        case 0x1A: (void)pop_vs(j); return;
        case 0x1B: case 0x1C: {
            if (op == 0x1C) {
                uint32_t n = j_uleb32(j);
                if (j->err || n > j->end - j->pos || n > 64u) { j->err = 1; return; }
                for (uint32_t i = 0; i < n && !j->err; i++) (void)j_valtype(j);
                if (j->err) return;
            }
            flush_x0(j);
            VSlot cond = pop_scalar(j), v2 = pop_vs(j), v1 = pop_vs(j);
            if (j->err || (v1.kind == NW_VAL_REF) != (v2.kind == NW_VAL_REF)) { j->err = 1; return; }
            load_vslot(j, &cond, A64_X11); load_vslot(j, &v1, A64_X9); load_vslot(j, &v2, A64_X10);
            int sf = (v1.kind == NW_VAL_I64 || v1.kind == NW_VAL_F64) ? 1 : 0;
            a64_cmp_rr(&j->cb, 0, A64_X11, A64_ZR);
            a64_csel(&j->cb, sf, A64_X0, A64_X9, A64_X10, A64_NE);
            push_reg(j, v1.kind, A64_X0); return;
        }
        case 0x20: {
            uint32_t li = j_uleb32(j);
            if (j->err || li >= j->local_count) { j->err = 1; return; }
            push_vs(j, (VSlot){ j->locals[li].kind, VLOC_LOCAL, (uint16_t)li, 0 });
            return;
        }
        case 0x21: case 0x22: {
            uint32_t li = j_uleb32(j);
            if (j->err || li >= j->local_count) { j->err = 1; return; }
            LocalMap lm = j->locals[li];
            VSlot v = (op == 0x21) ? pop_typed(j, lm.kind == NW_VAL_REF) : peek_vs(j);
            if (j->err || (op == 0x22 && (lm.kind == NW_VAL_REF) != (v.kind == NW_VAL_REF))) { j->err = 1; return; }
            if (op == 0x21 && v.loc == VLOC_X0) {
                int need_fl = 0;
                for (uint32_t i = 0; i < j->sp; i++) if (j->vs[i].loc == VLOC_LOCAL && j->vs[i].slot == li) need_fl = 1;
                if (need_fl) {
                    a64_mov_rr(&j->cb, 1, A64_X9, A64_X0);
                    flush_local_refs(j, li);
                    if (lm.kind == NW_VAL_REF) a64_str(&j->cb, 0, A64_X9, A64_GC_BASE, (int32_t)(lm.slot * 4u));
                    else a64_str(&j->cb, (lm.kind == NW_VAL_I64 || lm.kind == NW_VAL_F64), A64_X9, A64_FP, scalar_off(lm.slot));
                } else {
                    if (lm.kind == NW_VAL_REF) a64_str(&j->cb, 0, A64_X0, A64_GC_BASE, (int32_t)(lm.slot * 4u));
                    else a64_str(&j->cb, (lm.kind == NW_VAL_I64 || lm.kind == NW_VAL_F64), A64_X0, A64_FP, scalar_off(lm.slot));
                }
                return;
            }
            flush_x0(j);
            flush_local_refs(j, li);
            VSlot src_v = (op == 0x22) ? j->vs[j->sp - 1u] : v;
            load_vslot(j, &src_v, A64_X9);
            if (lm.kind == NW_VAL_REF) a64_str(&j->cb, 0, A64_X9, A64_GC_BASE, (int32_t)(lm.slot * 4u));
            else a64_str(&j->cb, (lm.kind == NW_VAL_I64 || lm.kind == NW_VAL_F64), A64_X9, A64_FP, scalar_off(lm.slot));
            return;
        }
        case 0x23: {
            uint32_t gi = j_uleb32(j);
            if (j->err || gi >= j->mod->global_count) { j->err = 1; return; }
            uint32_t ggid = j->mod->global_map[gi];
            NwGlobalMeta gm = j->vm->global_metas[ggid];
            int sf = (gm.kind == NW_VAL_I64 || gm.kind == NW_VAL_F64) ? 1 : 0;
            flush_x0(j);
            a64_ldr(&j->cb, 1, A64_X9, A64_VM, (int32_t)offsetof(NwVM, globals));
            a64_ldr(&j->cb, sf, A64_X0, A64_X9, (int32_t)(ggid * 8u));
            if (gm.flags & 2u) {
                size_t ready = a64_cbnz(&j->cb, 0, A64_X0);
                emit_sync_gc_sp(j);
                a64_mov_imm32(&j->cb, A64_X1, ggid);
                emit_call_stub(j, NW_STUB_LAZY_GLOBAL);
                a64_patch_b19(&j->cb, ready, j->cb.len);
            }
            push_reg(j, gm.kind, A64_X0);
            return;
        }
        case 0x24: {
            uint32_t gi = j_uleb32(j);
            if (j->err || gi >= j->mod->global_count) { j->err = 1; return; }
            uint32_t ggid = j->mod->global_map[gi];
            NwGlobalMeta gm = j->vm->global_metas[ggid];
            int sf = (gm.kind == NW_VAL_I64 || gm.kind == NW_VAL_F64) ? 1 : 0;
            VSlot v = pop_typed(j, gm.kind == NW_VAL_REF);
            if (j->err) return;
            flush_x0(j);
            load_vslot(j, &v, A64_X9);
            a64_ldr(&j->cb, 1, A64_X10, A64_VM, (int32_t)offsetof(NwVM, globals));
            a64_str(&j->cb, sf, A64_X9, A64_X10, (int32_t)(ggid * 8u));
            return;
        }
        case 0x25: {
            uint32_t tidx = j_uleb32(j);
            if (j->err || tidx != 0) { j->err = 1; return; }
            VSlot idx = pop_scalar(j);
            if (j->err) return;
            flush_x0(j);
            load_vslot(j, &idx, A64_X9);
            a64_mov_rr(&j->cb, 0, A64_X9, A64_X9);
            a64_ldr(&j->cb, 0, A64_X10, A64_VM, (int32_t)offsetof(NwVM, table_size));
            a64_cmp_rr(&j->cb, 0, A64_X9, A64_X10);
            emit_bcond_stub(j, A64_HS, NW_STUB_TRAP_OOB_ARR);
            a64_ldr(&j->cb, 1, A64_X10, A64_VM, (int32_t)offsetof(NwVM, table_funcs));
            a64_ldr_idx(&j->cb, 0, A64_X0, A64_X10, A64_X9, 1);
            push_reg(j, NW_VAL_REF, A64_X0); return;
        }
        case 0x26: {
            uint32_t tidx = j_uleb32(j);
            if (j->err || tidx != 0) { j->err = 1; return; }
            VSlot val = pop_ref(j), idx = pop_scalar(j);
            if (j->err) return;
            flush_x0(j);
            load_pair(j, &idx, A64_X1, &val, A64_X2);
            a64_mov_rr(&j->cb, 1, A64_X0, A64_VM);
            emit_call_stub(j, NW_STUB_TABLE_SET); return;
        }
        case 0x3F: {
            if (j->pos >= j->end || j->code[j->pos++] != 0) { j->err = 1; return; }
            flush_x0(j);
            a64_ldr(&j->cb, 1, A64_X9, A64_VM, (int32_t)offsetof(NwVM, mem_size));
            a64_lsr_imm(&j->cb, 1, A64_X0, A64_X9, 16);
            push_reg(j, NW_VAL_I32, A64_X0); return;
        }
        case 0x40: {
            if (j->pos >= j->end || j->code[j->pos++] != 0) { j->err = 1; return; }
            VSlot d = pop_scalar(j);
            if (j->err) return;
            flush_x0(j);
            load_vslot(j, &d, A64_X1); a64_mov_rr(&j->cb, 1, A64_X0, A64_VM);
            a64_call_abs(&j->cb, (void *)nw_mem_grow);
            push_reg(j, NW_VAL_I32, A64_X0); return;
        }
        case 0x41: push_vs(j, (VSlot){ NW_VAL_I32, VLOC_IMM, 0, (uint32_t)j_sleb32(j) }); return;
        case 0x42: push_vs(j, (VSlot){ NW_VAL_I64, VLOC_IMM, 0, (uint64_t)j_sleb64(j) }); return;
        case 0x43: { uint32_t v = 0; if (j->pos + 4 > j->end) { j->err = 1; return; } memcpy(&v, j->code + j->pos, 4); j->pos += 4; push_vs(j, (VSlot){ NW_VAL_F32, VLOC_IMM, 0, v }); return; }
        case 0x44: { uint64_t v = 0; if (j->pos + 8 > j->end) { j->err = 1; return; } memcpy(&v, j->code + j->pos, 8); j->pos += 8; push_vs(j, (VSlot){ NW_VAL_F64, VLOC_IMM, 0, v }); return; }
        case 0xD0: (void)j_sleb32(j); push_vs(j, (VSlot){ NW_VAL_REF, VLOC_IMM, 0, NW_REF_NULL }); return;
        case 0xD1: { VSlot r = pop_ref(j); if (j->err) return; flush_x0(j); load_vslot(j, &r, A64_X9); a64_cmp_rr(&j->cb, 0, A64_X9, A64_ZR); a64_cset(&j->cb, A64_X0, A64_EQ); push_reg(j, NW_VAL_I32, A64_X0); return; }
        case 0xD2: { uint32_t lfi = j_uleb32(j); if (j->err || lfi >= j->mod->func_count) { j->err = 1; return; } push_vs(j, (VSlot){ NW_VAL_REF, VLOC_IMM, 0, NW_MAKE_FUNC(j->mod->func_map[lfi]) }); return; }
        case 0xD3: { VSlot b = pop_ref(j), a = pop_ref(j); if (j->err) return; flush_x0(j); load_pair(j, &a, A64_X9, &b, A64_X10); a64_cmp_rr(&j->cb, 0, A64_X9, A64_X10); a64_cset(&j->cb, A64_X0, A64_EQ); push_reg(j, NW_VAL_I32, A64_X0); return; }
        case 0xD4: { VSlot r = pop_ref(j); if (j->err) return; flush_x0(j); load_vslot(j, &r, A64_X0); emit_cbz_stub(j, 0, A64_X0, NW_STUB_TRAP_NULL_REF); push_reg(j, NW_VAL_REF, A64_X0); return; }
        case 0xD5: {
            uint32_t lbl = j_uleb32(j);
            VSlot r = pop_ref(j);
            if (j->err) return;
            flush_x0(j);
            load_vslot(j, &r, A64_X14);
            a64_cmp_rr(&j->cb, 0, A64_X14, A64_ZR);
            size_t nn = a64_bcond_long(&j->cb, A64_NE);
            emit_branch_to(j, lbl, 0);
            a64_patch_b(&j->cb, nn, j->cb.len);
            push_reg(j, NW_VAL_REF, A64_X14); return;
        }
        case 0xD6: {
            uint32_t lbl = j_uleb32(j);
            flush_x0(j);
            VSlot r = peek_vs(j);
            if (j->err || r.kind != NW_VAL_REF) { j->err = 1; return; }
            load_vslot(j, &r, A64_X9);
            a64_cmp_rr(&j->cb, 0, A64_X9, A64_ZR);
            size_t iz = a64_bcond_long(&j->cb, A64_EQ);
            emit_branch_to(j, lbl, 0);
            a64_patch_b(&j->cb, iz, j->cb.len);
            (void)pop_vs(j); return;
        }
        case 0xFB: emit_gc_op(j); return;
        case 0xFC: emit_misc_op(j); return;
        default:
            if (op >= 0x28 && op <= 0x3E) { emit_mem_op(j, op); return; }
            if (op >= 0x45 && op <= 0xC4) { emit_numeric_op(j, op); return; }
            j->err = 1; return;
    }
}

static void *nw_jit_compile_func_inner(NwVM *vm, uint32_t func_id) {
    if (func_id >= vm->func_count) {
        vm->trap_code = NW_TRAP_COMPILE_ERR;
        nw_set_error(vm, "ARM64 JIT invalid func_id %u", func_id);
        return NULL;
    }
    if (vm->func_offs[func_id]) return (void *)(vm->jit_base + vm->func_offs[func_id]);

    const NwFuncMeta *fm = &vm->funcs[func_id];
    const NwModule *mod = &vm->modules[fm->mod_id];
    const NwCanonType *ft = &vm->types[fm->type_id];

    Jit j;
    memset(&j, 0, sizeof(j));
    j.vm = vm; j.mod = mod; j.func_id = func_id; j.fn_type = ft;
    j.code = mod->wasm + fm->code_off; j.pos = 0; j.end = fm->code_len;
    j.x0_idx = -1;

    uint32_t n_groups = j_uleb32(&j), n_params = ft->count;
    const uint8_t *pkinds = &vm->sig_bytes[ft->data_off];
    uint32_t lcap = n_params + 32;
    j.locals = (LocalMap *)malloc(lcap * sizeof(LocalMap));
    if (!j.locals) {
        vm->trap_code = NW_TRAP_OOM;
        nw_set_error(vm, "ARM64 JIT OOM allocating locals");
        return NULL;
    }

    uint32_t s_cnt = 0, g_cnt = 0;
    for (uint32_t i = 0; i < n_params; i++) {
        uint8_t k = pkinds[i];
        j.locals[i] = (LocalMap){ k, (uint16_t)(k == NW_VAL_REF ? g_cnt++ : s_cnt++) };
    }
    uint32_t n_scalar_params = s_cnt;
    j.n_ref_params = g_cnt; j.local_count = n_params;

    if (j.err || n_groups > j.end - j.pos) {
        free(j.locals);
        vm->trap_code = NW_TRAP_COMPILE_ERR;
        nw_set_error(vm, "ARM64 JIT invalid local group count func %u", func_id);
        return NULL;
    }
    for (uint32_t g = 0; g < n_groups; g++) {
        uint32_t cnt = j_uleb32(&j); uint8_t k = j_valtype(&j);
        if (j.err || cnt > 8192u - j.local_count) { j.err = 1; break; }
        if (j.local_count + cnt > lcap) {
            while (lcap < j.local_count + cnt) lcap *= 2;
            LocalMap *nl = (LocalMap *)realloc(j.locals, lcap * sizeof(LocalMap));
            if (!nl) { j.err = 1; break; }
            j.locals = nl;
        }
        for (uint32_t i = 0; i < cnt; i++) {
            j.locals[j.local_count++] = (LocalMap){ k, (uint16_t)(k == NW_VAL_REF ? g_cnt++ : s_cnt++) };
        }
    }
    j.n_scalar_locals = s_cnt; j.n_ref_locals = g_cnt;
    j.g_slots = g_cnt; j.max_g_slots = g_cnt;
    ensure_g_live(&j, g_cnt + 32);
    for (uint32_t i = 0; i < g_cnt; i++) j.g_live[i] = 1;

    /* Function Prologue */
    a64_stp_pre(&j.cb, A64_FP, A64_LR, A64_SP, -16);
    a64_mov_sp(&j.cb, A64_FP, A64_SP);
    /* Reserve 3 fixed insns for arbitrary 32-bit frame_bytes: movz + movk + sub sp, sp, x17, uxtx */
    size_t frame_sz_idx = j.cb.len;
    a64_movz(&j.cb, 0, A64_X17, 0, 0);
    a64_movk(&j.cb, 0, A64_X17, 0, 1);
    a64_sub_ext(&j.cb, 1, A64_SP, A64_SP, A64_X17);

    a64_str(&j.cb, 1, A64_GC_BASE, A64_FP, -16);
    a64_add_signed(&j.cb, A64_GC_BASE, A64_GC_SP, -(int32_t)(j.n_ref_params * 4u));
    a64_str(&j.cb, 1, A64_GC_BASE, A64_FP, -8);

    size_t gc_sz_idx = j.cb.len;
    a64_movz(&j.cb, 0, A64_X11, 0, 0);
    a64_movk(&j.cb, 0, A64_X11, 0, 1);
    emit_call_stub(&j, NW_STUB_PROLOGUE);

    if (j.pos < j.end && memchr(j.code + j.pos, 0x1F, j.end - j.pos) != NULL) {
        a64_ldr(&j.cb, 0, A64_X9, A64_VM, (int32_t)offsetof(NwVM, exn_sp));
        a64_str(&j.cb, 0, A64_X9, A64_FP, -24);
    }

    uint32_t extra_refs = j.n_ref_locals - j.n_ref_params;
    if (extra_refs > 0) {
        if (extra_refs <= 8) {
            for (uint32_t i = j.n_ref_params; i < j.n_ref_locals; i++) {
                a64_str(&j.cb, 0, A64_ZR, A64_GC_BASE, (int32_t)(i * 4u));
            }
        } else {
            a64_add_signed(&j.cb, A64_X9, A64_GC_BASE, (int32_t)(j.n_ref_params * 4u));
            a64_mov_imm32(&j.cb, A64_X10, extra_refs);
            size_t zl = j.cb.len;
            a64_str(&j.cb, 0, A64_ZR, A64_X9, 0);
            a64_add_imm(&j.cb, 1, A64_X9, A64_X9, 4);
            a64_subs_imm(&j.cb, 0, A64_X10, A64_X10, 1);
            size_t zb = a64_bcond(&j.cb, A64_NE);
            a64_patch_b19(&j.cb, zb, zl);
        }
    }

    for (uint32_t i = 0; i < n_scalar_params; i++) {
        if (i < 8) {
            a64_str(&j.cb, 1, (int)i, A64_FP, scalar_off(i));
        } else {
            a64_ldr(&j.cb, 1, A64_X9, A64_FP, (int32_t)(16u + (i - 8u) * 8u));
            a64_str(&j.cb, 1, A64_X9, A64_FP, scalar_off(i));
        }
    }
    uint32_t extra_sc = j.n_scalar_locals - n_scalar_params;
    if (extra_sc > 0) {
        if (extra_sc <= 8) {
            for (uint32_t i = n_scalar_params; i < j.n_scalar_locals; i++) {
                a64_str(&j.cb, 1, A64_ZR, A64_FP, scalar_off(i));
            }
        } else {
            a64_add_signed(&j.cb, A64_X9, A64_FP, scalar_off(n_scalar_params));
            a64_mov_imm32(&j.cb, A64_X10, extra_sc);
            size_t sl = j.cb.len;
            a64_str(&j.cb, 1, A64_ZR, A64_X9, 0);
            a64_sub_imm(&j.cb, 1, A64_X9, A64_X9, 8);
            a64_subs_imm(&j.cb, 0, A64_X10, A64_X10, 1);
            size_t sb = a64_bcond(&j.cb, A64_NE);
            a64_patch_b19(&j.cb, sb, sl);
        }
    }

    push_ctrl(&j, (CtrlBlock){ CTRL_FUNC, (uint8_t)ft->size_bytes, 0, 0, 0, j.n_ref_locals, 0, 0, 0, NULL, 0, 0 });
    while (!j.err && j.ctrl_sp > 0 && j.pos < j.end) compile_one_op(&j, j.code[j.pos++]);

    if (j.err || j.ctrl_sp != 0 || j.pos != j.end || j.cb.oom) {
        for (uint32_t i = 0; i < j.ctrl_sp; i++) free(j.ctrl[i].br_patches);
        free(j.locals); free(j.vs); free(j.g_live); free(j.ctrl); free(j.pads); free(j.relocs); free(j.cb.buf);
        vm->trap_code = j.cb.oom ? NW_TRAP_OOM : NW_TRAP_COMPILE_ERR;
        nw_set_error(vm, "ARM64 JIT compile err func %u (mod %u, off %zu/%zu)", func_id, fm->mod_id, j.pos, j.end);
        return NULL;
    }

    /* Epilogue */
    a64_mov_rr(&j.cb, 1, A64_GC_SP, A64_GC_BASE);
    a64_ldr(&j.cb, 1, A64_GC_BASE, A64_FP, -16);
    a64_mov_sp(&j.cb, A64_SP, A64_FP);
    a64_ldp_post(&j.cb, A64_FP, A64_LR, A64_SP, 16);
    a64_ret(&j.cb);

    /* Catch landing pads */
    for (uint32_t i = 0; i < j.pad_count; i++) {
        PendingPad *pd = &j.pads[i];
        pd->pad_idx = j.cb.len;
        if (pd->kind == 1 || pd->kind == 3) {
            int32_t off = (pd->kind == 1) ? (int32_t)offsetof(NwVM, caught_val1) : (int32_t)offsetof(NwVM, caught_val0);
            a64_ldr(&j.cb, 0, A64_X0, A64_VM, off);
            if (pd->target_ctrl_idx != 0) a64_str(&j.cb, 0, A64_X0, A64_GC_BASE, (int32_t)(pd->target_g_slot * 4u));
        }
        size_t jp = a64_b(&j.cb);
        a64_patch_b(&j.cb, jp, pd->target_idx);
    }

    uint32_t frame_bytes = (32u + (j.n_scalar_locals + j.max_sp) * 8u + 15u) & ~15u;
    uint32_t gc_bytes = (j.max_g_slots + 8u) * 4u;
    j.cb.buf[frame_sz_idx + 0] = 0x52800000u | ((frame_bytes & 0xFFFFu) << 5) | A64_X17;
    j.cb.buf[frame_sz_idx + 1] = 0x72800000u | (1u << 21) | (((frame_bytes >> 16) & 0xFFFFu) << 5) | A64_X17;
    j.cb.buf[gc_sz_idx + 0]    = 0x52800000u | ((gc_bytes & 0xFFFFu) << 5) | A64_X11;
    j.cb.buf[gc_sz_idx + 1]    = 0x72800000u | (1u << 21) | (((gc_bytes >> 16) & 0xFFFFu) << 5) | A64_X11;

    size_t code_bytes = j.cb.len * 4u;
    uint8_t *exec_ptr = (uint8_t *)jit_alloc_code(vm, code_bytes);
    if (!exec_ptr) {
        free(j.locals); free(j.vs); free(j.g_live); free(j.ctrl); free(j.pads); free(j.relocs); free(j.cb.buf);
        vm->trap_code = NW_TRAP_OOM;
        nw_set_error(vm, "ARM64 JIT arena exhausted");
        return NULL;
    }

    if (!nw_jit_write_begin(exec_ptr, code_bytes)) {
        free(j.locals); free(j.vs); free(j.g_live); free(j.ctrl); free(j.pads); free(j.relocs); free(j.cb.buf);
        vm->trap_code = NW_TRAP_OOM;
        nw_set_error(vm, "ARM64 JIT W^X write protect failed");
        return NULL;
    }
    memcpy(exec_ptr, j.cb.buf, code_bytes);
    uint32_t *insns = (uint32_t *)exec_ptr;
    for (uint32_t i = 0; i < j.reloc_count; i++) {
        size_t idx = j.relocs[i].insn_idx;
        uint8_t *src = exec_ptr + idx * 4u;
        uint8_t *dst = (uint8_t *)vm->jit->stubs[j.relocs[i].stub_id];
        int32_t rel = (int32_t)((dst - src) / 4);
        insns[idx] = (insns[idx] & 0xFC000000u) | ((uint32_t)rel & 0x03FFFFFFu);
    }
    if (!nw_jit_write_end(exec_ptr, code_bytes)) {
        free(j.locals); free(j.vs); free(j.g_live); free(j.ctrl); free(j.pads); free(j.relocs); free(j.cb.buf);
        vm->trap_code = NW_TRAP_OOM;
        nw_set_error(vm, "ARM64 JIT W^X exec protect failed");
        return NULL;
    }
    nw_jit_flush_icache(exec_ptr, code_bytes);

    for (uint32_t i = 0; i < j.pad_count; i++) {
        j.pads[i].clauses[j.pads[i].clause_idx].target_rip = exec_ptr + j.pads[i].pad_idx * 4u;
    }

    free(j.locals); free(j.vs); free(j.g_live); free(j.ctrl); free(j.pads); free(j.relocs); free(j.cb.buf);

    vm->func_offs[func_id] = (uint32_t)(exec_ptr - vm->jit_base);
    vm->jit_compiled_count++;
    return exec_ptr;
}

static void *nw_jit_compile_func(NwVM *vm, uint32_t func_id) {
    void *fn = nw_jit_compile_func_inner(vm, func_id);
    if (!fn) nw_vm_trap(vm, vm->trap_code ? vm->trap_code : NW_TRAP_COMPILE_ERR);
    return fn;
}

#endif /* NW_BACKEND_ARM64 */
