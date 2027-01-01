#include "nanowasm.h"
#include "jit_arm32_emit.h"

#if NW_BACKEND_ARM32

#include <stddef.h>
#include <stdlib.h>
#include <string.h>

/* ============================================================================
 * Cross-Platform ARMv7-A (A32 + VFPv3-D16) Lazy Baseline JIT (Android/Linux)
 *   - r4  = NwVM *vm (constant, callee-saved)
 *   - r5  = uint32_t *gc_sp (exact GC ref root top, synced at safepoints)
 *   - r6  = uint32_t *fn_gc_base (pinned per-function GC ref local/temp base)
 *   - r7  = uint8_t *gc_base (constant 2x semispace base)
 *   - r11 = FP, r13 = SP (always 8-byte aligned at calls), r14 = LR
 *   - VLOC_R0: 1-slot Top-of-Stack accumulator cache (r0 for 32-bit, r0:r1 for 64-bit)
 *   - Baseline ARMv7-A + VFPv3-D16 only (no optional SDIV/UDIV or D16-D31)
 *   - Full ARM/Thumb-2 interworking via BLX/BX for Android NDK C helpers
 *   - All shared stubs in page 0 reachable by 4-byte B/BL/B<cond> rel24 (±32 MiB!)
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
    void       (*unwind_stub)(void *rip, uint32_t rbp, uint32_t rsp, uint32_t *gc_sp, NwVM *vm);
};

static void *nw_jit_compile_func(NwVM *vm, uint32_t func_id);
static void *nw_jit_compile_func_inner(NwVM *vm, uint32_t func_id);

static int a32_grow(A32Buf *c, size_t need) {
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

static void *copy_stub(NwVM *vm, A32Buf *cb) {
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

/* Call dispatch: r12 = func_id; preserves r0..r3, r4..r7, fp, lr; tail-jumps to compiled fn */
static void *emit_call_dispatch_stub(NwVM *vm) {
    A32Buf cb = {0};
    a32_ldr(&cb, A32_R8, A32_VM, (int32_t)offsetof(NwVM, func_offs));
    a32_ldr_idx(&cb, A32_R8, A32_R8, A32_IP, 2); /* r8 = func_offs[func_id] */
    a32_cmp_imm8(&cb, A32_R8, 0);
    size_t slow = a32_bcond(&cb, A32_EQ);
    a32_ldr(&cb, A32_R9, A32_VM, (int32_t)offsetof(NwVM, jit_base));
    a32_add_rr(&cb, A32_R8, A32_R9, A32_R8);
    a32_bx(&cb, A32_R8);

    /* Slow path: compile func_id in r12 while preserving r0..r3, fp, lr (6 regs = 24 bytes) */
    a32_patch_b(&cb, slow, cb.len);
    a32_push(&cb, (1u << A32_R0) | (1u << A32_R1) | (1u << A32_R2) | (1u << A32_R3) | (1u << A32_FP) | (1u << A32_LR));
    a32_mov_rr(&cb, A32_R0, A32_VM);
    a32_mov_rr(&cb, A32_R1, A32_IP);
    a32_call_abs(&cb, (void *)nw_jit_compile_func);
    a32_mov_rr(&cb, A32_R8, A32_R0);
    a32_pop(&cb, (1u << A32_R0) | (1u << A32_R1) | (1u << A32_R2) | (1u << A32_R3) | (1u << A32_FP) | (1u << A32_LR));
    a32_bx(&cb, A32_R8);
    return copy_stub(vm, &cb);
}

static void *emit_interrupt_stub(NwVM *vm) {
    A32Buf cb = {0};
    a32_push(&cb, (1u << A32_FP) | (1u << A32_LR));
    a32_mov_rr(&cb, A32_R0, A32_VM);
    a32_call_abs(&cb, (void *)nw_vm_check_interrupt);
    a32_pop(&cb, (1u << A32_FP) | (1u << A32_LR));
    a32_ret(&cb);
    return copy_stub(vm, &cb);
}

/* Struct alloc: r1 = size_bytes, r2 = ctid, r3 = zero_fields, r5 = gc_sp -> r0 = ref */
static void *emit_struct_alloc_stub(NwVM *vm) {
    A32Buf cb = {0};
    a32_ldr(&cb, A32_R0, A32_VM, (int32_t)offsetof(NwVM, gc_bump));
    a32_adds_rr(&cb, A32_IP, A32_R0, A32_R1);
    size_t slow_ovf = a32_bcond(&cb, A32_CS);
    a32_ldr(&cb, A32_R8, A32_VM, (int32_t)offsetof(NwVM, gc_limit));
    a32_cmp_rr(&cb, A32_IP, A32_R8);
    size_t slow_lim = a32_bcond(&cb, A32_HI);

    a32_str(&cb, A32_IP, A32_VM, (int32_t)offsetof(NwVM, gc_bump));
    a32_add_rr(&cb, A32_R8, A32_HEAP, A32_R0);
    a32_str(&cb, A32_R2, A32_R8, 0);
    a32_mov_imm8_cc(&cb, A32_AL, A32_R9, 0);
    a32_str(&cb, A32_R9, A32_R8, 4);

    a32_cmp_imm8(&cb, A32_R3, 0);
    a32_bx_cc(&cb, A32_EQ, A32_LR);

    a32_add_imm8(&cb, A32_R8, A32_R8, 8);
    a32_add_rr(&cb, A32_IP, A32_HEAP, A32_IP);
    size_t zloop = cb.len;
    a32_cmp_rr(&cb, A32_R8, A32_IP);
    size_t zdone = a32_bcond(&cb, A32_HS);
    a32_str_post4(&cb, A32_R9, A32_R8);
    a32_str_post4(&cb, A32_R9, A32_R8);
    size_t zback = a32_b(&cb);
    a32_patch_b(&cb, zback, zloop);
    a32_patch_b(&cb, zdone, cb.len);
    a32_ret(&cb);

    /* Slow path: nw_gc_alloc_slow(vm [r0], size [r1], type [r2], len=0 [r3], cur_gc_sp [sp+0]) */
    a32_patch_b(&cb, slow_ovf, cb.len);
    a32_patch_b(&cb, slow_lim, cb.len);
    a32_push(&cb, (1u << A32_FP) | (1u << A32_LR));
    a32_sub_imm8(&cb, A32_SP, A32_SP, 8);
    a32_str(&cb, A32_GC_SP, A32_SP, 0);
    a32_mov_rr(&cb, A32_R0, A32_VM);
    a32_mov_imm8_cc(&cb, A32_AL, A32_R3, 0);
    a32_call_abs(&cb, (void *)nw_gc_alloc_slow);
    a32_add_imm8(&cb, A32_SP, A32_SP, 8);
    a32_pop(&cb, (1u << A32_FP) | (1u << A32_LR));
    a32_ret(&cb);
    return copy_stub(vm, &cb);
}

/* Lazy global: r1 = global_id, r5 = gc_sp -> r0 = ref */
static void *emit_lazy_global_stub(NwVM *vm) {
    A32Buf cb = {0};
    a32_push(&cb, (1u << A32_FP) | (1u << A32_LR));
    a32_mov_rr(&cb, A32_R0, A32_VM);
    a32_mov_rr(&cb, A32_R2, A32_GC_SP);
    a32_call_abs(&cb, (void *)nw_eval_lazy_global);
    a32_pop(&cb, (1u << A32_FP) | (1u << A32_LR));
    a32_ret(&cb);
    return copy_stub(vm, &cb);
}

static void *emit_trap_stub(NwVM *vm, uint32_t trap_code) {
    A32Buf cb = {0};
    a32_mov_rr(&cb, A32_R0, A32_VM);
    a32_mov_imm32(&cb, A32_R1, trap_code);
    a32_call_abs(&cb, (void *)nw_vm_trap);
    return copy_stub(vm, &cb);
}

static void *emit_c_stub(NwVM *vm, void *fn) {
    A32Buf cb = {0};
    a32_mov_imm32(&cb, A32_IP, (uint32_t)(uintptr_t)fn);
    a32_bx(&cb, A32_IP);
    return copy_stub(vm, &cb);
}

/* Prologue guard: r10 = gc_bytes; preserves r0..r3, r4..r7, fp */
static void *emit_prologue_stub(NwVM *vm) {
    A32Buf cb = {0};
    a32_ldr(&cb, A32_IP, A32_VM, (int32_t)offsetof(NwVM, stack_limit));
    a32_cmp_rr(&cb, A32_SP, A32_IP);
    size_t ovf1 = a32_bcond(&cb, A32_LO);

    a32_add_rr(&cb, A32_IP, A32_GC_BASE, A32_R10);
    a32_ldr(&cb, A32_R9, A32_VM, (int32_t)offsetof(NwVM, gc_stack_limit));
    a32_cmp_rr(&cb, A32_IP, A32_R9);
    size_t ovf2 = a32_bcond(&cb, A32_HI);

    a32_ldr(&cb, A32_IP, A32_VM, (int32_t)offsetof(NwVM, interrupt_ctr));
    a32_subs_imm8(&cb, A32_IP, A32_IP, 1);
    a32_str(&cb, A32_IP, A32_VM, (int32_t)offsetof(NwVM, interrupt_ctr));
    size_t intr = a32_bcond(&cb, A32_LE);
    a32_ret(&cb);

    a32_patch_b(&cb, ovf1, cb.len);
    a32_patch_b(&cb, ovf2, cb.len);
    a32_mov_rr(&cb, A32_R0, A32_VM);
    a32_mov_imm32(&cb, A32_R1, NW_TRAP_STACK_OVERFLOW);
    a32_call_abs(&cb, (void *)nw_vm_trap);

    a32_patch_b(&cb, intr, cb.len);
    a32_push(&cb, (1u << A32_R0) | (1u << A32_R1) | (1u << A32_R2) | (1u << A32_R3) | (1u << A32_FP) | (1u << A32_LR));
    a32_mov_rr(&cb, A32_R0, A32_VM);
    a32_call_abs(&cb, (void *)nw_vm_check_interrupt);
    a32_pop(&cb, (1u << A32_R0) | (1u << A32_R1) | (1u << A32_R2) | (1u << A32_R3) | (1u << A32_FP) | (1u << A32_LR));
    a32_ret(&cb);
    return copy_stub(vm, &cb);
}

/* Fast ref.test: r1 = ref, r2 = target_ht, r3 = nullable -> r0 = 0/1; preserves r8..r10 */
static void *emit_ref_test_stub(NwVM *vm) {
    A32Buf cb = {0};
    a32_cmp_imm8(&cb, A32_R1, 0);
    size_t is_null = a32_bcond(&cb, A32_EQ);
    a32_tst_imm8(&cb, A32_R1, 7);
    size_t slow1 = a32_bcond(&cb, A32_NE);
    a32_ldr_idx(&cb, A32_IP, A32_HEAP, A32_R1, 0);
    a32_cmp_rr(&cb, A32_IP, A32_R2);
    size_t slow2 = a32_bcond(&cb, A32_NE);
    a32_mov_imm8_cc(&cb, A32_AL, A32_R0, 1);
    a32_ret(&cb);

    a32_patch_b(&cb, is_null, cb.len);
    a32_mov_rr(&cb, A32_R0, A32_R3);
    a32_ret(&cb);

    a32_patch_b(&cb, slow1, cb.len);
    a32_patch_b(&cb, slow2, cb.len);
    a32_mov_rr(&cb, A32_R0, A32_VM);
    a32_mov_imm32(&cb, A32_IP, (uint32_t)(uintptr_t)nw_ref_test_heap);
    a32_bx(&cb, A32_IP);
    return copy_stub(vm, &cb);
}

/* Fast ref.cast: r1 = ref, r2 = target_ht, r3 = nullable -> r0 = ref (or traps BAD_CAST); preserves r8..r10 */
static void *emit_ref_cast_stub(NwVM *vm) {
    A32Buf cb = {0};
    a32_cmp_imm8(&cb, A32_R1, 0);
    size_t is_null = a32_bcond(&cb, A32_EQ);
    a32_tst_imm8(&cb, A32_R1, 7);
    size_t slow1 = a32_bcond(&cb, A32_NE);
    a32_ldr_idx(&cb, A32_IP, A32_HEAP, A32_R1, 0);
    a32_cmp_rr(&cb, A32_IP, A32_R2);
    size_t slow2 = a32_bcond(&cb, A32_NE);
    a32_mov_rr(&cb, A32_R0, A32_R1);
    a32_ret(&cb);

    a32_patch_b(&cb, is_null, cb.len);
    a32_cmp_imm8(&cb, A32_R3, 0);
    size_t bad1 = a32_bcond(&cb, A32_EQ);
    a32_mov_imm8_cc(&cb, A32_AL, A32_R0, 0);
    a32_ret(&cb);

    a32_patch_b(&cb, slow1, cb.len);
    a32_patch_b(&cb, slow2, cb.len);
    a32_push(&cb, (1u << A32_R1) | (1u << A32_LR)); /* 8 bytes, 8-byte aligned */
    a32_mov_rr(&cb, A32_R0, A32_VM);
    a32_call_abs(&cb, (void *)nw_ref_test_heap);
    a32_cmp_imm8(&cb, A32_R0, 0);
    size_t bad2 = a32_bcond(&cb, A32_EQ);
    a32_pop(&cb, (1u << A32_R0) | (1u << A32_LR)); /* restores original ref directly into r0 */
    a32_ret(&cb);

    a32_patch_b(&cb, bad1, cb.len);
    a32_patch_b(&cb, bad2, cb.len);
    a32_mov_rr(&cb, A32_R0, A32_VM);
    a32_mov_imm32(&cb, A32_R1, NW_TRAP_BAD_CAST);
    a32_call_abs(&cb, (void *)nw_vm_trap);
    return copy_stub(vm, &cb);
}

/* Cold subtype check: r12 = ref, r10 = expected_ctid, r4 = vm; preserves r0..r3, r8, r9, fp, lr! */
static void *emit_check_obj_type_stub(NwVM *vm) {
    A32Buf cb = {0};
    /* 8 registers = 32 bytes (8-byte aligned) */
    a32_push(&cb, (1u << A32_R0) | (1u << A32_R1) | (1u << A32_R2) | (1u << A32_R3) |
                  (1u << A32_R8) | (1u << A32_R9) | (1u << A32_FP) | (1u << A32_LR));
    a32_mov_rr(&cb, A32_R0, A32_VM);
    a32_mov_rr(&cb, A32_R1, A32_IP);
    a32_mov_rr(&cb, A32_R2, A32_R10);
    a32_call_abs(&cb, (void *)nw_hlp_check_obj_type);
    a32_pop(&cb, (1u << A32_R0) | (1u << A32_R1) | (1u << A32_R2) | (1u << A32_R3) |
                 (1u << A32_R8) | (1u << A32_R9) | (1u << A32_FP) | (1u << A32_LR));
    a32_ret(&cb);
    return copy_stub(vm, &cb);
}

static void *emit_unwind_stub(NwVM *vm) {
    /* void unwind_stub(void *rip [r0], uint32_t rbp [r1], uint32_t rsp [r2], uint32_t *gc_sp [r3], NwVM *vm [sp+0]) */
    A32Buf cb = {0};
    a32_ldr(&cb, A32_VM, A32_SP, 0);
    a32_ldr(&cb, A32_HEAP, A32_VM, (int32_t)offsetof(NwVM, gc_base));
    a32_mov_rr(&cb, A32_GC_SP, A32_R3);
    a32_mov_rr(&cb, A32_FP, A32_R1);
    a32_mov_rr(&cb, A32_SP, A32_R2);
    a32_ldr(&cb, A32_GC_BASE, A32_FP, -4);
    a32_bx(&cb, A32_R0);
    return copy_stub(vm, &cb);
}

static void *emit_enter_stub(NwVM *vm) {
    /* int enter_stub(NwVM *vm [r0], void *fn [r1], const uint64_t *args [r2], size_t arg_count [r3], uint64_t *res_out [sp+0]) */
    A32Buf cb = {0};
    a32_ldr(&cb, A32_IP, A32_SP, 0); /* r12 = res_out */
    /* Save callee-saved regs + res_out in 8-byte-aligned chunks:
     *   push {r4-r10, r12} : 32 bytes
     *   vpush {d8-d15}     : 64 bytes
     *   push {fp, lr}      :  8 bytes
     *   fp = sp -> [fp+0]=fp, [fp+4]=lr, [fp+8..71]=d8-d15, [fp+72..99]=r4-r10, [fp+100]=res_out
     *   sub sp, sp, #8     : [fp-4]=fn_gc_base slot for unwind_stub
     */
    a32_push(&cb, (1u << A32_R4) | (1u << A32_R5) | (1u << A32_R6) | (1u << A32_R7) |
                  (1u << A32_R8) | (1u << A32_R9) | (1u << A32_R10) | (1u << A32_IP));
    a32_vpush_d8_d15(&cb);
    a32_push(&cb, (1u << A32_FP) | (1u << A32_LR));
    a32_mov_rr(&cb, A32_FP, A32_SP);
    a32_sub_imm8(&cb, A32_SP, A32_SP, 8);

    a32_mov_rr(&cb, A32_VM, A32_R0);
    a32_mov_rr(&cb, A32_R8, A32_R1);  /* fn */
    a32_mov_rr(&cb, A32_R9, A32_R2);  /* args */
    a32_mov_rr(&cb, A32_R10, A32_R3); /* arg_count */

    a32_ldr(&cb, A32_GC_SP, A32_VM, (int32_t)offsetof(NwVM, gc_stack_base));
    a32_mov_rr(&cb, A32_GC_BASE, A32_GC_SP);
    a32_str(&cb, A32_GC_BASE, A32_FP, -4);
    a32_ldr(&cb, A32_HEAP, A32_VM, (int32_t)offsetof(NwVM, gc_base));

    a32_mov_imm8_cc(&cb, A32_AL, A32_R0, 0);
    a32_str(&cb, A32_FP, A32_VM, (int32_t)offsetof(NwVM, entry_rbp));
    a32_str(&cb, A32_R0, A32_VM, (int32_t)offsetof(NwVM, entry_rbp) + 4);
    a32_str(&cb, A32_SP, A32_VM, (int32_t)offsetof(NwVM, entry_rsp));
    a32_str(&cb, A32_R0, A32_VM, (int32_t)offsetof(NwVM, entry_rsp) + 4);

    a32_mov_imm32(&cb, A32_R1, 768u * 1024u);
    a32_subs_rr(&cb, A32_R1, A32_SP, A32_R1);
    a32_mov_imm8_cc(&cb, A32_LO, A32_R1, 0);
    a32_str(&cb, A32_R1, A32_VM, (int32_t)offsetof(NwVM, stack_limit));
    a32_str(&cb, A32_R0, A32_VM, (int32_t)offsetof(NwVM, stack_limit) + 4);

    size_t rip_patch = a32_adr_fwd(&cb, A32_R1);
    a32_str(&cb, A32_R1, A32_VM, (int32_t)offsetof(NwVM, entry_unwind_rip));

    /* Handle overflow args (arg_count > 2): each 8-byte slot keeps SP 8-byte aligned */
    a32_cmp_imm8(&cb, A32_R10, 2);
    size_t no_ovf = a32_bcond(&cb, A32_LS);
    a32_sub_imm8(&cb, A32_R0, A32_R10, 2); /* r0 = ovf count */
    a32_lsl_imm(&cb, A32_R1, A32_R0, 3);   /* r1 = ovf_count * 8 */
    a32_sub_rr(&cb, A32_SP, A32_SP, A32_R1);
    a32_add_imm8(&cb, A32_R2, A32_R9, 16); /* src = args + 2 */
    a32_mov_rr(&cb, A32_R3, A32_SP);       /* dst = sp */
    size_t cpy_loop = cb.len;
    a32_ldr_post4(&cb, A32_IP, A32_R2);
    a32_str_post4(&cb, A32_IP, A32_R3);
    a32_ldr_post4(&cb, A32_IP, A32_R2);
    a32_str_post4(&cb, A32_IP, A32_R3);
    a32_subs_imm8(&cb, A32_R0, A32_R0, 1);
    size_t cpy_back = a32_bcond(&cb, A32_NE);
    a32_patch_b(&cb, cpy_back, cpy_loop);
    a32_patch_b(&cb, no_ovf, cb.len);

    /* Load up to 2 register 64-bit arg pairs: (r0, r1) and (r2, r3) */
    a32_cmp_imm8(&cb, A32_R10, 1);
    size_t args_done0 = a32_bcond(&cb, A32_LO);
    a32_ldr(&cb, A32_R0, A32_R9, 0);
    a32_ldr(&cb, A32_R1, A32_R9, 4);
    a32_cmp_imm8(&cb, A32_R10, 2);
    size_t args_done1 = a32_bcond(&cb, A32_LO);
    a32_ldr(&cb, A32_R2, A32_R9, 8);
    a32_ldr(&cb, A32_R3, A32_R9, 12);
    a32_patch_b(&cb, args_done0, cb.len);
    a32_patch_b(&cb, args_done1, cb.len);

    a32_blx(&cb, A32_R8);

    a32_ldr(&cb, A32_SP, A32_VM, (int32_t)offsetof(NwVM, entry_rsp));
    a32_ldr(&cb, A32_IP, A32_FP, 100); /* res_out */
    a32_cmp_imm8(&cb, A32_IP, 0);
    size_t skip = a32_bcond(&cb, A32_EQ);
    a32_str(&cb, A32_R0, A32_IP, 0);
    a32_str(&cb, A32_R1, A32_IP, 4);
    a32_patch_b(&cb, skip, cb.len);
    a32_mov_imm8_cc(&cb, A32_AL, A32_R0, 1);
    size_t done = a32_b(&cb);

    a32_patch_adr_fwd(&cb, rip_patch, cb.len);
    a32_mov_imm8_cc(&cb, A32_AL, A32_R0, 0);

    a32_patch_b(&cb, done, cb.len);
    a32_mov_rr(&cb, A32_SP, A32_FP);
    a32_pop(&cb, (1u << A32_FP) | (1u << A32_LR));
    a32_vpop_d8_d15(&cb);
    a32_pop(&cb, (1u << A32_R4) | (1u << A32_R5) | (1u << A32_R6) | (1u << A32_R7) |
                 (1u << A32_R8) | (1u << A32_R9) | (1u << A32_R10) | (1u << A32_IP));
    a32_ret(&cb);
    return copy_stub(vm, &cb);
}

static uint32_t emit_host_thunk(NwVM *vm, int is_custom, NwBuiltinHostFn builtin_fn, uint32_t custom_idx, uint32_t nargs) {
    if (nargs > 16) return 0;
    A32Buf cb = {0};
    a32_push(&cb, (1u << A32_FP) | (1u << A32_LR));
    a32_mov_rr(&cb, A32_FP, A32_SP);
    a32_sub_imm8(&cb, A32_SP, A32_SP, 128);

    if (nargs >= 1) {
        a32_str(&cb, A32_R0, A32_SP, 0);
        a32_str(&cb, A32_R1, A32_SP, 4);
    }
    if (nargs >= 2) {
        a32_str(&cb, A32_R2, A32_SP, 8);
        a32_str(&cb, A32_R3, A32_SP, 12);
    }
    for (uint32_t i = 2; i < nargs; i++) {
        int32_t src_off = (int32_t)(8u + (i - 2u) * 8u);
        int32_t dst_off = (int32_t)(i * 8u);
        a32_ldr64(&cb, A32_R8, A32_R9, A32_FP, src_off);
        a32_str64(&cb, A32_R8, A32_R9, A32_SP, dst_off);
    }

    if (!is_custom) {
        a32_mov_rr(&cb, A32_R0, A32_VM);
        a32_mov_rr(&cb, A32_R1, A32_SP);
        a32_call_abs(&cb, (void *)builtin_fn);
        a32_mov_imm8_cc(&cb, A32_AL, A32_R1, 0);
    } else {
        a32_mov_rr(&cb, A32_R0, A32_VM);
        a32_mov_imm32(&cb, A32_R1, custom_idx);
        a32_mov_rr(&cb, A32_R2, A32_SP);
        a32_call_abs(&cb, (void *)nw_host_invoke_custom);
    }

    a32_mov_rr(&cb, A32_SP, A32_FP);
    a32_pop(&cb, (1u << A32_FP) | (1u << A32_LR));
    a32_ret(&cb);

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

    a->unwind_stub = (void (*)(void *, uint32_t, uint32_t, uint32_t *, NwVM *))emit_unwind_stub(vm);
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
    vm->jit->unwind_stub(rip, (uint32_t)rbp, (uint32_t)rsp, gc_sp, vm);
    __builtin_unreachable();
}

int nw_exec_enter(NwVM *vm, uint32_t func_id, const uint64_t *args, size_t arg_count, uint64_t *res_out) {
    uint32_t foff = vm->func_offs[func_id];
    void *fn = foff ? (void *)(vm->jit_base + foff) : nw_jit_compile_func_inner(vm, func_id);
    if (!fn) return 0;
    return vm->jit->enter_stub(vm, fn, args, arg_count, res_out);
}

/* ============================================================================
 * Single-Pass Validating Lazy ARMv7-A Baseline Compiler
 * ============================================================================ */

enum {
    VLOC_IMM   = 0,
    VLOC_LOCAL = 1,
    VLOC_FRAME = 2,
    VLOC_GC    = 3,
    VLOC_R0    = 4,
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
    A32Buf             cb;

    LocalMap          *locals;
    uint32_t           local_count, n_scalar_locals, n_ref_locals, n_ref_params;

    VSlot             *vs;
    uint32_t           sp, vs_cap, max_sp;
    int32_t            r0_idx;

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

static inline int is_wide(uint8_t kind) { return kind == NW_VAL_I64 || kind == NW_VAL_F64; }
static inline int32_t scalar_off(uint32_t slot) { return -24 - (int32_t)(slot * 8u); }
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

static void emit_call_stub(Jit *j, NwStubId id) { add_stub_reloc(j, a32_bl(&j->cb), id); }
static void emit_jmp_stub(Jit *j, NwStubId id)  { add_stub_reloc(j, a32_b(&j->cb), id); }
static void emit_bcond_stub(Jit *j, int cond, NwStubId id) { add_stub_reloc(j, a32_bcond(&j->cb, cond), id); }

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

static void flush_r0(Jit *j) {
    if (j->r0_idx < 0) return;
    uint32_t idx = (uint32_t)j->r0_idx;
    j->r0_idx = -1;
    if (idx >= j->sp) return;
    VSlot *v = &j->vs[idx];
    if (v->loc != VLOC_R0) return;
    if (v->kind == NW_VAL_REF) {
        uint16_t gs = alloc_gc_slot(j);
        a32_str(&j->cb, A32_R0, A32_GC_BASE, (int32_t)(gs * 4u));
        v->loc = VLOC_GC; v->slot = gs;
    } else if (is_wide(v->kind)) {
        a32_str64(&j->cb, A32_R0, A32_R1, A32_FP, temp_scalar_off(j, idx));
        v->loc = VLOC_FRAME; v->slot = (uint16_t)idx;
    } else {
        a32_str(&j->cb, A32_R0, A32_FP, temp_scalar_off(j, idx));
        v->loc = VLOC_FRAME; v->slot = (uint16_t)idx;
    }
}

static void emit_sync_gc_sp(Jit *j) {
    flush_r0(j);
    int zero_loaded = 0;
    for (uint32_t i = j->n_ref_locals; i < j->g_slots; i++) {
        if (i < j->g_live_cap && !j->g_live[i]) {
            if (!zero_loaded) { a32_mov_imm8_cc(&j->cb, A32_AL, A32_R9, 0); zero_loaded = 1; }
            a32_str(&j->cb, A32_R9, A32_GC_BASE, (int32_t)(i * 4u));
        }
    }
    a32_add_signed(&j->cb, A32_GC_SP, A32_GC_BASE, (int32_t)(j->g_slots * 4u));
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
    if (j->r0_idx == (int32_t)idx) j->r0_idx = -1;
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
    a32_cmp_imm8(&j->cb, reg, 0);
    emit_bcond_stub(j, A32_EQ, NW_STUB_TRAP_NULL_REF);
    a32_tst_imm8(&j->cb, reg, 7);
    emit_bcond_stub(j, A32_NE, NW_STUB_TRAP_BAD_CAST);
    a32_ldr_idx(&j->cb, A32_IP, A32_HEAP, reg, 0);
    a32_mov_imm32(&j->cb, A32_R10, ctid);
    a32_cmp_rr(&j->cb, A32_IP, A32_R10);
    size_t ok = a32_bcond(&j->cb, A32_EQ);
    a32_mov_rr(&j->cb, A32_IP, reg);
    emit_call_stub(j, NW_STUB_CHECK_OBJ);
    a32_patch_b(&j->cb, ok, j->cb.len);
}

static void load_vslot32(Jit *j, const VSlot *v, int rd) {
    if (v->loc == VLOC_R0) {
        a32_mov_rr(&j->cb, rd, A32_R0);
    } else if (v->loc == VLOC_IMM) {
        a32_mov_imm32(&j->cb, rd, (uint32_t)v->imm);
    } else if (v->loc == VLOC_LOCAL) {
        LocalMap lm = j->locals[v->slot];
        if (lm.kind == NW_VAL_REF) a32_ldr(&j->cb, rd, A32_GC_BASE, (int32_t)(lm.slot * 4u));
        else a32_ldr(&j->cb, rd, A32_FP, scalar_off(lm.slot));
    } else if (v->loc == VLOC_FRAME) {
        a32_ldr(&j->cb, rd, A32_FP, temp_scalar_off(j, v->slot));
    } else {
        a32_ldr(&j->cb, rd, A32_GC_BASE, (int32_t)(v->slot * 4u));
    }
}

static void load_vslot64(Jit *j, const VSlot *v, int r_lo, int r_hi) {
    if (v->loc == VLOC_R0) {
        if (r_lo == A32_R1 && r_hi == A32_R0) {
            a32_mov_rr(&j->cb, A32_IP, A32_R0);
            a32_mov_rr(&j->cb, A32_R0, A32_R1);
            a32_mov_rr(&j->cb, A32_R1, A32_IP);
        } else if (r_lo == A32_R1) {
            a32_mov_rr(&j->cb, r_hi, A32_R1);
            a32_mov_rr(&j->cb, r_lo, A32_R0);
        } else {
            a32_mov_rr(&j->cb, r_lo, A32_R0);
            a32_mov_rr(&j->cb, r_hi, A32_R1);
        }
    } else if (v->loc == VLOC_IMM) {
        a32_mov_imm64(&j->cb, r_lo, r_hi, v->imm);
    } else if (v->loc == VLOC_LOCAL) {
        LocalMap lm = j->locals[v->slot];
        a32_ldr64(&j->cb, r_lo, r_hi, A32_FP, scalar_off(lm.slot));
    } else {
        a32_ldr64(&j->cb, r_lo, r_hi, A32_FP, temp_scalar_off(j, v->slot));
    }
}

static void load_vslot(Jit *j, const VSlot *v, int r_lo, int r_hi) {
    if (is_wide(v->kind)) load_vslot64(j, v, r_lo, r_hi);
    else load_vslot32(j, v, r_lo);
}

static void load_pair32(Jit *j, const VSlot *a, int ra, const VSlot *b, int rb) {
    if (b->loc == VLOC_R0 && ra == A32_R0) {
        load_vslot32(j, b, rb);
        load_vslot32(j, a, ra);
    } else {
        load_vslot32(j, a, ra);
        load_vslot32(j, b, rb);
    }
}

static void load_pair64(Jit *j, const VSlot *a, int a_lo, int a_hi, const VSlot *b, int b_lo, int b_hi) {
    if (b->loc == VLOC_R0 && (a_lo == A32_R0 || a_lo == A32_R1 || a_hi == A32_R0 || a_hi == A32_R1)) {
        load_vslot64(j, b, b_lo, b_hi);
        load_vslot64(j, a, a_lo, a_hi);
    } else {
        load_vslot64(j, a, a_lo, a_hi);
        load_vslot64(j, b, b_lo, b_hi);
    }
}

static void push_reg(Jit *j, uint8_t kind, int r_lo, int r_hi) {
    flush_r0(j);
    if (is_wide(kind)) {
        if (r_lo == A32_R1 && r_hi == A32_R0) {
            a32_mov_rr(&j->cb, A32_IP, A32_R0);
            a32_mov_rr(&j->cb, A32_R0, A32_R1);
            a32_mov_rr(&j->cb, A32_R1, A32_IP);
        } else if (r_hi == A32_R0) {
            a32_mov_rr(&j->cb, A32_R1, r_hi);
            a32_mov_rr(&j->cb, A32_R0, r_lo);
        } else {
            a32_mov_rr(&j->cb, A32_R0, r_lo);
            a32_mov_rr(&j->cb, A32_R1, r_hi);
        }
    } else {
        a32_mov_rr(&j->cb, A32_R0, r_lo);
    }
    j->r0_idx = (int32_t)j->sp;
    push_vs(j, (VSlot){ kind, VLOC_R0, 0, 0 });
}

static void materialize_at(Jit *j, uint32_t idx) {
    VSlot *v = &j->vs[idx];
    if (v->loc == VLOC_FRAME || v->loc == VLOC_GC) return;
    if (v->loc == VLOC_R0) { flush_r0(j); return; }
    flush_r0(j);
    load_vslot(j, v, A32_R0, A32_R1);
    if (v->kind == NW_VAL_REF) {
        uint16_t gs = alloc_gc_slot(j);
        a32_str(&j->cb, A32_R0, A32_GC_BASE, (int32_t)(gs * 4u));
        v->loc = VLOC_GC; v->slot = gs;
    } else if (is_wide(v->kind)) {
        a32_str64(&j->cb, A32_R0, A32_R1, A32_FP, temp_scalar_off(j, idx));
        v->loc = VLOC_FRAME; v->slot = (uint16_t)idx;
    } else {
        a32_str(&j->cb, A32_R0, A32_FP, temp_scalar_off(j, idx));
        v->loc = VLOC_FRAME; v->slot = (uint16_t)idx;
    }
}

static void flush_local_refs(Jit *j, uint32_t li) {
    for (uint32_t i = 0; i < j->sp; i++) {
        if (j->vs[i].loc == VLOC_LOCAL && j->vs[i].slot == li) materialize_at(j, i);
    }
}

static void flush_all_locals(Jit *j) {
    flush_r0(j);
    for (uint32_t i = 0; i < j->sp; i++) {
        if (j->vs[i].loc == VLOC_LOCAL) materialize_at(j, i);
    }
}

static void emit_interrupt_check(Jit *j) {
    a32_ldr(&j->cb, A32_R9, A32_VM, (int32_t)offsetof(NwVM, interrupt_ctr));
    a32_subs_imm8(&j->cb, A32_R9, A32_R9, 1);
    a32_str(&j->cb, A32_R9, A32_VM, (int32_t)offsetof(NwVM, interrupt_ctr));
    size_t skip = a32_bcond(&j->cb, A32_GT);
    emit_call_stub(j, NW_STUB_INTERRUPT);
    a32_patch_b(&j->cb, skip, j->cb.len);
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
    if (tgt->kind == CTRL_FUNC) {
        load_vslot(j, val, A32_R0, A32_R1);
        if (!is_wide(tgt->res_kind)) a32_mov_imm8_cc(&j->cb, A32_AL, A32_R1, 0);
        return;
    }
    if (tgt->res_kind == NW_VAL_REF) {
        if (val->loc == VLOC_GC && val->slot == tgt->entry_g_slots) return;
        load_vslot32(j, val, A32_R0);
        a32_str(&j->cb, A32_R0, A32_GC_BASE, (int32_t)(tgt->entry_g_slots * 4u));
        if (tgt->entry_g_slots + 1u > j->max_g_slots) j->max_g_slots = tgt->entry_g_slots + 1u;
    } else {
        if (val->loc == VLOC_FRAME && val->slot == tgt->entry_sp) return;
        if (is_wide(tgt->res_kind)) {
            load_vslot64(j, val, A32_R0, A32_R1);
            a32_str64(&j->cb, A32_R0, A32_R1, A32_FP, temp_scalar_off(j, tgt->entry_sp));
        } else {
            load_vslot32(j, val, A32_R0);
            a32_str(&j->cb, A32_R0, A32_FP, temp_scalar_off(j, tgt->entry_sp));
        }
        if (tgt->entry_sp + 1u > j->max_sp) j->max_sp = tgt->entry_sp + 1u;
    }
}

static void emit_exn_unwind_to(Jit *j, uint32_t target_exn_depth) {
    if (j->exn_depth > target_exn_depth) {
        uint32_t diff = j->exn_depth - target_exn_depth;
        a32_ldr(&j->cb, A32_R9, A32_VM, (int32_t)offsetof(NwVM, exn_sp));
        a32_add_signed(&j->cb, A32_R9, A32_R9, -(int32_t)diff);
        a32_str(&j->cb, A32_R9, A32_VM, (int32_t)offsetof(NwVM, exn_sp));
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
        size_t p = a32_b(&j->cb);
        a32_patch_b(&j->cb, p, tgt->loop_idx);
    } else {
        add_br_patch(tgt, a32_b(&j->cb));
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

    flush_r0(j);
    if (call_mode == 1) {
        VSlot fr = pop_ref(j);
        if (j->err) return;
        load_vslot32(j, &fr, A32_R1);
        a32_mov_rr(&j->cb, A32_R0, A32_VM);
        a32_mov_imm32(&j->cb, A32_R2, canon_tid);
        emit_call_stub(j, NW_STUB_CALL_REF_LKP);
        a32_mov_rr(&j->cb, A32_R10, A32_R0); /* saved in r10 across arg loading */
    } else if (call_mode == 2) {
        VSlot tidx = pop_scalar(j);
        if (j->err) return;
        load_vslot32(j, &tidx, A32_R1);
        a32_mov_rr(&j->cb, A32_R0, A32_VM);
        a32_mov_imm32(&j->cb, A32_R2, canon_tid);
        emit_call_stub(j, NW_STUB_TABLE_LOOKUP);
        a32_mov_rr(&j->cb, A32_R10, A32_R0); /* saved in r10 across arg loading */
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

    int zero_loaded = 0;
    for (uint32_t i = j->n_ref_locals; i < call_gc_base; i++) {
        if (i < j->g_live_cap && !j->g_live[i]) {
            if (!zero_loaded) { a32_mov_imm8_cc(&j->cb, A32_AL, A32_R9, 0); zero_loaded = 1; }
            a32_str(&j->cb, A32_R9, A32_GC_BASE, (int32_t)(i * 4u));
        }
    }
    if (n_ref_args > 0) {
        uint32_t ri = 0;
        for (uint32_t i = 0; i < n_params; i++) {
            if (pkinds[i] != NW_VAL_REF) continue;
            load_vslot32(j, &j->vs[arg_base + i], A32_R8);
            a32_str(&j->cb, A32_R8, A32_GC_BASE, (int32_t)((call_gc_base + ri) * 4u));
            ri++;
        }
    }
    a32_add_signed(&j->cb, A32_GC_SP, A32_GC_BASE, (int32_t)((call_gc_base + n_ref_args) * 4u));

    /* First 2 scalar args go in (r0, r1) and (r2, r3); args >= 2 on stack (8 bytes each) */
    uint32_t overflow = n_scalar_args > 2 ? (n_scalar_args - 2) : 0;
    uint32_t stack_bytes = overflow * 8u;
    if (stack_bytes > 0) {
        a32_add_signed(&j->cb, A32_SP, A32_SP, -(int32_t)stack_bytes);
        uint32_t si = 0;
        for (uint32_t i = 0; i < n_params; i++) {
            if (pkinds[i] == NW_VAL_REF) continue;
            if (si >= 2) {
                int32_t off = (int32_t)((si - 2u) * 8u);
                if (is_wide(pkinds[i])) {
                    load_vslot64(j, &j->vs[arg_base + i], A32_R8, A32_R9);
                } else {
                    load_vslot32(j, &j->vs[arg_base + i], A32_R8);
                    a32_mov_imm8_cc(&j->cb, A32_AL, A32_R9, 0);
                }
                a32_str64(&j->cb, A32_R8, A32_R9, A32_SP, off);
            }
            si++;
        }
    }
    uint32_t si = 0;
    for (uint32_t i = 0; i < n_params && si < 2; i++) {
        if (pkinds[i] == NW_VAL_REF) continue;
        int lo = (si == 0) ? A32_R0 : A32_R2;
        int hi = (si == 0) ? A32_R1 : A32_R3;
        if (is_wide(pkinds[i])) {
            load_vslot64(j, &j->vs[arg_base + i], lo, hi);
        } else {
            load_vslot32(j, &j->vs[arg_base + i], lo);
            a32_mov_imm8_cc(&j->cb, A32_AL, hi, 0);
        }
        si++;
    }

    if (call_mode == 0) a32_mov_imm32(&j->cb, A32_IP, (uint32_t)direct_func_id);
    else a32_mov_rr(&j->cb, A32_IP, A32_R10);
    emit_call_stub(j, NW_STUB_CALL_DISPATCH);

    if (stack_bytes > 0) a32_add_signed(&j->cb, A32_SP, A32_SP, (int32_t)stack_bytes);
    while (j->sp > arg_base) (void)pop_vs(j);
    if (ret_kind != NW_VAL_VOID) push_reg(j, ret_kind, A32_R0, A32_R1);
}

static void emit_mem_op(Jit *j, uint8_t op) {
    (void)j_uleb32(j);
    uint32_t mem_off = j_uleb32(j);
    int is_store = (op >= 0x36);

    flush_r0(j);
    VSlot val_s = {0};
    if (is_store) val_s = pop_scalar(j);
    VSlot addr_s = pop_scalar(j);
    if (j->err) return;

    uint32_t width = 4;
    if (op == 0x2C || op == 0x2D || op == 0x30 || op == 0x31 || op == 0x3A || op == 0x3C) width = 1;
    else if (op == 0x2E || op == 0x2F || op == 0x32 || op == 0x33 || op == 0x3B || op == 0x3D) width = 2;
    else if (op == 0x29 || op == 0x2B || op == 0x37 || op == 0x39) width = 8;

    load_vslot32(j, &addr_s, A32_R8);
    if (is_store) load_vslot(j, &val_s, A32_R0, A32_R1);

    /* Exact 64-bit unsigned bounds check: (uint64_t)addr + mem_off + width > vm->mem_size */
    a32_mov_imm8_cc(&j->cb, A32_AL, A32_R9, 0);
    if (mem_off > 0) {
        a32_mov_imm32(&j->cb, A32_R10, mem_off);
        a32_adds_rr(&j->cb, A32_R8, A32_R8, A32_R10);
        a32_adc_imm8(&j->cb, A32_R9, A32_R9, 0);
    }
    a32_adds_imm8(&j->cb, A32_R2, A32_R8, (uint8_t)width);
    a32_adc_imm8(&j->cb, A32_R3, A32_R9, 0);

    a32_ldr(&j->cb, A32_R10, A32_VM, (int32_t)offsetof(NwVM, mem_size));
    a32_ldr(&j->cb, A32_IP, A32_VM, (int32_t)offsetof(NwVM, mem_size) + 4);
    /* end > mem_size <=> mem_size < end (unsigned LO) */
    a32_subs_rr(&j->cb, A32_R10, A32_R10, A32_R2);
    a32_sbcs_rr(&j->cb, A32_IP, A32_IP, A32_R3);
    emit_bcond_stub(j, A32_LO, NW_STUB_TRAP_OOB_MEM);

    a32_ldr(&j->cb, A32_R10, A32_VM, (int32_t)offsetof(NwVM, mem_base));
    a32_add_rr(&j->cb, A32_R10, A32_R10, A32_R8);

    if (!is_store) {
        uint8_t rk = NW_VAL_I32;
        switch (op) {
            case 0x28: a32_ldr(&j->cb, A32_R0, A32_R10, 0); rk = NW_VAL_I32; break;
            case 0x29: a32_ldr(&j->cb, A32_R0, A32_R10, 0); a32_ldr(&j->cb, A32_R1, A32_R10, 4); rk = NW_VAL_I64; break;
            case 0x2A: a32_ldr(&j->cb, A32_R0, A32_R10, 0); rk = NW_VAL_F32; break;
            case 0x2B: a32_ldr(&j->cb, A32_R0, A32_R10, 0); a32_ldr(&j->cb, A32_R1, A32_R10, 4); rk = NW_VAL_F64; break;
            case 0x2C: a32_ldrsb(&j->cb, A32_R0, A32_R10); rk = NW_VAL_I32; break;
            case 0x2D: a32_ldrb(&j->cb, A32_R0, A32_R10); rk = NW_VAL_I32; break;
            case 0x2E: a32_ldrsh(&j->cb, A32_R0, A32_R10); rk = NW_VAL_I32; break;
            case 0x2F: a32_ldrh(&j->cb, A32_R0, A32_R10); rk = NW_VAL_I32; break;
            case 0x30: a32_ldrsb(&j->cb, A32_R0, A32_R10); a32_asr_imm(&j->cb, A32_R1, A32_R0, 31); rk = NW_VAL_I64; break;
            case 0x31: a32_ldrb(&j->cb, A32_R0, A32_R10); a32_mov_imm8_cc(&j->cb, A32_AL, A32_R1, 0); rk = NW_VAL_I64; break;
            case 0x32: a32_ldrsh(&j->cb, A32_R0, A32_R10); a32_asr_imm(&j->cb, A32_R1, A32_R0, 31); rk = NW_VAL_I64; break;
            case 0x33: a32_ldrh(&j->cb, A32_R0, A32_R10); a32_mov_imm8_cc(&j->cb, A32_AL, A32_R1, 0); rk = NW_VAL_I64; break;
            case 0x34: a32_ldr(&j->cb, A32_R0, A32_R10, 0); a32_asr_imm(&j->cb, A32_R1, A32_R0, 31); rk = NW_VAL_I64; break;
            case 0x35: a32_ldr(&j->cb, A32_R0, A32_R10, 0); a32_mov_imm8_cc(&j->cb, A32_AL, A32_R1, 0); rk = NW_VAL_I64; break;
        }
        push_reg(j, rk, A32_R0, A32_R1);
    } else {
        if (width == 1) a32_strb(&j->cb, A32_R0, A32_R10);
        else if (width == 2) a32_strh(&j->cb, A32_R0, A32_R10);
        else if (width == 4) a32_str(&j->cb, A32_R0, A32_R10, 0);
        else { a32_str(&j->cb, A32_R0, A32_R10, 0); a32_str(&j->cb, A32_R1, A32_R10, 4); }
    }
}

/* ---------- Explicit AAPCS C Helper Call Emitters ---------- */

static void emit_hlp_u32_to_u32(Jit *j, uint8_t rk, void *fn) {
    VSlot a = pop_scalar(j);
    if (j->err) return;
    flush_r0(j);
    load_vslot32(j, &a, A32_R0);
    a32_call_abs(&j->cb, fn);
    push_reg(j, rk, A32_R0, A32_R1);
}

static void emit_hlp_u64_to_u64(Jit *j, uint8_t rk, void *fn) {
    VSlot a = pop_scalar(j);
    if (j->err) return;
    flush_r0(j);
    load_vslot64(j, &a, A32_R0, A32_R1);
    a32_call_abs(&j->cb, fn);
    push_reg(j, rk, A32_R0, A32_R1);
}

static void emit_hlp_u64_to_u32(Jit *j, uint8_t rk, void *fn) {
    VSlot a = pop_scalar(j);
    if (j->err) return;
    flush_r0(j);
    load_vslot64(j, &a, A32_R0, A32_R1);
    a32_call_abs(&j->cb, fn);
    push_reg(j, rk, A32_R0, A32_R1);
}

static void emit_hlp_u32_to_u64(Jit *j, uint8_t rk, void *fn) {
    VSlot a = pop_scalar(j);
    if (j->err) return;
    flush_r0(j);
    load_vslot32(j, &a, A32_R0);
    a32_call_abs(&j->cb, fn);
    push_reg(j, rk, A32_R0, A32_R1);
}

static void emit_hlp_vm_u32(Jit *j, uint8_t rk, void *fn) {
    VSlot a = pop_scalar(j);
    if (j->err) return;
    flush_r0(j);
    load_vslot32(j, &a, A32_R1);
    a32_mov_rr(&j->cb, A32_R0, A32_VM);
    a32_call_abs(&j->cb, fn);
    push_reg(j, rk, A32_R0, A32_R1);
}

/* AAPCS: (NwVM *vm [r0], r1 pad, uint64_t x [r2, r3]) */
static void emit_hlp_vm_u64(Jit *j, uint8_t rk, void *fn) {
    VSlot a = pop_scalar(j);
    if (j->err) return;
    flush_r0(j);
    load_vslot64(j, &a, A32_R2, A32_R3);
    a32_mov_rr(&j->cb, A32_R0, A32_VM);
    a32_call_abs(&j->cb, fn);
    push_reg(j, rk, A32_R0, A32_R1);
}

static void emit_hlp_u32_u32(Jit *j, uint8_t rk, void *fn) {
    VSlot b = pop_scalar(j), a = pop_scalar(j);
    if (j->err) return;
    flush_r0(j);
    load_pair32(j, &a, A32_R0, &b, A32_R1);
    a32_call_abs(&j->cb, fn);
    push_reg(j, rk, A32_R0, A32_R1);
}

static void emit_hlp_u64_u64(Jit *j, uint8_t rk, void *fn) {
    VSlot b = pop_scalar(j), a = pop_scalar(j);
    if (j->err) return;
    flush_r0(j);
    load_pair64(j, &a, A32_R0, A32_R1, &b, A32_R2, A32_R3);
    a32_call_abs(&j->cb, fn);
    push_reg(j, rk, A32_R0, A32_R1);
}

/* AAPCS: (NwVM *vm [r0], uint32_t a [r1], uint32_t b [r2]) */
static void emit_hlp_vm_u32_u32(Jit *j, uint8_t rk, void *fn) {
    VSlot b = pop_scalar(j), a = pop_scalar(j);
    if (j->err) return;
    flush_r0(j);
    load_pair32(j, &a, A32_R1, &b, A32_R2);
    a32_mov_rr(&j->cb, A32_R0, A32_VM);
    a32_call_abs(&j->cb, fn);
    push_reg(j, rk, A32_R0, A32_R1);
}

/* AAPCS: (uint64_t a [r0, r1], uint64_t b [r2, r3], NwVM *vm [sp+0]) */
static void emit_hlp_u64_u64_vm(Jit *j, uint8_t rk, void *fn) {
    VSlot b = pop_scalar(j), a = pop_scalar(j);
    if (j->err) return;
    flush_r0(j);
    load_pair64(j, &a, A32_R0, A32_R1, &b, A32_R2, A32_R3);
    a32_sub_imm8(&j->cb, A32_SP, A32_SP, 8);
    a32_str(&j->cb, A32_VM, A32_SP, 0);
    a32_call_abs(&j->cb, fn);
    a32_add_imm8(&j->cb, A32_SP, A32_SP, 8);
    push_reg(j, rk, A32_R0, A32_R1);
}

static void emit_fp_cmp(Jit *j, int is_f64, int cc_kind) {
    /* cc_kind: 0=eq, 1=ne, 2=lt, 3=gt, 4=le, 5=ge */
    static const int a32_cc[6] = { A32_EQ, A32_NE, A32_MI, A32_GT, A32_LS, A32_GE };
    VSlot rhs = pop_scalar(j), lhs = pop_scalar(j);
    if (j->err) return;
    flush_r0(j);
    if (is_f64) {
        load_pair64(j, &lhs, A32_R8, A32_R9, &rhs, A32_R2, A32_R3);
        a32_vmov_d0_rr(&j->cb, A32_R8, A32_R9);
        a32_vmov_d1_rr(&j->cb, A32_R2, A32_R3);
    } else {
        load_pair32(j, &lhs, A32_R8, &rhs, A32_R2);
        a32_vmov_s0_r(&j->cb, A32_R8);
        a32_vmov_s1_r(&j->cb, A32_R2);
    }
    a32_vcmp(&j->cb, is_f64);
    a32_vmrs_apsr(&j->cb);
    a32_cset(&j->cb, A32_R0, a32_cc[cc_kind]);
    push_reg(j, NW_VAL_I32, A32_R0, A32_R1);
}

static void emit_numeric_op(Jit *j, uint8_t op) {
    if (op == 0x45) {
        VSlot a = pop_scalar(j);
        if (j->err) return;
        flush_r0(j);
        load_vslot32(j, &a, A32_R8);
        a32_cmp_imm8(&j->cb, A32_R8, 0);
        a32_cset(&j->cb, A32_R0, A32_EQ);
        push_reg(j, NW_VAL_I32, A32_R0, A32_R1);
        return;
    }
    if (op == 0x50) {
        VSlot a = pop_scalar(j);
        if (j->err) return;
        flush_r0(j);
        load_vslot64(j, &a, A32_R8, A32_R9);
        a32_orrs_rr(&j->cb, A32_IP, A32_R8, A32_R9);
        a32_cset(&j->cb, A32_R0, A32_EQ);
        push_reg(j, NW_VAL_I32, A32_R0, A32_R1);
        return;
    }
    if (op >= 0x46 && op <= 0x4F) {
        static const int ccs[10] = { A32_EQ, A32_NE, A32_LT, A32_LO, A32_GT, A32_HI, A32_LE, A32_LS, A32_GE, A32_HS };
        VSlot rhs = pop_scalar(j), lhs = pop_scalar(j);
        if (j->err) return;
        flush_r0(j);
        load_pair32(j, &lhs, A32_R8, &rhs, A32_R2);
        a32_cmp_rr(&j->cb, A32_R8, A32_R2);
        a32_cset(&j->cb, A32_R0, ccs[op - 0x46]);
        push_reg(j, NW_VAL_I32, A32_R0, A32_R1);
        return;
    }
    if (op >= 0x51 && op <= 0x5A) {
        VSlot rhs = pop_scalar(j), lhs = pop_scalar(j);
        if (j->err) return;
        flush_r0(j);
        load_pair64(j, &lhs, A32_R8, A32_R9, &rhs, A32_R2, A32_R3);
        uint8_t idx = (uint8_t)(op - 0x51);
        if (idx == 0 || idx == 1) {
            a32_eor_rr(&j->cb, A32_R0, A32_R8, A32_R2);
            a32_eor_rr(&j->cb, A32_R1, A32_R9, A32_R3);
            a32_orrs_rr(&j->cb, A32_IP, A32_R0, A32_R1);
            a32_cset(&j->cb, A32_R0, idx == 0 ? A32_EQ : A32_NE);
        } else {
            /* 2:lt_s, 3:lt_u, 4:gt_s, 5:gt_u, 6:le_s, 7:le_u, 8:ge_s, 9:ge_u */
            int swap = (idx == 4 || idx == 5 || idx == 6 || idx == 7);
            int cc = A32_LT;
            if (idx == 2 || idx == 4) cc = A32_LT;
            else if (idx == 3 || idx == 5) cc = A32_LO;
            else if (idx == 6 || idx == 8) cc = A32_GE;
            else cc = A32_HS;
            if (swap) {
                a32_subs_rr(&j->cb, A32_IP, A32_R2, A32_R8);
                a32_sbcs_rr(&j->cb, A32_IP, A32_R3, A32_R9);
            } else {
                a32_subs_rr(&j->cb, A32_IP, A32_R8, A32_R2);
                a32_sbcs_rr(&j->cb, A32_IP, A32_R9, A32_R3);
            }
            a32_cset(&j->cb, A32_R0, cc);
        }
        push_reg(j, NW_VAL_I32, A32_R0, A32_R1);
        return;
    }
    if (op >= 0x5B && op <= 0x60) { emit_fp_cmp(j, 0, op - 0x5B); return; }
    if (op >= 0x61 && op <= 0x66) { emit_fp_cmp(j, 1, op - 0x61); return; }

    if (op == 0x67) {
        VSlot a = pop_scalar(j);
        if (j->err) return;
        flush_r0(j);
        load_vslot32(j, &a, A32_R8);
        a32_clz(&j->cb, A32_R0, A32_R8);
        push_reg(j, NW_VAL_I32, A32_R0, A32_R1);
        return;
    }
    if (op == 0x68) { emit_hlp_u32_to_u32(j, NW_VAL_I32, (void *)nw_hlp_i32_ctz); return; }
    if (op == 0x69) { emit_hlp_u32_to_u32(j, NW_VAL_I32, (void *)nw_hlp_i32_popcnt); return; }
    if (op == 0x79) { emit_hlp_u64_to_u64(j, NW_VAL_I64, (void *)nw_hlp_i64_clz); return; }
    if (op == 0x7A) { emit_hlp_u64_to_u64(j, NW_VAL_I64, (void *)nw_hlp_i64_ctz); return; }
    if (op == 0x7B) { emit_hlp_u64_to_u64(j, NW_VAL_I64, (void *)nw_hlp_i64_popcnt); return; }

    /* i32 binary arithmetic/logic/shifts */
    if (op >= 0x6A && op <= 0x78) {
        uint8_t base = (uint8_t)(op - 0x6A);
        if (base == 3) { emit_hlp_vm_u32_u32(j, NW_VAL_I32, (void *)nw_hlp_i32_div_s); return; }
        if (base == 4) { emit_hlp_vm_u32_u32(j, NW_VAL_I32, (void *)nw_hlp_i32_div_u); return; }
        if (base == 5) { emit_hlp_vm_u32_u32(j, NW_VAL_I32, (void *)nw_hlp_i32_rem_s); return; }
        if (base == 6) { emit_hlp_vm_u32_u32(j, NW_VAL_I32, (void *)nw_hlp_i32_rem_u); return; }

        VSlot rhs = pop_scalar(j), lhs = pop_scalar(j);
        if (j->err) return;
        if (lhs.loc == VLOC_IMM && rhs.loc == VLOC_IMM && base <= 9) {
            uint32_t a = (uint32_t)lhs.imm, b = (uint32_t)rhs.imm, r = 0;
            if (base == 0) r = a + b; else if (base == 1) r = a - b; else if (base == 2) r = a * b;
            else if (base == 7) r = a & b; else if (base == 8) r = a | b; else r = a ^ b;
            push_vs(j, (VSlot){ NW_VAL_I32, VLOC_IMM, 0, r });
            return;
        }
        flush_r0(j);
        load_pair32(j, &lhs, A32_R8, &rhs, A32_R2);
        switch (base) {
            case 0: a32_add_rr(&j->cb, A32_R0, A32_R8, A32_R2); break;
            case 1: a32_sub_rr(&j->cb, A32_R0, A32_R8, A32_R2); break;
            case 2: a32_mul(&j->cb, A32_R0, A32_R8, A32_R2); break;
            case 7: a32_and_rr(&j->cb, A32_R0, A32_R8, A32_R2); break;
            case 8: a32_orr_rr(&j->cb, A32_R0, A32_R8, A32_R2); break;
            case 9: a32_eor_rr(&j->cb, A32_R0, A32_R8, A32_R2); break;
            case 10: a32_and_imm8(&j->cb, A32_R2, A32_R2, 31); a32_lsl_reg(&j->cb, A32_R0, A32_R8, A32_R2); break;
            case 11: a32_and_imm8(&j->cb, A32_R2, A32_R2, 31); a32_asr_reg(&j->cb, A32_R0, A32_R8, A32_R2); break;
            case 12: a32_and_imm8(&j->cb, A32_R2, A32_R2, 31); a32_lsr_reg(&j->cb, A32_R0, A32_R8, A32_R2); break;
            case 13: a32_rsb_imm8(&j->cb, A32_R2, A32_R2, 0); a32_and_imm8(&j->cb, A32_R2, A32_R2, 31); a32_ror_reg(&j->cb, A32_R0, A32_R8, A32_R2); break;
            case 14: a32_and_imm8(&j->cb, A32_R2, A32_R2, 31); a32_ror_reg(&j->cb, A32_R0, A32_R8, A32_R2); break;
        }
        push_reg(j, NW_VAL_I32, A32_R0, A32_R1);
        return;
    }

    /* i64 binary arithmetic/logic/shifts */
    if (op >= 0x7C && op <= 0x8A) {
        uint8_t base = (uint8_t)(op - 0x7C);
        if (base == 3)  { emit_hlp_u64_u64_vm(j, NW_VAL_I64, (void *)nw_hlp_i64_div_s); return; }
        if (base == 4)  { emit_hlp_u64_u64_vm(j, NW_VAL_I64, (void *)nw_hlp_i64_div_u); return; }
        if (base == 5)  { emit_hlp_u64_u64_vm(j, NW_VAL_I64, (void *)nw_hlp_i64_rem_s); return; }
        if (base == 6)  { emit_hlp_u64_u64_vm(j, NW_VAL_I64, (void *)nw_hlp_i64_rem_u); return; }
        if (base == 10) { emit_hlp_u64_u64(j, NW_VAL_I64, (void *)nw_hlp_i64_shl); return; }
        if (base == 11) { emit_hlp_u64_u64(j, NW_VAL_I64, (void *)nw_hlp_i64_shr_s); return; }
        if (base == 12) { emit_hlp_u64_u64(j, NW_VAL_I64, (void *)nw_hlp_i64_shr_u); return; }
        if (base == 13) { emit_hlp_u64_u64(j, NW_VAL_I64, (void *)nw_hlp_i64_rotl); return; }
        if (base == 14) { emit_hlp_u64_u64(j, NW_VAL_I64, (void *)nw_hlp_i64_rotr); return; }

        VSlot rhs = pop_scalar(j), lhs = pop_scalar(j);
        if (j->err) return;
        if (lhs.loc == VLOC_IMM && rhs.loc == VLOC_IMM) {
            uint64_t a = lhs.imm, b = rhs.imm, r = 0;
            if (base == 0) r = a + b; else if (base == 1) r = a - b; else if (base == 2) r = a * b;
            else if (base == 7) r = a & b; else if (base == 8) r = a | b; else r = a ^ b;
            push_vs(j, (VSlot){ NW_VAL_I64, VLOC_IMM, 0, r });
            return;
        }
        flush_r0(j);
        load_pair64(j, &lhs, A32_R8, A32_R9, &rhs, A32_R2, A32_R3);
        switch (base) {
            case 0:
                a32_adds_rr(&j->cb, A32_R0, A32_R8, A32_R2);
                a32_adc_rr(&j->cb, A32_R1, A32_R9, A32_R3);
                break;
            case 1:
                a32_subs_rr(&j->cb, A32_R0, A32_R8, A32_R2);
                a32_sbc_rr(&j->cb, A32_R1, A32_R9, A32_R3);
                break;
            case 2:
                a32_umull(&j->cb, A32_R0, A32_R1, A32_R8, A32_R2);
                a32_mla(&j->cb, A32_R1, A32_R9, A32_R2, A32_R1);
                a32_mla(&j->cb, A32_R1, A32_R8, A32_R3, A32_R1);
                break;
            case 7:
                a32_and_rr(&j->cb, A32_R0, A32_R8, A32_R2);
                a32_and_rr(&j->cb, A32_R1, A32_R9, A32_R3);
                break;
            case 8:
                a32_orr_rr(&j->cb, A32_R0, A32_R8, A32_R2);
                a32_orr_rr(&j->cb, A32_R1, A32_R9, A32_R3);
                break;
            case 9:
                a32_eor_rr(&j->cb, A32_R0, A32_R8, A32_R2);
                a32_eor_rr(&j->cb, A32_R1, A32_R9, A32_R3);
                break;
        }
        push_reg(j, NW_VAL_I64, A32_R0, A32_R1);
        return;
    }

    /* f32 / f64 unary & binary ops */
    if (op >= 0x8B && op <= 0xA6) {
        int is_f64 = (op >= 0x99);
        uint8_t base = is_f64 ? (uint8_t)(op - 0x99) : (uint8_t)(op - 0x8B);
        uint8_t rk = is_f64 ? NW_VAL_F64 : NW_VAL_F32;
        switch (base) {
            case 0: {
                VSlot a = pop_scalar(j);
                if (j->err) return;
                flush_r0(j);
                if (is_f64) {
                    load_vslot64(j, &a, A32_R0, A32_R1);
                    a32_bic_signbit(&j->cb, A32_R1, A32_R1);
                } else {
                    load_vslot32(j, &a, A32_R0);
                    a32_bic_signbit(&j->cb, A32_R0, A32_R0);
                }
                push_reg(j, rk, A32_R0, A32_R1); return;
            }
            case 1: {
                VSlot a = pop_scalar(j);
                if (j->err) return;
                flush_r0(j);
                if (is_f64) {
                    load_vslot64(j, &a, A32_R0, A32_R1);
                    a32_eor_signbit(&j->cb, A32_R1, A32_R1);
                } else {
                    load_vslot32(j, &a, A32_R0);
                    a32_eor_signbit(&j->cb, A32_R0, A32_R0);
                }
                push_reg(j, rk, A32_R0, A32_R1); return;
            }
            case 2:
                if (is_f64) emit_hlp_u64_to_u64(j, rk, (void *)nw_hlp_f64_ceil);
                else emit_hlp_u32_to_u32(j, rk, (void *)nw_hlp_f32_ceil);
                return;
            case 3:
                if (is_f64) emit_hlp_u64_to_u64(j, rk, (void *)nw_hlp_f64_floor);
                else emit_hlp_u32_to_u32(j, rk, (void *)nw_hlp_f32_floor);
                return;
            case 4:
                if (is_f64) emit_hlp_u64_to_u64(j, rk, (void *)nw_hlp_f64_trunc);
                else emit_hlp_u32_to_u32(j, rk, (void *)nw_hlp_f32_trunc);
                return;
            case 5:
                if (is_f64) emit_hlp_u64_to_u64(j, rk, (void *)nw_hlp_f64_nearest);
                else emit_hlp_u32_to_u32(j, rk, (void *)nw_hlp_f32_nearest);
                return;
            case 6: {
                VSlot a = pop_scalar(j);
                if (j->err) return;
                flush_r0(j);
                if (is_f64) {
                    load_vslot64(j, &a, A32_R8, A32_R9);
                    a32_vmov_d0_rr(&j->cb, A32_R8, A32_R9);
                    a32_vsqrt(&j->cb, 1);
                    a32_vmov_rr_d0(&j->cb, A32_R0, A32_R1);
                } else {
                    load_vslot32(j, &a, A32_R8);
                    a32_vmov_s0_r(&j->cb, A32_R8);
                    a32_vsqrt(&j->cb, 0);
                    a32_vmov_r_s0(&j->cb, A32_R0);
                }
                push_reg(j, rk, A32_R0, A32_R1); return;
            }
            case 7: case 8: case 9: case 10: {
                VSlot b = pop_scalar(j), a = pop_scalar(j);
                if (j->err) return;
                flush_r0(j);
                if (is_f64) {
                    load_pair64(j, &a, A32_R8, A32_R9, &b, A32_R2, A32_R3);
                    a32_vmov_d0_rr(&j->cb, A32_R8, A32_R9);
                    a32_vmov_d1_rr(&j->cb, A32_R2, A32_R3);
                } else {
                    load_pair32(j, &a, A32_R8, &b, A32_R2);
                    a32_vmov_s0_r(&j->cb, A32_R8);
                    a32_vmov_s1_r(&j->cb, A32_R2);
                }
                if (base == 7) a32_vadd(&j->cb, is_f64);
                else if (base == 8) a32_vsub(&j->cb, is_f64);
                else if (base == 9) a32_vmul(&j->cb, is_f64);
                else a32_vdiv(&j->cb, is_f64);
                if (is_f64) a32_vmov_rr_d0(&j->cb, A32_R0, A32_R1);
                else a32_vmov_r_s0(&j->cb, A32_R0);
                push_reg(j, rk, A32_R0, A32_R1); return;
            }
            case 11:
                if (is_f64) emit_hlp_u64_u64(j, rk, (void *)nw_hlp_f64_min);
                else emit_hlp_u32_u32(j, rk, (void *)nw_hlp_f32_min);
                return;
            case 12:
                if (is_f64) emit_hlp_u64_u64(j, rk, (void *)nw_hlp_f64_max);
                else emit_hlp_u32_u32(j, rk, (void *)nw_hlp_f32_max);
                return;
            case 13: {
                VSlot b = pop_scalar(j), a = pop_scalar(j);
                if (j->err) return;
                flush_r0(j);
                if (is_f64) {
                    load_pair64(j, &a, A32_R8, A32_R9, &b, A32_R2, A32_R3);
                    a32_mov_rr(&j->cb, A32_R0, A32_R8);
                    a32_bic_signbit(&j->cb, A32_R9, A32_R9);
                    a32_and_signbit(&j->cb, A32_R3, A32_R3);
                    a32_orr_rr(&j->cb, A32_R1, A32_R9, A32_R3);
                } else {
                    load_pair32(j, &a, A32_R8, &b, A32_R2);
                    a32_bic_signbit(&j->cb, A32_R8, A32_R8);
                    a32_and_signbit(&j->cb, A32_R2, A32_R2);
                    a32_orr_rr(&j->cb, A32_R0, A32_R8, A32_R2);
                }
                push_reg(j, rk, A32_R0, A32_R1); return;
            }
        }
    }

    switch (op) {
        case 0xA7: {
            VSlot a = pop_scalar(j);
            if (j->err) return;
            flush_r0(j);
            load_vslot32(j, &a, A32_R0);
            push_reg(j, NW_VAL_I32, A32_R0, A32_R1); return;
        }
        case 0xA8: emit_hlp_vm_u32(j, NW_VAL_I32, (void *)nw_hlp_i32_trunc_f32_s); return;
        case 0xA9: emit_hlp_vm_u32(j, NW_VAL_I32, (void *)nw_hlp_i32_trunc_f32_u); return;
        case 0xAA: emit_hlp_vm_u64(j, NW_VAL_I32, (void *)nw_hlp_i32_trunc_f64_s); return;
        case 0xAB: emit_hlp_vm_u64(j, NW_VAL_I32, (void *)nw_hlp_i32_trunc_f64_u); return;
        case 0xAC: {
            VSlot a = pop_scalar(j);
            if (j->err) return;
            flush_r0(j);
            load_vslot32(j, &a, A32_R0);
            a32_asr_imm(&j->cb, A32_R1, A32_R0, 31);
            push_reg(j, NW_VAL_I64, A32_R0, A32_R1); return;
        }
        case 0xAD: {
            VSlot a = pop_scalar(j);
            if (j->err) return;
            flush_r0(j);
            load_vslot32(j, &a, A32_R0);
            a32_mov_imm8_cc(&j->cb, A32_AL, A32_R1, 0);
            push_reg(j, NW_VAL_I64, A32_R0, A32_R1); return;
        }
        case 0xAE: emit_hlp_vm_u32(j, NW_VAL_I64, (void *)nw_hlp_i64_trunc_f32_s); return;
        case 0xAF: emit_hlp_vm_u32(j, NW_VAL_I64, (void *)nw_hlp_i64_trunc_f32_u); return;
        case 0xB0: emit_hlp_vm_u64(j, NW_VAL_I64, (void *)nw_hlp_i64_trunc_f64_s); return;
        case 0xB1: emit_hlp_vm_u64(j, NW_VAL_I64, (void *)nw_hlp_i64_trunc_f64_u); return;
        case 0xB2: case 0xB3: {
            VSlot a = pop_scalar(j);
            if (j->err) return;
            flush_r0(j);
            load_vslot32(j, &a, A32_R8);
            a32_vmov_s0_r(&j->cb, A32_R8);
            if (op == 0xB2) a32_vcvt_f32_s32(&j->cb); else a32_vcvt_f32_u32(&j->cb);
            a32_vmov_r_s0(&j->cb, A32_R0);
            push_reg(j, NW_VAL_F32, A32_R0, A32_R1); return;
        }
        case 0xB4: emit_hlp_u64_to_u32(j, NW_VAL_F32, (void *)nw_hlp_f32_convert_i64_s); return;
        case 0xB5: emit_hlp_u64_to_u32(j, NW_VAL_F32, (void *)nw_hlp_f32_convert_i64_u); return;
        case 0xB6: {
            VSlot a = pop_scalar(j);
            if (j->err) return;
            flush_r0(j);
            load_vslot64(j, &a, A32_R8, A32_R9);
            a32_vmov_d0_rr(&j->cb, A32_R8, A32_R9);
            a32_vcvt_f32_f64(&j->cb);
            a32_vmov_r_s0(&j->cb, A32_R0);
            push_reg(j, NW_VAL_F32, A32_R0, A32_R1); return;
        }
        case 0xB7: case 0xB8: {
            VSlot a = pop_scalar(j);
            if (j->err) return;
            flush_r0(j);
            load_vslot32(j, &a, A32_R8);
            a32_vmov_s0_r(&j->cb, A32_R8);
            if (op == 0xB7) a32_vcvt_f64_s32(&j->cb); else a32_vcvt_f64_u32(&j->cb);
            a32_vmov_rr_d0(&j->cb, A32_R0, A32_R1);
            push_reg(j, NW_VAL_F64, A32_R0, A32_R1); return;
        }
        case 0xB9: emit_hlp_u64_to_u64(j, NW_VAL_F64, (void *)nw_hlp_f64_convert_i64_s); return;
        case 0xBA: emit_hlp_u64_to_u64(j, NW_VAL_F64, (void *)nw_hlp_f64_convert_i64_u); return;
        case 0xBB: {
            VSlot a = pop_scalar(j);
            if (j->err) return;
            flush_r0(j);
            load_vslot32(j, &a, A32_R8);
            a32_vmov_s0_r(&j->cb, A32_R8);
            a32_vcvt_f64_f32(&j->cb);
            a32_vmov_rr_d0(&j->cb, A32_R0, A32_R1);
            push_reg(j, NW_VAL_F64, A32_R0, A32_R1); return;
        }
        case 0xBC: case 0xBD: case 0xBE: case 0xBF: {
            static const uint8_t rks[4] = { NW_VAL_I32, NW_VAL_I64, NW_VAL_F32, NW_VAL_F64 };
            VSlot a = pop_scalar(j);
            if (j->err) return;
            flush_r0(j);
            load_vslot(j, &a, A32_R0, A32_R1);
            push_reg(j, rks[op - 0xBC], A32_R0, A32_R1); return;
        }
        case 0xC0: case 0xC1: case 0xC2: case 0xC3: case 0xC4: {
            VSlot a = pop_scalar(j);
            if (j->err) return;
            flush_r0(j);
            load_vslot32(j, &a, A32_R8);
            if (op == 0xC0) { a32_sxtb(&j->cb, A32_R0, A32_R8); push_reg(j, NW_VAL_I32, A32_R0, A32_R1); }
            else if (op == 0xC1) { a32_sxth(&j->cb, A32_R0, A32_R8); push_reg(j, NW_VAL_I32, A32_R0, A32_R1); }
            else if (op == 0xC2) { a32_sxtb(&j->cb, A32_R0, A32_R8); a32_asr_imm(&j->cb, A32_R1, A32_R0, 31); push_reg(j, NW_VAL_I64, A32_R0, A32_R1); }
            else if (op == 0xC3) { a32_sxth(&j->cb, A32_R0, A32_R8); a32_asr_imm(&j->cb, A32_R1, A32_R0, 31); push_reg(j, NW_VAL_I64, A32_R0, A32_R1); }
            else { a32_mov_rr(&j->cb, A32_R0, A32_R8); a32_asr_imm(&j->cb, A32_R1, A32_R0, 31); push_reg(j, NW_VAL_I64, A32_R0, A32_R1); }
            return;
        }
        default: j->err = 1; return;
    }
}

/* ---------- WasmGC (0xFB) ---------- */

static void emit_store_typed_field(Jit *j, uint8_t k, int addr_reg, int src_lo, int src_hi) {
    if (k == NW_VAL_I8) a32_strb(&j->cb, src_lo, addr_reg);
    else if (k == NW_VAL_I16) a32_strh(&j->cb, src_lo, addr_reg);
    else if (k == NW_VAL_I64 || k == NW_VAL_F64) {
        a32_str(&j->cb, src_lo, addr_reg, 0);
        a32_str(&j->cb, src_hi, addr_reg, 4);
    } else {
        a32_str(&j->cb, src_lo, addr_reg, 0);
    }
}

static void emit_load_typed_field(Jit *j, uint8_t k, int sx, int dst_lo, int dst_hi, int addr_reg, uint8_t *rk) {
    if (k == NW_VAL_I8) {
        if (sx) a32_ldrsb(&j->cb, dst_lo, addr_reg);
        else a32_ldrb(&j->cb, dst_lo, addr_reg);
        *rk = NW_VAL_I32;
    } else if (k == NW_VAL_I16) {
        if (sx) a32_ldrsh(&j->cb, dst_lo, addr_reg);
        else a32_ldrh(&j->cb, dst_lo, addr_reg);
        *rk = NW_VAL_I32;
    } else if (k == NW_VAL_I64 || k == NW_VAL_F64) {
        a32_ldr(&j->cb, dst_lo, addr_reg, 0);
        a32_ldr(&j->cb, dst_hi, addr_reg, 4);
        *rk = k;
    } else {
        a32_ldr(&j->cb, dst_lo, addr_reg, 0);
        *rk = k;
    }
}

static void emit_ref_test_code(Jit *j, int32_t raw_ht, int nullable, int reg_ref, int reg_out) {
    int32_t target_ht = j_heap_type(j, raw_ht);
    if (j->err) return;
    a32_mov_rr(&j->cb, A32_R1, reg_ref);
    a32_mov_imm32(&j->cb, A32_R2, (uint32_t)target_ht);
    a32_mov_imm32(&j->cb, A32_R3, (uint32_t)nullable);
    emit_call_stub(j, NW_STUB_REF_TEST);
    a32_mov_rr(&j->cb, reg_out, A32_R0);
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
            a32_mov_imm32(&j->cb, A32_R1, ct->size_bytes);
            a32_mov_imm32(&j->cb, A32_R2, ctid);
            a32_mov_imm32(&j->cb, A32_R3, sub == 1 ? 1u : 0u);
            emit_call_stub(j, NW_STUB_STRUCT_ALLOC);

            if (sub == 0 && nf > 0) {
                a32_mov_rr(&j->cb, A32_R8, A32_R0);
                a32_add_rr(&j->cb, A32_R9, A32_HEAP, A32_R8);
                for (uint32_t i = 0; i < nf; i++) {
                    load_vslot(j, &j->vs[base_sp + i], A32_R0, A32_R1);
                    a32_add_signed(&j->cb, A32_R2, A32_R9, fs[i].offset);
                    emit_store_typed_field(j, fs[i].kind, A32_R2, A32_R0, A32_R1);
                }
                a32_mov_rr(&j->cb, A32_R0, A32_R8);
            }
            while (j->sp > base_sp) (void)pop_vs(j);
            push_reg(j, NW_VAL_REF, A32_R0, A32_R1);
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
            flush_r0(j);
            load_vslot32(j, &obj, A32_R8);
            emit_check_obj_type(j, A32_R8, ctid);
            a32_add_rr(&j->cb, A32_R9, A32_HEAP, A32_R8);
            a32_add_signed(&j->cb, A32_R9, A32_R9, fd.offset);
            uint8_t rk = NW_VAL_I32;
            emit_load_typed_field(j, fd.kind, sub == 3, A32_R0, A32_R1, A32_R9, &rk);
            push_reg(j, rk, A32_R0, A32_R1);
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
            flush_r0(j);
            load_vslot32(j, &obj, A32_R8);
            load_vslot(j, &val, A32_R0, A32_R1);
            emit_check_obj_type(j, A32_R8, ctid);
            a32_add_rr(&j->cb, A32_R9, A32_HEAP, A32_R8);
            a32_add_signed(&j->cb, A32_R9, A32_R9, fd.offset);
            emit_store_typed_field(j, fd.kind, A32_R9, A32_R0, A32_R1);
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
            load_vslot32(j, &len_s, A32_R2);
            a32_mov_rr(&j->cb, A32_R0, A32_VM);
            a32_mov_imm32(&j->cb, A32_R1, ctid);
            a32_mov_rr(&j->cb, A32_R3, A32_GC_SP);
            emit_call_stub(j, NW_STUB_ARRAY_ALLOC);
            if (sub == 6) {
                VSlot init_s = pop_typed(j, ct->size_bytes == NW_VAL_REF);
                a32_mov_rr(&j->cb, A32_R8, A32_R0); /* callee-saved across nw_hlp_array_fill! */
                if (is_wide((uint8_t)ct->size_bytes)) {
                    load_vslot64(j, &init_s, A32_R2, A32_R3);
                } else {
                    load_vslot32(j, &init_s, A32_R2);
                    a32_mov_imm8_cc(&j->cb, A32_AL, A32_R3, 0);
                }
                a32_add_rr(&j->cb, A32_R9, A32_HEAP, A32_R8);
                a32_ldr(&j->cb, A32_R9, A32_R9, 4); /* len */
                a32_mov_imm32(&j->cb, A32_R10, ctid);
                /* nw_hlp_array_fill(vm [r0], arr_ref [r1], idx=0 [r2], r3 pad, val [sp+0..7], len [sp+8], tid [sp+12]) */
                a32_sub_imm8(&j->cb, A32_SP, A32_SP, 16);
                a32_str(&j->cb, A32_R2, A32_SP, 0);
                a32_str(&j->cb, A32_R3, A32_SP, 4);
                a32_str(&j->cb, A32_R9, A32_SP, 8);
                a32_str(&j->cb, A32_R10, A32_SP, 12);
                a32_mov_rr(&j->cb, A32_R0, A32_VM);
                a32_mov_rr(&j->cb, A32_R1, A32_R8);
                a32_mov_imm8_cc(&j->cb, A32_AL, A32_R2, 0);
                emit_call_stub(j, NW_STUB_ARRAY_FILL);
                a32_add_imm8(&j->cb, A32_SP, A32_SP, 16);
                a32_mov_rr(&j->cb, A32_R0, A32_R8);
            }
            push_reg(j, NW_VAL_REF, A32_R0, A32_R1);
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
            a32_mov_rr(&j->cb, A32_R0, A32_VM);
            a32_mov_imm32(&j->cb, A32_R1, ctid);
            a32_mov_imm32(&j->cb, A32_R2, alen);
            a32_mov_rr(&j->cb, A32_R3, A32_GC_SP);
            emit_call_stub(j, NW_STUB_ARRAY_ALLOC);
            a32_mov_rr(&j->cb, A32_R8, A32_R0);
            a32_add_rr(&j->cb, A32_R9, A32_HEAP, A32_R8);
            for (uint32_t i = 0; i < alen; i++) {
                load_vslot(j, &j->vs[base_sp + i], A32_R0, A32_R1);
                a32_add_signed(&j->cb, A32_R2, A32_R9, (int32_t)(NW_OBJ_HDR_BYTES + i * ct->count));
                emit_store_typed_field(j, (uint8_t)ct->size_bytes, A32_R2, A32_R0, A32_R1);
            }
            while (j->sp > base_sp) (void)pop_vs(j);
            push_reg(j, NW_VAL_REF, A32_R8, A32_R1);
            return;
        }
        case 9: {
            uint32_t ltid = j_uleb32(j), didx = j_uleb32(j);
            uint32_t ctid = j_type_id(j, ltid, NW_TYPE_ARRAY);
            if (j->err || j->vm->types[ctid].size_bytes == NW_VAL_REF) { j->err = 1; return; }
            VSlot len_s = pop_scalar(j), off_s = pop_scalar(j);
            if (j->err) return;
            emit_sync_gc_sp(j);
            /* nw_gc_alloc_array_data(vm [r0], mod [r1], ctid [r2], didx [r3], off [sp+0], len [sp+4], gc_sp [sp+8]) */
            a32_sub_imm8(&j->cb, A32_SP, A32_SP, 16);
            load_vslot32(j, &off_s, A32_R8);
            load_vslot32(j, &len_s, A32_R9);
            a32_str(&j->cb, A32_R8, A32_SP, 0);
            a32_str(&j->cb, A32_R9, A32_SP, 4);
            a32_str(&j->cb, A32_GC_SP, A32_SP, 8);
            a32_mov_rr(&j->cb, A32_R0, A32_VM);
            a32_mov_imm32(&j->cb, A32_R1, j->vm->funcs[j->func_id].mod_id);
            a32_mov_imm32(&j->cb, A32_R2, ctid);
            a32_mov_imm32(&j->cb, A32_R3, didx);
            emit_call_stub(j, NW_STUB_ARRAY_DATA);
            a32_add_imm8(&j->cb, A32_SP, A32_SP, 16);
            push_reg(j, NW_VAL_REF, A32_R0, A32_R1);
            return;
        }
        case 11: case 12: case 13: {
            uint32_t ltid = j_uleb32(j);
            uint32_t ctid = j_type_id(j, ltid, NW_TYPE_ARRAY);
            if (j->err) return;
            const NwCanonType *ct = &j->vm->types[ctid];
            VSlot idx_s = pop_scalar(j), arr_s = pop_ref(j);
            if (j->err) return;
            flush_r0(j);
            load_pair32(j, &arr_s, A32_R8, &idx_s, A32_R9);
            emit_check_obj_type(j, A32_R8, ctid);
            a32_add_rr(&j->cb, A32_R10, A32_HEAP, A32_R8);
            a32_ldr(&j->cb, A32_R2, A32_R10, 4);
            a32_cmp_rr(&j->cb, A32_R9, A32_R2);
            emit_bcond_stub(j, A32_HS, NW_STUB_TRAP_OOB_ARR);
            a32_add_imm8(&j->cb, A32_R10, A32_R10, NW_OBJ_HDR_BYTES);
            uint32_t sh = ct->count == 1 ? 0 : (ct->count == 2 ? 1 : (ct->count == 4 ? 2 : 3));
            a32_add_rr_lsl(&j->cb, A32_R10, A32_R10, A32_R9, sh);
            uint8_t rk = NW_VAL_I32;
            emit_load_typed_field(j, (uint8_t)ct->size_bytes, sub == 12, A32_R0, A32_R1, A32_R10, &rk);
            push_reg(j, rk, A32_R0, A32_R1);
            return;
        }
        case 14: {
            uint32_t ltid = j_uleb32(j);
            uint32_t ctid = j_type_id(j, ltid, NW_TYPE_ARRAY);
            if (j->err) return;
            const NwCanonType *ct = &j->vm->types[ctid];
            flush_r0(j);
            VSlot val_s = pop_typed(j, ct->size_bytes == NW_VAL_REF);
            VSlot idx_s = pop_scalar(j), arr_s = pop_ref(j);
            if (j->err) return;
            load_vslot32(j, &arr_s, A32_R8);
            emit_check_obj_type(j, A32_R8, ctid);
            load_vslot32(j, &idx_s, A32_R9);
            a32_add_rr(&j->cb, A32_R10, A32_HEAP, A32_R8);
            a32_ldr(&j->cb, A32_R2, A32_R10, 4);
            a32_cmp_rr(&j->cb, A32_R9, A32_R2);
            emit_bcond_stub(j, A32_HS, NW_STUB_TRAP_OOB_ARR);
            a32_add_imm8(&j->cb, A32_R10, A32_R10, NW_OBJ_HDR_BYTES);
            uint32_t sh = ct->count == 1 ? 0 : (ct->count == 2 ? 1 : (ct->count == 4 ? 2 : 3));
            a32_add_rr_lsl(&j->cb, A32_R10, A32_R10, A32_R9, sh);
            load_vslot(j, &val_s, A32_R0, A32_R1);
            emit_store_typed_field(j, (uint8_t)ct->size_bytes, A32_R10, A32_R0, A32_R1);
            return;
        }
        case 15: {
            VSlot arr_s = pop_ref(j);
            if (j->err) return;
            flush_r0(j);
            load_vslot32(j, &arr_s, A32_R1);
            a32_mov_rr(&j->cb, A32_R0, A32_VM);
            emit_call_stub(j, NW_STUB_ARRAY_LEN);
            push_reg(j, NW_VAL_I32, A32_R0, A32_R1);
            return;
        }
        case 16: {
            uint32_t ltid = j_uleb32(j);
            uint32_t ctid = j_type_id(j, ltid, NW_TYPE_ARRAY);
            if (j->err) return;
            const NwCanonType *ct = &j->vm->types[ctid];
            flush_r0(j);
            VSlot l = pop_scalar(j), v = pop_typed(j, ct->size_bytes == NW_VAL_REF);
            VSlot idx = pop_scalar(j), arr = pop_ref(j);
            if (j->err) return;
            /* nw_hlp_array_fill(vm [r0], arr [r1], idx [r2], r3 pad, val [sp+0..7], len [sp+8], tid [sp+12]) */
            a32_sub_imm8(&j->cb, A32_SP, A32_SP, 16);
            if (is_wide((uint8_t)ct->size_bytes)) {
                load_vslot64(j, &v, A32_R8, A32_R9);
            } else {
                load_vslot32(j, &v, A32_R8);
                a32_mov_imm8_cc(&j->cb, A32_AL, A32_R9, 0);
            }
            a32_str(&j->cb, A32_R8, A32_SP, 0);
            a32_str(&j->cb, A32_R9, A32_SP, 4);
            load_vslot32(j, &l, A32_R8);
            a32_str(&j->cb, A32_R8, A32_SP, 8);
            a32_mov_imm32(&j->cb, A32_R8, ctid);
            a32_str(&j->cb, A32_R8, A32_SP, 12);
            load_vslot32(j, &arr, A32_R1);
            load_vslot32(j, &idx, A32_R2);
            a32_mov_rr(&j->cb, A32_R0, A32_VM);
            emit_call_stub(j, NW_STUB_ARRAY_FILL);
            a32_add_imm8(&j->cb, A32_SP, A32_SP, 16);
            return;
        }
        case 17: {
            uint32_t dlt = j_uleb32(j), slt = j_uleb32(j);
            uint32_t dct = j_type_id(j, dlt, NW_TYPE_ARRAY);
            uint32_t sct = j_type_id(j, slt, NW_TYPE_ARRAY);
            if (j->err || j->vm->types[dct].size_bytes != j->vm->types[sct].size_bytes ||
                j->vm->types[dct].count != j->vm->types[sct].count) { j->err = 1; return; }
            flush_r0(j);
            VSlot len = pop_scalar(j), si = pop_scalar(j), sr = pop_ref(j), di = pop_scalar(j), dr = pop_ref(j);
            if (j->err) return;
            /* nw_hlp_array_copy(vm [r0], dr [r1], di [r2], sr [r3], si [sp+0], len [sp+4], dct [sp+8]) */
            a32_sub_imm8(&j->cb, A32_SP, A32_SP, 16);
            load_vslot32(j, &si, A32_R8);
            load_vslot32(j, &len, A32_R9);
            a32_mov_imm32(&j->cb, A32_R10, dct);
            a32_str(&j->cb, A32_R8, A32_SP, 0);
            a32_str(&j->cb, A32_R9, A32_SP, 4);
            a32_str(&j->cb, A32_R10, A32_SP, 8);
            load_vslot32(j, &dr, A32_R1);
            load_vslot32(j, &di, A32_R2);
            load_vslot32(j, &sr, A32_R3);
            a32_mov_rr(&j->cb, A32_R0, A32_VM);
            emit_call_stub(j, NW_STUB_ARRAY_COPY);
            a32_add_imm8(&j->cb, A32_SP, A32_SP, 16);
            return;
        }
        case 20: case 21: {
            int32_t ht = j_sleb32(j);
            VSlot r = pop_ref(j);
            if (j->err) return;
            flush_r0(j);
            load_vslot32(j, &r, A32_R1);
            emit_ref_test_code(j, ht, sub == 21, A32_R1, A32_R0);
            push_reg(j, NW_VAL_I32, A32_R0, A32_R1); return;
        }
        case 22: case 23: {
            int32_t ht = j_sleb32(j);
            int32_t target_ht = j_heap_type(j, ht);
            VSlot r = pop_ref(j);
            if (j->err) return;
            flush_r0(j);
            load_vslot32(j, &r, A32_R1);
            a32_mov_imm32(&j->cb, A32_R2, (uint32_t)target_ht);
            a32_mov_imm32(&j->cb, A32_R3, sub == 23 ? 1u : 0u);
            emit_call_stub(j, NW_STUB_REF_CAST);
            push_reg(j, NW_VAL_REF, A32_R0, A32_R1); return;
        }
        case 24: case 25: {
            if (j->pos >= j->end) { j->err = 1; return; }
            uint8_t flags = j->code[j->pos++];
            uint32_t label = j_uleb32(j); (void)j_sleb32(j); int32_t ht2 = j_sleb32(j);
            if (j->err || flags > 3u) { j->err = 1; return; }
            VSlot r = pop_ref(j);
            if (j->err) return;
            flush_r0(j);
            load_vslot32(j, &r, A32_R8); /* preserved across NW_STUB_REF_TEST! */
            emit_ref_test_code(j, ht2, (flags & 2u) != 0, A32_R8, A32_R9);
            push_reg(j, NW_VAL_REF, A32_R8, A32_R1);
            flush_r0(j);
            a32_cmp_imm8(&j->cb, A32_R9, 0);
            size_t skip = a32_bcond(&j->cb, sub == 24 ? A32_EQ : A32_NE);
            emit_branch_to(j, label, 0);
            a32_patch_b(&j->cb, skip, j->cb.len); return;
        }
        case 26: case 27: {
            VSlot top = peek_vs(j);
            if (j->err || top.kind != NW_VAL_REF) { j->err = 1; return; }
            return;
        }
        case 28: {
            VSlot v = pop_scalar(j);
            if (j->err) return;
            flush_r0(j);
            load_vslot32(j, &v, A32_R8);
            a32_lsl_imm(&j->cb, A32_R8, A32_R8, 1);
            a32_orr_imm8(&j->cb, A32_R0, A32_R8, 1);
            push_reg(j, NW_VAL_REF, A32_R0, A32_R1); return;
        }
        case 29: case 30: {
            VSlot r = pop_ref(j);
            if (j->err) return;
            flush_r0(j);
            load_vslot32(j, &r, A32_R8);
            a32_cmp_imm8(&j->cb, A32_R8, 0);
            emit_bcond_stub(j, A32_EQ, NW_STUB_TRAP_NULL_REF);
            a32_tst_imm8(&j->cb, A32_R8, 1);
            emit_bcond_stub(j, A32_EQ, NW_STUB_TRAP_BAD_CAST);
            if (sub == 29) a32_asr_imm(&j->cb, A32_R0, A32_R8, 1);
            else a32_lsr_imm(&j->cb, A32_R0, A32_R8, 1);
            push_reg(j, NW_VAL_I32, A32_R0, A32_R1); return;
        }
        default: j->err = 1; return;
    }
}

/* ---------- Misc (0xFC) ---------- */

static void emit_misc_op(Jit *j) {
    uint32_t sub = j_uleb32(j);
    if (j->err) return;
    switch (sub) {
        case 0: emit_hlp_u32_to_u32(j, NW_VAL_I32, (void *)nw_hlp_i32_trunc_sat_f32_s); return;
        case 1: emit_hlp_u32_to_u32(j, NW_VAL_I32, (void *)nw_hlp_i32_trunc_sat_f32_u); return;
        case 2: emit_hlp_u64_to_u32(j, NW_VAL_I32, (void *)nw_hlp_i32_trunc_sat_f64_s); return;
        case 3: emit_hlp_u64_to_u32(j, NW_VAL_I32, (void *)nw_hlp_i32_trunc_sat_f64_u); return;
        case 4: emit_hlp_u32_to_u64(j, NW_VAL_I64, (void *)nw_hlp_i64_trunc_sat_f32_s); return;
        case 5: emit_hlp_u32_to_u64(j, NW_VAL_I64, (void *)nw_hlp_i64_trunc_sat_f32_u); return;
        case 6: emit_hlp_u64_to_u64(j, NW_VAL_I64, (void *)nw_hlp_i64_trunc_sat_f64_s); return;
        case 7: emit_hlp_u64_to_u64(j, NW_VAL_I64, (void *)nw_hlp_i64_trunc_sat_f64_u); return;
        case 8: {
            uint32_t didx = j_uleb32(j);
            if (j->err || j->pos >= j->end || j->code[j->pos++] != 0) { j->err = 1; return; }
            flush_r0(j); VSlot l = pop_scalar(j), s = pop_scalar(j), d = pop_scalar(j);
            if (j->err) return;
            /* nw_hlp_mem_init(vm [r0], mod [r1], didx [r2], dst [r3], src [sp+0], len [sp+4]) */
            a32_sub_imm8(&j->cb, A32_SP, A32_SP, 8);
            load_vslot32(j, &s, A32_R8);
            load_vslot32(j, &l, A32_R9);
            a32_str(&j->cb, A32_R8, A32_SP, 0);
            a32_str(&j->cb, A32_R9, A32_SP, 4);
            load_vslot32(j, &d, A32_R3);
            a32_mov_rr(&j->cb, A32_R0, A32_VM);
            a32_mov_imm32(&j->cb, A32_R1, j->vm->funcs[j->func_id].mod_id);
            a32_mov_imm32(&j->cb, A32_R2, didx);
            a32_call_abs(&j->cb, (void *)nw_hlp_mem_init);
            a32_add_imm8(&j->cb, A32_SP, A32_SP, 8);
            return;
        }
        case 9: {
            uint32_t didx = j_uleb32(j);
            if (j->err) return;
            flush_r0(j);
            a32_mov_rr(&j->cb, A32_R0, A32_VM);
            a32_mov_imm32(&j->cb, A32_R1, j->vm->funcs[j->func_id].mod_id);
            a32_mov_imm32(&j->cb, A32_R2, didx);
            a32_call_abs(&j->cb, (void *)nw_hlp_data_drop);
            return;
        }
        case 10: {
            if (j->pos + 2 > j->end || j->code[j->pos] != 0 || j->code[j->pos + 1] != 0) { j->err = 1; return; }
            j->pos += 2;
            flush_r0(j); VSlot l = pop_scalar(j), s = pop_scalar(j), d = pop_scalar(j);
            if (j->err) return;
            load_vslot32(j, &d, A32_R1);
            load_vslot32(j, &s, A32_R2);
            load_vslot32(j, &l, A32_R3);
            a32_mov_rr(&j->cb, A32_R0, A32_VM);
            a32_call_abs(&j->cb, (void *)nw_hlp_mem_copy);
            return;
        }
        case 11: {
            if (j->pos >= j->end || j->code[j->pos++] != 0) { j->err = 1; return; }
            flush_r0(j); VSlot l = pop_scalar(j), v = pop_scalar(j), d = pop_scalar(j);
            if (j->err) return;
            load_vslot32(j, &d, A32_R1);
            load_vslot32(j, &v, A32_R2);
            load_vslot32(j, &l, A32_R3);
            a32_mov_rr(&j->cb, A32_R0, A32_VM);
            a32_call_abs(&j->cb, (void *)nw_hlp_mem_fill);
            return;
        }
        case 16: {
            uint32_t tidx = j_uleb32(j);
            if (j->err || tidx != 0) { j->err = 1; return; }
            flush_r0(j);
            a32_ldr(&j->cb, A32_R0, A32_VM, (int32_t)offsetof(NwVM, table_size));
            push_reg(j, NW_VAL_I32, A32_R0, A32_R1);
            return;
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
            add_br_patch(cur, a32_b(&j->cb));
        }
        if (!parent_unreach) a32_patch_b(&j->cb, cur->if_false_patch, j->cb.len);
        j->sp = cur->entry_sp; j->r0_idx = -1;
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
                a32_ldr(&j->cb, A32_R9, A32_VM, (int32_t)offsetof(NwVM, exn_sp));
                a32_sub_imm8(&j->cb, A32_R9, A32_R9, 1);
                a32_str(&j->cb, A32_R9, A32_VM, (int32_t)offsetof(NwVM, exn_sp));
            }
            if (b.res_kind != NW_VAL_VOID) {
                VSlot v = pop_typed(j, b.res_kind == NW_VAL_REF);
                if (j->err) { free(b.br_patches); j->ctrl[cidx].br_patches = NULL; return; }
                if (b.kind == CTRL_FUNC) {
                    load_vslot(j, &v, A32_R0, A32_R1);
                    if (!is_wide(b.res_kind)) a32_mov_imm8_cc(&j->cb, A32_AL, A32_R1, 0);
                } else {
                    CtrlBlock tmp = b; tmp.kind = CTRL_BLOCK;
                    store_block_result(j, &tmp, &v);
                }
            }
            if (j->sp != b.entry_sp) { free(b.br_patches); j->ctrl[cidx].br_patches = NULL; j->err = 1; return; }
        }
        if (b.kind == CTRL_IF && !b.has_else && !parent_unreach) a32_patch_b(&j->cb, b.if_false_patch, j->cb.len);
        for (uint32_t i = 0; i < b.br_count; i++) a32_patch_b(&j->cb, b.br_patches[i], j->cb.len);
        free(b.br_patches);

        for (uint32_t i = 0; i < j->pad_count; i++) {
            if (j->pads[i].target_ctrl_idx == cidx && !j->pads[i].has_target) {
                j->pads[i].target_idx = (b.kind == CTRL_LOOP) ? b.loop_idx : j->cb.len;
                j->pads[i].has_target = 1;
            }
        }

        j->ctrl_sp--; j->sp = b.entry_sp; j->r0_idx = -1;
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
            if (cond.loc == VLOC_R0) {
                a32_mov_rr(&j->cb, A32_R8, A32_R0);
                flush_all_locals(j);
            } else {
                flush_all_locals(j);
                load_vslot32(j, &cond, A32_R8);
            }
            a32_cmp_imm8(&j->cb, A32_R8, 0);
            size_t fp = a32_bcond(&j->cb, A32_EQ);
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
            /* nw_hlp_push_exn_frame(vm [r0], r1 pad, s_rbp [r2,r3], s_rsp [sp+0..7], s_gcb [sp+8], cl [sp+12], cnt_base [sp+16..23]) */
            a32_mov_rr(&j->cb, A32_R8, A32_SP); /* capture normal function SP BEFORE reserving stack args! */
            a32_sub_imm8(&j->cb, A32_SP, A32_SP, 24);
            a32_mov_imm8_cc(&j->cb, A32_AL, A32_R9, 0);
            a32_str(&j->cb, A32_R8, A32_SP, 0);
            a32_str(&j->cb, A32_R9, A32_SP, 4);
            a32_str(&j->cb, A32_GC_BASE, A32_SP, 8);
            a32_mov_imm32(&j->cb, A32_R10, (uint32_t)(uintptr_t)clauses);
            a32_str(&j->cb, A32_R10, A32_SP, 12);
            a32_ldr(&j->cb, A32_R10, A32_FP, -12); /* fn_exn_base -> lo 32 bits */
            a32_str(&j->cb, A32_R10, A32_SP, 16);
            a32_mov_imm32(&j->cb, A32_R10, nc);    /* clause_count -> hi 32 bits */
            a32_str(&j->cb, A32_R10, A32_SP, 20);
            a32_mov_rr(&j->cb, A32_R0, A32_VM);
            a32_mov_rr(&j->cb, A32_R2, A32_FP);
            a32_mov_imm8_cc(&j->cb, A32_AL, A32_R3, 0);
            emit_call_stub(j, NW_STUB_PUSH_EXN);
            a32_add_imm8(&j->cb, A32_SP, A32_SP, 24);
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
            if (tt->count > 0) load_vslot32(j, &pl, A32_R2); else a32_mov_imm8_cc(&j->cb, A32_AL, A32_R2, NW_REF_NULL);
            a32_mov_rr(&j->cb, A32_R0, A32_VM);
            a32_mov_imm32(&j->cb, A32_R1, gtid);
            a32_mov_rr(&j->cb, A32_R3, A32_GC_SP);
            emit_call_stub(j, NW_STUB_THROW);
            cur->unreachable = 1; return;
        }
        case 0x0A: {
            VSlot exn = pop_ref(j);
            if (j->err) return;
            flush_r0(j);
            load_vslot32(j, &exn, A32_R1);
            a32_mov_rr(&j->cb, A32_R0, A32_VM);
            emit_call_stub(j, NW_STUB_THROW_REF);
            cur->unreachable = 1; return;
        }
        case 0x0C: { uint32_t lbl = j_uleb32(j); if (j->err) return; emit_branch_to(j, lbl, 1); cur->unreachable = 1; return; }
        case 0x0D: {
            uint32_t lbl = j_uleb32(j);
            VSlot cond = pop_scalar(j);
            if (j->err) return;
            if (cond.loc == VLOC_R0) {
                a32_cmp_imm8(&j->cb, A32_R0, 0);
            } else {
                flush_r0(j);
                load_vslot32(j, &cond, A32_R8);
                a32_cmp_imm8(&j->cb, A32_R8, 0);
            }
            size_t skip = a32_bcond(&j->cb, A32_EQ);
            emit_branch_to(j, lbl, 0);
            a32_patch_b(&j->cb, skip, j->cb.len);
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
            flush_r0(j);
            load_vslot32(j, &idx, A32_R8);
            if (n < 8) {
                for (uint32_t i = 0; i < n && !j->err; i++) {
                    a32_cmp_imm8(&j->cb, A32_R8, (uint8_t)i);
                    size_t nx = a32_bcond(&j->cb, A32_NE);
                    emit_branch_to(j, lbls[i], 0);
                    a32_patch_b(&j->cb, nx, j->cb.len);
                }
                if (!j->err) emit_branch_to(j, lbls[n], 1);
            } else {
                /* Compact O(1) 4-byte-per-entry PC-relative jump table */
                a32_mov_imm32(&j->cb, A32_R9, n);
                a32_cmp_rr(&j->cb, A32_R8, A32_R9);
                size_t def_j = a32_bcond(&j->cb, A32_HS);
                a32_add_imm8(&j->cb, A32_R10, A32_PC, 8); /* pc = cur + 8, + 8 = cur + 16 = tbl_start */
                a32_ldr_idx(&j->cb, A32_IP, A32_R10, A32_R8, 2);
                a32_add_rr(&j->cb, A32_IP, A32_R10, A32_IP);
                a32_bx(&j->cb, A32_IP);
                size_t tbl_start = j->cb.len;
                for (uint32_t i = 0; i < n; i++) a32_emit(&j->cb, 0);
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
                a32_patch_b(&j->cb, def_j, j->cb.len);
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
            flush_r0(j);
            VSlot cond = pop_scalar(j), v2 = pop_vs(j), v1 = pop_vs(j);
            if (j->err || (v1.kind == NW_VAL_REF) != (v2.kind == NW_VAL_REF)) { j->err = 1; return; }
            load_vslot32(j, &cond, A32_R10);
            load_vslot(j, &v1, A32_R8, A32_R9);
            load_vslot(j, &v2, A32_R2, A32_R3);
            a32_cmp_imm8(&j->cb, A32_R10, 0);
            a32_mov_rr(&j->cb, A32_R0, A32_R2);
            a32_mov_rr_cc(&j->cb, A32_NE, A32_R0, A32_R8);
            if (is_wide(v1.kind)) {
                a32_mov_rr(&j->cb, A32_R1, A32_R3);
                a32_mov_rr_cc(&j->cb, A32_NE, A32_R1, A32_R9);
            }
            push_reg(j, v1.kind, A32_R0, A32_R1); return;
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
            if (op == 0x21 && v.loc == VLOC_R0) {
                int need_fl = 0;
                for (uint32_t i = 0; i < j->sp; i++) if (j->vs[i].loc == VLOC_LOCAL && j->vs[i].slot == li) need_fl = 1;
                if (need_fl) {
                    a32_mov_rr(&j->cb, A32_R8, A32_R0);
                    if (is_wide(lm.kind)) a32_mov_rr(&j->cb, A32_R9, A32_R1);
                    flush_local_refs(j, li);
                    if (lm.kind == NW_VAL_REF) a32_str(&j->cb, A32_R8, A32_GC_BASE, (int32_t)(lm.slot * 4u));
                    else if (is_wide(lm.kind)) a32_str64(&j->cb, A32_R8, A32_R9, A32_FP, scalar_off(lm.slot));
                    else a32_str(&j->cb, A32_R8, A32_FP, scalar_off(lm.slot));
                } else {
                    if (lm.kind == NW_VAL_REF) a32_str(&j->cb, A32_R0, A32_GC_BASE, (int32_t)(lm.slot * 4u));
                    else if (is_wide(lm.kind)) a32_str64(&j->cb, A32_R0, A32_R1, A32_FP, scalar_off(lm.slot));
                    else a32_str(&j->cb, A32_R0, A32_FP, scalar_off(lm.slot));
                }
                return;
            }
            flush_r0(j);
            flush_local_refs(j, li);
            VSlot src_v = (op == 0x22) ? j->vs[j->sp - 1u] : v;
            if (lm.kind == NW_VAL_REF) {
                load_vslot32(j, &src_v, A32_R8);
                a32_str(&j->cb, A32_R8, A32_GC_BASE, (int32_t)(lm.slot * 4u));
            } else if (is_wide(lm.kind)) {
                load_vslot64(j, &src_v, A32_R8, A32_R9);
                a32_str64(&j->cb, A32_R8, A32_R9, A32_FP, scalar_off(lm.slot));
            } else {
                load_vslot32(j, &src_v, A32_R8);
                a32_str(&j->cb, A32_R8, A32_FP, scalar_off(lm.slot));
            }
            return;
        }
        case 0x23: {
            uint32_t gi = j_uleb32(j);
            if (j->err || gi >= j->mod->global_count) { j->err = 1; return; }
            uint32_t ggid = j->mod->global_map[gi];
            NwGlobalMeta gm = j->vm->global_metas[ggid];
            flush_r0(j);
            a32_ldr(&j->cb, A32_R8, A32_VM, (int32_t)offsetof(NwVM, globals));
            if (is_wide(gm.kind)) a32_ldr64(&j->cb, A32_R0, A32_R1, A32_R8, (int32_t)(ggid * 8u));
            else a32_ldr(&j->cb, A32_R0, A32_R8, (int32_t)(ggid * 8u));
            if (gm.flags & 2u) {
                a32_cmp_imm8(&j->cb, A32_R0, 0);
                size_t ready = a32_bcond(&j->cb, A32_NE);
                emit_sync_gc_sp(j);
                a32_mov_imm32(&j->cb, A32_R1, ggid);
                emit_call_stub(j, NW_STUB_LAZY_GLOBAL);
                a32_patch_b(&j->cb, ready, j->cb.len);
            }
            push_reg(j, gm.kind, A32_R0, A32_R1);
            return;
        }
        case 0x24: {
            uint32_t gi = j_uleb32(j);
            if (j->err || gi >= j->mod->global_count) { j->err = 1; return; }
            uint32_t ggid = j->mod->global_map[gi];
            NwGlobalMeta gm = j->vm->global_metas[ggid];
            VSlot v = pop_typed(j, gm.kind == NW_VAL_REF);
            if (j->err) return;
            flush_r0(j);
            if (is_wide(gm.kind)) {
                load_vslot64(j, &v, A32_R8, A32_R9);
            } else {
                load_vslot32(j, &v, A32_R8);
                a32_mov_imm8_cc(&j->cb, A32_AL, A32_R9, 0);
            }
            a32_ldr(&j->cb, A32_R10, A32_VM, (int32_t)offsetof(NwVM, globals));
            a32_str64(&j->cb, A32_R8, A32_R9, A32_R10, (int32_t)(ggid * 8u));
            return;
        }
        case 0x25: {
            uint32_t tidx = j_uleb32(j);
            if (j->err || tidx != 0) { j->err = 1; return; }
            VSlot idx = pop_scalar(j);
            if (j->err) return;
            flush_r0(j);
            load_vslot32(j, &idx, A32_R8);
            a32_ldr(&j->cb, A32_R9, A32_VM, (int32_t)offsetof(NwVM, table_size));
            a32_cmp_rr(&j->cb, A32_R8, A32_R9);
            emit_bcond_stub(j, A32_HS, NW_STUB_TRAP_OOB_ARR);
            a32_ldr(&j->cb, A32_R9, A32_VM, (int32_t)offsetof(NwVM, table_funcs));
            a32_ldr_idx(&j->cb, A32_R0, A32_R9, A32_R8, 2);
            push_reg(j, NW_VAL_REF, A32_R0, A32_R1); return;
        }
        case 0x26: {
            uint32_t tidx = j_uleb32(j);
            if (j->err || tidx != 0) { j->err = 1; return; }
            VSlot val = pop_ref(j), idx = pop_scalar(j);
            if (j->err) return;
            flush_r0(j);
            load_pair32(j, &idx, A32_R1, &val, A32_R2);
            a32_mov_rr(&j->cb, A32_R0, A32_VM);
            emit_call_stub(j, NW_STUB_TABLE_SET); return;
        }
        case 0x3F: {
            if (j->pos >= j->end || j->code[j->pos++] != 0) { j->err = 1; return; }
            flush_r0(j);
            a32_ldr(&j->cb, A32_R0, A32_VM, (int32_t)offsetof(NwVM, mem_size));
            a32_ldr(&j->cb, A32_R1, A32_VM, (int32_t)offsetof(NwVM, mem_size) + 4);
            a32_lsr_imm(&j->cb, A32_R0, A32_R0, 16);
            a32_lsl_imm(&j->cb, A32_R1, A32_R1, 16);
            a32_orr_rr(&j->cb, A32_R0, A32_R0, A32_R1);
            push_reg(j, NW_VAL_I32, A32_R0, A32_R1); return;
        }
        case 0x40: {
            if (j->pos >= j->end || j->code[j->pos++] != 0) { j->err = 1; return; }
            VSlot d = pop_scalar(j);
            if (j->err) return;
            flush_r0(j);
            load_vslot32(j, &d, A32_R1);
            a32_mov_rr(&j->cb, A32_R0, A32_VM);
            a32_call_abs(&j->cb, (void *)nw_mem_grow);
            push_reg(j, NW_VAL_I32, A32_R0, A32_R1); return;
        }
        case 0x41: push_vs(j, (VSlot){ NW_VAL_I32, VLOC_IMM, 0, (uint32_t)j_sleb32(j) }); return;
        case 0x42: push_vs(j, (VSlot){ NW_VAL_I64, VLOC_IMM, 0, (uint64_t)j_sleb64(j) }); return;
        case 0x43: { uint32_t v = 0; if (j->pos + 4 > j->end) { j->err = 1; return; } memcpy(&v, j->code + j->pos, 4); j->pos += 4; push_vs(j, (VSlot){ NW_VAL_F32, VLOC_IMM, 0, v }); return; }
        case 0x44: { uint64_t v = 0; if (j->pos + 8 > j->end) { j->err = 1; return; } memcpy(&v, j->code + j->pos, 8); j->pos += 8; push_vs(j, (VSlot){ NW_VAL_F64, VLOC_IMM, 0, v }); return; }
        case 0xD0: (void)j_sleb32(j); push_vs(j, (VSlot){ NW_VAL_REF, VLOC_IMM, 0, NW_REF_NULL }); return;
        case 0xD1: {
            VSlot r = pop_ref(j);
            if (j->err) return;
            flush_r0(j);
            load_vslot32(j, &r, A32_R8);
            a32_cmp_imm8(&j->cb, A32_R8, 0);
            a32_cset(&j->cb, A32_R0, A32_EQ);
            push_reg(j, NW_VAL_I32, A32_R0, A32_R1); return;
        }
        case 0xD2: { uint32_t lfi = j_uleb32(j); if (j->err || lfi >= j->mod->func_count) { j->err = 1; return; } push_vs(j, (VSlot){ NW_VAL_REF, VLOC_IMM, 0, NW_MAKE_FUNC(j->mod->func_map[lfi]) }); return; }
        case 0xD3: {
            VSlot b = pop_ref(j), a = pop_ref(j);
            if (j->err) return;
            flush_r0(j);
            load_pair32(j, &a, A32_R8, &b, A32_R2);
            a32_cmp_rr(&j->cb, A32_R8, A32_R2);
            a32_cset(&j->cb, A32_R0, A32_EQ);
            push_reg(j, NW_VAL_I32, A32_R0, A32_R1); return;
        }
        case 0xD4: {
            VSlot r = pop_ref(j);
            if (j->err) return;
            flush_r0(j);
            load_vslot32(j, &r, A32_R0);
            a32_cmp_imm8(&j->cb, A32_R0, 0);
            emit_bcond_stub(j, A32_EQ, NW_STUB_TRAP_NULL_REF);
            push_reg(j, NW_VAL_REF, A32_R0, A32_R1); return;
        }
        case 0xD5: {
            uint32_t lbl = j_uleb32(j);
            VSlot r = pop_ref(j);
            if (j->err) return;
            flush_r0(j);
            load_vslot32(j, &r, A32_R8);
            a32_cmp_imm8(&j->cb, A32_R8, 0);
            size_t nn = a32_bcond(&j->cb, A32_NE);
            emit_branch_to(j, lbl, 0);
            a32_patch_b(&j->cb, nn, j->cb.len);
            push_reg(j, NW_VAL_REF, A32_R8, A32_R1); return;
        }
        case 0xD6: {
            uint32_t lbl = j_uleb32(j);
            flush_r0(j);
            VSlot r = peek_vs(j);
            if (j->err || r.kind != NW_VAL_REF) { j->err = 1; return; }
            load_vslot32(j, &r, A32_R8);
            a32_cmp_imm8(&j->cb, A32_R8, 0);
            size_t iz = a32_bcond(&j->cb, A32_EQ);
            emit_branch_to(j, lbl, 0);
            a32_patch_b(&j->cb, iz, j->cb.len);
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
        nw_set_error(vm, "ARM32 JIT invalid func_id %u", func_id);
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
    j.r0_idx = -1;

    uint32_t n_groups = j_uleb32(&j), n_params = ft->count;
    const uint8_t *pkinds = &vm->sig_bytes[ft->data_off];
    uint32_t lcap = n_params + 32;
    j.locals = (LocalMap *)malloc(lcap * sizeof(LocalMap));
    if (!j.locals) {
        vm->trap_code = NW_TRAP_OOM;
        nw_set_error(vm, "ARM32 JIT OOM allocating locals");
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
        nw_set_error(vm, "ARM32 JIT invalid local group count func %u", func_id);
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

    /* Function Prologue:
     *   [fp + 0] = saved fp, [fp + 4] = saved lr, [fp + 8..] = overflow scalar args
     *   [fp - 4] = new fn_gc_base (reloaded by unwind_stub)
     *   [fp - 8] = caller saved fn_gc_base
     *   [fp - 12] = fn_exn_base (when 0x1F try_table present)
     *   [fp - 16] = alignment padding
     *   [fp - 24 - slot*8] = 8-byte-aligned scalar slots
     */
    a32_push(&j.cb, (1u << A32_FP) | (1u << A32_LR));
    a32_mov_rr(&j.cb, A32_FP, A32_SP);
    size_t frame_sz_idx = j.cb.len;
    a32_movw(&j.cb, A32_IP, 0);
    a32_movt(&j.cb, A32_IP, 0);
    a32_sub_rr(&j.cb, A32_SP, A32_SP, A32_IP);

    a32_str(&j.cb, A32_GC_BASE, A32_FP, -8);
    a32_add_signed(&j.cb, A32_GC_BASE, A32_GC_SP, -(int32_t)(j.n_ref_params * 4u));
    a32_str(&j.cb, A32_GC_BASE, A32_FP, -4);

    size_t gc_sz_idx = j.cb.len;
    a32_movw(&j.cb, A32_R10, 0);
    a32_movt(&j.cb, A32_R10, 0);
    emit_call_stub(&j, NW_STUB_PROLOGUE);

    if (j.pos < j.end && memchr(j.code + j.pos, 0x1F, j.end - j.pos) != NULL) {
        a32_ldr(&j.cb, A32_R8, A32_VM, (int32_t)offsetof(NwVM, exn_sp));
        a32_str(&j.cb, A32_R8, A32_FP, -12);
    }

    uint32_t extra_refs = j.n_ref_locals - j.n_ref_params;
    if (extra_refs > 0) {
        a32_mov_imm8_cc(&j.cb, A32_AL, A32_R8, 0);
        if (extra_refs <= 8) {
            for (uint32_t i = j.n_ref_params; i < j.n_ref_locals; i++) {
                a32_str(&j.cb, A32_R8, A32_GC_BASE, (int32_t)(i * 4u));
            }
        } else {
            a32_add_signed(&j.cb, A32_R9, A32_GC_BASE, (int32_t)(j.n_ref_params * 4u));
            a32_mov_imm32(&j.cb, A32_R10, extra_refs);
            size_t zl = j.cb.len;
            a32_str_post4(&j.cb, A32_R8, A32_R9);
            a32_subs_imm8(&j.cb, A32_R10, A32_R10, 1);
            size_t zb = a32_bcond(&j.cb, A32_NE);
            a32_patch_b(&j.cb, zb, zl);
        }
    }

    for (uint32_t i = 0; i < n_scalar_params; i++) {
        if (i == 0) {
            a32_str64(&j.cb, A32_R0, A32_R1, A32_FP, scalar_off(0));
        } else if (i == 1) {
            a32_str64(&j.cb, A32_R2, A32_R3, A32_FP, scalar_off(1));
        } else {
            a32_ldr64(&j.cb, A32_R8, A32_R9, A32_FP, (int32_t)(8u + (i - 2u) * 8u));
            a32_str64(&j.cb, A32_R8, A32_R9, A32_FP, scalar_off(i));
        }
    }

    uint32_t extra_sc = j.n_scalar_locals - n_scalar_params;
    if (extra_sc > 0) {
        a32_mov_imm8_cc(&j.cb, A32_AL, A32_R8, 0);
        if (extra_sc <= 8) {
            for (uint32_t i = n_scalar_params; i < j.n_scalar_locals; i++) {
                a32_str64(&j.cb, A32_R8, A32_R8, A32_FP, scalar_off(i));
            }
        } else {
            a32_add_signed(&j.cb, A32_R9, A32_FP, scalar_off(n_scalar_params));
            a32_mov_imm32(&j.cb, A32_R10, extra_sc);
            size_t sl = j.cb.len;
            a32_str(&j.cb, A32_R8, A32_R9, 0);
            a32_str(&j.cb, A32_R8, A32_R9, 4);
            a32_sub_imm8(&j.cb, A32_R9, A32_R9, 8);
            a32_subs_imm8(&j.cb, A32_R10, A32_R10, 1);
            size_t sb = a32_bcond(&j.cb, A32_NE);
            a32_patch_b(&j.cb, sb, sl);
        }
    }

    push_ctrl(&j, (CtrlBlock){ CTRL_FUNC, (uint8_t)ft->size_bytes, 0, 0, 0, j.n_ref_locals, 0, 0, 0, NULL, 0, 0 });
    while (!j.err && j.ctrl_sp > 0 && j.pos < j.end) compile_one_op(&j, j.code[j.pos++]);

    if (j.err || j.ctrl_sp != 0 || j.pos != j.end || j.cb.oom) {
        for (uint32_t i = 0; i < j.ctrl_sp; i++) free(j.ctrl[i].br_patches);
        free(j.locals); free(j.vs); free(j.g_live); free(j.ctrl); free(j.pads); free(j.relocs); free(j.cb.buf);
        vm->trap_code = j.cb.oom ? NW_TRAP_OOM : NW_TRAP_COMPILE_ERR;
        nw_set_error(vm, "ARM32 JIT compile err func %u (mod %u, off %zu/%zu)", func_id, fm->mod_id, j.pos, j.end);
        return NULL;
    }

    /* Epilogue */
    a32_mov_rr(&j.cb, A32_GC_SP, A32_GC_BASE);
    a32_ldr(&j.cb, A32_GC_BASE, A32_FP, -8);
    a32_mov_rr(&j.cb, A32_SP, A32_FP);
    a32_pop(&j.cb, (1u << A32_FP) | (1u << A32_LR));
    a32_ret(&j.cb);

    /* Catch landing pads */
    for (uint32_t i = 0; i < j.pad_count; i++) {
        PendingPad *pd = &j.pads[i];
        pd->pad_idx = j.cb.len;
        if (pd->kind == 1 || pd->kind == 3) {
            int32_t off = (pd->kind == 1) ? (int32_t)offsetof(NwVM, caught_val1) : (int32_t)offsetof(NwVM, caught_val0);
            a32_ldr(&j.cb, A32_R0, A32_VM, off);
            if (pd->target_ctrl_idx != 0) a32_str(&j.cb, A32_R0, A32_GC_BASE, (int32_t)(pd->target_g_slot * 4u));
            else a32_mov_imm8_cc(&j.cb, A32_AL, A32_R1, 0);
        }
        size_t jp = a32_b(&j.cb);
        a32_patch_b(&j.cb, jp, pd->target_idx);
    }

    uint32_t frame_bytes = (16u + (j.n_scalar_locals + j.max_sp) * 8u + 7u) & ~7u;
    uint32_t gc_bytes = (j.max_g_slots + 8u) * 4u;
    j.cb.buf[frame_sz_idx + 0] = a32_encode_movw(A32_IP, (uint16_t)(frame_bytes & 0xFFFFu));
    j.cb.buf[frame_sz_idx + 1] = a32_encode_movt(A32_IP, (uint16_t)(frame_bytes >> 16));
    j.cb.buf[gc_sz_idx + 0]    = a32_encode_movw(A32_R10, (uint16_t)(gc_bytes & 0xFFFFu));
    j.cb.buf[gc_sz_idx + 1]    = a32_encode_movt(A32_R10, (uint16_t)(gc_bytes >> 16));

    size_t code_bytes = j.cb.len * 4u;
    uint8_t *exec_ptr = (uint8_t *)jit_alloc_code(vm, code_bytes);
    if (!exec_ptr) {
        free(j.locals); free(j.vs); free(j.g_live); free(j.ctrl); free(j.pads); free(j.relocs); free(j.cb.buf);
        vm->trap_code = NW_TRAP_OOM;
        nw_set_error(vm, "ARM32 JIT arena exhausted");
        return NULL;
    }

    if (!nw_jit_write_begin(exec_ptr, code_bytes)) {
        free(j.locals); free(j.vs); free(j.g_live); free(j.ctrl); free(j.pads); free(j.relocs); free(j.cb.buf);
        vm->trap_code = NW_TRAP_OOM;
        nw_set_error(vm, "ARM32 JIT W^X write protect failed");
        return NULL;
    }
    memcpy(exec_ptr, j.cb.buf, code_bytes);
    uint32_t *insns = (uint32_t *)exec_ptr;
    for (uint32_t i = 0; i < j.reloc_count; i++) {
        size_t idx = j.relocs[i].insn_idx;
        uint8_t *src = exec_ptr + idx * 4u;
        uint8_t *dst = (uint8_t *)vm->jit->stubs[j.relocs[i].stub_id];
        int32_t rel = (int32_t)((dst - src) / 4) - 2;
        insns[idx] = (insns[idx] & 0xFF000000u) | ((uint32_t)rel & 0x00FFFFFFu);
    }
    if (!nw_jit_write_end(exec_ptr, code_bytes)) {
        free(j.locals); free(j.vs); free(j.g_live); free(j.ctrl); free(j.pads); free(j.relocs); free(j.cb.buf);
        vm->trap_code = NW_TRAP_OOM;
        nw_set_error(vm, "ARM32 JIT W^X exec protect failed");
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

#endif /* NW_BACKEND_ARM32 */
