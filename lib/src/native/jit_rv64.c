#include "nanowasm.h"
#include "jit_rv64_emit.h"

#if NW_BACKEND_RV64

#include <stddef.h>
#include <stdlib.h>
#include <string.h>

/* ============================================================================
 * Cross-Platform RISC-V 64-bit (RV64IMAFD, LP64D ABI) Lazy Baseline JIT
 *   - s1 (x9)  = NwVM *vm (constant, callee-saved)
 *   - s2 (x18) = uint32_t *gc_sp (exact GC ref root top, synced at safepoints)
 *   - s3 (x19) = uint32_t *fn_gc_base (pinned per-function GC ref local/temp base)
 *   - s4 (x20) = uint8_t *gc_base (constant 2x semispace base)
 *   - fp (x8), ra (x1), sp (x2, 16-byte aligned); gp (x3) & tp (x4) NEVER touched
 *   - VLOC_A0: 1-register Top-of-Stack accumulator cache
 *   - All shared stubs & branches use AUIPC+JALR (±2 GiB full arena reach!)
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

static int rv_grow(RvBuf *c, size_t need) {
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

static void *copy_stub(NwVM *vm, RvBuf *cb) {
    if (cb->oom) { free(cb->buf); memset(cb, 0, sizeof(*cb)); return NULL; }
    size_t bytes = cb->len * 4u;
    void *code = jit_alloc_code(vm, bytes);
    if (code) {
        if (!nw_jit_write_begin(code, bytes)) {
            free(cb->buf); memset(cb, 0, sizeof(*cb)); return NULL;
        }
        memcpy(code, cb->buf, bytes);
        if (!nw_jit_write_end(code, bytes)) {
            free(cb->buf); memset(cb, 0, sizeof(*cb)); return NULL;
        }
        nw_jit_flush_icache(code, bytes);
    }
    free(cb->buf);
    memset(cb, 0, sizeof(*cb));
    return code;
}

/* ---------- Shared Compact Stubs (Page 0 of JIT Arena) ---------- */

/* Call dispatch: t5 = func_id (zero-extended); tail-jumps to compiled fn */
static void *emit_call_dispatch_stub(NwVM *vm) {
    RvBuf cb = {0};
    rv_ld(&cb, RV_T0, RV_VM, (int32_t)offsetof(NwVM, func_offs));
    rv_slli(&cb, RV_T1, RV_T5, 2);
    rv_add(&cb, 1, RV_T0, RV_T0, RV_T1);
    rv_lwu(&cb, RV_T0, RV_T0, 0);
    size_t slow = rv_b_short(&cb, RV_BEQ, RV_T0, RV_ZERO);
    rv_ld(&cb, RV_T1, RV_VM, (int32_t)offsetof(NwVM, jit_base));
    rv_add(&cb, 1, RV_T0, RV_T1, RV_T0);
    rv_jr(&cb, RV_T0);

    /* Slow path: compile func_id in t5 while preserving a0..a7, fp, ra (80 bytes) */
    rv_patch_b_short(&cb, slow, cb.len);
    rv_addi(&cb, RV_SP, RV_SP, -80);
    rv_sd(&cb, RV_FP, RV_SP, 0);
    rv_sd(&cb, RV_RA, RV_SP, 8);
    for (int i = 0; i < 8; i++) rv_sd(&cb, RV_A0 + i, RV_SP, 16 + i * 8);
    rv_mv(&cb, RV_A0, RV_VM);
    rv_mv(&cb, RV_A1, RV_T5);
    rv_call_abs(&cb, (void *)nw_jit_compile_func);
    rv_mv(&cb, RV_T0, RV_A0);
    for (int i = 0; i < 8; i++) rv_ld(&cb, RV_A0 + i, RV_SP, 16 + i * 8);
    rv_ld(&cb, RV_RA, RV_SP, 8);
    rv_ld(&cb, RV_FP, RV_SP, 0);
    rv_addi(&cb, RV_SP, RV_SP, 80);
    rv_jr(&cb, RV_T0);
    return copy_stub(vm, &cb);
}

static void *emit_interrupt_stub(NwVM *vm) {
    RvBuf cb = {0};
    rv_addi(&cb, RV_SP, RV_SP, -16);
    rv_sd(&cb, RV_FP, RV_SP, 0);
    rv_sd(&cb, RV_RA, RV_SP, 8);
    rv_mv(&cb, RV_A0, RV_VM);
    rv_call_abs(&cb, (void *)nw_vm_check_interrupt);
    rv_ld(&cb, RV_RA, RV_SP, 8);
    rv_ld(&cb, RV_FP, RV_SP, 0);
    rv_addi(&cb, RV_SP, RV_SP, 16);
    rv_ret(&cb);
    return copy_stub(vm, &cb);
}

/* Struct alloc: a1 = size_bytes, a2 = ctid, a3 = zero_fields, s2 = gc_sp -> a0 = ref */
static void *emit_struct_alloc_stub(NwVM *vm) {
    RvBuf cb = {0};
    rv_lwu(&cb, RV_A0, RV_VM, (int32_t)offsetof(NwVM, gc_bump));
    rv_add(&cb, 1, RV_T0, RV_A0, RV_A1);
    rv_lwu(&cb, RV_T1, RV_VM, (int32_t)offsetof(NwVM, gc_limit));
    size_t slow = rv_b_short(&cb, RV_BLTU, RV_T1, RV_T0); /* limit < new_bump */

    rv_sw(&cb, RV_T0, RV_VM, (int32_t)offsetof(NwVM, gc_bump));
    rv_add(&cb, 1, RV_T2, RV_HEAP, RV_A0);
    rv_sw(&cb, RV_A2, RV_T2, 0);
    rv_sw(&cb, RV_ZERO, RV_T2, 4);

    size_t no_zero = rv_b_short(&cb, RV_BEQ, RV_A3, RV_ZERO);
    rv_addi(&cb, RV_T3, RV_T2, 8);
    rv_add(&cb, 1, RV_T4, RV_HEAP, RV_T0);
    size_t zloop = cb.len;
    size_t zdone = rv_b_short(&cb, RV_BGEU, RV_T3, RV_T4);
    rv_sd(&cb, RV_ZERO, RV_T3, 0);
    rv_addi(&cb, RV_T3, RV_T3, 8);
    size_t zback = rv_b_short(&cb, RV_BEQ, RV_ZERO, RV_ZERO);
    rv_patch_b_short(&cb, zback, zloop);
    rv_patch_b_short(&cb, zdone, cb.len);
    rv_patch_b_short(&cb, no_zero, cb.len);
    rv_ret(&cb);

    rv_patch_b_short(&cb, slow, cb.len);
    rv_addi(&cb, RV_SP, RV_SP, -16);
    rv_sd(&cb, RV_FP, RV_SP, 0);
    rv_sd(&cb, RV_RA, RV_SP, 8);
    rv_mv(&cb, RV_A0, RV_VM);
    rv_mv(&cb, RV_A3, RV_ZERO);
    rv_mv(&cb, RV_A4, RV_GC_SP);
    rv_call_abs(&cb, (void *)nw_gc_alloc_slow);
    rv_ld(&cb, RV_RA, RV_SP, 8);
    rv_ld(&cb, RV_FP, RV_SP, 0);
    rv_addi(&cb, RV_SP, RV_SP, 16);
    rv_ret(&cb);
    return copy_stub(vm, &cb);
}

/* Lazy global: a1 = global_id, s2 = gc_sp -> a0 = ref */
static void *emit_lazy_global_stub(NwVM *vm) {
    RvBuf cb = {0};
    rv_addi(&cb, RV_SP, RV_SP, -16);
    rv_sd(&cb, RV_FP, RV_SP, 0);
    rv_sd(&cb, RV_RA, RV_SP, 8);
    rv_mv(&cb, RV_A0, RV_VM);
    rv_mv(&cb, RV_A2, RV_GC_SP);
    rv_call_abs(&cb, (void *)nw_eval_lazy_global);
    rv_ld(&cb, RV_RA, RV_SP, 8);
    rv_ld(&cb, RV_FP, RV_SP, 0);
    rv_addi(&cb, RV_SP, RV_SP, 16);
    rv_ret(&cb);
    return copy_stub(vm, &cb);
}

static void *emit_trap_stub(NwVM *vm, uint32_t trap_code) {
    RvBuf cb = {0};
    rv_mv(&cb, RV_A0, RV_VM);
    rv_mov_u32(&cb, RV_A1, trap_code);
    rv_call_abs(&cb, (void *)nw_vm_trap);
    return copy_stub(vm, &cb);
}

static void *emit_c_stub(NwVM *vm, void *fn) {
    RvBuf cb = {0};
    rv_mov_imm64(&cb, RV_T6, (uint64_t)(uintptr_t)fn);
    rv_jr(&cb, RV_T6);
    return copy_stub(vm, &cb);
}

/* Prologue guard: t3 = gc_bytes; preserves a0..a7, s1..s4, fp */
static void *emit_prologue_stub(NwVM *vm) {
    RvBuf cb = {0};
    rv_ld(&cb, RV_T0, RV_VM, (int32_t)offsetof(NwVM, stack_limit));
    size_t ovf1 = rv_b_short(&cb, RV_BLTU, RV_SP, RV_T0);

    rv_add(&cb, 1, RV_T1, RV_GC_BASE, RV_T3);
    rv_ld(&cb, RV_T0, RV_VM, (int32_t)offsetof(NwVM, gc_stack_limit));
    size_t ovf2 = rv_b_short(&cb, RV_BLTU, RV_T0, RV_T1); /* limit < gc_base + gc_bytes */

    rv_lw(&cb, RV_T0, RV_VM, (int32_t)offsetof(NwVM, interrupt_ctr));
    rv_addiw(&cb, RV_T0, RV_T0, -1);
    rv_sw(&cb, RV_T0, RV_VM, (int32_t)offsetof(NwVM, interrupt_ctr));
    size_t intr = rv_b_short(&cb, RV_BGE, RV_ZERO, RV_T0); /* 0 >= ctr <=> ctr <= 0 */
    rv_ret(&cb);

    rv_patch_b_short(&cb, ovf1, cb.len);
    rv_patch_b_short(&cb, ovf2, cb.len);
    rv_mv(&cb, RV_A0, RV_VM);
    rv_mov_u32(&cb, RV_A1, NW_TRAP_STACK_OVERFLOW);
    rv_call_abs(&cb, (void *)nw_vm_trap);

    rv_patch_b_short(&cb, intr, cb.len);
    rv_addi(&cb, RV_SP, RV_SP, -80);
    rv_sd(&cb, RV_FP, RV_SP, 0);
    rv_sd(&cb, RV_RA, RV_SP, 8);
    for (int i = 0; i < 8; i++) rv_sd(&cb, RV_A0 + i, RV_SP, 16 + i * 8);
    rv_mv(&cb, RV_A0, RV_VM);
    rv_call_abs(&cb, (void *)nw_vm_check_interrupt);
    for (int i = 0; i < 8; i++) rv_ld(&cb, RV_A0 + i, RV_SP, 16 + i * 8);
    rv_ld(&cb, RV_RA, RV_SP, 8);
    rv_ld(&cb, RV_FP, RV_SP, 0);
    rv_addi(&cb, RV_SP, RV_SP, 80);
    rv_ret(&cb);
    return copy_stub(vm, &cb);
}

/* Fast ref.test: a1 = ref (sign-ext 32-bit), a2 = target_ht (sign-ext 32-bit), a3 = nullable -> a0 = 0/1 */
static void *emit_ref_test_stub(NwVM *vm) {
    RvBuf cb = {0};
    rv_sext_w(&cb, RV_A1, RV_A1);
    size_t is_null = rv_b_short(&cb, RV_BEQ, RV_A1, RV_ZERO);
    rv_andi(&cb, RV_T0, RV_A1, 7);
    size_t slow1 = rv_b_short(&cb, RV_BNE, RV_T0, RV_ZERO);
    rv_zext_w(&cb, RV_T0, RV_A1);
    rv_add(&cb, 1, RV_T0, RV_HEAP, RV_T0);
    rv_lw(&cb, RV_T0, RV_T0, 0);
    rv_sext_w(&cb, RV_A2, RV_A2);
    size_t slow2 = rv_b_short(&cb, RV_BNE, RV_T0, RV_A2);
    rv_addi(&cb, RV_A0, RV_ZERO, 1);
    rv_ret(&cb);

    rv_patch_b_short(&cb, is_null, cb.len);
    rv_mv(&cb, RV_A0, RV_A3);
    rv_ret(&cb);

    rv_patch_b_short(&cb, slow1, cb.len);
    rv_sext_w(&cb, RV_A2, RV_A2);
    rv_patch_b_short(&cb, slow2, cb.len);
    rv_mv(&cb, RV_A0, RV_VM);
    rv_mov_imm64(&cb, RV_T6, (uint64_t)(uintptr_t)nw_ref_test_heap);
    rv_jr(&cb, RV_T6);
    return copy_stub(vm, &cb);
}

/* Fast ref.cast: a1 = ref, a2 = target_ht, a3 = nullable -> a0 = ref (or traps BAD_CAST) */
static void *emit_ref_cast_stub(NwVM *vm) {
    RvBuf cb = {0};
    rv_sext_w(&cb, RV_A1, RV_A1);
    size_t is_null = rv_b_short(&cb, RV_BEQ, RV_A1, RV_ZERO);
    rv_andi(&cb, RV_T0, RV_A1, 7);
    size_t slow1 = rv_b_short(&cb, RV_BNE, RV_T0, RV_ZERO);
    rv_zext_w(&cb, RV_T0, RV_A1);
    rv_add(&cb, 1, RV_T0, RV_HEAP, RV_T0);
    rv_lw(&cb, RV_T0, RV_T0, 0);
    rv_sext_w(&cb, RV_A2, RV_A2);
    size_t slow2 = rv_b_short(&cb, RV_BNE, RV_T0, RV_A2);
    rv_mv(&cb, RV_A0, RV_A1);
    rv_ret(&cb);

    rv_patch_b_short(&cb, is_null, cb.len);
    size_t bad1 = rv_b_short(&cb, RV_BEQ, RV_A3, RV_ZERO);
    rv_mv(&cb, RV_A0, RV_ZERO);
    rv_ret(&cb);

    rv_patch_b_short(&cb, slow1, cb.len);
    rv_sext_w(&cb, RV_A2, RV_A2);
    rv_patch_b_short(&cb, slow2, cb.len);
    rv_addi(&cb, RV_SP, RV_SP, -32);
    rv_sd(&cb, RV_FP, RV_SP, 0);
    rv_sd(&cb, RV_RA, RV_SP, 8);
    rv_sd(&cb, RV_A1, RV_SP, 16);
    rv_mv(&cb, RV_A0, RV_VM);
    rv_call_abs(&cb, (void *)nw_ref_test_heap);
    size_t bad2 = rv_b_short(&cb, RV_BEQ, RV_A0, RV_ZERO);
    rv_ld(&cb, RV_A0, RV_SP, 16);
    rv_ld(&cb, RV_RA, RV_SP, 8);
    rv_ld(&cb, RV_FP, RV_SP, 0);
    rv_addi(&cb, RV_SP, RV_SP, 32);
    rv_ret(&cb);

    rv_patch_b_short(&cb, bad1, cb.len);
    rv_patch_b_short(&cb, bad2, cb.len);
    rv_mv(&cb, RV_A0, RV_VM);
    rv_mov_u32(&cb, RV_A1, NW_TRAP_BAD_CAST);
    rv_call_abs(&cb, (void *)nw_vm_trap);
    return copy_stub(vm, &cb);
}

/* Cold subtype check: t4 = ref, t5 = expected_ctid; preserves a0..a7, t0..t3, fp, ra! */
static void *emit_check_obj_type_stub(NwVM *vm) {
    RvBuf cb = {0};
    rv_addi(&cb, RV_SP, RV_SP, -112);
    rv_sd(&cb, RV_FP, RV_SP, 0);
    rv_sd(&cb, RV_RA, RV_SP, 8);
    for (int i = 0; i < 8; i++) rv_sd(&cb, RV_A0 + i, RV_SP, 16 + i * 8);
    rv_sd(&cb, RV_T0, RV_SP, 80);
    rv_sd(&cb, RV_T1, RV_SP, 88);
    rv_sd(&cb, RV_T2, RV_SP, 96);
    rv_sd(&cb, RV_T3, RV_SP, 104);
    rv_mv(&cb, RV_A0, RV_VM);
    rv_sext_w(&cb, RV_A1, RV_T4);
    rv_sext_w(&cb, RV_A2, RV_T5);
    rv_call_abs(&cb, (void *)nw_hlp_check_obj_type);
    rv_ld(&cb, RV_T3, RV_SP, 104);
    rv_ld(&cb, RV_T2, RV_SP, 96);
    rv_ld(&cb, RV_T1, RV_SP, 88);
    rv_ld(&cb, RV_T0, RV_SP, 80);
    for (int i = 0; i < 8; i++) rv_ld(&cb, RV_A0 + i, RV_SP, 16 + i * 8);
    rv_ld(&cb, RV_RA, RV_SP, 8);
    rv_ld(&cb, RV_FP, RV_SP, 0);
    rv_addi(&cb, RV_SP, RV_SP, 112);
    rv_ret(&cb);
    return copy_stub(vm, &cb);
}

static void *emit_unwind_stub(NwVM *vm) {
    /* void unwind_stub(void *rip [a0], uint64_t rbp [a1], uint64_t rsp [a2], uint32_t *gc_sp [a3], NwVM *vm [a4]) */
    RvBuf cb = {0};
    rv_mv(&cb, RV_VM, RV_A4);
    rv_ld(&cb, RV_HEAP, RV_VM, (int32_t)offsetof(NwVM, gc_base));
    rv_mv(&cb, RV_GC_SP, RV_A3);
    rv_mv(&cb, RV_FP, RV_A1);
    rv_mv(&cb, RV_SP, RV_A2);
    rv_ld(&cb, RV_GC_BASE, RV_FP, -8);
    rv_jr(&cb, RV_A0);
    return copy_stub(vm, &cb);
}

static void *emit_enter_stub(NwVM *vm) {
    /* int enter_stub(NwVM *vm [a0], void *fn [a1], const uint64_t *args [a2], size_t arg_count [a3], uint64_t *res_out [a4]) */
    static const int saved_fs[12] = { 8, 9, 18, 19, 20, 21, 22, 23, 24, 25, 26, 27 };
    RvBuf cb = {0};
    rv_addi(&cb, RV_SP, RV_SP, -16);
    rv_sd(&cb, RV_FP, RV_SP, 0);
    rv_sd(&cb, RV_RA, RV_SP, 8);
    rv_mv(&cb, RV_FP, RV_SP);
    /* Save s1..s11 (88B) + fs0..fs11 (96B) + [fp-8] fn_gc_base slot + pad = 208B (16-aligned) */
    rv_addi(&cb, RV_SP, RV_SP, -208);
    rv_sd(&cb, RV_S1, RV_SP, 0);
    for (int i = 0; i < 10; i++) rv_sd(&cb, RV_S2 + i, RV_SP, 8 + i * 8); /* s2..s11 at 8..80 */
    for (int i = 0; i < 12; i++) rv_fsd(&cb, saved_fs[i], RV_SP, 96 + i * 8); /* fs0..fs11 at 96..184 */

    rv_mv(&cb, RV_VM, RV_A0);
    rv_mv(&cb, RV_T0, RV_A1); /* fn */
    rv_mv(&cb, RV_T1, RV_A2); /* args */
    rv_mv(&cb, RV_T2, RV_A3); /* arg_count */
    rv_mv(&cb, RV_S5, RV_A4); /* res_out */

    rv_ld(&cb, RV_GC_SP, RV_VM, (int32_t)offsetof(NwVM, gc_stack_base));
    rv_mv(&cb, RV_GC_BASE, RV_GC_SP);
    rv_sd(&cb, RV_GC_BASE, RV_FP, -8);
    rv_ld(&cb, RV_HEAP, RV_VM, (int32_t)offsetof(NwVM, gc_base));

    rv_sd(&cb, RV_FP, RV_VM, (int32_t)offsetof(NwVM, entry_rbp));
    rv_sd(&cb, RV_SP, RV_VM, (int32_t)offsetof(NwVM, entry_rsp));
    rv_mov_u32(&cb, RV_T3, 768u * 1024u);
    rv_sub(&cb, 1, RV_T4, RV_SP, RV_T3);
    rv_sd(&cb, RV_T4, RV_VM, (int32_t)offsetof(NwVM, stack_limit));

    size_t rip_patch = rv_adr_long(&cb, RV_T3);
    rv_sd(&cb, RV_T3, RV_VM, (int32_t)offsetof(NwVM, entry_unwind_rip));

    /* Handle overflow args (arg_count > 8) */
    rv_addi(&cb, RV_T3, RV_ZERO, 8);
    size_t no_ovf = rv_b_short(&cb, RV_BGEU, RV_T3, RV_T2); /* 8 >= arg_count */
    rv_addi(&cb, RV_T3, RV_T2, -8); /* ovf count */
    rv_addi(&cb, RV_T4, RV_T3, 1);
    rv_srli(&cb, RV_T4, RV_T4, 1);
    rv_slli(&cb, RV_T4, RV_T4, 4); /* 16-byte aligned bytes */
    rv_sub(&cb, 1, RV_SP, RV_SP, RV_T4);
    rv_addi(&cb, RV_T4, RV_T1, 64); /* src = args + 8 */
    rv_mv(&cb, RV_T5, RV_SP);       /* dst = sp */
    size_t cpy_loop = cb.len;
    size_t cpy_done = rv_b_short(&cb, RV_BEQ, RV_T3, RV_ZERO);
    rv_ld(&cb, RV_T6, RV_T4, 0);
    rv_sd(&cb, RV_T6, RV_T5, 0);
    rv_addi(&cb, RV_T4, RV_T4, 8);
    rv_addi(&cb, RV_T5, RV_T5, 8);
    rv_addi(&cb, RV_T3, RV_T3, -1);
    size_t cpy_back = rv_b_short(&cb, RV_BEQ, RV_ZERO, RV_ZERO);
    rv_patch_b_short(&cb, cpy_back, cpy_loop);
    rv_patch_b_short(&cb, cpy_done, cb.len);
    rv_patch_b_short(&cb, no_ovf, cb.len);

    /* Load up to 8 register args a0..a7 */
    size_t arg_done[8];
    for (int i = 0; i < 8; i++) {
        rv_addi(&cb, RV_T3, RV_ZERO, i + 1);
        arg_done[i] = rv_b_short(&cb, RV_BLTU, RV_T2, RV_T3);
        rv_ld(&cb, RV_A0 + i, RV_T1, i * 8);
    }
    for (int i = 0; i < 8; i++) rv_patch_b_short(&cb, arg_done[i], cb.len);

    rv_jalr(&cb, RV_T0);

    rv_ld(&cb, RV_SP, RV_VM, (int32_t)offsetof(NwVM, entry_rsp));
    size_t skip = rv_b_short(&cb, RV_BEQ, RV_S5, RV_ZERO);
    rv_sd(&cb, RV_A0, RV_S5, 0);
    rv_patch_b_short(&cb, skip, cb.len);
    rv_addi(&cb, RV_A0, RV_ZERO, 1);
    size_t done = rv_b_short(&cb, RV_BEQ, RV_ZERO, RV_ZERO);

    rv_patch_long(&cb, rip_patch, cb.len);
    rv_mv(&cb, RV_A0, RV_ZERO);

    rv_patch_b_short(&cb, done, cb.len);
    for (int i = 0; i < 12; i++) rv_fld(&cb, saved_fs[i], RV_SP, 96 + i * 8);
    for (int i = 0; i < 10; i++) rv_ld(&cb, RV_S2 + i, RV_SP, 8 + i * 8);
    rv_ld(&cb, RV_S1, RV_SP, 0);
    rv_mv(&cb, RV_SP, RV_FP);
    rv_ld(&cb, RV_RA, RV_SP, 8);
    rv_ld(&cb, RV_FP, RV_SP, 0);
    rv_addi(&cb, RV_SP, RV_SP, 16);
    rv_ret(&cb);
    return copy_stub(vm, &cb);
}

static uint32_t emit_host_thunk(NwVM *vm, int is_custom, NwBuiltinHostFn builtin_fn, uint32_t custom_idx, uint32_t nargs) {
    if (nargs > 16) return 0;
    RvBuf cb = {0};
    rv_addi(&cb, RV_SP, RV_SP, -16);
    rv_sd(&cb, RV_FP, RV_SP, 0);
    rv_sd(&cb, RV_RA, RV_SP, 8);
    rv_mv(&cb, RV_FP, RV_SP);
    rv_addi(&cb, RV_SP, RV_SP, -128);

    for (uint32_t i = 0; i < nargs && i < 8; i++) {
        rv_sd(&cb, RV_A0 + (int)i, RV_SP, (int32_t)(i * 8u));
    }
    for (uint32_t i = 8; i < nargs; i++) {
        rv_ld(&cb, RV_T0, RV_FP, (int32_t)(16u + (i - 8u) * 8u));
        rv_sd(&cb, RV_T0, RV_SP, (int32_t)(i * 8u));
    }

    if (!is_custom) {
        rv_mv(&cb, RV_A0, RV_VM);
        rv_mv(&cb, RV_A1, RV_SP);
        rv_call_abs(&cb, (void *)builtin_fn);
    } else {
        rv_mv(&cb, RV_A0, RV_VM);
        rv_mov_u32(&cb, RV_A1, custom_idx);
        rv_mv(&cb, RV_A2, RV_SP);
        rv_call_abs(&cb, (void *)nw_host_invoke_custom);
    }

    rv_mv(&cb, RV_SP, RV_FP);
    rv_ld(&cb, RV_RA, RV_SP, 8);
    rv_ld(&cb, RV_FP, RV_SP, 0);
    rv_addi(&cb, RV_SP, RV_SP, 16);
    rv_ret(&cb);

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
 * Single-Pass Validating Lazy RV64 Baseline Compiler
 * ============================================================================ */

enum {
    VLOC_IMM   = 0,
    VLOC_LOCAL = 1,
    VLOC_FRAME = 2,
    VLOC_GC    = 3,
    VLOC_A0    = 4,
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
    RvBuf              cb;

    LocalMap          *locals;
    uint32_t           local_count, n_scalar_locals, n_ref_locals, n_ref_params;

    VSlot             *vs;
    uint32_t           sp, vs_cap, max_sp;
    int32_t            a0_idx;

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

static void emit_call_stub(Jit *j, NwStubId id) { add_stub_reloc(j, rv_call_long(&j->cb), id); }
static void emit_jmp_stub(Jit *j, NwStubId id)  { add_stub_reloc(j, rv_j_long(&j->cb), id); }
static void emit_bcond_stub(Jit *j, uint32_t f3, int rs1, int rs2, NwStubId id) {
    add_stub_reloc(j, rv_bcond_long(&j->cb, f3, rs1, rs2), id);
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

static void flush_a0(Jit *j) {
    if (j->a0_idx < 0) return;
    uint32_t idx = (uint32_t)j->a0_idx;
    j->a0_idx = -1;
    if (idx >= j->sp) return;
    VSlot *v = &j->vs[idx];
    if (v->loc != VLOC_A0) return;
    if (v->kind == NW_VAL_REF) {
        uint16_t gs = alloc_gc_slot(j);
        rv_sw(&j->cb, RV_A0, RV_GC_BASE, (int32_t)(gs * 4u));
        v->loc = VLOC_GC; v->slot = gs;
    } else if (v->kind == NW_VAL_I64 || v->kind == NW_VAL_F64) {
        rv_sd(&j->cb, RV_A0, RV_FP, temp_scalar_off(j, idx));
        v->loc = VLOC_FRAME; v->slot = (uint16_t)idx;
    } else {
        rv_sw(&j->cb, RV_A0, RV_FP, temp_scalar_off(j, idx));
        v->loc = VLOC_FRAME; v->slot = (uint16_t)idx;
    }
}

static void emit_sync_gc_sp(Jit *j) {
    flush_a0(j);
    for (uint32_t i = j->n_ref_locals; i < j->g_slots; i++) {
        if (i < j->g_live_cap && !j->g_live[i]) rv_sw(&j->cb, RV_ZERO, RV_GC_BASE, (int32_t)(i * 4u));
    }
    rv_add_signed(&j->cb, RV_GC_SP, RV_GC_BASE, (int32_t)(j->g_slots * 4u));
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
    if (j->a0_idx == (int32_t)idx) j->a0_idx = -1;
    if (v.loc == VLOC_GC) free_gc_slot(j, v.slot);
    return v;
}

static VSlot pop_scalar(Jit *j) { VSlot v = pop_vs(j); if (v.kind == NW_VAL_REF) j->err = 1; return v; }
static VSlot pop_ref(Jit *j)    { VSlot v = pop_vs(j); if (v.kind != NW_VAL_REF) j->err = 1; return v; }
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

/* Check obj type: zero-extends reg, checks null/heap/exact ctid, calls cold stub on subtype */
static void emit_check_obj_type(Jit *j, int reg, uint32_t ctid) {
    rv_zext_w(&j->cb, reg, reg);
    emit_bcond_stub(j, RV_BEQ, reg, RV_ZERO, NW_STUB_TRAP_NULL_REF);
    rv_andi(&j->cb, RV_T4, reg, 7);
    emit_bcond_stub(j, RV_BNE, RV_T4, RV_ZERO, NW_STUB_TRAP_BAD_CAST);
    rv_add(&j->cb, 1, RV_T4, RV_HEAP, reg);
    rv_lwu(&j->cb, RV_T4, RV_T4, 0);
    rv_mov_u32(&j->cb, RV_T5, ctid);
    size_t ok = rv_b_short(&j->cb, RV_BEQ, RV_T4, RV_T5);
    rv_mv(&j->cb, RV_T4, reg);
    emit_call_stub(j, NW_STUB_CHECK_OBJ);
    rv_patch_b_short(&j->cb, ok, j->cb.len);
}

/* Loads VSlot into reg. All 32-bit types (i32/f32/ref) are canonically sign-extended (LP64D ABI). */
static void load_vslot(Jit *j, const VSlot *v, int reg) {
    int sf = (v->kind == NW_VAL_I64 || v->kind == NW_VAL_F64) ? 1 : 0;
    if (v->loc == VLOC_A0) {
        rv_mv(&j->cb, reg, RV_A0);
    } else if (v->loc == VLOC_IMM) {
        if (sf) rv_mov_imm64(&j->cb, reg, v->imm);
        else rv_mov_imm32(&j->cb, reg, (int32_t)(uint32_t)v->imm);
    } else if (v->loc == VLOC_LOCAL) {
        LocalMap lm = j->locals[v->slot];
        if (lm.kind == NW_VAL_REF) rv_lw(&j->cb, reg, RV_GC_BASE, (int32_t)(lm.slot * 4u));
        else if (sf) rv_ld(&j->cb, reg, RV_FP, scalar_off(lm.slot));
        else rv_lw(&j->cb, reg, RV_FP, scalar_off(lm.slot));
    } else if (v->loc == VLOC_FRAME) {
        if (sf) rv_ld(&j->cb, reg, RV_FP, temp_scalar_off(j, v->slot));
        else rv_lw(&j->cb, reg, RV_FP, temp_scalar_off(j, v->slot));
    } else {
        rv_lw(&j->cb, reg, RV_GC_BASE, (int32_t)(v->slot * 4u));
    }
}

static void load_pair(Jit *j, const VSlot *a, int ra, const VSlot *b, int rb) {
    if (b->loc == VLOC_A0 && ra == RV_A0) {
        load_vslot(j, b, rb);
        load_vslot(j, a, ra);
    } else {
        load_vslot(j, a, ra);
        load_vslot(j, b, rb);
    }
}

static void push_reg(Jit *j, uint8_t kind, int reg) {
    flush_a0(j);
    rv_mv(&j->cb, RV_A0, reg);
    j->a0_idx = (int32_t)j->sp;
    push_vs(j, (VSlot){ kind, VLOC_A0, 0, 0 });
}

static void materialize_at(Jit *j, uint32_t idx) {
    VSlot *v = &j->vs[idx];
    if (v->loc == VLOC_FRAME || v->loc == VLOC_GC) return;
    if (v->loc == VLOC_A0) { flush_a0(j); return; }
    flush_a0(j);
    load_vslot(j, v, RV_A0);
    if (v->kind == NW_VAL_REF) {
        uint16_t gs = alloc_gc_slot(j);
        rv_sw(&j->cb, RV_A0, RV_GC_BASE, (int32_t)(gs * 4u));
        v->loc = VLOC_GC; v->slot = gs;
    } else if (v->kind == NW_VAL_I64 || v->kind == NW_VAL_F64) {
        rv_sd(&j->cb, RV_A0, RV_FP, temp_scalar_off(j, idx));
        v->loc = VLOC_FRAME; v->slot = (uint16_t)idx;
    } else {
        rv_sw(&j->cb, RV_A0, RV_FP, temp_scalar_off(j, idx));
        v->loc = VLOC_FRAME; v->slot = (uint16_t)idx;
    }
}

static void flush_local_refs(Jit *j, uint32_t li) {
    for (uint32_t i = 0; i < j->sp; i++) {
        if (j->vs[i].loc == VLOC_LOCAL && j->vs[i].slot == li) materialize_at(j, i);
    }
}

static void flush_all_locals(Jit *j) {
    flush_a0(j);
    for (uint32_t i = 0; i < j->sp; i++) {
        if (j->vs[i].loc == VLOC_LOCAL) materialize_at(j, i);
    }
}

static void emit_interrupt_check(Jit *j) {
    rv_lw(&j->cb, RV_T0, RV_VM, (int32_t)offsetof(NwVM, interrupt_ctr));
    rv_addiw(&j->cb, RV_T0, RV_T0, -1);
    rv_sw(&j->cb, RV_T0, RV_VM, (int32_t)offsetof(NwVM, interrupt_ctr));
    size_t skip = rv_b_short(&j->cb, RV_BLT, RV_ZERO, RV_T0); /* 0 < ctr <=> ctr > 0 */
    emit_call_stub(j, NW_STUB_INTERRUPT);
    rv_patch_b_short(&j->cb, skip, j->cb.len);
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
        load_vslot(j, val, RV_A0);
        if (tgt->res_kind != NW_VAL_I64 && tgt->res_kind != NW_VAL_F64) {
            rv_zext_w(&j->cb, RV_A0, RV_A0);
        }
        return;
    }
    if (tgt->res_kind == NW_VAL_REF) {
        if (val->loc == VLOC_GC && val->slot == tgt->entry_g_slots) return;
        load_vslot(j, val, RV_A0);
        rv_sw(&j->cb, RV_A0, RV_GC_BASE, (int32_t)(tgt->entry_g_slots * 4u));
        if (tgt->entry_g_slots + 1u > j->max_g_slots) j->max_g_slots = tgt->entry_g_slots + 1u;
    } else {
        if (val->loc == VLOC_FRAME && val->slot == tgt->entry_sp) return;
        load_vslot(j, val, RV_A0);
        if (tgt->res_kind == NW_VAL_I64 || tgt->res_kind == NW_VAL_F64) {
            rv_sd(&j->cb, RV_A0, RV_FP, temp_scalar_off(j, tgt->entry_sp));
        } else {
            rv_sw(&j->cb, RV_A0, RV_FP, temp_scalar_off(j, tgt->entry_sp));
        }
        if (tgt->entry_sp + 1u > j->max_sp) j->max_sp = tgt->entry_sp + 1u;
    }
}

static void emit_exn_unwind_to(Jit *j, uint32_t target_exn_depth) {
    if (j->exn_depth > target_exn_depth) {
        rv_lw(&j->cb, RV_T0, RV_VM, (int32_t)offsetof(NwVM, exn_sp));
        rv_add_signed(&j->cb, RV_T0, RV_T0, -(int32_t)(j->exn_depth - target_exn_depth));
        rv_sw(&j->cb, RV_T0, RV_VM, (int32_t)offsetof(NwVM, exn_sp));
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
        size_t p = rv_j_long(&j->cb);
        rv_patch_long(&j->cb, p, tgt->loop_idx);
    } else {
        add_br_patch(tgt, rv_j_long(&j->cb));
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

    flush_a0(j);
    if (call_mode == 1) {
        VSlot fr = pop_ref(j);
        if (j->err) return;
        load_vslot(j, &fr, RV_A1);
        rv_mv(&j->cb, RV_A0, RV_VM);
        rv_mov_imm32(&j->cb, RV_A2, (int32_t)canon_tid);
        emit_call_stub(j, NW_STUB_CALL_REF_LKP);
        rv_zext_w(&j->cb, RV_T5, RV_A0);
    } else if (call_mode == 2) {
        VSlot tidx = pop_scalar(j);
        if (j->err) return;
        load_vslot(j, &tidx, RV_A1);
        rv_mv(&j->cb, RV_A0, RV_VM);
        rv_mov_imm32(&j->cb, RV_A2, (int32_t)canon_tid);
        emit_call_stub(j, NW_STUB_TABLE_LOOKUP);
        rv_zext_w(&j->cb, RV_T5, RV_A0);
    } else {
        rv_mov_u32(&j->cb, RV_T5, (uint32_t)direct_func_id);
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
        if (i < j->g_live_cap && !j->g_live[i]) rv_sw(&j->cb, RV_ZERO, RV_GC_BASE, (int32_t)(i * 4u));
    }
    if (n_ref_args > 0) {
        uint32_t ri = 0;
        for (uint32_t i = 0; i < n_params; i++) {
            if (pkinds[i] != NW_VAL_REF) continue;
            load_vslot(j, &j->vs[arg_base + i], RV_T0);
            rv_sw(&j->cb, RV_T0, RV_GC_BASE, (int32_t)((call_gc_base + ri) * 4u));
            ri++;
        }
    }
    rv_add_signed(&j->cb, RV_GC_SP, RV_GC_BASE, (int32_t)((call_gc_base + n_ref_args) * 4u));

    uint32_t overflow = n_scalar_args > 8 ? (n_scalar_args - 8) : 0;
    uint32_t stack_bytes = ((overflow + 1u) & ~1u) * 8u;
    if (stack_bytes > 0) {
        rv_add_signed(&j->cb, RV_SP, RV_SP, -(int32_t)stack_bytes);
        uint32_t si = 0;
        for (uint32_t i = 0; i < n_params; i++) {
            if (pkinds[i] == NW_VAL_REF) continue;
            if (si >= 8) {
                load_vslot(j, &j->vs[arg_base + i], RV_T0);
                if (pkinds[i] != NW_VAL_I64 && pkinds[i] != NW_VAL_F64) rv_zext_w(&j->cb, RV_T0, RV_T0);
                rv_sd(&j->cb, RV_T0, RV_SP, (int32_t)((si - 8u) * 8u));
            }
            si++;
        }
    }
    uint32_t si = 0;
    for (uint32_t i = 0; i < n_params && si < 8; i++) {
        if (pkinds[i] == NW_VAL_REF) continue;
        int reg = RV_A0 + (int)si++;
        load_vslot(j, &j->vs[arg_base + i], reg);
        if (pkinds[i] != NW_VAL_I64 && pkinds[i] != NW_VAL_F64) rv_zext_w(&j->cb, reg, reg);
    }

    emit_call_stub(j, NW_STUB_CALL_DISPATCH);

    if (stack_bytes > 0) rv_add_signed(&j->cb, RV_SP, RV_SP, (int32_t)stack_bytes);
    while (j->sp > arg_base) (void)pop_vs(j);
    if (ret_kind != NW_VAL_VOID) {
        if (ret_kind != NW_VAL_I64 && ret_kind != NW_VAL_F64) rv_sext_w(&j->cb, RV_A0, RV_A0);
        push_reg(j, ret_kind, RV_A0);
    }
}

static void emit_mem_op(Jit *j, uint8_t op) {
    (void)j_uleb32(j);
    uint32_t mem_off = j_uleb32(j);
    int is_store = (op >= 0x36);

    VSlot val_s = {0};
    if (is_store) val_s = pop_scalar(j);
    VSlot addr_s = pop_scalar(j);
    if (j->err) return;
    flush_a0(j);

    uint32_t width = 4;
    if (op == 0x2C || op == 0x2D || op == 0x30 || op == 0x31 || op == 0x3A || op == 0x3C) width = 1;
    else if (op == 0x2E || op == 0x2F || op == 0x32 || op == 0x33 || op == 0x3B || op == 0x3D) width = 2;
    else if (op == 0x29 || op == 0x2B || op == 0x37 || op == 0x39) width = 8;

    if (is_store) load_pair(j, &addr_s, RV_T0, &val_s, RV_T1);
    else load_vslot(j, &addr_s, RV_T0);
    rv_zext_w(&j->cb, RV_T0, RV_T0);

    if (mem_off > 0) {
        rv_mov_u32(&j->cb, RV_T2, mem_off);
        rv_add(&j->cb, 1, RV_T0, RV_T0, RV_T2);
    }
    rv_addi(&j->cb, RV_T2, RV_T0, (int32_t)width);
    rv_ld(&j->cb, RV_T3, RV_VM, (int32_t)offsetof(NwVM, mem_size));
    emit_bcond_stub(j, RV_BLTU, RV_T3, RV_T2, NW_STUB_TRAP_OOB_MEM); /* mem_size < addr + width */

    rv_ld(&j->cb, RV_T3, RV_VM, (int32_t)offsetof(NwVM, mem_base));
    rv_add(&j->cb, 1, RV_T2, RV_T3, RV_T0);

    if (!is_store) {
        uint8_t rk = NW_VAL_I32;
        switch (op) {
            case 0x28: rv_lw(&j->cb, RV_A0, RV_T2, 0);  rk = NW_VAL_I32; break;
            case 0x29: rv_ld(&j->cb, RV_A0, RV_T2, 0);  rk = NW_VAL_I64; break;
            case 0x2A: rv_lw(&j->cb, RV_A0, RV_T2, 0);  rk = NW_VAL_F32; break;
            case 0x2B: rv_ld(&j->cb, RV_A0, RV_T2, 0);  rk = NW_VAL_F64; break;
            case 0x2C: rv_lb(&j->cb, RV_A0, RV_T2, 0);  rk = NW_VAL_I32; break;
            case 0x2D: rv_lbu(&j->cb, RV_A0, RV_T2, 0); rk = NW_VAL_I32; break;
            case 0x2E: rv_lh(&j->cb, RV_A0, RV_T2, 0);  rk = NW_VAL_I32; break;
            case 0x2F: rv_lhu(&j->cb, RV_A0, RV_T2, 0); rk = NW_VAL_I32; break;
            case 0x30: rv_lb(&j->cb, RV_A0, RV_T2, 0);  rk = NW_VAL_I64; break;
            case 0x31: rv_lbu(&j->cb, RV_A0, RV_T2, 0); rk = NW_VAL_I64; break;
            case 0x32: rv_lh(&j->cb, RV_A0, RV_T2, 0);  rk = NW_VAL_I64; break;
            case 0x33: rv_lhu(&j->cb, RV_A0, RV_T2, 0); rk = NW_VAL_I64; break;
            case 0x34: rv_lw(&j->cb, RV_A0, RV_T2, 0);  rk = NW_VAL_I64; break;
            case 0x35: rv_lwu(&j->cb, RV_A0, RV_T2, 0); rk = NW_VAL_I64; break;
        }
        push_reg(j, rk, RV_A0);
    } else {
        if (width == 1) rv_sb(&j->cb, RV_T1, RV_T2, 0);
        else if (width == 2) rv_sh(&j->cb, RV_T1, RV_T2, 0);
        else if (width == 4) rv_sw(&j->cb, RV_T1, RV_T2, 0);
        else rv_sd(&j->cb, RV_T1, RV_T2, 0);
    }
}

static void emit_div_rem(Jit *j, int sf, int is_signed, int is_rem) {
    VSlot rhs = pop_scalar(j), lhs = pop_scalar(j);
    if (j->err) return;
    flush_a0(j);
    load_pair(j, &lhs, RV_T0, &rhs, RV_T1);
    if (!sf) {
        rv_sext_w(&j->cb, RV_T0, RV_T0);
        rv_sext_w(&j->cb, RV_T1, RV_T1);
    }
    emit_bcond_stub(j, RV_BEQ, RV_T1, RV_ZERO, NW_STUB_TRAP_DIV_ZERO);

    if (is_signed) {
        if (!is_rem) {
            rv_addi(&j->cb, RV_T2, RV_ZERO, -1);
            size_t not_m1 = rv_b_short(&j->cb, RV_BNE, RV_T1, RV_T2);
            if (sf) {
                rv_addi(&j->cb, RV_T2, RV_ZERO, 1);
                rv_slli(&j->cb, RV_T2, RV_T2, 63);
            } else {
                rv_lui(&j->cb, RV_T2, 0x80000000u);
            }
            emit_bcond_stub(j, RV_BEQ, RV_T0, RV_T2, NW_STUB_TRAP_INT_OVF);
            rv_patch_b_short(&j->cb, not_m1, j->cb.len);
            rv_div(&j->cb, sf, RV_A0, RV_T0, RV_T1);
        } else {
            /* RV64M REMW/REM yields 0 for INT_MIN % -1 directly per Wasm spec! */
            rv_rem(&j->cb, sf, RV_A0, RV_T0, RV_T1);
        }
    } else {
        if (is_rem) rv_remu(&j->cb, sf, RV_A0, RV_T0, RV_T1);
        else        rv_divu(&j->cb, sf, RV_A0, RV_T0, RV_T1);
    }
    push_reg(j, sf ? NW_VAL_I64 : NW_VAL_I32, RV_A0);
}

static void emit_fp_cmp(Jit *j, int is_f64, int cc_kind) {
    /* cc_kind: 0=eq, 1=ne, 2=lt, 3=gt, 4=le, 5=ge */
    VSlot rhs = pop_scalar(j), lhs = pop_scalar(j);
    if (j->err) return;
    flush_a0(j);
    load_pair(j, &lhs, RV_T0, &rhs, RV_T1);
    rv_fmv_to_fp(&j->cb, is_f64, 0, RV_T0);
    rv_fmv_to_fp(&j->cb, is_f64, 1, RV_T1);
    switch (cc_kind) {
        case 0: rv_feq(&j->cb, is_f64, RV_A0, 0, 1); break;
        case 1: rv_feq(&j->cb, is_f64, RV_A0, 0, 1); rv_xori(&j->cb, RV_A0, RV_A0, 1); break;
        case 2: rv_flt(&j->cb, is_f64, RV_A0, 0, 1); break;
        case 3: rv_flt(&j->cb, is_f64, RV_A0, 1, 0); break;
        case 4: rv_fle(&j->cb, is_f64, RV_A0, 0, 1); break;
        case 5: rv_fle(&j->cb, is_f64, RV_A0, 1, 0); break;
    }
    push_reg(j, NW_VAL_I32, RV_A0);
}

static void emit_unary_helper(Jit *j, uint8_t rk, void *fn, int pass_vm, int sext_arg32) {
    VSlot a = pop_scalar(j);
    if (j->err) return;
    flush_a0(j);
    if (pass_vm) {
        load_vslot(j, &a, RV_A1);
        if (sext_arg32) rv_sext_w(&j->cb, RV_A1, RV_A1);
        rv_mv(&j->cb, RV_A0, RV_VM);
    } else {
        load_vslot(j, &a, RV_A0);
        if (sext_arg32) rv_sext_w(&j->cb, RV_A0, RV_A0);
    }
    rv_call_abs(&j->cb, fn);
    push_reg(j, rk, RV_A0);
}

static void emit_binary_helper(Jit *j, uint8_t rk, void *fn, int sext_arg32) {
    VSlot b = pop_scalar(j), a = pop_scalar(j);
    if (j->err) return;
    flush_a0(j);
    load_pair(j, &a, RV_A0, &b, RV_A1);
    if (sext_arg32) {
        rv_sext_w(&j->cb, RV_A0, RV_A0);
        rv_sext_w(&j->cb, RV_A1, RV_A1);
    }
    rv_call_abs(&j->cb, fn);
    push_reg(j, rk, RV_A0);
}

static void emit_numeric_op(Jit *j, uint8_t op) {
    if (op == 0x45 || op == 0x50) {
        int sf = (op == 0x50);
        VSlot a = pop_scalar(j); flush_a0(j);
        load_vslot(j, &a, RV_T0);
        if (!sf) rv_sext_w(&j->cb, RV_T0, RV_T0);
        rv_sltiu(&j->cb, RV_A0, RV_T0, 1);
        push_reg(j, NW_VAL_I32, RV_A0);
        return;
    }
    if ((op >= 0x46 && op <= 0x4F) || (op >= 0x51 && op <= 0x5A)) {
        int sf = (op >= 0x51);
        uint8_t cmp = (uint8_t)(sf ? (op - 0x51) : (op - 0x46));
        VSlot rhs = pop_scalar(j), lhs = pop_scalar(j); flush_a0(j);
        load_pair(j, &lhs, RV_T0, &rhs, RV_T1);
        if (!sf) {
            rv_sext_w(&j->cb, RV_T0, RV_T0);
            rv_sext_w(&j->cb, RV_T1, RV_T1);
        }
        switch (cmp) {
            case 0: rv_xor(&j->cb, RV_T2, RV_T0, RV_T1); rv_sltiu(&j->cb, RV_A0, RV_T2, 1); break;
            case 1: rv_xor(&j->cb, RV_T2, RV_T0, RV_T1); rv_sltu(&j->cb, RV_A0, RV_ZERO, RV_T2); break;
            case 2: rv_slt(&j->cb, RV_A0, RV_T0, RV_T1); break;
            case 3: rv_sltu(&j->cb, RV_A0, RV_T0, RV_T1); break;
            case 4: rv_slt(&j->cb, RV_A0, RV_T1, RV_T0); break;
            case 5: rv_sltu(&j->cb, RV_A0, RV_T1, RV_T0); break;
            case 6: rv_slt(&j->cb, RV_A0, RV_T1, RV_T0); rv_xori(&j->cb, RV_A0, RV_A0, 1); break;
            case 7: rv_sltu(&j->cb, RV_A0, RV_T1, RV_T0); rv_xori(&j->cb, RV_A0, RV_A0, 1); break;
            case 8: rv_slt(&j->cb, RV_A0, RV_T0, RV_T1); rv_xori(&j->cb, RV_A0, RV_A0, 1); break;
            case 9: rv_sltu(&j->cb, RV_A0, RV_T0, RV_T1); rv_xori(&j->cb, RV_A0, RV_A0, 1); break;
        }
        push_reg(j, NW_VAL_I32, RV_A0);
        return;
    }
    if (op >= 0x5B && op <= 0x60) { emit_fp_cmp(j, 0, op - 0x5B); return; }
    if (op >= 0x61 && op <= 0x66) { emit_fp_cmp(j, 1, op - 0x61); return; }

    if (op == 0x67) { emit_unary_helper(j, NW_VAL_I32, (void *)nw_hlp_i32_clz, 0, 1); return; }
    if (op == 0x68) { emit_unary_helper(j, NW_VAL_I32, (void *)nw_hlp_i32_ctz, 0, 1); return; }
    if (op == 0x69) { emit_unary_helper(j, NW_VAL_I32, (void *)nw_hlp_i32_popcnt, 0, 1); return; }
    if (op == 0x79) { emit_unary_helper(j, NW_VAL_I64, (void *)nw_hlp_i64_clz, 0, 0); return; }
    if (op == 0x7A) { emit_unary_helper(j, NW_VAL_I64, (void *)nw_hlp_i64_ctz, 0, 0); return; }
    if (op == 0x7B) { emit_unary_helper(j, NW_VAL_I64, (void *)nw_hlp_i64_popcnt, 0, 0); return; }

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
        flush_a0(j);
        load_pair(j, &lhs, RV_T0, &rhs, RV_T1);
        switch (base) {
            case 0: rv_add(&j->cb, sf, RV_A0, RV_T0, RV_T1); break;
            case 1: rv_sub(&j->cb, sf, RV_A0, RV_T0, RV_T1); break;
            case 2: rv_mul(&j->cb, sf, RV_A0, RV_T0, RV_T1); break;
            case 7: rv_and(&j->cb, RV_A0, RV_T0, RV_T1); if (!sf) rv_sext_w(&j->cb, RV_A0, RV_A0); break;
            case 8: rv_or(&j->cb, RV_A0, RV_T0, RV_T1);  if (!sf) rv_sext_w(&j->cb, RV_A0, RV_A0); break;
            case 9: rv_xor(&j->cb, RV_A0, RV_T0, RV_T1); if (!sf) rv_sext_w(&j->cb, RV_A0, RV_A0); break;
            case 10: rv_sll(&j->cb, sf, RV_A0, RV_T0, RV_T1); break;
            case 11: rv_sra(&j->cb, sf, RV_A0, RV_T0, RV_T1); break;
            case 12: rv_srl(&j->cb, sf, RV_A0, RV_T0, RV_T1); break;
            case 13:
                rv_sll(&j->cb, sf, RV_T2, RV_T0, RV_T1);
                rv_sub(&j->cb, sf, RV_T3, RV_ZERO, RV_T1);
                rv_srl(&j->cb, sf, RV_T3, RV_T0, RV_T3);
                rv_or(&j->cb, RV_A0, RV_T2, RV_T3);
                break;
            case 14:
                rv_srl(&j->cb, sf, RV_T2, RV_T0, RV_T1);
                rv_sub(&j->cb, sf, RV_T3, RV_ZERO, RV_T1);
                rv_sll(&j->cb, sf, RV_T3, RV_T0, RV_T3);
                rv_or(&j->cb, RV_A0, RV_T2, RV_T3);
                break;
        }
        push_reg(j, rk, RV_A0);
        return;
    }

    if (op >= 0x8B && op <= 0xA6) {
        int is_f64 = (op >= 0x99);
        uint8_t base = is_f64 ? (uint8_t)(op - 0x99) : (uint8_t)(op - 0x8B);
        uint8_t rk = is_f64 ? NW_VAL_F64 : NW_VAL_F32;
        switch (base) {
            case 0: {
                VSlot a = pop_scalar(j); flush_a0(j); load_vslot(j, &a, RV_T0);
                rv_fmv_to_fp(&j->cb, is_f64, 0, RV_T0);
                rv_fsgnjx(&j->cb, is_f64, 0, 0, 0);
                rv_fmv_from_fp(&j->cb, is_f64, RV_A0, 0);
                push_reg(j, rk, RV_A0); return;
            }
            case 1: {
                VSlot a = pop_scalar(j); flush_a0(j); load_vslot(j, &a, RV_T0);
                rv_fmv_to_fp(&j->cb, is_f64, 0, RV_T0);
                rv_fsgnjn(&j->cb, is_f64, 0, 0, 0);
                rv_fmv_from_fp(&j->cb, is_f64, RV_A0, 0);
                push_reg(j, rk, RV_A0); return;
            }
            case 2: emit_unary_helper(j, rk, is_f64 ? (void *)nw_hlp_f64_ceil : (void *)nw_hlp_f32_ceil, 0, !is_f64); return;
            case 3: emit_unary_helper(j, rk, is_f64 ? (void *)nw_hlp_f64_floor : (void *)nw_hlp_f32_floor, 0, !is_f64); return;
            case 4: emit_unary_helper(j, rk, is_f64 ? (void *)nw_hlp_f64_trunc : (void *)nw_hlp_f32_trunc, 0, !is_f64); return;
            case 5: emit_unary_helper(j, rk, is_f64 ? (void *)nw_hlp_f64_nearest : (void *)nw_hlp_f32_nearest, 0, !is_f64); return;
            case 6: {
                VSlot a = pop_scalar(j); flush_a0(j); load_vslot(j, &a, RV_T0);
                rv_fmv_to_fp(&j->cb, is_f64, 0, RV_T0);
                rv_fsqrt(&j->cb, is_f64, 0, 0);
                rv_fmv_from_fp(&j->cb, is_f64, RV_A0, 0);
                push_reg(j, rk, RV_A0); return;
            }
            case 7: case 8: case 9: case 10: {
                VSlot b = pop_scalar(j), a = pop_scalar(j); flush_a0(j);
                load_pair(j, &a, RV_T0, &b, RV_T1);
                rv_fmv_to_fp(&j->cb, is_f64, 0, RV_T0);
                rv_fmv_to_fp(&j->cb, is_f64, 1, RV_T1);
                if (base == 7) rv_fadd(&j->cb, is_f64, 0, 0, 1);
                else if (base == 8) rv_fsub(&j->cb, is_f64, 0, 0, 1);
                else if (base == 9) rv_fmul(&j->cb, is_f64, 0, 0, 1);
                else rv_fdiv(&j->cb, is_f64, 0, 0, 1);
                rv_fmv_from_fp(&j->cb, is_f64, RV_A0, 0);
                push_reg(j, rk, RV_A0); return;
            }
            case 11: emit_binary_helper(j, rk, is_f64 ? (void *)nw_hlp_f64_min : (void *)nw_hlp_f32_min, !is_f64); return;
            case 12: emit_binary_helper(j, rk, is_f64 ? (void *)nw_hlp_f64_max : (void *)nw_hlp_f32_max, !is_f64); return;
            case 13: {
                VSlot b = pop_scalar(j), a = pop_scalar(j); flush_a0(j);
                load_pair(j, &a, RV_T0, &b, RV_T1);
                rv_fmv_to_fp(&j->cb, is_f64, 0, RV_T0);
                rv_fmv_to_fp(&j->cb, is_f64, 1, RV_T1);
                rv_fsgnj(&j->cb, is_f64, 0, 0, 1);
                rv_fmv_from_fp(&j->cb, is_f64, RV_A0, 0);
                push_reg(j, rk, RV_A0); return;
            }
        }
    }

    switch (op) {
        case 0xA7: { VSlot a = pop_scalar(j); flush_a0(j); load_vslot(j, &a, RV_T0); rv_sext_w(&j->cb, RV_A0, RV_T0); push_reg(j, NW_VAL_I32, RV_A0); return; }
        case 0xA8: emit_unary_helper(j, NW_VAL_I32, (void *)nw_hlp_i32_trunc_f32_s, 1, 1); return;
        case 0xA9: emit_unary_helper(j, NW_VAL_I32, (void *)nw_hlp_i32_trunc_f32_u, 1, 1); return;
        case 0xAA: emit_unary_helper(j, NW_VAL_I32, (void *)nw_hlp_i32_trunc_f64_s, 1, 0); return;
        case 0xAB: emit_unary_helper(j, NW_VAL_I32, (void *)nw_hlp_i32_trunc_f64_u, 1, 0); return;
        case 0xAC: { VSlot a = pop_scalar(j); flush_a0(j); load_vslot(j, &a, RV_T0); rv_sext_w(&j->cb, RV_A0, RV_T0); push_reg(j, NW_VAL_I64, RV_A0); return; }
        case 0xAD: { VSlot a = pop_scalar(j); flush_a0(j); load_vslot(j, &a, RV_T0); rv_zext_w(&j->cb, RV_A0, RV_T0); push_reg(j, NW_VAL_I64, RV_A0); return; }
        case 0xAE: emit_unary_helper(j, NW_VAL_I64, (void *)nw_hlp_i64_trunc_f32_s, 1, 1); return;
        case 0xAF: emit_unary_helper(j, NW_VAL_I64, (void *)nw_hlp_i64_trunc_f32_u, 1, 1); return;
        case 0xB0: emit_unary_helper(j, NW_VAL_I64, (void *)nw_hlp_i64_trunc_f64_s, 1, 0); return;
        case 0xB1: emit_unary_helper(j, NW_VAL_I64, (void *)nw_hlp_i64_trunc_f64_u, 1, 0); return;
        case 0xB2: case 0xB3: case 0xB4: case 0xB5:
        case 0xB7: case 0xB8: case 0xB9: case 0xBA: {
            int is_f64 = (op >= 0xB7);
            int is_unsigned = (op == 0xB3 || op == 0xB5 || op == 0xB8 || op == 0xBA);
            int sf = (op == 0xB4 || op == 0xB5 || op == 0xB9 || op == 0xBA);
            VSlot a = pop_scalar(j); flush_a0(j); load_vslot(j, &a, RV_T0);
            rv_fcvt_from_int(&j->cb, is_f64, sf, is_unsigned, 0, RV_T0);
            rv_fmv_from_fp(&j->cb, is_f64, RV_A0, 0);
            push_reg(j, is_f64 ? NW_VAL_F64 : NW_VAL_F32, RV_A0); return;
        }
        case 0xB6: {
            VSlot a = pop_scalar(j); flush_a0(j); load_vslot(j, &a, RV_T0);
            rv_fmv_to_fp(&j->cb, 1, 0, RV_T0);
            rv_fcvt_s_d(&j->cb, 0, 0);
            rv_fmv_from_fp(&j->cb, 0, RV_A0, 0);
            push_reg(j, NW_VAL_F32, RV_A0); return;
        }
        case 0xBB: {
            VSlot a = pop_scalar(j); flush_a0(j); load_vslot(j, &a, RV_T0);
            rv_fmv_to_fp(&j->cb, 0, 0, RV_T0);
            rv_fcvt_d_s(&j->cb, 0, 0);
            rv_fmv_from_fp(&j->cb, 1, RV_A0, 0);
            push_reg(j, NW_VAL_F64, RV_A0); return;
        }
        case 0xBC: case 0xBD: case 0xBE: case 0xBF: {
            static const uint8_t rks[4] = { NW_VAL_I32, NW_VAL_I64, NW_VAL_F32, NW_VAL_F64 };
            VSlot a = pop_scalar(j); flush_a0(j); load_vslot(j, &a, RV_A0);
            if (op == 0xBC || op == 0xBE) rv_sext_w(&j->cb, RV_A0, RV_A0);
            push_reg(j, rks[op - 0xBC], RV_A0); return;
        }
        case 0xC0: case 0xC1: case 0xC2: case 0xC3: case 0xC4: {
            VSlot a = pop_scalar(j); flush_a0(j); load_vslot(j, &a, RV_T0);
            if (op == 0xC0) { rv_slli(&j->cb, RV_A0, RV_T0, 56); rv_srai(&j->cb, RV_A0, RV_A0, 56); push_reg(j, NW_VAL_I32, RV_A0); }
            else if (op == 0xC1) { rv_slli(&j->cb, RV_A0, RV_T0, 48); rv_srai(&j->cb, RV_A0, RV_A0, 48); push_reg(j, NW_VAL_I32, RV_A0); }
            else if (op == 0xC2) { rv_slli(&j->cb, RV_A0, RV_T0, 56); rv_srai(&j->cb, RV_A0, RV_A0, 56); push_reg(j, NW_VAL_I64, RV_A0); }
            else if (op == 0xC3) { rv_slli(&j->cb, RV_A0, RV_T0, 48); rv_srai(&j->cb, RV_A0, RV_A0, 48); push_reg(j, NW_VAL_I64, RV_A0); }
            else { rv_sext_w(&j->cb, RV_A0, RV_T0); push_reg(j, NW_VAL_I64, RV_A0); }
            return;
        }
        default: j->err = 1; return;
    }
}

/* ---------- WasmGC (0xFB) ---------- */

static void emit_store_typed_field(Jit *j, uint8_t k, int addr_reg, int src_reg) {
    if (k == NW_VAL_I8) rv_sb(&j->cb, src_reg, addr_reg, 0);
    else if (k == NW_VAL_I16) rv_sh(&j->cb, src_reg, addr_reg, 0);
    else if (k == NW_VAL_I64 || k == NW_VAL_F64) rv_sd(&j->cb, src_reg, addr_reg, 0);
    else rv_sw(&j->cb, src_reg, addr_reg, 0);
}

static void emit_load_typed_field(Jit *j, uint8_t k, int sx, int dst_reg, int addr_reg, uint8_t *rk) {
    if (k == NW_VAL_I8) {
        if (sx) rv_lb(&j->cb, dst_reg, addr_reg, 0);
        else rv_lbu(&j->cb, dst_reg, addr_reg, 0);
        *rk = NW_VAL_I32;
    } else if (k == NW_VAL_I16) {
        if (sx) rv_lh(&j->cb, dst_reg, addr_reg, 0);
        else rv_lhu(&j->cb, dst_reg, addr_reg, 0);
        *rk = NW_VAL_I32;
    } else if (k == NW_VAL_I64 || k == NW_VAL_F64) {
        rv_ld(&j->cb, dst_reg, addr_reg, 0); *rk = k;
    } else {
        rv_lw(&j->cb, dst_reg, addr_reg, 0); *rk = k;
    }
}

static void emit_ref_test_code(Jit *j, int32_t raw_ht, int nullable, int reg_ref, int reg_out) {
    int32_t target_ht = j_heap_type(j, raw_ht);
    if (j->err) return;
    if (reg_ref != RV_A1) rv_mv(&j->cb, RV_A1, reg_ref);
    rv_mov_imm32(&j->cb, RV_A2, target_ht);
    rv_addi(&j->cb, RV_A3, RV_ZERO, nullable ? 1 : 0);
    emit_call_stub(j, NW_STUB_REF_TEST);
    if (reg_out != RV_A0) rv_mv(&j->cb, reg_out, RV_A0);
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
            rv_mov_u32(&j->cb, RV_A1, ct->size_bytes);
            rv_mov_imm32(&j->cb, RV_A2, (int32_t)ctid);
            rv_addi(&j->cb, RV_A3, RV_ZERO, sub == 1 ? 1 : 0);
            emit_call_stub(j, NW_STUB_STRUCT_ALLOC);

            if (sub == 0 && nf > 0) {
                rv_zext_w(&j->cb, RV_T0, RV_A0);
                rv_add(&j->cb, 1, RV_T1, RV_HEAP, RV_T0);
                for (uint32_t i = 0; i < nf; i++) {
                    load_vslot(j, &j->vs[base_sp + i], RV_T2);
                    rv_add_signed(&j->cb, RV_T3, RV_T1, fs[i].offset);
                    emit_store_typed_field(j, fs[i].kind, RV_T3, RV_T2);
                }
                rv_sext_w(&j->cb, RV_A0, RV_T0);
            } else {
                rv_sext_w(&j->cb, RV_A0, RV_A0);
            }
            while (j->sp > base_sp) (void)pop_vs(j);
            push_reg(j, NW_VAL_REF, RV_A0);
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
            flush_a0(j);
            load_vslot(j, &obj, RV_T0);
            emit_check_obj_type(j, RV_T0, ctid);
            rv_add(&j->cb, 1, RV_T1, RV_HEAP, RV_T0);
            rv_add_signed(&j->cb, RV_T1, RV_T1, fd.offset);
            uint8_t rk = NW_VAL_I32;
            emit_load_typed_field(j, fd.kind, sub == 3, RV_A0, RV_T1, &rk);
            push_reg(j, rk, RV_A0);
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
            flush_a0(j);
            load_pair(j, &obj, RV_T0, &val, RV_T1);
            emit_check_obj_type(j, RV_T0, ctid);
            rv_add(&j->cb, 1, RV_T2, RV_HEAP, RV_T0);
            rv_add_signed(&j->cb, RV_T2, RV_T2, fd.offset);
            emit_store_typed_field(j, fd.kind, RV_T2, RV_T1);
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
            load_vslot(j, &len_s, RV_A2);
            rv_sext_w(&j->cb, RV_A2, RV_A2);
            rv_mv(&j->cb, RV_A0, RV_VM);
            rv_mov_imm32(&j->cb, RV_A1, (int32_t)ctid);
            rv_mv(&j->cb, RV_A3, RV_GC_SP);
            emit_call_stub(j, NW_STUB_ARRAY_ALLOC);
            if (sub == 6) {
                VSlot init_s = pop_typed(j, ct->size_bytes == NW_VAL_REF);
                rv_addi(&j->cb, RV_SP, RV_SP, -16);
                rv_sd(&j->cb, RV_A0, RV_SP, 0);
                rv_mv(&j->cb, RV_T0, RV_A0);
                load_vslot(j, &init_s, RV_A3);
                if (ct->size_bytes != NW_VAL_I64 && ct->size_bytes != NW_VAL_F64) rv_zext_w(&j->cb, RV_A3, RV_A3);
                rv_zext_w(&j->cb, RV_T1, RV_T0);
                rv_add(&j->cb, 1, RV_T1, RV_HEAP, RV_T1);
                rv_lw(&j->cb, RV_A4, RV_T1, 4); /* len */
                rv_mv(&j->cb, RV_A0, RV_VM);
                rv_sext_w(&j->cb, RV_A1, RV_T0);
                rv_mv(&j->cb, RV_A2, RV_ZERO);
                rv_mov_imm32(&j->cb, RV_A5, (int32_t)ctid);
                emit_call_stub(j, NW_STUB_ARRAY_FILL);
                rv_ld(&j->cb, RV_A0, RV_SP, 0);
                rv_addi(&j->cb, RV_SP, RV_SP, 16);
            }
            push_reg(j, NW_VAL_REF, RV_A0);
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
            rv_mv(&j->cb, RV_A0, RV_VM);
            rv_mov_imm32(&j->cb, RV_A1, (int32_t)ctid);
            rv_mov_imm32(&j->cb, RV_A2, (int32_t)alen);
            rv_mv(&j->cb, RV_A3, RV_GC_SP);
            emit_call_stub(j, NW_STUB_ARRAY_ALLOC);
            rv_zext_w(&j->cb, RV_T0, RV_A0);
            rv_add(&j->cb, 1, RV_T1, RV_HEAP, RV_T0);
            for (uint32_t i = 0; i < alen; i++) {
                load_vslot(j, &j->vs[base_sp + i], RV_T2);
                rv_add_signed(&j->cb, RV_T3, RV_T1, (int32_t)(NW_OBJ_HDR_BYTES + i * ct->count));
                emit_store_typed_field(j, (uint8_t)ct->size_bytes, RV_T3, RV_T2);
            }
            while (j->sp > base_sp) (void)pop_vs(j);
            rv_sext_w(&j->cb, RV_T0, RV_T0);
            push_reg(j, NW_VAL_REF, RV_T0);
            return;
        }
        case 9: {
            uint32_t ltid = j_uleb32(j), didx = j_uleb32(j);
            uint32_t ctid = j_type_id(j, ltid, NW_TYPE_ARRAY);
            if (j->err || j->vm->types[ctid].size_bytes == NW_VAL_REF) { j->err = 1; return; }
            VSlot len_s = pop_scalar(j), off_s = pop_scalar(j);
            if (j->err) return;
            emit_sync_gc_sp(j);
            load_vslot(j, &off_s, RV_A4); rv_sext_w(&j->cb, RV_A4, RV_A4);
            load_vslot(j, &len_s, RV_A5); rv_sext_w(&j->cb, RV_A5, RV_A5);
            rv_mv(&j->cb, RV_A0, RV_VM);
            rv_mov_imm32(&j->cb, RV_A1, (int32_t)j->vm->funcs[j->func_id].mod_id);
            rv_mov_imm32(&j->cb, RV_A2, (int32_t)ctid);
            rv_mov_imm32(&j->cb, RV_A3, (int32_t)didx);
            rv_mv(&j->cb, RV_A6, RV_GC_SP);
            emit_call_stub(j, NW_STUB_ARRAY_DATA);
            push_reg(j, NW_VAL_REF, RV_A0);
            return;
        }
        case 11: case 12: case 13: {
            uint32_t ltid = j_uleb32(j);
            uint32_t ctid = j_type_id(j, ltid, NW_TYPE_ARRAY);
            if (j->err) return;
            const NwCanonType *ct = &j->vm->types[ctid];
            VSlot idx_s = pop_scalar(j), arr_s = pop_ref(j);
            if (j->err) return;
            flush_a0(j);
            load_pair(j, &arr_s, RV_T0, &idx_s, RV_T1);
            emit_check_obj_type(j, RV_T0, ctid);
            rv_zext_w(&j->cb, RV_T1, RV_T1);
            rv_add(&j->cb, 1, RV_T2, RV_HEAP, RV_T0);
            rv_lwu(&j->cb, RV_T3, RV_T2, 4);
            emit_bcond_stub(j, RV_BGEU, RV_T1, RV_T3, NW_STUB_TRAP_OOB_ARR);
            rv_addi(&j->cb, RV_T2, RV_T2, NW_OBJ_HDR_BYTES);
            uint32_t sh = ct->count == 1 ? 0 : (ct->count == 2 ? 1 : (ct->count == 4 ? 2 : 3));
            if (sh > 0) rv_slli(&j->cb, RV_T1, RV_T1, sh);
            rv_add(&j->cb, 1, RV_T2, RV_T2, RV_T1);
            uint8_t rk = NW_VAL_I32;
            emit_load_typed_field(j, (uint8_t)ct->size_bytes, sub == 12, RV_A0, RV_T2, &rk);
            push_reg(j, rk, RV_A0);
            return;
        }
        case 14: {
            uint32_t ltid = j_uleb32(j);
            uint32_t ctid = j_type_id(j, ltid, NW_TYPE_ARRAY);
            if (j->err) return;
            const NwCanonType *ct = &j->vm->types[ctid];
            flush_a0(j);
            VSlot val_s = pop_typed(j, ct->size_bytes == NW_VAL_REF);
            VSlot idx_s = pop_scalar(j), arr_s = pop_ref(j);
            if (j->err) return;
            load_vslot(j, &arr_s, RV_T0);
            emit_check_obj_type(j, RV_T0, ctid);
            load_vslot(j, &idx_s, RV_T1);
            rv_zext_w(&j->cb, RV_T1, RV_T1);
            rv_add(&j->cb, 1, RV_T2, RV_HEAP, RV_T0);
            rv_lwu(&j->cb, RV_T3, RV_T2, 4);
            emit_bcond_stub(j, RV_BGEU, RV_T1, RV_T3, NW_STUB_TRAP_OOB_ARR);
            rv_addi(&j->cb, RV_T2, RV_T2, NW_OBJ_HDR_BYTES);
            uint32_t sh = ct->count == 1 ? 0 : (ct->count == 2 ? 1 : (ct->count == 4 ? 2 : 3));
            if (sh > 0) rv_slli(&j->cb, RV_T1, RV_T1, sh);
            rv_add(&j->cb, 1, RV_T2, RV_T2, RV_T1);
            load_vslot(j, &val_s, RV_T3);
            emit_store_typed_field(j, (uint8_t)ct->size_bytes, RV_T2, RV_T3);
            return;
        }
        case 15: {
            VSlot arr_s = pop_ref(j);
            if (j->err) return;
            flush_a0(j);
            load_vslot(j, &arr_s, RV_A1);
            rv_sext_w(&j->cb, RV_A1, RV_A1);
            rv_mv(&j->cb, RV_A0, RV_VM);
            emit_call_stub(j, NW_STUB_ARRAY_LEN);
            push_reg(j, NW_VAL_I32, RV_A0);
            return;
        }
        case 16: {
            uint32_t ltid = j_uleb32(j);
            uint32_t ctid = j_type_id(j, ltid, NW_TYPE_ARRAY);
            if (j->err) return;
            const NwCanonType *ct = &j->vm->types[ctid];
            flush_a0(j);
            VSlot l = pop_scalar(j), v = pop_typed(j, ct->size_bytes == NW_VAL_REF);
            VSlot idx = pop_scalar(j), arr = pop_ref(j);
            if (j->err) return;
            load_vslot(j, &arr, RV_A1); rv_sext_w(&j->cb, RV_A1, RV_A1);
            load_vslot(j, &idx, RV_A2); rv_sext_w(&j->cb, RV_A2, RV_A2);
            load_vslot(j, &v, RV_A3);
            if (ct->size_bytes != NW_VAL_I64 && ct->size_bytes != NW_VAL_F64) rv_zext_w(&j->cb, RV_A3, RV_A3);
            load_vslot(j, &l, RV_A4); rv_sext_w(&j->cb, RV_A4, RV_A4);
            rv_mv(&j->cb, RV_A0, RV_VM);
            rv_mov_imm32(&j->cb, RV_A5, (int32_t)ctid);
            emit_call_stub(j, NW_STUB_ARRAY_FILL); return;
        }
        case 17: {
            uint32_t dlt = j_uleb32(j), slt = j_uleb32(j);
            uint32_t dct = j_type_id(j, dlt, NW_TYPE_ARRAY);
            uint32_t sct = j_type_id(j, slt, NW_TYPE_ARRAY);
            if (j->err || j->vm->types[dct].size_bytes != j->vm->types[sct].size_bytes ||
                j->vm->types[dct].count != j->vm->types[sct].count) { j->err = 1; return; }
            flush_a0(j);
            VSlot len = pop_scalar(j), si = pop_scalar(j), sr = pop_ref(j), di = pop_scalar(j), dr = pop_ref(j);
            if (j->err) return;
            load_vslot(j, &dr, RV_A1); rv_sext_w(&j->cb, RV_A1, RV_A1);
            load_vslot(j, &di, RV_A2); rv_sext_w(&j->cb, RV_A2, RV_A2);
            load_vslot(j, &sr, RV_A3); rv_sext_w(&j->cb, RV_A3, RV_A3);
            load_vslot(j, &si, RV_A4); rv_sext_w(&j->cb, RV_A4, RV_A4);
            load_vslot(j, &len, RV_A5); rv_sext_w(&j->cb, RV_A5, RV_A5);
            rv_mv(&j->cb, RV_A0, RV_VM);
            rv_mov_imm32(&j->cb, RV_A6, (int32_t)dct);
            emit_call_stub(j, NW_STUB_ARRAY_COPY); return;
        }
        case 20: case 21: {
            int32_t ht = j_sleb32(j);
            VSlot r = pop_ref(j);
            if (j->err) return;
            flush_a0(j);
            load_vslot(j, &r, RV_A1);
            emit_ref_test_code(j, ht, sub == 21, RV_A1, RV_A0);
            push_reg(j, NW_VAL_I32, RV_A0); return;
        }
        case 22: case 23: {
            int32_t ht = j_sleb32(j);
            int32_t target_ht = j_heap_type(j, ht);
            VSlot r = pop_ref(j);
            if (j->err) return;
            flush_a0(j);
            load_vslot(j, &r, RV_A1);
            rv_mov_imm32(&j->cb, RV_A2, target_ht);
            rv_addi(&j->cb, RV_A3, RV_ZERO, sub == 23 ? 1 : 0);
            emit_call_stub(j, NW_STUB_REF_CAST);
            push_reg(j, NW_VAL_REF, RV_A0); return;
        }
        case 24: case 25: {
            if (j->pos >= j->end) { j->err = 1; return; }
            uint8_t flags = j->code[j->pos++];
            uint32_t label = j_uleb32(j); (void)j_sleb32(j); int32_t ht2 = j_sleb32(j);
            if (j->err || flags > 3u) { j->err = 1; return; }
            VSlot r = pop_ref(j);
            if (j->err) return;
            flush_a0(j);
            load_vslot(j, &r, RV_T0);
            rv_addi(&j->cb, RV_SP, RV_SP, -16);
            rv_sd(&j->cb, RV_T0, RV_SP, 0);
            emit_ref_test_code(j, ht2, (flags & 2u) != 0, RV_T0, RV_A0);
            rv_ld(&j->cb, RV_T0, RV_SP, 0);
            rv_addi(&j->cb, RV_SP, RV_SP, 16);
            rv_mv(&j->cb, RV_T1, RV_A0);
            push_reg(j, NW_VAL_REF, RV_T0);
            flush_a0(j);
            size_t skip = rv_bcond_long(&j->cb, sub == 24 ? RV_BEQ : RV_BNE, RV_T1, RV_ZERO);
            emit_branch_to(j, label, 0);
            rv_patch_long(&j->cb, skip, j->cb.len); return;
        }
        case 26: case 27: {
            VSlot top = peek_vs(j);
            if (j->err || top.kind != NW_VAL_REF) { j->err = 1; return; }
            return;
        }
        case 28: {
            VSlot v = pop_scalar(j);
            if (j->err) return;
            flush_a0(j); load_vslot(j, &v, RV_T0);
            rv_slliw(&j->cb, RV_T0, RV_T0, 1);
            rv_ori(&j->cb, RV_A0, RV_T0, 1);
            push_reg(j, NW_VAL_REF, RV_A0); return;
        }
        case 29: case 30: {
            VSlot r = pop_ref(j);
            if (j->err) return;
            flush_a0(j); load_vslot(j, &r, RV_T0);
            rv_sext_w(&j->cb, RV_T0, RV_T0);
            emit_bcond_stub(j, RV_BEQ, RV_T0, RV_ZERO, NW_STUB_TRAP_NULL_REF);
            rv_andi(&j->cb, RV_T1, RV_T0, 1);
            emit_bcond_stub(j, RV_BEQ, RV_T1, RV_ZERO, NW_STUB_TRAP_BAD_CAST);
            if (sub == 29) rv_sraiw(&j->cb, RV_A0, RV_T0, 1);
            else rv_srliw(&j->cb, RV_A0, RV_T0, 1);
            push_reg(j, NW_VAL_I32, RV_A0); return;
        }
        default: j->err = 1; return;
    }
}

/* ---------- Misc (0xFC) ---------- */

static void emit_misc_op(Jit *j) {
    uint32_t sub = j_uleb32(j);
    if (j->err) return;
    switch (sub) {
        case 0: emit_unary_helper(j, NW_VAL_I32, (void *)nw_hlp_i32_trunc_sat_f32_s, 0, 1); return;
        case 1: emit_unary_helper(j, NW_VAL_I32, (void *)nw_hlp_i32_trunc_sat_f32_u, 0, 1); return;
        case 2: emit_unary_helper(j, NW_VAL_I32, (void *)nw_hlp_i32_trunc_sat_f64_s, 0, 0); return;
        case 3: emit_unary_helper(j, NW_VAL_I32, (void *)nw_hlp_i32_trunc_sat_f64_u, 0, 0); return;
        case 4: emit_unary_helper(j, NW_VAL_I64, (void *)nw_hlp_i64_trunc_sat_f32_s, 0, 1); return;
        case 5: emit_unary_helper(j, NW_VAL_I64, (void *)nw_hlp_i64_trunc_sat_f32_u, 0, 1); return;
        case 6: emit_unary_helper(j, NW_VAL_I64, (void *)nw_hlp_i64_trunc_sat_f64_s, 0, 0); return;
        case 7: emit_unary_helper(j, NW_VAL_I64, (void *)nw_hlp_i64_trunc_sat_f64_u, 0, 0); return;
        case 8: {
            uint32_t didx = j_uleb32(j);
            if (j->err || j->pos >= j->end || j->code[j->pos++] != 0) { j->err = 1; return; }
            flush_a0(j); VSlot l = pop_scalar(j), s = pop_scalar(j), d = pop_scalar(j);
            if (j->err) return;
            load_vslot(j, &d, RV_A3); rv_sext_w(&j->cb, RV_A3, RV_A3);
            load_vslot(j, &s, RV_A4); rv_sext_w(&j->cb, RV_A4, RV_A4);
            load_vslot(j, &l, RV_A5); rv_sext_w(&j->cb, RV_A5, RV_A5);
            rv_mv(&j->cb, RV_A0, RV_VM);
            rv_mov_imm32(&j->cb, RV_A1, (int32_t)j->vm->funcs[j->func_id].mod_id);
            rv_mov_imm32(&j->cb, RV_A2, (int32_t)didx);
            rv_call_abs(&j->cb, (void *)nw_hlp_mem_init); return;
        }
        case 9: {
            uint32_t didx = j_uleb32(j);
            if (j->err) return;
            flush_a0(j);
            rv_mv(&j->cb, RV_A0, RV_VM);
            rv_mov_imm32(&j->cb, RV_A1, (int32_t)j->vm->funcs[j->func_id].mod_id);
            rv_mov_imm32(&j->cb, RV_A2, (int32_t)didx);
            rv_call_abs(&j->cb, (void *)nw_hlp_data_drop); return;
        }
        case 10: {
            if (j->pos + 2 > j->end || j->code[j->pos] != 0 || j->code[j->pos + 1] != 0) { j->err = 1; return; }
            j->pos += 2;
            flush_a0(j); VSlot l = pop_scalar(j), s = pop_scalar(j), d = pop_scalar(j);
            if (j->err) return;
            load_vslot(j, &d, RV_A1); rv_sext_w(&j->cb, RV_A1, RV_A1);
            load_vslot(j, &s, RV_A2); rv_sext_w(&j->cb, RV_A2, RV_A2);
            load_vslot(j, &l, RV_A3); rv_sext_w(&j->cb, RV_A3, RV_A3);
            rv_mv(&j->cb, RV_A0, RV_VM);
            rv_call_abs(&j->cb, (void *)nw_hlp_mem_copy); return;
        }
        case 11: {
            if (j->pos >= j->end || j->code[j->pos++] != 0) { j->err = 1; return; }
            flush_a0(j); VSlot l = pop_scalar(j), v = pop_scalar(j), d = pop_scalar(j);
            if (j->err) return;
            load_vslot(j, &d, RV_A1); rv_sext_w(&j->cb, RV_A1, RV_A1);
            load_vslot(j, &v, RV_A2); rv_sext_w(&j->cb, RV_A2, RV_A2);
            load_vslot(j, &l, RV_A3); rv_sext_w(&j->cb, RV_A3, RV_A3);
            rv_mv(&j->cb, RV_A0, RV_VM);
            rv_call_abs(&j->cb, (void *)nw_hlp_mem_fill); return;
        }
        case 16: {
            uint32_t tidx = j_uleb32(j);
            if (j->err || tidx != 0) { j->err = 1; return; }
            flush_a0(j);
            rv_lw(&j->cb, RV_A0, RV_VM, (int32_t)offsetof(NwVM, table_size));
            push_reg(j, NW_VAL_I32, RV_A0); return;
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
            add_br_patch(cur, rv_j_long(&j->cb));
        }
        if (!parent_unreach) rv_patch_long(&j->cb, cur->if_false_patch, j->cb.len);
        j->sp = cur->entry_sp; j->a0_idx = -1;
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
                rv_lw(&j->cb, RV_T0, RV_VM, (int32_t)offsetof(NwVM, exn_sp));
                rv_addiw(&j->cb, RV_T0, RV_T0, -1);
                rv_sw(&j->cb, RV_T0, RV_VM, (int32_t)offsetof(NwVM, exn_sp));
            }
            if (b.res_kind != NW_VAL_VOID) {
                VSlot v = pop_typed(j, b.res_kind == NW_VAL_REF);
                if (j->err) { free(b.br_patches); j->ctrl[cidx].br_patches = NULL; return; }
                if (b.kind == CTRL_FUNC) {
                    load_vslot(j, &v, RV_A0);
                    if (b.res_kind != NW_VAL_I64 && b.res_kind != NW_VAL_F64) {
                        rv_zext_w(&j->cb, RV_A0, RV_A0);
                    }
                } else {
                    CtrlBlock tmp = b; tmp.kind = CTRL_BLOCK;
                    store_block_result(j, &tmp, &v);
                }
            }
            if (j->sp != b.entry_sp) { free(b.br_patches); j->ctrl[cidx].br_patches = NULL; j->err = 1; return; }
        }
        if (b.kind == CTRL_IF && !b.has_else && !parent_unreach) rv_patch_long(&j->cb, b.if_false_patch, j->cb.len);
        for (uint32_t i = 0; i < b.br_count; i++) rv_patch_long(&j->cb, b.br_patches[i], j->cb.len);
        free(b.br_patches);

        for (uint32_t i = 0; i < j->pad_count; i++) {
            if (j->pads[i].target_ctrl_idx == cidx && !j->pads[i].has_target) {
                j->pads[i].target_idx = (b.kind == CTRL_LOOP) ? b.loop_idx : j->cb.len;
                j->pads[i].has_target = 1;
            }
        }

        j->ctrl_sp--; j->sp = b.entry_sp; j->a0_idx = -1;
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
            if (cond.loc == VLOC_A0) {
                rv_sext_w(&j->cb, RV_T0, RV_A0);
                flush_all_locals(j);
            } else {
                flush_all_locals(j);
                load_vslot(j, &cond, RV_T0);
                rv_sext_w(&j->cb, RV_T0, RV_T0);
            }
            size_t fp = rv_bcond_long(&j->cb, RV_BEQ, RV_T0, RV_ZERO);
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
            rv_mv(&j->cb, RV_A0, RV_VM);
            rv_mv(&j->cb, RV_A1, RV_FP);
            rv_mv(&j->cb, RV_A2, RV_SP);
            rv_mv(&j->cb, RV_A3, RV_GC_BASE);
            rv_mov_imm64(&j->cb, RV_A4, (uint64_t)(uintptr_t)clauses);
            rv_lwu(&j->cb, RV_A5, RV_FP, -24);
            rv_mov_imm64(&j->cb, RV_T0, (uint64_t)nc << 32);
            rv_or(&j->cb, RV_A5, RV_A5, RV_T0);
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
            if (tt->count > 0) { load_vslot(j, &pl, RV_A2); rv_sext_w(&j->cb, RV_A2, RV_A2); }
            else rv_mv(&j->cb, RV_A2, RV_ZERO);
            rv_mv(&j->cb, RV_A0, RV_VM);
            rv_mov_imm32(&j->cb, RV_A1, (int32_t)gtid);
            rv_mv(&j->cb, RV_A3, RV_GC_SP);
            emit_call_stub(j, NW_STUB_THROW);
            cur->unreachable = 1; return;
        }
        case 0x0A: {
            VSlot exn = pop_ref(j);
            if (j->err) return;
            flush_a0(j);
            load_vslot(j, &exn, RV_A1); rv_sext_w(&j->cb, RV_A1, RV_A1);
            rv_mv(&j->cb, RV_A0, RV_VM);
            emit_call_stub(j, NW_STUB_THROW_REF);
            cur->unreachable = 1; return;
        }
        case 0x0C: { uint32_t lbl = j_uleb32(j); if (j->err) return; emit_branch_to(j, lbl, 1); cur->unreachable = 1; return; }
        case 0x0D: {
            uint32_t lbl = j_uleb32(j);
            VSlot cond = pop_scalar(j);
            if (j->err) return;
            if (cond.loc == VLOC_A0) {
                rv_sext_w(&j->cb, RV_T0, RV_A0);
            } else {
                flush_a0(j);
                load_vslot(j, &cond, RV_T0);
                rv_sext_w(&j->cb, RV_T0, RV_T0);
            }
            size_t skip = rv_bcond_long(&j->cb, RV_BEQ, RV_T0, RV_ZERO);
            emit_branch_to(j, lbl, 0);
            rv_patch_long(&j->cb, skip, j->cb.len);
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
            flush_a0(j);
            load_vslot(j, &idx, RV_T0);
            rv_zext_w(&j->cb, RV_T0, RV_T0);
            if (n < 8) {
                for (uint32_t i = 0; i < n && !j->err; i++) {
                    rv_addi(&j->cb, RV_T1, RV_ZERO, (int32_t)i);
                    size_t nx = rv_bcond_long(&j->cb, RV_BNE, RV_T0, RV_T1);
                    emit_branch_to(j, lbls[i], 0);
                    rv_patch_long(&j->cb, nx, j->cb.len);
                }
                if (!j->err) emit_branch_to(j, lbls[n], 1);
            } else {
                /* Compact O(1) 4-byte-per-entry relative jump table! */
                rv_mov_u32(&j->cb, RV_T1, n);
                size_t def_j = rv_bcond_long(&j->cb, RV_BGEU, RV_T0, RV_T1);
                size_t tbl_adr = rv_adr_long(&j->cb, RV_T1);
                rv_slli(&j->cb, RV_T2, RV_T0, 2);
                rv_add(&j->cb, 1, RV_T2, RV_T1, RV_T2);
                rv_lw(&j->cb, RV_T2, RV_T2, 0);
                rv_add(&j->cb, 1, RV_T2, RV_T1, RV_T2);
                rv_jr(&j->cb, RV_T2);
                size_t tbl_start = j->cb.len;
                rv_patch_long(&j->cb, tbl_adr, tbl_start);
                for (uint32_t i = 0; i < n; i++) rv_emit(&j->cb, 0);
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
                rv_patch_long(&j->cb, def_j, j->cb.len);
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
            flush_a0(j);
            VSlot cond = pop_scalar(j), v2 = pop_vs(j), v1 = pop_vs(j);
            if (j->err || (v1.kind == NW_VAL_REF) != (v2.kind == NW_VAL_REF)) { j->err = 1; return; }
            load_vslot(j, &cond, RV_T2);
            rv_sext_w(&j->cb, RV_T2, RV_T2);
            load_vslot(j, &v1, RV_T0);
            load_vslot(j, &v2, RV_T1);
            rv_mv(&j->cb, RV_A0, RV_T0);
            size_t keep = rv_b_short(&j->cb, RV_BNE, RV_T2, RV_ZERO);
            rv_mv(&j->cb, RV_A0, RV_T1);
            rv_patch_b_short(&j->cb, keep, j->cb.len);
            push_reg(j, v1.kind, RV_A0); return;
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
            if (op == 0x21 && v.loc == VLOC_A0) {
                int need_fl = 0;
                for (uint32_t i = 0; i < j->sp; i++) if (j->vs[i].loc == VLOC_LOCAL && j->vs[i].slot == li) need_fl = 1;
                if (need_fl) {
                    rv_mv(&j->cb, RV_T0, RV_A0);
                    flush_local_refs(j, li);
                    if (lm.kind == NW_VAL_REF) rv_sw(&j->cb, RV_T0, RV_GC_BASE, (int32_t)(lm.slot * 4u));
                    else if (lm.kind == NW_VAL_I64 || lm.kind == NW_VAL_F64) rv_sd(&j->cb, RV_T0, RV_FP, scalar_off(lm.slot));
                    else rv_sw(&j->cb, RV_T0, RV_FP, scalar_off(lm.slot));
                } else {
                    if (lm.kind == NW_VAL_REF) rv_sw(&j->cb, RV_A0, RV_GC_BASE, (int32_t)(lm.slot * 4u));
                    else if (lm.kind == NW_VAL_I64 || lm.kind == NW_VAL_F64) rv_sd(&j->cb, RV_A0, RV_FP, scalar_off(lm.slot));
                    else rv_sw(&j->cb, RV_A0, RV_FP, scalar_off(lm.slot));
                }
                return;
            }
            flush_a0(j);
            flush_local_refs(j, li);
            VSlot src_v = (op == 0x22) ? j->vs[j->sp - 1u] : v;
            load_vslot(j, &src_v, RV_T0);
            if (lm.kind == NW_VAL_REF) rv_sw(&j->cb, RV_T0, RV_GC_BASE, (int32_t)(lm.slot * 4u));
            else if (lm.kind == NW_VAL_I64 || lm.kind == NW_VAL_F64) rv_sd(&j->cb, RV_T0, RV_FP, scalar_off(lm.slot));
            else rv_sw(&j->cb, RV_T0, RV_FP, scalar_off(lm.slot));
            return;
        }
        case 0x23: {
            uint32_t gi = j_uleb32(j);
            if (j->err || gi >= j->mod->global_count) { j->err = 1; return; }
            uint32_t ggid = j->mod->global_map[gi];
            NwGlobalMeta gm = j->vm->global_metas[ggid];
            int sf = (gm.kind == NW_VAL_I64 || gm.kind == NW_VAL_F64) ? 1 : 0;
            flush_a0(j);
            rv_ld(&j->cb, RV_T0, RV_VM, (int32_t)offsetof(NwVM, globals));
            if (sf) rv_ld(&j->cb, RV_A0, RV_T0, (int32_t)(ggid * 8u));
            else rv_lw(&j->cb, RV_A0, RV_T0, (int32_t)(ggid * 8u));
            if (gm.flags & 2u) {
                size_t ready = rv_bcond_long(&j->cb, RV_BNE, RV_A0, RV_ZERO);
                emit_sync_gc_sp(j);
                rv_mov_imm32(&j->cb, RV_A1, (int32_t)ggid);
                emit_call_stub(j, NW_STUB_LAZY_GLOBAL);
                rv_patch_long(&j->cb, ready, j->cb.len);
            }
            push_reg(j, gm.kind, RV_A0);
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
            flush_a0(j);
            load_vslot(j, &v, RV_T0);
            if (!sf) rv_zext_w(&j->cb, RV_T0, RV_T0);
            rv_ld(&j->cb, RV_T1, RV_VM, (int32_t)offsetof(NwVM, globals));
            rv_sd(&j->cb, RV_T0, RV_T1, (int32_t)(ggid * 8u));
            return;
        }
        case 0x25: {
            uint32_t tidx = j_uleb32(j);
            if (j->err || tidx != 0) { j->err = 1; return; }
            VSlot idx = pop_scalar(j);
            if (j->err) return;
            flush_a0(j);
            load_vslot(j, &idx, RV_T0);
            rv_zext_w(&j->cb, RV_T0, RV_T0);
            rv_lwu(&j->cb, RV_T1, RV_VM, (int32_t)offsetof(NwVM, table_size));
            emit_bcond_stub(j, RV_BGEU, RV_T0, RV_T1, NW_STUB_TRAP_OOB_ARR);
            rv_ld(&j->cb, RV_T1, RV_VM, (int32_t)offsetof(NwVM, table_funcs));
            rv_slli(&j->cb, RV_T0, RV_T0, 2);
            rv_add(&j->cb, 1, RV_T1, RV_T1, RV_T0);
            rv_lw(&j->cb, RV_A0, RV_T1, 0);
            push_reg(j, NW_VAL_REF, RV_A0); return;
        }
        case 0x26: {
            uint32_t tidx = j_uleb32(j);
            if (j->err || tidx != 0) { j->err = 1; return; }
            VSlot val = pop_ref(j), idx = pop_scalar(j);
            if (j->err) return;
            flush_a0(j);
            load_pair(j, &idx, RV_A1, &val, RV_A2);
            rv_sext_w(&j->cb, RV_A1, RV_A1);
            rv_sext_w(&j->cb, RV_A2, RV_A2);
            rv_mv(&j->cb, RV_A0, RV_VM);
            emit_call_stub(j, NW_STUB_TABLE_SET); return;
        }
        case 0x3F: {
            if (j->pos >= j->end || j->code[j->pos++] != 0) { j->err = 1; return; }
            flush_a0(j);
            rv_ld(&j->cb, RV_T0, RV_VM, (int32_t)offsetof(NwVM, mem_size));
            rv_srli(&j->cb, RV_A0, RV_T0, 16);
            push_reg(j, NW_VAL_I32, RV_A0); return;
        }
        case 0x40: {
            if (j->pos >= j->end || j->code[j->pos++] != 0) { j->err = 1; return; }
            VSlot d = pop_scalar(j);
            if (j->err) return;
            flush_a0(j);
            load_vslot(j, &d, RV_A1); rv_sext_w(&j->cb, RV_A1, RV_A1);
            rv_mv(&j->cb, RV_A0, RV_VM);
            rv_call_abs(&j->cb, (void *)nw_mem_grow);
            push_reg(j, NW_VAL_I32, RV_A0); return;
        }
        case 0x41: push_vs(j, (VSlot){ NW_VAL_I32, VLOC_IMM, 0, (uint32_t)j_sleb32(j) }); return;
        case 0x42: push_vs(j, (VSlot){ NW_VAL_I64, VLOC_IMM, 0, (uint64_t)j_sleb64(j) }); return;
        case 0x43: { uint32_t v = 0; if (j->pos + 4 > j->end) { j->err = 1; return; } memcpy(&v, j->code + j->pos, 4); j->pos += 4; push_vs(j, (VSlot){ NW_VAL_F32, VLOC_IMM, 0, v }); return; }
        case 0x44: { uint64_t v = 0; if (j->pos + 8 > j->end) { j->err = 1; return; } memcpy(&v, j->code + j->pos, 8); j->pos += 8; push_vs(j, (VSlot){ NW_VAL_F64, VLOC_IMM, 0, v }); return; }
        case 0xD0: (void)j_sleb32(j); push_vs(j, (VSlot){ NW_VAL_REF, VLOC_IMM, 0, NW_REF_NULL }); return;
        case 0xD1: {
            VSlot r = pop_ref(j); if (j->err) return;
            flush_a0(j); load_vslot(j, &r, RV_T0); rv_sext_w(&j->cb, RV_T0, RV_T0);
            rv_sltiu(&j->cb, RV_A0, RV_T0, 1);
            push_reg(j, NW_VAL_I32, RV_A0); return;
        }
        case 0xD2: { uint32_t lfi = j_uleb32(j); if (j->err || lfi >= j->mod->func_count) { j->err = 1; return; } push_vs(j, (VSlot){ NW_VAL_REF, VLOC_IMM, 0, NW_MAKE_FUNC(j->mod->func_map[lfi]) }); return; }
        case 0xD3: {
            VSlot b = pop_ref(j), a = pop_ref(j); if (j->err) return;
            flush_a0(j); load_pair(j, &a, RV_T0, &b, RV_T1);
            rv_sext_w(&j->cb, RV_T0, RV_T0); rv_sext_w(&j->cb, RV_T1, RV_T1);
            rv_xor(&j->cb, RV_T2, RV_T0, RV_T1); rv_sltiu(&j->cb, RV_A0, RV_T2, 1);
            push_reg(j, NW_VAL_I32, RV_A0); return;
        }
        case 0xD4: {
            VSlot r = pop_ref(j); if (j->err) return;
            flush_a0(j); load_vslot(j, &r, RV_A0); rv_sext_w(&j->cb, RV_A0, RV_A0);
            emit_bcond_stub(j, RV_BEQ, RV_A0, RV_ZERO, NW_STUB_TRAP_NULL_REF);
            push_reg(j, NW_VAL_REF, RV_A0); return;
        }
        case 0xD5: {
            uint32_t lbl = j_uleb32(j);
            VSlot r = pop_ref(j);
            if (j->err) return;
            flush_a0(j);
            load_vslot(j, &r, RV_T4); rv_sext_w(&j->cb, RV_T4, RV_T4);
            size_t nn = rv_bcond_long(&j->cb, RV_BNE, RV_T4, RV_ZERO);
            emit_branch_to(j, lbl, 0);
            rv_patch_long(&j->cb, nn, j->cb.len);
            push_reg(j, NW_VAL_REF, RV_T4); return;
        }
        case 0xD6: {
            uint32_t lbl = j_uleb32(j);
            flush_a0(j);
            VSlot r = peek_vs(j);
            if (j->err || r.kind != NW_VAL_REF) { j->err = 1; return; }
            load_vslot(j, &r, RV_T0); rv_sext_w(&j->cb, RV_T0, RV_T0);
            size_t iz = rv_bcond_long(&j->cb, RV_BEQ, RV_T0, RV_ZERO);
            emit_branch_to(j, lbl, 0);
            rv_patch_long(&j->cb, iz, j->cb.len);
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
        nw_set_error(vm, "RV64 JIT invalid func_id %u", func_id);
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
    j.a0_idx = -1;

    uint32_t n_groups = j_uleb32(&j), n_params = ft->count;
    const uint8_t *pkinds = &vm->sig_bytes[ft->data_off];
    uint32_t lcap = n_params + 32;
    j.locals = (LocalMap *)malloc(lcap * sizeof(LocalMap));
    if (!j.locals) {
        vm->trap_code = NW_TRAP_OOM;
        nw_set_error(vm, "RV64 JIT OOM allocating locals");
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
        nw_set_error(vm, "RV64 JIT invalid local group count func %u", func_id);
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
    rv_addi(&j.cb, RV_SP, RV_SP, -16);
    rv_sd(&j.cb, RV_FP, RV_SP, 0);
    rv_sd(&j.cb, RV_RA, RV_SP, 8);
    rv_mv(&j.cb, RV_FP, RV_SP);

    /* Reserve 2 fixed insns (lui + addiw) for frame_bytes + sub sp, sp, t6 */
    size_t frame_sz_idx = j.cb.len;
    rv_lui(&j.cb, RV_T6, 0);
    rv_addiw(&j.cb, RV_T6, RV_T6, 0);
    rv_sub(&j.cb, 1, RV_SP, RV_SP, RV_T6);

    rv_sd(&j.cb, RV_GC_BASE, RV_FP, -16);
    rv_add_signed(&j.cb, RV_GC_BASE, RV_GC_SP, -(int32_t)(j.n_ref_params * 4u));
    rv_sd(&j.cb, RV_GC_BASE, RV_FP, -8);

    size_t gc_sz_idx = j.cb.len;
    rv_lui(&j.cb, RV_T3, 0);
    rv_addiw(&j.cb, RV_T3, RV_T3, 0);
    emit_call_stub(&j, NW_STUB_PROLOGUE);

    if (j.pos < j.end && memchr(j.code + j.pos, 0x1F, j.end - j.pos) != NULL) {
        rv_lw(&j.cb, RV_T0, RV_VM, (int32_t)offsetof(NwVM, exn_sp));
        rv_sw(&j.cb, RV_T0, RV_FP, -24);
    }

    uint32_t extra_refs = j.n_ref_locals - j.n_ref_params;
    if (extra_refs > 0) {
        if (extra_refs <= 8) {
            for (uint32_t i = j.n_ref_params; i < j.n_ref_locals; i++) {
                rv_sw(&j.cb, RV_ZERO, RV_GC_BASE, (int32_t)(i * 4u));
            }
        } else {
            rv_add_signed(&j.cb, RV_T0, RV_GC_BASE, (int32_t)(j.n_ref_params * 4u));
            rv_mov_imm32(&j.cb, RV_T1, (int32_t)extra_refs);
            size_t zl = j.cb.len;
            rv_sw(&j.cb, RV_ZERO, RV_T0, 0);
            rv_addi(&j.cb, RV_T0, RV_T0, 4);
            rv_addiw(&j.cb, RV_T1, RV_T1, -1);
            size_t zb = rv_b_short(&j.cb, RV_BNE, RV_T1, RV_ZERO);
            rv_patch_b_short(&j.cb, zb, zl);
        }
    }

    for (uint32_t i = 0; i < n_scalar_params; i++) {
        if (i < 8) {
            rv_sd(&j.cb, RV_A0 + (int)i, RV_FP, scalar_off(i));
        } else {
            rv_ld(&j.cb, RV_T0, RV_FP, (int32_t)(16u + (i - 8u) * 8u));
            rv_sd(&j.cb, RV_T0, RV_FP, scalar_off(i));
        }
    }
    uint32_t extra_sc = j.n_scalar_locals - n_scalar_params;
    if (extra_sc > 0) {
        if (extra_sc <= 8) {
            for (uint32_t i = n_scalar_params; i < j.n_scalar_locals; i++) {
                rv_sd(&j.cb, RV_ZERO, RV_FP, scalar_off(i));
            }
        } else {
            rv_add_signed(&j.cb, RV_T0, RV_FP, scalar_off(n_scalar_params));
            rv_mov_imm32(&j.cb, RV_T1, (int32_t)extra_sc);
            size_t sl = j.cb.len;
            rv_sd(&j.cb, RV_ZERO, RV_T0, 0);
            rv_addi(&j.cb, RV_T0, RV_T0, -8);
            rv_addiw(&j.cb, RV_T1, RV_T1, -1);
            size_t sb = rv_b_short(&j.cb, RV_BNE, RV_T1, RV_ZERO);
            rv_patch_b_short(&j.cb, sb, sl);
        }
    }

    push_ctrl(&j, (CtrlBlock){ CTRL_FUNC, (uint8_t)ft->size_bytes, 0, 0, 0, j.n_ref_locals, 0, 0, 0, NULL, 0, 0 });
    while (!j.err && j.ctrl_sp > 0 && j.pos < j.end) compile_one_op(&j, j.code[j.pos++]);

    if (j.err || j.ctrl_sp != 0 || j.pos != j.end || j.cb.oom) {
        for (uint32_t i = 0; i < j.ctrl_sp; i++) free(j.ctrl[i].br_patches);
        free(j.locals); free(j.vs); free(j.g_live); free(j.ctrl); free(j.pads); free(j.relocs); free(j.cb.buf);
        vm->trap_code = j.cb.oom ? NW_TRAP_OOM : NW_TRAP_COMPILE_ERR;
        nw_set_error(vm, "RV64 JIT compile err func %u (mod %u, off %zu/%zu)", func_id, fm->mod_id, j.pos, j.end);
        return NULL;
    }

    /* Epilogue */
    rv_mv(&j.cb, RV_GC_SP, RV_GC_BASE);
    rv_ld(&j.cb, RV_GC_BASE, RV_FP, -16);
    rv_mv(&j.cb, RV_SP, RV_FP);
    rv_ld(&j.cb, RV_RA, RV_SP, 8);
    rv_ld(&j.cb, RV_FP, RV_SP, 0);
    rv_addi(&j.cb, RV_SP, RV_SP, 16);
    rv_ret(&j.cb);

    /* Catch landing pads */
    for (uint32_t i = 0; i < j.pad_count; i++) {
        PendingPad *pd = &j.pads[i];
        pd->pad_idx = j.cb.len;
        if (pd->kind == 1 || pd->kind == 3) {
            int32_t off = (pd->kind == 1) ? (int32_t)offsetof(NwVM, caught_val1) : (int32_t)offsetof(NwVM, caught_val0);
            rv_lwu(&j.cb, RV_A0, RV_VM, off);
            if (pd->target_ctrl_idx != 0) rv_sw(&j.cb, RV_A0, RV_GC_BASE, (int32_t)(pd->target_g_slot * 4u));
        }
        size_t jp = rv_j_long(&j.cb);
        rv_patch_long(&j.cb, jp, pd->target_idx);
    }

    uint32_t frame_bytes = (32u + (j.n_scalar_locals + j.max_sp) * 8u + 15u) & ~15u;
    uint32_t gc_bytes = (j.max_g_slots + 8u) * 4u;
    rv_patch_lui_addiw(&j.cb, frame_sz_idx, RV_T6, (int32_t)frame_bytes);
    rv_patch_lui_addiw(&j.cb, gc_sz_idx, RV_T3, (int32_t)gc_bytes);

    size_t code_bytes = j.cb.len * 4u;
    uint8_t *exec_ptr = (uint8_t *)jit_alloc_code(vm, code_bytes);
    if (!exec_ptr) {
        free(j.locals); free(j.vs); free(j.g_live); free(j.ctrl); free(j.pads); free(j.relocs); free(j.cb.buf);
        vm->trap_code = NW_TRAP_OOM;
        nw_set_error(vm, "RV64 JIT arena exhausted");
        return NULL;
    }

    if (!nw_jit_write_begin(exec_ptr, code_bytes)) {
        free(j.locals); free(j.vs); free(j.g_live); free(j.ctrl); free(j.pads); free(j.relocs); free(j.cb.buf);
        vm->trap_code = NW_TRAP_OOM;
        nw_set_error(vm, "RV64 JIT W^X write protect failed");
        return NULL;
    }
    memcpy(exec_ptr, j.cb.buf, code_bytes);
    uint32_t *insns = (uint32_t *)exec_ptr;
    for (uint32_t i = 0; i < j.reloc_count; i++) {
        size_t idx = j.relocs[i].insn_idx;
        uint8_t *src = exec_ptr + idx * 4u;
        uint8_t *dst = (uint8_t *)vm->jit->stubs[j.relocs[i].stub_id];
        int32_t rel = (int32_t)(dst - src);
        uint32_t hi = 0; int32_t lo = 0;
        rv_split_rel32(rel, &hi, &lo);
        insns[idx]     = (insns[idx] & 0x00000FFFu) | (hi & 0xFFFFF000u);
        insns[idx + 1] = (insns[idx + 1] & 0x000FFFFFu) | (((uint32_t)lo & 0xFFFu) << 20);
    }
    if (!nw_jit_write_end(exec_ptr, code_bytes)) {
        free(j.locals); free(j.vs); free(j.g_live); free(j.ctrl); free(j.pads); free(j.relocs); free(j.cb.buf);
        vm->trap_code = NW_TRAP_OOM;
        nw_set_error(vm, "RV64 JIT W^X exec protect failed");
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

#endif /* NW_BACKEND_RV64 */
