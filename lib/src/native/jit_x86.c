#include "nanowasm.h"
#include "jit_x86_emit.h"

#if NW_BACKEND_X86

#include <stddef.h>
#include <stdlib.h>
#include <string.h>

/* ============================================================================
 * Cross-Platform x86-32 (IA-32 / i686 + SSE2) Lazy Baseline JIT (Android/Linux)
 *   - EBX = NwVM *vm (constant, callee-saved)
 *   - ESI = uint32_t *fn_gc_base (pinned per-function GC ref local/temp base)
 *   - EDI = uint8_t *gc_base (constant 2x semispace base)
 *   - EBP = FP, ESP always 16-byte aligned right before every CALL
 *   - VLOC_EAX: 1-slot Top-of-Stack accumulator (EAX for 32-bit, EDX:EAX for 64-bit)
 *   - Internal Wasm calling convention:
 *       - Scalar args on stack at [ebp + 8 + i * 8] (8-byte slots, 16-byte aligned)
 *       - Ref args on gc_stack ending at incoming ECX (callee sets ESI = ECX - n_ref_params*4)
 *       - Return value in EAX (32-bit) or EDX:EAX (64-bit)
 *   - All shared stubs in page 0 reachable by 5-byte rel32 CALL/JMP/Jcc (±2 GiB)
 * ============================================================================ */

#define NW_JIT_ARENA_MAX   (16u * 1024u * 1024u)
#define NW_JIT_COMMIT_STEP (64u * 1024u)

/* Fixed frame scratch slot below EBP:
 *   [ebp - 4]  = new fn_gc_base (reloaded by unwind_stub)
 *   [ebp - 8]  = caller saved fn_gc_base
 *   [ebp - 12] = fn_exn_base (when 0x1F try_table present)
 *   [ebp - 16] = reserved
 *   [ebp - 24 .. ebp - 17] = 8-byte compiler scratch slot (SCRATCH_OFF)
 *   [ebp - 32 - slot * 8]  = 8-byte scalar local/temp slots
 */
#define X86_SCRATCH_OFF (-24)

typedef enum {
    NW_STUB_CALL_DISPATCH  = 0,
    NW_STUB_INTERRUPT      = 1,
    NW_STUB_STRUCT_ALLOC   = 2,
    NW_STUB_STRUCT_ALLOC_Z = 3,
    NW_STUB_LAZY_GLOBAL    = 4,
    NW_STUB_TRAP_UNREACH   = 5,
    NW_STUB_TRAP_OOB_MEM   = 6,
    NW_STUB_TRAP_NULL_REF  = 7,
    NW_STUB_TRAP_BAD_CAST  = 8,
    NW_STUB_TRAP_OOB_ARR   = 9,
    NW_STUB_TRAP_DIV_ZERO  = 10,
    NW_STUB_TRAP_INT_OVF   = 11,
    NW_STUB_TRAP_STK_OVF   = 12,
    NW_STUB_PROLOGUE       = 13,
    NW_STUB_REF_TEST       = 14,
    NW_STUB_REF_CAST       = 15,
    NW_STUB_ARRAY_ALLOC    = 16,
    NW_STUB_ARRAY_DATA     = 17,
    NW_STUB_ARRAY_COPY     = 18,
    NW_STUB_ARRAY_FILL     = 19,
    NW_STUB_PUSH_EXN       = 20,
    NW_STUB_THROW          = 21,
    NW_STUB_THROW_REF      = 22,
    NW_STUB_TABLE_LOOKUP   = 23,
    NW_STUB_CALL_REF_LKP   = 24,
    NW_STUB_CHECK_OBJ      = 25,
    NW_STUB_ARRAY_LEN      = 26,
    NW_STUB_TABLE_SET      = 27,
    NW_STUB_COUNT          = 28,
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

static int x86_grow(X86Buf *c, size_t need) {
    if (c->oom) return 0;
    size_t ncap = c->cap ? c->cap * 2 : 256;
    while (ncap < c->len + need) ncap *= 2;
    uint8_t *nb = (uint8_t *)realloc(c->buf, ncap);
    if (!nb) { c->oom = 1; return 0; }
    c->buf = nb;
    c->cap = ncap;
    return 1;
}

static void *jit_alloc_code(NwVM *vm, size_t bytes) {
    NwJitArena *a = vm->jit;
    size_t page = nw_os_page_size();
    bytes = (bytes + 15u) & ~15u;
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

static void *copy_stub(NwVM *vm, X86Buf *cb) {
    if (cb->oom) { free(cb->buf); memset(cb, 0, sizeof(*cb)); return NULL; }
    void *code = jit_alloc_code(vm, cb->len);
    if (code) {
        if (!nw_jit_write_begin(code, cb->len)) {
            free(cb->buf); memset(cb, 0, sizeof(*cb)); return NULL;
        }
        memcpy(code, cb->buf, cb->len);
        if (!nw_jit_write_end(code, cb->len)) {
            free(cb->buf); memset(cb, 0, sizeof(*cb)); return NULL;
        }
        nw_jit_flush_icache(code, cb->len);
    }
    free(cb->buf);
    memset(cb, 0, sizeof(*cb));
    return code;
}

/* ---------- Shared Compact Stubs (Page 0 of JIT Arena) ---------- */

/* Call dispatch: EAX = func_id, ECX = gc_sp (ESP % 16 == 12 on entry); tail-jumps to compiled fn */
static void *emit_call_dispatch_stub(NwVM *vm) {
    X86Buf cb = {0};
    x86_load(&cb, X86_EDX, X86_VM, (int32_t)offsetof(NwVM, func_offs));
    x86_load_sib(&cb, X86_EDX, X86_EDX, X86_EAX, 2, 0);
    x86_test_rr(&cb, X86_EDX, X86_EDX);
    size_t slow = x86_jcc_rel32(&cb, X86_E);
    x86_alu_rm(&cb, 0x03, X86_EDX, X86_VM, (int32_t)offsetof(NwVM, jit_base));
    x86_jmp_reg(&cb, X86_EDX);

    x86_patch_rel32(&cb, slow, cb.len);
    /* ESP % 16 == 12 -> sub 12 => ESP % 16 == 0 */
    x86_sub_ri(&cb, X86_ESP, 12);
    x86_store(&cb, X86_ESP, 0, X86_VM);
    x86_store(&cb, X86_ESP, 4, X86_EAX);
    x86_store(&cb, X86_ESP, 8, X86_ECX);
    x86_call_abs(&cb, (void *)nw_jit_compile_func);
    x86_load(&cb, X86_ECX, X86_ESP, 8);
    x86_add_ri(&cb, X86_ESP, 12);
    x86_jmp_reg(&cb, X86_EAX);
    return copy_stub(vm, &cb);
}

static void *emit_interrupt_stub(NwVM *vm) {
    X86Buf cb = {0};
    x86_sub_ri(&cb, X86_ESP, 12); /* ESP % 16 == 0 */
    x86_store(&cb, X86_ESP, 0, X86_VM);
    x86_call_abs(&cb, (void *)nw_vm_check_interrupt);
    x86_add_ri(&cb, X86_ESP, 12);
    x86_ret(&cb);
    return copy_stub(vm, &cb);
}

/* Struct alloc: EAX = size_bytes, EDX = ctid, ECX = gc_sp -> EAX = ref */
static void *emit_struct_alloc_stub(NwVM *vm, int zero_fields) {
    X86Buf cb = {0};
    x86_push(&cb, X86_ECX); /* save gc_sp */
    x86_load(&cb, X86_ECX, X86_VM, (int32_t)offsetof(NwVM, gc_bump));
    x86_alu_rr(&cb, 0x01, X86_EAX, X86_ECX); /* EAX = new_bump = old_bump + size_bytes */
    size_t slow_ovf = x86_jcc_rel32(&cb, X86_B); /* CF=1 overflow */
    x86_alu_rm(&cb, 0x3B, X86_EAX, X86_VM, (int32_t)offsetof(NwVM, gc_limit));
    size_t slow_lim = x86_jcc_rel32(&cb, X86_A);

    x86_store(&cb, X86_VM, (int32_t)offsetof(NwVM, gc_bump), X86_EAX);
    x86_store_sib(&cb, X86_HEAP, X86_ECX, 0, 0, X86_EDX);
    x86_store_imm32_sib(&cb, X86_HEAP, X86_ECX, 0, 4, 0);

    if (zero_fields) {
        x86_lea_disp(&cb, X86_EDX, X86_ECX, 8);
        size_t zloop = cb.len;
        x86_alu_rr(&cb, 0x39, X86_EDX, X86_EAX);
        size_t zdone = x86_jcc_rel32(&cb, X86_AE);
        x86_store_imm32_sib(&cb, X86_HEAP, X86_EDX, 0, 0, 0);
        x86_store_imm32_sib(&cb, X86_HEAP, X86_EDX, 0, 4, 0);
        x86_add_ri(&cb, X86_EDX, 8);
        size_t zback = x86_jmp_rel32(&cb);
        x86_patch_rel32(&cb, zback, zloop);
        x86_patch_rel32(&cb, zdone, cb.len);
    }

    x86_mov_rr(&cb, X86_EAX, X86_ECX);
    x86_pop(&cb, X86_ECX);
    x86_ret(&cb);

    /* Slow path: recover size_bytes = EAX - ECX, pop gc_sp into ECX */
    x86_patch_rel32(&cb, slow_ovf, cb.len);
    x86_patch_rel32(&cb, slow_lim, cb.len);
    x86_alu_rr(&cb, 0x29, X86_EAX, X86_ECX);
    x86_pop(&cb, X86_ECX); /* ESP % 16 == 12 */
    x86_sub_ri(&cb, X86_ESP, 28); /* ESP % 16 == 0 */
    x86_store(&cb, X86_ESP, 0, X86_VM);
    x86_store(&cb, X86_ESP, 4, X86_EAX);
    x86_store(&cb, X86_ESP, 8, X86_EDX);
    x86_store_imm32(&cb, X86_ESP, 12, 0);
    x86_store(&cb, X86_ESP, 16, X86_ECX);
    x86_call_abs(&cb, (void *)nw_gc_alloc_slow);
    x86_add_ri(&cb, X86_ESP, 28);
    x86_ret(&cb);
    return copy_stub(vm, &cb);
}

/* Lazy global: EAX = global_id, ECX = gc_sp -> EAX = ref */
static void *emit_lazy_global_stub(NwVM *vm) {
    X86Buf cb = {0};
    x86_sub_ri(&cb, X86_ESP, 12); /* ESP % 16 == 0 */
    x86_store(&cb, X86_ESP, 0, X86_VM);
    x86_store(&cb, X86_ESP, 4, X86_EAX);
    x86_store(&cb, X86_ESP, 8, X86_ECX);
    x86_call_abs(&cb, (void *)nw_eval_lazy_global);
    x86_add_ri(&cb, X86_ESP, 12);
    x86_ret(&cb);
    return copy_stub(vm, &cb);
}

/* Entered via JMP/Jcc (ESP % 16 == 0) */
static void *emit_trap_stub(NwVM *vm, uint32_t trap_code) {
    X86Buf cb = {0};
    x86_and_ri(&cb, X86_ESP, -16);
    x86_sub_ri(&cb, X86_ESP, 16);
    x86_store(&cb, X86_ESP, 0, X86_VM);
    x86_store_imm32(&cb, X86_ESP, 4, trap_code);
    x86_call_abs(&cb, (void *)nw_vm_trap);
    return copy_stub(vm, &cb);
}

/* Tail-jump C stub: called via CALL rel32 with cdecl args already on stack */
static void *emit_c_stub(NwVM *vm, void *fn) {
    X86Buf cb = {0};
    x86_mov_ri(&cb, X86_EAX, (uint32_t)(uintptr_t)fn);
    x86_jmp_reg(&cb, X86_EAX);
    return copy_stub(vm, &cb);
}

/* Prologue guard: EAX = gc_bytes (ESP % 16 == 12 on entry) */
static void *emit_prologue_stub(NwVM *vm) {
    X86Buf cb = {0};
    x86_alu_rm(&cb, 0x3B, X86_ESP, X86_VM, (int32_t)offsetof(NwVM, stack_limit));
    size_t ovf1 = x86_jcc_rel32(&cb, X86_B);

    x86_lea_sib(&cb, X86_EDX, X86_GC_BASE, X86_EAX, 0, 0);
    x86_alu_rm(&cb, 0x3B, X86_EDX, X86_VM, (int32_t)offsetof(NwVM, gc_stack_limit));
    size_t ovf2 = x86_jcc_rel32(&cb, X86_A);

    x86_dec_mem(&cb, X86_VM, (int32_t)offsetof(NwVM, interrupt_ctr));
    size_t intr = x86_jcc_rel32(&cb, X86_LE);
    x86_ret(&cb);

    x86_patch_rel32(&cb, ovf1, cb.len);
    x86_patch_rel32(&cb, ovf2, cb.len);
    x86_sub_ri(&cb, X86_ESP, 12); /* ESP % 16 == 0 */
    x86_store(&cb, X86_ESP, 0, X86_VM);
    x86_store_imm32(&cb, X86_ESP, 4, NW_TRAP_STACK_OVERFLOW);
    x86_call_abs(&cb, (void *)nw_vm_trap);

    x86_patch_rel32(&cb, intr, cb.len);
    x86_sub_ri(&cb, X86_ESP, 12); /* ESP % 16 == 0 */
    x86_store(&cb, X86_ESP, 0, X86_VM);
    x86_call_abs(&cb, (void *)nw_vm_check_interrupt);
    x86_add_ri(&cb, X86_ESP, 12);
    x86_ret(&cb);
    return copy_stub(vm, &cb);
}

/* Fast ref.test: EAX = ref, EDX = target_ht, ECX = nullable -> EAX = 0/1 */
static void *emit_ref_test_stub(NwVM *vm) {
    X86Buf cb = {0};
    x86_test_rr(&cb, X86_EAX, X86_EAX);
    size_t is_null = x86_jcc_rel32(&cb, X86_E);
    x86_test_ri(&cb, X86_EAX, 7);
    size_t slow1 = x86_jcc_rel32(&cb, X86_NE);
    x86_cmp_r_sib(&cb, X86_EDX, X86_HEAP, X86_EAX, 0, 0);
    size_t slow2 = x86_jcc_rel32(&cb, X86_NE);
    x86_mov_ri(&cb, X86_EAX, 1);
    x86_ret(&cb);

    x86_patch_rel32(&cb, is_null, cb.len);
    x86_mov_rr(&cb, X86_EAX, X86_ECX);
    x86_ret(&cb);

    x86_patch_rel32(&cb, slow1, cb.len);
    x86_patch_rel32(&cb, slow2, cb.len);
    x86_sub_ri(&cb, X86_ESP, 28); /* ESP % 16 == 0 */
    x86_store(&cb, X86_ESP, 0, X86_VM);
    x86_store(&cb, X86_ESP, 4, X86_EAX);
    x86_store(&cb, X86_ESP, 8, X86_EDX);
    x86_store(&cb, X86_ESP, 12, X86_ECX);
    x86_call_abs(&cb, (void *)nw_ref_test_heap);
    x86_add_ri(&cb, X86_ESP, 28);
    x86_ret(&cb);
    return copy_stub(vm, &cb);
}

/* Fast ref.cast: EAX = ref, EDX = target_ht, ECX = nullable -> EAX = ref (or traps BAD_CAST) */
static void *emit_ref_cast_stub(NwVM *vm) {
    X86Buf cb = {0};
    x86_test_rr(&cb, X86_EAX, X86_EAX);
    size_t is_null = x86_jcc_rel32(&cb, X86_E);
    x86_test_ri(&cb, X86_EAX, 7);
    size_t slow1 = x86_jcc_rel32(&cb, X86_NE);
    x86_cmp_r_sib(&cb, X86_EDX, X86_HEAP, X86_EAX, 0, 0);
    size_t slow2 = x86_jcc_rel32(&cb, X86_NE);
    x86_ret(&cb);

    x86_patch_rel32(&cb, is_null, cb.len);
    x86_test_rr(&cb, X86_ECX, X86_ECX);
    size_t bad1 = x86_jcc_rel32(&cb, X86_E);
    x86_xor_zero(&cb, X86_EAX);
    x86_ret(&cb);

    x86_patch_rel32(&cb, slow1, cb.len);
    x86_patch_rel32(&cb, slow2, cb.len);
    x86_sub_ri(&cb, X86_ESP, 28); /* ESP % 16 == 0 */
    x86_store(&cb, X86_ESP, 0, X86_VM);
    x86_store(&cb, X86_ESP, 4, X86_EAX);
    x86_store(&cb, X86_ESP, 8, X86_EDX);
    x86_store(&cb, X86_ESP, 12, X86_ECX);
    x86_store(&cb, X86_ESP, 16, X86_EAX); /* save ref */
    x86_call_abs(&cb, (void *)nw_ref_test_heap);
    x86_test_rr(&cb, X86_EAX, X86_EAX);
    size_t bad2 = x86_jcc_rel32(&cb, X86_E);
    x86_load(&cb, X86_EAX, X86_ESP, 16);
    x86_add_ri(&cb, X86_ESP, 28);
    x86_ret(&cb);

    x86_patch_rel32(&cb, bad2, cb.len);
    x86_add_ri(&cb, X86_ESP, 28);
    x86_patch_rel32(&cb, bad1, cb.len);
    x86_sub_ri(&cb, X86_ESP, 12); /* ESP % 16 == 0 */
    x86_store(&cb, X86_ESP, 0, X86_VM);
    x86_store_imm32(&cb, X86_ESP, 4, NW_TRAP_BAD_CAST);
    x86_call_abs(&cb, (void *)nw_vm_trap);
    return copy_stub(vm, &cb);
}

/* Cold subtype check: EAX = ref, EDX = expected_ctid; preserves EAX, ECX, EDX! */
static void *emit_check_obj_type_stub(NwVM *vm) {
    X86Buf cb = {0};
    x86_sub_ri(&cb, X86_ESP, 28); /* ESP % 16 == 0 */
    x86_store(&cb, X86_ESP, 16, X86_EAX);
    x86_store(&cb, X86_ESP, 20, X86_ECX);
    x86_store(&cb, X86_ESP, 24, X86_EDX);
    x86_store(&cb, X86_ESP, 0, X86_VM);
    x86_store(&cb, X86_ESP, 4, X86_EAX);
    x86_store(&cb, X86_ESP, 8, X86_EDX);
    x86_call_abs(&cb, (void *)nw_hlp_check_obj_type);
    x86_load(&cb, X86_EAX, X86_ESP, 16);
    x86_load(&cb, X86_ECX, X86_ESP, 20);
    x86_load(&cb, X86_EDX, X86_ESP, 24);
    x86_add_ri(&cb, X86_ESP, 28);
    x86_ret(&cb);
    return copy_stub(vm, &cb);
}

static void *emit_unwind_stub(NwVM *vm) {
    /* void unwind_stub(void *rip [esp+4], uint32_t rbp [esp+8], uint32_t rsp [esp+12], uint32_t *gc_sp [esp+16], NwVM *vm [esp+20]) */
    X86Buf cb = {0};
    x86_load(&cb, X86_EAX, X86_ESP, 4);
    x86_load(&cb, X86_EBP, X86_ESP, 8);
    x86_load(&cb, X86_EDX, X86_ESP, 12);
    x86_load(&cb, X86_ECX, X86_ESP, 16);
    x86_load(&cb, X86_VM, X86_ESP, 20);
    x86_load(&cb, X86_HEAP, X86_VM, (int32_t)offsetof(NwVM, gc_base));
    x86_mov_rr(&cb, X86_ESP, X86_EDX);
    x86_load(&cb, X86_GC_BASE, X86_EBP, -4);
    x86_jmp_reg(&cb, X86_EAX);
    return copy_stub(vm, &cb);
}

static void *emit_enter_stub(NwVM *vm) {
    /* int enter_stub(NwVM *vm [ebp+8], void *fn [ebp+12], const uint64_t *args [ebp+16], size_t arg_count [ebp+20], uint64_t *res_out [ebp+24]) */
    X86Buf cb = {0};
    x86_push(&cb, X86_EBP);
    x86_mov_rr(&cb, X86_EBP, X86_ESP);
    x86_push(&cb, X86_EBX);
    x86_push(&cb, X86_ESI);
    x86_push(&cb, X86_EDI);
    /* Align ESP to 16 bytes cleanly (even if caller was 4/8-byte aligned on older Linux) */
    x86_and_ri(&cb, X86_ESP, -16);

    x86_load(&cb, X86_VM, X86_EBP, 8);

    x86_store(&cb, X86_VM, (int32_t)offsetof(NwVM, entry_rbp), X86_EBP);
    x86_store_imm32(&cb, X86_VM, (int32_t)offsetof(NwVM, entry_rbp) + 4, 0);
    x86_store(&cb, X86_VM, (int32_t)offsetof(NwVM, entry_rsp), X86_ESP);
    x86_store_imm32(&cb, X86_VM, (int32_t)offsetof(NwVM, entry_rsp) + 4, 0);

    x86_mov_rr(&cb, X86_EAX, X86_ESP);
    x86_sub_ri(&cb, X86_EAX, 768 * 1024);
    size_t stk_ok = x86_jcc_rel32(&cb, X86_AE);
    x86_xor_zero(&cb, X86_EAX);
    x86_patch_rel32(&cb, stk_ok, cb.len);
    x86_store(&cb, X86_VM, (int32_t)offsetof(NwVM, stack_limit), X86_EAX);
    x86_store_imm32(&cb, X86_VM, (int32_t)offsetof(NwVM, stack_limit) + 4, 0);

    /* Position-independent entry_unwind_rip = unwind_target */
    x86_u8(&cb, 0xE8); x86_u32(&cb, 0); /* call +0 */
    size_t base_eip = cb.len;
    x86_pop(&cb, X86_EAX);
    x86_u8(&cb, 0x81); x86_modrm_reg(&cb, 0, X86_EAX); /* add eax, imm32 */
    size_t rip_patch = cb.len;
    x86_u32(&cb, 0);
    x86_store(&cb, X86_VM, (int32_t)offsetof(NwVM, entry_unwind_rip), X86_EAX);

    /* Copy arg_count 8-byte scalar args onto 16-byte-aligned stack */
    x86_load(&cb, X86_ECX, X86_EBP, 20);
    x86_test_rr(&cb, X86_ECX, X86_ECX);
    size_t no_args = x86_jcc_rel32(&cb, X86_E);
    x86_mov_rr(&cb, X86_EAX, X86_ECX);
    x86_shift_imm(&cb, 4, X86_EAX, 3); /* arg_count * 8 */
    x86_add_ri(&cb, X86_EAX, 15);
    x86_and_ri(&cb, X86_EAX, -16);
    x86_alu_rr(&cb, 0x29, X86_ESP, X86_EAX);
    x86_load(&cb, X86_ESI, X86_EBP, 16);
    x86_mov_rr(&cb, X86_EDI, X86_ESP);
    size_t cpy_loop = cb.len;
    x86_load(&cb, X86_EAX, X86_ESI, 0);
    x86_store(&cb, X86_EDI, 0, X86_EAX);
    x86_load(&cb, X86_EAX, X86_ESI, 4);
    x86_store(&cb, X86_EDI, 4, X86_EAX);
    x86_add_ri(&cb, X86_ESI, 8);
    x86_add_ri(&cb, X86_EDI, 8);
    x86_sub_ri(&cb, X86_ECX, 1);
    size_t cpy_back = x86_jcc_rel32(&cb, X86_NE);
    x86_patch_rel32(&cb, cpy_back, cpy_loop);
    x86_patch_rel32(&cb, no_args, cb.len);

    x86_load(&cb, X86_GC_BASE, X86_VM, (int32_t)offsetof(NwVM, gc_stack_base));
    x86_mov_rr(&cb, X86_ECX, X86_GC_BASE); /* incoming gc_sp */
    x86_load(&cb, X86_HEAP, X86_VM, (int32_t)offsetof(NwVM, gc_base));

    x86_load(&cb, X86_EAX, X86_EBP, 12); /* fn */
    x86_call_reg(&cb, X86_EAX);

    x86_load(&cb, X86_ESP, X86_VM, (int32_t)offsetof(NwVM, entry_rsp));
    x86_load(&cb, X86_ECX, X86_EBP, 24); /* res_out */
    x86_test_rr(&cb, X86_ECX, X86_ECX);
    size_t skip = x86_jcc_rel32(&cb, X86_E);
    x86_store(&cb, X86_ECX, 0, X86_EAX);
    x86_store(&cb, X86_ECX, 4, X86_EDX);
    x86_patch_rel32(&cb, skip, cb.len);
    x86_mov_ri(&cb, X86_EAX, 1);
    size_t done = x86_jmp_rel32(&cb);

    x86_patch_i32(&cb, rip_patch, (int32_t)(cb.len - base_eip));
    x86_xor_zero(&cb, X86_EAX);

    x86_patch_rel32(&cb, done, cb.len);
    x86_lea_disp(&cb, X86_ESP, X86_EBP, -12);
    x86_pop(&cb, X86_EDI);
    x86_pop(&cb, X86_ESI);
    x86_pop(&cb, X86_EBX);
    x86_pop(&cb, X86_EBP);
    x86_ret(&cb);
    return copy_stub(vm, &cb);
}

static uint32_t emit_host_thunk(NwVM *vm, int is_custom, NwBuiltinHostFn builtin_fn, uint32_t custom_idx, uint32_t nargs) {
    if (nargs > 16) return 0;
    X86Buf cb = {0};
    x86_push(&cb, X86_EBP);
    x86_mov_rr(&cb, X86_EBP, X86_ESP);
    /* ESP % 16 == 8 -> sub 24 => ESP % 16 == 0! Args are ALREADY contiguous 8-byte slots at [ebp + 8]! */
    x86_sub_ri(&cb, X86_ESP, 24);
    x86_lea_disp(&cb, X86_EAX, X86_EBP, 8); /* const uint64_t *raw_args */

    if (!is_custom) {
        x86_store(&cb, X86_ESP, 0, X86_VM);
        x86_store(&cb, X86_ESP, 4, X86_EAX);
        x86_call_abs(&cb, (void *)builtin_fn);
        x86_xor_zero(&cb, X86_EDX);
    } else {
        x86_store(&cb, X86_ESP, 0, X86_VM);
        x86_store_imm32(&cb, X86_ESP, 4, custom_idx);
        x86_store(&cb, X86_ESP, 8, X86_EAX);
        x86_call_abs(&cb, (void *)nw_host_invoke_custom);
    }

    x86_mov_rr(&cb, X86_ESP, X86_EBP);
    x86_pop(&cb, X86_EBP);
    x86_ret(&cb);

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

    a->stubs[NW_STUB_CALL_DISPATCH]  = emit_call_dispatch_stub(vm);
    a->stubs[NW_STUB_INTERRUPT]      = emit_interrupt_stub(vm);
    a->stubs[NW_STUB_STRUCT_ALLOC]   = emit_struct_alloc_stub(vm, 0);
    a->stubs[NW_STUB_STRUCT_ALLOC_Z] = emit_struct_alloc_stub(vm, 1);
    a->stubs[NW_STUB_LAZY_GLOBAL]    = emit_lazy_global_stub(vm);
    a->stubs[NW_STUB_TRAP_UNREACH]   = emit_trap_stub(vm, NW_TRAP_UNREACHABLE);
    a->stubs[NW_STUB_TRAP_OOB_MEM]   = emit_trap_stub(vm, NW_TRAP_OOB_MEMORY);
    a->stubs[NW_STUB_TRAP_NULL_REF]  = emit_trap_stub(vm, NW_TRAP_NULL_REF);
    a->stubs[NW_STUB_TRAP_BAD_CAST]  = emit_trap_stub(vm, NW_TRAP_BAD_CAST);
    a->stubs[NW_STUB_TRAP_OOB_ARR]   = emit_trap_stub(vm, NW_TRAP_OOB_ARRAY);
    a->stubs[NW_STUB_TRAP_DIV_ZERO]  = emit_trap_stub(vm, NW_TRAP_DIV_ZERO);
    a->stubs[NW_STUB_TRAP_INT_OVF]   = emit_trap_stub(vm, NW_TRAP_INT_OVERFLOW);
    a->stubs[NW_STUB_TRAP_STK_OVF]   = emit_trap_stub(vm, NW_TRAP_STACK_OVERFLOW);
    a->stubs[NW_STUB_PROLOGUE]       = emit_prologue_stub(vm);
    a->stubs[NW_STUB_REF_TEST]       = emit_ref_test_stub(vm);
    a->stubs[NW_STUB_REF_CAST]       = emit_ref_cast_stub(vm);
    a->stubs[NW_STUB_ARRAY_ALLOC]    = emit_c_stub(vm, (void *)nw_gc_alloc_array);
    a->stubs[NW_STUB_ARRAY_DATA]     = emit_c_stub(vm, (void *)nw_gc_alloc_array_data);
    a->stubs[NW_STUB_ARRAY_COPY]     = emit_c_stub(vm, (void *)nw_hlp_array_copy);
    a->stubs[NW_STUB_ARRAY_FILL]     = emit_c_stub(vm, (void *)nw_hlp_array_fill);
    a->stubs[NW_STUB_PUSH_EXN]       = emit_c_stub(vm, (void *)nw_hlp_push_exn_frame);
    a->stubs[NW_STUB_THROW]          = emit_c_stub(vm, (void *)nw_vm_throw);
    a->stubs[NW_STUB_THROW_REF]      = emit_c_stub(vm, (void *)nw_vm_throw_ref);
    a->stubs[NW_STUB_TABLE_LOOKUP]   = emit_c_stub(vm, (void *)nw_hlp_table_lookup);
    a->stubs[NW_STUB_CALL_REF_LKP]   = emit_c_stub(vm, (void *)nw_hlp_call_ref_lookup);
    a->stubs[NW_STUB_CHECK_OBJ]      = emit_check_obj_type_stub(vm);
    a->stubs[NW_STUB_ARRAY_LEN]      = emit_c_stub(vm, (void *)nw_hlp_array_len);
    a->stubs[NW_STUB_TABLE_SET]      = emit_c_stub(vm, (void *)nw_hlp_table_set);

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
 * Single-Pass Validating Lazy x86-32 Baseline Compiler
 * ============================================================================ */

enum {
    VLOC_IMM   = 0,
    VLOC_LOCAL = 1,
    VLOC_FRAME = 2,
    VLOC_GC    = 3,
    VLOC_EAX   = 4,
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
    size_t   loop_off, if_false_patch;
    size_t  *br_patches;
    uint32_t br_count, br_cap;
} CtrlBlock;

typedef struct {
    NwCatchClause *clauses;
    uint32_t clause_idx, target_ctrl_idx, target_g_slot;
    size_t   pad_off, target_off;
    uint8_t  kind, has_target;
} PendingPad;

typedef struct { size_t disp_off; NwStubId stub_id; } StubReloc;
typedef struct { uint8_t kind; uint16_t slot; } LocalMap;

typedef struct {
    NwVM              *vm;
    const NwModule    *mod;
    uint32_t           func_id;
    const NwCanonType *fn_type;
    const uint8_t     *code;
    size_t             pos, end;
    X86Buf             cb;

    LocalMap          *locals;
    uint32_t           local_count, n_scalar_locals, n_ref_locals, n_ref_params;

    VSlot             *vs;
    uint32_t           sp, vs_cap, max_sp;
    int32_t            eax_idx;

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

static void add_stub_reloc(Jit *j, size_t disp_off, NwStubId id) {
    if (j->reloc_count >= j->reloc_cap) {
        uint32_t nc = j->reloc_cap ? j->reloc_cap * 2 : 32;
        StubReloc *nr = (StubReloc *)realloc(j->relocs, nc * sizeof(StubReloc));
        if (!nr) { j->err = 1; return; }
        j->relocs = nr; j->reloc_cap = nc;
    }
    j->relocs[j->reloc_count++] = (StubReloc){ disp_off, id };
}

static void emit_call_stub(Jit *j, NwStubId id) { add_stub_reloc(j, x86_call_rel32(&j->cb), id); }
static void emit_jmp_stub(Jit *j, NwStubId id)  { add_stub_reloc(j, x86_jmp_rel32(&j->cb), id); }
static void emit_jcc_stub(Jit *j, int cc, NwStubId id) { add_stub_reloc(j, x86_jcc_rel32(&j->cb, cc), id); }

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

static void flush_eax(Jit *j) {
    if (j->eax_idx < 0) return;
    uint32_t idx = (uint32_t)j->eax_idx;
    j->eax_idx = -1;
    if (idx >= j->sp) return;
    VSlot *v = &j->vs[idx];
    if (v->loc != VLOC_EAX) return;
    if (v->kind == NW_VAL_REF) {
        uint16_t gs = alloc_gc_slot(j);
        x86_store(&j->cb, X86_GC_BASE, (int32_t)(gs * 4u), X86_EAX);
        v->loc = VLOC_GC; v->slot = gs;
    } else if (is_wide(v->kind)) {
        int32_t off = temp_scalar_off(j, idx);
        x86_store(&j->cb, X86_EBP, off, X86_EAX);
        x86_store(&j->cb, X86_EBP, off + 4, X86_EDX);
        v->loc = VLOC_FRAME; v->slot = (uint16_t)idx;
    } else {
        x86_store(&j->cb, X86_EBP, temp_scalar_off(j, idx), X86_EAX);
        v->loc = VLOC_FRAME; v->slot = (uint16_t)idx;
    }
}

/* Zero dead GC slots and place current gc_sp into reg (usually ECX) */
static void emit_sync_gc_sp(Jit *j, int dst_reg) {
    flush_eax(j);
    for (uint32_t i = j->n_ref_locals; i < j->g_slots; i++) {
        if (i < j->g_live_cap && !j->g_live[i]) {
            x86_store_imm32(&j->cb, X86_GC_BASE, (int32_t)(i * 4u), 0);
        }
    }
    x86_lea_disp(&j->cb, dst_reg, X86_GC_BASE, (int32_t)(j->g_slots * 4u));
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
    if (j->eax_idx == (int32_t)idx) j->eax_idx = -1;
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

static void load_vslot32(Jit *j, const VSlot *v, int rd) {
    if (v->loc == VLOC_EAX) {
        x86_mov_rr(&j->cb, rd, X86_EAX);
    } else if (v->loc == VLOC_IMM) {
        uint32_t val = (uint32_t)v->imm;
        if (val == 0) x86_xor_zero(&j->cb, rd);
        else x86_mov_ri(&j->cb, rd, val);
    } else if (v->loc == VLOC_LOCAL) {
        LocalMap lm = j->locals[v->slot];
        if (lm.kind == NW_VAL_REF) x86_load(&j->cb, rd, X86_GC_BASE, (int32_t)(lm.slot * 4u));
        else x86_load(&j->cb, rd, X86_EBP, scalar_off(lm.slot));
    } else if (v->loc == VLOC_FRAME) {
        x86_load(&j->cb, rd, X86_EBP, temp_scalar_off(j, v->slot));
    } else {
        x86_load(&j->cb, rd, X86_GC_BASE, (int32_t)(v->slot * 4u));
    }
}

static void load_vslot64_axdx(Jit *j, const VSlot *v) {
    if (v->loc == VLOC_EAX) return;
    if (v->loc == VLOC_IMM) {
        uint32_t lo = (uint32_t)v->imm, hi = (uint32_t)(v->imm >> 32);
        if (lo == 0) x86_xor_zero(&j->cb, X86_EAX); else x86_mov_ri(&j->cb, X86_EAX, lo);
        if (hi == 0) x86_xor_zero(&j->cb, X86_EDX); else x86_mov_ri(&j->cb, X86_EDX, hi);
    } else {
        int32_t off = (v->loc == VLOC_LOCAL) ? scalar_off(j->locals[v->slot].slot) : temp_scalar_off(j, v->slot);
        x86_load(&j->cb, X86_EAX, X86_EBP, off);
        x86_load(&j->cb, X86_EDX, X86_EBP, off + 4);
    }
}

/* Store 64-bit VSlot into [base + disp] (uses EAX/EDX only if needed; safe if v is VLOC_EAX) */
static void store_vslot64_mem(Jit *j, const VSlot *v, int base, int32_t disp) {
    if (v->loc == VLOC_EAX) {
        x86_store(&j->cb, base, disp, X86_EAX);
        x86_store(&j->cb, base, disp + 4, X86_EDX);
    } else if (v->loc == VLOC_IMM) {
        x86_store_imm32(&j->cb, base, disp, (uint32_t)v->imm);
        x86_store_imm32(&j->cb, base, disp + 4, (uint32_t)(v->imm >> 32));
    } else {
        int32_t off = (v->loc == VLOC_LOCAL) ? scalar_off(j->locals[v->slot].slot) : temp_scalar_off(j, v->slot);
        x86_load(&j->cb, X86_ECX, X86_EBP, off);
        x86_store(&j->cb, base, disp, X86_ECX);
        x86_load(&j->cb, X86_ECX, X86_EBP, off + 4);
        x86_store(&j->cb, base, disp + 4, X86_ECX);
    }
}

/* Store 32-bit VSlot into [base + disp] (zero-extending upper 32 bits if zero_hi != 0) */
static void store_vslot32_mem(Jit *j, const VSlot *v, int base, int32_t disp, int zero_hi) {
    if (v->loc == VLOC_IMM) {
        x86_store_imm32(&j->cb, base, disp, (uint32_t)v->imm);
    } else if (v->loc == VLOC_EAX) {
        x86_store(&j->cb, base, disp, X86_EAX);
    } else {
        load_vslot32(j, v, X86_ECX);
        x86_store(&j->cb, base, disp, X86_ECX);
    }
    if (zero_hi) x86_store_imm32(&j->cb, base, disp + 4, 0);
}

static void load_pair32(Jit *j, const VSlot *a, int ra, const VSlot *b, int rb) {
    if (b->loc == VLOC_EAX && ra == X86_EAX) {
        load_vslot32(j, b, rb);
        load_vslot32(j, a, ra);
    } else {
        load_vslot32(j, a, ra);
        load_vslot32(j, b, rb);
    }
}

static void push_eax(Jit *j, uint8_t kind) {
    flush_eax(j);
    j->eax_idx = (int32_t)j->sp;
    push_vs(j, (VSlot){ kind, VLOC_EAX, 0, 0 });
}

static void materialize_at(Jit *j, uint32_t idx) {
    VSlot *v = &j->vs[idx];
    if (v->loc == VLOC_FRAME || v->loc == VLOC_GC) return;
    if (v->loc == VLOC_EAX) { flush_eax(j); return; }
    flush_eax(j);
    if (v->kind == NW_VAL_REF) {
        uint16_t gs = alloc_gc_slot(j);
        load_vslot32(j, v, X86_EAX);
        x86_store(&j->cb, X86_GC_BASE, (int32_t)(gs * 4u), X86_EAX);
        v->loc = VLOC_GC; v->slot = gs;
    } else if (is_wide(v->kind)) {
        store_vslot64_mem(j, v, X86_EBP, temp_scalar_off(j, idx));
        v->loc = VLOC_FRAME; v->slot = (uint16_t)idx;
    } else {
        store_vslot32_mem(j, v, X86_EBP, temp_scalar_off(j, idx), 0);
        v->loc = VLOC_FRAME; v->slot = (uint16_t)idx;
    }
}

static void flush_local_refs(Jit *j, uint32_t li) {
    for (uint32_t i = 0; i < j->sp; i++) {
        if (j->vs[i].loc == VLOC_LOCAL && j->vs[i].slot == li) materialize_at(j, i);
    }
}

static void flush_all_locals(Jit *j) {
    flush_eax(j);
    for (uint32_t i = 0; i < j->sp; i++) {
        if (j->vs[i].loc == VLOC_LOCAL) materialize_at(j, i);
    }
}

/* Check obj type: ref MUST be in EAX; preserves EAX and ECX! */
static void emit_check_obj_type(Jit *j, uint32_t ctid) {
    x86_test_rr(&j->cb, X86_EAX, X86_EAX);
    emit_jcc_stub(j, X86_E, NW_STUB_TRAP_NULL_REF);
    x86_test_ri(&j->cb, X86_EAX, 7);
    emit_jcc_stub(j, X86_NE, NW_STUB_TRAP_BAD_CAST);
    x86_mov_ri(&j->cb, X86_EDX, ctid);
    x86_cmp_r_sib(&j->cb, X86_EDX, X86_HEAP, X86_EAX, 0, 0);
    size_t ok = x86_jcc_rel32(&j->cb, X86_E);
    emit_call_stub(j, NW_STUB_CHECK_OBJ);
    x86_patch_rel32(&j->cb, ok, j->cb.len);
}

static void emit_interrupt_check(Jit *j) {
    x86_dec_mem(&j->cb, X86_VM, (int32_t)offsetof(NwVM, interrupt_ctr));
    size_t skip = x86_jcc_rel32(&j->cb, X86_G);
    emit_call_stub(j, NW_STUB_INTERRUPT);
    x86_patch_rel32(&j->cb, skip, j->cb.len);
}

static void add_br_patch(CtrlBlock *b, size_t off) {
    if (b->br_count >= b->br_cap) {
        uint32_t nc = b->br_cap ? b->br_cap * 2 : 8;
        size_t *np = (size_t *)realloc(b->br_patches, nc * sizeof(size_t));
        if (!np) return;
        b->br_patches = np; b->br_cap = nc;
    }
    b->br_patches[b->br_count++] = off;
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
        if (is_wide(tgt->res_kind)) load_vslot64_axdx(j, val);
        else { load_vslot32(j, val, X86_EAX); x86_xor_zero(&j->cb, X86_EDX); }
        return;
    }
    if (tgt->res_kind == NW_VAL_REF) {
        if (val->loc == VLOC_GC && val->slot == tgt->entry_g_slots) return;
        load_vslot32(j, val, X86_EAX);
        x86_store(&j->cb, X86_GC_BASE, (int32_t)(tgt->entry_g_slots * 4u), X86_EAX);
        if (tgt->entry_g_slots + 1u > j->max_g_slots) j->max_g_slots = tgt->entry_g_slots + 1u;
    } else {
        if (val->loc == VLOC_FRAME && val->slot == tgt->entry_sp) return;
        int32_t off = temp_scalar_off(j, tgt->entry_sp);
        if (is_wide(tgt->res_kind)) store_vslot64_mem(j, val, X86_EBP, off);
        else store_vslot32_mem(j, val, X86_EBP, off, 0);
        if (tgt->entry_sp + 1u > j->max_sp) j->max_sp = tgt->entry_sp + 1u;
    }
}

static void emit_exn_unwind_to(Jit *j, uint32_t target_exn_depth) {
    if (j->exn_depth > target_exn_depth) {
        x86_sub_mem_imm(&j->cb, X86_VM, (int32_t)offsetof(NwVM, exn_sp), (int32_t)(j->exn_depth - target_exn_depth));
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
        size_t p = x86_jmp_rel32(&j->cb);
        x86_patch_rel32(&j->cb, p, tgt->loop_off);
    } else {
        add_br_patch(tgt, x86_jmp_rel32(&j->cb));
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

    flush_eax(j);
    if (call_mode == 1) {
        VSlot fr = pop_ref(j);
        if (j->err) return;
        x86_sub_ri(&j->cb, X86_ESP, 16);
        x86_store(&j->cb, X86_ESP, 0, X86_VM);
        store_vslot32_mem(j, &fr, X86_ESP, 4, 0);
        x86_store_imm32(&j->cb, X86_ESP, 8, canon_tid);
        emit_call_stub(j, NW_STUB_CALL_REF_LKP);
        x86_add_ri(&j->cb, X86_ESP, 16);
        x86_store(&j->cb, X86_EBP, X86_SCRATCH_OFF, X86_EAX); /* save func_id */
    } else if (call_mode == 2) {
        VSlot tidx = pop_scalar(j);
        if (j->err) return;
        x86_sub_ri(&j->cb, X86_ESP, 16);
        x86_store(&j->cb, X86_ESP, 0, X86_VM);
        store_vslot32_mem(j, &tidx, X86_ESP, 4, 0);
        x86_store_imm32(&j->cb, X86_ESP, 8, canon_tid);
        emit_call_stub(j, NW_STUB_TABLE_LOOKUP);
        x86_add_ri(&j->cb, X86_ESP, 16);
        x86_store(&j->cb, X86_EBP, X86_SCRATCH_OFF, X86_EAX); /* save func_id */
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
        if (i < j->g_live_cap && !j->g_live[i]) {
            x86_store_imm32(&j->cb, X86_GC_BASE, (int32_t)(i * 4u), 0);
        }
    }
    if (n_ref_args > 0) {
        uint32_t ri = 0;
        for (uint32_t i = 0; i < n_params; i++) {
            if (pkinds[i] != NW_VAL_REF) continue;
            load_vslot32(j, &j->vs[arg_base + i], X86_EAX);
            x86_store(&j->cb, X86_GC_BASE, (int32_t)((call_gc_base + ri) * 4u), X86_EAX);
            ri++;
        }
    }

    /* All scalar args passed in contiguous 8-byte slots on 16-byte-aligned stack */
    uint32_t stack_bytes = ((n_scalar_args * 8u) + 15u) & ~15u;
    if (stack_bytes > 0) {
        x86_sub_ri(&j->cb, X86_ESP, (int32_t)stack_bytes);
        uint32_t si = 0;
        for (uint32_t i = 0; i < n_params; i++) {
            if (pkinds[i] == NW_VAL_REF) continue;
            int32_t off = (int32_t)(si * 8u);
            if (is_wide(pkinds[i])) store_vslot64_mem(j, &j->vs[arg_base + i], X86_ESP, off);
            else store_vslot32_mem(j, &j->vs[arg_base + i], X86_ESP, off, 1);
            si++;
        }
    }

    x86_lea_disp(&j->cb, X86_ECX, X86_GC_BASE, (int32_t)((call_gc_base + n_ref_args) * 4u));
    if (call_mode == 0) x86_mov_ri(&j->cb, X86_EAX, (uint32_t)direct_func_id);
    else x86_load(&j->cb, X86_EAX, X86_EBP, X86_SCRATCH_OFF);
    emit_call_stub(j, NW_STUB_CALL_DISPATCH);

    if (stack_bytes > 0) x86_add_ri(&j->cb, X86_ESP, (int32_t)stack_bytes);
    while (j->sp > arg_base) (void)pop_vs(j);
    if (ret_kind != NW_VAL_VOID) push_eax(j, ret_kind);
}

static void emit_mem_op(Jit *j, uint8_t op) {
    (void)j_uleb32(j);
    uint32_t mem_off = j_uleb32(j);
    int is_store = (op >= 0x36);

    flush_eax(j);
    VSlot val_s = {0};
    if (is_store) val_s = pop_scalar(j);
    VSlot addr_s = pop_scalar(j);
    if (j->err) return;

    uint32_t width = 4;
    if (op == 0x2C || op == 0x2D || op == 0x30 || op == 0x31 || op == 0x3A || op == 0x3C) width = 1;
    else if (op == 0x2E || op == 0x2F || op == 0x32 || op == 0x33 || op == 0x3B || op == 0x3D) width = 2;
    else if (op == 0x29 || op == 0x2B || op == 0x37 || op == 0x39) width = 8;

    /* Exact 64-bit unsigned check: (uint64_t)addr + mem_off + width > vm->mem_size */
    load_vslot32(j, &addr_s, X86_EAX);
    x86_xor_zero(&j->cb, X86_EDX);
    if (mem_off > 0) {
        x86_add_ri(&j->cb, X86_EAX, (int32_t)mem_off);
        x86_adc_ri(&j->cb, X86_EDX, 0);
    }
    x86_mov_rr(&j->cb, X86_ECX, X86_EAX); /* save eff_addr */
    x86_add_ri(&j->cb, X86_EAX, (int32_t)width);
    x86_adc_ri(&j->cb, X86_EDX, 0);
    x86_store(&j->cb, X86_EBP, X86_SCRATCH_OFF, X86_EAX);
    x86_store(&j->cb, X86_EBP, X86_SCRATCH_OFF + 4, X86_EDX);

    x86_load(&j->cb, X86_EAX, X86_VM, (int32_t)offsetof(NwVM, mem_size));
    x86_load(&j->cb, X86_EDX, X86_VM, (int32_t)offsetof(NwVM, mem_size) + 4);
    x86_alu_rm(&j->cb, 0x2B, X86_EAX, X86_EBP, X86_SCRATCH_OFF);     /* sub eax, end_lo */
    x86_alu_rm(&j->cb, 0x1B, X86_EDX, X86_EBP, X86_SCRATCH_OFF + 4); /* sbb edx, end_hi */
    emit_jcc_stub(j, X86_B, NW_STUB_TRAP_OOB_MEM);

    x86_alu_rm(&j->cb, 0x03, X86_ECX, X86_VM, (int32_t)offsetof(NwVM, mem_base));

    if (!is_store) {
        uint8_t rk = NW_VAL_I32;
        switch (op) {
            case 0x28: x86_load(&j->cb, X86_EAX, X86_ECX, 0); rk = NW_VAL_I32; break;
            case 0x29: x86_load(&j->cb, X86_EAX, X86_ECX, 0); x86_load(&j->cb, X86_EDX, X86_ECX, 4); rk = NW_VAL_I64; break;
            case 0x2A: x86_load(&j->cb, X86_EAX, X86_ECX, 0); rk = NW_VAL_F32; break;
            case 0x2B: x86_load(&j->cb, X86_EAX, X86_ECX, 0); x86_load(&j->cb, X86_EDX, X86_ECX, 4); rk = NW_VAL_F64; break;
            case 0x2C: x86_load_s8(&j->cb, X86_EAX, X86_ECX, 0); rk = NW_VAL_I32; break;
            case 0x2D: x86_load_u8(&j->cb, X86_EAX, X86_ECX, 0); rk = NW_VAL_I32; break;
            case 0x2E: x86_load_s16(&j->cb, X86_EAX, X86_ECX, 0); rk = NW_VAL_I32; break;
            case 0x2F: x86_load_u16(&j->cb, X86_EAX, X86_ECX, 0); rk = NW_VAL_I32; break;
            case 0x30: x86_load_s8(&j->cb, X86_EAX, X86_ECX, 0); x86_cdq(&j->cb); rk = NW_VAL_I64; break;
            case 0x31: x86_load_u8(&j->cb, X86_EAX, X86_ECX, 0); x86_xor_zero(&j->cb, X86_EDX); rk = NW_VAL_I64; break;
            case 0x32: x86_load_s16(&j->cb, X86_EAX, X86_ECX, 0); x86_cdq(&j->cb); rk = NW_VAL_I64; break;
            case 0x33: x86_load_u16(&j->cb, X86_EAX, X86_ECX, 0); x86_xor_zero(&j->cb, X86_EDX); rk = NW_VAL_I64; break;
            case 0x34: x86_load(&j->cb, X86_EAX, X86_ECX, 0); x86_cdq(&j->cb); rk = NW_VAL_I64; break;
            case 0x35: x86_load(&j->cb, X86_EAX, X86_ECX, 0); x86_xor_zero(&j->cb, X86_EDX); rk = NW_VAL_I64; break;
        }
        push_eax(j, rk);
    } else {
        if (width == 8) {
            load_vslot64_axdx(j, &val_s);
            x86_store(&j->cb, X86_ECX, 0, X86_EAX);
            x86_store(&j->cb, X86_ECX, 4, X86_EDX);
        } else {
            load_vslot32(j, &val_s, X86_EAX);
            if (width == 1) x86_store_8(&j->cb, X86_ECX, 0, X86_EAX);
            else if (width == 2) x86_store_16(&j->cb, X86_ECX, 0, X86_EAX);
            else x86_store(&j->cb, X86_ECX, 0, X86_EAX);
        }
    }
}

/* ---------- Explicit cdecl C Helper Emitters (ESP always 16-byte aligned!) ---------- */

static void emit_hlp_u32(Jit *j, uint8_t rk, void *fn, int pass_vm) {
    VSlot a = pop_scalar(j);
    if (j->err) return;
    flush_eax(j);
    x86_sub_ri(&j->cb, X86_ESP, 16);
    if (pass_vm) {
        x86_store(&j->cb, X86_ESP, 0, X86_VM);
        store_vslot32_mem(j, &a, X86_ESP, 4, 0);
    } else {
        store_vslot32_mem(j, &a, X86_ESP, 0, 0);
    }
    x86_call_abs(&j->cb, fn);
    x86_add_ri(&j->cb, X86_ESP, 16);
    push_eax(j, rk);
}

static void emit_hlp_u64(Jit *j, uint8_t rk, void *fn, int pass_vm) {
    VSlot a = pop_scalar(j);
    if (j->err) return;
    flush_eax(j);
    x86_sub_ri(&j->cb, X86_ESP, 16);
    if (pass_vm) {
        x86_store(&j->cb, X86_ESP, 0, X86_VM);
        store_vslot64_mem(j, &a, X86_ESP, 4);
    } else {
        store_vslot64_mem(j, &a, X86_ESP, 0);
    }
    x86_call_abs(&j->cb, fn);
    x86_add_ri(&j->cb, X86_ESP, 16);
    push_eax(j, rk);
}

static void emit_hlp_u32_u32(Jit *j, uint8_t rk, void *fn, int pass_vm) {
    VSlot b = pop_scalar(j), a = pop_scalar(j);
    if (j->err) return;
    flush_eax(j);
    x86_sub_ri(&j->cb, X86_ESP, 16);
    if (pass_vm) {
        x86_store(&j->cb, X86_ESP, 0, X86_VM);
        if (b.loc == VLOC_EAX) {
            store_vslot32_mem(j, &b, X86_ESP, 8, 0);
            store_vslot32_mem(j, &a, X86_ESP, 4, 0);
        } else {
            store_vslot32_mem(j, &a, X86_ESP, 4, 0);
            store_vslot32_mem(j, &b, X86_ESP, 8, 0);
        }
    } else {
        if (b.loc == VLOC_EAX) {
            store_vslot32_mem(j, &b, X86_ESP, 4, 0);
            store_vslot32_mem(j, &a, X86_ESP, 0, 0);
        } else {
            store_vslot32_mem(j, &a, X86_ESP, 0, 0);
            store_vslot32_mem(j, &b, X86_ESP, 4, 0);
        }
    }
    x86_call_abs(&j->cb, fn);
    x86_add_ri(&j->cb, X86_ESP, 16);
    push_eax(j, rk);
}

static void emit_hlp_u64_u64(Jit *j, uint8_t rk, void *fn, int vm_last) {
    VSlot b = pop_scalar(j), a = pop_scalar(j);
    if (j->err) return;
    flush_eax(j);
    int32_t sz = vm_last ? 32 : 16;
    x86_sub_ri(&j->cb, X86_ESP, sz);
    if (b.loc == VLOC_EAX) {
        store_vslot64_mem(j, &b, X86_ESP, 8);
        store_vslot64_mem(j, &a, X86_ESP, 0);
    } else {
        store_vslot64_mem(j, &a, X86_ESP, 0);
        store_vslot64_mem(j, &b, X86_ESP, 8);
    }
    if (vm_last) x86_store(&j->cb, X86_ESP, 16, X86_VM);
    x86_call_abs(&j->cb, fn);
    x86_add_ri(&j->cb, X86_ESP, sz);
    push_eax(j, rk);
}

static void load_f64_xmm(Jit *j, const VSlot *v, int xmm) {
    if (v->loc == VLOC_LOCAL || v->loc == VLOC_FRAME) {
        int32_t off = (v->loc == VLOC_LOCAL) ? scalar_off(j->locals[v->slot].slot) : temp_scalar_off(j, v->slot);
        x86_movq_xmm_m(&j->cb, xmm, X86_EBP, off);
    } else {
        store_vslot64_mem(j, v, X86_EBP, X86_SCRATCH_OFF);
        x86_movq_xmm_m(&j->cb, xmm, X86_EBP, X86_SCRATCH_OFF);
    }
}

static void emit_fp_cmp(Jit *j, int is_f64, int cc_kind) {
    /* cc_kind: 0=eq, 1=ne, 2=lt, 3=gt, 4=le, 5=ge */
    VSlot rhs = pop_scalar(j), lhs = pop_scalar(j);
    if (j->err) return;
    flush_eax(j);
    if (is_f64) {
        if (rhs.loc == VLOC_EAX) { load_f64_xmm(j, &rhs, 1); load_f64_xmm(j, &lhs, 0); }
        else { load_f64_xmm(j, &lhs, 0); load_f64_xmm(j, &rhs, 1); }
    } else {
        load_pair32(j, &lhs, X86_EAX, &rhs, X86_ECX);
        x86_movd_xmm_r(&j->cb, 0, X86_EAX);
        x86_movd_xmm_r(&j->cb, 1, X86_ECX);
    }
    int swap = (cc_kind == 2 || cc_kind == 4);
    if (is_f64) x86_ucomisd(&j->cb, swap ? 1 : 0, swap ? 0 : 1);
    else x86_ucomiss(&j->cb, swap ? 1 : 0, swap ? 0 : 1);

    if (cc_kind == 0) {
        x86_setcc(&j->cb, X86_E, X86_EAX);
        x86_setcc(&j->cb, X86_NP, X86_ECX);
        x86_alu_rr(&j->cb, 0x21, X86_EAX, X86_ECX);
    } else if (cc_kind == 1) {
        x86_setcc(&j->cb, X86_NE, X86_EAX);
        x86_setcc(&j->cb, X86_P, X86_ECX);
        x86_alu_rr(&j->cb, 0x09, X86_EAX, X86_ECX);
    } else if (cc_kind == 2 || cc_kind == 3) {
        x86_setcc(&j->cb, X86_A, X86_EAX);
    } else {
        x86_setcc(&j->cb, X86_AE, X86_EAX);
    }
    push_eax(j, NW_VAL_I32);
}

static void emit_numeric_op(Jit *j, uint8_t op) {
    if (op == 0x45) {
        VSlot a = pop_scalar(j);
        if (j->err) return;
        flush_eax(j);
        load_vslot32(j, &a, X86_EAX);
        x86_test_rr(&j->cb, X86_EAX, X86_EAX);
        x86_setcc(&j->cb, X86_E, X86_EAX);
        push_eax(j, NW_VAL_I32);
        return;
    }
    if (op == 0x50) {
        VSlot a = pop_scalar(j);
        if (j->err) return;
        flush_eax(j);
        load_vslot64_axdx(j, &a);
        x86_alu_rr(&j->cb, 0x09, X86_EAX, X86_EDX);
        x86_setcc(&j->cb, X86_E, X86_EAX);
        push_eax(j, NW_VAL_I32);
        return;
    }
    if (op >= 0x46 && op <= 0x4F) {
        static const int ccs[10] = { X86_E, X86_NE, X86_L, X86_B, X86_G, X86_A, X86_LE, X86_BE, X86_GE, X86_AE };
        VSlot rhs = pop_scalar(j), lhs = pop_scalar(j);
        if (j->err) return;
        flush_eax(j);
        load_pair32(j, &lhs, X86_EAX, &rhs, X86_ECX);
        x86_alu_rr(&j->cb, 0x39, X86_EAX, X86_ECX);
        x86_setcc(&j->cb, ccs[op - 0x46], X86_EAX);
        push_eax(j, NW_VAL_I32);
        return;
    }
    if (op >= 0x51 && op <= 0x5A) {
        VSlot rhs = pop_scalar(j), lhs = pop_scalar(j);
        if (j->err) return;
        flush_eax(j);
        uint8_t idx = (uint8_t)(op - 0x51);
        if (idx == 0 || idx == 1) {
            store_vslot64_mem(j, &rhs, X86_EBP, X86_SCRATCH_OFF);
            load_vslot64_axdx(j, &lhs);
            x86_alu_rm(&j->cb, 0x33, X86_EAX, X86_EBP, X86_SCRATCH_OFF);
            x86_alu_rm(&j->cb, 0x33, X86_EDX, X86_EBP, X86_SCRATCH_OFF + 4);
            x86_alu_rr(&j->cb, 0x09, X86_EAX, X86_EDX);
            x86_setcc(&j->cb, idx == 0 ? X86_E : X86_NE, X86_EAX);
        } else {
            int swap = (idx == 4 || idx == 5 || idx == 6 || idx == 7);
            int cc = X86_L;
            if (idx == 2 || idx == 4) cc = X86_L;
            else if (idx == 3 || idx == 5) cc = X86_B;
            else if (idx == 6 || idx == 8) cc = X86_GE;
            else cc = X86_AE;
            const VSlot *first = swap ? &rhs : &lhs;
            const VSlot *second = swap ? &lhs : &rhs;
            if (second->loc == VLOC_EAX) {
                store_vslot64_mem(j, second, X86_EBP, X86_SCRATCH_OFF);
                load_vslot64_axdx(j, first);
            } else {
                store_vslot64_mem(j, second, X86_EBP, X86_SCRATCH_OFF);
                load_vslot64_axdx(j, first);
            }
            x86_alu_rm(&j->cb, 0x2B, X86_EAX, X86_EBP, X86_SCRATCH_OFF);
            x86_alu_rm(&j->cb, 0x1B, X86_EDX, X86_EBP, X86_SCRATCH_OFF + 4);
            x86_setcc(&j->cb, cc, X86_EAX);
        }
        push_eax(j, NW_VAL_I32);
        return;
    }
    if (op >= 0x5B && op <= 0x60) { emit_fp_cmp(j, 0, op - 0x5B); return; }
    if (op >= 0x61 && op <= 0x66) { emit_fp_cmp(j, 1, op - 0x61); return; }

    if (op == 0x67) { emit_hlp_u32(j, NW_VAL_I32, (void *)nw_hlp_i32_clz, 0); return; }
    if (op == 0x68) { emit_hlp_u32(j, NW_VAL_I32, (void *)nw_hlp_i32_ctz, 0); return; }
    if (op == 0x69) { emit_hlp_u32(j, NW_VAL_I32, (void *)nw_hlp_i32_popcnt, 0); return; }
    if (op == 0x79) { emit_hlp_u64(j, NW_VAL_I64, (void *)nw_hlp_i64_clz, 0); return; }
    if (op == 0x7A) { emit_hlp_u64(j, NW_VAL_I64, (void *)nw_hlp_i64_ctz, 0); return; }
    if (op == 0x7B) { emit_hlp_u64(j, NW_VAL_I64, (void *)nw_hlp_i64_popcnt, 0); return; }

    /* i32 binary */
    if (op >= 0x6A && op <= 0x78) {
        uint8_t base = (uint8_t)(op - 0x6A);
        if (base == 3) { emit_hlp_u32_u32(j, NW_VAL_I32, (void *)nw_hlp_i32_div_s, 1); return; }
        if (base == 4) { emit_hlp_u32_u32(j, NW_VAL_I32, (void *)nw_hlp_i32_div_u, 1); return; }
        if (base == 5) { emit_hlp_u32_u32(j, NW_VAL_I32, (void *)nw_hlp_i32_rem_s, 1); return; }
        if (base == 6) { emit_hlp_u32_u32(j, NW_VAL_I32, (void *)nw_hlp_i32_rem_u, 1); return; }

        VSlot rhs = pop_scalar(j), lhs = pop_scalar(j);
        if (j->err) return;
        if (lhs.loc == VLOC_IMM && rhs.loc == VLOC_IMM && base <= 9) {
            uint32_t a = (uint32_t)lhs.imm, b = (uint32_t)rhs.imm, r = 0;
            if (base == 0) r = a + b; else if (base == 1) r = a - b; else if (base == 2) r = a * b;
            else if (base == 7) r = a & b; else if (base == 8) r = a | b; else r = a ^ b;
            push_vs(j, (VSlot){ NW_VAL_I32, VLOC_IMM, 0, r });
            return;
        }
        flush_eax(j);
        load_pair32(j, &lhs, X86_EAX, &rhs, X86_ECX);
        switch (base) {
            case 0: x86_alu_rr(&j->cb, 0x01, X86_EAX, X86_ECX); break;
            case 1: x86_alu_rr(&j->cb, 0x29, X86_EAX, X86_ECX); break;
            case 2: x86_imul_rr(&j->cb, X86_EAX, X86_ECX); break;
            case 7: x86_alu_rr(&j->cb, 0x21, X86_EAX, X86_ECX); break;
            case 8: x86_alu_rr(&j->cb, 0x09, X86_EAX, X86_ECX); break;
            case 9: x86_alu_rr(&j->cb, 0x31, X86_EAX, X86_ECX); break;
            case 10: x86_shift_cl(&j->cb, 4, X86_EAX); break;
            case 11: x86_shift_cl(&j->cb, 7, X86_EAX); break;
            case 12: x86_shift_cl(&j->cb, 5, X86_EAX); break;
            case 13: x86_shift_cl(&j->cb, 0, X86_EAX); break;
            case 14: x86_shift_cl(&j->cb, 1, X86_EAX); break;
        }
        push_eax(j, NW_VAL_I32);
        return;
    }

    /* i64 binary */
    if (op >= 0x7C && op <= 0x8A) {
        uint8_t base = (uint8_t)(op - 0x7C);
        if (base == 3)  { emit_hlp_u64_u64(j, NW_VAL_I64, (void *)nw_hlp_i64_div_s, 1); return; }
        if (base == 4)  { emit_hlp_u64_u64(j, NW_VAL_I64, (void *)nw_hlp_i64_div_u, 1); return; }
        if (base == 5)  { emit_hlp_u64_u64(j, NW_VAL_I64, (void *)nw_hlp_i64_rem_s, 1); return; }
        if (base == 6)  { emit_hlp_u64_u64(j, NW_VAL_I64, (void *)nw_hlp_i64_rem_u, 1); return; }
        if (base == 10) { emit_hlp_u64_u64(j, NW_VAL_I64, (void *)nw_hlp_i64_shl, 0); return; }
        if (base == 11) { emit_hlp_u64_u64(j, NW_VAL_I64, (void *)nw_hlp_i64_shr_s, 0); return; }
        if (base == 12) { emit_hlp_u64_u64(j, NW_VAL_I64, (void *)nw_hlp_i64_shr_u, 0); return; }
        if (base == 13) { emit_hlp_u64_u64(j, NW_VAL_I64, (void *)nw_hlp_i64_rotl, 0); return; }
        if (base == 14) { emit_hlp_u64_u64(j, NW_VAL_I64, (void *)nw_hlp_i64_rotr, 0); return; }

        VSlot rhs = pop_scalar(j), lhs = pop_scalar(j);
        if (j->err) return;
        if (lhs.loc == VLOC_IMM && rhs.loc == VLOC_IMM) {
            uint64_t a = lhs.imm, b = rhs.imm, r = 0;
            if (base == 0) r = a + b; else if (base == 1) r = a - b; else if (base == 2) r = a * b;
            else if (base == 7) r = a & b; else if (base == 8) r = a | b; else r = a ^ b;
            push_vs(j, (VSlot){ NW_VAL_I64, VLOC_IMM, 0, r });
            return;
        }
        flush_eax(j);
        store_vslot64_mem(j, &rhs, X86_EBP, X86_SCRATCH_OFF);
        load_vslot64_axdx(j, &lhs);
        switch (base) {
            case 0:
                x86_alu_rm(&j->cb, 0x03, X86_EAX, X86_EBP, X86_SCRATCH_OFF);
                x86_alu_rm(&j->cb, 0x13, X86_EDX, X86_EBP, X86_SCRATCH_OFF + 4);
                break;
            case 1:
                x86_alu_rm(&j->cb, 0x2B, X86_EAX, X86_EBP, X86_SCRATCH_OFF);
                x86_alu_rm(&j->cb, 0x1B, X86_EDX, X86_EBP, X86_SCRATCH_OFF + 4);
                break;
            case 2:
                x86_mov_rr(&j->cb, X86_ECX, X86_EDX);
                x86_imul_rm(&j->cb, X86_ECX, X86_EBP, X86_SCRATCH_OFF);     /* a_hi * b_lo */
                x86_load(&j->cb, X86_EDX, X86_EBP, X86_SCRATCH_OFF + 4);
                x86_imul_rr(&j->cb, X86_EDX, X86_EAX);                      /* b_hi * a_lo */
                x86_alu_rr(&j->cb, 0x01, X86_ECX, X86_EDX);
                x86_mul_m(&j->cb, X86_EBP, X86_SCRATCH_OFF);                /* edx:eax = a_lo * b_lo */
                x86_alu_rr(&j->cb, 0x01, X86_EDX, X86_ECX);
                break;
            case 7:
                x86_alu_rm(&j->cb, 0x23, X86_EAX, X86_EBP, X86_SCRATCH_OFF);
                x86_alu_rm(&j->cb, 0x23, X86_EDX, X86_EBP, X86_SCRATCH_OFF + 4);
                break;
            case 8:
                x86_alu_rm(&j->cb, 0x0B, X86_EAX, X86_EBP, X86_SCRATCH_OFF);
                x86_alu_rm(&j->cb, 0x0B, X86_EDX, X86_EBP, X86_SCRATCH_OFF + 4);
                break;
            case 9:
                x86_alu_rm(&j->cb, 0x33, X86_EAX, X86_EBP, X86_SCRATCH_OFF);
                x86_alu_rm(&j->cb, 0x33, X86_EDX, X86_EBP, X86_SCRATCH_OFF + 4);
                break;
        }
        push_eax(j, NW_VAL_I64);
        return;
    }

    /* f32 / f64 */
    if (op >= 0x8B && op <= 0xA6) {
        int is_f64 = (op >= 0x99);
        uint8_t base = is_f64 ? (uint8_t)(op - 0x99) : (uint8_t)(op - 0x8B);
        uint8_t rk = is_f64 ? NW_VAL_F64 : NW_VAL_F32;
        uint8_t pfx = is_f64 ? 0xF2 : 0xF3;
        switch (base) {
            case 0: {
                VSlot a = pop_scalar(j);
                if (j->err) return;
                flush_eax(j);
                if (is_f64) { load_vslot64_axdx(j, &a); x86_and_ri(&j->cb, X86_EDX, 0x7FFFFFFF); }
                else { load_vslot32(j, &a, X86_EAX); x86_and_ri(&j->cb, X86_EAX, 0x7FFFFFFF); }
                push_eax(j, rk); return;
            }
            case 1: {
                VSlot a = pop_scalar(j);
                if (j->err) return;
                flush_eax(j);
                if (is_f64) { load_vslot64_axdx(j, &a); x86_xor_ri(&j->cb, X86_EDX, (int32_t)0x80000000u); }
                else { load_vslot32(j, &a, X86_EAX); x86_xor_ri(&j->cb, X86_EAX, (int32_t)0x80000000u); }
                push_eax(j, rk); return;
            }
            case 2: if (is_f64) emit_hlp_u64(j, rk, (void *)nw_hlp_f64_ceil, 0); else emit_hlp_u32(j, rk, (void *)nw_hlp_f32_ceil, 0); return;
            case 3: if (is_f64) emit_hlp_u64(j, rk, (void *)nw_hlp_f64_floor, 0); else emit_hlp_u32(j, rk, (void *)nw_hlp_f32_floor, 0); return;
            case 4: if (is_f64) emit_hlp_u64(j, rk, (void *)nw_hlp_f64_trunc, 0); else emit_hlp_u32(j, rk, (void *)nw_hlp_f32_trunc, 0); return;
            case 5: if (is_f64) emit_hlp_u64(j, rk, (void *)nw_hlp_f64_nearest, 0); else emit_hlp_u32(j, rk, (void *)nw_hlp_f32_nearest, 0); return;
            case 6: {
                VSlot a = pop_scalar(j);
                if (j->err) return;
                flush_eax(j);
                if (is_f64) {
                    load_f64_xmm(j, &a, 0);
                    x86_sse_op(&j->cb, 0xF2, 0x51, 0, 0);
                    x86_movq_m_xmm(&j->cb, X86_EBP, X86_SCRATCH_OFF, 0);
                    x86_load(&j->cb, X86_EAX, X86_EBP, X86_SCRATCH_OFF);
                    x86_load(&j->cb, X86_EDX, X86_EBP, X86_SCRATCH_OFF + 4);
                } else {
                    load_vslot32(j, &a, X86_EAX);
                    x86_movd_xmm_r(&j->cb, 0, X86_EAX);
                    x86_sse_op(&j->cb, 0xF3, 0x51, 0, 0);
                    x86_movd_r_xmm(&j->cb, X86_EAX, 0);
                }
                push_eax(j, rk); return;
            }
            case 7: case 8: case 9: case 10: {
                static const uint8_t sops[4] = { 0x58, 0x5C, 0x59, 0x5E };
                VSlot b = pop_scalar(j), a = pop_scalar(j);
                if (j->err) return;
                flush_eax(j);
                if (is_f64) {
                    if (b.loc == VLOC_EAX) { load_f64_xmm(j, &b, 1); load_f64_xmm(j, &a, 0); }
                    else { load_f64_xmm(j, &a, 0); load_f64_xmm(j, &b, 1); }
                    x86_sse_op(&j->cb, pfx, sops[base - 7], 0, 1);
                    x86_movq_m_xmm(&j->cb, X86_EBP, X86_SCRATCH_OFF, 0);
                    x86_load(&j->cb, X86_EAX, X86_EBP, X86_SCRATCH_OFF);
                    x86_load(&j->cb, X86_EDX, X86_EBP, X86_SCRATCH_OFF + 4);
                } else {
                    load_pair32(j, &a, X86_EAX, &b, X86_ECX);
                    x86_movd_xmm_r(&j->cb, 0, X86_EAX);
                    x86_movd_xmm_r(&j->cb, 1, X86_ECX);
                    x86_sse_op(&j->cb, pfx, sops[base - 7], 0, 1);
                    x86_movd_r_xmm(&j->cb, X86_EAX, 0);
                }
                push_eax(j, rk); return;
            }
            case 11: if (is_f64) emit_hlp_u64_u64(j, rk, (void *)nw_hlp_f64_min, 0); else emit_hlp_u32_u32(j, rk, (void *)nw_hlp_f32_min, 0); return;
            case 12: if (is_f64) emit_hlp_u64_u64(j, rk, (void *)nw_hlp_f64_max, 0); else emit_hlp_u32_u32(j, rk, (void *)nw_hlp_f32_max, 0); return;
            case 13: {
                VSlot b = pop_scalar(j), a = pop_scalar(j);
                if (j->err) return;
                flush_eax(j);
                if (is_f64) {
                    store_vslot64_mem(j, &b, X86_EBP, X86_SCRATCH_OFF);
                    load_vslot64_axdx(j, &a);
                    x86_and_ri(&j->cb, X86_EDX, 0x7FFFFFFF);
                    x86_load(&j->cb, X86_ECX, X86_EBP, X86_SCRATCH_OFF + 4);
                    x86_and_ri(&j->cb, X86_ECX, (int32_t)0x80000000u);
                    x86_alu_rr(&j->cb, 0x09, X86_EDX, X86_ECX);
                } else {
                    load_pair32(j, &a, X86_EAX, &b, X86_ECX);
                    x86_and_ri(&j->cb, X86_EAX, 0x7FFFFFFF);
                    x86_and_ri(&j->cb, X86_ECX, (int32_t)0x80000000u);
                    x86_alu_rr(&j->cb, 0x09, X86_EAX, X86_ECX);
                }
                push_eax(j, rk); return;
            }
        }
    }

    switch (op) {
        case 0xA7: { VSlot a = pop_scalar(j); if (j->err) return; flush_eax(j); load_vslot32(j, &a, X86_EAX); push_eax(j, NW_VAL_I32); return; }
        case 0xA8: emit_hlp_u32(j, NW_VAL_I32, (void *)nw_hlp_i32_trunc_f32_s, 1); return;
        case 0xA9: emit_hlp_u32(j, NW_VAL_I32, (void *)nw_hlp_i32_trunc_f32_u, 1); return;
        case 0xAA: emit_hlp_u64(j, NW_VAL_I32, (void *)nw_hlp_i32_trunc_f64_s, 1); return;
        case 0xAB: emit_hlp_u64(j, NW_VAL_I32, (void *)nw_hlp_i32_trunc_f64_u, 1); return;
        case 0xAC: { VSlot a = pop_scalar(j); if (j->err) return; flush_eax(j); load_vslot32(j, &a, X86_EAX); x86_cdq(&j->cb); push_eax(j, NW_VAL_I64); return; }
        case 0xAD: { VSlot a = pop_scalar(j); if (j->err) return; flush_eax(j); load_vslot32(j, &a, X86_EAX); x86_xor_zero(&j->cb, X86_EDX); push_eax(j, NW_VAL_I64); return; }
        case 0xAE: emit_hlp_u32(j, NW_VAL_I64, (void *)nw_hlp_i64_trunc_f32_s, 1); return;
        case 0xAF: emit_hlp_u32(j, NW_VAL_I64, (void *)nw_hlp_i64_trunc_f32_u, 1); return;
        case 0xB0: emit_hlp_u64(j, NW_VAL_I64, (void *)nw_hlp_i64_trunc_f64_s, 1); return;
        case 0xB1: emit_hlp_u64(j, NW_VAL_I64, (void *)nw_hlp_i64_trunc_f64_u, 1); return;
        case 0xB2: {
            VSlot a = pop_scalar(j); if (j->err) return; flush_eax(j);
            load_vslot32(j, &a, X86_EAX);
            x86_cvtsi2sf(&j->cb, 0xF3, 0, X86_EAX);
            x86_movd_r_xmm(&j->cb, X86_EAX, 0);
            push_eax(j, NW_VAL_F32); return;
        }
        case 0xB3: {
            /* f32.convert_i32_u: zero-extend to u64 and call exact nw_hlp_f32_convert_i64_u */
            VSlot a = pop_scalar(j); if (j->err) return; flush_eax(j);
            x86_sub_ri(&j->cb, X86_ESP, 16);
            store_vslot32_mem(j, &a, X86_ESP, 0, 1);
            x86_call_abs(&j->cb, (void *)nw_hlp_f32_convert_i64_u);
            x86_add_ri(&j->cb, X86_ESP, 16);
            push_eax(j, NW_VAL_F32); return;
        }
        case 0xB4: emit_hlp_u64(j, NW_VAL_F32, (void *)nw_hlp_f32_convert_i64_s, 0); return;
        case 0xB5: emit_hlp_u64(j, NW_VAL_F32, (void *)nw_hlp_f32_convert_i64_u, 0); return;
        case 0xB6: {
            VSlot a = pop_scalar(j); if (j->err) return; flush_eax(j);
            load_f64_xmm(j, &a, 0);
            x86_sse_op(&j->cb, 0xF2, 0x5A, 0, 0); /* cvtsd2ss */
            x86_movd_r_xmm(&j->cb, X86_EAX, 0);
            push_eax(j, NW_VAL_F32); return;
        }
        case 0xB7: {
            VSlot a = pop_scalar(j); if (j->err) return; flush_eax(j);
            load_vslot32(j, &a, X86_EAX);
            x86_cvtsi2sf(&j->cb, 0xF2, 0, X86_EAX);
            x86_movq_m_xmm(&j->cb, X86_EBP, X86_SCRATCH_OFF, 0);
            x86_load(&j->cb, X86_EAX, X86_EBP, X86_SCRATCH_OFF);
            x86_load(&j->cb, X86_EDX, X86_EBP, X86_SCRATCH_OFF + 4);
            push_eax(j, NW_VAL_F64); return;
        }
        case 0xB8: {
            VSlot a = pop_scalar(j); if (j->err) return; flush_eax(j);
            x86_sub_ri(&j->cb, X86_ESP, 16);
            store_vslot32_mem(j, &a, X86_ESP, 0, 1);
            x86_call_abs(&j->cb, (void *)nw_hlp_f64_convert_i64_u);
            x86_add_ri(&j->cb, X86_ESP, 16);
            push_eax(j, NW_VAL_F64); return;
        }
        case 0xB9: emit_hlp_u64(j, NW_VAL_F64, (void *)nw_hlp_f64_convert_i64_s, 0); return;
        case 0xBA: emit_hlp_u64(j, NW_VAL_F64, (void *)nw_hlp_f64_convert_i64_u, 0); return;
        case 0xBB: {
            VSlot a = pop_scalar(j); if (j->err) return; flush_eax(j);
            load_vslot32(j, &a, X86_EAX);
            x86_movd_xmm_r(&j->cb, 0, X86_EAX);
            x86_sse_op(&j->cb, 0xF3, 0x5A, 0, 0); /* cvtss2sd */
            x86_movq_m_xmm(&j->cb, X86_EBP, X86_SCRATCH_OFF, 0);
            x86_load(&j->cb, X86_EAX, X86_EBP, X86_SCRATCH_OFF);
            x86_load(&j->cb, X86_EDX, X86_EBP, X86_SCRATCH_OFF + 4);
            push_eax(j, NW_VAL_F64); return;
        }
        case 0xBC: case 0xBD: case 0xBE: case 0xBF: {
            static const uint8_t rks[4] = { NW_VAL_I32, NW_VAL_I64, NW_VAL_F32, NW_VAL_F64 };
            uint8_t rk = rks[op - 0xBC];
            VSlot a = pop_scalar(j); if (j->err) return; flush_eax(j);
            if (is_wide(rk)) load_vslot64_axdx(j, &a); else load_vslot32(j, &a, X86_EAX);
            push_eax(j, rk); return;
        }
        case 0xC0: case 0xC1: case 0xC2: case 0xC3: case 0xC4: {
            VSlot a = pop_scalar(j); if (j->err) return; flush_eax(j);
            load_vslot32(j, &a, X86_EAX);
            if (op == 0xC0) { x86_movsx_r8(&j->cb, X86_EAX, X86_EAX); push_eax(j, NW_VAL_I32); }
            else if (op == 0xC1) { x86_movsx_r16(&j->cb, X86_EAX, X86_EAX); push_eax(j, NW_VAL_I32); }
            else if (op == 0xC2) { x86_movsx_r8(&j->cb, X86_EAX, X86_EAX); x86_cdq(&j->cb); push_eax(j, NW_VAL_I64); }
            else if (op == 0xC3) { x86_movsx_r16(&j->cb, X86_EAX, X86_EAX); x86_cdq(&j->cb); push_eax(j, NW_VAL_I64); }
            else { x86_cdq(&j->cb); push_eax(j, NW_VAL_I64); }
            return;
        }
        default: j->err = 1; return;
    }
}

/* ---------- WasmGC (0xFB) ---------- */

static void emit_store_typed_field(Jit *j, uint8_t k, int addr_reg, int32_t disp, const VSlot *v) {
    if (k == NW_VAL_I8) {
        load_vslot32(j, v, X86_EAX);
        x86_store_8(&j->cb, addr_reg, disp, X86_EAX);
    } else if (k == NW_VAL_I16) {
        load_vslot32(j, v, X86_EAX);
        x86_store_16(&j->cb, addr_reg, disp, X86_EAX);
    } else if (k == NW_VAL_I64 || k == NW_VAL_F64) {
        load_vslot64_axdx(j, v);
        x86_store(&j->cb, addr_reg, disp, X86_EAX);
        x86_store(&j->cb, addr_reg, disp + 4, X86_EDX);
    } else {
        load_vslot32(j, v, X86_EAX);
        x86_store(&j->cb, addr_reg, disp, X86_EAX);
    }
}

static void emit_load_typed_field(Jit *j, uint8_t k, int sx, int addr_reg, int32_t disp, uint8_t *rk) {
    if (k == NW_VAL_I8) {
        if (sx) x86_load_s8(&j->cb, X86_EAX, addr_reg, disp);
        else x86_load_u8(&j->cb, X86_EAX, addr_reg, disp);
        *rk = NW_VAL_I32;
    } else if (k == NW_VAL_I16) {
        if (sx) x86_load_s16(&j->cb, X86_EAX, addr_reg, disp);
        else x86_load_u16(&j->cb, X86_EAX, addr_reg, disp);
        *rk = NW_VAL_I32;
    } else if (k == NW_VAL_I64 || k == NW_VAL_F64) {
        x86_load(&j->cb, X86_EAX, addr_reg, disp);
        x86_load(&j->cb, X86_EDX, addr_reg, disp + 4);
        *rk = k;
    } else {
        x86_load(&j->cb, X86_EAX, addr_reg, disp);
        *rk = k;
    }
}

static void emit_ref_test_code(Jit *j, int32_t raw_ht, int nullable) {
    /* ref MUST already be in EAX; returns 0/1 in EAX */
    int32_t target_ht = j_heap_type(j, raw_ht);
    if (j->err) return;
    x86_mov_ri(&j->cb, X86_EDX, (uint32_t)target_ht);
    x86_mov_ri(&j->cb, X86_ECX, (uint32_t)nullable);
    emit_call_stub(j, NW_STUB_REF_TEST);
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

            emit_sync_gc_sp(j, X86_ECX);
            x86_mov_ri(&j->cb, X86_EAX, ct->size_bytes);
            x86_mov_ri(&j->cb, X86_EDX, ctid);
            emit_call_stub(j, sub == 1 ? NW_STUB_STRUCT_ALLOC_Z : NW_STUB_STRUCT_ALLOC);

            if (sub == 0 && nf > 0) {
                x86_store(&j->cb, X86_EBP, X86_SCRATCH_OFF, X86_EAX); /* save ref */
                x86_lea_sib(&j->cb, X86_ECX, X86_HEAP, X86_EAX, 0, 0);
                for (uint32_t i = 0; i < nf; i++) {
                    emit_store_typed_field(j, fs[i].kind, X86_ECX, fs[i].offset, &j->vs[base_sp + i]);
                }
                x86_load(&j->cb, X86_EAX, X86_EBP, X86_SCRATCH_OFF);
            }
            while (j->sp > base_sp) (void)pop_vs(j);
            push_eax(j, NW_VAL_REF);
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
            flush_eax(j);
            load_vslot32(j, &obj, X86_EAX);
            emit_check_obj_type(j, ctid);
            x86_lea_sib(&j->cb, X86_ECX, X86_HEAP, X86_EAX, 0, fd.offset);
            uint8_t rk = NW_VAL_I32;
            emit_load_typed_field(j, fd.kind, sub == 3, X86_ECX, 0, &rk);
            push_eax(j, rk);
            return;
        }
        case 5: {
            uint32_t ltid = j_uleb32(j), fidx = j_uleb32(j);
            uint32_t ctid = j_type_id(j, ltid, NW_TYPE_STRUCT);
            if (j->err) return;
            const NwCanonType *ct = &j->vm->types[ctid];
            if (fidx >= ct->count) { j->err = 1; return; }
            NwFieldDesc fd = j->vm->fields[ct->data_off + fidx];
            flush_eax(j);
            VSlot val = pop_typed(j, fd.kind == NW_VAL_REF), obj = pop_ref(j);
            if (j->err) return;
            load_vslot32(j, &obj, X86_EAX);
            emit_check_obj_type(j, ctid);
            x86_lea_sib(&j->cb, X86_ECX, X86_HEAP, X86_EAX, 0, fd.offset);
            emit_store_typed_field(j, fd.kind, X86_ECX, 0, &val);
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
            emit_sync_gc_sp(j, X86_ECX);
            x86_sub_ri(&j->cb, X86_ESP, 16);
            x86_store(&j->cb, X86_ESP, 0, X86_VM);
            x86_store_imm32(&j->cb, X86_ESP, 4, ctid);
            x86_store(&j->cb, X86_ESP, 12, X86_ECX);
            load_vslot32(j, &len_s, X86_EAX);
            x86_store(&j->cb, X86_ESP, 8, X86_EAX);
            emit_call_stub(j, NW_STUB_ARRAY_ALLOC);
            x86_add_ri(&j->cb, X86_ESP, 16);
            if (sub == 6) {
                VSlot init_s = pop_typed(j, ct->size_bytes == NW_VAL_REF);
                x86_store(&j->cb, X86_EBP, X86_SCRATCH_OFF, X86_EAX); /* save arr_ref */
                /* nw_hlp_array_fill(vm [0], arr [4], idx=0 [8], val [12..19], len [20], tid [24]) -> 28B -> sub 32 */
                x86_sub_ri(&j->cb, X86_ESP, 32);
                x86_store(&j->cb, X86_ESP, 0, X86_VM);
                x86_store(&j->cb, X86_ESP, 4, X86_EAX);
                x86_store_imm32(&j->cb, X86_ESP, 8, 0);
                x86_load_sib(&j->cb, X86_EDX, X86_HEAP, X86_EAX, 0, 4); /* len */
                x86_store(&j->cb, X86_ESP, 20, X86_EDX);
                x86_store_imm32(&j->cb, X86_ESP, 24, ctid);
                if (is_wide((uint8_t)ct->size_bytes)) store_vslot64_mem(j, &init_s, X86_ESP, 12);
                else store_vslot32_mem(j, &init_s, X86_ESP, 12, 1);
                emit_call_stub(j, NW_STUB_ARRAY_FILL);
                x86_add_ri(&j->cb, X86_ESP, 32);
                x86_load(&j->cb, X86_EAX, X86_EBP, X86_SCRATCH_OFF);
            }
            push_eax(j, NW_VAL_REF);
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
            emit_sync_gc_sp(j, X86_ECX);
            x86_sub_ri(&j->cb, X86_ESP, 16);
            x86_store(&j->cb, X86_ESP, 0, X86_VM);
            x86_store_imm32(&j->cb, X86_ESP, 4, ctid);
            x86_store_imm32(&j->cb, X86_ESP, 8, alen);
            x86_store(&j->cb, X86_ESP, 12, X86_ECX);
            emit_call_stub(j, NW_STUB_ARRAY_ALLOC);
            x86_add_ri(&j->cb, X86_ESP, 16);
            x86_store(&j->cb, X86_EBP, X86_SCRATCH_OFF, X86_EAX);
            x86_lea_sib(&j->cb, X86_ECX, X86_HEAP, X86_EAX, 0, NW_OBJ_HDR_BYTES);
            for (uint32_t i = 0; i < alen; i++) {
                emit_store_typed_field(j, (uint8_t)ct->size_bytes, X86_ECX, (int32_t)(i * ct->count), &j->vs[base_sp + i]);
            }
            while (j->sp > base_sp) (void)pop_vs(j);
            x86_load(&j->cb, X86_EAX, X86_EBP, X86_SCRATCH_OFF);
            push_eax(j, NW_VAL_REF);
            return;
        }
        case 9: {
            uint32_t ltid = j_uleb32(j), didx = j_uleb32(j);
            uint32_t ctid = j_type_id(j, ltid, NW_TYPE_ARRAY);
            if (j->err || j->vm->types[ctid].size_bytes == NW_VAL_REF) { j->err = 1; return; }
            flush_eax(j);
            VSlot len_s = pop_scalar(j), off_s = pop_scalar(j);
            if (j->err) return;
            emit_sync_gc_sp(j, X86_ECX);
            /* nw_gc_alloc_array_data(vm [0], mod [4], ctid [8], didx [12], off [16], len [20], gc_sp [24]) -> 28B -> sub 32 */
            x86_sub_ri(&j->cb, X86_ESP, 32);
            x86_store(&j->cb, X86_ESP, 0, X86_VM);
            x86_store_imm32(&j->cb, X86_ESP, 4, j->vm->funcs[j->func_id].mod_id);
            x86_store_imm32(&j->cb, X86_ESP, 8, ctid);
            x86_store_imm32(&j->cb, X86_ESP, 12, didx);
            x86_store(&j->cb, X86_ESP, 24, X86_ECX);
            store_vslot32_mem(j, &off_s, X86_ESP, 16, 0);
            store_vslot32_mem(j, &len_s, X86_ESP, 20, 0);
            emit_call_stub(j, NW_STUB_ARRAY_DATA);
            x86_add_ri(&j->cb, X86_ESP, 32);
            push_eax(j, NW_VAL_REF);
            return;
        }
        case 11: case 12: case 13: {
            uint32_t ltid = j_uleb32(j);
            uint32_t ctid = j_type_id(j, ltid, NW_TYPE_ARRAY);
            if (j->err) return;
            const NwCanonType *ct = &j->vm->types[ctid];
            VSlot idx_s = pop_scalar(j), arr_s = pop_ref(j);
            if (j->err) return;
            flush_eax(j);
            load_pair32(j, &arr_s, X86_EAX, &idx_s, X86_ECX);
            emit_check_obj_type(j, ctid);
            x86_cmp_r_sib(&j->cb, X86_ECX, X86_HEAP, X86_EAX, 0, 4);
            emit_jcc_stub(j, X86_AE, NW_STUB_TRAP_OOB_ARR);
            x86_lea_sib(&j->cb, X86_EAX, X86_HEAP, X86_EAX, 0, NW_OBJ_HDR_BYTES);
            int scale = ct->count == 1 ? 0 : (ct->count == 2 ? 1 : (ct->count == 4 ? 2 : 3));
            x86_lea_sib(&j->cb, X86_ECX, X86_EAX, X86_ECX, scale, 0);
            uint8_t rk = NW_VAL_I32;
            emit_load_typed_field(j, (uint8_t)ct->size_bytes, sub == 12, X86_ECX, 0, &rk);
            push_eax(j, rk);
            return;
        }
        case 14: {
            uint32_t ltid = j_uleb32(j);
            uint32_t ctid = j_type_id(j, ltid, NW_TYPE_ARRAY);
            if (j->err) return;
            const NwCanonType *ct = &j->vm->types[ctid];
            flush_eax(j);
            VSlot val_s = pop_typed(j, ct->size_bytes == NW_VAL_REF);
            VSlot idx_s = pop_scalar(j), arr_s = pop_ref(j);
            if (j->err) return;
            load_vslot32(j, &arr_s, X86_EAX);
            load_vslot32(j, &idx_s, X86_ECX);
            emit_check_obj_type(j, ctid);
            x86_cmp_r_sib(&j->cb, X86_ECX, X86_HEAP, X86_EAX, 0, 4);
            emit_jcc_stub(j, X86_AE, NW_STUB_TRAP_OOB_ARR);
            x86_lea_sib(&j->cb, X86_EAX, X86_HEAP, X86_EAX, 0, NW_OBJ_HDR_BYTES);
            int scale = ct->count == 1 ? 0 : (ct->count == 2 ? 1 : (ct->count == 4 ? 2 : 3));
            x86_lea_sib(&j->cb, X86_ECX, X86_EAX, X86_ECX, scale, 0);
            emit_store_typed_field(j, (uint8_t)ct->size_bytes, X86_ECX, 0, &val_s);
            return;
        }
        case 15: {
            VSlot arr_s = pop_ref(j);
            if (j->err) return;
            flush_eax(j);
            x86_sub_ri(&j->cb, X86_ESP, 16);
            x86_store(&j->cb, X86_ESP, 0, X86_VM);
            store_vslot32_mem(j, &arr_s, X86_ESP, 4, 0);
            emit_call_stub(j, NW_STUB_ARRAY_LEN);
            x86_add_ri(&j->cb, X86_ESP, 16);
            push_eax(j, NW_VAL_I32);
            return;
        }
        case 16: {
            uint32_t ltid = j_uleb32(j);
            uint32_t ctid = j_type_id(j, ltid, NW_TYPE_ARRAY);
            if (j->err) return;
            const NwCanonType *ct = &j->vm->types[ctid];
            flush_eax(j);
            VSlot l = pop_scalar(j), v = pop_typed(j, ct->size_bytes == NW_VAL_REF);
            VSlot idx = pop_scalar(j), arr = pop_ref(j);
            if (j->err) return;
            /* nw_hlp_array_fill(vm [0], arr [4], idx [8], val [12..19], len [20], tid [24]) */
            x86_sub_ri(&j->cb, X86_ESP, 32);
            x86_store(&j->cb, X86_ESP, 0, X86_VM);
            store_vslot32_mem(j, &arr, X86_ESP, 4, 0);
            store_vslot32_mem(j, &idx, X86_ESP, 8, 0);
            if (is_wide((uint8_t)ct->size_bytes)) store_vslot64_mem(j, &v, X86_ESP, 12);
            else store_vslot32_mem(j, &v, X86_ESP, 12, 1);
            store_vslot32_mem(j, &l, X86_ESP, 20, 0);
            x86_store_imm32(&j->cb, X86_ESP, 24, ctid);
            emit_call_stub(j, NW_STUB_ARRAY_FILL);
            x86_add_ri(&j->cb, X86_ESP, 32);
            return;
        }
        case 17: {
            uint32_t dlt = j_uleb32(j), slt = j_uleb32(j);
            uint32_t dct = j_type_id(j, dlt, NW_TYPE_ARRAY);
            uint32_t sct = j_type_id(j, slt, NW_TYPE_ARRAY);
            if (j->err || j->vm->types[dct].size_bytes != j->vm->types[sct].size_bytes ||
                j->vm->types[dct].count != j->vm->types[sct].count) { j->err = 1; return; }
            flush_eax(j);
            VSlot len = pop_scalar(j), si = pop_scalar(j), sr = pop_ref(j), di = pop_scalar(j), dr = pop_ref(j);
            if (j->err) return;
            x86_sub_ri(&j->cb, X86_ESP, 32);
            x86_store(&j->cb, X86_ESP, 0, X86_VM);
            store_vslot32_mem(j, &dr, X86_ESP, 4, 0);
            store_vslot32_mem(j, &di, X86_ESP, 8, 0);
            store_vslot32_mem(j, &sr, X86_ESP, 12, 0);
            store_vslot32_mem(j, &si, X86_ESP, 16, 0);
            store_vslot32_mem(j, &len, X86_ESP, 20, 0);
            x86_store_imm32(&j->cb, X86_ESP, 24, dct);
            emit_call_stub(j, NW_STUB_ARRAY_COPY);
            x86_add_ri(&j->cb, X86_ESP, 32);
            return;
        }
        case 20: case 21: {
            int32_t ht = j_sleb32(j);
            VSlot r = pop_ref(j);
            if (j->err) return;
            flush_eax(j);
            load_vslot32(j, &r, X86_EAX);
            emit_ref_test_code(j, ht, sub == 21);
            push_eax(j, NW_VAL_I32); return;
        }
        case 22: case 23: {
            int32_t ht = j_sleb32(j);
            int32_t target_ht = j_heap_type(j, ht);
            VSlot r = pop_ref(j);
            if (j->err) return;
            flush_eax(j);
            load_vslot32(j, &r, X86_EAX);
            x86_mov_ri(&j->cb, X86_EDX, (uint32_t)target_ht);
            x86_mov_ri(&j->cb, X86_ECX, sub == 23 ? 1u : 0u);
            emit_call_stub(j, NW_STUB_REF_CAST);
            push_eax(j, NW_VAL_REF); return;
        }
        case 24: case 25: {
            if (j->pos >= j->end) { j->err = 1; return; }
            uint8_t flags = j->code[j->pos++];
            uint32_t label = j_uleb32(j); (void)j_sleb32(j); int32_t ht2 = j_sleb32(j);
            if (j->err || flags > 3u) { j->err = 1; return; }
            VSlot r = pop_ref(j);
            if (j->err) return;
            flush_eax(j);
            load_vslot32(j, &r, X86_EAX);
            x86_store(&j->cb, X86_EBP, X86_SCRATCH_OFF, X86_EAX);
            emit_ref_test_code(j, ht2, (flags & 2u) != 0);
            x86_store(&j->cb, X86_EBP, X86_SCRATCH_OFF + 4, X86_EAX); /* save test result */
            x86_load(&j->cb, X86_EAX, X86_EBP, X86_SCRATCH_OFF);
            push_eax(j, NW_VAL_REF);
            flush_eax(j);
            x86_load(&j->cb, X86_EAX, X86_EBP, X86_SCRATCH_OFF + 4);
            x86_test_rr(&j->cb, X86_EAX, X86_EAX);
            size_t skip = x86_jcc_rel32(&j->cb, sub == 24 ? X86_E : X86_NE);
            emit_branch_to(j, label, 0);
            x86_patch_rel32(&j->cb, skip, j->cb.len); return;
        }
        case 26: case 27: {
            VSlot top = peek_vs(j);
            if (j->err || top.kind != NW_VAL_REF) { j->err = 1; return; }
            return;
        }
        case 28: {
            VSlot v = pop_scalar(j);
            if (j->err) return;
            flush_eax(j);
            load_vslot32(j, &v, X86_EAX);
            x86_shift_imm(&j->cb, 4, X86_EAX, 1);
            x86_or_ri(&j->cb, X86_EAX, 1);
            push_eax(j, NW_VAL_REF); return;
        }
        case 29: case 30: {
            VSlot r = pop_ref(j);
            if (j->err) return;
            flush_eax(j);
            load_vslot32(j, &r, X86_EAX);
            x86_test_rr(&j->cb, X86_EAX, X86_EAX);
            emit_jcc_stub(j, X86_E, NW_STUB_TRAP_NULL_REF);
            x86_test_ri(&j->cb, X86_EAX, 1);
            emit_jcc_stub(j, X86_E, NW_STUB_TRAP_BAD_CAST);
            x86_shift_imm(&j->cb, sub == 29 ? 7 : 5, X86_EAX, 1);
            push_eax(j, NW_VAL_I32); return;
        }
        default: j->err = 1; return;
    }
}

/* ---------- Misc (0xFC) ---------- */

static void emit_misc_op(Jit *j) {
    uint32_t sub = j_uleb32(j);
    if (j->err) return;
    switch (sub) {
        case 0: emit_hlp_u32(j, NW_VAL_I32, (void *)nw_hlp_i32_trunc_sat_f32_s, 0); return;
        case 1: emit_hlp_u32(j, NW_VAL_I32, (void *)nw_hlp_i32_trunc_sat_f32_u, 0); return;
        case 2: emit_hlp_u64(j, NW_VAL_I32, (void *)nw_hlp_i32_trunc_sat_f64_s, 0); return;
        case 3: emit_hlp_u64(j, NW_VAL_I32, (void *)nw_hlp_i32_trunc_sat_f64_u, 0); return;
        case 4: emit_hlp_u32(j, NW_VAL_I64, (void *)nw_hlp_i64_trunc_sat_f32_s, 0); return;
        case 5: emit_hlp_u32(j, NW_VAL_I64, (void *)nw_hlp_i64_trunc_sat_f32_u, 0); return;
        case 6: emit_hlp_u64(j, NW_VAL_I64, (void *)nw_hlp_i64_trunc_sat_f64_s, 0); return;
        case 7: emit_hlp_u64(j, NW_VAL_I64, (void *)nw_hlp_i64_trunc_sat_f64_u, 0); return;
        case 8: {
            uint32_t didx = j_uleb32(j);
            if (j->err || j->pos >= j->end || j->code[j->pos++] != 0) { j->err = 1; return; }
            flush_eax(j); VSlot l = pop_scalar(j), s = pop_scalar(j), d = pop_scalar(j);
            if (j->err) return;
            x86_sub_ri(&j->cb, X86_ESP, 32);
            x86_store(&j->cb, X86_ESP, 0, X86_VM);
            x86_store_imm32(&j->cb, X86_ESP, 4, j->vm->funcs[j->func_id].mod_id);
            x86_store_imm32(&j->cb, X86_ESP, 8, didx);
            store_vslot32_mem(j, &d, X86_ESP, 12, 0);
            store_vslot32_mem(j, &s, X86_ESP, 16, 0);
            store_vslot32_mem(j, &l, X86_ESP, 20, 0);
            x86_call_abs(&j->cb, (void *)nw_hlp_mem_init);
            x86_add_ri(&j->cb, X86_ESP, 32);
            return;
        }
        case 9: {
            uint32_t didx = j_uleb32(j);
            if (j->err) return;
            flush_eax(j);
            x86_sub_ri(&j->cb, X86_ESP, 16);
            x86_store(&j->cb, X86_ESP, 0, X86_VM);
            x86_store_imm32(&j->cb, X86_ESP, 4, j->vm->funcs[j->func_id].mod_id);
            x86_store_imm32(&j->cb, X86_ESP, 8, didx);
            x86_call_abs(&j->cb, (void *)nw_hlp_data_drop);
            x86_add_ri(&j->cb, X86_ESP, 16);
            return;
        }
        case 10: {
            if (j->pos + 2 > j->end || j->code[j->pos] != 0 || j->code[j->pos + 1] != 0) { j->err = 1; return; }
            j->pos += 2;
            flush_eax(j); VSlot l = pop_scalar(j), s = pop_scalar(j), d = pop_scalar(j);
            if (j->err) return;
            x86_sub_ri(&j->cb, X86_ESP, 16);
            x86_store(&j->cb, X86_ESP, 0, X86_VM);
            store_vslot32_mem(j, &d, X86_ESP, 4, 0);
            store_vslot32_mem(j, &s, X86_ESP, 8, 0);
            store_vslot32_mem(j, &l, X86_ESP, 12, 0);
            x86_call_abs(&j->cb, (void *)nw_hlp_mem_copy);
            x86_add_ri(&j->cb, X86_ESP, 16);
            return;
        }
        case 11: {
            if (j->pos >= j->end || j->code[j->pos++] != 0) { j->err = 1; return; }
            flush_eax(j); VSlot l = pop_scalar(j), v = pop_scalar(j), d = pop_scalar(j);
            if (j->err) return;
            x86_sub_ri(&j->cb, X86_ESP, 16);
            x86_store(&j->cb, X86_ESP, 0, X86_VM);
            store_vslot32_mem(j, &d, X86_ESP, 4, 0);
            store_vslot32_mem(j, &v, X86_ESP, 8, 0);
            store_vslot32_mem(j, &l, X86_ESP, 12, 0);
            x86_call_abs(&j->cb, (void *)nw_hlp_mem_fill);
            x86_add_ri(&j->cb, X86_ESP, 16);
            return;
        }
        case 16: {
            uint32_t tidx = j_uleb32(j);
            if (j->err || tidx != 0) { j->err = 1; return; }
            flush_eax(j);
            x86_load(&j->cb, X86_EAX, X86_VM, (int32_t)offsetof(NwVM, table_size));
            push_eax(j, NW_VAL_I32);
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
            add_br_patch(cur, x86_jmp_rel32(&j->cb));
        }
        if (!parent_unreach) x86_patch_rel32(&j->cb, cur->if_false_patch, j->cb.len);
        j->sp = cur->entry_sp; j->eax_idx = -1;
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
            if (b.kind == CTRL_TRY) x86_dec_mem(&j->cb, X86_VM, (int32_t)offsetof(NwVM, exn_sp));
            if (b.res_kind != NW_VAL_VOID) {
                VSlot v = pop_typed(j, b.res_kind == NW_VAL_REF);
                if (j->err) { free(b.br_patches); j->ctrl[cidx].br_patches = NULL; return; }
                if (b.kind == CTRL_FUNC) {
                    if (is_wide(b.res_kind)) load_vslot64_axdx(j, &v);
                    else { load_vslot32(j, &v, X86_EAX); x86_xor_zero(&j->cb, X86_EDX); }
                } else {
                    CtrlBlock tmp = b; tmp.kind = CTRL_BLOCK;
                    store_block_result(j, &tmp, &v);
                }
            }
            if (j->sp != b.entry_sp) { free(b.br_patches); j->ctrl[cidx].br_patches = NULL; j->err = 1; return; }
        }
        if (b.kind == CTRL_IF && !b.has_else && !parent_unreach) x86_patch_rel32(&j->cb, b.if_false_patch, j->cb.len);
        for (uint32_t i = 0; i < b.br_count; i++) x86_patch_rel32(&j->cb, b.br_patches[i], j->cb.len);
        free(b.br_patches);

        for (uint32_t i = 0; i < j->pad_count; i++) {
            if (j->pads[i].target_ctrl_idx == cidx && !j->pads[i].has_target) {
                j->pads[i].target_off = (b.kind == CTRL_LOOP) ? b.loop_off : j->cb.len;
                j->pads[i].has_target = 1;
            }
        }

        j->ctrl_sp--; j->sp = b.entry_sp; j->eax_idx = -1;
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
            if (cond.loc == VLOC_EAX) {
                x86_store(&j->cb, X86_EBP, X86_SCRATCH_OFF, X86_EAX);
                flush_all_locals(j);
                x86_load(&j->cb, X86_EAX, X86_EBP, X86_SCRATCH_OFF);
            } else {
                flush_all_locals(j);
                load_vslot32(j, &cond, X86_EAX);
            }
            x86_test_rr(&j->cb, X86_EAX, X86_EAX);
            size_t fp = x86_jcc_rel32(&j->cb, X86_E);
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
            /* nw_hlp_push_exn_frame(vm [0], s_rbp [4..11], s_rsp [12..19], s_gcb [20], cl [24], cnt_base [28..35]) -> 36B -> sub 48 */
            x86_mov_rr(&j->cb, X86_EAX, X86_ESP); /* normal ESP BEFORE sub 48 */
            x86_sub_ri(&j->cb, X86_ESP, 48);
            x86_store(&j->cb, X86_ESP, 0, X86_VM);
            x86_store(&j->cb, X86_ESP, 4, X86_EBP);
            x86_store_imm32(&j->cb, X86_ESP, 8, 0);
            x86_store(&j->cb, X86_ESP, 12, X86_EAX);
            x86_store_imm32(&j->cb, X86_ESP, 16, 0);
            x86_store(&j->cb, X86_ESP, 20, X86_GC_BASE);
            x86_store_imm32(&j->cb, X86_ESP, 24, (uint32_t)(uintptr_t)clauses);
            x86_load(&j->cb, X86_ECX, X86_EBP, -12); /* fn_exn_base */
            x86_store(&j->cb, X86_ESP, 28, X86_ECX);
            x86_store_imm32(&j->cb, X86_ESP, 32, nc);
            emit_call_stub(j, NW_STUB_PUSH_EXN);
            x86_add_ri(&j->cb, X86_ESP, 48);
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
            emit_sync_gc_sp(j, X86_ECX);
            x86_sub_ri(&j->cb, X86_ESP, 16);
            x86_store(&j->cb, X86_ESP, 0, X86_VM);
            x86_store_imm32(&j->cb, X86_ESP, 4, gtid);
            x86_store(&j->cb, X86_ESP, 12, X86_ECX);
            if (tt->count > 0) { load_vslot32(j, &pl, X86_EAX); x86_store(&j->cb, X86_ESP, 8, X86_EAX); }
            else x86_store_imm32(&j->cb, X86_ESP, 8, NW_REF_NULL);
            emit_call_stub(j, NW_STUB_THROW);
            cur->unreachable = 1; return;
        }
        case 0x0A: {
            VSlot exn = pop_ref(j);
            if (j->err) return;
            flush_eax(j);
            x86_sub_ri(&j->cb, X86_ESP, 16);
            x86_store(&j->cb, X86_ESP, 0, X86_VM);
            store_vslot32_mem(j, &exn, X86_ESP, 4, 0);
            emit_call_stub(j, NW_STUB_THROW_REF);
            cur->unreachable = 1; return;
        }
        case 0x0C: { uint32_t lbl = j_uleb32(j); if (j->err) return; emit_branch_to(j, lbl, 1); cur->unreachable = 1; return; }
        case 0x0D: {
            uint32_t lbl = j_uleb32(j);
            VSlot cond = pop_scalar(j);
            if (j->err) return;
            if (cond.loc == VLOC_EAX) {
                x86_test_rr(&j->cb, X86_EAX, X86_EAX);
            } else {
                flush_eax(j);
                load_vslot32(j, &cond, X86_EAX);
                x86_test_rr(&j->cb, X86_EAX, X86_EAX);
            }
            size_t skip = x86_jcc_rel32(&j->cb, X86_E);
            emit_branch_to(j, lbl, 0);
            x86_patch_rel32(&j->cb, skip, j->cb.len);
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
            flush_eax(j);
            load_vslot32(j, &idx, X86_EAX);
            if (n < 8) {
                for (uint32_t i = 0; i < n && !j->err; i++) {
                    x86_cmp_ri(&j->cb, X86_EAX, (int32_t)i);
                    size_t nx = x86_jcc_rel32(&j->cb, X86_NE);
                    emit_branch_to(j, lbls[i], 0);
                    x86_patch_rel32(&j->cb, nx, j->cb.len);
                }
                if (!j->err) emit_branch_to(j, lbls[n], 1);
            } else {
                x86_cmp_ri(&j->cb, X86_EAX, (int32_t)n);
                size_t def_j = x86_jcc_rel32(&j->cb, X86_AE);
                x86_u8(&j->cb, 0xE8); x86_u32(&j->cb, 0); /* call +0 */
                size_t base_eip = j->cb.len;
                x86_pop(&j->cb, X86_ECX);
                x86_u8(&j->cb, 0x81); x86_modrm_reg(&j->cb, 0, X86_ECX); /* add ecx, imm32 */
                size_t tbl_disp_off = j->cb.len;
                x86_u32(&j->cb, 0);
                x86_load_sib(&j->cb, X86_EDX, X86_ECX, X86_EAX, 2, 0);
                x86_alu_rr(&j->cb, 0x01, X86_ECX, X86_EDX);
                x86_jmp_reg(&j->cb, X86_ECX);
                size_t tbl_start = j->cb.len;
                x86_patch_i32(&j->cb, tbl_disp_off, (int32_t)(tbl_start - base_eip));
                for (uint32_t i = 0; i < n; i++) x86_u32(&j->cb, 0);
                for (uint32_t i = 0; i < n && !j->err && !j->cb.oom; i++) {
                    int32_t existing = -1;
                    for (uint32_t k = 0; k < i; k++) if (lbls[k] == lbls[i]) { existing = (int32_t)k; break; }
                    if (existing >= 0) {
                        int32_t v;
                        memcpy(&v, j->cb.buf + tbl_start + (size_t)existing * 4u, 4);
                        x86_patch_i32(&j->cb, tbl_start + (size_t)i * 4u, v);
                    } else {
                        x86_patch_i32(&j->cb, tbl_start + (size_t)i * 4u, (int32_t)(j->cb.len - tbl_start));
                        emit_branch_to(j, lbls[i], 0);
                    }
                }
                x86_patch_rel32(&j->cb, def_j, j->cb.len);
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
            flush_eax(j);
            VSlot cond = pop_scalar(j), v2 = pop_vs(j), v1 = pop_vs(j);
            if (j->err || (v1.kind == NW_VAL_REF) != (v2.kind == NW_VAL_REF)) { j->err = 1; return; }
            if (is_wide(v1.kind)) {
                store_vslot64_mem(j, &v1, X86_EBP, X86_SCRATCH_OFF);
                load_vslot64_axdx(j, &v2);
                load_vslot32(j, &cond, X86_ECX);
                x86_test_rr(&j->cb, X86_ECX, X86_ECX);
                x86_cmovcc_rm(&j->cb, X86_NE, X86_EAX, X86_EBP, X86_SCRATCH_OFF);
                x86_cmovcc_rm(&j->cb, X86_NE, X86_EDX, X86_EBP, X86_SCRATCH_OFF + 4);
            } else {
                load_vslot32(j, &v2, X86_EAX);
                load_vslot32(j, &v1, X86_EDX);
                load_vslot32(j, &cond, X86_ECX);
                x86_test_rr(&j->cb, X86_ECX, X86_ECX);
                x86_cmovcc_rr(&j->cb, X86_NE, X86_EAX, X86_EDX);
            }
            push_eax(j, v1.kind); return;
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
            if (op == 0x21 && v.loc == VLOC_EAX) {
                int need_fl = 0;
                for (uint32_t i = 0; i < j->sp; i++) if (j->vs[i].loc == VLOC_LOCAL && j->vs[i].slot == li) need_fl = 1;
                if (need_fl) {
                    x86_store(&j->cb, X86_EBP, X86_SCRATCH_OFF, X86_EAX);
                    if (is_wide(lm.kind)) x86_store(&j->cb, X86_EBP, X86_SCRATCH_OFF + 4, X86_EDX);
                    flush_local_refs(j, li);
                    x86_load(&j->cb, X86_EAX, X86_EBP, X86_SCRATCH_OFF);
                    if (is_wide(lm.kind)) x86_load(&j->cb, X86_EDX, X86_EBP, X86_SCRATCH_OFF + 4);
                }
                if (lm.kind == NW_VAL_REF) x86_store(&j->cb, X86_GC_BASE, (int32_t)(lm.slot * 4u), X86_EAX);
                else if (is_wide(lm.kind)) {
                    x86_store(&j->cb, X86_EBP, scalar_off(lm.slot), X86_EAX);
                    x86_store(&j->cb, X86_EBP, scalar_off(lm.slot) + 4, X86_EDX);
                } else {
                    x86_store(&j->cb, X86_EBP, scalar_off(lm.slot), X86_EAX);
                }
                return;
            }
            flush_eax(j);
            flush_local_refs(j, li);
            VSlot src_v = (op == 0x22) ? j->vs[j->sp - 1u] : v;
            if (lm.kind == NW_VAL_REF) {
                load_vslot32(j, &src_v, X86_EAX);
                x86_store(&j->cb, X86_GC_BASE, (int32_t)(lm.slot * 4u), X86_EAX);
            } else if (is_wide(lm.kind)) {
                store_vslot64_mem(j, &src_v, X86_EBP, scalar_off(lm.slot));
            } else {
                store_vslot32_mem(j, &src_v, X86_EBP, scalar_off(lm.slot), 0);
            }
            return;
        }
        case 0x23: {
            uint32_t gi = j_uleb32(j);
            if (j->err || gi >= j->mod->global_count) { j->err = 1; return; }
            uint32_t ggid = j->mod->global_map[gi];
            NwGlobalMeta gm = j->vm->global_metas[ggid];
            flush_eax(j);
            x86_load(&j->cb, X86_ECX, X86_VM, (int32_t)offsetof(NwVM, globals));
            x86_load(&j->cb, X86_EAX, X86_ECX, (int32_t)(ggid * 8u));
            if (is_wide(gm.kind)) x86_load(&j->cb, X86_EDX, X86_ECX, (int32_t)(ggid * 8u) + 4);
            if (gm.flags & 2u) {
                x86_test_rr(&j->cb, X86_EAX, X86_EAX);
                size_t ready = x86_jcc_rel32(&j->cb, X86_NE);
                emit_sync_gc_sp(j, X86_ECX);
                x86_mov_ri(&j->cb, X86_EAX, ggid);
                emit_call_stub(j, NW_STUB_LAZY_GLOBAL);
                x86_patch_rel32(&j->cb, ready, j->cb.len);
            }
            push_eax(j, gm.kind);
            return;
        }
        case 0x24: {
            uint32_t gi = j_uleb32(j);
            if (j->err || gi >= j->mod->global_count) { j->err = 1; return; }
            uint32_t ggid = j->mod->global_map[gi];
            NwGlobalMeta gm = j->vm->global_metas[ggid];
            VSlot v = pop_typed(j, gm.kind == NW_VAL_REF);
            if (j->err) return;
            flush_eax(j);
            if (is_wide(gm.kind)) load_vslot64_axdx(j, &v);
            else { load_vslot32(j, &v, X86_EAX); x86_xor_zero(&j->cb, X86_EDX); }
            x86_load(&j->cb, X86_ECX, X86_VM, (int32_t)offsetof(NwVM, globals));
            x86_store(&j->cb, X86_ECX, (int32_t)(ggid * 8u), X86_EAX);
            x86_store(&j->cb, X86_ECX, (int32_t)(ggid * 8u) + 4, X86_EDX);
            return;
        }
        case 0x25: {
            uint32_t tidx = j_uleb32(j);
            if (j->err || tidx != 0) { j->err = 1; return; }
            VSlot idx = pop_scalar(j);
            if (j->err) return;
            flush_eax(j);
            load_vslot32(j, &idx, X86_EAX);
            x86_alu_rm(&j->cb, 0x3B, X86_EAX, X86_VM, (int32_t)offsetof(NwVM, table_size));
            emit_jcc_stub(j, X86_AE, NW_STUB_TRAP_OOB_ARR);
            x86_load(&j->cb, X86_ECX, X86_VM, (int32_t)offsetof(NwVM, table_funcs));
            x86_load_sib(&j->cb, X86_EAX, X86_ECX, X86_EAX, 2, 0);
            push_eax(j, NW_VAL_REF); return;
        }
        case 0x26: {
            uint32_t tidx = j_uleb32(j);
            if (j->err || tidx != 0) { j->err = 1; return; }
            flush_eax(j);
            VSlot val = pop_ref(j), idx = pop_scalar(j);
            if (j->err) return;
            x86_sub_ri(&j->cb, X86_ESP, 16);
            x86_store(&j->cb, X86_ESP, 0, X86_VM);
            store_vslot32_mem(j, &idx, X86_ESP, 4, 0);
            store_vslot32_mem(j, &val, X86_ESP, 8, 0);
            emit_call_stub(j, NW_STUB_TABLE_SET);
            x86_add_ri(&j->cb, X86_ESP, 16);
            return;
        }
        case 0x3F: {
            if (j->pos >= j->end || j->code[j->pos++] != 0) { j->err = 1; return; }
            flush_eax(j);
            x86_load(&j->cb, X86_EAX, X86_VM, (int32_t)offsetof(NwVM, mem_size));
            x86_load(&j->cb, X86_EDX, X86_VM, (int32_t)offsetof(NwVM, mem_size) + 4);
            x86_shift_imm(&j->cb, 5, X86_EAX, 16);
            x86_shift_imm(&j->cb, 4, X86_EDX, 16);
            x86_alu_rr(&j->cb, 0x09, X86_EAX, X86_EDX);
            push_eax(j, NW_VAL_I32); return;
        }
        case 0x40: {
            if (j->pos >= j->end || j->code[j->pos++] != 0) { j->err = 1; return; }
            VSlot d = pop_scalar(j);
            if (j->err) return;
            flush_eax(j);
            x86_sub_ri(&j->cb, X86_ESP, 16);
            x86_store(&j->cb, X86_ESP, 0, X86_VM);
            store_vslot32_mem(j, &d, X86_ESP, 4, 0);
            x86_call_abs(&j->cb, (void *)nw_mem_grow);
            x86_add_ri(&j->cb, X86_ESP, 16);
            push_eax(j, NW_VAL_I32); return;
        }
        case 0x41: push_vs(j, (VSlot){ NW_VAL_I32, VLOC_IMM, 0, (uint32_t)j_sleb32(j) }); return;
        case 0x42: push_vs(j, (VSlot){ NW_VAL_I64, VLOC_IMM, 0, (uint64_t)j_sleb64(j) }); return;
        case 0x43: { uint32_t v = 0; if (j->pos + 4 > j->end) { j->err = 1; return; } memcpy(&v, j->code + j->pos, 4); j->pos += 4; push_vs(j, (VSlot){ NW_VAL_F32, VLOC_IMM, 0, v }); return; }
        case 0x44: { uint64_t v = 0; if (j->pos + 8 > j->end) { j->err = 1; return; } memcpy(&v, j->code + j->pos, 8); j->pos += 8; push_vs(j, (VSlot){ NW_VAL_F64, VLOC_IMM, 0, v }); return; }
        case 0xD0: (void)j_sleb32(j); push_vs(j, (VSlot){ NW_VAL_REF, VLOC_IMM, 0, NW_REF_NULL }); return;
        case 0xD1: {
            VSlot r = pop_ref(j); if (j->err) return; flush_eax(j);
            load_vslot32(j, &r, X86_EAX); x86_test_rr(&j->cb, X86_EAX, X86_EAX);
            x86_setcc(&j->cb, X86_E, X86_EAX); push_eax(j, NW_VAL_I32); return;
        }
        case 0xD2: { uint32_t lfi = j_uleb32(j); if (j->err || lfi >= j->mod->func_count) { j->err = 1; return; } push_vs(j, (VSlot){ NW_VAL_REF, VLOC_IMM, 0, NW_MAKE_FUNC(j->mod->func_map[lfi]) }); return; }
        case 0xD3: {
            VSlot b = pop_ref(j), a = pop_ref(j); if (j->err) return; flush_eax(j);
            load_pair32(j, &a, X86_EAX, &b, X86_ECX);
            x86_alu_rr(&j->cb, 0x39, X86_EAX, X86_ECX);
            x86_setcc(&j->cb, X86_E, X86_EAX); push_eax(j, NW_VAL_I32); return;
        }
        case 0xD4: {
            VSlot r = pop_ref(j); if (j->err) return; flush_eax(j);
            load_vslot32(j, &r, X86_EAX); x86_test_rr(&j->cb, X86_EAX, X86_EAX);
            emit_jcc_stub(j, X86_E, NW_STUB_TRAP_NULL_REF);
            push_eax(j, NW_VAL_REF); return;
        }
        case 0xD5: {
            uint32_t lbl = j_uleb32(j);
            VSlot r = pop_ref(j); if (j->err) return; flush_eax(j);
            load_vslot32(j, &r, X86_EAX);
            x86_store(&j->cb, X86_EBP, X86_SCRATCH_OFF, X86_EAX);
            x86_test_rr(&j->cb, X86_EAX, X86_EAX);
            size_t nn = x86_jcc_rel32(&j->cb, X86_NE);
            emit_branch_to(j, lbl, 0);
            x86_patch_rel32(&j->cb, nn, j->cb.len);
            x86_load(&j->cb, X86_EAX, X86_EBP, X86_SCRATCH_OFF);
            push_eax(j, NW_VAL_REF); return;
        }
        case 0xD6: {
            uint32_t lbl = j_uleb32(j);
            flush_eax(j);
            VSlot r = peek_vs(j);
            if (j->err || r.kind != NW_VAL_REF) { j->err = 1; return; }
            load_vslot32(j, &r, X86_EAX);
            x86_test_rr(&j->cb, X86_EAX, X86_EAX);
            size_t iz = x86_jcc_rel32(&j->cb, X86_E);
            emit_branch_to(j, lbl, 0);
            x86_patch_rel32(&j->cb, iz, j->cb.len);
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
        nw_set_error(vm, "x86 JIT invalid func_id %u", func_id);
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
    j.eax_idx = -1;

    uint32_t n_groups = j_uleb32(&j), n_params = ft->count;
    const uint8_t *pkinds = &vm->sig_bytes[ft->data_off];
    uint32_t lcap = n_params + 32;
    j.locals = (LocalMap *)malloc(lcap * sizeof(LocalMap));
    if (!j.locals) {
        vm->trap_code = NW_TRAP_OOM;
        nw_set_error(vm, "x86 JIT OOM allocating locals");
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
        nw_set_error(vm, "x86 JIT invalid local group count func %u", func_id);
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
     *   Before CALL: ESP % 16 == 0 -> after push ebp: ESP % 16 == 8
     *   sub esp, frame_bytes (where frame_bytes % 16 == 8) => ESP % 16 == 0 throughout body!
     */
    x86_push(&j.cb, X86_EBP);
    x86_mov_rr(&j.cb, X86_EBP, X86_ESP);
    x86_u8(&j.cb, 0x81); x86_modrm_reg(&j.cb, 5, X86_ESP); /* sub esp, imm32 */
    size_t frame_sz_off = j.cb.len;
    x86_u32(&j.cb, 0);

    x86_store(&j.cb, X86_EBP, -8, X86_GC_BASE);
    x86_lea_disp(&j.cb, X86_GC_BASE, X86_ECX, -(int32_t)(j.n_ref_params * 4u));
    x86_store(&j.cb, X86_EBP, -4, X86_GC_BASE);

    x86_u8(&j.cb, 0xB8); /* mov eax, imm32 (gc_bytes) */
    size_t gc_sz_off = j.cb.len;
    x86_u32(&j.cb, 0);
    emit_call_stub(&j, NW_STUB_PROLOGUE);

    if (j.pos < j.end && memchr(j.code + j.pos, 0x1F, j.end - j.pos) != NULL) {
        x86_load(&j.cb, X86_EAX, X86_VM, (int32_t)offsetof(NwVM, exn_sp));
        x86_store(&j.cb, X86_EBP, -12, X86_EAX);
    }

    uint32_t extra_refs = j.n_ref_locals - j.n_ref_params;
    if (extra_refs > 0) {
        if (extra_refs <= 8) {
            for (uint32_t i = j.n_ref_params; i < j.n_ref_locals; i++) {
                x86_store_imm32(&j.cb, X86_GC_BASE, (int32_t)(i * 4u), 0);
            }
        } else {
            x86_lea_disp(&j.cb, X86_EAX, X86_GC_BASE, (int32_t)(j.n_ref_params * 4u));
            x86_mov_ri(&j.cb, X86_ECX, extra_refs);
            size_t zl = j.cb.len;
            x86_store_imm32(&j.cb, X86_EAX, 0, 0);
            x86_add_ri(&j.cb, X86_EAX, 4);
            x86_sub_ri(&j.cb, X86_ECX, 1);
            size_t zb = x86_jcc_rel32(&j.cb, X86_NE);
            x86_patch_rel32(&j.cb, zb, zl);
        }
    }

    /* Copy incoming scalar args from [ebp + 8 + i*8] into local frame slots */
    for (uint32_t i = 0; i < n_scalar_params; i++) {
        int32_t src = (int32_t)(8u + i * 8u);
        int32_t dst = scalar_off(i);
        x86_load(&j.cb, X86_EAX, X86_EBP, src);
        x86_load(&j.cb, X86_EDX, X86_EBP, src + 4);
        x86_store(&j.cb, X86_EBP, dst, X86_EAX);
        x86_store(&j.cb, X86_EBP, dst + 4, X86_EDX);
    }

    uint32_t extra_sc = j.n_scalar_locals - n_scalar_params;
    if (extra_sc > 0) {
        if (extra_sc <= 8) {
            for (uint32_t i = n_scalar_params; i < j.n_scalar_locals; i++) {
                x86_store_imm32(&j.cb, X86_EBP, scalar_off(i), 0);
                x86_store_imm32(&j.cb, X86_EBP, scalar_off(i) + 4, 0);
            }
        } else {
            x86_lea_disp(&j.cb, X86_EAX, X86_EBP, scalar_off(n_scalar_params));
            x86_mov_ri(&j.cb, X86_ECX, extra_sc);
            size_t sl = j.cb.len;
            x86_store_imm32(&j.cb, X86_EAX, 0, 0);
            x86_store_imm32(&j.cb, X86_EAX, 4, 0);
            x86_sub_ri(&j.cb, X86_EAX, 8);
            x86_sub_ri(&j.cb, X86_ECX, 1);
            size_t sb = x86_jcc_rel32(&j.cb, X86_NE);
            x86_patch_rel32(&j.cb, sb, sl);
        }
    }

    push_ctrl(&j, (CtrlBlock){ CTRL_FUNC, (uint8_t)ft->size_bytes, 0, 0, 0, j.n_ref_locals, 0, 0, 0, NULL, 0, 0 });
    while (!j.err && j.ctrl_sp > 0 && j.pos < j.end) compile_one_op(&j, j.code[j.pos++]);

    if (j.err || j.ctrl_sp != 0 || j.pos != j.end || j.cb.oom) {
        for (uint32_t i = 0; i < j.ctrl_sp; i++) free(j.ctrl[i].br_patches);
        free(j.locals); free(j.vs); free(j.g_live); free(j.ctrl); free(j.pads); free(j.relocs); free(j.cb.buf);
        vm->trap_code = j.cb.oom ? NW_TRAP_OOM : NW_TRAP_COMPILE_ERR;
        nw_set_error(vm, "x86 JIT compile err func %u (mod %u, off %zu/%zu)", func_id, fm->mod_id, j.pos, j.end);
        return NULL;
    }

    /* Epilogue */
    x86_load(&j.cb, X86_GC_BASE, X86_EBP, -8);
    x86_mov_rr(&j.cb, X86_ESP, X86_EBP);
    x86_pop(&j.cb, X86_EBP);
    x86_ret(&j.cb);

    /* Catch landing pads */
    for (uint32_t i = 0; i < j.pad_count; i++) {
        PendingPad *pd = &j.pads[i];
        pd->pad_off = j.cb.len;
        if (pd->kind == 1 || pd->kind == 3) {
            int32_t off = (pd->kind == 1) ? (int32_t)offsetof(NwVM, caught_val1) : (int32_t)offsetof(NwVM, caught_val0);
            x86_load(&j.cb, X86_EAX, X86_VM, off);
            if (pd->target_ctrl_idx != 0) x86_store(&j.cb, X86_GC_BASE, (int32_t)(pd->target_g_slot * 4u), X86_EAX);
            else x86_xor_zero(&j.cb, X86_EDX);
        }
        size_t jp = x86_jmp_rel32(&j.cb);
        x86_patch_rel32(&j.cb, jp, pd->target_off);
    }

    uint32_t raw_frame = 24u + (j.n_scalar_locals + j.max_sp) * 8u;
    uint32_t frame_bytes = ((raw_frame + 7u) & ~15u) + 8u; /* always >= raw_frame and % 16 == 8 */
    uint32_t gc_bytes = (j.max_g_slots + 8u) * 4u;
    x86_patch_i32(&j.cb, frame_sz_off, (int32_t)frame_bytes);
    x86_patch_i32(&j.cb, gc_sz_off, (int32_t)gc_bytes);

    uint8_t *exec_ptr = (uint8_t *)jit_alloc_code(vm, j.cb.len);
    if (!exec_ptr) {
        free(j.locals); free(j.vs); free(j.g_live); free(j.ctrl); free(j.pads); free(j.relocs); free(j.cb.buf);
        vm->trap_code = NW_TRAP_OOM;
        nw_set_error(vm, "x86 JIT arena exhausted");
        return NULL;
    }

    if (!nw_jit_write_begin(exec_ptr, j.cb.len)) {
        free(j.locals); free(j.vs); free(j.g_live); free(j.ctrl); free(j.pads); free(j.relocs); free(j.cb.buf);
        vm->trap_code = NW_TRAP_OOM;
        nw_set_error(vm, "x86 JIT W^X write protect failed");
        return NULL;
    }
    memcpy(exec_ptr, j.cb.buf, j.cb.len);
    for (uint32_t i = 0; i < j.reloc_count; i++) {
        size_t off = j.relocs[i].disp_off;
        uint8_t *src_next = exec_ptr + off + 4u;
        uint8_t *dst = (uint8_t *)vm->jit->stubs[j.relocs[i].stub_id];
        int32_t rel = (int32_t)(dst - src_next);
        memcpy(exec_ptr + off, &rel, 4);
    }
    if (!nw_jit_write_end(exec_ptr, j.cb.len)) {
        free(j.locals); free(j.vs); free(j.g_live); free(j.ctrl); free(j.pads); free(j.relocs); free(j.cb.buf);
        vm->trap_code = NW_TRAP_OOM;
        nw_set_error(vm, "x86 JIT W^X exec protect failed");
        return NULL;
    }
    nw_jit_flush_icache(exec_ptr, j.cb.len);

    for (uint32_t i = 0; i < j.pad_count; i++) {
        j.pads[i].clauses[j.pads[i].clause_idx].target_rip = exec_ptr + j.pads[i].pad_off;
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

#endif /* NW_BACKEND_X86 */
