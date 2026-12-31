#include "nanowasm.h"
#include "jit_x64_emit.h"

#if NW_BACKEND_X64

#include <stddef.h>
#include <stdlib.h>
#include <string.h>

/* ============================================================================
 * Cross-Platform x86-64 Lazy Baseline JIT (SysV Linux/macOS/Android + Win64)
 *   - r12 = NwVM *vm (constant)
 *   - r13 = uint32_t *gc_sp (exact GC ref root top, synced at safepoints)
 *   - r14 = uint32_t *fn_gc_base (pinned per-function GC ref local/temp base)
 *   - r15 = uint8_t *gc_base (constant 2x semispace base)
 *   - VLOC_RAX: 1-register Top-of-Stack accumulator cache
 *   - Internal Wasm ABI is identical on SysV & Win64 (args in rdi..r9 + stack);
 *     Win64 C calls are adapted at stub/thunk boundaries via emit_call_c().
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

static int cb_grow(CodeBuf *c, size_t need) {
    if (c->oom) return 0;
    size_t ncap = c->cap ? c->cap * 2 : 512;
    while (ncap < c->len + need) ncap *= 2;
    uint8_t *nb = (uint8_t *)realloc(c->buf, ncap);
    if (!nb) { c->oom = 1; return 0; }
    c->buf = nb;
    c->cap = ncap;
    return 1;
}

static void *jit_alloc_code(NwVM *vm, size_t size) {
    NwJitArena *a = vm->jit;
    size_t page = nw_os_page_size();
    size = (size + 3u) & ~3u;
    if (a->used + size > a->reserve_size) return NULL;
    if (a->used + size > a->committed) {
        size_t step = (a->evict_base == 0) ? page : NW_JIT_COMMIT_STEP;
        size_t target = (a->used + size + step - 1u) & ~(step - 1u);
        if (target > a->reserve_size) target = a->reserve_size;
        if (!nw_jit_vmem_commit(a->base, a->committed, target - a->committed)) return NULL;
        a->committed = target;
    }
    void *ptr = a->base + a->used;
    a->used += size;
    vm->jit_code_bytes += size;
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

static void *copy_stub(NwVM *vm, CodeBuf *cb) {
    if (cb->oom) { free(cb->buf); memset(cb, 0, sizeof(*cb)); return NULL; }
    void *code = jit_alloc_code(vm, cb->len);
    if (code) {
        if (!nw_jit_write_begin(code, cb->len)) {
            free(cb->buf);
            memset(cb, 0, sizeof(*cb));
            return NULL;
        }
        memcpy(code, cb->buf, cb->len);
        if (!nw_jit_write_end(code, cb->len)) {
            free(cb->buf);
            memset(cb, 0, sizeof(*cb));
            return NULL;
        }
        nw_jit_flush_icache(code, cb->len);
    }
    free(cb->buf);
    memset(cb, 0, sizeof(*cb));
    return code;
}

/* ---------- Shared Compact Stubs (emitted once at offset 0 of JIT arena) ---------- */

static void *emit_call_dispatch_stub(NwVM *vm) {
    CodeBuf cb = {0};
    emit_load(&cb, 1, REG_RAX, REG_R12, (int32_t)offsetof(NwVM, func_offs));
    emit_load_sib(&cb, 0, REG_RAX, REG_RAX, REG_R10, 2, 0);
    emit_test_rr(&cb, 0, REG_RAX, REG_RAX);
    size_t slow = emit_jcc_rel32(&cb, CC_E);
    emit_load(&cb, 1, REG_R11, REG_R12, (int32_t)offsetof(NwVM, jit_base));
    emit_alu_rr(&cb, 1, 0x01, REG_RAX, REG_R11);
    emit_jmp_reg(&cb, REG_RAX);

    /* Slow path: compile func_id in r10d (rsp is 8 mod 16 -> 7 pushes aligns to 0 mod 16) */
    cb_patch_rel32(&cb, slow, cb.len);
    emit_push(&cb, REG_RDI);
    emit_push(&cb, REG_RSI);
    emit_push(&cb, REG_RDX);
    emit_push(&cb, REG_RCX);
    emit_push(&cb, REG_R8);
    emit_push(&cb, REG_R9);
    emit_push(&cb, REG_R10);

    emit_mov_rr(&cb, 1, REG_RDI, REG_R12);
    emit_mov_rr(&cb, 0, REG_RSI, REG_R10);
    emit_call_c(&cb, (void *)nw_jit_compile_func, 2);

    emit_pop(&cb, REG_R10);
    emit_pop(&cb, REG_R9);
    emit_pop(&cb, REG_R8);
    emit_pop(&cb, REG_RCX);
    emit_pop(&cb, REG_RDX);
    emit_pop(&cb, REG_RSI);
    emit_pop(&cb, REG_RDI);
    emit_jmp_reg(&cb, REG_RAX);
    return copy_stub(vm, &cb);
}

static void *emit_interrupt_stub(NwVM *vm) {
    CodeBuf cb = {0};
    emit_sub_ri(&cb, 1, REG_RSP, 8);
    emit_mov_rr(&cb, 1, REG_RDI, REG_R12);
    emit_call_c(&cb, (void *)nw_vm_check_interrupt, 1);
    emit_add_ri(&cb, 1, REG_RSP, 8);
    emit_ret(&cb);
    return copy_stub(vm, &cb);
}

static void *emit_struct_alloc_stub(NwVM *vm) {
    CodeBuf cb = {0};
    emit_load(&cb, 0, REG_RAX, REG_R12, (int32_t)offsetof(NwVM, gc_bump));
    emit_lea_sib(&cb, REG_R10, REG_RAX, REG_RSI, 0, 0);
    emit_load(&cb, 0, REG_R11, REG_R12, (int32_t)offsetof(NwVM, gc_limit));
    emit_alu_rr(&cb, 0, 0x39, REG_R10, REG_R11);
    size_t slow = emit_jcc_rel32(&cb, CC_A);

    emit_store(&cb, 0, REG_R12, (int32_t)offsetof(NwVM, gc_bump), REG_R10);
    emit_store_sib(&cb, 0, REG_R15, REG_RAX, 0, 0, REG_RDX);
    emit_mov_r_imm32(&cb, REG_R11, 0);
    emit_store_sib(&cb, 0, REG_R15, REG_RAX, 0, 4, REG_R11);

    emit_test_rr(&cb, 0, REG_RCX, REG_RCX);
    size_t no_zero = emit_jcc_rel32(&cb, CC_E);
    emit_lea_sib(&cb, REG_R8, REG_R15, REG_RAX, 0, 8);
    emit_lea_sib(&cb, REG_R9, REG_R15, REG_R10, 0, 0);
    size_t zloop = cb.len;
    emit_alu_rr(&cb, 1, 0x39, REG_R8, REG_R9);
    size_t zdone = emit_jcc_rel32(&cb, CC_AE);
    emit_store(&cb, 1, REG_R8, 0, REG_R11);
    emit_add_ri(&cb, 1, REG_R8, 8);
    size_t zback = emit_jmp_rel32(&cb);
    cb_patch_rel32(&cb, zback, zloop);
    cb_patch_rel32(&cb, zdone, cb.len);
    cb_patch_rel32(&cb, no_zero, cb.len);
    emit_ret(&cb);

    /* Slow path: call nw_gc_alloc_slow(r12, esi, edx, 0, r13) */
    cb_patch_rel32(&cb, slow, cb.len);
    emit_sub_ri(&cb, 1, REG_RSP, 8);
    emit_mov_rr(&cb, 1, REG_RDI, REG_R12);
    emit_mov_r_imm32(&cb, REG_RCX, 0);
    emit_mov_rr(&cb, 1, REG_R8, REG_R13);
    emit_call_c(&cb, (void *)nw_gc_alloc_slow, 5);
    emit_add_ri(&cb, 1, REG_RSP, 8);
    emit_ret(&cb);
    return copy_stub(vm, &cb);
}

static void *emit_lazy_global_stub(NwVM *vm) {
    CodeBuf cb = {0};
    emit_sub_ri(&cb, 1, REG_RSP, 8);
    emit_mov_rr(&cb, 1, REG_RDI, REG_R12);
    emit_mov_rr(&cb, 1, REG_RDX, REG_R13);
    emit_call_c(&cb, (void *)nw_eval_lazy_global, 3);
    emit_add_ri(&cb, 1, REG_RSP, 8);
    emit_ret(&cb);
    return copy_stub(vm, &cb);
}

static void *emit_trap_stub(NwVM *vm, uint32_t trap_code) {
    CodeBuf cb = {0};
    emit_and_ri(&cb, 1, REG_RSP, -16);
    emit_mov_rr(&cb, 1, REG_RDI, REG_R12);
    emit_mov_r_imm32(&cb, REG_RSI, trap_code);
    emit_call_c(&cb, (void *)nw_vm_trap, 2);
    return copy_stub(vm, &cb);
}

/* Cross-ABI C helper trampoline called via `call rel32` (rsp is 8 mod 16 on entry!) */
static void *emit_c_stub(NwVM *vm, void *fn, int argc) {
    CodeBuf cb = {0};
#if NW_OS_WINDOWS
    if (argc >= 7) emit_load(&cb, 1, REG_R10, REG_RSP, 8);
    emit_sub_ri(&cb, 1, REG_RSP, 56); /* 8 + 56 = 64 -> 16-aligned before call */
    if (argc >= 7) emit_store(&cb, 1, REG_RSP, 48, REG_R10);
    if (argc >= 6) emit_store(&cb, 1, REG_RSP, 40, REG_R9);
    if (argc >= 5) emit_store(&cb, 1, REG_RSP, 32, REG_R8);
    if (argc >= 4) emit_mov_rr(&cb, 1, REG_R9, REG_RCX);
    if (argc >= 3) emit_mov_rr(&cb, 1, REG_R8, REG_RDX);
    if (argc >= 2) emit_mov_rr(&cb, 1, REG_RDX, REG_RSI);
    if (argc >= 1) emit_mov_rr(&cb, 1, REG_RCX, REG_RDI);
    emit_call_abs(&cb, fn);
    emit_add_ri(&cb, 1, REG_RSP, 56);
    emit_ret(&cb);
#else
    (void)argc;
    emit_mov_r_imm64(&cb, REG_RAX, (uint64_t)(uintptr_t)fn);
    emit_jmp_reg(&cb, REG_RAX);
#endif
    return copy_stub(vm, &cb);
}

static void *emit_prologue_stub(NwVM *vm) {
    CodeBuf cb = {0};
    emit_load(&cb, 1, REG_RAX, REG_R12, (int32_t)offsetof(NwVM, stack_limit));
    emit_alu_rr(&cb, 1, 0x39, REG_RSP, REG_RAX);
    size_t ovf1 = emit_jcc_rel32(&cb, CC_B);

    emit_alu_rr(&cb, 1, 0x01, REG_R11, REG_R14);
    emit_load(&cb, 1, REG_R10, REG_R12, (int32_t)offsetof(NwVM, gc_stack_limit));
    emit_alu_rr(&cb, 1, 0x39, REG_R11, REG_R10);
    size_t ovf2 = emit_jcc_rel32(&cb, CC_A);

    emit_load(&cb, 0, REG_RAX, REG_R12, (int32_t)offsetof(NwVM, interrupt_ctr));
    emit_sub_ri(&cb, 0, REG_RAX, 1);
    emit_store(&cb, 0, REG_R12, (int32_t)offsetof(NwVM, interrupt_ctr), REG_RAX);
    size_t intr = emit_jcc_rel32(&cb, CC_LE);
    emit_ret(&cb);

    cb_patch_rel32(&cb, ovf1, cb.len);
    cb_patch_rel32(&cb, ovf2, cb.len);
    emit_and_ri(&cb, 1, REG_RSP, -16);
    emit_mov_rr(&cb, 1, REG_RDI, REG_R12);
    emit_mov_r_imm32(&cb, REG_RSI, NW_TRAP_STACK_OVERFLOW);
    emit_call_c(&cb, (void *)nw_vm_trap, 2);

    cb_patch_rel32(&cb, intr, cb.len);
    emit_push(&cb, REG_RDI); emit_push(&cb, REG_RSI); emit_push(&cb, REG_RDX);
    emit_push(&cb, REG_RCX); emit_push(&cb, REG_R8);  emit_push(&cb, REG_R9);
    emit_sub_ri(&cb, 1, REG_RSP, 8);
    emit_mov_rr(&cb, 1, REG_RDI, REG_R12);
    emit_call_c(&cb, (void *)nw_vm_check_interrupt, 1);
    emit_add_ri(&cb, 1, REG_RSP, 8);
    emit_pop(&cb, REG_R9);  emit_pop(&cb, REG_R8);  emit_pop(&cb, REG_RCX);
    emit_pop(&cb, REG_RDX); emit_pop(&cb, REG_RSI); emit_pop(&cb, REG_RDI);
    emit_ret(&cb);
    return copy_stub(vm, &cb);
}

static void *emit_ref_test_stub(NwVM *vm) {
    CodeBuf cb = {0};
    emit_mov_rr(&cb, 0, REG_RSI, REG_RSI);
    emit_test_rr(&cb, 0, REG_RSI, REG_RSI);
    size_t is_null = emit_jcc_rel32(&cb, CC_E);
    emit_test_ri(&cb, 0, REG_RSI, 7);
    size_t slow1 = emit_jcc_rel32(&cb, CC_NE);
    emit_load_sib(&cb, 0, REG_RAX, REG_R15, REG_RSI, 0, 0);
    emit_alu_rr(&cb, 0, 0x39, REG_RAX, REG_RDX);
    size_t slow2 = emit_jcc_rel32(&cb, CC_NE);
    emit_mov_r_imm32(&cb, REG_RAX, 1);
    emit_ret(&cb);

    cb_patch_rel32(&cb, is_null, cb.len);
    emit_mov_rr(&cb, 0, REG_RAX, REG_RCX);
    emit_ret(&cb);

    cb_patch_rel32(&cb, slow1, cb.len);
    cb_patch_rel32(&cb, slow2, cb.len);
    emit_sub_ri(&cb, 1, REG_RSP, 8);
    emit_mov_rr(&cb, 1, REG_RDI, REG_R12);
    emit_call_c(&cb, (void *)nw_ref_test_heap, 4);
    emit_add_ri(&cb, 1, REG_RSP, 8);
    emit_ret(&cb);
    return copy_stub(vm, &cb);
}

static void *emit_ref_cast_stub(NwVM *vm) {
    CodeBuf cb = {0};
    emit_mov_rr(&cb, 0, REG_RSI, REG_RSI);
    emit_test_rr(&cb, 0, REG_RSI, REG_RSI);
    size_t is_null = emit_jcc_rel32(&cb, CC_E);
    emit_test_ri(&cb, 0, REG_RSI, 7);
    size_t slow1 = emit_jcc_rel32(&cb, CC_NE);
    emit_load_sib(&cb, 0, REG_RAX, REG_R15, REG_RSI, 0, 0);
    emit_alu_rr(&cb, 0, 0x39, REG_RAX, REG_RDX);
    size_t slow2 = emit_jcc_rel32(&cb, CC_NE);
    emit_mov_rr(&cb, 0, REG_RAX, REG_RSI);
    emit_ret(&cb);

    cb_patch_rel32(&cb, is_null, cb.len);
    emit_test_rr(&cb, 0, REG_RCX, REG_RCX);
    size_t bad1 = emit_jcc_rel32(&cb, CC_E);
    emit_mov_r_imm32(&cb, REG_RAX, 0);
    emit_ret(&cb);

    cb_patch_rel32(&cb, slow1, cb.len);
    cb_patch_rel32(&cb, slow2, cb.len);
    emit_push(&cb, REG_RSI); /* rsp now 0 mod 16 */
    emit_mov_rr(&cb, 1, REG_RDI, REG_R12);
    emit_call_c(&cb, (void *)nw_ref_test_heap, 4);
    emit_test_rr(&cb, 0, REG_RAX, REG_RAX);
    size_t bad2 = emit_jcc_rel32(&cb, CC_E);
    emit_pop(&cb, REG_RAX);
    emit_ret(&cb);

    cb_patch_rel32(&cb, bad1, cb.len);
    cb_patch_rel32(&cb, bad2, cb.len);
    emit_and_ri(&cb, 1, REG_RSP, -16);
    emit_mov_rr(&cb, 1, REG_RDI, REG_R12);
    emit_mov_r_imm32(&cb, REG_RSI, NW_TRAP_BAD_CAST);
    emit_call_c(&cb, (void *)nw_vm_trap, 2);
    return copy_stub(vm, &cb);
}

/* Cold subtype check: eax=ref, r11d=expected_ctid, r12=vm; preserves rax,rcx,rdx,rsi,rdi,r8,r9,r10 */
static void *emit_check_obj_type_stub(NwVM *vm) {
    CodeBuf cb = {0};
    emit_push(&cb, REG_RBP);
    emit_mov_rr(&cb, 1, REG_RBP, REG_RSP);
    emit_and_ri(&cb, 1, REG_RSP, -16);
    emit_push(&cb, REG_RAX); emit_push(&cb, REG_RCX);
    emit_push(&cb, REG_RDX); emit_push(&cb, REG_RSI);
    emit_push(&cb, REG_RDI); emit_push(&cb, REG_R8);
    emit_push(&cb, REG_R9);  emit_push(&cb, REG_R10);
    emit_mov_rr(&cb, 1, REG_RDI, REG_R12);
    emit_mov_rr(&cb, 0, REG_RSI, REG_RAX);
    emit_mov_rr(&cb, 0, REG_RDX, REG_R11);
    emit_call_c(&cb, (void *)nw_hlp_check_obj_type, 3);
    emit_pop(&cb, REG_R10); emit_pop(&cb, REG_R9);
    emit_pop(&cb, REG_R8);  emit_pop(&cb, REG_RDI);
    emit_pop(&cb, REG_RSI); emit_pop(&cb, REG_RDX);
    emit_pop(&cb, REG_RCX); emit_pop(&cb, REG_RAX);
    emit_mov_rr(&cb, 1, REG_RSP, REG_RBP);
    emit_pop(&cb, REG_RBP);
    emit_ret(&cb);
    return copy_stub(vm, &cb);
}

static void *emit_unwind_stub(NwVM *vm) {
    /* void unwind_stub(void *rip, uint64_t rbp, uint64_t rsp, uint32_t *gc_sp, NwVM *vm) */
    CodeBuf cb = {0};
#if NW_OS_WINDOWS
    /* rcx=rip, rdx=rbp, r8=rsp, r9=gc_sp, [rsp+40]=vm */
    emit_load(&cb, 1, REG_R12, REG_RSP, 40);
    emit_load(&cb, 1, REG_R15, REG_R12, (int32_t)offsetof(NwVM, gc_base));
    emit_mov_rr(&cb, 1, REG_R13, REG_R9);
    emit_mov_rr(&cb, 1, REG_RBP, REG_RDX);
    emit_mov_rr(&cb, 1, REG_RSP, REG_R8);
    emit_load(&cb, 1, REG_R14, REG_RBP, -8);
    emit_jmp_reg(&cb, REG_RCX);
#else
    /* rdi=rip, rsi=rbp, rdx=rsp, rcx=gc_sp, r8=vm */
    emit_mov_rr(&cb, 1, REG_R12, REG_R8);
    emit_load(&cb, 1, REG_R15, REG_R12, (int32_t)offsetof(NwVM, gc_base));
    emit_mov_rr(&cb, 1, REG_R13, REG_RCX);
    emit_mov_rr(&cb, 1, REG_RBP, REG_RSI);
    emit_mov_rr(&cb, 1, REG_RSP, REG_RDX);
    emit_load(&cb, 1, REG_R14, REG_RBP, -8);
    emit_jmp_reg(&cb, REG_RDI);
#endif
    return copy_stub(vm, &cb);
}

static void *emit_enter_stub(NwVM *vm) {
    /* int enter_stub(NwVM *vm, void *fn, const uint64_t *args, size_t arg_count, uint64_t *res_out) */
    CodeBuf cb = {0};
    emit_push(&cb, REG_RBP);
    emit_mov_rr(&cb, 1, REG_RBP, REG_RSP);
    emit_push(&cb, REG_RBX);
    emit_push(&cb, REG_R12);
    emit_push(&cb, REG_R13);
    emit_push(&cb, REG_R14);
    emit_push(&cb, REG_R15);
#if NW_OS_WINDOWS
    emit_push(&cb, REG_RDI);
    emit_push(&cb, REG_RSI);
    const int32_t res_off = -64;
    const int32_t frame_sub = 184; /* 56 + 184 = 240 (16-aligned); [rsp+0..159] saves xmm6..15 */
#else
    const int32_t res_off = -48;
    const int32_t frame_sub = 24; /* 40 + 24 = 64 (16-aligned!) */
#endif
    emit_sub_ri(&cb, 1, REG_RSP, frame_sub);
#if NW_OS_WINDOWS
    for (int x = 6; x <= 15; x++) {
        if (x >= 8) cb_u8(&cb, 0x44);
        cb_u8(&cb, 0x0F); cb_u8(&cb, 0x11);
        cb_u8(&cb, (uint8_t)(0x84 | ((x & 7) << 3)));
        cb_u8(&cb, 0x24);
        cb_u32(&cb, (uint32_t)((x - 6) * 16));
    }
#endif

#if NW_OS_WINDOWS
    emit_mov_rr(&cb, 1, REG_R12, REG_RCX);
    emit_mov_rr(&cb, 1, REG_R11, REG_RDX);
    emit_mov_rr(&cb, 1, REG_R10, REG_R8);
    emit_mov_rr(&cb, 1, REG_RBX, REG_R9);
    emit_load(&cb, 1, REG_RAX, REG_RBP, 48);
    emit_store(&cb, 1, REG_RBP, res_off, REG_RAX);
#else
    emit_mov_rr(&cb, 1, REG_R12, REG_RDI);
    emit_mov_rr(&cb, 1, REG_R11, REG_RSI);
    emit_mov_rr(&cb, 1, REG_R10, REG_RDX);
    emit_mov_rr(&cb, 1, REG_RBX, REG_RCX);
    emit_store(&cb, 1, REG_RBP, res_off, REG_R8);
#endif

    emit_load(&cb, 1, REG_R13, REG_R12, (int32_t)offsetof(NwVM, gc_stack_base));
    emit_mov_rr(&cb, 1, REG_R14, REG_R13);
    emit_load(&cb, 1, REG_R15, REG_R12, (int32_t)offsetof(NwVM, gc_base));

    emit_store(&cb, 1, REG_R12, (int32_t)offsetof(NwVM, entry_rbp), REG_RBP);
    emit_store(&cb, 1, REG_R12, (int32_t)offsetof(NwVM, entry_rsp), REG_RSP);
    emit_mov_rr(&cb, 1, REG_RAX, REG_RSP);
    emit_sub_ri(&cb, 1, REG_RAX, 768 * 1024);
    emit_store(&cb, 1, REG_R12, (int32_t)offsetof(NwVM, stack_limit), REG_RAX);

    /* lea rax, [rip + on_trap] */
    cb_u8(&cb, 0x48); cb_u8(&cb, 0x8D); cb_u8(&cb, 0x05);
    size_t rip_patch = cb.len;
    cb_u32(&cb, 0);
    emit_store(&cb, 1, REG_R12, (int32_t)offsetof(NwVM, entry_unwind_rip), REG_RAX);

    /* Handle overflow args (arg_count > 6) */
    emit_cmp_ri(&cb, 1, REG_RBX, 6);
    size_t no_ovf = emit_jcc_rel32(&cb, CC_BE);
    emit_mov_rr(&cb, 1, REG_RAX, REG_RBX);
    emit_sub_ri(&cb, 1, REG_RAX, 6); /* rax = ovf count */
    emit_lea_disp(&cb, REG_RCX, REG_RAX, 1);
    emit_and_ri(&cb, 1, REG_RCX, -2);
    emit_shift_imm(&cb, 1, 4, REG_RCX, 3); /* rcx = aligned stack bytes */
    emit_alu_rr(&cb, 1, 0x29, REG_RSP, REG_RCX);
    emit_mov_r_imm32(&cb, REG_RDX, 0);
    size_t cpy_loop = cb.len;
    emit_alu_rr(&cb, 1, 0x39, REG_RDX, REG_RAX);
    size_t cpy_done = emit_jcc_rel32(&cb, CC_AE);
    emit_load_sib(&cb, 1, REG_RCX, REG_R10, REG_RDX, 3, 48);
    emit_store_sib(&cb, 1, REG_RSP, REG_RDX, 3, 0, REG_RCX);
    emit_add_ri(&cb, 1, REG_RDX, 1);
    size_t cpy_back = emit_jmp_rel32(&cb);
    cb_patch_rel32(&cb, cpy_back, cpy_loop);
    cb_patch_rel32(&cb, cpy_done, cb.len);
    cb_patch_rel32(&cb, no_ovf, cb.len);

    /* Load up to 6 register args from [r10 + i*8] */
    static const int aregs[6] = { REG_RDI, REG_RSI, REG_RDX, REG_RCX, REG_R8, REG_R9 };
    size_t arg_done[6];
    for (int i = 0; i < 6; i++) {
        emit_cmp_ri(&cb, 1, REG_RBX, i + 1);
        arg_done[i] = emit_jcc_rel32(&cb, CC_B);
        emit_load(&cb, 1, aregs[i], REG_R10, i * 8);
    }
    for (int i = 0; i < 6; i++) cb_patch_rel32(&cb, arg_done[i], cb.len);

    emit_call_reg(&cb, REG_R11);

    /* Restore rsp in case overflow args were pushed */
    emit_load(&cb, 1, REG_RSP, REG_R12, (int32_t)offsetof(NwVM, entry_rsp));
    emit_load(&cb, 1, REG_RCX, REG_RBP, res_off);
    emit_test_rr(&cb, 1, REG_RCX, REG_RCX);
    size_t skip = emit_jcc_rel32(&cb, CC_E);
    emit_store(&cb, 1, REG_RCX, 0, REG_RAX);
    cb_patch_rel32(&cb, skip, cb.len);
    emit_mov_r_imm32(&cb, REG_RAX, 1);
    size_t done = emit_jmp_rel32(&cb);

    /* Trap unwind landing point */
    cb_patch_rel32(&cb, rip_patch, cb.len);
    emit_mov_r_imm32(&cb, REG_RAX, 0);

    cb_patch_rel32(&cb, done, cb.len);
#if NW_OS_WINDOWS
    for (int x = 6; x <= 15; x++) {
        if (x >= 8) cb_u8(&cb, 0x44);
        cb_u8(&cb, 0x0F); cb_u8(&cb, 0x10);
        cb_u8(&cb, (uint8_t)(0x84 | ((x & 7) << 3)));
        cb_u8(&cb, 0x24);
        cb_u32(&cb, (uint32_t)((x - 6) * 16));
    }
#endif
    emit_add_ri(&cb, 1, REG_RSP, frame_sub);
#if NW_OS_WINDOWS
    emit_pop(&cb, REG_RSI);
    emit_pop(&cb, REG_RDI);
#endif
    emit_pop(&cb, REG_R15);
    emit_pop(&cb, REG_R14);
    emit_pop(&cb, REG_R13);
    emit_pop(&cb, REG_R12);
    emit_pop(&cb, REG_RBX);
    emit_pop(&cb, REG_RBP);
    emit_ret(&cb);
    return copy_stub(vm, &cb);
}

/* Emit a host import thunk packing Wasm scalar args into a stack uint64_t[16] array */
static uint32_t emit_host_thunk(NwVM *vm, int is_custom, NwBuiltinHostFn builtin_fn, uint32_t custom_idx, uint32_t nargs) {
    if (nargs > 16) return 0;
    CodeBuf cb = {0};
    emit_push(&cb, REG_RBP);
    emit_mov_rr(&cb, 1, REG_RBP, REG_RSP);
    emit_sub_ri(&cb, 1, REG_RSP, 128); /* 16 * 8 bytes, 16-aligned */

    static const int aregs[6] = { REG_RDI, REG_RSI, REG_RDX, REG_RCX, REG_R8, REG_R9 };
    for (uint32_t i = 0; i < nargs && i < 6; i++) {
        emit_store(&cb, 1, REG_RSP, (int32_t)(i * 8u), aregs[i]);
    }
    for (uint32_t i = 6; i < nargs; i++) {
        emit_load(&cb, 1, REG_RAX, REG_RBP, (int32_t)(16u + (i - 6u) * 8u));
        emit_store(&cb, 1, REG_RSP, (int32_t)(i * 8u), REG_RAX);
    }

    if (!is_custom) {
        emit_mov_rr(&cb, 1, REG_RDI, REG_R12);
        emit_mov_rr(&cb, 1, REG_RSI, REG_RSP);
        emit_call_c(&cb, (void *)builtin_fn, 2);
    } else {
        emit_mov_rr(&cb, 1, REG_RDI, REG_R12);
        emit_mov_r_imm32(&cb, REG_RSI, custom_idx);
        emit_mov_rr(&cb, 1, REG_RDX, REG_RSP);
        emit_call_c(&cb, (void *)nw_host_invoke_custom, 3);
    }

    emit_mov_rr(&cb, 1, REG_RSP, REG_RBP);
    emit_pop(&cb, REG_RBP);
    emit_ret(&cb);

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
    a->stubs[NW_STUB_ARRAY_ALLOC]   = emit_c_stub(vm, (void *)nw_gc_alloc_array, 4);
    a->stubs[NW_STUB_ARRAY_DATA]    = emit_c_stub(vm, (void *)nw_gc_alloc_array_data, 7);
    a->stubs[NW_STUB_ARRAY_COPY]    = emit_c_stub(vm, (void *)nw_hlp_array_copy, 7);
    a->stubs[NW_STUB_ARRAY_FILL]    = emit_c_stub(vm, (void *)nw_hlp_array_fill, 6);
    a->stubs[NW_STUB_PUSH_EXN]      = emit_c_stub(vm, (void *)nw_hlp_push_exn_frame, 6);
    a->stubs[NW_STUB_THROW]         = emit_c_stub(vm, (void *)nw_vm_throw, 4);
    a->stubs[NW_STUB_THROW_REF]     = emit_c_stub(vm, (void *)nw_vm_throw_ref, 2);
    a->stubs[NW_STUB_TABLE_LOOKUP]  = emit_c_stub(vm, (void *)nw_hlp_table_lookup, 3);
    a->stubs[NW_STUB_CALL_REF_LKP]  = emit_c_stub(vm, (void *)nw_hlp_call_ref_lookup, 3);
    a->stubs[NW_STUB_CHECK_OBJ]     = emit_check_obj_type_stub(vm);
    a->stubs[NW_STUB_ARRAY_LEN]     = emit_c_stub(vm, (void *)nw_hlp_array_len, 2);
    a->stubs[NW_STUB_TABLE_SET]     = emit_c_stub(vm, (void *)nw_hlp_table_set, 3);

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
 * Single-Pass Validating Lazy x86-64 Baseline Compiler
 * ============================================================================ */

enum {
    VLOC_IMM   = 0,
    VLOC_LOCAL = 1,
    VLOC_FRAME = 2,
    VLOC_GC    = 3,
    VLOC_RAX   = 4,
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
    CodeBuf            cb;

    LocalMap          *locals;
    uint32_t           local_count, n_scalar_locals, n_ref_locals, n_ref_params;

    VSlot             *vs;
    uint32_t           sp, vs_cap, max_sp;
    int32_t            rax_idx;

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

static void add_stub_reloc(Jit *j, size_t disp_off, NwStubId id) {
    if (j->reloc_count >= j->reloc_cap) {
        uint32_t nc = j->reloc_cap ? j->reloc_cap * 2 : 32;
        StubReloc *nr = (StubReloc *)realloc(j->relocs, nc * sizeof(StubReloc));
        if (!nr) { j->err = 1; return; }
        j->relocs = nr; j->reloc_cap = nc;
    }
    j->relocs[j->reloc_count++] = (StubReloc){ disp_off, id };
}

static void emit_call_stub(Jit *j, NwStubId id) { add_stub_reloc(j, emit_call_rel32(&j->cb), id); }
static void emit_jmp_stub(Jit *j, NwStubId id)  { add_stub_reloc(j, emit_jmp_rel32(&j->cb), id); }
static void emit_jcc_stub(Jit *j, int cc, NwStubId id) { add_stub_reloc(j, emit_jcc_rel32(&j->cb, cc), id); }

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

static void flush_rax(Jit *j) {
    if (j->rax_idx < 0) return;
    uint32_t idx = (uint32_t)j->rax_idx;
    j->rax_idx = -1;
    if (idx >= j->sp) return;
    VSlot *v = &j->vs[idx];
    if (v->loc != VLOC_RAX) return;
    if (v->kind == NW_VAL_REF) {
        uint16_t gs = alloc_gc_slot(j);
        emit_store(&j->cb, 0, REG_R14, (int32_t)(gs * 4u), REG_RAX);
        v->loc = VLOC_GC; v->slot = gs;
    } else {
        int w = (v->kind == NW_VAL_I64 || v->kind == NW_VAL_F64) ? 1 : 0;
        emit_store(&j->cb, w, REG_RBP, temp_scalar_off(j, idx), REG_RAX);
        v->loc = VLOC_FRAME; v->slot = (uint16_t)idx;
    }
}

static void emit_sync_gc_sp(Jit *j) {
    flush_rax(j);
    for (uint32_t i = j->n_ref_locals; i < j->g_slots; i++) {
        if (i < j->g_live_cap && !j->g_live[i]) emit_store_imm32(&j->cb, 0, REG_R14, (int32_t)(i * 4u), 0);
    }
    if (j->g_slots > 0) emit_lea_disp(&j->cb, REG_R13, REG_R14, (int32_t)(j->g_slots * 4u));
    else emit_mov_rr(&j->cb, 1, REG_R13, REG_R14);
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
    if (j->rax_idx == (int32_t)idx) j->rax_idx = -1;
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

static void load_vslot(Jit *j, const VSlot *v, int reg) {
    int w = (v->kind == NW_VAL_I64 || v->kind == NW_VAL_F64) ? 1 : 0;
    if (v->loc == VLOC_RAX) {
        if (reg != REG_RAX) emit_mov_rr(&j->cb, w, reg, REG_RAX);
    } else if (v->loc == VLOC_IMM) {
        if (w) emit_mov_r_imm64(&j->cb, reg, v->imm);
        else emit_mov_r_imm32(&j->cb, reg, (uint32_t)v->imm);
    } else if (v->loc == VLOC_LOCAL) {
        LocalMap lm = j->locals[v->slot];
        if (lm.kind == NW_VAL_REF) emit_load(&j->cb, 0, reg, REG_R14, (int32_t)(lm.slot * 4u));
        else emit_load(&j->cb, w, reg, REG_RBP, scalar_off(lm.slot));
    } else if (v->loc == VLOC_FRAME) {
        emit_load(&j->cb, w, reg, REG_RBP, temp_scalar_off(j, v->slot));
    } else {
        emit_load(&j->cb, 0, reg, REG_R14, (int32_t)(v->slot * 4u));
    }
}

static void load_pair(Jit *j, const VSlot *a, int ra, const VSlot *b, int rb) {
    if (b->loc == VLOC_RAX && ra == REG_RAX) {
        load_vslot(j, b, rb);
        load_vslot(j, a, ra);
    } else {
        load_vslot(j, a, ra);
        load_vslot(j, b, rb);
    }
}

static void push_reg(Jit *j, uint8_t kind, int reg) {
    flush_rax(j);
    if (reg != REG_RAX) {
        int w = (kind == NW_VAL_I64 || kind == NW_VAL_F64) ? 1 : 0;
        emit_mov_rr(&j->cb, w, REG_RAX, reg);
    }
    j->rax_idx = (int32_t)j->sp;
    push_vs(j, (VSlot){ kind, VLOC_RAX, 0, 0 });
}

static void materialize_at(Jit *j, uint32_t idx) {
    VSlot *v = &j->vs[idx];
    if (v->loc == VLOC_FRAME || v->loc == VLOC_GC) return;
    if (v->loc == VLOC_RAX) { flush_rax(j); return; }
    flush_rax(j);
    load_vslot(j, v, REG_RAX);
    if (v->kind == NW_VAL_REF) {
        uint16_t gs = alloc_gc_slot(j);
        emit_store(&j->cb, 0, REG_R14, (int32_t)(gs * 4u), REG_RAX);
        v->loc = VLOC_GC; v->slot = gs;
    } else {
        int w = (v->kind == NW_VAL_I64 || v->kind == NW_VAL_F64) ? 1 : 0;
        emit_store(&j->cb, w, REG_RBP, temp_scalar_off(j, idx), REG_RAX);
        v->loc = VLOC_FRAME; v->slot = (uint16_t)idx;
    }
}

static void flush_local_refs(Jit *j, uint32_t li) {
    for (uint32_t i = 0; i < j->sp; i++) {
        if (j->vs[i].loc == VLOC_LOCAL && j->vs[i].slot == li) materialize_at(j, i);
    }
}

static void flush_all_locals(Jit *j) {
    flush_rax(j);
    for (uint32_t i = 0; i < j->sp; i++) {
        if (j->vs[i].loc == VLOC_LOCAL) materialize_at(j, i);
    }
}

static void emit_check_null(Jit *j, int reg) {
    emit_test_rr(&j->cb, 0, reg, reg);
    emit_jcc_stub(j, CC_E, NW_STUB_TRAP_NULL_REF);
}

static void emit_check_obj_type(Jit *j, int reg, uint32_t ctid) {
    emit_mov_rr(&j->cb, 0, reg, reg);
    emit_test_rr(&j->cb, 0, reg, reg);
    emit_jcc_stub(j, CC_E, NW_STUB_TRAP_NULL_REF);
    emit_test_ri(&j->cb, 0, reg, 7);
    emit_jcc_stub(j, CC_NE, NW_STUB_TRAP_BAD_CAST);
    emit_load_sib(&j->cb, 0, REG_R11, REG_R15, reg, 0, 0);
    emit_cmp_ri(&j->cb, 0, REG_R11, (int32_t)ctid);
    size_t ok = emit_jcc_rel32(&j->cb, CC_E);
    if (reg != REG_RAX) {
        emit_push(&j->cb, REG_RAX);
        emit_mov_rr(&j->cb, 0, REG_RAX, reg);
    }
    emit_mov_r_imm32(&j->cb, REG_R11, ctid);
    emit_call_stub(j, NW_STUB_CHECK_OBJ);
    if (reg != REG_RAX) emit_pop(&j->cb, REG_RAX);
    cb_patch_rel32(&j->cb, ok, j->cb.len);
}

static void emit_interrupt_check(Jit *j) {
    emit_rex(&j->cb, 0, 0, 0, REG_R12);
    cb_u8(&j->cb, 0xFF);
    emit_modrm_disp(&j->cb, 1, REG_R12, (int32_t)offsetof(NwVM, interrupt_ctr));
    cb_u8(&j->cb, 0x7F); cb_u8(&j->cb, 5);
    emit_call_stub(j, NW_STUB_INTERRUPT);
}

static void add_br_patch(CtrlBlock *b, size_t disp_off) {
    if (b->br_count >= b->br_cap) {
        uint32_t nc = b->br_cap ? b->br_cap * 2 : 8;
        size_t *np = (size_t *)realloc(b->br_patches, nc * sizeof(size_t));
        if (!np) return;
        b->br_patches = np; b->br_cap = nc;
    }
    b->br_patches[b->br_count++] = disp_off;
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
    if (tgt->kind == CTRL_FUNC) { load_vslot(j, val, REG_RAX); return; }
    if (tgt->res_kind == NW_VAL_REF) {
        if (val->loc == VLOC_GC && val->slot == tgt->entry_g_slots) return;
        load_vslot(j, val, REG_RAX);
        emit_store(&j->cb, 0, REG_R14, (int32_t)(tgt->entry_g_slots * 4u), REG_RAX);
        if (tgt->entry_g_slots + 1u > j->max_g_slots) j->max_g_slots = tgt->entry_g_slots + 1u;
    } else {
        if (val->loc == VLOC_FRAME && val->slot == tgt->entry_sp) return;
        load_vslot(j, val, REG_RAX);
        int w = (tgt->res_kind == NW_VAL_I64 || tgt->res_kind == NW_VAL_F64) ? 1 : 0;
        emit_store(&j->cb, w, REG_RBP, temp_scalar_off(j, tgt->entry_sp), REG_RAX);
        if (tgt->entry_sp + 1u > j->max_sp) j->max_sp = tgt->entry_sp + 1u;
    }
}

static void emit_exn_unwind_to(Jit *j, uint32_t target_exn_depth) {
    if (j->exn_depth > target_exn_depth) {
        emit_rex(&j->cb, 0, 0, 0, REG_R12);
        cb_u8(&j->cb, 0x83);
        emit_modrm_disp(&j->cb, 5, REG_R12, (int32_t)offsetof(NwVM, exn_sp));
        cb_u8(&j->cb, (uint8_t)(j->exn_depth - target_exn_depth));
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
        size_t p = emit_jmp_rel32(&j->cb);
        cb_patch_rel32(&j->cb, p, tgt->loop_off);
    } else {
        add_br_patch(tgt, emit_jmp_rel32(&j->cb));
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

    flush_rax(j);
    if (call_mode == 1) {
        VSlot fr = pop_ref(j);
        if (j->err) return;
        load_vslot(j, &fr, REG_RSI);
        emit_mov_rr(&j->cb, 1, REG_RDI, REG_R12);
        emit_mov_r_imm32(&j->cb, REG_RDX, canon_tid);
        emit_call_stub(j, NW_STUB_CALL_REF_LKP);
        emit_mov_rr(&j->cb, 0, REG_R10, REG_RAX);
    } else if (call_mode == 2) {
        VSlot tidx = pop_scalar(j);
        if (j->err) return;
        load_vslot(j, &tidx, REG_RSI);
        emit_mov_rr(&j->cb, 1, REG_RDI, REG_R12);
        emit_mov_r_imm32(&j->cb, REG_RDX, canon_tid);
        emit_call_stub(j, NW_STUB_TABLE_LOOKUP);
        emit_mov_rr(&j->cb, 0, REG_R10, REG_RAX);
    } else {
        emit_mov_r_imm32(&j->cb, REG_R10, (uint32_t)direct_func_id);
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
        if (i < j->g_live_cap && !j->g_live[i]) emit_store_imm32(&j->cb, 0, REG_R14, (int32_t)(i * 4u), 0);
    }
    if (n_ref_args > 0) {
        uint32_t ri = 0;
        for (uint32_t i = 0; i < n_params; i++) {
            if (pkinds[i] != NW_VAL_REF) continue;
            load_vslot(j, &j->vs[arg_base + i], REG_RAX);
            emit_store(&j->cb, 0, REG_R14, (int32_t)((call_gc_base + ri) * 4u), REG_RAX);
            ri++;
        }
    }
    if (call_gc_base + n_ref_args > 0) {
        emit_lea_disp(&j->cb, REG_R13, REG_R14, (int32_t)((call_gc_base + n_ref_args) * 4u));
    } else {
        emit_mov_rr(&j->cb, 1, REG_R13, REG_R14);
    }

    uint32_t overflow = n_scalar_args > 6 ? (n_scalar_args - 6) : 0;
    uint32_t stack_bytes = ((overflow + 1u) & ~1u) * 8u;
    if (stack_bytes > 0) {
        emit_sub_ri(&j->cb, 1, REG_RSP, (int32_t)stack_bytes);
        uint32_t si = 0;
        for (uint32_t i = 0; i < n_params; i++) {
            if (pkinds[i] == NW_VAL_REF) continue;
            if (si >= 6) {
                load_vslot(j, &j->vs[arg_base + i], REG_RAX);
                emit_store(&j->cb, 1, REG_RSP, (int32_t)((si - 6u) * 8u), REG_RAX);
            }
            si++;
        }
    }
    static const int aregs[6] = { REG_RDI, REG_RSI, REG_RDX, REG_RCX, REG_R8, REG_R9 };
    uint32_t si = 0;
    for (uint32_t i = 0; i < n_params && si < 6; i++) {
        if (pkinds[i] == NW_VAL_REF) continue;
        load_vslot(j, &j->vs[arg_base + i], aregs[si++]);
    }

    emit_call_stub(j, NW_STUB_CALL_DISPATCH);

    if (stack_bytes > 0) emit_add_ri(&j->cb, 1, REG_RSP, (int32_t)stack_bytes);
    while (j->sp > arg_base) (void)pop_vs(j);
    if (ret_kind != NW_VAL_VOID) push_reg(j, ret_kind, REG_RAX);
}

static void emit_mem_op(Jit *j, uint8_t op) {
    (void)j_uleb32(j);
    uint32_t mem_off = j_uleb32(j);
    int is_store = (op >= 0x36);

    VSlot val_s = {0};
    if (is_store) val_s = pop_scalar(j);
    VSlot addr_s = pop_scalar(j);
    if (j->err) return;
    flush_rax(j);

    uint32_t width = 4;
    if (op == 0x2C || op == 0x2D || op == 0x30 || op == 0x31 || op == 0x3A || op == 0x3C) width = 1;
    else if (op == 0x2E || op == 0x2F || op == 0x32 || op == 0x33 || op == 0x3B || op == 0x3D) width = 2;
    else if (op == 0x29 || op == 0x2B || op == 0x37 || op == 0x39) width = 8;

    if (is_store) load_pair(j, &addr_s, REG_RAX, &val_s, REG_RCX);
    else load_vslot(j, &addr_s, REG_RAX);
    emit_mov_rr(&j->cb, 0, REG_RAX, REG_RAX); /* zero-extend 32-bit addr -> 64-bit */

    if (mem_off > 0) {
        emit_mov_r_imm64(&j->cb, REG_RDX, (uint64_t)mem_off);
        emit_alu_rr(&j->cb, 1, 0x01, REG_RAX, REG_RDX);
    }
    emit_lea_disp(&j->cb, REG_RDX, REG_RAX, (int32_t)width);
    emit_load(&j->cb, 1, REG_RSI, REG_R12, (int32_t)offsetof(NwVM, mem_size));
    emit_alu_rr(&j->cb, 1, 0x39, REG_RDX, REG_RSI);
    emit_jcc_stub(j, CC_A, NW_STUB_TRAP_OOB_MEM);

    emit_load(&j->cb, 1, REG_RSI, REG_R12, (int32_t)offsetof(NwVM, mem_base));
    if (!is_store) {
        uint8_t rk = NW_VAL_I32;
        switch (op) {
            case 0x28: emit_load_sib(&j->cb, 0, REG_RAX, REG_RSI, REG_RAX, 0, 0); rk = NW_VAL_I32; break;
            case 0x29: emit_load_sib(&j->cb, 1, REG_RAX, REG_RSI, REG_RAX, 0, 0); rk = NW_VAL_I64; break;
            case 0x2A: emit_load_sib(&j->cb, 0, REG_RAX, REG_RSI, REG_RAX, 0, 0); rk = NW_VAL_F32; break;
            case 0x2B: emit_load_sib(&j->cb, 1, REG_RAX, REG_RSI, REG_RAX, 0, 0); rk = NW_VAL_F64; break;
            case 0x2C: emit_load_s8_sib(&j->cb, 0, REG_RAX, REG_RSI, REG_RAX, 0, 0); rk = NW_VAL_I32; break;
            case 0x2D: emit_load_u8_sib(&j->cb, REG_RAX, REG_RSI, REG_RAX, 0, 0); rk = NW_VAL_I32; break;
            case 0x2E: emit_load_s16_sib(&j->cb, 0, REG_RAX, REG_RSI, REG_RAX, 0, 0); rk = NW_VAL_I32; break;
            case 0x2F: emit_load_u16_sib(&j->cb, REG_RAX, REG_RSI, REG_RAX, 0, 0); rk = NW_VAL_I32; break;
            case 0x30: emit_load_s8_sib(&j->cb, 1, REG_RAX, REG_RSI, REG_RAX, 0, 0); rk = NW_VAL_I64; break;
            case 0x31: emit_load_u8_sib(&j->cb, REG_RAX, REG_RSI, REG_RAX, 0, 0); rk = NW_VAL_I64; break;
            case 0x32: emit_load_s16_sib(&j->cb, 1, REG_RAX, REG_RSI, REG_RAX, 0, 0); rk = NW_VAL_I64; break;
            case 0x33: emit_load_u16_sib(&j->cb, REG_RAX, REG_RSI, REG_RAX, 0, 0); rk = NW_VAL_I64; break;
            case 0x34: emit_load_s32_sib(&j->cb, REG_RAX, REG_RSI, REG_RAX, 0, 0); rk = NW_VAL_I64; break;
            case 0x35: emit_load_sib(&j->cb, 0, REG_RAX, REG_RSI, REG_RAX, 0, 0); rk = NW_VAL_I64; break;
        }
        push_reg(j, rk, REG_RAX);
    } else {
        if (width == 1) emit_store_8_sib(&j->cb, REG_RSI, REG_RAX, 0, 0, REG_RCX);
        else if (width == 2) emit_store_16_sib(&j->cb, REG_RSI, REG_RAX, 0, 0, REG_RCX);
        else if (width == 4) emit_store_sib(&j->cb, 0, REG_RSI, REG_RAX, 0, 0, REG_RCX);
        else emit_store_sib(&j->cb, 1, REG_RSI, REG_RAX, 0, 0, REG_RCX);
    }
}

static void emit_div_rem(Jit *j, int w, int is_signed, int is_rem) {
    VSlot rhs = pop_scalar(j), lhs = pop_scalar(j);
    if (j->err) return;
    flush_rax(j);
    load_pair(j, &lhs, REG_RAX, &rhs, REG_RCX);

    emit_test_rr(&j->cb, w, REG_RCX, REG_RCX);
    emit_jcc_stub(j, CC_E, NW_STUB_TRAP_DIV_ZERO);

    if (is_signed) {
        emit_cmp_ri(&j->cb, w, REG_RCX, -1);
        size_t not_m1 = emit_jcc_rel32(&j->cb, CC_NE);
        if (w) emit_mov_r_imm64(&j->cb, REG_RDX, 0x8000000000000000ULL);
        else emit_mov_r_imm32(&j->cb, REG_RDX, 0x80000000u);
        emit_alu_rr(&j->cb, w, 0x39, REG_RAX, REG_RDX);
        if (is_rem) {
            size_t not_min = emit_jcc_rel32(&j->cb, CC_NE);
            emit_mov_r_imm32(&j->cb, REG_RAX, 0);
            size_t done = emit_jmp_rel32(&j->cb);
            cb_patch_rel32(&j->cb, not_m1, j->cb.len);
            cb_patch_rel32(&j->cb, not_min, j->cb.len);
            if (w) cb_u8(&j->cb, 0x48);
            cb_u8(&j->cb, 0x99);
            emit_rex(&j->cb, w, 0, 0, REG_RCX); cb_u8(&j->cb, 0xF7); emit_modrm_reg(&j->cb, 7, REG_RCX);
            emit_mov_rr(&j->cb, w, REG_RAX, REG_RDX);
            cb_patch_rel32(&j->cb, done, j->cb.len);
        } else {
            emit_jcc_stub(j, CC_E, NW_STUB_TRAP_INT_OVF);
            cb_patch_rel32(&j->cb, not_m1, j->cb.len);
            if (w) cb_u8(&j->cb, 0x48);
            cb_u8(&j->cb, 0x99);
            emit_rex(&j->cb, w, 0, 0, REG_RCX); cb_u8(&j->cb, 0xF7); emit_modrm_reg(&j->cb, 7, REG_RCX);
        }
    } else {
        emit_mov_r_imm32(&j->cb, REG_RDX, 0);
        emit_rex(&j->cb, w, 0, 0, REG_RCX); cb_u8(&j->cb, 0xF7); emit_modrm_reg(&j->cb, 6, REG_RCX);
        if (is_rem) emit_mov_rr(&j->cb, w, REG_RAX, REG_RDX);
    }
    push_reg(j, w ? NW_VAL_I64 : NW_VAL_I32, REG_RAX);
}

static void emit_fp_cmp(Jit *j, int is_f64, int cc_kind) {
    VSlot rhs = pop_scalar(j), lhs = pop_scalar(j);
    if (j->err) return;
    flush_rax(j);
    load_pair(j, &lhs, REG_RAX, &rhs, REG_RCX);
    emit_movd_xmm_r(&j->cb, is_f64, 0, REG_RAX);
    emit_movd_xmm_r(&j->cb, is_f64, 1, REG_RCX);
    int a = (cc_kind == 2 || cc_kind == 4) ? 1 : 0, b = a ^ 1;
    if (is_f64) emit_ucomisd(&j->cb, a, b); else emit_ucomiss(&j->cb, a, b);
    if (cc_kind == 0) {
        emit_setcc(&j->cb, CC_E, REG_RAX);
        emit_setcc(&j->cb, CC_NP, REG_RCX);
        emit_alu_rr(&j->cb, 0, 0x21, REG_RAX, REG_RCX);
    } else if (cc_kind == 1) {
        emit_setcc(&j->cb, CC_NE, REG_RAX);
        emit_setcc(&j->cb, CC_P, REG_RCX);
        emit_alu_rr(&j->cb, 0, 0x09, REG_RAX, REG_RCX);
    } else {
        emit_setcc(&j->cb, (cc_kind == 2 || cc_kind == 3) ? CC_A : CC_AE, REG_RAX);
    }
    push_reg(j, NW_VAL_I32, REG_RAX);
}

static void emit_unary_helper(Jit *j, uint8_t rk, void *fn, int pass_vm) {
    VSlot a = pop_scalar(j);
    if (j->err) return;
    flush_rax(j);
    if (pass_vm) {
        load_vslot(j, &a, REG_RSI);
        emit_mov_rr(&j->cb, 1, REG_RDI, REG_R12);
        emit_call_c(&j->cb, fn, 2);
    } else {
        load_vslot(j, &a, REG_RDI);
        emit_call_c(&j->cb, fn, 1);
    }
    push_reg(j, rk, REG_RAX);
}

static void emit_binary_helper(Jit *j, uint8_t rk, void *fn) {
    VSlot b = pop_scalar(j), a = pop_scalar(j);
    if (j->err) return;
    flush_rax(j);
    load_pair(j, &a, REG_RDI, &b, REG_RSI);
    emit_call_c(&j->cb, fn, 2);
    push_reg(j, rk, REG_RAX);
}

static void emit_numeric_op(Jit *j, uint8_t op) {
    if (op == 0x45 || op == 0x50) {
        int w = (op == 0x50);
        VSlot a = pop_scalar(j); flush_rax(j);
        load_vslot(j, &a, REG_RAX);
        emit_test_rr(&j->cb, w, REG_RAX, REG_RAX);
        emit_setcc(&j->cb, CC_E, REG_RAX);
        push_reg(j, NW_VAL_I32, REG_RAX);
        return;
    }
    if ((op >= 0x46 && op <= 0x4F) || (op >= 0x51 && op <= 0x5A)) {
        int w = (op >= 0x51);
        static const int ccs[10] = { CC_E, CC_NE, CC_L, CC_B, CC_G, CC_A, CC_LE, CC_BE, CC_GE, CC_AE };
        VSlot rhs = pop_scalar(j), lhs = pop_scalar(j); flush_rax(j);
        if (!w && rhs.loc == VLOC_IMM) {
            load_vslot(j, &lhs, REG_RAX);
            emit_cmp_ri(&j->cb, 0, REG_RAX, (int32_t)rhs.imm);
        } else {
            load_pair(j, &lhs, REG_RAX, &rhs, REG_RCX);
            emit_alu_rr(&j->cb, w, 0x39, REG_RAX, REG_RCX);
        }
        emit_setcc(&j->cb, ccs[w ? (op - 0x51) : (op - 0x46)], REG_RAX);
        push_reg(j, NW_VAL_I32, REG_RAX);
        return;
    }
    if (op >= 0x5B && op <= 0x60) { emit_fp_cmp(j, 0, op - 0x5B); return; }
    if (op >= 0x61 && op <= 0x66) { emit_fp_cmp(j, 1, op - 0x61); return; }

    if (op == 0x67) { emit_unary_helper(j, NW_VAL_I32, (void *)nw_hlp_i32_clz, 0); return; }
    if (op == 0x68) { emit_unary_helper(j, NW_VAL_I32, (void *)nw_hlp_i32_ctz, 0); return; }
    if (op == 0x69) { emit_unary_helper(j, NW_VAL_I32, (void *)nw_hlp_i32_popcnt, 0); return; }
    if (op == 0x79) { emit_unary_helper(j, NW_VAL_I64, (void *)nw_hlp_i64_clz, 0); return; }
    if (op == 0x7A) { emit_unary_helper(j, NW_VAL_I64, (void *)nw_hlp_i64_ctz, 0); return; }
    if (op == 0x7B) { emit_unary_helper(j, NW_VAL_I64, (void *)nw_hlp_i64_popcnt, 0); return; }

    if ((op >= 0x6A && op <= 0x78) || (op >= 0x7C && op <= 0x8A)) {
        int w = (op >= 0x7C);
        uint8_t base = w ? (uint8_t)(op - 0x7C) : (uint8_t)(op - 0x6A);
        uint8_t rk = w ? NW_VAL_I64 : NW_VAL_I32;
        if (base == 3) { emit_div_rem(j, w, 1, 0); return; }
        if (base == 4) { emit_div_rem(j, w, 0, 0); return; }
        if (base == 5) { emit_div_rem(j, w, 1, 1); return; }
        if (base == 6) { emit_div_rem(j, w, 0, 1); return; }

        VSlot rhs = pop_scalar(j), lhs = pop_scalar(j);
        if (lhs.loc == VLOC_IMM && rhs.loc == VLOC_IMM && base <= 9) {
            uint64_t a = lhs.imm, b = rhs.imm, r = 0;
            if (base == 0) r = a + b; else if (base == 1) r = a - b; else if (base == 2) r = a * b;
            else if (base == 7) r = a & b; else if (base == 8) r = a | b; else r = a ^ b;
            push_vs(j, (VSlot){ rk, VLOC_IMM, 0, w ? r : (uint32_t)r });
            return;
        }
        flush_rax(j);
        if (base >= 10) {
            static const int sext[5] = { 4, 7, 5, 0, 1 };
            if (rhs.loc == VLOC_IMM) {
                load_vslot(j, &lhs, REG_RAX);
                uint8_t amt = (uint8_t)(rhs.imm & (w ? 63u : 31u));
                if (amt) emit_shift_imm(&j->cb, w, sext[base - 10], REG_RAX, amt);
            } else {
                load_pair(j, &lhs, REG_RAX, &rhs, REG_RCX);
                emit_shift_cl(&j->cb, w, sext[base - 10], REG_RAX);
            }
        } else if (base == 2) {
            load_pair(j, &lhs, REG_RAX, &rhs, REG_RCX);
            emit_imul_rr(&j->cb, w, REG_RAX, REG_RCX);
        } else {
            static const uint8_t alu_op[10] = { 0x01, 0x29, 0, 0, 0, 0, 0, 0x21, 0x09, 0x31 };
            static const int alu_ext[10]    = { 0,    5,    0, 0, 0, 0, 0, 4,    1,    6 };
            if (!w && rhs.loc == VLOC_IMM) {
                load_vslot(j, &lhs, REG_RAX);
                emit_alu_ri(&j->cb, 0, alu_ext[base], REG_RAX, (int32_t)rhs.imm);
            } else {
                load_pair(j, &lhs, REG_RAX, &rhs, REG_RCX);
                emit_alu_rr(&j->cb, w, alu_op[base], REG_RAX, REG_RCX);
            }
        }
        push_reg(j, rk, REG_RAX);
        return;
    }

    if (op >= 0x8B && op <= 0xA6) {
        int is_f64 = (op >= 0x99);
        uint8_t base = is_f64 ? (uint8_t)(op - 0x99) : (uint8_t)(op - 0x8B);
        uint8_t rk = is_f64 ? NW_VAL_F64 : NW_VAL_F32;
        uint8_t pfx = is_f64 ? 0xF2 : 0xF3;
        switch (base) {
            case 0: {
                VSlot a = pop_scalar(j); flush_rax(j); load_vslot(j, &a, REG_RAX);
                if (is_f64) { emit_mov_r_imm64(&j->cb, REG_RCX, 0x7FFFFFFFFFFFFFFFULL); emit_alu_rr(&j->cb, 1, 0x21, REG_RAX, REG_RCX); }
                else emit_and_ri(&j->cb, 0, REG_RAX, 0x7FFFFFFF);
                push_reg(j, rk, REG_RAX); return;
            }
            case 1: {
                VSlot a = pop_scalar(j); flush_rax(j); load_vslot(j, &a, REG_RAX);
                if (is_f64) { emit_mov_r_imm64(&j->cb, REG_RCX, 0x8000000000000000ULL); emit_alu_rr(&j->cb, 1, 0x31, REG_RAX, REG_RCX); }
                else emit_xor_ri(&j->cb, 0, REG_RAX, (int32_t)0x80000000u);
                push_reg(j, rk, REG_RAX); return;
            }
            case 2: emit_unary_helper(j, rk, is_f64 ? (void *)nw_hlp_f64_ceil : (void *)nw_hlp_f32_ceil, 0); return;
            case 3: emit_unary_helper(j, rk, is_f64 ? (void *)nw_hlp_f64_floor : (void *)nw_hlp_f32_floor, 0); return;
            case 4: emit_unary_helper(j, rk, is_f64 ? (void *)nw_hlp_f64_trunc : (void *)nw_hlp_f32_trunc, 0); return;
            case 5: emit_unary_helper(j, rk, is_f64 ? (void *)nw_hlp_f64_nearest : (void *)nw_hlp_f32_nearest, 0); return;
            case 6: {
                VSlot a = pop_scalar(j); flush_rax(j); load_vslot(j, &a, REG_RAX);
                emit_movd_xmm_r(&j->cb, is_f64, 0, REG_RAX); emit_sse_op(&j->cb, pfx, 0x51, 0, 0);
                emit_movd_r_xmm(&j->cb, is_f64, REG_RAX, 0); push_reg(j, rk, REG_RAX); return;
            }
            case 7: case 8: case 9: case 10: {
                static const uint8_t sse[4] = { 0x58, 0x5C, 0x59, 0x5E };
                VSlot b = pop_scalar(j), a = pop_scalar(j); flush_rax(j); load_pair(j, &a, REG_RAX, &b, REG_RCX);
                emit_movd_xmm_r(&j->cb, is_f64, 0, REG_RAX); emit_movd_xmm_r(&j->cb, is_f64, 1, REG_RCX);
                emit_sse_op(&j->cb, pfx, sse[base - 7], 0, 1); emit_movd_r_xmm(&j->cb, is_f64, REG_RAX, 0);
                push_reg(j, rk, REG_RAX); return;
            }
            case 11: emit_binary_helper(j, rk, is_f64 ? (void *)nw_hlp_f64_min : (void *)nw_hlp_f32_min); return;
            case 12: emit_binary_helper(j, rk, is_f64 ? (void *)nw_hlp_f64_max : (void *)nw_hlp_f32_max); return;
            case 13: {
                VSlot b = pop_scalar(j), a = pop_scalar(j); flush_rax(j); load_pair(j, &a, REG_RAX, &b, REG_RCX);
                if (is_f64) {
                    emit_mov_r_imm64(&j->cb, REG_RDX, 0x7FFFFFFFFFFFFFFFULL); emit_alu_rr(&j->cb, 1, 0x21, REG_RAX, REG_RDX);
                    emit_mov_r_imm64(&j->cb, REG_RDX, 0x8000000000000000ULL); emit_alu_rr(&j->cb, 1, 0x21, REG_RCX, REG_RDX);
                    emit_alu_rr(&j->cb, 1, 0x09, REG_RAX, REG_RCX);
                } else {
                    emit_and_ri(&j->cb, 0, REG_RAX, 0x7FFFFFFF); emit_and_ri(&j->cb, 0, REG_RCX, (int32_t)0x80000000u);
                    emit_alu_rr(&j->cb, 0, 0x09, REG_RAX, REG_RCX);
                }
                push_reg(j, rk, REG_RAX); return;
            }
        }
    }

    switch (op) {
        case 0xA7: { VSlot a = pop_scalar(j); flush_rax(j); load_vslot(j, &a, REG_RAX); emit_mov_rr(&j->cb, 0, REG_RAX, REG_RAX); push_reg(j, NW_VAL_I32, REG_RAX); return; }
        case 0xA8: emit_unary_helper(j, NW_VAL_I32, (void *)nw_hlp_i32_trunc_f32_s, 1); return;
        case 0xA9: emit_unary_helper(j, NW_VAL_I32, (void *)nw_hlp_i32_trunc_f32_u, 1); return;
        case 0xAA: emit_unary_helper(j, NW_VAL_I32, (void *)nw_hlp_i32_trunc_f64_s, 1); return;
        case 0xAB: emit_unary_helper(j, NW_VAL_I32, (void *)nw_hlp_i32_trunc_f64_u, 1); return;
        case 0xAC: { VSlot a = pop_scalar(j); flush_rax(j); load_vslot(j, &a, REG_RAX); emit_rex(&j->cb, 1, 0, 0, 0); cb_u8(&j->cb, 0x63); emit_modrm_reg(&j->cb, 0, 0); push_reg(j, NW_VAL_I64, REG_RAX); return; }
        case 0xAD: { VSlot a = pop_scalar(j); flush_rax(j); load_vslot(j, &a, REG_RAX); emit_mov_rr(&j->cb, 0, REG_RAX, REG_RAX); push_reg(j, NW_VAL_I64, REG_RAX); return; }
        case 0xAE: emit_unary_helper(j, NW_VAL_I64, (void *)nw_hlp_i64_trunc_f32_s, 1); return;
        case 0xAF: emit_unary_helper(j, NW_VAL_I64, (void *)nw_hlp_i64_trunc_f32_u, 1); return;
        case 0xB0: emit_unary_helper(j, NW_VAL_I64, (void *)nw_hlp_i64_trunc_f64_s, 1); return;
        case 0xB1: emit_unary_helper(j, NW_VAL_I64, (void *)nw_hlp_i64_trunc_f64_u, 1); return;
        case 0xB2: case 0xB3: case 0xB4: case 0xB7: case 0xB8: case 0xB9: {
            int is_f64 = (op >= 0xB7);
            VSlot a = pop_scalar(j); flush_rax(j); load_vslot(j, &a, REG_RAX);
            int w = (op == 0xB4 || op == 0xB9 || op == 0xB3 || op == 0xB8) ? 1 : 0;
            if (op == 0xB3 || op == 0xB8) emit_mov_rr(&j->cb, 0, REG_RAX, REG_RAX);
            emit_cvtsi2sf(&j->cb, is_f64 ? 0xF2 : 0xF3, w, 0, REG_RAX);
            emit_movd_r_xmm(&j->cb, is_f64, REG_RAX, 0);
            push_reg(j, is_f64 ? NW_VAL_F64 : NW_VAL_F32, REG_RAX); return;
        }
        case 0xB5: emit_unary_helper(j, NW_VAL_F32, (void *)nw_hlp_f32_convert_i64_u, 0); return;
        case 0xBA: emit_unary_helper(j, NW_VAL_F64, (void *)nw_hlp_f64_convert_i64_u, 0); return;
        case 0xB6: { VSlot a = pop_scalar(j); flush_rax(j); load_vslot(j, &a, REG_RAX); emit_movd_xmm_r(&j->cb, 1, 0, REG_RAX); emit_sse_op(&j->cb, 0xF2, 0x5A, 0, 0); emit_movd_r_xmm(&j->cb, 0, REG_RAX, 0); push_reg(j, NW_VAL_F32, REG_RAX); return; }
        case 0xBB: { VSlot a = pop_scalar(j); flush_rax(j); load_vslot(j, &a, REG_RAX); emit_movd_xmm_r(&j->cb, 0, 0, REG_RAX); emit_sse_op(&j->cb, 0xF3, 0x5A, 0, 0); emit_movd_r_xmm(&j->cb, 1, REG_RAX, 0); push_reg(j, NW_VAL_F64, REG_RAX); return; }
        case 0xBC: case 0xBD: case 0xBE: case 0xBF: {
            static const uint8_t rks[4] = { NW_VAL_I32, NW_VAL_I64, NW_VAL_F32, NW_VAL_F64 };
            VSlot a = pop_scalar(j); flush_rax(j); load_vslot(j, &a, REG_RAX); push_reg(j, rks[op - 0xBC], REG_RAX); return;
        }
        case 0xC0: case 0xC1: case 0xC2: case 0xC3: case 0xC4: {
            VSlot a = pop_scalar(j); flush_rax(j); load_vslot(j, &a, REG_RAX);
            if (op == 0xC0) { cb_u8(&j->cb, 0x0F); cb_u8(&j->cb, 0xBE); emit_modrm_reg(&j->cb, 0, 0); push_reg(j, NW_VAL_I32, REG_RAX); }
            else if (op == 0xC1) { cb_u8(&j->cb, 0x0F); cb_u8(&j->cb, 0xBF); emit_modrm_reg(&j->cb, 0, 0); push_reg(j, NW_VAL_I32, REG_RAX); }
            else if (op == 0xC2) { cb_u8(&j->cb, 0x48); cb_u8(&j->cb, 0x0F); cb_u8(&j->cb, 0xBE); emit_modrm_reg(&j->cb, 0, 0); push_reg(j, NW_VAL_I64, REG_RAX); }
            else if (op == 0xC3) { cb_u8(&j->cb, 0x48); cb_u8(&j->cb, 0x0F); cb_u8(&j->cb, 0xBF); emit_modrm_reg(&j->cb, 0, 0); push_reg(j, NW_VAL_I64, REG_RAX); }
            else { cb_u8(&j->cb, 0x48); cb_u8(&j->cb, 0x63); emit_modrm_reg(&j->cb, 0, 0); push_reg(j, NW_VAL_I64, REG_RAX); }
            return;
        }
        default: j->err = 1; return;
    }
}

/* ---------- WasmGC (0xFB) ---------- */

static void emit_store_typed_field(Jit *j, uint8_t k, int base, int idx, int scale, int32_t disp, int src) {
    if (k == NW_VAL_I8) emit_store_8_sib(&j->cb, base, idx, scale, disp, src);
    else if (k == NW_VAL_I16) emit_store_16_sib(&j->cb, base, idx, scale, disp, src);
    else if (k == NW_VAL_I64 || k == NW_VAL_F64) emit_store_sib(&j->cb, 1, base, idx, scale, disp, src);
    else emit_store_sib(&j->cb, 0, base, idx, scale, disp, src);
}

static void emit_load_typed_field(Jit *j, uint8_t k, int sx, int dst, int base, int idx, int scale, int32_t disp, uint8_t *rk) {
    if (k == NW_VAL_I8) {
        if (sx) emit_load_s8_sib(&j->cb, 0, dst, base, idx, scale, disp);
        else emit_load_u8_sib(&j->cb, dst, base, idx, scale, disp);
        *rk = NW_VAL_I32;
    } else if (k == NW_VAL_I16) {
        if (sx) emit_load_s16_sib(&j->cb, 0, dst, base, idx, scale, disp);
        else emit_load_u16_sib(&j->cb, dst, base, idx, scale, disp);
        *rk = NW_VAL_I32;
    } else if (k == NW_VAL_I64 || k == NW_VAL_F64) {
        emit_load_sib(&j->cb, 1, dst, base, idx, scale, disp); *rk = k;
    } else {
        emit_load_sib(&j->cb, 0, dst, base, idx, scale, disp); *rk = k;
    }
}

static void emit_ref_test_code(Jit *j, int32_t raw_ht, int nullable, int reg_ref, int reg_out) {
    int32_t target_ht = j_heap_type(j, raw_ht);
    if (j->err) return;
    if (reg_ref != REG_RSI) emit_mov_rr(&j->cb, 0, REG_RSI, reg_ref);
    emit_mov_r_imm32(&j->cb, REG_RDX, (uint32_t)target_ht);
    emit_mov_r_imm32(&j->cb, REG_RCX, (uint32_t)nullable);
    emit_call_stub(j, NW_STUB_REF_TEST);
    if (reg_out != REG_RAX) emit_mov_rr(&j->cb, 0, reg_out, REG_RAX);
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
            emit_mov_r_imm32(&j->cb, REG_RSI, ct->size_bytes);
            emit_mov_r_imm32(&j->cb, REG_RDX, ctid);
            emit_mov_r_imm32(&j->cb, REG_RCX, sub == 1 ? 1u : 0u);
            emit_call_stub(j, NW_STUB_STRUCT_ALLOC);

            if (sub == 0 && nf > 0) {
                emit_mov_rr(&j->cb, 0, REG_R10, REG_RAX);
                for (uint32_t i = 0; i < nf; i++) {
                    load_vslot(j, &j->vs[base_sp + i], REG_RCX);
                    emit_store_typed_field(j, fs[i].kind, REG_R15, REG_R10, 0, fs[i].offset, REG_RCX);
                }
                emit_mov_rr(&j->cb, 0, REG_RAX, REG_R10);
            }
            while (j->sp > base_sp) (void)pop_vs(j);
            push_reg(j, NW_VAL_REF, REG_RAX);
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
            flush_rax(j);
            load_vslot(j, &obj, REG_RAX);
            emit_check_obj_type(j, REG_RAX, ctid);
            uint8_t rk = NW_VAL_I32;
            emit_load_typed_field(j, fd.kind, sub == 3, REG_RAX, REG_R15, REG_RAX, 0, fd.offset, &rk);
            push_reg(j, rk, REG_RAX);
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
            flush_rax(j);
            load_pair(j, &obj, REG_RAX, &val, REG_RCX);
            emit_check_obj_type(j, REG_RAX, ctid);
            emit_store_typed_field(j, fd.kind, REG_R15, REG_RAX, 0, fd.offset, REG_RCX);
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
            load_vslot(j, &len_s, REG_RDX);
            emit_mov_rr(&j->cb, 1, REG_RDI, REG_R12);
            emit_mov_r_imm32(&j->cb, REG_RSI, ctid);
            emit_mov_rr(&j->cb, 1, REG_RCX, REG_R13);
            emit_call_stub(j, NW_STUB_ARRAY_ALLOC);
            if (sub == 6) {
                VSlot init_s = pop_typed(j, ct->size_bytes == NW_VAL_REF);
                emit_mov_rr(&j->cb, 0, REG_R10, REG_RAX);
                load_vslot(j, &init_s, REG_RCX);
                emit_load_sib(&j->cb, 0, REG_R8, REG_R15, REG_R10, 0, 4);
                emit_mov_rr(&j->cb, 1, REG_RDI, REG_R12);
                emit_mov_rr(&j->cb, 0, REG_RSI, REG_R10);
                emit_mov_r_imm32(&j->cb, REG_RDX, 0);
                emit_mov_r_imm32(&j->cb, REG_R9, ctid);
                emit_push(&j->cb, REG_R10); emit_sub_ri(&j->cb, 1, REG_RSP, 8);
                emit_call_stub(j, NW_STUB_ARRAY_FILL);
                emit_add_ri(&j->cb, 1, REG_RSP, 8); emit_pop(&j->cb, REG_RAX);
            }
            push_reg(j, NW_VAL_REF, REG_RAX);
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
            emit_mov_rr(&j->cb, 1, REG_RDI, REG_R12);
            emit_mov_r_imm32(&j->cb, REG_RSI, ctid);
            emit_mov_r_imm32(&j->cb, REG_RDX, alen);
            emit_mov_rr(&j->cb, 1, REG_RCX, REG_R13);
            emit_call_stub(j, NW_STUB_ARRAY_ALLOC);
            emit_mov_rr(&j->cb, 0, REG_R10, REG_RAX);
            for (uint32_t i = 0; i < alen; i++) {
                load_vslot(j, &j->vs[base_sp + i], REG_RCX);
                emit_store_typed_field(j, (uint8_t)ct->size_bytes, REG_R15, REG_R10, 0,
                                       (int32_t)(NW_OBJ_HDR_BYTES + i * ct->count), REG_RCX);
            }
            while (j->sp > base_sp) (void)pop_vs(j);
            push_reg(j, NW_VAL_REF, REG_R10);
            return;
        }
        case 9: {
            uint32_t ltid = j_uleb32(j), didx = j_uleb32(j);
            uint32_t ctid = j_type_id(j, ltid, NW_TYPE_ARRAY);
            if (j->err || j->vm->types[ctid].size_bytes == NW_VAL_REF) { j->err = 1; return; }
            VSlot len_s = pop_scalar(j), off_s = pop_scalar(j);
            if (j->err) return;
            emit_sync_gc_sp(j);
            load_vslot(j, &off_s, REG_R8); load_vslot(j, &len_s, REG_R9);
            emit_mov_rr(&j->cb, 1, REG_RDI, REG_R12);
            emit_mov_r_imm32(&j->cb, REG_RSI, j->vm->funcs[j->func_id].mod_id);
            emit_mov_r_imm32(&j->cb, REG_RDX, ctid);
            emit_mov_r_imm32(&j->cb, REG_RCX, didx);
            emit_sub_ri(&j->cb, 1, REG_RSP, 16);
            emit_store(&j->cb, 1, REG_RSP, 0, REG_R13);
            emit_call_stub(j, NW_STUB_ARRAY_DATA);
            emit_add_ri(&j->cb, 1, REG_RSP, 16);
            push_reg(j, NW_VAL_REF, REG_RAX);
            return;
        }
        case 11: case 12: case 13: {
            uint32_t ltid = j_uleb32(j);
            uint32_t ctid = j_type_id(j, ltid, NW_TYPE_ARRAY);
            if (j->err) return;
            const NwCanonType *ct = &j->vm->types[ctid];
            VSlot idx_s = pop_scalar(j), arr_s = pop_ref(j);
            if (j->err) return;
            flush_rax(j);
            load_pair(j, &arr_s, REG_RAX, &idx_s, REG_RCX);
            emit_check_obj_type(j, REG_RAX, ctid);
            emit_mov_rr(&j->cb, 0, REG_RCX, REG_RCX);
            emit_load_sib(&j->cb, 0, REG_RDX, REG_R15, REG_RAX, 0, 4);
            emit_alu_rr(&j->cb, 0, 0x39, REG_RCX, REG_RDX);
            emit_jcc_stub(j, CC_AE, NW_STUB_TRAP_OOB_ARR);
            emit_lea_sib(&j->cb, REG_RDX, REG_R15, REG_RAX, 0, NW_OBJ_HDR_BYTES);
            int scale = ct->count == 1 ? 0 : (ct->count == 2 ? 1 : (ct->count == 4 ? 2 : 3));
            uint8_t rk = NW_VAL_I32;
            emit_load_typed_field(j, (uint8_t)ct->size_bytes, sub == 12, REG_RAX, REG_RDX, REG_RCX, scale, 0, &rk);
            push_reg(j, rk, REG_RAX);
            return;
        }
        case 14: {
            uint32_t ltid = j_uleb32(j);
            uint32_t ctid = j_type_id(j, ltid, NW_TYPE_ARRAY);
            if (j->err) return;
            const NwCanonType *ct = &j->vm->types[ctid];
            flush_rax(j);
            VSlot val_s = pop_typed(j, ct->size_bytes == NW_VAL_REF);
            VSlot idx_s = pop_scalar(j), arr_s = pop_ref(j);
            if (j->err) return;
            load_vslot(j, &arr_s, REG_RAX);
            emit_check_obj_type(j, REG_RAX, ctid);
            load_vslot(j, &idx_s, REG_RCX);
            emit_mov_rr(&j->cb, 0, REG_RCX, REG_RCX);
            emit_load_sib(&j->cb, 0, REG_RDX, REG_R15, REG_RAX, 0, 4);
            emit_alu_rr(&j->cb, 0, 0x39, REG_RCX, REG_RDX);
            emit_jcc_stub(j, CC_AE, NW_STUB_TRAP_OOB_ARR);
            emit_lea_sib(&j->cb, REG_RDX, REG_R15, REG_RAX, 0, NW_OBJ_HDR_BYTES);
            load_vslot(j, &val_s, REG_RSI);
            int scale = ct->count == 1 ? 0 : (ct->count == 2 ? 1 : (ct->count == 4 ? 2 : 3));
            emit_store_typed_field(j, (uint8_t)ct->size_bytes, REG_RDX, REG_RCX, scale, 0, REG_RSI);
            return;
        }
        case 15: {
            VSlot arr_s = pop_ref(j);
            if (j->err) return;
            flush_rax(j);
            load_vslot(j, &arr_s, REG_RSI);
            emit_mov_rr(&j->cb, 1, REG_RDI, REG_R12);
            emit_call_stub(j, NW_STUB_ARRAY_LEN);
            push_reg(j, NW_VAL_I32, REG_RAX);
            return;
        }
        case 16: {
            uint32_t ltid = j_uleb32(j);
            uint32_t ctid = j_type_id(j, ltid, NW_TYPE_ARRAY);
            if (j->err) return;
            const NwCanonType *ct = &j->vm->types[ctid];
            flush_rax(j);
            VSlot l = pop_scalar(j), v = pop_typed(j, ct->size_bytes == NW_VAL_REF);
            VSlot idx = pop_scalar(j), arr = pop_ref(j);
            if (j->err) return;
            load_vslot(j, &arr, REG_RSI); load_vslot(j, &idx, REG_RDX); load_vslot(j, &v, REG_RCX); load_vslot(j, &l, REG_R8);
            emit_mov_rr(&j->cb, 1, REG_RDI, REG_R12); emit_mov_r_imm32(&j->cb, REG_R9, ctid);
            emit_call_stub(j, NW_STUB_ARRAY_FILL); return;
        }
        case 17: {
            uint32_t dlt = j_uleb32(j), slt = j_uleb32(j);
            uint32_t dct = j_type_id(j, dlt, NW_TYPE_ARRAY);
            uint32_t sct = j_type_id(j, slt, NW_TYPE_ARRAY);
            if (j->err || j->vm->types[dct].size_bytes != j->vm->types[sct].size_bytes ||
                j->vm->types[dct].count != j->vm->types[sct].count) { j->err = 1; return; }
            flush_rax(j);
            VSlot len = pop_scalar(j), si = pop_scalar(j), sr = pop_ref(j), di = pop_scalar(j), dr = pop_ref(j);
            if (j->err) return;
            load_vslot(j, &dr, REG_RSI); load_vslot(j, &di, REG_RDX); load_vslot(j, &sr, REG_RCX);
            load_vslot(j, &si, REG_R8); load_vslot(j, &len, REG_R9);
            emit_mov_rr(&j->cb, 1, REG_RDI, REG_R12);
            emit_sub_ri(&j->cb, 1, REG_RSP, 16); emit_store_imm32(&j->cb, 0, REG_RSP, 0, dct);
            emit_call_stub(j, NW_STUB_ARRAY_COPY); emit_add_ri(&j->cb, 1, REG_RSP, 16); return;
        }
        case 20: case 21: {
            int32_t ht = j_sleb32(j);
            VSlot r = pop_ref(j);
            if (j->err) return;
            flush_rax(j);
            load_vslot(j, &r, REG_RSI);
            emit_ref_test_code(j, ht, sub == 21, REG_RSI, REG_RAX);
            push_reg(j, NW_VAL_I32, REG_RAX); return;
        }
        case 22: case 23: {
            int32_t ht = j_sleb32(j);
            int32_t target_ht = j_heap_type(j, ht);
            VSlot r = pop_ref(j);
            if (j->err) return;
            flush_rax(j);
            load_vslot(j, &r, REG_RSI);
            emit_mov_r_imm32(&j->cb, REG_RDX, (uint32_t)target_ht);
            emit_mov_r_imm32(&j->cb, REG_RCX, sub == 23 ? 1u : 0u);
            emit_call_stub(j, NW_STUB_REF_CAST);
            push_reg(j, NW_VAL_REF, REG_RAX); return;
        }
        case 24: case 25: {
            if (j->pos >= j->end) { j->err = 1; return; }
            uint8_t flags = j->code[j->pos++];
            uint32_t label = j_uleb32(j); (void)j_sleb32(j); int32_t ht2 = j_sleb32(j);
            if (j->err || flags > 3u) { j->err = 1; return; }
            VSlot r = pop_ref(j);
            if (j->err) return;
            flush_rax(j);
            load_vslot(j, &r, REG_R9);
            emit_push(&j->cb, REG_R9); emit_sub_ri(&j->cb, 1, REG_RSP, 8);
            emit_ref_test_code(j, ht2, (flags & 2u) != 0, REG_R9, REG_RAX);
            emit_add_ri(&j->cb, 1, REG_RSP, 8); emit_pop(&j->cb, REG_R9);
            emit_mov_rr(&j->cb, 0, REG_RCX, REG_RAX);
            push_reg(j, NW_VAL_REF, REG_R9);
            flush_rax(j);
            emit_test_rr(&j->cb, 0, REG_RCX, REG_RCX);
            size_t skip = emit_jcc_rel32(&j->cb, sub == 24 ? CC_E : CC_NE);
            emit_branch_to(j, label, 0);
            cb_patch_rel32(&j->cb, skip, j->cb.len); return;
        }
        case 26: case 27: {
            VSlot top = peek_vs(j);
            if (j->err || top.kind != NW_VAL_REF) { j->err = 1; return; }
            return;
        }
        case 28: {
            VSlot v = pop_scalar(j);
            if (j->err) return;
            flush_rax(j); load_vslot(j, &v, REG_RAX);
            emit_shift_imm(&j->cb, 0, 4, REG_RAX, 1); emit_or_ri(&j->cb, 0, REG_RAX, 1);
            push_reg(j, NW_VAL_REF, REG_RAX); return;
        }
        case 29: case 30: {
            VSlot r = pop_ref(j);
            if (j->err) return;
            flush_rax(j); load_vslot(j, &r, REG_RAX);
            emit_check_null(j, REG_RAX);
            emit_test_ri(&j->cb, 0, REG_RAX, 1);
            emit_jcc_stub(j, CC_E, NW_STUB_TRAP_BAD_CAST);
            emit_shift_imm(&j->cb, 0, sub == 29 ? 7 : 5, REG_RAX, 1);
            push_reg(j, NW_VAL_I32, REG_RAX); return;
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
            flush_rax(j); VSlot l = pop_scalar(j), s = pop_scalar(j), d = pop_scalar(j);
            if (j->err) return;
            load_vslot(j, &d, REG_RCX); load_vslot(j, &s, REG_R8); load_vslot(j, &l, REG_R9);
            emit_mov_rr(&j->cb, 1, REG_RDI, REG_R12);
            emit_mov_r_imm32(&j->cb, REG_RSI, j->vm->funcs[j->func_id].mod_id);
            emit_mov_r_imm32(&j->cb, REG_RDX, didx);
            emit_call_c(&j->cb, (void *)nw_hlp_mem_init, 6); return;
        }
        case 9: {
            uint32_t didx = j_uleb32(j);
            if (j->err) return;
            flush_rax(j);
            emit_mov_rr(&j->cb, 1, REG_RDI, REG_R12);
            emit_mov_r_imm32(&j->cb, REG_RSI, j->vm->funcs[j->func_id].mod_id);
            emit_mov_r_imm32(&j->cb, REG_RDX, didx);
            emit_call_c(&j->cb, (void *)nw_hlp_data_drop, 3); return;
        }
        case 10: {
            if (j->pos + 2 > j->end || j->code[j->pos] != 0 || j->code[j->pos + 1] != 0) { j->err = 1; return; }
            j->pos += 2;
            flush_rax(j); VSlot l = pop_scalar(j), s = pop_scalar(j), d = pop_scalar(j);
            if (j->err) return;
            load_vslot(j, &d, REG_RSI); load_vslot(j, &s, REG_RDX); load_vslot(j, &l, REG_RCX);
            emit_mov_rr(&j->cb, 1, REG_RDI, REG_R12);
            emit_call_c(&j->cb, (void *)nw_hlp_mem_copy, 4); return;
        }
        case 11: {
            if (j->pos >= j->end || j->code[j->pos++] != 0) { j->err = 1; return; }
            flush_rax(j); VSlot l = pop_scalar(j), v = pop_scalar(j), d = pop_scalar(j);
            if (j->err) return;
            load_vslot(j, &d, REG_RSI); load_vslot(j, &v, REG_RDX); load_vslot(j, &l, REG_RCX);
            emit_mov_rr(&j->cb, 1, REG_RDI, REG_R12);
            emit_call_c(&j->cb, (void *)nw_hlp_mem_fill, 4); return;
        }
        case 16: { /* table.size */
            uint32_t tidx = j_uleb32(j);
            if (j->err || tidx != 0) { j->err = 1; return; }
            flush_rax(j);
            emit_load(&j->cb, 0, REG_RAX, REG_R12, (int32_t)offsetof(NwVM, table_size));
            push_reg(j, NW_VAL_I32, REG_RAX); return;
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
            add_br_patch(cur, emit_jmp_rel32(&j->cb));
        }
        if (!parent_unreach) cb_patch_rel32(&j->cb, cur->if_false_patch, j->cb.len);
        j->sp = cur->entry_sp; j->rax_idx = -1;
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
                emit_rex(&j->cb, 0, 0, 0, REG_R12); cb_u8(&j->cb, 0xFF);
                emit_modrm_disp(&j->cb, 1, REG_R12, (int32_t)offsetof(NwVM, exn_sp));
            }
            if (b.res_kind != NW_VAL_VOID) {
                VSlot v = pop_typed(j, b.res_kind == NW_VAL_REF);
                if (j->err) { free(b.br_patches); j->ctrl[cidx].br_patches = NULL; return; }
                if (b.kind == CTRL_FUNC) load_vslot(j, &v, REG_RAX);
                else { CtrlBlock tmp = b; tmp.kind = CTRL_BLOCK; store_block_result(j, &tmp, &v); }
            }
            if (j->sp != b.entry_sp) { free(b.br_patches); j->ctrl[cidx].br_patches = NULL; j->err = 1; return; }
        }
        if (b.kind == CTRL_IF && !b.has_else && !parent_unreach) cb_patch_rel32(&j->cb, b.if_false_patch, j->cb.len);
        for (uint32_t i = 0; i < b.br_count; i++) cb_patch_rel32(&j->cb, b.br_patches[i], j->cb.len);
        free(b.br_patches);

        for (uint32_t i = 0; i < j->pad_count; i++) {
            if (j->pads[i].target_ctrl_idx == cidx && !j->pads[i].has_target) {
                j->pads[i].target_off = (b.kind == CTRL_LOOP) ? b.loop_off : j->cb.len;
                j->pads[i].has_target = 1;
            }
        }

        j->ctrl_sp--; j->sp = b.entry_sp; j->rax_idx = -1;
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
            if (cond.loc != VLOC_RAX) flush_all_locals(j);
            else {
                emit_mov_rr(&j->cb, 0, REG_RCX, REG_RAX);
                flush_all_locals(j);
                emit_test_rr(&j->cb, 0, REG_RCX, REG_RCX);
                size_t fp = emit_jcc_rel32(&j->cb, CC_E);
                push_ctrl(j, (CtrlBlock){ CTRL_IF, rk, 0, 0, j->sp, j->g_slots, j->exn_depth, 0, fp, NULL, 0, 0 });
                return;
            }
            load_vslot(j, &cond, REG_RAX);
            emit_test_rr(&j->cb, 0, REG_RAX, REG_RAX);
            size_t fp = emit_jcc_rel32(&j->cb, CC_E);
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
            emit_mov_rr(&j->cb, 1, REG_RDI, REG_R12);
            emit_mov_rr(&j->cb, 1, REG_RSI, REG_RBP);
            emit_mov_rr(&j->cb, 1, REG_RDX, REG_RSP);
            emit_mov_rr(&j->cb, 1, REG_RCX, REG_R14);
            emit_mov_r_imm64(&j->cb, REG_R8, (uint64_t)(uintptr_t)clauses);
            emit_load(&j->cb, 0, REG_R9, REG_RBP, -20);
            emit_mov_r_imm64(&j->cb, REG_RAX, (uint64_t)nc << 32);
            emit_alu_rr(&j->cb, 1, 0x09, REG_R9, REG_RAX);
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
            if (tt->count > 0) load_vslot(j, &pl, REG_RDX); else emit_mov_r_imm32(&j->cb, REG_RDX, NW_REF_NULL);
            emit_mov_rr(&j->cb, 1, REG_RDI, REG_R12);
            emit_mov_r_imm32(&j->cb, REG_RSI, gtid);
            emit_mov_rr(&j->cb, 1, REG_RCX, REG_R13);
            emit_call_stub(j, NW_STUB_THROW);
            cur->unreachable = 1; return;
        }
        case 0x0A: {
            VSlot exn = pop_ref(j);
            if (j->err) return;
            flush_rax(j);
            load_vslot(j, &exn, REG_RSI); emit_mov_rr(&j->cb, 1, REG_RDI, REG_R12);
            emit_call_stub(j, NW_STUB_THROW_REF);
            cur->unreachable = 1; return;
        }
        case 0x0C: { uint32_t lbl = j_uleb32(j); if (j->err) return; emit_branch_to(j, lbl, 1); cur->unreachable = 1; return; }
        case 0x0D: {
            uint32_t lbl = j_uleb32(j);
            VSlot cond = pop_scalar(j);
            if (j->err) return;
            if (cond.loc == VLOC_RAX) {
                emit_test_rr(&j->cb, 0, REG_RAX, REG_RAX);
            } else {
                flush_rax(j);
                load_vslot(j, &cond, REG_RAX);
                emit_test_rr(&j->cb, 0, REG_RAX, REG_RAX);
            }
            size_t skip = emit_jcc_rel32(&j->cb, CC_E);
            emit_branch_to(j, lbl, 0);
            cb_patch_rel32(&j->cb, skip, j->cb.len);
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
            flush_rax(j);
            load_vslot(j, &idx, REG_R8);
            emit_mov_rr(&j->cb, 0, REG_R8, REG_R8);
            if (n < 8) {
                for (uint32_t i = 0; i < n && !j->err; i++) {
                    emit_cmp_ri(&j->cb, 0, REG_R8, (int32_t)i);
                    size_t nx = emit_jcc_rel32(&j->cb, CC_NE);
                    emit_branch_to(j, lbls[i], 0);
                    cb_patch_rel32(&j->cb, nx, j->cb.len);
                }
                if (!j->err) emit_branch_to(j, lbls[n], 1);
            } else {
                emit_cmp_ri(&j->cb, 0, REG_R8, (int32_t)n);
                size_t def_j = emit_jcc_rel32(&j->cb, CC_AE);
                cb_u8(&j->cb, 0x48); cb_u8(&j->cb, 0x8D); cb_u8(&j->cb, 0x0D);
                size_t tbl_rip = j->cb.len; cb_u32(&j->cb, 0);
                emit_load_s32_sib(&j->cb, REG_RAX, REG_RCX, REG_R8, 2, 0);
                emit_alu_rr(&j->cb, 1, 0x01, REG_RAX, REG_RCX);
                emit_jmp_reg(&j->cb, REG_RAX);
                size_t tbl_start = j->cb.len;
                cb_patch_rel32(&j->cb, tbl_rip, tbl_start);
                for (uint32_t i = 0; i < n; i++) cb_u32(&j->cb, 0);
                for (uint32_t i = 0; i < n && !j->err && !j->cb.oom; i++) {
                    int32_t existing = -1;
                    for (uint32_t k = 0; k < i; k++) if (lbls[k] == lbls[i]) { existing = (int32_t)k; break; }
                    if (existing >= 0) {
                        int32_t rel = 0;
                        memcpy(&rel, j->cb.buf + tbl_start + (size_t)existing * 4u, 4);
                        cb_patch_i32(&j->cb, tbl_start + (size_t)i * 4u, rel);
                    } else {
                        cb_patch_i32(&j->cb, tbl_start + (size_t)i * 4u, (int32_t)(j->cb.len - tbl_start));
                        emit_branch_to(j, lbls[i], 0);
                    }
                }
                cb_patch_rel32(&j->cb, def_j, j->cb.len);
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
            flush_rax(j);
            VSlot cond = pop_scalar(j), v2 = pop_vs(j), v1 = pop_vs(j);
            if (j->err || (v1.kind == NW_VAL_REF) != (v2.kind == NW_VAL_REF)) { j->err = 1; return; }
            load_vslot(j, &cond, REG_RDX); load_vslot(j, &v1, REG_RAX); load_vslot(j, &v2, REG_RCX);
            int w = (v1.kind == NW_VAL_I64 || v1.kind == NW_VAL_F64) ? 1 : 0;
            emit_test_rr(&j->cb, 0, REG_RDX, REG_RDX);
            emit_rex(&j->cb, w, REG_RAX, 0, REG_RCX); cb_u8(&j->cb, 0x0F); cb_u8(&j->cb, 0x44); emit_modrm_reg(&j->cb, REG_RAX, REG_RCX);
            push_reg(j, v1.kind, REG_RAX); return;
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
            if (op == 0x21 && v.loc == VLOC_RAX) {
                int need_fl = 0;
                for (uint32_t i = 0; i < j->sp; i++) if (j->vs[i].loc == VLOC_LOCAL && j->vs[i].slot == li) need_fl = 1;
                if (need_fl) {
                    emit_mov_rr(&j->cb, 1, REG_RDX, REG_RAX);
                    flush_local_refs(j, li);
                    if (lm.kind == NW_VAL_REF) emit_store(&j->cb, 0, REG_R14, (int32_t)(lm.slot * 4u), REG_RDX);
                    else emit_store(&j->cb, (lm.kind == NW_VAL_I64 || lm.kind == NW_VAL_F64), REG_RBP, scalar_off(lm.slot), REG_RDX);
                } else {
                    if (lm.kind == NW_VAL_REF) emit_store(&j->cb, 0, REG_R14, (int32_t)(lm.slot * 4u), REG_RAX);
                    else emit_store(&j->cb, (lm.kind == NW_VAL_I64 || lm.kind == NW_VAL_F64), REG_RBP, scalar_off(lm.slot), REG_RAX);
                }
                return;
            }
            flush_rax(j);
            flush_local_refs(j, li);
            VSlot src_v = (op == 0x22) ? j->vs[j->sp - 1u] : v;
            load_vslot(j, &src_v, REG_RAX);
            if (lm.kind == NW_VAL_REF) emit_store(&j->cb, 0, REG_R14, (int32_t)(lm.slot * 4u), REG_RAX);
            else emit_store(&j->cb, (lm.kind == NW_VAL_I64 || lm.kind == NW_VAL_F64), REG_RBP, scalar_off(lm.slot), REG_RAX);
            return;
        }
        case 0x23: {
            uint32_t gi = j_uleb32(j);
            if (j->err || gi >= j->mod->global_count) { j->err = 1; return; }
            uint32_t ggid = j->mod->global_map[gi];
            NwGlobalMeta gm = j->vm->global_metas[ggid];
            int w = (gm.kind == NW_VAL_I64 || gm.kind == NW_VAL_F64) ? 1 : 0;
            flush_rax(j);
            emit_load(&j->cb, 1, REG_RDX, REG_R12, (int32_t)offsetof(NwVM, globals));
            emit_load(&j->cb, w, REG_RAX, REG_RDX, (int32_t)(ggid * 8u));
            if (gm.flags & 2u) {
                emit_test_rr(&j->cb, 0, REG_RAX, REG_RAX);
                size_t ready = emit_jcc_rel32(&j->cb, CC_NE);
                emit_sync_gc_sp(j);
                emit_mov_r_imm32(&j->cb, REG_RSI, ggid);
                emit_call_stub(j, NW_STUB_LAZY_GLOBAL);
                cb_patch_rel32(&j->cb, ready, j->cb.len);
            }
            push_reg(j, gm.kind, REG_RAX);
            return;
        }
        case 0x24: {
            uint32_t gi = j_uleb32(j);
            if (j->err || gi >= j->mod->global_count) { j->err = 1; return; }
            uint32_t ggid = j->mod->global_map[gi];
            NwGlobalMeta gm = j->vm->global_metas[ggid];
            int w = (gm.kind == NW_VAL_I64 || gm.kind == NW_VAL_F64) ? 1 : 0;
            VSlot v = pop_typed(j, gm.kind == NW_VAL_REF);
            if (j->err) return;
            flush_rax(j);
            load_vslot(j, &v, REG_RAX);
            emit_load(&j->cb, 1, REG_RDX, REG_R12, (int32_t)offsetof(NwVM, globals));
            emit_store(&j->cb, w, REG_RDX, (int32_t)(ggid * 8u), REG_RAX);
            return;
        }
        case 0x25: { /* table.get */
            uint32_t tidx = j_uleb32(j);
            if (j->err || tidx != 0) { j->err = 1; return; }
            VSlot idx = pop_scalar(j);
            if (j->err) return;
            flush_rax(j);
            load_vslot(j, &idx, REG_RAX);
            emit_mov_rr(&j->cb, 0, REG_RAX, REG_RAX);
            emit_load(&j->cb, 0, REG_RCX, REG_R12, (int32_t)offsetof(NwVM, table_size));
            emit_alu_rr(&j->cb, 0, 0x39, REG_RAX, REG_RCX);
            emit_jcc_stub(j, CC_AE, NW_STUB_TRAP_OOB_ARR);
            emit_load(&j->cb, 1, REG_RDX, REG_R12, (int32_t)offsetof(NwVM, table_funcs));
            emit_load_sib(&j->cb, 0, REG_RAX, REG_RDX, REG_RAX, 2, 0);
            push_reg(j, NW_VAL_REF, REG_RAX); return;
        }
        case 0x26: { /* table.set */
            uint32_t tidx = j_uleb32(j);
            if (j->err || tidx != 0) { j->err = 1; return; }
            VSlot val = pop_ref(j), idx = pop_scalar(j);
            if (j->err) return;
            flush_rax(j);
            load_pair(j, &idx, REG_RSI, &val, REG_RDX);
            emit_mov_rr(&j->cb, 1, REG_RDI, REG_R12);
            emit_call_stub(j, NW_STUB_TABLE_SET); return;
        }
        case 0x3F: {
            if (j->pos >= j->end || j->code[j->pos++] != 0) { j->err = 1; return; }
            flush_rax(j);
            emit_load(&j->cb, 1, REG_RAX, REG_R12, (int32_t)offsetof(NwVM, mem_size));
            emit_shift_imm(&j->cb, 1, 5, REG_RAX, 16);
            push_reg(j, NW_VAL_I32, REG_RAX); return;
        }
        case 0x40: {
            if (j->pos >= j->end || j->code[j->pos++] != 0) { j->err = 1; return; }
            VSlot d = pop_scalar(j);
            if (j->err) return;
            flush_rax(j);
            load_vslot(j, &d, REG_RSI); emit_mov_rr(&j->cb, 1, REG_RDI, REG_R12);
            emit_call_c(&j->cb, (void *)nw_mem_grow, 2);
            push_reg(j, NW_VAL_I32, REG_RAX); return;
        }
        case 0x41: push_vs(j, (VSlot){ NW_VAL_I32, VLOC_IMM, 0, (uint32_t)j_sleb32(j) }); return;
        case 0x42: push_vs(j, (VSlot){ NW_VAL_I64, VLOC_IMM, 0, (uint64_t)j_sleb64(j) }); return;
        case 0x43: { uint32_t v = 0; if (j->pos + 4 > j->end) { j->err = 1; return; } memcpy(&v, j->code + j->pos, 4); j->pos += 4; push_vs(j, (VSlot){ NW_VAL_F32, VLOC_IMM, 0, v }); return; }
        case 0x44: { uint64_t v = 0; if (j->pos + 8 > j->end) { j->err = 1; return; } memcpy(&v, j->code + j->pos, 8); j->pos += 8; push_vs(j, (VSlot){ NW_VAL_F64, VLOC_IMM, 0, v }); return; }
        case 0xD0: (void)j_sleb32(j); push_vs(j, (VSlot){ NW_VAL_REF, VLOC_IMM, 0, NW_REF_NULL }); return;
        case 0xD1: { VSlot r = pop_ref(j); if (j->err) return; flush_rax(j); load_vslot(j, &r, REG_RAX); emit_test_rr(&j->cb, 0, REG_RAX, REG_RAX); emit_setcc(&j->cb, CC_E, REG_RAX); push_reg(j, NW_VAL_I32, REG_RAX); return; }
        case 0xD2: { uint32_t lfi = j_uleb32(j); if (j->err || lfi >= j->mod->func_count) { j->err = 1; return; } push_vs(j, (VSlot){ NW_VAL_REF, VLOC_IMM, 0, NW_MAKE_FUNC(j->mod->func_map[lfi]) }); return; }
        case 0xD3: { VSlot b = pop_ref(j), a = pop_ref(j); if (j->err) return; flush_rax(j); load_pair(j, &a, REG_RAX, &b, REG_RCX); emit_alu_rr(&j->cb, 0, 0x39, REG_RAX, REG_RCX); emit_setcc(&j->cb, CC_E, REG_RAX); push_reg(j, NW_VAL_I32, REG_RAX); return; }
        case 0xD4: { VSlot r = pop_ref(j); if (j->err) return; flush_rax(j); load_vslot(j, &r, REG_RAX); emit_check_null(j, REG_RAX); push_reg(j, NW_VAL_REF, REG_RAX); return; }
        case 0xD5: {
            uint32_t lbl = j_uleb32(j);
            VSlot r = pop_ref(j);
            if (j->err) return;
            flush_rax(j);
            load_vslot(j, &r, REG_RAX);
            emit_test_rr(&j->cb, 0, REG_RAX, REG_RAX);
            size_t nn = emit_jcc_rel32(&j->cb, CC_NE);
            emit_branch_to(j, lbl, 0);
            cb_patch_rel32(&j->cb, nn, j->cb.len);
            push_reg(j, NW_VAL_REF, REG_RAX); return;
        }
        case 0xD6: {
            uint32_t lbl = j_uleb32(j);
            flush_rax(j);
            VSlot r = peek_vs(j);
            if (j->err || r.kind != NW_VAL_REF) { j->err = 1; return; }
            load_vslot(j, &r, REG_RAX);
            emit_test_rr(&j->cb, 0, REG_RAX, REG_RAX);
            size_t iz = emit_jcc_rel32(&j->cb, CC_E);
            emit_branch_to(j, lbl, 0);
            cb_patch_rel32(&j->cb, iz, j->cb.len);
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

/* ---------- Fast Zero-Boilerplate Tiny Leaf Compiler ---------- */

static int leaf_uleb(const uint8_t *c, size_t *p, size_t end, uint32_t *out) {
    uint32_t r = 0; unsigned s = 0;
    while (*p < end) {
        uint8_t b = c[(*p)++];
        r |= (uint32_t)(b & 0x7Fu) << s;
        if (!(b & 0x80u)) { *out = r; return 1; }
        s += 7;
        if (s >= 35) return 0;
    }
    return 0;
}

static int leaf_sleb64(const uint8_t *c, size_t *p, size_t end, int64_t *out) {
    uint64_t r = 0; unsigned s = 0;
    while (*p < end) {
        uint8_t b = c[(*p)++];
        r |= (uint64_t)(b & 0x7Fu) << s;
        s += 7;
        if (!(b & 0x80u)) {
            if (s < 64 && (b & 0x40u)) r |= (~0ULL << s);
            *out = (int64_t)r;
            return 1;
        }
        if (s >= 70) return 0;
    }
    return 0;
}

static void leaf_load_param(Jit *j, uint32_t idx, int dst) {
    static const int aregs[6] = { REG_RDI, REG_RSI, REG_RDX, REG_RCX, REG_R8, REG_R9 };
    LocalMap lm = j->locals[idx];
    if (lm.kind == NW_VAL_REF) {
        emit_load(&j->cb, 0, dst, REG_R13, -(int32_t)((j->n_ref_params - lm.slot) * 4u));
    } else if (aregs[lm.slot] != dst) {
        emit_mov_rr(&j->cb, 1, dst, aregs[lm.slot]);
    }
}

static void leaf_pop_refs(Jit *j) {
    if (j->n_ref_params > 0) emit_sub_ri(&j->cb, 1, REG_R13, (int32_t)(j->n_ref_params * 4u));
}

static int try_compile_tiny_leaf(Jit *j, uint32_t n_groups, uint32_t n_scalar_params) {
    if (n_groups != 0 || n_scalar_params > 6 || j->end - j->pos > 24) return 0;
    const uint8_t *c = j->code;
    size_t p = j->pos, end = j->end;
    if (p >= end) return 0;
    uint8_t op = c[p++];
    uint8_t ret_k = (uint8_t)j->fn_type->size_bytes;

    if (op == 0x0B && p == end) {
        if (ret_k != NW_VAL_VOID) return 0;
        leaf_pop_refs(j); emit_ret(&j->cb); return 1;
    }
    if (op == 0x41 || op == 0x42 || op == 0x43 || op == 0x44 || op == 0xD0 || op == 0xD2) {
        uint64_t imm = 0; int is64 = 0, is_ref = (op == 0xD0 || op == 0xD2);
        if (ret_k == NW_VAL_VOID || (ret_k == NW_VAL_REF) != is_ref) return 0;
        if (op == 0x41) { int64_t v = 0; if (!leaf_sleb64(c, &p, end, &v)) return 0; imm = (uint32_t)v; }
        else if (op == 0x42) { int64_t v = 0; if (!leaf_sleb64(c, &p, end, &v)) return 0; imm = (uint64_t)v; is64 = 1; }
        else if (op == 0x43) { if (p + 4 > end) return 0; uint32_t v; memcpy(&v, c + p, 4); p += 4; imm = v; }
        else if (op == 0x44) { if (p + 8 > end) return 0; memcpy(&imm, c + p, 8); p += 8; is64 = 1; }
        else if (op == 0xD0) { int64_t ht = 0; if (!leaf_sleb64(c, &p, end, &ht)) return 0; imm = NW_REF_NULL; }
        else { uint32_t lfi = 0; if (!leaf_uleb(c, &p, end, &lfi) || lfi >= j->mod->func_count) return 0; imm = NW_MAKE_FUNC(j->mod->func_map[lfi]); }
        if (p < end && c[p] == 0x0B && p + 1 == end) {
            leaf_pop_refs(j);
            if (is64) emit_mov_r_imm64(&j->cb, REG_RAX, imm);
            else emit_mov_r_imm32(&j->cb, REG_RAX, (uint32_t)imm);
            emit_ret(&j->cb);
            return 1;
        }
        return 0;
    }
    if (op == 0x23) {
        uint32_t gi = 0;
        if (!leaf_uleb(c, &p, end, &gi) || p >= end || c[p] != 0x0B || p + 1 != end) return 0;
        if (gi >= j->mod->global_count) return 0;
        uint32_t ggid = j->mod->global_map[gi];
        const NwGlobalMeta *gm = &j->vm->global_metas[ggid];
        if ((gm->flags & 2u) || ret_k == NW_VAL_VOID || (ret_k == NW_VAL_REF) != (gm->kind == NW_VAL_REF)) return 0;
        leaf_pop_refs(j);
        emit_load(&j->cb, 1, REG_R10, REG_R12, (int32_t)offsetof(NwVM, globals));
        int w = (gm->kind == NW_VAL_I64 || gm->kind == NW_VAL_F64) ? 1 : 0;
        emit_load(&j->cb, w, REG_RAX, REG_R10, (int32_t)(ggid * 8u));
        emit_ret(&j->cb);
        return 1;
    }
    if (op != 0x20) return 0;
    uint32_t idx1 = 0;
    if (!leaf_uleb(c, &p, end, &idx1) || idx1 >= j->local_count || p >= end) return 0;
    uint8_t op2 = c[p++];

    if (op2 == 0x0B && p == end) {
        if (ret_k == NW_VAL_VOID || (ret_k == NW_VAL_REF) != (j->locals[idx1].kind == NW_VAL_REF)) return 0;
        leaf_load_param(j, idx1, REG_RAX);
        leaf_pop_refs(j);
        emit_ret(&j->cb);
        return 1;
    }
    if (op2 == 0xFB && j->locals[idx1].kind == NW_VAL_REF) {
        uint32_t sub1 = 0, ltid1 = 0, fidx1 = 0;
        if (!leaf_uleb(c, &p, end, &sub1) || (sub1 != 2 && sub1 != 3 && sub1 != 4)) return 0;
        if (!leaf_uleb(c, &p, end, &ltid1) || !leaf_uleb(c, &p, end, &fidx1) || ltid1 >= j->mod->type_count) return 0;
        uint32_t ctid1 = j->mod->type_map[ltid1];
        const NwCanonType *ct1 = &j->vm->types[ctid1];
        if (nw_ct_kind(ct1) != NW_TYPE_STRUCT || fidx1 >= ct1->count) return 0;
        NwFieldDesc fd1 = j->vm->fields[ct1->data_off + fidx1];
        if (p < end && c[p] == 0x0B && p + 1 == end) {
            if (ret_k == NW_VAL_VOID || (ret_k == NW_VAL_REF) != (fd1.kind == NW_VAL_REF)) return 0;
            leaf_load_param(j, idx1, REG_RAX);
            leaf_pop_refs(j);
            emit_check_obj_type(j, REG_RAX, ctid1);
            uint8_t rk = NW_VAL_I32;
            emit_load_typed_field(j, fd1.kind, sub1 == 3, REG_RAX, REG_R15, REG_RAX, 0, fd1.offset, &rk);
            emit_ret(&j->cb);
            return 1;
        }
        if (fd1.kind == NW_VAL_REF && p < end && c[p] == 0xFB) {
            p++;
            uint32_t sub2 = 0, ltid2 = 0, fidx2 = 0;
            if (!leaf_uleb(c, &p, end, &sub2) || (sub2 != 2 && sub2 != 3 && sub2 != 4)) return 0;
            if (!leaf_uleb(c, &p, end, &ltid2) || !leaf_uleb(c, &p, end, &fidx2) || ltid2 >= j->mod->type_count) return 0;
            uint32_t ctid2 = j->mod->type_map[ltid2];
            const NwCanonType *ct2 = &j->vm->types[ctid2];
            if (nw_ct_kind(ct2) != NW_TYPE_STRUCT || fidx2 >= ct2->count || p >= end || c[p] != 0x0B || p + 1 != end) return 0;
            NwFieldDesc fd2 = j->vm->fields[ct2->data_off + fidx2];
            if (ret_k == NW_VAL_VOID || (ret_k == NW_VAL_REF) != (fd2.kind == NW_VAL_REF)) return 0;
            leaf_load_param(j, idx1, REG_RAX);
            leaf_pop_refs(j);
            emit_check_obj_type(j, REG_RAX, ctid1);
            uint8_t rk = NW_VAL_I32;
            emit_load_typed_field(j, fd1.kind, sub1 == 3, REG_RAX, REG_R15, REG_RAX, 0, fd1.offset, &rk);
            emit_check_obj_type(j, REG_RAX, ctid2);
            emit_load_typed_field(j, fd2.kind, sub2 == 3, REG_RAX, REG_R15, REG_RAX, 0, fd2.offset, &rk);
            emit_ret(&j->cb);
            return 1;
        }
        return 0;
    }
    if (op2 == 0x20 && j->locals[idx1].kind == NW_VAL_REF) {
        if (ret_k != NW_VAL_VOID) return 0;
        uint32_t idx2 = 0, sub = 0, ltid = 0, fidx = 0;
        if (!leaf_uleb(c, &p, end, &idx2) || idx2 >= j->local_count || p >= end || c[p++] != 0xFB) return 0;
        if (!leaf_uleb(c, &p, end, &sub) || sub != 5) return 0;
        if (!leaf_uleb(c, &p, end, &ltid) || !leaf_uleb(c, &p, end, &fidx) || ltid >= j->mod->type_count) return 0;
        uint32_t ctid = j->mod->type_map[ltid];
        const NwCanonType *ct = &j->vm->types[ctid];
        if (nw_ct_kind(ct) != NW_TYPE_STRUCT || fidx >= ct->count || p >= end || c[p] != 0x0B || p + 1 != end) return 0;
        NwFieldDesc fd = j->vm->fields[ct->data_off + fidx];
        if ((fd.kind == NW_VAL_REF) != (j->locals[idx2].kind == NW_VAL_REF)) return 0;
        leaf_load_param(j, idx1, REG_RAX);
        leaf_load_param(j, idx2, REG_R10);
        leaf_pop_refs(j);
        emit_check_obj_type(j, REG_RAX, ctid);
        emit_store_typed_field(j, fd.kind, REG_R15, REG_RAX, 0, fd.offset, REG_R10);
        emit_ret(&j->cb);
        return 1;
    }
    if ((op2 == 0x41 || op2 == 0x42 || op2 == 0xD0) && j->locals[idx1].kind == NW_VAL_REF) {
        if (ret_k != NW_VAL_VOID) return 0;
        uint64_t imm = 0; int is64 = 0, is_ref = (op2 == 0xD0);
        if (op2 == 0x41) { int64_t v = 0; if (!leaf_sleb64(c, &p, end, &v)) return 0; imm = (uint32_t)v; }
        else if (op2 == 0x42) { int64_t v = 0; if (!leaf_sleb64(c, &p, end, &v)) return 0; imm = (uint64_t)v; is64 = 1; }
        else { int64_t ht = 0; if (!leaf_sleb64(c, &p, end, &ht)) return 0; imm = NW_REF_NULL; }
        uint32_t sub = 0, ltid = 0, fidx = 0;
        if (p >= end || c[p++] != 0xFB || !leaf_uleb(c, &p, end, &sub) || sub != 5) return 0;
        if (!leaf_uleb(c, &p, end, &ltid) || !leaf_uleb(c, &p, end, &fidx) || ltid >= j->mod->type_count) return 0;
        uint32_t ctid = j->mod->type_map[ltid];
        const NwCanonType *ct = &j->vm->types[ctid];
        if (nw_ct_kind(ct) != NW_TYPE_STRUCT || fidx >= ct->count || p >= end || c[p] != 0x0B || p + 1 != end) return 0;
        NwFieldDesc fd = j->vm->fields[ct->data_off + fidx];
        if ((fd.kind == NW_VAL_REF) != is_ref) return 0;
        leaf_load_param(j, idx1, REG_RAX);
        leaf_pop_refs(j);
        emit_check_obj_type(j, REG_RAX, ctid);
        if (is64) emit_mov_r_imm64(&j->cb, REG_R10, imm);
        else emit_mov_r_imm32(&j->cb, REG_R10, (uint32_t)imm);
        emit_store_typed_field(j, fd.kind, REG_R15, REG_RAX, 0, fd.offset, REG_R10);
        emit_ret(&j->cb);
        return 1;
    }
    return 0;
}

static void *nw_jit_compile_func_inner(NwVM *vm, uint32_t func_id) {
    if (func_id >= vm->func_count) {
        vm->trap_code = NW_TRAP_COMPILE_ERR;
        nw_set_error(vm, "JIT invalid func_id %u", func_id);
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
    j.rax_idx = -1;

    uint32_t n_groups = j_uleb32(&j), n_params = ft->count;
    const uint8_t *pkinds = &vm->sig_bytes[ft->data_off];
    uint32_t lcap = n_params + 32;
    j.locals = (LocalMap *)malloc(lcap * sizeof(LocalMap));
    if (!j.locals) {
        vm->trap_code = NW_TRAP_OOM;
        nw_set_error(vm, "JIT OOM allocating locals");
        return NULL;
    }

    uint32_t s_cnt = 0, g_cnt = 0;
    for (uint32_t i = 0; i < n_params; i++) {
        uint8_t k = pkinds[i];
        j.locals[i] = (LocalMap){ k, (uint16_t)(k == NW_VAL_REF ? g_cnt++ : s_cnt++) };
    }
    uint32_t n_scalar_params = s_cnt;
    j.n_ref_params = g_cnt; j.local_count = n_params;

    if (!j.err && try_compile_tiny_leaf(&j, n_groups, n_scalar_params)) {
        uint8_t *exec_ptr = (uint8_t *)jit_alloc_code(vm, j.cb.len);
        if (!exec_ptr) {
            free(j.locals); free(j.relocs); free(j.cb.buf);
            vm->trap_code = NW_TRAP_OOM;
            nw_set_error(vm, "JIT arena exhausted");
            return NULL;
        }
        if (!nw_jit_write_begin(exec_ptr, j.cb.len)) {
            free(j.locals); free(j.relocs); free(j.cb.buf);
            vm->trap_code = NW_TRAP_OOM;
            nw_set_error(vm, "JIT W^X write protect failed");
            return NULL;
        }
        memcpy(exec_ptr, j.cb.buf, j.cb.len);
        for (uint32_t i = 0; i < j.reloc_count; i++) {
            uint8_t *src_next = exec_ptr + j.relocs[i].disp_off + 4;
            uint8_t *dst = (uint8_t *)vm->jit->stubs[j.relocs[i].stub_id];
            int32_t rel = (int32_t)(dst - src_next);
            memcpy(exec_ptr + j.relocs[i].disp_off, &rel, 4);
        }
        if (!nw_jit_write_end(exec_ptr, j.cb.len)) {
            free(j.locals); free(j.relocs); free(j.cb.buf);
            vm->trap_code = NW_TRAP_OOM;
            nw_set_error(vm, "JIT W^X exec protect failed");
            return NULL;
        }
        nw_jit_flush_icache(exec_ptr, j.cb.len);
        free(j.locals); free(j.relocs); free(j.cb.buf);
        vm->func_offs[func_id] = (uint32_t)(exec_ptr - vm->jit_base);
        vm->jit_compiled_count++;
        return exec_ptr;
    }

    if (j.err || n_groups > j.end - j.pos) {
        free(j.locals);
        vm->trap_code = NW_TRAP_COMPILE_ERR;
        nw_set_error(vm, "JIT invalid local group count func %u", func_id);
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

    emit_push(&j.cb, REG_RBP);
    emit_mov_rr(&j.cb, 1, REG_RBP, REG_RSP);
    cb_u8(&j.cb, 0x48); cb_u8(&j.cb, 0x81); emit_modrm_reg(&j.cb, 5, REG_RSP);
    size_t frame_sz_patch = j.cb.len; cb_u32(&j.cb, 0);

    emit_store(&j.cb, 1, REG_RBP, -16, REG_R14);
    if (j.n_ref_params > 0) emit_lea_disp(&j.cb, REG_R14, REG_R13, -(int32_t)(j.n_ref_params * 4u));
    else emit_mov_rr(&j.cb, 1, REG_R14, REG_R13);
    emit_store(&j.cb, 1, REG_RBP, -8, REG_R14);

    cb_u8(&j.cb, 0x41); cb_u8(&j.cb, 0xBB);
    size_t gc_sz_patch = j.cb.len; cb_u32(&j.cb, 0);
    emit_call_stub(&j, NW_STUB_PROLOGUE);

    if (j.pos < j.end && memchr(j.code + j.pos, 0x1F, j.end - j.pos) != NULL) {
        emit_load(&j.cb, 0, REG_R10, REG_R12, (int32_t)offsetof(NwVM, exn_sp));
        emit_store(&j.cb, 0, REG_RBP, -20, REG_R10);
    }

    uint32_t extra_refs = j.n_ref_locals - j.n_ref_params;
    if (extra_refs > 0) {
        if (extra_refs <= 8) {
            for (uint32_t i = j.n_ref_params; i < j.n_ref_locals; i++) {
                emit_store_imm32(&j.cb, 0, REG_R14, (int32_t)(i * 4u), 0);
            }
        } else {
            emit_lea_disp(&j.cb, REG_R10, REG_R14, (int32_t)(j.n_ref_params * 4u));
            emit_mov_r_imm32(&j.cb, REG_R11, extra_refs);
            size_t zl = j.cb.len;
            emit_store_imm32(&j.cb, 0, REG_R10, 0, 0);
            emit_add_ri(&j.cb, 1, REG_R10, 4);
            emit_sub_ri(&j.cb, 0, REG_R11, 1);
            size_t zb = emit_jcc_rel32(&j.cb, CC_NE);
            cb_patch_rel32(&j.cb, zb, zl);
        }
    }

    static const int aregs[6] = { REG_RDI, REG_RSI, REG_RDX, REG_RCX, REG_R8, REG_R9 };
    for (uint32_t i = 0; i < n_scalar_params; i++) {
        if (i < 6) emit_store(&j.cb, 1, REG_RBP, scalar_off(i), aregs[i]);
        else {
            emit_load(&j.cb, 1, REG_R10, REG_RBP, (int32_t)(16u + (i - 6u) * 8u));
            emit_store(&j.cb, 1, REG_RBP, scalar_off(i), REG_R10);
        }
    }
    uint32_t extra_sc = j.n_scalar_locals - n_scalar_params;
    if (extra_sc > 0) {
        emit_mov_r_imm32(&j.cb, REG_R10, 0);
        if (extra_sc <= 8) {
            for (uint32_t i = n_scalar_params; i < j.n_scalar_locals; i++) {
                emit_store(&j.cb, 1, REG_RBP, scalar_off(i), REG_R10);
            }
        } else {
            emit_lea_disp(&j.cb, REG_R11, REG_RBP, scalar_off(n_scalar_params));
            emit_mov_r_imm32(&j.cb, REG_RAX, extra_sc);
            size_t sl = j.cb.len;
            emit_store(&j.cb, 1, REG_R11, 0, REG_R10);
            emit_sub_ri(&j.cb, 1, REG_R11, 8);
            emit_sub_ri(&j.cb, 0, REG_RAX, 1);
            size_t sb = emit_jcc_rel32(&j.cb, CC_NE);
            cb_patch_rel32(&j.cb, sb, sl);
        }
    }

    push_ctrl(&j, (CtrlBlock){ CTRL_FUNC, (uint8_t)ft->size_bytes, 0, 0, 0, j.n_ref_locals, 0, 0, 0, NULL, 0, 0 });
    while (!j.err && j.ctrl_sp > 0 && j.pos < j.end) compile_one_op(&j, j.code[j.pos++]);

    if (j.err || j.ctrl_sp != 0 || j.pos != j.end || j.cb.oom) {
        for (uint32_t i = 0; i < j.ctrl_sp; i++) free(j.ctrl[i].br_patches);
        free(j.locals); free(j.vs); free(j.g_live); free(j.ctrl); free(j.pads); free(j.relocs); free(j.cb.buf);
        vm->trap_code = j.cb.oom ? NW_TRAP_OOM : NW_TRAP_COMPILE_ERR;
        nw_set_error(vm, "JIT compile err func %u (mod %u, off %zu/%zu)", func_id, fm->mod_id, j.pos, j.end);
        return NULL;
    }

    emit_mov_rr(&j.cb, 1, REG_R13, REG_R14);
    emit_load(&j.cb, 1, REG_R14, REG_RBP, -16);
    emit_mov_rr(&j.cb, 1, REG_RSP, REG_RBP);
    emit_pop(&j.cb, REG_RBP);
    emit_ret(&j.cb);

    for (uint32_t i = 0; i < j.pad_count; i++) {
        PendingPad *pd = &j.pads[i];
        pd->pad_off = j.cb.len;
        if (pd->kind == 1 || pd->kind == 3) {
            int32_t off = (pd->kind == 1) ? (int32_t)offsetof(NwVM, caught_val1) : (int32_t)offsetof(NwVM, caught_val0);
            emit_load(&j.cb, 0, REG_RAX, REG_R12, off);
            if (pd->target_ctrl_idx != 0) emit_store(&j.cb, 0, REG_R14, (int32_t)(pd->target_g_slot * 4u), REG_RAX);
        }
        size_t jp = emit_jmp_rel32(&j.cb);
        cb_patch_rel32(&j.cb, jp, pd->target_off);
    }

    uint32_t frame_bytes = (24u + (j.n_scalar_locals + j.max_sp) * 8u + 15u) & ~15u;
    cb_patch_i32(&j.cb, frame_sz_patch, (int32_t)frame_bytes);
    cb_patch_i32(&j.cb, gc_sz_patch, (int32_t)((j.max_g_slots + 8u) * 4u));

    uint8_t *exec_ptr = (uint8_t *)jit_alloc_code(vm, j.cb.len);
    if (!exec_ptr) {
        free(j.locals); free(j.vs); free(j.g_live); free(j.ctrl); free(j.pads); free(j.relocs); free(j.cb.buf);
        vm->trap_code = NW_TRAP_OOM;
        nw_set_error(vm, "JIT arena exhausted");
        return NULL;
    }
    if (!nw_jit_write_begin(exec_ptr, j.cb.len)) {
        free(j.locals); free(j.vs); free(j.g_live); free(j.ctrl); free(j.pads); free(j.relocs); free(j.cb.buf);
        vm->trap_code = NW_TRAP_OOM;
        nw_set_error(vm, "JIT W^X write protect failed");
        return NULL;
    }
    memcpy(exec_ptr, j.cb.buf, j.cb.len);
    for (uint32_t i = 0; i < j.reloc_count; i++) {
        uint8_t *src_next = exec_ptr + j.relocs[i].disp_off + 4;
        uint8_t *dst = (uint8_t *)vm->jit->stubs[j.relocs[i].stub_id];
        int32_t rel = (int32_t)(dst - src_next);
        memcpy(exec_ptr + j.relocs[i].disp_off, &rel, 4);
    }
    if (!nw_jit_write_end(exec_ptr, j.cb.len)) {
        free(j.locals); free(j.vs); free(j.g_live); free(j.ctrl); free(j.pads); free(j.relocs); free(j.cb.buf);
        vm->trap_code = NW_TRAP_OOM;
        nw_set_error(vm, "JIT W^X exec protect failed");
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

#endif /* NW_BACKEND_X64 */
