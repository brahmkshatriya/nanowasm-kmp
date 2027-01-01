#ifndef NANOWASM_JIT_X86_EMIT_H
#define NANOWASM_JIT_X86_EMIT_H

#include "nw_platform.h"

#if NW_BACKEND_X86

#include <stddef.h>
#include <stdint.h>
#include <string.h>

/* IA-32 (x86-32 + SSE2) register numbers */
enum {
    X86_EAX = 0, /* accumulator lo / scratch / cdecl ret lo */
    X86_ECX = 1, /* scratch / shift count CL / gc_sp arg */
    X86_EDX = 2, /* accumulator hi / scratch / cdecl ret hi */
    X86_EBX = 3, /* pinned: NwVM *vm (callee-saved) */
    X86_ESP = 4, /* Stack Pointer (16-byte aligned before every CALL) */
    X86_EBP = 5, /* Frame Pointer (callee-saved) */
    X86_ESI = 6, /* pinned: uint32_t *fn_gc_base (callee-saved) */
    X86_EDI = 7, /* pinned: uint8_t *gc_base (callee-saved) */
};

#define X86_VM       X86_EBX
#define X86_GC_BASE  X86_ESI
#define X86_HEAP     X86_EDI

/* x86 condition codes */
enum {
    X86_O  = 0x0, X86_NO = 0x1, X86_B  = 0x2, X86_AE = 0x3,
    X86_E  = 0x4, X86_NE = 0x5, X86_BE = 0x6, X86_A  = 0x7,
    X86_S  = 0x8, X86_NS = 0x9, X86_P  = 0xA, X86_NP = 0xB,
    X86_L  = 0xC, X86_GE = 0xD, X86_LE = 0xE, X86_G  = 0xF,
};

typedef struct {
    uint8_t *buf;
    size_t   len;
    size_t   cap;
    int      oom;
} X86Buf;

static int x86_grow(X86Buf *c, size_t need);

static inline void x86_u8(X86Buf *c, uint8_t v) {
    if (c->len + 1 > c->cap && !x86_grow(c, 1)) return;
    c->buf[c->len++] = v;
}

static inline void x86_u32(X86Buf *c, uint32_t v) {
    if (c->len + 4 > c->cap && !x86_grow(c, 4)) return;
    memcpy(c->buf + c->len, &v, 4);
    c->len += 4;
}

static inline void x86_patch_i32(X86Buf *c, size_t off, int32_t v) {
    if (!c->oom && off + 4 <= c->len) memcpy(c->buf + off, &v, 4);
}

static inline void x86_patch_rel32(X86Buf *c, size_t disp_off, size_t target_off) {
    int32_t rel = (int32_t)((intptr_t)target_off - (intptr_t)(disp_off + 4));
    x86_patch_i32(c, disp_off, rel);
}

static inline void x86_modrm_reg(X86Buf *c, int reg, int rm) {
    x86_u8(c, (uint8_t)(0xC0u | ((reg & 7) << 3) | (rm & 7)));
}

static inline void x86_modrm_disp(X86Buf *c, int reg, int base, int32_t disp) {
    int b7 = base & 7;
    if (disp == 0 && b7 != 5) {
        x86_u8(c, (uint8_t)(((reg & 7) << 3) | b7));
        if (b7 == 4) x86_u8(c, 0x24);
    } else if (disp >= -128 && disp <= 127) {
        x86_u8(c, (uint8_t)(0x40u | ((reg & 7) << 3) | b7));
        if (b7 == 4) x86_u8(c, 0x24);
        x86_u8(c, (uint8_t)(int8_t)disp);
    } else {
        x86_u8(c, (uint8_t)(0x80u | ((reg & 7) << 3) | b7));
        if (b7 == 4) x86_u8(c, 0x24);
        x86_u32(c, (uint32_t)disp);
    }
}

static inline void x86_modrm_sib_disp(X86Buf *c, int reg, int base, int idx, int scale, int32_t disp) {
    int b7 = base & 7;
    uint8_t sib = (uint8_t)(((scale & 3) << 6) | ((idx & 7) << 3) | b7);
    if (disp == 0 && b7 != 5) {
        x86_u8(c, (uint8_t)(((reg & 7) << 3) | 4));
        x86_u8(c, sib);
    } else if (disp >= -128 && disp <= 127) {
        x86_u8(c, (uint8_t)(0x40u | ((reg & 7) << 3) | 4));
        x86_u8(c, sib);
        x86_u8(c, (uint8_t)(int8_t)disp);
    } else {
        x86_u8(c, (uint8_t)(0x80u | ((reg & 7) << 3) | 4));
        x86_u8(c, sib);
        x86_u32(c, (uint32_t)disp);
    }
}

/* ---------- Stack & Control ---------- */

static inline void x86_push(X86Buf *c, int r) { x86_u8(c, (uint8_t)(0x50 + (r & 7))); }
static inline void x86_pop(X86Buf *c, int r)  { x86_u8(c, (uint8_t)(0x58 + (r & 7))); }
static inline void x86_ret(X86Buf *c)         { x86_u8(c, 0xC3); }

static inline size_t x86_jmp_rel32(X86Buf *c) {
    x86_u8(c, 0xE9);
    size_t off = c->len;
    x86_u32(c, 0);
    return off;
}
static inline size_t x86_jcc_rel32(X86Buf *c, int cc) {
    x86_u8(c, 0x0F); x86_u8(c, (uint8_t)(0x80 + cc));
    size_t off = c->len;
    x86_u32(c, 0);
    return off;
}
static inline size_t x86_call_rel32(X86Buf *c) {
    x86_u8(c, 0xE8);
    size_t off = c->len;
    x86_u32(c, 0);
    return off;
}
static inline void x86_call_reg(X86Buf *c, int r) { x86_u8(c, 0xFF); x86_modrm_reg(c, 2, r); }
static inline void x86_jmp_reg(X86Buf *c, int r)  { x86_u8(c, 0xFF); x86_modrm_reg(c, 4, r); }

/* ---------- Data Movement ---------- */

static inline void x86_mov_rr(X86Buf *c, int dst, int src) {
    if (dst == src) return;
    x86_u8(c, 0x89); x86_modrm_reg(c, src, dst);
}
static inline void x86_mov_ri(X86Buf *c, int dst, uint32_t imm) {
    x86_u8(c, (uint8_t)(0xB8 + (dst & 7))); x86_u32(c, imm);
}
static inline void x86_xor_zero(X86Buf *c, int dst) {
    x86_u8(c, 0x31); x86_modrm_reg(c, dst, dst);
}

static inline void x86_call_abs(X86Buf *c, void *fn) {
    x86_mov_ri(c, X86_EAX, (uint32_t)(uintptr_t)fn);
    x86_call_reg(c, X86_EAX);
}

static inline void x86_load(X86Buf *c, int dst, int base, int32_t disp) {
    x86_u8(c, 0x8B); x86_modrm_disp(c, dst, base, disp);
}
static inline void x86_store(X86Buf *c, int base, int32_t disp, int src) {
    x86_u8(c, 0x89); x86_modrm_disp(c, src, base, disp);
}
static inline void x86_store_imm32(X86Buf *c, int base, int32_t disp, uint32_t imm) {
    x86_u8(c, 0xC7); x86_modrm_disp(c, 0, base, disp); x86_u32(c, imm);
}
static inline void x86_load_sib(X86Buf *c, int dst, int base, int idx, int scale, int32_t disp) {
    x86_u8(c, 0x8B); x86_modrm_sib_disp(c, dst, base, idx, scale, disp);
}
static inline void x86_store_sib(X86Buf *c, int base, int idx, int scale, int32_t disp, int src) {
    x86_u8(c, 0x89); x86_modrm_sib_disp(c, src, base, idx, scale, disp);
}
static inline void x86_store_imm32_sib(X86Buf *c, int base, int idx, int scale, int32_t disp, uint32_t imm) {
    x86_u8(c, 0xC7); x86_modrm_sib_disp(c, 0, base, idx, scale, disp); x86_u32(c, imm);
}

static inline void x86_load_u8(X86Buf *c, int dst, int base, int32_t disp) {
    x86_u8(c, 0x0F); x86_u8(c, 0xB6); x86_modrm_disp(c, dst, base, disp);
}
static inline void x86_load_s8(X86Buf *c, int dst, int base, int32_t disp) {
    x86_u8(c, 0x0F); x86_u8(c, 0xBE); x86_modrm_disp(c, dst, base, disp);
}
static inline void x86_load_u16(X86Buf *c, int dst, int base, int32_t disp) {
    x86_u8(c, 0x0F); x86_u8(c, 0xB7); x86_modrm_disp(c, dst, base, disp);
}
static inline void x86_load_s16(X86Buf *c, int dst, int base, int32_t disp) {
    x86_u8(c, 0x0F); x86_u8(c, 0xBF); x86_modrm_disp(c, dst, base, disp);
}
/* Note: src MUST be in {EAX, ECX, EDX, EBX} (0..3) for 8-bit store! */
static inline void x86_store_8(X86Buf *c, int base, int32_t disp, int src) {
    x86_u8(c, 0x88); x86_modrm_disp(c, src, base, disp);
}
static inline void x86_store_16(X86Buf *c, int base, int32_t disp, int src) {
    x86_u8(c, 0x66); x86_u8(c, 0x89); x86_modrm_disp(c, src, base, disp);
}

static inline void x86_lea_disp(X86Buf *c, int dst, int base, int32_t disp) {
    x86_u8(c, 0x8D); x86_modrm_disp(c, dst, base, disp);
}
static inline void x86_lea_sib(X86Buf *c, int dst, int base, int idx, int scale, int32_t disp) {
    x86_u8(c, 0x8D); x86_modrm_sib_disp(c, dst, base, idx, scale, disp);
}

/* ---------- Arithmetic & Logic ---------- */

static inline void x86_alu_rr(X86Buf *c, uint8_t op, int dst, int src) {
    x86_u8(c, op); x86_modrm_reg(c, src, dst);
}
/* reg op= [base + disp] (op: 0x03 add, 0x13 adc, 0x2B sub, 0x1B sbb, 0x23 and, 0x0B or, 0x33 xor, 0x3B cmp) */
static inline void x86_alu_rm(X86Buf *c, uint8_t op, int reg, int base, int32_t disp) {
    x86_u8(c, op); x86_modrm_disp(c, reg, base, disp);
}
static inline void x86_cmp_r_sib(X86Buf *c, int reg, int base, int idx, int scale, int32_t disp) {
    x86_u8(c, 0x3B); x86_modrm_sib_disp(c, reg, base, idx, scale, disp);
}
static inline void x86_alu_ri(X86Buf *c, int ext, int dst, int32_t imm) {
    if (imm >= -128 && imm <= 127) {
        x86_u8(c, 0x83); x86_modrm_reg(c, ext, dst); x86_u8(c, (uint8_t)(int8_t)imm);
    } else {
        x86_u8(c, 0x81); x86_modrm_reg(c, ext, dst); x86_u32(c, (uint32_t)imm);
    }
}
static inline void x86_add_ri(X86Buf *c, int dst, int32_t imm) { x86_alu_ri(c, 0, dst, imm); }
static inline void x86_or_ri(X86Buf *c, int dst, int32_t imm)  { x86_alu_ri(c, 1, dst, imm); }
static inline void x86_adc_ri(X86Buf *c, int dst, int32_t imm) { x86_alu_ri(c, 2, dst, imm); }
static inline void x86_and_ri(X86Buf *c, int dst, int32_t imm) { x86_alu_ri(c, 4, dst, imm); }
static inline void x86_sub_ri(X86Buf *c, int dst, int32_t imm) { x86_alu_ri(c, 5, dst, imm); }
static inline void x86_xor_ri(X86Buf *c, int dst, int32_t imm) { x86_alu_ri(c, 6, dst, imm); }
static inline void x86_cmp_ri(X86Buf *c, int dst, int32_t imm) { x86_alu_ri(c, 7, dst, imm); }

static inline void x86_dec_mem(X86Buf *c, int base, int32_t disp) {
    x86_u8(c, 0xFF); x86_modrm_disp(c, 1, base, disp);
}
static inline void x86_sub_mem_imm(X86Buf *c, int base, int32_t disp, int32_t imm) {
    if (imm >= -128 && imm <= 127) {
        x86_u8(c, 0x83); x86_modrm_disp(c, 5, base, disp); x86_u8(c, (uint8_t)(int8_t)imm);
    } else {
        x86_u8(c, 0x81); x86_modrm_disp(c, 5, base, disp); x86_u32(c, (uint32_t)imm);
    }
}

static inline void x86_test_rr(X86Buf *c, int a, int b) {
    x86_u8(c, 0x85); x86_modrm_reg(c, b, a);
}
static inline void x86_test_ri(X86Buf *c, int a, uint32_t imm) {
    x86_u8(c, 0xF7); x86_modrm_reg(c, 0, a); x86_u32(c, imm);
}

static inline void x86_imul_rr(X86Buf *c, int dst, int src) {
    x86_u8(c, 0x0F); x86_u8(c, 0xAF); x86_modrm_reg(c, dst, src);
}
static inline void x86_imul_rm(X86Buf *c, int dst, int base, int32_t disp) {
    x86_u8(c, 0x0F); x86_u8(c, 0xAF); x86_modrm_disp(c, dst, base, disp);
}
/* Unsigned 32x32->64: EDX:EAX = EAX * [base + disp] */
static inline void x86_mul_m(X86Buf *c, int base, int32_t disp) {
    x86_u8(c, 0xF7); x86_modrm_disp(c, 4, base, disp);
}

static inline void x86_shift_cl(X86Buf *c, int ext, int dst) {
    x86_u8(c, 0xD3); x86_modrm_reg(c, ext, dst);
}
static inline void x86_shift_imm(X86Buf *c, int ext, int dst, uint8_t amt) {
    x86_u8(c, 0xC1); x86_modrm_reg(c, ext, dst); x86_u8(c, amt);
}
static inline void x86_cdq(X86Buf *c) { x86_u8(c, 0x99); } /* EDX:EAX = sign_extend(EAX) */
static inline void x86_movsx_r8(X86Buf *c, int dst, int src) {
    x86_u8(c, 0x0F); x86_u8(c, 0xBE); x86_modrm_reg(c, dst, src);
}
static inline void x86_movsx_r16(X86Buf *c, int dst, int src) {
    x86_u8(c, 0x0F); x86_u8(c, 0xBF); x86_modrm_reg(c, dst, src);
}
/* dst MUST be in {EAX, ECX, EDX, EBX} (0..3)! */
static inline void x86_setcc(X86Buf *c, int cc, int dst) {
    x86_u8(c, 0x0F); x86_u8(c, (uint8_t)(0x90 + cc)); x86_modrm_reg(c, 0, dst);
    x86_u8(c, 0x0F); x86_u8(c, 0xB6); x86_modrm_reg(c, dst, dst);
}
static inline void x86_cmovcc_rr(X86Buf *c, int cc, int dst, int src) {
    x86_u8(c, 0x0F); x86_u8(c, (uint8_t)(0x40 + cc)); x86_modrm_reg(c, dst, src);
}
static inline void x86_cmovcc_rm(X86Buf *c, int cc, int dst, int base, int32_t disp) {
    x86_u8(c, 0x0F); x86_u8(c, (uint8_t)(0x40 + cc)); x86_modrm_disp(c, dst, base, disp);
}

/* ---------- SSE2 Scalar Float/Double ---------- */

static inline void x86_movd_xmm_r(X86Buf *c, int xmm, int gpr) {
    x86_u8(c, 0x66); x86_u8(c, 0x0F); x86_u8(c, 0x6E); x86_modrm_reg(c, xmm, gpr);
}
static inline void x86_movd_r_xmm(X86Buf *c, int gpr, int xmm) {
    x86_u8(c, 0x66); x86_u8(c, 0x0F); x86_u8(c, 0x7E); x86_modrm_reg(c, xmm, gpr);
}
static inline void x86_movq_xmm_m(X86Buf *c, int xmm, int base, int32_t disp) {
    x86_u8(c, 0xF3); x86_u8(c, 0x0F); x86_u8(c, 0x7E); x86_modrm_disp(c, xmm, base, disp);
}
static inline void x86_movq_m_xmm(X86Buf *c, int base, int32_t disp, int xmm) {
    x86_u8(c, 0x66); x86_u8(c, 0x0F); x86_u8(c, 0xD6); x86_modrm_disp(c, xmm, base, disp);
}
static inline void x86_sse_op(X86Buf *c, uint8_t pfx, uint8_t op, int dst_xmm, int src_xmm) {
    x86_u8(c, pfx); x86_u8(c, 0x0F); x86_u8(c, op); x86_modrm_reg(c, dst_xmm, src_xmm);
}
static inline void x86_ucomiss(X86Buf *c, int a, int b) {
    x86_u8(c, 0x0F); x86_u8(c, 0x2E); x86_modrm_reg(c, a, b);
}
static inline void x86_ucomisd(X86Buf *c, int a, int b) {
    x86_u8(c, 0x66); x86_u8(c, 0x0F); x86_u8(c, 0x2E); x86_modrm_reg(c, a, b);
}
static inline void x86_cvtsi2sf(X86Buf *c, uint8_t pfx, int dst_xmm, int src_gpr) {
    x86_u8(c, pfx); x86_u8(c, 0x0F); x86_u8(c, 0x2A); x86_modrm_reg(c, dst_xmm, src_gpr);
}

#endif /* NW_BACKEND_X86 */
#endif /* NANOWASM_JIT_X86_EMIT_H */
