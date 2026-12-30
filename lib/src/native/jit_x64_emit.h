#ifndef NANOWASM_JIT_X64_EMIT_H
#define NANOWASM_JIT_X64_EMIT_H

#include "nw_platform.h"

#if NW_BACKEND_X64

#include <stddef.h>
#include <stdint.h>
#include <string.h>

/* x86-64 register numbers */
enum {
    REG_RAX = 0, REG_RCX = 1, REG_RDX = 2, REG_RBX = 3,
    REG_RSP = 4, REG_RBP = 5, REG_RSI = 6, REG_RDI = 7,
    REG_R8  = 8, REG_R9  = 9, REG_R10 = 10, REG_R11 = 11,
    REG_R12 = 12, REG_R13 = 13, REG_R14 = 14, REG_R15 = 15,
};

/* Condition codes */
enum {
    CC_O  = 0x0, CC_NO = 0x1, CC_B  = 0x2, CC_AE = 0x3,
    CC_E  = 0x4, CC_NE = 0x5, CC_BE = 0x6, CC_A  = 0x7,
    CC_S  = 0x8, CC_NS = 0x9, CC_P  = 0xA, CC_NP = 0xB,
    CC_L  = 0xC, CC_GE = 0xD, CC_LE = 0xE, CC_G  = 0xF,
};

typedef struct {
    uint8_t *buf;
    size_t   len;
    size_t   cap;
    int      oom;
} CodeBuf;

static int cb_grow(CodeBuf *c, size_t need);

static inline void cb_u8(CodeBuf *c, uint8_t v) {
    if (c->len + 1 > c->cap && !cb_grow(c, 1)) return;
    c->buf[c->len++] = v;
}

static inline void cb_u16(CodeBuf *c, uint16_t v) {
    if (c->len + 2 > c->cap && !cb_grow(c, 2)) return;
    memcpy(c->buf + c->len, &v, 2);
    c->len += 2;
}

static inline void cb_u32(CodeBuf *c, uint32_t v) {
    if (c->len + 4 > c->cap && !cb_grow(c, 4)) return;
    memcpy(c->buf + c->len, &v, 4);
    c->len += 4;
}

static inline void cb_u64(CodeBuf *c, uint64_t v) {
    if (c->len + 8 > c->cap && !cb_grow(c, 8)) return;
    memcpy(c->buf + c->len, &v, 8);
    c->len += 8;
}

static inline void cb_patch_i32(CodeBuf *c, size_t off, int32_t v) {
    if (!c->oom && off + 4 <= c->len) memcpy(c->buf + off, &v, 4);
}

static inline void cb_patch_rel32(CodeBuf *c, size_t disp_off, size_t target_off) {
    int32_t rel = (int32_t)((intptr_t)target_off - (intptr_t)(disp_off + 4));
    cb_patch_i32(c, disp_off, rel);
}

static inline void emit_rex(CodeBuf *c, int w, int r, int x, int b) {
    uint8_t v = 0x40u | (w ? 8u : 0u) | ((r & 8) ? 4u : 0u) | ((x & 8) ? 2u : 0u) | ((b & 8) ? 1u : 0u);
    if (v != 0x40u) cb_u8(c, v);
}

static inline void emit_rex_always(CodeBuf *c, int w, int r, int x, int b) {
    uint8_t v = 0x40u | (w ? 8u : 0u) | ((r & 8) ? 4u : 0u) | ((x & 8) ? 2u : 0u) | ((b & 8) ? 1u : 0u);
    cb_u8(c, v);
}

static inline void emit_modrm_reg(CodeBuf *c, int reg, int rm) {
    cb_u8(c, (uint8_t)(0xC0u | ((reg & 7) << 3) | (rm & 7)));
}

static inline void emit_modrm_disp(CodeBuf *c, int reg, int base, int32_t disp) {
    int b7 = base & 7;
    if (disp == 0 && b7 != 5) {
        cb_u8(c, (uint8_t)(((reg & 7) << 3) | b7));
        if (b7 == 4) cb_u8(c, 0x24);
    } else if (disp >= -128 && disp <= 127) {
        cb_u8(c, (uint8_t)(0x40u | ((reg & 7) << 3) | b7));
        if (b7 == 4) cb_u8(c, 0x24);
        cb_u8(c, (uint8_t)(int8_t)disp);
    } else {
        cb_u8(c, (uint8_t)(0x80u | ((reg & 7) << 3) | b7));
        if (b7 == 4) cb_u8(c, 0x24);
        cb_u32(c, (uint32_t)disp);
    }
}

static inline void emit_modrm_sib_disp(CodeBuf *c, int reg, int base, int idx, int scale, int32_t disp) {
    int b7 = base & 7;
    uint8_t sib = (uint8_t)(((scale & 3) << 6) | ((idx & 7) << 3) | b7);
    if (disp == 0 && b7 != 5) {
        cb_u8(c, (uint8_t)(((reg & 7) << 3) | 4));
        cb_u8(c, sib);
    } else if (disp >= -128 && disp <= 127) {
        cb_u8(c, (uint8_t)(0x40u | ((reg & 7) << 3) | 4));
        cb_u8(c, sib);
        cb_u8(c, (uint8_t)(int8_t)disp);
    } else {
        cb_u8(c, (uint8_t)(0x80u | ((reg & 7) << 3) | 4));
        cb_u8(c, sib);
        cb_u32(c, (uint32_t)disp);
    }
}

static inline void emit_push(CodeBuf *c, int r) { emit_rex(c, 0, 0, 0, r); cb_u8(c, (uint8_t)(0x50 + (r & 7))); }
static inline void emit_pop(CodeBuf *c, int r)  { emit_rex(c, 0, 0, 0, r); cb_u8(c, (uint8_t)(0x58 + (r & 7))); }
static inline void emit_ret(CodeBuf *c)         { cb_u8(c, 0xC3); }

static inline void emit_mov_rr(CodeBuf *c, int w, int dst, int src) {
    emit_rex(c, w, src, 0, dst); cb_u8(c, 0x89); emit_modrm_reg(c, src, dst);
}

static inline void emit_mov_r_imm32(CodeBuf *c, int dst, uint32_t imm) {
    if (imm == 0) {
        emit_rex(c, 0, dst, 0, dst); cb_u8(c, 0x31); emit_modrm_reg(c, dst, dst);
        return;
    }
    emit_rex(c, 0, 0, 0, dst); cb_u8(c, (uint8_t)(0xB8 + (dst & 7))); cb_u32(c, imm);
}

static inline void emit_mov_r_imm64(CodeBuf *c, int dst, uint64_t imm) {
    if (imm <= 0xFFFFFFFFULL) {
        emit_mov_r_imm32(c, dst, (uint32_t)imm);
        return;
    }
    emit_rex(c, 1, 0, 0, dst); cb_u8(c, (uint8_t)(0xB8 + (dst & 7))); cb_u64(c, imm);
}

static inline void emit_load(CodeBuf *c, int w, int dst, int base, int32_t disp) {
    emit_rex(c, w, dst, 0, base); cb_u8(c, 0x8B); emit_modrm_disp(c, dst, base, disp);
}
static inline void emit_store(CodeBuf *c, int w, int base, int32_t disp, int src) {
    emit_rex(c, w, src, 0, base); cb_u8(c, 0x89); emit_modrm_disp(c, src, base, disp);
}
static inline void emit_store_imm32(CodeBuf *c, int w, int base, int32_t disp, uint32_t imm) {
    emit_rex(c, w, 0, 0, base); cb_u8(c, 0xC7); emit_modrm_disp(c, 0, base, disp); cb_u32(c, imm);
}

static inline void emit_load_sib(CodeBuf *c, int w, int dst, int base, int idx, int scale, int32_t disp) {
    emit_rex(c, w, dst, idx, base); cb_u8(c, 0x8B); emit_modrm_sib_disp(c, dst, base, idx, scale, disp);
}
static inline void emit_store_sib(CodeBuf *c, int w, int base, int idx, int scale, int32_t disp, int src) {
    emit_rex(c, w, src, idx, base); cb_u8(c, 0x89); emit_modrm_sib_disp(c, src, base, idx, scale, disp);
}
static inline void emit_load_u8_sib(CodeBuf *c, int dst, int base, int idx, int scale, int32_t disp) {
    emit_rex(c, 0, dst, idx, base); cb_u8(c, 0x0F); cb_u8(c, 0xB6); emit_modrm_sib_disp(c, dst, base, idx, scale, disp);
}
static inline void emit_load_s8_sib(CodeBuf *c, int w, int dst, int base, int idx, int scale, int32_t disp) {
    emit_rex(c, w, dst, idx, base); cb_u8(c, 0x0F); cb_u8(c, 0xBE); emit_modrm_sib_disp(c, dst, base, idx, scale, disp);
}
static inline void emit_load_u16_sib(CodeBuf *c, int dst, int base, int idx, int scale, int32_t disp) {
    emit_rex(c, 0, dst, idx, base); cb_u8(c, 0x0F); cb_u8(c, 0xB7); emit_modrm_sib_disp(c, dst, base, idx, scale, disp);
}
static inline void emit_load_s16_sib(CodeBuf *c, int w, int dst, int base, int idx, int scale, int32_t disp) {
    emit_rex(c, w, dst, idx, base); cb_u8(c, 0x0F); cb_u8(c, 0xBF); emit_modrm_sib_disp(c, dst, base, idx, scale, disp);
}
static inline void emit_load_s32_sib(CodeBuf *c, int dst, int base, int idx, int scale, int32_t disp) {
    emit_rex(c, 1, dst, idx, base); cb_u8(c, 0x63); emit_modrm_sib_disp(c, dst, base, idx, scale, disp);
}
static inline void emit_store_8_sib(CodeBuf *c, int base, int idx, int scale, int32_t disp, int src) {
    if (src >= 4) emit_rex_always(c, 0, src, idx, base);
    else emit_rex(c, 0, src, idx, base);
    cb_u8(c, 0x88); emit_modrm_sib_disp(c, src, base, idx, scale, disp);
}
static inline void emit_store_16_sib(CodeBuf *c, int base, int idx, int scale, int32_t disp, int src) {
    cb_u8(c, 0x66); emit_rex(c, 0, src, idx, base); cb_u8(c, 0x89); emit_modrm_sib_disp(c, src, base, idx, scale, disp);
}

static inline void emit_lea_disp(CodeBuf *c, int dst, int base, int32_t disp) {
    emit_rex(c, 1, dst, 0, base); cb_u8(c, 0x8D); emit_modrm_disp(c, dst, base, disp);
}
static inline void emit_lea_sib(CodeBuf *c, int dst, int base, int idx, int scale, int32_t disp) {
    emit_rex(c, 1, dst, idx, base); cb_u8(c, 0x8D); emit_modrm_sib_disp(c, dst, base, idx, scale, disp);
}

static inline void emit_alu_rr(CodeBuf *c, int w, uint8_t opcode, int dst, int src) {
    emit_rex(c, w, src, 0, dst); cb_u8(c, opcode); emit_modrm_reg(c, src, dst);
}
static inline void emit_alu_ri(CodeBuf *c, int w, int ext, int dst, int32_t imm) {
    emit_rex(c, w, 0, 0, dst);
    if (imm >= -128 && imm <= 127) {
        cb_u8(c, 0x83); emit_modrm_reg(c, ext, dst); cb_u8(c, (uint8_t)(int8_t)imm);
    } else {
        cb_u8(c, 0x81); emit_modrm_reg(c, ext, dst); cb_u32(c, (uint32_t)imm);
    }
}
static inline void emit_add_ri(CodeBuf *c, int w, int dst, int32_t imm) { emit_alu_ri(c, w, 0, dst, imm); }
static inline void emit_or_ri(CodeBuf *c, int w, int dst, int32_t imm)  { emit_alu_ri(c, w, 1, dst, imm); }
static inline void emit_and_ri(CodeBuf *c, int w, int dst, int32_t imm) { emit_alu_ri(c, w, 4, dst, imm); }
static inline void emit_sub_ri(CodeBuf *c, int w, int dst, int32_t imm) { emit_alu_ri(c, w, 5, dst, imm); }
static inline void emit_xor_ri(CodeBuf *c, int w, int dst, int32_t imm) { emit_alu_ri(c, w, 6, dst, imm); }
static inline void emit_cmp_ri(CodeBuf *c, int w, int dst, int32_t imm) { emit_alu_ri(c, w, 7, dst, imm); }

static inline void emit_test_rr(CodeBuf *c, int w, int a, int b) {
    emit_rex(c, w, b, 0, a); cb_u8(c, 0x85); emit_modrm_reg(c, b, a);
}
static inline void emit_test_ri(CodeBuf *c, int w, int a, uint32_t imm) {
    emit_rex(c, w, 0, 0, a); cb_u8(c, 0xF7); emit_modrm_reg(c, 0, a); cb_u32(c, imm);
}
static inline void emit_imul_rr(CodeBuf *c, int w, int dst, int src) {
    emit_rex(c, w, dst, 0, src); cb_u8(c, 0x0F); cb_u8(c, 0xAF); emit_modrm_reg(c, dst, src);
}
static inline void emit_shift_cl(CodeBuf *c, int w, int ext, int dst) {
    emit_rex(c, w, 0, 0, dst); cb_u8(c, 0xD3); emit_modrm_reg(c, ext, dst);
}
static inline void emit_shift_imm(CodeBuf *c, int w, int ext, int dst, uint8_t amt) {
    emit_rex(c, w, 0, 0, dst); cb_u8(c, 0xC1); emit_modrm_reg(c, ext, dst); cb_u8(c, amt);
}

static inline void emit_setcc(CodeBuf *c, int cc, int dst) {
    if (dst >= 4) emit_rex_always(c, 0, 0, 0, dst);
    cb_u8(c, 0x0F); cb_u8(c, (uint8_t)(0x90 + cc)); emit_modrm_reg(c, 0, dst);
    emit_rex(c, 0, dst, 0, dst); cb_u8(c, 0x0F); cb_u8(c, 0xB6); emit_modrm_reg(c, dst, dst);
}

static inline size_t emit_jmp_rel32(CodeBuf *c) {
    cb_u8(c, 0xE9);
    size_t off = c->len;
    cb_u32(c, 0);
    return off;
}
static inline size_t emit_jcc_rel32(CodeBuf *c, int cc) {
    cb_u8(c, 0x0F); cb_u8(c, (uint8_t)(0x80 + cc));
    size_t off = c->len;
    cb_u32(c, 0);
    return off;
}
static inline size_t emit_call_rel32(CodeBuf *c) {
    cb_u8(c, 0xE8);
    size_t off = c->len;
    cb_u32(c, 0);
    return off;
}
static inline void emit_call_reg(CodeBuf *c, int r) {
    emit_rex(c, 0, 0, 0, r); cb_u8(c, 0xFF); emit_modrm_reg(c, 2, r);
}
static inline void emit_jmp_reg(CodeBuf *c, int r) {
    emit_rex(c, 0, 0, 0, r); cb_u8(c, 0xFF); emit_modrm_reg(c, 4, r);
}
static inline void emit_call_abs(CodeBuf *c, void *target) {
    emit_mov_r_imm64(c, REG_RAX, (uint64_t)(uintptr_t)target);
    emit_call_reg(c, REG_RAX);
}

/* Cross-ABI C call from internal SysV-layout regs (rdi,rsi,rdx,rcx,r8,r9,[rsp+0]); rsp MUST be 16-aligned before call! */
static inline void emit_call_c(CodeBuf *c, void *target, int argc) {
#if NW_OS_WINDOWS
    if (argc >= 7) emit_load(c, 1, REG_R10, REG_RSP, 0);
    emit_sub_ri(c, 1, REG_RSP, 64);
    if (argc >= 7) emit_store(c, 1, REG_RSP, 48, REG_R10);
    if (argc >= 6) emit_store(c, 1, REG_RSP, 40, REG_R9);
    if (argc >= 5) emit_store(c, 1, REG_RSP, 32, REG_R8);
    if (argc >= 4) emit_mov_rr(c, 1, REG_R9, REG_RCX);
    if (argc >= 3) emit_mov_rr(c, 1, REG_R8, REG_RDX);
    if (argc >= 2) emit_mov_rr(c, 1, REG_RDX, REG_RSI);
    if (argc >= 1) emit_mov_rr(c, 1, REG_RCX, REG_RDI);
    emit_call_abs(c, target);
    emit_add_ri(c, 1, REG_RSP, 64);
#else
    (void)argc;
    emit_call_abs(c, target);
#endif
}

/* XMM (SSE2) scalar float/double instructions */
static inline void emit_movd_xmm_r(CodeBuf *c, int w, int xmm, int gpr) {
    cb_u8(c, 0x66); emit_rex(c, w, xmm, 0, gpr); cb_u8(c, 0x0F); cb_u8(c, 0x6E); emit_modrm_reg(c, xmm, gpr);
}
static inline void emit_movd_r_xmm(CodeBuf *c, int w, int gpr, int xmm) {
    cb_u8(c, 0x66); emit_rex(c, w, xmm, 0, gpr); cb_u8(c, 0x0F); cb_u8(c, 0x7E); emit_modrm_reg(c, xmm, gpr);
}
static inline void emit_sse_op(CodeBuf *c, uint8_t pfx, uint8_t op, int dst_xmm, int src_xmm) {
    cb_u8(c, pfx); emit_rex(c, 0, dst_xmm, 0, src_xmm); cb_u8(c, 0x0F); cb_u8(c, op); emit_modrm_reg(c, dst_xmm, src_xmm);
}
static inline void emit_ucomiss(CodeBuf *c, int a, int b) {
    emit_rex(c, 0, a, 0, b); cb_u8(c, 0x0F); cb_u8(c, 0x2E); emit_modrm_reg(c, a, b);
}
static inline void emit_ucomisd(CodeBuf *c, int a, int b) {
    cb_u8(c, 0x66); emit_rex(c, 0, a, 0, b); cb_u8(c, 0x0F); cb_u8(c, 0x2E); emit_modrm_reg(c, a, b);
}
static inline void emit_cvtsi2sf(CodeBuf *c, uint8_t pfx, int w, int dst_xmm, int src_gpr) {
    cb_u8(c, pfx); emit_rex(c, w, dst_xmm, 0, src_gpr); cb_u8(c, 0x0F); cb_u8(c, 0x2A); emit_modrm_reg(c, dst_xmm, src_gpr);
}

#endif /* NW_BACKEND_X64 */
#endif /* NANOWASM_JIT_X64_EMIT_H */
