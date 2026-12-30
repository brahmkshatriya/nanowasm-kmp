#ifndef NANOWASM_JIT_ARM64_EMIT_H
#define NANOWASM_JIT_ARM64_EMIT_H

#include "nw_platform.h"

#if NW_BACKEND_ARM64

#include <stddef.h>
#include <stdint.h>
#include <string.h>

/* AArch64 register numbers (x18 is NEVER used — reserved on Apple platforms!) */
enum {
    A64_X0  = 0,  A64_X1  = 1,  A64_X2  = 2,  A64_X3  = 3,
    A64_X4  = 4,  A64_X5  = 5,  A64_X6  = 6,  A64_X7  = 7,
    A64_X8  = 8,  A64_X9  = 9,  A64_X10 = 10, A64_X11 = 11,
    A64_X12 = 12, A64_X13 = 13, A64_X14 = 14, A64_X15 = 15,
    A64_X16 = 16, A64_X17 = 17,
    A64_X19 = 19, /* pinned: NwVM *vm */
    A64_X20 = 20, /* pinned: uint32_t *gc_sp */
    A64_X21 = 21, /* pinned: uint32_t *fn_gc_base */
    A64_X22 = 22, /* pinned: uint8_t *gc_base */
    A64_X23 = 23, A64_X24 = 24, A64_X25 = 25, A64_X26 = 26,
    A64_X27 = 27, A64_X28 = 28,
    A64_FP  = 29,
    A64_LR  = 30,
    A64_SP  = 31,
    A64_ZR  = 31,
};

#define A64_VM       A64_X19
#define A64_GC_SP    A64_X20
#define A64_GC_BASE  A64_X21
#define A64_HEAP     A64_X22

/* AArch64 condition codes */
enum {
    A64_EQ = 0x0, A64_NE = 0x1, A64_CS = 0x2, A64_CC = 0x3,
    A64_MI = 0x4, A64_PL = 0x5, A64_VS = 0x6, A64_VC = 0x7,
    A64_HI = 0x8, A64_LS = 0x9, A64_GE = 0xA, A64_LT = 0xB,
    A64_GT = 0xC, A64_LE = 0xD, A64_AL = 0xE,
};
#define A64_HS A64_CS
#define A64_LO A64_CC

typedef struct {
    uint32_t *buf;
    size_t    len; /* count of 32-bit instructions */
    size_t    cap;
    int       oom;
} A64Buf;

static int a64_grow(A64Buf *c, size_t need);

static inline void a64_emit(A64Buf *c, uint32_t insn) {
    if (c->len + 1 > c->cap && !a64_grow(c, 1)) return;
    c->buf[c->len++] = insn;
}

static inline void a64_patch_b(A64Buf *c, size_t idx, size_t target_idx) {
    if (c->oom || idx >= c->len) return;
    int32_t rel = (int32_t)((intptr_t)target_idx - (intptr_t)idx);
    uint32_t op = c->buf[idx] & 0xFC000000u;
    c->buf[idx] = op | ((uint32_t)rel & 0x03FFFFFFu);
}

static inline void a64_patch_b19(A64Buf *c, size_t idx, size_t target_idx) {
    if (c->oom || idx >= c->len) return;
    int32_t rel = (int32_t)((intptr_t)target_idx - (intptr_t)idx);
    c->buf[idx] = (c->buf[idx] & ~0x00FFFFE0u) | (((uint32_t)rel & 0x7FFFFu) << 5);
}

static inline void a64_patch_adr(A64Buf *c, size_t idx, size_t target_idx) {
    if (c->oom || idx >= c->len) return;
    int32_t bytes = (int32_t)(((intptr_t)target_idx - (intptr_t)idx) * 4);
    uint32_t rd = c->buf[idx] & 0x1Fu;
    c->buf[idx] = 0x10000000u | (((uint32_t)bytes & 3u) << 29) | ((((uint32_t)bytes >> 2) & 0x7FFFFu) << 5) | rd;
}

/* ---------- Data Movement & Immediates ---------- */

static inline void a64_movz(A64Buf *c, int sf, int rd, uint16_t imm16, int hw) {
    a64_emit(c, ((uint32_t)sf << 31) | 0x52800000u | ((uint32_t)hw << 21) | ((uint32_t)imm16 << 5) | (uint32_t)rd);
}
static inline void a64_movk(A64Buf *c, int sf, int rd, uint16_t imm16, int hw) {
    a64_emit(c, ((uint32_t)sf << 31) | 0x72800000u | ((uint32_t)hw << 21) | ((uint32_t)imm16 << 5) | (uint32_t)rd);
}

static inline void a64_mov_imm32(A64Buf *c, int rd, uint32_t v) {
    a64_movz(c, 0, rd, (uint16_t)(v & 0xFFFFu), 0);
    if (v >> 16) a64_movk(c, 0, rd, (uint16_t)(v >> 16), 1);
}

static inline void a64_mov_imm64(A64Buf *c, int rd, uint64_t v) {
    if (v <= 0xFFFFFFFFULL) { a64_mov_imm32(c, rd, (uint32_t)v); return; }
    int started = 0;
    for (int hw = 0; hw < 4; hw++) {
        uint16_t part = (uint16_t)((v >> (hw * 16)) & 0xFFFFu);
        if (part == 0 && started) continue;
        if (!started) { a64_movz(c, 1, rd, part, hw); started = 1; }
        else a64_movk(c, 1, rd, part, hw);
    }
    if (!started) a64_movz(c, 1, rd, 0, 0);
}

static inline void a64_mov_rr(A64Buf *c, int sf, int rd, int rm) {
    if (rd == rm && sf) return;
    a64_emit(c, ((uint32_t)sf << 31) | 0x2A0003E0u | ((uint32_t)rm << 16) | (uint32_t)rd);
}

static inline void a64_mov_sp(A64Buf *c, int rd, int rn) {
    a64_emit(c, 0x91000000u | ((uint32_t)rn << 5) | (uint32_t)rd);
}

/* ---------- Arithmetic & Logic ---------- */

static inline void a64_add_imm(A64Buf *c, int sf, int rd, int rn, uint32_t imm12) {
    a64_emit(c, ((uint32_t)sf << 31) | 0x11000000u | ((imm12 & 0xFFFu) << 10) | ((uint32_t)rn << 5) | (uint32_t)rd);
}
static inline void a64_sub_imm(A64Buf *c, int sf, int rd, int rn, uint32_t imm12) {
    a64_emit(c, ((uint32_t)sf << 31) | 0x51000000u | ((imm12 & 0xFFFu) << 10) | ((uint32_t)rn << 5) | (uint32_t)rd);
}
static inline void a64_subs_imm(A64Buf *c, int sf, int rd, int rn, uint32_t imm12) {
    a64_emit(c, ((uint32_t)sf << 31) | 0x71000000u | ((imm12 & 0xFFFu) << 10) | ((uint32_t)rn << 5) | (uint32_t)rd);
}

static inline void a64_add_rr(A64Buf *c, int sf, int rd, int rn, int rm) {
    a64_emit(c, ((uint32_t)sf << 31) | 0x0B000000u | ((uint32_t)rm << 16) | ((uint32_t)rn << 5) | (uint32_t)rd);
}
static inline void a64_add_rr_lsl(A64Buf *c, int sf, int rd, int rn, int rm, uint32_t shift) {
    a64_emit(c, ((uint32_t)sf << 31) | 0x0B000000u | ((uint32_t)rm << 16) | ((shift & 63u) << 10) | ((uint32_t)rn << 5) | (uint32_t)rd);
}
static inline void a64_sub_rr(A64Buf *c, int sf, int rd, int rn, int rm) {
    a64_emit(c, ((uint32_t)sf << 31) | 0x4B000000u | ((uint32_t)rm << 16) | ((uint32_t)rn << 5) | (uint32_t)rd);
}
static inline void a64_cmp_rr(A64Buf *c, int sf, int rn, int rm) {
    a64_emit(c, ((uint32_t)sf << 31) | 0x6B000000u | ((uint32_t)rm << 16) | ((uint32_t)rn << 5) | A64_ZR);
}
static inline void a64_add_ext(A64Buf *c, int sf, int rd, int rn, int rm) {
    a64_emit(c, ((uint32_t)sf << 31) | 0x0B206000u | ((uint32_t)rm << 16) | ((uint32_t)rn << 5) | (uint32_t)rd);
}
static inline void a64_sub_ext(A64Buf *c, int sf, int rd, int rn, int rm) {
    a64_emit(c, ((uint32_t)sf << 31) | 0x4B206000u | ((uint32_t)rm << 16) | ((uint32_t)rn << 5) | (uint32_t)rd);
}
static inline void a64_cmp_sp(A64Buf *c, int rm) {
    a64_emit(c, 0xEB206000u | ((uint32_t)rm << 16) | (A64_SP << 5) | A64_ZR);
}

static inline void a64_and_rr(A64Buf *c, int sf, int rd, int rn, int rm) {
    a64_emit(c, ((uint32_t)sf << 31) | 0x0A000000u | ((uint32_t)rm << 16) | ((uint32_t)rn << 5) | (uint32_t)rd);
}
static inline void a64_orr_rr(A64Buf *c, int sf, int rd, int rn, int rm) {
    a64_emit(c, ((uint32_t)sf << 31) | 0x2A000000u | ((uint32_t)rm << 16) | ((uint32_t)rn << 5) | (uint32_t)rd);
}
static inline void a64_eor_rr(A64Buf *c, int sf, int rd, int rn, int rm) {
    a64_emit(c, ((uint32_t)sf << 31) | 0x4A000000u | ((uint32_t)rm << 16) | ((uint32_t)rn << 5) | (uint32_t)rd);
}
static inline void a64_tst_rr(A64Buf *c, int sf, int rn, int rm) {
    a64_emit(c, ((uint32_t)sf << 31) | 0x6A000000u | ((uint32_t)rm << 16) | ((uint32_t)rn << 5) | A64_ZR);
}

static inline void a64_mul(A64Buf *c, int sf, int rd, int rn, int rm) {
    a64_emit(c, ((uint32_t)sf << 31) | 0x1B007C00u | ((uint32_t)rm << 16) | ((uint32_t)rn << 5) | (uint32_t)rd);
}
static inline void a64_msub(A64Buf *c, int sf, int rd, int rn, int rm, int ra) {
    a64_emit(c, ((uint32_t)sf << 31) | 0x1B008000u | ((uint32_t)rm << 16) | ((uint32_t)ra << 10) | ((uint32_t)rn << 5) | (uint32_t)rd);
}
static inline void a64_udiv(A64Buf *c, int sf, int rd, int rn, int rm) {
    a64_emit(c, ((uint32_t)sf << 31) | 0x1AC00800u | ((uint32_t)rm << 16) | ((uint32_t)rn << 5) | (uint32_t)rd);
}
static inline void a64_sdiv(A64Buf *c, int sf, int rd, int rn, int rm) {
    a64_emit(c, ((uint32_t)sf << 31) | 0x1AC00C00u | ((uint32_t)rm << 16) | ((uint32_t)rn << 5) | (uint32_t)rd);
}

static inline void a64_lslv(A64Buf *c, int sf, int rd, int rn, int rm) {
    a64_emit(c, ((uint32_t)sf << 31) | 0x1AC02000u | ((uint32_t)rm << 16) | ((uint32_t)rn << 5) | (uint32_t)rd);
}
static inline void a64_lsrv(A64Buf *c, int sf, int rd, int rn, int rm) {
    a64_emit(c, ((uint32_t)sf << 31) | 0x1AC02400u | ((uint32_t)rm << 16) | ((uint32_t)rn << 5) | (uint32_t)rd);
}
static inline void a64_asrv(A64Buf *c, int sf, int rd, int rn, int rm) {
    a64_emit(c, ((uint32_t)sf << 31) | 0x1AC02800u | ((uint32_t)rm << 16) | ((uint32_t)rn << 5) | (uint32_t)rd);
}
static inline void a64_rorv(A64Buf *c, int sf, int rd, int rn, int rm) {
    a64_emit(c, ((uint32_t)sf << 31) | 0x1AC02C00u | ((uint32_t)rm << 16) | ((uint32_t)rn << 5) | (uint32_t)rd);
}

static inline void a64_lsl_imm(A64Buf *c, int sf, int rd, int rn, uint32_t n) {
    uint32_t bits = sf ? 64u : 32u;
    n &= (bits - 1u);
    if (n == 0) { a64_mov_rr(c, sf, rd, rn); return; }
    uint32_t immr = (bits - n) & (bits - 1u);
    uint32_t imms = (bits - 1u) - n;
    a64_emit(c, ((uint32_t)sf << 31) | 0x53000000u | ((uint32_t)sf << 22) | (immr << 16) | (imms << 10) | ((uint32_t)rn << 5) | (uint32_t)rd);
}
static inline void a64_lsr_imm(A64Buf *c, int sf, int rd, int rn, uint32_t n) {
    uint32_t mask = sf ? 63u : 31u;
    n &= mask;
    a64_emit(c, ((uint32_t)sf << 31) | 0x53000000u | ((uint32_t)sf << 22) | (n << 16) | (mask << 10) | ((uint32_t)rn << 5) | (uint32_t)rd);
}
static inline void a64_asr_imm(A64Buf *c, int sf, int rd, int rn, uint32_t n) {
    uint32_t mask = sf ? 63u : 31u;
    n &= mask;
    a64_emit(c, ((uint32_t)sf << 31) | 0x13000000u | ((uint32_t)sf << 22) | (n << 16) | (mask << 10) | ((uint32_t)rn << 5) | (uint32_t)rd);
}
static inline void a64_sxtb(A64Buf *c, int sf, int rd, int rn) {
    a64_emit(c, ((uint32_t)sf << 31) | 0x13001C00u | ((uint32_t)sf << 22) | ((uint32_t)rn << 5) | (uint32_t)rd);
}
static inline void a64_sxth(A64Buf *c, int sf, int rd, int rn) {
    a64_emit(c, ((uint32_t)sf << 31) | 0x13003C00u | ((uint32_t)sf << 22) | ((uint32_t)rn << 5) | (uint32_t)rd);
}
static inline void a64_sxtw(A64Buf *c, int rd, int rn) {
    a64_emit(c, 0x93407C00u | ((uint32_t)rn << 5) | (uint32_t)rd);
}
static inline void a64_clz(A64Buf *c, int sf, int rd, int rn) {
    a64_emit(c, ((uint32_t)sf << 31) | 0x5AC01000u | ((uint32_t)rn << 5) | (uint32_t)rd);
}

static inline void a64_csel(A64Buf *c, int sf, int rd, int rn, int rm, int cond) {
    a64_emit(c, ((uint32_t)sf << 31) | 0x1A800000u | ((uint32_t)rm << 16) | ((uint32_t)cond << 12) | ((uint32_t)rn << 5) | (uint32_t)rd);
}
static inline void a64_cset(A64Buf *c, int rd, int cond) {
    a64_emit(c, 0x1A9F07E0u | ((uint32_t)(cond ^ 1) << 12) | (uint32_t)rd);
}

/* ---------- Memory Load / Store (Handles Arbitrary Signed Offsets!) ---------- */

static inline void a64_add_signed(A64Buf *c, int rd, int rn, int32_t off) {
    if (off == 0) {
        if (rd != rn) a64_mov_rr(c, 1, rd, rn);
    } else if (off > 0 && off <= 4095) {
        a64_add_imm(c, 1, rd, rn, (uint32_t)off);
    } else if (off < 0 && -off <= 4095) {
        a64_sub_imm(c, 1, rd, rn, (uint32_t)(-off));
    } else if (off > 0) {
        a64_mov_imm32(c, A64_X17, (uint32_t)off);
        a64_add_ext(c, 1, rd, rn, A64_X17);
    } else {
        a64_mov_imm32(c, A64_X17, (uint32_t)(-off));
        a64_sub_ext(c, 1, rd, rn, A64_X17);
    }
}

static inline void a64_ldr(A64Buf *c, int sf, int rt, int rn, int32_t off) {
    int32_t scale = sf ? 8 : 4;
    if (off >= 0 && (off & (scale - 1)) == 0 && (off / scale) < 4096) {
        uint32_t base = sf ? 0xF9400000u : 0xB9400000u;
        a64_emit(c, base | (((uint32_t)(off / scale) & 0xFFFu) << 10) | ((uint32_t)rn << 5) | (uint32_t)rt);
    } else if (off >= -256 && off <= 255) {
        uint32_t base = sf ? 0xF8400000u : 0xB8400000u;
        a64_emit(c, base | (((uint32_t)off & 0x1FFu) << 12) | ((uint32_t)rn << 5) | (uint32_t)rt);
    } else {
        a64_add_signed(c, A64_X17, rn, off);
        uint32_t base = sf ? 0xF9400000u : 0xB9400000u;
        a64_emit(c, base | (A64_X17 << 5) | (uint32_t)rt);
    }
}

static inline void a64_str(A64Buf *c, int sf, int rt, int rn, int32_t off) {
    int32_t scale = sf ? 8 : 4;
    if (off >= 0 && (off & (scale - 1)) == 0 && (off / scale) < 4096) {
        uint32_t base = sf ? 0xF9000000u : 0xB9000000u;
        a64_emit(c, base | (((uint32_t)(off / scale) & 0xFFFu) << 10) | ((uint32_t)rn << 5) | (uint32_t)rt);
    } else if (off >= -256 && off <= 255) {
        uint32_t base = sf ? 0xF8000000u : 0xB8000000u;
        a64_emit(c, base | (((uint32_t)off & 0x1FFu) << 12) | ((uint32_t)rn << 5) | (uint32_t)rt);
    } else {
        a64_add_signed(c, A64_X17, rn, off);
        uint32_t base = sf ? 0xF9000000u : 0xB9000000u;
        a64_emit(c, base | (A64_X17 << 5) | (uint32_t)rt);
    }
}

static inline void a64_ldr_idx(A64Buf *c, int sf, int rt, int rn, int rm, int scaled) {
    uint32_t base = sf ? 0xF8606800u : 0xB8606800u;
    a64_emit(c, base | (scaled ? 0x1000u : 0u) | ((uint32_t)rm << 16) | ((uint32_t)rn << 5) | (uint32_t)rt);
}
static inline void a64_str_idx(A64Buf *c, int sf, int rt, int rn, int rm, int scaled) {
    uint32_t base = sf ? 0xF8206800u : 0xB8206800u;
    a64_emit(c, base | (scaled ? 0x1000u : 0u) | ((uint32_t)rm << 16) | ((uint32_t)rn << 5) | (uint32_t)rt);
}

static inline void a64_ldrb(A64Buf *c, int rt, int rn, uint32_t off)  { a64_emit(c, 0x39400000u | ((off & 0xFFFu) << 10) | ((uint32_t)rn << 5) | (uint32_t)rt); }
static inline void a64_ldrsb(A64Buf *c, int sf, int rt, int rn, uint32_t off) { a64_emit(c, (sf ? 0x39800000u : 0x39C00000u) | ((off & 0xFFFu) << 10) | ((uint32_t)rn << 5) | (uint32_t)rt); }
static inline void a64_ldrh(A64Buf *c, int rt, int rn, uint32_t off)  { a64_emit(c, 0x79400000u | (((off >> 1) & 0xFFFu) << 10) | ((uint32_t)rn << 5) | (uint32_t)rt); }
static inline void a64_ldrsh(A64Buf *c, int sf, int rt, int rn, uint32_t off) { a64_emit(c, (sf ? 0x79800000u : 0x79C00000u) | (((off >> 1) & 0xFFFu) << 10) | ((uint32_t)rn << 5) | (uint32_t)rt); }
static inline void a64_ldrsw(A64Buf *c, int rt, int rn, uint32_t off) { a64_emit(c, 0xB9800000u | (((off >> 2) & 0xFFFu) << 10) | ((uint32_t)rn << 5) | (uint32_t)rt); }
static inline void a64_strb(A64Buf *c, int rt, int rn, uint32_t off)  { a64_emit(c, 0x39000000u | ((off & 0xFFFu) << 10) | ((uint32_t)rn << 5) | (uint32_t)rt); }
static inline void a64_strh(A64Buf *c, int rt, int rn, uint32_t off)  { a64_emit(c, 0x79000000u | (((off >> 1) & 0xFFFu) << 10) | ((uint32_t)rn << 5) | (uint32_t)rt); }

static inline void a64_stp_pre(A64Buf *c, int rt1, int rt2, int rn, int32_t off) {
    a64_emit(c, 0xA9800000u | (((uint32_t)(off / 8) & 0x7Fu) << 15) | ((uint32_t)rt2 << 10) | ((uint32_t)rn << 5) | (uint32_t)rt1);
}
static inline void a64_ldp_post(A64Buf *c, int rt1, int rt2, int rn, int32_t off) {
    a64_emit(c, 0xA8C00000u | (((uint32_t)(off / 8) & 0x7Fu) << 15) | ((uint32_t)rt2 << 10) | ((uint32_t)rn << 5) | (uint32_t)rt1);
}
static inline void a64_stp_d_pre(A64Buf *c, int vt1, int vt2, int rn, int32_t off) {
    a64_emit(c, 0x6D800000u | (((uint32_t)(off / 8) & 0x7Fu) << 15) | ((uint32_t)vt2 << 10) | ((uint32_t)rn << 5) | (uint32_t)vt1);
}
static inline void a64_ldp_d_post(A64Buf *c, int vt1, int vt2, int rn, int32_t off) {
    a64_emit(c, 0x6CC00000u | (((uint32_t)(off / 8) & 0x7Fu) << 15) | ((uint32_t)vt2 << 10) | ((uint32_t)rn << 5) | (uint32_t)vt1);
}

/* ---------- Branches ---------- */

static inline size_t a64_b(A64Buf *c)  { size_t i = c->len; a64_emit(c, 0x14000000u); return i; }
static inline size_t a64_bl(A64Buf *c) { size_t i = c->len; a64_emit(c, 0x94000000u); return i; }
static inline size_t a64_bcond(A64Buf *c, int cond) { size_t i = c->len; a64_emit(c, 0x54000000u | (uint32_t)cond); return i; }
static inline size_t a64_cbz(A64Buf *c, int sf, int rt)  { size_t i = c->len; a64_emit(c, ((uint32_t)sf << 31) | 0x34000000u | (uint32_t)rt); return i; }
static inline size_t a64_cbnz(A64Buf *c, int sf, int rt) { size_t i = c->len; a64_emit(c, ((uint32_t)sf << 31) | 0x35000000u | (uint32_t)rt); return i; }
static inline size_t a64_adr(A64Buf *c, int rd) { size_t i = c->len; a64_emit(c, 0x10000000u | (uint32_t)rd); return i; }
static inline void   a64_br(A64Buf *c, int rn)  { a64_emit(c, 0xD61F0000u | ((uint32_t)rn << 5)); }
static inline void   a64_blr(A64Buf *c, int rn) { a64_emit(c, 0xD63F0000u | ((uint32_t)rn << 5)); }
static inline void   a64_ret(A64Buf *c)         { a64_emit(c, 0xD65F03C0u); }

/* Long conditional branch (always ±128 MiB range): B.!cond +2; B rel26 */
static inline size_t a64_bcond_long(A64Buf *c, int cond) {
    a64_emit(c, 0x54000040u | (uint32_t)(cond ^ 1)); /* skip next 1 insn (+2 insns from here) */
    return a64_b(c);
}

static inline void a64_call_abs(A64Buf *c, void *fn) {
    a64_mov_imm64(c, A64_X17, (uint64_t)(uintptr_t)fn);
    a64_blr(c, A64_X17);
}

/* ---------- Scalar Floating-Point ---------- */

static inline void a64_fmov_to_fp(A64Buf *c, int is64, int vd, int rn) {
    a64_emit(c, (is64 ? 0x9E670000u : 0x1E270000u) | ((uint32_t)rn << 5) | (uint32_t)vd);
}
static inline void a64_fmov_from_fp(A64Buf *c, int is64, int rd, int vn) {
    a64_emit(c, (is64 ? 0x9E660000u : 0x1E260000u) | ((uint32_t)vn << 5) | (uint32_t)rd);
}
static inline void a64_fadd(A64Buf *c, int is64, int vd, int vn, int vm) {
    a64_emit(c, (is64 ? 0x1E602800u : 0x1E202800u) | ((uint32_t)vm << 16) | ((uint32_t)vn << 5) | (uint32_t)vd);
}
static inline void a64_fsub(A64Buf *c, int is64, int vd, int vn, int vm) {
    a64_emit(c, (is64 ? 0x1E603800u : 0x1E203800u) | ((uint32_t)vm << 16) | ((uint32_t)vn << 5) | (uint32_t)vd);
}
static inline void a64_fmul(A64Buf *c, int is64, int vd, int vn, int vm) {
    a64_emit(c, (is64 ? 0x1E600800u : 0x1E200800u) | ((uint32_t)vm << 16) | ((uint32_t)vn << 5) | (uint32_t)vd);
}
static inline void a64_fdiv(A64Buf *c, int is64, int vd, int vn, int vm) {
    a64_emit(c, (is64 ? 0x1E601800u : 0x1E201800u) | ((uint32_t)vm << 16) | ((uint32_t)vn << 5) | (uint32_t)vd);
}
static inline void a64_fsqrt(A64Buf *c, int is64, int vd, int vn) {
    a64_emit(c, (is64 ? 0x1E61C000u : 0x1E21C000u) | ((uint32_t)vn << 5) | (uint32_t)vd);
}
static inline void a64_fcmp(A64Buf *c, int is64, int vn, int vm) {
    a64_emit(c, (is64 ? 0x1E602000u : 0x1E202000u) | ((uint32_t)vm << 16) | ((uint32_t)vn << 5));
}
static inline void a64_scvtf(A64Buf *c, int is64, int sf, int vd, int rn) {
    a64_emit(c, ((uint32_t)sf << 31) | (is64 ? 0x1E620000u : 0x1E220000u) | ((uint32_t)rn << 5) | (uint32_t)vd);
}
static inline void a64_ucvtf(A64Buf *c, int is64, int sf, int vd, int rn) {
    a64_emit(c, ((uint32_t)sf << 31) | (is64 ? 0x1E630000u : 0x1E230000u) | ((uint32_t)rn << 5) | (uint32_t)vd);
}
static inline void a64_fcvt_s_d(A64Buf *c, int vd, int vn) {
    a64_emit(c, 0x1E624000u | ((uint32_t)vn << 5) | (uint32_t)vd);
}
static inline void a64_fcvt_d_s(A64Buf *c, int vd, int vn) {
    a64_emit(c, 0x1E22C000u | ((uint32_t)vn << 5) | (uint32_t)vd);
}

#endif /* NW_BACKEND_ARM64 */
#endif /* NANOWASM_JIT_ARM64_EMIT_H */
