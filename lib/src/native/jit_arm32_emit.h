#ifndef NANOWASM_JIT_ARM32_EMIT_H
#define NANOWASM_JIT_ARM32_EMIT_H

#include "nw_platform.h"

#if NW_BACKEND_ARM32

#include <stddef.h>
#include <stdint.h>
#include <string.h>

/* ARMv7-A (A32) register numbers (baseline ARMv7-A + VFPv3-D16) */
enum {
    A32_R0  = 0,  /* accumulator lo / arg0 / ret lo */
    A32_R1  = 1,  /* accumulator hi / arg1 / ret hi */
    A32_R2  = 2,  /* scratch / arg2 */
    A32_R3  = 3,  /* scratch / arg3 */
    A32_R4  = 4,  /* pinned: NwVM *vm */
    A32_R5  = 5,  /* pinned: uint32_t *gc_sp */
    A32_R6  = 6,  /* pinned: uint32_t *fn_gc_base */
    A32_R7  = 7,  /* pinned: uint8_t *gc_base */
    A32_R8  = 8,  /* scratch (callee-saved across C calls) */
    A32_R9  = 9,  /* scratch (callee-saved across C calls) */
    A32_R10 = 10, /* scratch (callee-saved across C calls) */
    A32_FP  = 11, /* Frame Pointer */
    A32_IP  = 12, /* Intra-procedure scratch / emitter temp */
    A32_SP  = 13, /* Stack Pointer (always 8-byte aligned at calls) */
    A32_LR  = 14, /* Link Register */
    A32_PC  = 15, /* Program Counter (reads as current_addr + 8 in A32) */
};

#define A32_VM       A32_R4
#define A32_GC_SP    A32_R5
#define A32_GC_BASE  A32_R6
#define A32_HEAP     A32_R7

/* A32 condition codes (bits [31:28]) */
enum {
    A32_EQ = 0x0, A32_NE = 0x1, A32_CS = 0x2, A32_CC = 0x3,
    A32_MI = 0x4, A32_PL = 0x5, A32_VS = 0x6, A32_VC = 0x7,
    A32_HI = 0x8, A32_LS = 0x9, A32_GE = 0xA, A32_LT = 0xB,
    A32_GT = 0xC, A32_LE = 0xD, A32_AL = 0xE,
};
#define A32_HS A32_CS
#define A32_LO A32_CC

typedef struct {
    uint32_t *buf;
    size_t    len; /* count of 32-bit A32 instructions */
    size_t    cap;
    int       oom;
} A32Buf;

static int a32_grow(A32Buf *c, size_t need);

static inline void a32_emit(A32Buf *c, uint32_t insn) {
    if (c->len + 1 > c->cap && !a32_grow(c, 1)) return;
    c->buf[c->len++] = insn;
}

/* Patch any A32 B, BL, or B<cond> instruction (±32 MiB range, PC = idx + 2) */
static inline void a32_patch_b(A32Buf *c, size_t idx, size_t target_idx) {
    if (c->oom || idx >= c->len) return;
    int32_t rel = (int32_t)((intptr_t)target_idx - (intptr_t)idx) - 2;
    c->buf[idx] = (c->buf[idx] & 0xFF000000u) | ((uint32_t)rel & 0x00FFFFFFu);
}

/* Patch forward PC-relative ADD rd, pc, #(words*4) (0 <= words <= 255 -> 0..1020 bytes) */
static inline void a32_patch_adr_fwd(A32Buf *c, size_t idx, size_t target_idx) {
    if (c->oom || idx >= c->len) return;
    int32_t words = (int32_t)((intptr_t)target_idx - (intptr_t)idx) - 2;
    if (words < 0 || words > 255) { c->oom = 1; return; }
    uint32_t rd = (c->buf[idx] >> 12) & 0xFu;
    /* ADD rd, pc, #(words ROR 30) == #(words * 4): rot=15 (0xF), imm8=words */
    c->buf[idx] = 0xE28F0F00u | (rd << 12) | ((uint32_t)words & 0xFFu);
}

/* ---------- Data Movement & Immediates ---------- */

static inline uint32_t a32_encode_movw(int rd, uint16_t imm16) {
    return 0xE3000000u | (((uint32_t)imm16 & 0xF000u) << 4) | ((uint32_t)rd << 12) | ((uint32_t)imm16 & 0x0FFFu);
}

static inline uint32_t a32_encode_movt(int rd, uint16_t imm16) {
    return 0xE3400000u | (((uint32_t)imm16 & 0xF000u) << 4) | ((uint32_t)rd << 12) | ((uint32_t)imm16 & 0x0FFFu);
}

static inline void a32_movw(A32Buf *c, int rd, uint16_t imm16) { a32_emit(c, a32_encode_movw(rd, imm16)); }
static inline void a32_movt(A32Buf *c, int rd, uint16_t imm16) { a32_emit(c, a32_encode_movt(rd, imm16)); }

static inline void a32_mov_imm8_cc(A32Buf *c, int cond, int rd, uint8_t imm8) {
    a32_emit(c, ((uint32_t)cond << 28) | 0x03A00000u | ((uint32_t)rd << 12) | (uint32_t)imm8);
}

static inline void a32_mov_imm32(A32Buf *c, int rd, uint32_t v) {
    if (v <= 0xFFu) {
        a32_mov_imm8_cc(c, A32_AL, rd, (uint8_t)v);
    } else if (v <= 0xFFFFu) {
        a32_movw(c, rd, (uint16_t)v);
    } else {
        a32_movw(c, rd, (uint16_t)(v & 0xFFFFu));
        a32_movt(c, rd, (uint16_t)(v >> 16));
    }
}

static inline void a32_mov_imm64(A32Buf *c, int r_lo, int r_hi, uint64_t v) {
    a32_mov_imm32(c, r_lo, (uint32_t)v);
    a32_mov_imm32(c, r_hi, (uint32_t)(v >> 32));
}

static inline void a32_mov_rr_cc(A32Buf *c, int cond, int rd, int rm) {
    if (cond == A32_AL && rd == rm) return;
    a32_emit(c, ((uint32_t)cond << 28) | 0x01A00000u | ((uint32_t)rd << 12) | (uint32_t)rm);
}

static inline void a32_mov_rr(A32Buf *c, int rd, int rm) {
    a32_mov_rr_cc(c, A32_AL, rd, rm);
}

static inline void a32_cset(A32Buf *c, int rd, int cond) {
    a32_mov_imm8_cc(c, A32_AL, rd, 0);
    a32_mov_imm8_cc(c, cond, rd, 1);
}

/* ---------- Arithmetic & Logic ---------- */

static inline void a32_add_rr(A32Buf *c, int rd, int rn, int rm) {
    a32_emit(c, 0xE0800000u | ((uint32_t)rn << 16) | ((uint32_t)rd << 12) | (uint32_t)rm);
}
static inline void a32_adds_rr(A32Buf *c, int rd, int rn, int rm) {
    a32_emit(c, 0xE0900000u | ((uint32_t)rn << 16) | ((uint32_t)rd << 12) | (uint32_t)rm);
}
static inline void a32_adc_rr(A32Buf *c, int rd, int rn, int rm) {
    a32_emit(c, 0xE0A00000u | ((uint32_t)rn << 16) | ((uint32_t)rd << 12) | (uint32_t)rm);
}
static inline void a32_add_rr_lsl(A32Buf *c, int rd, int rn, int rm, uint32_t sh) {
    a32_emit(c, 0xE0800000u | ((uint32_t)rn << 16) | ((uint32_t)rd << 12) | ((sh & 31u) << 7) | (uint32_t)rm);
}
static inline void a32_sub_rr(A32Buf *c, int rd, int rn, int rm) {
    a32_emit(c, 0xE0400000u | ((uint32_t)rn << 16) | ((uint32_t)rd << 12) | (uint32_t)rm);
}
static inline void a32_subs_rr(A32Buf *c, int rd, int rn, int rm) {
    a32_emit(c, 0xE0500000u | ((uint32_t)rn << 16) | ((uint32_t)rd << 12) | (uint32_t)rm);
}
static inline void a32_sbc_rr(A32Buf *c, int rd, int rn, int rm) {
    a32_emit(c, 0xE0C00000u | ((uint32_t)rn << 16) | ((uint32_t)rd << 12) | (uint32_t)rm);
}
static inline void a32_sbcs_rr(A32Buf *c, int rd, int rn, int rm) {
    a32_emit(c, 0xE0D00000u | ((uint32_t)rn << 16) | ((uint32_t)rd << 12) | (uint32_t)rm);
}

static inline void a32_add_imm8(A32Buf *c, int rd, int rn, uint8_t imm8) {
    a32_emit(c, 0xE2800000u | ((uint32_t)rn << 16) | ((uint32_t)rd << 12) | (uint32_t)imm8);
}
static inline void a32_adds_imm8(A32Buf *c, int rd, int rn, uint8_t imm8) {
    a32_emit(c, 0xE2900000u | ((uint32_t)rn << 16) | ((uint32_t)rd << 12) | (uint32_t)imm8);
}
static inline void a32_adc_imm8(A32Buf *c, int rd, int rn, uint8_t imm8) {
    a32_emit(c, 0xE2A00000u | ((uint32_t)rn << 16) | ((uint32_t)rd << 12) | (uint32_t)imm8);
}
static inline void a32_sub_imm8(A32Buf *c, int rd, int rn, uint8_t imm8) {
    a32_emit(c, 0xE2400000u | ((uint32_t)rn << 16) | ((uint32_t)rd << 12) | (uint32_t)imm8);
}
static inline void a32_subs_imm8(A32Buf *c, int rd, int rn, uint8_t imm8) {
    a32_emit(c, 0xE2500000u | ((uint32_t)rn << 16) | ((uint32_t)rd << 12) | (uint32_t)imm8);
}
static inline void a32_rsb_imm8(A32Buf *c, int rd, int rn, uint8_t imm8) {
    a32_emit(c, 0xE2600000u | ((uint32_t)rn << 16) | ((uint32_t)rd << 12) | (uint32_t)imm8);
}

static inline void a32_and_rr(A32Buf *c, int rd, int rn, int rm) {
    a32_emit(c, 0xE0000000u | ((uint32_t)rn << 16) | ((uint32_t)rd << 12) | (uint32_t)rm);
}
static inline void a32_and_imm8(A32Buf *c, int rd, int rn, uint8_t imm8) {
    a32_emit(c, 0xE2000000u | ((uint32_t)rn << 16) | ((uint32_t)rd << 12) | (uint32_t)imm8);
}
static inline void a32_orr_rr(A32Buf *c, int rd, int rn, int rm) {
    a32_emit(c, 0xE1800000u | ((uint32_t)rn << 16) | ((uint32_t)rd << 12) | (uint32_t)rm);
}
static inline void a32_orrs_rr(A32Buf *c, int rd, int rn, int rm) {
    a32_emit(c, 0xE1900000u | ((uint32_t)rn << 16) | ((uint32_t)rd << 12) | (uint32_t)rm);
}
static inline void a32_orr_imm8(A32Buf *c, int rd, int rn, uint8_t imm8) {
    a32_emit(c, 0xE3800000u | ((uint32_t)rn << 16) | ((uint32_t)rd << 12) | (uint32_t)imm8);
}
static inline void a32_eor_rr(A32Buf *c, int rd, int rn, int rm) {
    a32_emit(c, 0xE0200000u | ((uint32_t)rn << 16) | ((uint32_t)rd << 12) | (uint32_t)rm);
}
/* Sign-bit operations using ARM32 modified immediate #0x80000000 (rot=1, imm8=2 -> 0x102) */
static inline void a32_bic_signbit(A32Buf *c, int rd, int rn) {
    a32_emit(c, 0xE3C00102u | ((uint32_t)rn << 16) | ((uint32_t)rd << 12));
}
static inline void a32_eor_signbit(A32Buf *c, int rd, int rn) {
    a32_emit(c, 0xE2200102u | ((uint32_t)rn << 16) | ((uint32_t)rd << 12));
}
static inline void a32_and_signbit(A32Buf *c, int rd, int rn) {
    a32_emit(c, 0xE2000102u | ((uint32_t)rn << 16) | ((uint32_t)rd << 12));
}

static inline void a32_cmp_rr(A32Buf *c, int rn, int rm) {
    a32_emit(c, 0xE1500000u | ((uint32_t)rn << 16) | (uint32_t)rm);
}
static inline void a32_cmp_imm8(A32Buf *c, int rn, uint8_t imm8) {
    a32_emit(c, 0xE3500000u | ((uint32_t)rn << 16) | (uint32_t)imm8);
}
static inline void a32_tst_imm8(A32Buf *c, int rn, uint8_t imm8) {
    a32_emit(c, 0xE3100000u | ((uint32_t)rn << 16) | (uint32_t)imm8);
}

static inline void a32_mul(A32Buf *c, int rd, int rn, int rm) {
    a32_emit(c, 0xE0000090u | ((uint32_t)rd << 16) | ((uint32_t)rm << 8) | (uint32_t)rn);
}
static inline void a32_mla(A32Buf *c, int rd, int rn, int rm, int ra) {
    a32_emit(c, 0xE0200090u | ((uint32_t)rd << 16) | ((uint32_t)ra << 12) | ((uint32_t)rm << 8) | (uint32_t)rn);
}
static inline void a32_umull(A32Buf *c, int rd_lo, int rd_hi, int rn, int rm) {
    a32_emit(c, 0xE0800090u | ((uint32_t)rd_hi << 16) | ((uint32_t)rd_lo << 12) | ((uint32_t)rm << 8) | (uint32_t)rn);
}

static inline void a32_lsl_imm(A32Buf *c, int rd, int rm, uint32_t n) {
    n &= 31u;
    if (n == 0) { a32_mov_rr(c, rd, rm); return; }
    a32_emit(c, 0xE1A00000u | ((uint32_t)rd << 12) | (n << 7) | (uint32_t)rm);
}
static inline void a32_lsr_imm(A32Buf *c, int rd, int rm, uint32_t n) {
    n &= 31u;
    if (n == 0) { a32_mov_rr(c, rd, rm); return; }
    a32_emit(c, 0xE1A00020u | ((uint32_t)rd << 12) | (n << 7) | (uint32_t)rm);
}
static inline void a32_asr_imm(A32Buf *c, int rd, int rm, uint32_t n) {
    n &= 31u;
    if (n == 0) { a32_mov_rr(c, rd, rm); return; }
    a32_emit(c, 0xE1A00040u | ((uint32_t)rd << 12) | (n << 7) | (uint32_t)rm);
}

static inline void a32_lsl_reg(A32Buf *c, int rd, int rm, int rs) {
    a32_emit(c, 0xE1A00010u | ((uint32_t)rd << 12) | ((uint32_t)rs << 8) | (uint32_t)rm);
}
static inline void a32_lsr_reg(A32Buf *c, int rd, int rm, int rs) {
    a32_emit(c, 0xE1A00030u | ((uint32_t)rd << 12) | ((uint32_t)rs << 8) | (uint32_t)rm);
}
static inline void a32_asr_reg(A32Buf *c, int rd, int rm, int rs) {
    a32_emit(c, 0xE1A00050u | ((uint32_t)rd << 12) | ((uint32_t)rs << 8) | (uint32_t)rm);
}
static inline void a32_ror_reg(A32Buf *c, int rd, int rm, int rs) {
    a32_emit(c, 0xE1A00070u | ((uint32_t)rd << 12) | ((uint32_t)rs << 8) | (uint32_t)rm);
}

static inline void a32_clz(A32Buf *c, int rd, int rm) {
    a32_emit(c, 0xE16F0F10u | ((uint32_t)rd << 12) | (uint32_t)rm);
}
static inline void a32_sxtb(A32Buf *c, int rd, int rm) {
    a32_emit(c, 0xE6AF0070u | ((uint32_t)rd << 12) | (uint32_t)rm);
}
static inline void a32_sxth(A32Buf *c, int rd, int rm) {
    a32_emit(c, 0xE6BF0070u | ((uint32_t)rd << 12) | (uint32_t)rm);
}

/* Arbitrary signed add: rd = rn + off (uses A32_IP if |off| > 255 and not 4-byte-aligned <= 1020) */
static inline void a32_add_signed(A32Buf *c, int rd, int rn, int32_t off) {
    if (off == 0) {
        a32_mov_rr(c, rd, rn);
    } else if (off > 0 && off <= 255) {
        a32_add_imm8(c, rd, rn, (uint8_t)off);
    } else if (off < 0 && -off <= 255) {
        a32_sub_imm8(c, rd, rn, (uint8_t)(-off));
    } else if (off > 0 && (off & 3) == 0 && (off >> 2) <= 255) {
        a32_emit(c, 0xE2800F00u | ((uint32_t)rn << 16) | ((uint32_t)rd << 12) | (uint32_t)(off >> 2));
    } else if (off < 0 && ((-off) & 3) == 0 && ((-off) >> 2) <= 255) {
        a32_emit(c, 0xE2400F00u | ((uint32_t)rn << 16) | ((uint32_t)rd << 12) | (uint32_t)((-off) >> 2));
    } else if (off > 0) {
        a32_mov_imm32(c, A32_IP, (uint32_t)off);
        a32_add_rr(c, rd, rn, A32_IP);
    } else {
        a32_mov_imm32(c, A32_IP, (uint32_t)(-off));
        a32_sub_rr(c, rd, rn, A32_IP);
    }
}

/* ---------- Memory Load / Store (Handles Arbitrary Signed Offsets!) ---------- */

static inline void a32_ldr(A32Buf *c, int rt, int rn, int32_t off) {
    if (off >= -4095 && off <= 4095) {
        uint32_t u = (off >= 0) ? (1u << 23) : 0u;
        uint32_t mag = (uint32_t)(off >= 0 ? off : -off);
        a32_emit(c, 0xE5100000u | u | ((uint32_t)rn << 16) | ((uint32_t)rt << 12) | mag);
    } else {
        a32_add_signed(c, A32_IP, rn, off);
        a32_emit(c, 0xE5900000u | (A32_IP << 16) | ((uint32_t)rt << 12));
    }
}

static inline void a32_str(A32Buf *c, int rt, int rn, int32_t off) {
    if (off >= -4095 && off <= 4095) {
        uint32_t u = (off >= 0) ? (1u << 23) : 0u;
        uint32_t mag = (uint32_t)(off >= 0 ? off : -off);
        a32_emit(c, 0xE5000000u | u | ((uint32_t)rn << 16) | ((uint32_t)rt << 12) | mag);
    } else {
        a32_add_signed(c, A32_IP, rn, off);
        a32_emit(c, 0xE5800000u | (A32_IP << 16) | ((uint32_t)rt << 12));
    }
}

/* 64-bit load/store using two 32-bit LDR/STR (safe even for unaligned addresses!) */
static inline void a32_ldr64(A32Buf *c, int r_lo, int r_hi, int rn, int32_t off) {
    if (off >= -4091 && off <= 4091) {
        if (rn == r_lo) {
            a32_ldr(c, r_hi, rn, off + 4);
            a32_ldr(c, r_lo, rn, off);
        } else {
            a32_ldr(c, r_lo, rn, off);
            a32_ldr(c, r_hi, rn, off + 4);
        }
    } else {
        a32_add_signed(c, A32_IP, rn, off);
        a32_ldr(c, r_lo, A32_IP, 0);
        a32_ldr(c, r_hi, A32_IP, 4);
    }
}

static inline void a32_str64(A32Buf *c, int r_lo, int r_hi, int rn, int32_t off) {
    if (off >= -4091 && off <= 4091) {
        a32_str(c, r_lo, rn, off);
        a32_str(c, r_hi, rn, off + 4);
    } else {
        a32_add_signed(c, A32_IP, rn, off);
        a32_str(c, r_lo, A32_IP, 0);
        a32_str(c, r_hi, A32_IP, 4);
    }
}

/* Indexed 32-bit load/store: [rn, rm, lsl #sh] */
static inline void a32_ldr_idx(A32Buf *c, int rt, int rn, int rm, uint32_t sh) {
    a32_emit(c, 0xE7900000u | ((uint32_t)rn << 16) | ((uint32_t)rt << 12) | ((sh & 31u) << 7) | (uint32_t)rm);
}
static inline void a32_str_idx(A32Buf *c, int rt, int rn, int rm, uint32_t sh) {
    a32_emit(c, 0xE7800000u | ((uint32_t)rn << 16) | ((uint32_t)rt << 12) | ((sh & 31u) << 7) | (uint32_t)rm);
}

/* Post-indexed 32-bit load/store: [rn], #4 */
static inline void a32_ldr_post4(A32Buf *c, int rt, int rn) {
    a32_emit(c, 0xE4900004u | ((uint32_t)rn << 16) | ((uint32_t)rt << 12));
}
static inline void a32_str_post4(A32Buf *c, int rt, int rn) {
    a32_emit(c, 0xE4800004u | ((uint32_t)rn << 16) | ((uint32_t)rt << 12));
}

static inline void a32_ldrb(A32Buf *c, int rt, int rn)  { a32_emit(c, 0xE5D00000u | ((uint32_t)rn << 16) | ((uint32_t)rt << 12)); }
static inline void a32_strb(A32Buf *c, int rt, int rn)  { a32_emit(c, 0xE5C00000u | ((uint32_t)rn << 16) | ((uint32_t)rt << 12)); }
static inline void a32_ldrh(A32Buf *c, int rt, int rn)  { a32_emit(c, 0xE1D000B0u | ((uint32_t)rn << 16) | ((uint32_t)rt << 12)); }
static inline void a32_strh(A32Buf *c, int rt, int rn)  { a32_emit(c, 0xE1C000B0u | ((uint32_t)rn << 16) | ((uint32_t)rt << 12)); }
static inline void a32_ldrsb(A32Buf *c, int rt, int rn) { a32_emit(c, 0xE1D000D0u | ((uint32_t)rn << 16) | ((uint32_t)rt << 12)); }
static inline void a32_ldrsh(A32Buf *c, int rt, int rn) { a32_emit(c, 0xE1D000F0u | ((uint32_t)rn << 16) | ((uint32_t)rt << 12)); }

static inline void a32_push(A32Buf *c, uint32_t mask) { a32_emit(c, 0xE92D0000u | (mask & 0xFFFFu)); }
static inline void a32_pop(A32Buf *c, uint32_t mask)  { a32_emit(c, 0xE8BD0000u | (mask & 0xFFFFu)); }
static inline void a32_vpush_d8_d15(A32Buf *c)        { a32_emit(c, 0xED2D8B10u); }
static inline void a32_vpop_d8_d15(A32Buf *c)         { a32_emit(c, 0xECBD8B10u); }

/* ---------- Branches (All B/BL/B<cond> have ±32 MiB range!) ---------- */

static inline size_t a32_b(A32Buf *c)               { size_t i = c->len; a32_emit(c, 0xEA000000u); return i; }
static inline size_t a32_bl(A32Buf *c)              { size_t i = c->len; a32_emit(c, 0xEB000000u); return i; }
static inline size_t a32_bcond(A32Buf *c, int cond) { size_t i = c->len; a32_emit(c, ((uint32_t)cond << 28) | 0x0A000000u); return i; }
static inline size_t a32_adr_fwd(A32Buf *c, int rd) { size_t i = c->len; a32_emit(c, 0xE28F0F00u | ((uint32_t)rd << 12)); return i; }
static inline void   a32_bx(A32Buf *c, int rm)      { a32_emit(c, 0xE12FFF10u | (uint32_t)rm); }
static inline void   a32_bx_cc(A32Buf *c, int cond, int rm) { a32_emit(c, ((uint32_t)cond << 28) | 0x012FFF10u | (uint32_t)rm); }
static inline void   a32_blx(A32Buf *c, int rm)     { a32_emit(c, 0xE12FFF30u | (uint32_t)rm); }
static inline void   a32_ret(A32Buf *c)             { a32_bx(c, A32_LR); }

static inline void a32_call_abs(A32Buf *c, void *fn) {
    a32_mov_imm32(c, A32_IP, (uint32_t)(uintptr_t)fn);
    a32_blx(c, A32_IP);
}

/* ---------- VFPv3-D16 Scalar Floating-Point (s0/s1, d0/d1 only) ---------- */

static inline void a32_vmov_s0_r(A32Buf *c, int rt)              { a32_emit(c, 0xEE000A10u | ((uint32_t)rt << 12)); }
static inline void a32_vmov_s1_r(A32Buf *c, int rt)              { a32_emit(c, 0xEE000A90u | ((uint32_t)rt << 12)); }
static inline void a32_vmov_r_s0(A32Buf *c, int rt)              { a32_emit(c, 0xEE100A10u | ((uint32_t)rt << 12)); }
static inline void a32_vmov_d0_rr(A32Buf *c, int r_lo, int r_hi) { a32_emit(c, 0xEC400B10u | ((uint32_t)r_hi << 16) | ((uint32_t)r_lo << 12)); }
static inline void a32_vmov_d1_rr(A32Buf *c, int r_lo, int r_hi) { a32_emit(c, 0xEC400B11u | ((uint32_t)r_hi << 16) | ((uint32_t)r_lo << 12)); }
static inline void a32_vmov_rr_d0(A32Buf *c, int r_lo, int r_hi) { a32_emit(c, 0xEC500B10u | ((uint32_t)r_hi << 16) | ((uint32_t)r_lo << 12)); }

static inline void a32_vadd(A32Buf *c, int is64)  { a32_emit(c, is64 ? 0xEE300B01u : 0xEE300A20u); }
static inline void a32_vsub(A32Buf *c, int is64)  { a32_emit(c, is64 ? 0xEE300B41u : 0xEE300A60u); }
static inline void a32_vmul(A32Buf *c, int is64)  { a32_emit(c, is64 ? 0xEE200B01u : 0xEE200A20u); }
static inline void a32_vdiv(A32Buf *c, int is64)  { a32_emit(c, is64 ? 0xEE800B01u : 0xEE800A20u); }
static inline void a32_vsqrt(A32Buf *c, int is64) { a32_emit(c, is64 ? 0xEEB10BC0u : 0xEEB10AC0u); }
static inline void a32_vcmp(A32Buf *c, int is64)  { a32_emit(c, is64 ? 0xEEB40B41u : 0xEEB40A60u); }
static inline void a32_vmrs_apsr(A32Buf *c)       { a32_emit(c, 0xEEF1FA10u); }

static inline void a32_vcvt_f32_s32(A32Buf *c) { a32_emit(c, 0xEEB80AC0u); }
static inline void a32_vcvt_f32_u32(A32Buf *c) { a32_emit(c, 0xEEB80A40u); }
static inline void a32_vcvt_f64_s32(A32Buf *c) { a32_emit(c, 0xEEB80BC0u); }
static inline void a32_vcvt_f64_u32(A32Buf *c) { a32_emit(c, 0xEEB80B40u); }
static inline void a32_vcvt_f32_f64(A32Buf *c) { a32_emit(c, 0xEEB70BC0u); }
static inline void a32_vcvt_f64_f32(A32Buf *c) { a32_emit(c, 0xEEB70AC0u); }

#endif /* NW_BACKEND_ARM32 */
#endif /* NANOWASM_JIT_ARM32_EMIT_H */
