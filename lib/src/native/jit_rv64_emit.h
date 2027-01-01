#ifndef NANOWASM_JIT_RV64_EMIT_H
#define NANOWASM_JIT_RV64_EMIT_H

#include "nw_platform.h"

#if NW_BACKEND_RV64

#include <stddef.h>
#include <stdint.h>
#include <string.h>

/* RISC-V 64-bit (RV64IMAFD, LP64D ABI) register numbers.
 * NEVER touch x3 (gp) or x4 (tp). */
enum {
    RV_ZERO = 0,
    RV_RA   = 1,
    RV_SP   = 2,
    RV_T0   = 5,
    RV_T1   = 6,
    RV_T2   = 7,
    RV_FP   = 8,  /* s0 / frame pointer */
    RV_S1   = 9,  /* pinned: NwVM *vm */
    RV_A0   = 10, /* accumulator / arg0 / return */
    RV_A1   = 11,
    RV_A2   = 12,
    RV_A3   = 13,
    RV_A4   = 14,
    RV_A5   = 15,
    RV_A6   = 16,
    RV_A7   = 17,
    RV_S2   = 18, /* pinned: uint32_t *gc_sp */
    RV_S3   = 19, /* pinned: uint32_t *fn_gc_base */
    RV_S4   = 20, /* pinned: uint8_t *gc_base */
    RV_S5   = 21, /* enter_stub res_out */
    RV_S6   = 22,
    RV_S7   = 23,
    RV_S8   = 24,
    RV_S9   = 25,
    RV_S10  = 26,
    RV_S11  = 27,
    RV_T3   = 28,
    RV_T4   = 29,
    RV_T5   = 30,
    RV_T6   = 31, /* emitter scratch (never live across load/store/add_signed/branch_long) */
};

#define RV_VM       RV_S1
#define RV_GC_SP    RV_S2
#define RV_GC_BASE  RV_S3
#define RV_HEAP     RV_S4

/* RV64 B-type funct3 condition codes (flip bit 0 to invert!) */
enum {
    RV_BEQ  = 0,
    RV_BNE  = 1,
    RV_BLT  = 4,
    RV_BGE  = 5,
    RV_BLTU = 6,
    RV_BGEU = 7,
};

typedef struct {
    uint32_t *buf;
    size_t    len; /* count of 32-bit RV64 instructions */
    size_t    cap;
    int       oom;
} RvBuf;

static int rv_grow(RvBuf *c, size_t need);

static inline void rv_emit(RvBuf *c, uint32_t insn) {
    if (c->len + 1 > c->cap && !rv_grow(c, 1)) return;
    c->buf[c->len++] = insn;
}

static inline uint32_t rv_r(uint32_t funct7, int rs2, int rs1, uint32_t funct3, int rd, uint32_t op) {
    return (funct7 << 25) | ((uint32_t)rs2 << 20) | ((uint32_t)rs1 << 15) | (funct3 << 12) | ((uint32_t)rd << 7) | op;
}
static inline uint32_t rv_i(int32_t imm12, int rs1, uint32_t funct3, int rd, uint32_t op) {
    return (((uint32_t)imm12 & 0xFFFu) << 20) | ((uint32_t)rs1 << 15) | (funct3 << 12) | ((uint32_t)rd << 7) | op;
}
static inline uint32_t rv_s(int32_t imm12, int rs2, int rs1, uint32_t funct3, uint32_t op) {
    uint32_t u = (uint32_t)imm12 & 0xFFFu;
    return ((u >> 5) << 25) | ((uint32_t)rs2 << 20) | ((uint32_t)rs1 << 15) | (funct3 << 12) | ((u & 0x1Fu) << 7) | op;
}
static inline uint32_t rv_b_enc(int32_t imm, int rs2, int rs1, uint32_t funct3) {
    uint32_t u = (uint32_t)imm;
    return (((u >> 12) & 1u) << 31) | (((u >> 5) & 0x3Fu) << 25) | ((uint32_t)rs2 << 20) |
           ((uint32_t)rs1 << 15) | (funct3 << 12) | (((u >> 1) & 0xFu) << 8) |
           (((u >> 11) & 1u) << 7) | 0x63u;
}
static inline uint32_t rv_u(uint32_t imm20_shifted, int rd, uint32_t op) {
    return (imm20_shifted & 0xFFFFF000u) | ((uint32_t)rd << 7) | op;
}

static inline void rv_split_rel32(int32_t rel, uint32_t *hi_out, int32_t *lo_out) {
    int32_t lo = (int32_t)(int16_t)((rel & 0xFFFu) | ((rel & 0x800u) ? 0xF000u : 0u));
    *hi_out = (uint32_t)(rel - lo);
    *lo_out = lo;
}

/* Patch a 2-instruction AUIPC + (ADDI or JALR) pair at idx to target byte offset rel */
static inline void rv_patch_auipc_i(RvBuf *c, size_t idx, int32_t rel_bytes) {
    if (c->oom || idx + 1 >= c->len) return;
    uint32_t hi = 0; int32_t lo = 0;
    rv_split_rel32(rel_bytes, &hi, &lo);
    c->buf[idx]     = (c->buf[idx] & 0x00000FFFu) | (hi & 0xFFFFF000u);
    c->buf[idx + 1] = (c->buf[idx + 1] & 0x000FFFFFu) | (((uint32_t)lo & 0xFFFu) << 20);
}

static inline void rv_patch_long(RvBuf *c, size_t idx, size_t target_idx) {
    int32_t rel = (int32_t)(((intptr_t)target_idx - (intptr_t)idx) * 4);
    rv_patch_auipc_i(c, idx, rel);
}

/* Patch a short B-type branch (only for small stubs < ±4 KiB) */
static inline void rv_patch_b_short(RvBuf *c, size_t idx, size_t target_idx) {
    if (c->oom || idx >= c->len) return;
    int32_t rel = (int32_t)(((intptr_t)target_idx - (intptr_t)idx) * 4);
    uint32_t orig = c->buf[idx];
    uint32_t rs2 = (orig >> 20) & 31u;
    uint32_t rs1 = (orig >> 15) & 31u;
    uint32_t f3  = (orig >> 12) & 7u;
    c->buf[idx] = rv_b_enc(rel, (int)rs2, (int)rs1, f3);
}

/* Patch 2-insn LUI + ADDIW constant slot */
static inline void rv_patch_lui_addiw(RvBuf *c, size_t idx, int rd, int32_t v) {
    if (c->oom || idx + 1 >= c->len) return;
    uint32_t hi = 0; int32_t lo = 0;
    rv_split_rel32(v, &hi, &lo);
    c->buf[idx]     = rv_u(hi, rd, 0x37u);
    c->buf[idx + 1] = rv_i(lo, rd, 0, rd, 0x1Bu);
}

/* ---------- Basic ALU & Moves ---------- */

static inline void rv_lui(RvBuf *c, int rd, uint32_t hi)              { rv_emit(c, rv_u(hi, rd, 0x37u)); }
static inline void rv_auipc(RvBuf *c, int rd, uint32_t hi)            { rv_emit(c, rv_u(hi, rd, 0x17u)); }
static inline void rv_addi(RvBuf *c, int rd, int rs1, int32_t imm)    { rv_emit(c, rv_i(imm, rs1, 0, rd, 0x13u)); }
static inline void rv_addiw(RvBuf *c, int rd, int rs1, int32_t imm)   { rv_emit(c, rv_i(imm, rs1, 0, rd, 0x1Bu)); }
static inline void rv_sltiu(RvBuf *c, int rd, int rs1, int32_t imm)   { rv_emit(c, rv_i(imm, rs1, 3, rd, 0x13u)); }
static inline void rv_xori(RvBuf *c, int rd, int rs1, int32_t imm)    { rv_emit(c, rv_i(imm, rs1, 4, rd, 0x13u)); }
static inline void rv_ori(RvBuf *c, int rd, int rs1, int32_t imm)     { rv_emit(c, rv_i(imm, rs1, 6, rd, 0x13u)); }
static inline void rv_andi(RvBuf *c, int rd, int rs1, int32_t imm)    { rv_emit(c, rv_i(imm, rs1, 7, rd, 0x13u)); }

static inline void rv_slli(RvBuf *c, int rd, int rs1, uint32_t sh)    { rv_emit(c, rv_i((int32_t)(sh & 63u), rs1, 1, rd, 0x13u)); }
static inline void rv_srli(RvBuf *c, int rd, int rs1, uint32_t sh)    { rv_emit(c, rv_i((int32_t)(sh & 63u), rs1, 5, rd, 0x13u)); }
static inline void rv_srai(RvBuf *c, int rd, int rs1, uint32_t sh)    { rv_emit(c, rv_i((int32_t)(0x400u | (sh & 63u)), rs1, 5, rd, 0x13u)); }
static inline void rv_slliw(RvBuf *c, int rd, int rs1, uint32_t sh)   { rv_emit(c, rv_i((int32_t)(sh & 31u), rs1, 1, rd, 0x1Bu)); }
static inline void rv_srliw(RvBuf *c, int rd, int rs1, uint32_t sh)   { rv_emit(c, rv_i((int32_t)(sh & 31u), rs1, 5, rd, 0x1Bu)); }
static inline void rv_sraiw(RvBuf *c, int rd, int rs1, uint32_t sh)   { rv_emit(c, rv_i((int32_t)(0x400u | (sh & 31u)), rs1, 5, rd, 0x1Bu)); }

static inline void rv_mv(RvBuf *c, int rd, int rs)      { if (rd != rs) rv_addi(c, rd, rs, 0); }
static inline void rv_sext_w(RvBuf *c, int rd, int rs)  { rv_addiw(c, rd, rs, 0); }
static inline void rv_zext_w(RvBuf *c, int rd, int rs)  { rv_slli(c, rd, rs, 32); rv_srli(c, rd, rd, 32); }

static inline void rv_add(RvBuf *c, int sf, int rd, int rs1, int rs2)  { rv_emit(c, rv_r(0x00, rs2, rs1, 0, rd, sf ? 0x33u : 0x3Bu)); }
static inline void rv_sub(RvBuf *c, int sf, int rd, int rs1, int rs2)  { rv_emit(c, rv_r(0x20, rs2, rs1, 0, rd, sf ? 0x33u : 0x3Bu)); }
static inline void rv_sll(RvBuf *c, int sf, int rd, int rs1, int rs2)  { rv_emit(c, rv_r(0x00, rs2, rs1, 1, rd, sf ? 0x33u : 0x3Bu)); }
static inline void rv_srl(RvBuf *c, int sf, int rd, int rs1, int rs2)  { rv_emit(c, rv_r(0x00, rs2, rs1, 5, rd, sf ? 0x33u : 0x3Bu)); }
static inline void rv_sra(RvBuf *c, int sf, int rd, int rs1, int rs2)  { rv_emit(c, rv_r(0x20, rs2, rs1, 5, rd, sf ? 0x33u : 0x3Bu)); }
static inline void rv_slt(RvBuf *c, int rd, int rs1, int rs2)          { rv_emit(c, rv_r(0x00, rs2, rs1, 2, rd, 0x33u)); }
static inline void rv_sltu(RvBuf *c, int rd, int rs1, int rs2)         { rv_emit(c, rv_r(0x00, rs2, rs1, 3, rd, 0x33u)); }
static inline void rv_xor(RvBuf *c, int rd, int rs1, int rs2)          { rv_emit(c, rv_r(0x00, rs2, rs1, 4, rd, 0x33u)); }
static inline void rv_or(RvBuf *c, int rd, int rs1, int rs2)           { rv_emit(c, rv_r(0x00, rs2, rs1, 6, rd, 0x33u)); }
static inline void rv_and(RvBuf *c, int rd, int rs1, int rs2)          { rv_emit(c, rv_r(0x00, rs2, rs1, 7, rd, 0x33u)); }

/* RV64M Multiply / Divide / Remainder */
static inline void rv_mul(RvBuf *c, int sf, int rd, int rs1, int rs2)  { rv_emit(c, rv_r(0x01, rs2, rs1, 0, rd, sf ? 0x33u : 0x3Bu)); }
static inline void rv_div(RvBuf *c, int sf, int rd, int rs1, int rs2)  { rv_emit(c, rv_r(0x01, rs2, rs1, 4, rd, sf ? 0x33u : 0x3Bu)); }
static inline void rv_divu(RvBuf *c, int sf, int rd, int rs1, int rs2) { rv_emit(c, rv_r(0x01, rs2, rs1, 5, rd, sf ? 0x33u : 0x3Bu)); }
static inline void rv_rem(RvBuf *c, int sf, int rd, int rs1, int rs2)  { rv_emit(c, rv_r(0x01, rs2, rs1, 6, rd, sf ? 0x33u : 0x3Bu)); }
static inline void rv_remu(RvBuf *c, int sf, int rd, int rs1, int rs2) { rv_emit(c, rv_r(0x01, rs2, rs1, 7, rd, sf ? 0x33u : 0x3Bu)); }

/* ---------- Immediates ---------- */

/* Sign-extended 32-bit immediate into rd */
static inline void rv_mov_imm32(RvBuf *c, int rd, int32_t v) {
    if (v >= -2048 && v <= 2047) {
        rv_addi(c, rd, RV_ZERO, v);
        return;
    }
    uint32_t hi = 0; int32_t lo = 0;
    rv_split_rel32(v, &hi, &lo);
    rv_lui(c, rd, hi);
    if (lo != 0) rv_addiw(c, rd, rd, lo);
}

/* Zero-extended 32-bit immediate into rd */
static inline void rv_mov_u32(RvBuf *c, int rd, uint32_t v) {
    rv_mov_imm32(c, rd, (int32_t)v);
    if (v & 0x80000000u) rv_zext_w(c, rd, rd);
}

/* Exact arbitrary 64-bit immediate into rd (zero sign-extension corner cases!) */
static inline void rv_mov_imm64(RvBuf *c, int rd, uint64_t v) {
    int64_t sv = (int64_t)v;
    if (sv >= -2147483648LL && sv <= 2147483647LL) {
        rv_mov_imm32(c, rd, (int32_t)sv);
        return;
    }
    uint32_t hi = (uint32_t)(v >> 32);
    uint32_t lo = (uint32_t)v;
    rv_mov_imm32(c, rd, (int32_t)hi);
    uint32_t c0 = (lo >> 21) & 0x7FFu;
    uint32_t c1 = (lo >> 10) & 0x7FFu;
    uint32_t c2 = lo & 0x3FFu;
    rv_slli(c, rd, rd, 11);
    if (c0) rv_ori(c, rd, rd, (int32_t)c0);
    rv_slli(c, rd, rd, 11);
    if (c1) rv_ori(c, rd, rd, (int32_t)c1);
    rv_slli(c, rd, rd, 10);
    if (c2) rv_ori(c, rd, rd, (int32_t)c2);
}

/* Arbitrary signed add: rd = rs1 + off (uses RV_T6 if |off| > 2047) */
static inline void rv_add_signed(RvBuf *c, int rd, int rs1, int32_t off) {
    if (off == 0) {
        rv_mv(c, rd, rs1);
    } else if (off >= -2048 && off <= 2047) {
        rv_addi(c, rd, rs1, off);
    } else {
        rv_mov_imm32(c, RV_T6, off);
        rv_add(c, 1, rd, rs1, RV_T6);
    }
}

/* ---------- Memory Load / Store (Handles Arbitrary Signed Offsets!) ---------- */

static inline void rv_load_raw(RvBuf *c, uint32_t f3, int rd, int base, int32_t off) {
    if (off >= -2048 && off <= 2047) {
        rv_emit(c, rv_i(off, base, f3, rd, 0x03u));
    } else {
        rv_add_signed(c, RV_T6, base, off);
        rv_emit(c, rv_i(0, RV_T6, f3, rd, 0x03u));
    }
}

static inline void rv_store_raw(RvBuf *c, uint32_t f3, int rs2, int base, int32_t off) {
    if (off >= -2048 && off <= 2047) {
        rv_emit(c, rv_s(off, rs2, base, f3, 0x23u));
    } else {
        rv_add_signed(c, RV_T6, base, off);
        rv_emit(c, rv_s(0, rs2, RV_T6, f3, 0x23u));
    }
}

static inline void rv_lb(RvBuf *c, int rd, int base, int32_t off)  { rv_load_raw(c, 0, rd, base, off); }
static inline void rv_lh(RvBuf *c, int rd, int base, int32_t off)  { rv_load_raw(c, 1, rd, base, off); }
static inline void rv_lw(RvBuf *c, int rd, int base, int32_t off)  { rv_load_raw(c, 2, rd, base, off); }
static inline void rv_ld(RvBuf *c, int rd, int base, int32_t off)  { rv_load_raw(c, 3, rd, base, off); }
static inline void rv_lbu(RvBuf *c, int rd, int base, int32_t off) { rv_load_raw(c, 4, rd, base, off); }
static inline void rv_lhu(RvBuf *c, int rd, int base, int32_t off) { rv_load_raw(c, 5, rd, base, off); }
static inline void rv_lwu(RvBuf *c, int rd, int base, int32_t off) { rv_load_raw(c, 6, rd, base, off); }
static inline void rv_sb(RvBuf *c, int rs, int base, int32_t off)  { rv_store_raw(c, 0, rs, base, off); }
static inline void rv_sh(RvBuf *c, int rs, int base, int32_t off)  { rv_store_raw(c, 1, rs, base, off); }
static inline void rv_sw(RvBuf *c, int rs, int base, int32_t off)  { rv_store_raw(c, 2, rs, base, off); }
static inline void rv_sd(RvBuf *c, int rs, int base, int32_t off)  { rv_store_raw(c, 3, rs, base, off); }

static inline void rv_fld(RvBuf *c, int fd, int base, int32_t off) { rv_emit(c, rv_i(off, base, 3, fd, 0x07u)); }
static inline void rv_fsd(RvBuf *c, int fs, int base, int32_t off) { rv_emit(c, rv_s(off, fs, base, 3, 0x27u)); }

/* ---------- Branches & Calls (Always ±2 GiB via AUIPC+JALR for user code!) ---------- */

static inline size_t rv_b_short(RvBuf *c, uint32_t f3, int rs1, int rs2) {
    size_t idx = c->len;
    rv_emit(c, rv_b_enc(0, rs2, rs1, f3));
    return idx;
}

static inline size_t rv_j_long(RvBuf *c) {
    size_t idx = c->len;
    rv_auipc(c, RV_T6, 0);
    rv_emit(c, rv_i(0, RV_T6, 0, RV_ZERO, 0x67u)); /* jalr x0, 0(t6) */
    return idx;
}

static inline size_t rv_call_long(RvBuf *c) {
    size_t idx = c->len;
    rv_auipc(c, RV_T6, 0);
    rv_emit(c, rv_i(0, RV_T6, 0, RV_RA, 0x67u)); /* jalr ra, 0(t6) */
    return idx;
}

static inline size_t rv_bcond_long(RvBuf *c, uint32_t f3, int rs1, int rs2) {
    /* B<!cond> rs1, rs2, +12 (skip the 2-insn AUIPC+JALR below!) */
    rv_emit(c, rv_b_enc(12, rs2, rs1, f3 ^ 1u));
    return rv_j_long(c);
}

static inline size_t rv_adr_long(RvBuf *c, int rd) {
    size_t idx = c->len;
    rv_auipc(c, rd, 0);
    rv_addi(c, rd, rd, 0);
    return idx;
}

static inline void rv_jr(RvBuf *c, int rs)   { rv_emit(c, rv_i(0, rs, 0, RV_ZERO, 0x67u)); }
static inline void rv_jalr(RvBuf *c, int rs) { rv_emit(c, rv_i(0, rs, 0, RV_RA, 0x67u)); }
static inline void rv_ret(RvBuf *c)          { rv_jr(c, RV_RA); }

static inline void rv_call_abs(RvBuf *c, void *fn) {
    rv_mov_imm64(c, RV_T6, (uint64_t)(uintptr_t)fn);
    rv_jalr(c, RV_T6);
}

/* ---------- RV64FD Scalar Floating-Point (ft0=f0, ft1=f1, rm=000 RNE) ---------- */

static inline void rv_fmv_to_fp(RvBuf *c, int is64, int fd, int rs) {
    rv_emit(c, rv_r(is64 ? 0x79u : 0x78u, 0, rs, 0, fd, 0x53u));
}
static inline void rv_fmv_from_fp(RvBuf *c, int is64, int rd, int fs) {
    rv_emit(c, rv_r(is64 ? 0x71u : 0x70u, 0, fs, 0, rd, 0x53u));
}
static inline void rv_fadd(RvBuf *c, int is64, int fd, int fs1, int fs2) {
    rv_emit(c, rv_r(is64 ? 0x01u : 0x00u, fs2, fs1, 0, fd, 0x53u));
}
static inline void rv_fsub(RvBuf *c, int is64, int fd, int fs1, int fs2) {
    rv_emit(c, rv_r(is64 ? 0x05u : 0x04u, fs2, fs1, 0, fd, 0x53u));
}
static inline void rv_fmul(RvBuf *c, int is64, int fd, int fs1, int fs2) {
    rv_emit(c, rv_r(is64 ? 0x09u : 0x08u, fs2, fs1, 0, fd, 0x53u));
}
static inline void rv_fdiv(RvBuf *c, int is64, int fd, int fs1, int fs2) {
    rv_emit(c, rv_r(is64 ? 0x0Du : 0x0Cu, fs2, fs1, 0, fd, 0x53u));
}
static inline void rv_fsqrt(RvBuf *c, int is64, int fd, int fs1) {
    rv_emit(c, rv_r(is64 ? 0x2Du : 0x2Cu, 0, fs1, 0, fd, 0x53u));
}
static inline void rv_fsgnj(RvBuf *c, int is64, int fd, int fs1, int fs2) {
    rv_emit(c, rv_r(is64 ? 0x11u : 0x10u, fs2, fs1, 0, fd, 0x53u));
}
static inline void rv_fsgnjn(RvBuf *c, int is64, int fd, int fs1, int fs2) {
    rv_emit(c, rv_r(is64 ? 0x11u : 0x10u, fs2, fs1, 1, fd, 0x53u));
}
static inline void rv_fsgnjx(RvBuf *c, int is64, int fd, int fs1, int fs2) {
    rv_emit(c, rv_r(is64 ? 0x11u : 0x10u, fs2, fs1, 2, fd, 0x53u));
}
static inline void rv_feq(RvBuf *c, int is64, int rd, int fs1, int fs2) {
    rv_emit(c, rv_r(is64 ? 0x51u : 0x50u, fs2, fs1, 2, rd, 0x53u));
}
static inline void rv_flt(RvBuf *c, int is64, int rd, int fs1, int fs2) {
    rv_emit(c, rv_r(is64 ? 0x51u : 0x50u, fs2, fs1, 1, rd, 0x53u));
}
static inline void rv_fle(RvBuf *c, int is64, int rd, int fs1, int fs2) {
    rv_emit(c, rv_r(is64 ? 0x51u : 0x50u, fs2, fs1, 0, rd, 0x53u));
}
/* Int -> Float/Double: rs2 = 0:W, 1:WU, 2:L, 3:LU */
static inline void rv_fcvt_from_int(RvBuf *c, int is64, int sf, int is_unsigned, int fd, int rs1) {
    int rs2 = (sf ? 2 : 0) | (is_unsigned ? 1 : 0);
    rv_emit(c, rv_r(is64 ? 0x69u : 0x68u, rs2, rs1, 0, fd, 0x53u));
}
static inline void rv_fcvt_s_d(RvBuf *c, int fd, int fs1) {
    rv_emit(c, rv_r(0x20u, 1, fs1, 0, fd, 0x53u));
}
static inline void rv_fcvt_d_s(RvBuf *c, int fd, int fs1) {
    rv_emit(c, rv_r(0x21u, 0, fs1, 0, fd, 0x53u));
}

#endif /* NW_BACKEND_RV64 */
#endif /* NANOWASM_JIT_RV64_EMIT_H */
