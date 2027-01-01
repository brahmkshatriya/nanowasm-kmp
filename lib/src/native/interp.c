#include "nanowasm.h"

#if NW_BACKEND_INTERP

#include <math.h>
#include <stdlib.h>
#include <string.h>

/* ============================================================================
 * Portable C11 WasmGC + EH Bytecode Interpreter (iOS / Fallback Backend)
 *   - Iterative call-frame stack (immune to small mobile C thread stacks!)
 *   - Lazy single-pass pre-scan per function builds O(log N) control-flow table
 *   - Exact Cheney GC rooting: every live ref local & ref stack temp lives
 *     exclusively inside vm->gc_stack_base[0 .. gc_sp)
 *   - Full Wasm MVP + sign-ext + sat-trunc + bulk-memory + table/call_indirect
 *     + WasmGC (0xFB) + WasmEH (try_table/throw/throw_ref)
 * ============================================================================ */

#define INTERP_MAX_CALL_DEPTH 2048u
#define INTERP_JMP_EXN        (-1)

enum { CTRL_FUNC = 0, CTRL_BLOCK = 1, CTRL_LOOP = 2, CTRL_IF = 3, CTRL_TRY = 4 };

typedef struct {
    uint32_t open_pc;
    uint32_t else_pc;
    uint32_t end_pc;
    uint32_t clause_off;
    uint16_t clause_cnt;
    uint8_t  kind;
    uint8_t  res_kind;
} InterpCtrlEntry;

typedef struct {
    const uint8_t   *code;
    uint32_t         code_start;
    uint32_t         code_end;
    uint16_t         mod_id;
    uint8_t          ret_kind;
    uint8_t          pad;
    uint32_t         local_count;
    uint32_t         n_params;
    uint32_t         n_scalar_params;
    uint32_t         n_ref_params;
    uint32_t         n_scalar_locals;
    uint32_t         n_ref_locals;
    uint8_t         *local_kinds;
    uint16_t        *local_slots;
    InterpCtrlEntry *ctrls;
    uint32_t         ctrl_count;
    NwCatchClause   *clauses;
    uint32_t         clause_count;
} InterpFunc;

typedef struct {
    uint64_t val;     /* scalar bit pattern; unused when kind == NW_VAL_REF */
    uint32_t gc_slot; /* index relative to frame->gc_base when kind == NW_VAL_REF */
    uint8_t  kind;
} InterpVal;

typedef struct {
    uint32_t loop_pc;
    uint32_t end_pc;
    uint32_t entry_vsp;
    uint32_t entry_gtop;
    uint32_t entry_exn_depth;
    uint8_t  kind;
    uint8_t  res_kind;
} InterpActiveCtrl;

typedef struct {
    const InterpFunc *fn;
    const NwModule   *mod;
    uint32_t          func_id;
    uint32_t          pc;
    uint32_t          scalar_base;
    uint32_t          vsp_base;
    uint32_t          cur_entry_vsp;
    uint32_t          ctrl_base;
    uint32_t          gc_base_idx; /* index into vm->gc_stack_base */
    uint32_t          gc_top;      /* relative to gc_base_idx */
    uint32_t          fn_exn_base;
    uint32_t          exn_depth;
    uint8_t           caller_expects_ret;
} InterpFrame;

struct NwInterpState {
    InterpFunc      **funcs;
    uint32_t          func_cap;

    InterpFrame      *frames;
    uint32_t          frame_cap;

    uint64_t         *scalars;
    uint32_t          scalar_cap;

    InterpVal        *vals;
    uint32_t          val_cap;

    InterpActiveCtrl *ctrls;
    uint32_t          ctrl_cap;

    /* Unwind payload populated by nw_exec_unwind before longjmp */
    uint32_t          unwind_frame_idx;
    uint32_t          unwind_target_ctrl;
    uint8_t           unwind_catch_kind;
    uint8_t           unwind_has_payload;
};

/* ---------- LEB128 Helpers ---------- */

static inline uint32_t rd_uleb32(const uint8_t *c, uint32_t *p, uint32_t end, int *err) {
    uint32_t r = 0; unsigned s = 0;
    for (int i = 0; i < 5; i++) {
        if (*p >= end) { *err = 1; return 0; }
        uint8_t b = c[(*p)++];
        r |= (uint32_t)(b & 0x7Fu) << s;
        if (!(b & 0x80u)) return r;
        s += 7;
    }
    *err = 1; return 0;
}

static inline int32_t rd_sleb32(const uint8_t *c, uint32_t *p, uint32_t end, int *err) {
    uint32_t r = 0; unsigned s = 0;
    for (int i = 0; i < 5; i++) {
        if (*p >= end) { *err = 1; return 0; }
        uint8_t b = c[(*p)++];
        r |= (uint32_t)(b & 0x7Fu) << s; s += 7;
        if (!(b & 0x80u)) { if (s < 32 && (b & 0x40u)) r |= (~0u << s); return (int32_t)r; }
    }
    *err = 1; return 0;
}

static inline int64_t rd_sleb64(const uint8_t *c, uint32_t *p, uint32_t end, int *err) {
    uint64_t r = 0; unsigned s = 0;
    for (int i = 0; i < 10; i++) {
        if (*p >= end) { *err = 1; return 0; }
        uint8_t b = c[(*p)++];
        r |= (uint64_t)(b & 0x7Fu) << s; s += 7;
        if (!(b & 0x80u)) { if (s < 64 && (b & 0x40u)) r |= (~0ULL << s); return (int64_t)r; }
    }
    *err = 1; return 0;
}

static uint8_t rd_valtype(const uint8_t *c, uint32_t *p, uint32_t end, int *err) {
    if (*p >= end) { *err = 1; return NW_VAL_I32; }
    uint8_t b = c[(*p)++];
    switch (b) {
        case 0x7F: return NW_VAL_I32;
        case 0x7E: return NW_VAL_I64;
        case 0x7D: return NW_VAL_F32;
        case 0x7C: return NW_VAL_F64;
        case 0x7B: return NW_VAL_I64;
        case 0x63: case 0x64: (void)rd_sleb32(c, p, end, err); return NW_VAL_REF;
        default: if (b >= 0x69 && b <= 0x74) return NW_VAL_REF; *err = 1; return NW_VAL_I32;
    }
}

static uint8_t rd_blocktype(const NwVM *vm, const NwModule *mod, const uint8_t *c, uint32_t *p, uint32_t end, int *err) {
    if (*p >= end) { *err = 1; return NW_VAL_VOID; }
    uint8_t b = c[*p];
    if (b == 0x40) { (*p)++; return NW_VAL_VOID; }
    if (b == 0x7F || b == 0x7E || b == 0x7D || b == 0x7C || b == 0x63 || b == 0x64 || (b >= 0x69 && b <= 0x74)) {
        return rd_valtype(c, p, end, err);
    }
    int32_t ti = rd_sleb32(c, p, end, err);
    if (*err || ti < 0 || (uint32_t)ti >= mod->type_count) { *err = 1; return NW_VAL_VOID; }
    const NwCanonType *bt = &vm->types[mod->type_map[ti]];
    if (nw_ct_kind(bt) != NW_TYPE_FUNC || bt->count != 0) { *err = 1; return NW_VAL_VOID; }
    return (uint8_t)bt->size_bytes;
}

static void free_interp_func(InterpFunc *fn) {
    if (!fn) return;
    free(fn->local_kinds);
    free(fn->local_slots);
    free(fn->ctrls);
    free(fn->clauses);
    free(fn);
}

/* ---------- Lazy Pre-Scan of Function Body ---------- */

typedef struct {
    int32_t  ctrl_entry_idx; /* -1 for function root */
    uint32_t exn_depth;
} ScanCtrl;

static const InterpFunc *interp_prepare_func(NwVM *vm, uint32_t func_id) {
    NwInterpState *is = vm->interp;
    if (func_id >= vm->func_count) nw_vm_trap(vm, NW_TRAP_COMPILE_ERR);
    if (func_id >= is->func_cap) {
        uint32_t nc = vm->func_count;
        InterpFunc **nf = (InterpFunc **)realloc(is->funcs, nc * sizeof(InterpFunc *));
        if (!nf) nw_vm_trap(vm, NW_TRAP_OOM);
        memset(nf + is->func_cap, 0, (nc - is->func_cap) * sizeof(InterpFunc *));
        is->funcs = nf;
        is->func_cap = nc;
    }
    if (is->funcs[func_id]) return is->funcs[func_id];

    const NwFuncMeta *fm = &vm->funcs[func_id];
    const NwModule *mod = &vm->modules[fm->mod_id];
    const NwCanonType *ft = &vm->types[fm->type_id];

    InterpFunc *fn = (InterpFunc *)calloc(1, sizeof(InterpFunc));
    if (!fn) nw_vm_trap(vm, NW_TRAP_OOM);
    fn->code = mod->wasm + fm->code_off;
    fn->code_end = fm->code_len;
    fn->mod_id = fm->mod_id;
    fn->ret_kind = (uint8_t)ft->size_bytes;
    fn->n_params = ft->count;

    uint32_t pos = 0, end = fm->code_len;
    int err = 0;

    uint32_t n_groups = rd_uleb32(fn->code, &pos, end, &err);
    if (err || n_groups > end - pos || ft->count > 8192u) { free_interp_func(fn); nw_vm_trap(vm, NW_TRAP_COMPILE_ERR); }
    uint32_t lcap = ft->count + 32u;
    fn->local_kinds = (uint8_t *)malloc(lcap);
    fn->local_slots = (uint16_t *)malloc(lcap * sizeof(uint16_t));
    if (!fn->local_kinds || !fn->local_slots) { free_interp_func(fn); nw_vm_trap(vm, NW_TRAP_OOM); }

    const uint8_t *pkinds = &vm->sig_bytes[ft->data_off];
    uint32_t s_cnt = 0, g_cnt = 0;
    for (uint32_t i = 0; i < ft->count; i++) {
        uint8_t k = pkinds[i];
        fn->local_kinds[i] = k;
        fn->local_slots[i] = (uint16_t)(k == NW_VAL_REF ? g_cnt++ : s_cnt++);
    }
    fn->n_scalar_params = s_cnt;
    fn->n_ref_params = g_cnt;
    fn->local_count = ft->count;

    for (uint32_t g = 0; g < n_groups && !err; g++) {
        uint32_t cnt = rd_uleb32(fn->code, &pos, end, &err);
        uint8_t k = rd_valtype(fn->code, &pos, end, &err);
        if (err || cnt > 8192u - fn->local_count) { err = 1; break; }
        if (fn->local_count + cnt > lcap) {
            while (lcap < fn->local_count + cnt) lcap *= 2u;
            uint8_t *nk = (uint8_t *)realloc(fn->local_kinds, lcap);
            uint16_t *ns = (uint16_t *)realloc(fn->local_slots, lcap * sizeof(uint16_t));
            if (!nk || !ns) { free(nk ? nk : fn->local_kinds); free(ns ? ns : fn->local_slots); fn->local_kinds = NULL; fn->local_slots = NULL; free_interp_func(fn); nw_vm_trap(vm, NW_TRAP_OOM); }
            fn->local_kinds = nk; fn->local_slots = ns;
        }
        for (uint32_t i = 0; i < cnt; i++) {
            fn->local_kinds[fn->local_count] = k;
            fn->local_slots[fn->local_count] = (uint16_t)(k == NW_VAL_REF ? g_cnt++ : s_cnt++);
            fn->local_count++;
        }
    }
    fn->n_scalar_locals = s_cnt;
    fn->n_ref_locals = g_cnt;
    fn->code_start = pos;

    /* Pre-scan control structures and try_table catch clauses */
    uint32_t ctrl_cap = 0, clause_cap = 0;
    uint32_t sc_cap = 64, sc_sp = 1;
    ScanCtrl *sc = (ScanCtrl *)malloc(sc_cap * sizeof(ScanCtrl));
    if (!sc) { free_interp_func(fn); nw_vm_trap(vm, NW_TRAP_OOM); }
    sc[0] = (ScanCtrl){ -1, 0 };
    uint32_t exn_depth = 0;

    while (!err && sc_sp > 0 && pos < end) {
        uint32_t op_pc = pos;
        uint8_t op = fn->code[pos++];
        if (op == 0x02 || op == 0x03 || op == 0x04 || op == 0x1F) {
            if (sc_sp >= 4096u) { err = 1; break; }
            uint8_t rk = rd_blocktype(vm, mod, fn->code, &pos, end, &err);
            uint32_t coff = fn->clause_count, ccnt = 0;
            if (op == 0x1F) {
                uint32_t nc = rd_uleb32(fn->code, &pos, end, &err);
                if (err || nc > end - pos || nc > 1024u || fn->clause_count > 65536u - nc) { err = 1; break; }
                if (fn->clause_count + nc > clause_cap) {
                    uint32_t ncap = clause_cap ? clause_cap * 2u : 16u;
                    while (ncap < fn->clause_count + nc) ncap *= 2u;
                    NwCatchClause *ncl = (NwCatchClause *)realloc(fn->clauses, ncap * sizeof(NwCatchClause));
                    if (!ncl) { err = 1; break; }
                    fn->clauses = ncl; clause_cap = ncap;
                }
                for (uint32_t i = 0; i < nc && !err; i++) {
                    if (pos >= end) { err = 1; break; }
                    uint8_t ck = fn->code[pos++];
                    if (ck > 3u) { err = 1; break; }
                    uint32_t gtid = 0;
                    int has_payload = 0;
                    if (ck <= 1) {
                        uint32_t lt = rd_uleb32(fn->code, &pos, end, &err);
                        if (err || lt >= mod->tag_count) { err = 1; break; }
                        gtid = mod->tag_map[lt];
                        if (gtid >= vm->tag_count) { err = 1; break; }
                        if (vm->types[vm->tag_types[gtid]].count > 0) has_payload = 1;
                        if (ck == 1 && has_payload) { err = 1; break; }
                    }
                    uint32_t lbl = rd_uleb32(fn->code, &pos, end, &err);
                    if (err || lbl >= sc_sp) { err = 1; break; }
                    uint32_t target_ctrl_idx = sc_sp - 1u - lbl;
                    int32_t teidx = sc[target_ctrl_idx].ctrl_entry_idx;
                    uint8_t tgt_kind = (teidx < 0) ? CTRL_FUNC : fn->ctrls[teidx].kind;
                    uint8_t tgt_rk = (teidx < 0) ? fn->ret_kind : fn->ctrls[teidx].res_kind;
                    int pushes_ref = (ck == 0 && has_payload) || (ck == 1) || (ck == 3);
                    if (pushes_ref && (tgt_kind == CTRL_LOOP || tgt_rk != NW_VAL_REF)) { err = 1; break; }
                    if (!pushes_ref && tgt_kind != CTRL_LOOP && tgt_rk != NW_VAL_VOID) { err = 1; break; }
                    uint32_t target_exn = sc[target_ctrl_idx].exn_depth;
                    uintptr_t packed = ((uintptr_t)target_ctrl_idx << 8) | (uintptr_t)ck | (has_payload ? 0x80u : 0u);
                    fn->clauses[fn->clause_count++] = (NwCatchClause){
                        ck, {0, 0, 0}, gtid, (void *)packed, 0, target_exn
                    };
                }
                ccnt = nc;
            }
            if (fn->ctrl_count >= ctrl_cap) {
                uint32_t ncap = ctrl_cap ? ctrl_cap * 2u : 16u;
                InterpCtrlEntry *ne = (InterpCtrlEntry *)realloc(fn->ctrls, ncap * sizeof(InterpCtrlEntry));
                if (!ne) { err = 1; break; }
                fn->ctrls = ne; ctrl_cap = ncap;
            }
            uint32_t eidx = fn->ctrl_count++;
            fn->ctrls[eidx] = (InterpCtrlEntry){
                op_pc, 0, 0, coff, (uint16_t)ccnt,
                op == 0x02 ? CTRL_BLOCK : (op == 0x03 ? CTRL_LOOP : (op == 0x04 ? CTRL_IF : CTRL_TRY)),
                rk
            };
            if (sc_sp >= sc_cap) {
                sc_cap *= 2u;
                ScanCtrl *nsc = (ScanCtrl *)realloc(sc, sc_cap * sizeof(ScanCtrl));
                if (!nsc) { err = 1; break; }
                sc = nsc;
            }
            sc[sc_sp++] = (ScanCtrl){ (int32_t)eidx, exn_depth };
            if (op == 0x1F) exn_depth++;
        } else if (op == 0x05) {
            int32_t eidx = sc[sc_sp - 1u].ctrl_entry_idx;
            if (eidx < 0 || fn->ctrls[eidx].kind != CTRL_IF || fn->ctrls[eidx].else_pc != 0) { err = 1; break; }
            fn->ctrls[eidx].else_pc = pos;
        } else if (op == 0x0B) {
            sc_sp--;
            int32_t eidx = sc[sc_sp].ctrl_entry_idx;
            if (eidx >= 0) {
                if (fn->ctrls[eidx].kind == CTRL_IF && fn->ctrls[eidx].else_pc == 0 && fn->ctrls[eidx].res_kind != NW_VAL_VOID) {
                    err = 1; break;
                }
                fn->ctrls[eidx].end_pc = pos;
                if (fn->ctrls[eidx].kind == CTRL_TRY) exn_depth = sc[sc_sp].exn_depth;
            }
        } else if (op == 0xFB) {
            uint32_t sub = rd_uleb32(fn->code, &pos, end, &err);
            if (sub <= 1 || sub == 6 || sub == 7 || (sub >= 11 && sub <= 14) || sub == 16) (void)rd_uleb32(fn->code, &pos, end, &err);
            else if ((sub >= 2 && sub <= 5) || (sub >= 8 && sub <= 10) || (sub >= 17 && sub <= 19)) {
                (void)rd_uleb32(fn->code, &pos, end, &err); (void)rd_uleb32(fn->code, &pos, end, &err);
            } else if (sub >= 20 && sub <= 23) (void)rd_sleb32(fn->code, &pos, end, &err);
            else if (sub == 24 || sub == 25) {
                if (pos < end) pos++; else err = 1;
                (void)rd_uleb32(fn->code, &pos, end, &err);
                (void)rd_sleb32(fn->code, &pos, end, &err);
                (void)rd_sleb32(fn->code, &pos, end, &err);
            }
        } else if (op == 0xFC) {
            uint32_t sub = rd_uleb32(fn->code, &pos, end, &err);
            if (sub == 8) { (void)rd_uleb32(fn->code, &pos, end, &err); if (pos < end) pos++; else err = 1; }
            else if (sub == 9 || sub == 13 || (sub >= 15 && sub <= 17)) (void)rd_uleb32(fn->code, &pos, end, &err);
            else if (sub == 10) { if (pos + 2 <= end) pos += 2; else err = 1; }
            else if (sub == 11) { if (pos < end) pos++; else err = 1; }
            else if (sub == 12 || sub == 14) { (void)rd_uleb32(fn->code, &pos, end, &err); (void)rd_uleb32(fn->code, &pos, end, &err); }
        } else if (op == 0x08 || op == 0x0C || op == 0x0D || op == 0x10 || op == 0x12 || op == 0x14 || op == 0x15 ||
                   (op >= 0x20 && op <= 0x26) || op == 0xD2 || op == 0xD5 || op == 0xD6) {
            (void)rd_uleb32(fn->code, &pos, end, &err);
        } else if (op == 0x0E) {
            uint32_t n = rd_uleb32(fn->code, &pos, end, &err);
            if (err || n > end - pos || n > 65536u) { err = 1; break; }
            for (uint32_t i = 0; i <= n && !err; i++) (void)rd_uleb32(fn->code, &pos, end, &err);
        } else if (op == 0x11 || op == 0x13) {
            (void)rd_uleb32(fn->code, &pos, end, &err); (void)rd_uleb32(fn->code, &pos, end, &err);
        } else if (op == 0x1C) {
            uint32_t n = rd_uleb32(fn->code, &pos, end, &err);
            if (err || n > end - pos || n > 64u) { err = 1; break; }
            for (uint32_t i = 0; i < n && !err; i++) (void)rd_valtype(fn->code, &pos, end, &err);
        } else if (op >= 0x28 && op <= 0x3E) {
            (void)rd_uleb32(fn->code, &pos, end, &err); (void)rd_uleb32(fn->code, &pos, end, &err);
        } else if (op == 0x3F || op == 0x40) {
            if (pos < end) pos++; else err = 1;
        } else if (op == 0x41 || op == 0xD0) (void)rd_sleb32(fn->code, &pos, end, &err);
        else if (op == 0x42) (void)rd_sleb64(fn->code, &pos, end, &err);
        else if (op == 0x43) { if (pos + 4 <= end) pos += 4; else err = 1; }
        else if (op == 0x44) { if (pos + 8 <= end) pos += 8; else err = 1; }
    }
    free(sc);

    if (err || sc_sp != 0 || pos != end) {
        free_interp_func(fn);
        nw_set_error(vm, "interpreter pre-scan error func %u (mod %u)", func_id, fm->mod_id);
        nw_vm_trap(vm, NW_TRAP_COMPILE_ERR);
    }
    is->funcs[func_id] = fn;
    vm->jit_compiled_count++;
    return fn;
}

static const InterpCtrlEntry *find_ctrl_entry(const InterpFunc *fn, uint32_t open_pc) {
    uint32_t lo = 0, hi = fn->ctrl_count;
    while (lo < hi) {
        uint32_t mid = lo + (hi - lo) / 2u;
        uint32_t k = fn->ctrls[mid].open_pc;
        if (k == open_pc) return &fn->ctrls[mid];
        if (k < open_pc) lo = mid + 1u;
        else hi = mid;
    }
    return NULL;
}

/* ---------- Stack Capacity Helpers ---------- */

static void ensure_vals(NwVM *vm, uint32_t need) {
    if (need > 65536u) nw_vm_trap(vm, NW_TRAP_STACK_OVERFLOW);
    NwInterpState *is = vm->interp;
    if (need <= is->val_cap) return;
    uint32_t nc = is->val_cap ? is->val_cap * 2u : 1024u;
    while (nc < need) nc *= 2u;
    InterpVal *nv = (InterpVal *)realloc(is->vals, nc * sizeof(InterpVal));
    if (!nv) nw_vm_trap(vm, NW_TRAP_OOM);
    is->vals = nv; is->val_cap = nc;
}

static void ensure_scalars(NwVM *vm, uint32_t need) {
    if (need > 131072u) nw_vm_trap(vm, NW_TRAP_STACK_OVERFLOW);
    NwInterpState *is = vm->interp;
    if (need <= is->scalar_cap) return;
    uint32_t nc = is->scalar_cap ? is->scalar_cap * 2u : 1024u;
    while (nc < need) nc *= 2u;
    uint64_t *ns = (uint64_t *)realloc(is->scalars, nc * sizeof(uint64_t));
    if (!ns) nw_vm_trap(vm, NW_TRAP_OOM);
    is->scalars = ns; is->scalar_cap = nc;
}

static void ensure_ctrls(NwVM *vm, uint32_t need) {
    if (need > 16384u) nw_vm_trap(vm, NW_TRAP_STACK_OVERFLOW);
    NwInterpState *is = vm->interp;
    if (need <= is->ctrl_cap) return;
    uint32_t nc = is->ctrl_cap ? is->ctrl_cap * 2u : 512u;
    while (nc < need) nc *= 2u;
    InterpActiveCtrl *nc_arr = (InterpActiveCtrl *)realloc(is->ctrls, nc * sizeof(InterpActiveCtrl));
    if (!nc_arr) nw_vm_trap(vm, NW_TRAP_OOM);
    is->ctrls = nc_arr; is->ctrl_cap = nc;
}

static void ensure_frames(NwVM *vm, uint32_t need) {
    NwInterpState *is = vm->interp;
    if (need > INTERP_MAX_CALL_DEPTH) nw_vm_trap(vm, NW_TRAP_STACK_OVERFLOW);
    if (need <= is->frame_cap) return;
    uint32_t nc = is->frame_cap ? is->frame_cap * 2u : 128u;
    while (nc < need) nc *= 2u;
    InterpFrame *nf = (InterpFrame *)realloc(is->frames, nc * sizeof(InterpFrame));
    if (!nf) nw_vm_trap(vm, NW_TRAP_OOM);
    is->frames = nf; is->frame_cap = nc;
}

static inline uint32_t gc_stack_cap(const NwVM *vm) {
    return (uint32_t)(vm->gc_stack_limit - vm->gc_stack_base);
}

static inline void push_scalar(NwVM *vm, uint32_t *vsp, uint8_t kind, uint64_t val) {
    ensure_vals(vm, *vsp + 1u);
    vm->interp->vals[(*vsp)++] = (InterpVal){ val, 0, kind };
}

static inline void push_ref(NwVM *vm, InterpFrame *fr, uint32_t *vsp, uint32_t ref) {
    uint32_t abs_slot = fr->gc_base_idx + fr->gc_top;
    if (abs_slot >= gc_stack_cap(vm)) nw_vm_trap(vm, NW_TRAP_STACK_OVERFLOW);
    vm->gc_stack_base[abs_slot] = ref;
    ensure_vals(vm, *vsp + 1u);
    vm->interp->vals[(*vsp)++] = (InterpVal){ 0, fr->gc_top++, NW_VAL_REF };
}

static inline uint64_t pop_val(NwVM *vm, InterpFrame *fr, uint32_t *vsp, uint8_t *kind_out) {
    if (*vsp <= fr->cur_entry_vsp) nw_vm_trap(vm, NW_TRAP_COMPILE_ERR);
    InterpVal v = vm->interp->vals[--(*vsp)];
    if (kind_out) *kind_out = v.kind;
    if (v.kind == NW_VAL_REF) {
        uint32_t r = vm->gc_stack_base[fr->gc_base_idx + v.gc_slot];
        vm->gc_stack_base[fr->gc_base_idx + v.gc_slot] = 0;
        if (v.gc_slot + 1u == fr->gc_top) fr->gc_top--;
        return r;
    }
    return v.val;
}

static inline uint64_t pop_scalar(NwVM *vm, InterpFrame *fr, uint32_t *vsp) {
    uint8_t k = 0;
    uint64_t v = pop_val(vm, fr, vsp, &k);
    if (k == NW_VAL_REF) nw_vm_trap(vm, NW_TRAP_COMPILE_ERR);
    return v;
}

static inline uint32_t pop_ref(NwVM *vm, InterpFrame *fr, uint32_t *vsp) {
    uint8_t k = 0;
    uint64_t v = pop_val(vm, fr, vsp, &k);
    if (k != NW_VAL_REF) nw_vm_trap(vm, NW_TRAP_COMPILE_ERR);
    return (uint32_t)v;
}

static inline uint64_t pop_typed(NwVM *vm, InterpFrame *fr, uint32_t *vsp, int want_ref) {
    uint8_t k = 0;
    uint64_t v = pop_val(vm, fr, vsp, &k);
    if ((k == NW_VAL_REF) != (want_ref != 0)) nw_vm_trap(vm, NW_TRAP_COMPILE_ERR);
    return v;
}

static inline uint64_t peek_val(NwVM *vm, const InterpFrame *fr, uint32_t idx) {
    const InterpVal *v = &vm->interp->vals[idx];
    if (v->kind == NW_VAL_REF) return vm->gc_stack_base[fr->gc_base_idx + v->gc_slot];
    return v->val;
}

static inline uint32_t interp_type_id(NwVM *vm, const InterpFrame *fr, uint32_t ltid, uint8_t want_kind) {
    if (ltid >= fr->mod->type_count) nw_vm_trap(vm, NW_TRAP_COMPILE_ERR);
    uint32_t ctid = fr->mod->type_map[ltid];
    if (ctid >= vm->type_count || nw_ct_kind(&vm->types[ctid]) != want_kind) {
        nw_vm_trap(vm, NW_TRAP_COMPILE_ERR);
    }
    return ctid;
}

static inline int32_t interp_heap_type(NwVM *vm, const InterpFrame *fr, int32_t ht) {
    if (ht < 0) return ht;
    if ((uint32_t)ht >= fr->mod->type_count) nw_vm_trap(vm, NW_TRAP_COMPILE_ERR);
    return (int32_t)fr->mod->type_map[ht];
}

static inline void reset_gc_top(NwVM *vm, InterpFrame *fr, uint32_t target_top) {
    while (fr->gc_top > target_top) {
        fr->gc_top--;
        vm->gc_stack_base[fr->gc_base_idx + fr->gc_top] = 0;
    }
}

static inline uint32_t *cur_gc_sp(NwVM *vm, const InterpFrame *fr) {
    return vm->gc_stack_base + fr->gc_base_idx + fr->gc_top;
}

/* ---------- Numeric Bit Conversion Helpers ---------- */

static inline float u32_f32(uint32_t u)  { float f; memcpy(&f, &u, 4); return f; }
static inline uint32_t f32_u32(float f)  { uint32_t u; memcpy(&u, &f, 4); return u; }
static inline double u64_f64(uint64_t u) { double d; memcpy(&d, &u, 8); return d; }
static inline uint64_t f64_u64(double d) { uint64_t u; memcpy(&u, &d, 8); return u; }

static inline uint32_t rotl32(uint32_t x, uint32_t k) { k &= 31u; return k ? (x << k) | (x >> (32u - k)) : x; }
static inline uint32_t rotr32(uint32_t x, uint32_t k) { k &= 31u; return k ? (x >> k) | (x << (32u - k)) : x; }
static inline uint64_t rotl64(uint64_t x, uint64_t k) { k &= 63u; return k ? (x << k) | (x >> (64u - k)) : x; }
static inline uint64_t rotr64(uint64_t x, uint64_t k) { k &= 63u; return k ? (x >> k) | (x << (64u - k)) : x; }

static void store_typed_field(uint8_t *ptr, uint8_t kind, uint64_t val) {
    switch (kind) {
        case NW_VAL_I8:  ptr[0] = (uint8_t)val; break;
        case NW_VAL_I16: { uint16_t v = (uint16_t)val; memcpy(ptr, &v, 2); break; }
        case NW_VAL_I64: case NW_VAL_F64: memcpy(ptr, &val, 8); break;
        default: { uint32_t v = (uint32_t)val; memcpy(ptr, &v, 4); break; }
    }
}

static uint64_t load_typed_field(const uint8_t *ptr, uint8_t kind, int sx, uint8_t *rk) {
    switch (kind) {
        case NW_VAL_I8:  *rk = NW_VAL_I32; return sx ? (uint32_t)(int32_t)(int8_t)ptr[0] : (uint32_t)ptr[0];
        case NW_VAL_I16: {
            uint16_t v; memcpy(&v, ptr, 2); *rk = NW_VAL_I32;
            return sx ? (uint32_t)(int32_t)(int16_t)v : (uint32_t)v;
        }
        case NW_VAL_I64: case NW_VAL_F64: { uint64_t v; memcpy(&v, ptr, 8); *rk = kind; return v; }
        default: { uint32_t v; memcpy(&v, ptr, 4); *rk = kind; return v; }
    }
}

/* ---------- Backend Public Interface ---------- */

int nw_exec_init(NwVM *vm) {
    NwInterpState *is = (NwInterpState *)calloc(1, sizeof(NwInterpState));
    if (!is) return 0;
    vm->interp = is;
    return 1;
}

void nw_exec_destroy(NwVM *vm) {
    if (!vm || !vm->interp) return;
    NwInterpState *is = vm->interp;
    if (is->funcs) {
        for (uint32_t i = 0; i < is->func_cap; i++) free_interp_func(is->funcs[i]);
        free(is->funcs);
    }
    free(is->frames);
    free(is->scalars);
    free(is->vals);
    free(is->ctrls);
    free(is);
    vm->interp = NULL;
}

uint32_t nw_exec_bind_builtin_host(NwVM *vm, uint32_t func_id, NwBuiltinHostFn fn, uint32_t nargs) {
    (void)func_id; (void)fn; (void)nargs;
    return vm->host_slot_count + 1u;
}

uint32_t nw_exec_bind_custom_host(NwVM *vm, uint32_t func_id, uint32_t custom_idx, uint32_t nargs) {
    (void)func_id; (void)custom_idx; (void)nargs;
    return vm->host_slot_count + 1u;
}

void nw_exec_mark_evict_base(NwVM *vm) { (void)vm; }

void nw_exec_evict_idle(NwVM *vm) {
    if (!vm || !vm->interp || !vm->interp->funcs) return;
    NwInterpState *is = vm->interp;
    for (uint32_t i = 0; i < is->func_cap; i++) {
        free_interp_func(is->funcs[i]);
        is->funcs[i] = NULL;
    }
    vm->jit_compiled_count = 0;
}

void nw_exec_unwind(NwVM *vm, void *rip, uint64_t rbp, uint64_t rsp, uint32_t *gc_sp) {
    (void)rsp; (void)gc_sp;
    NwInterpState *is = vm->interp;
    uintptr_t packed = (uintptr_t)rip;
    is->unwind_frame_idx = (uint32_t)rbp;
    is->unwind_target_ctrl = (uint32_t)(packed >> 8);
    is->unwind_catch_kind = (uint8_t)(packed & 0x0Fu);
    is->unwind_has_payload = (uint8_t)((packed & 0x80u) != 0);
    longjmp(vm->interp_trap_jmp, INTERP_JMP_EXN);
}

/* ---------- Core Iterative Execution Loop ---------- */

static void push_frame_from_args(
    NwVM *vm,
    uint32_t func_id,
    uint32_t *fsp,
    uint32_t *vsp,
    uint32_t *csp,
    uint32_t *ssp,
    uint32_t caller_gc_top_abs,
    const uint64_t *ext_args,
    size_t ext_arg_count,
    uint8_t expects_ret
) {
    const InterpFunc *fn = interp_prepare_func(vm, func_id);
    ensure_frames(vm, *fsp + 1u);
    ensure_scalars(vm, *ssp + fn->n_scalar_locals);
    ensure_ctrls(vm, *csp + 1u);

    uint32_t gc_base_idx = caller_gc_top_abs;
    if (ext_args != NULL || *fsp == 0) {
        if (gc_base_idx + fn->n_ref_locals >= gc_stack_cap(vm)) nw_vm_trap(vm, NW_TRAP_STACK_OVERFLOW);
        uint32_t si = 0, ri = 0;
        const NwCanonType *ft = &vm->types[vm->funcs[func_id].type_id];
        const uint8_t *pkinds = &vm->sig_bytes[ft->data_off];
        for (uint32_t i = 0; i < fn->n_params; i++) {
            uint64_t av = (i < ext_arg_count && ext_args) ? ext_args[i] : 0ULL;
            if (pkinds[i] == NW_VAL_REF) vm->gc_stack_base[gc_base_idx + ri++] = (uint32_t)av;
            else vm->interp->scalars[*ssp + si++] = av;
        }
    } else {
        /* Arguments are on caller's operand stack */
        InterpFrame *caller = &vm->interp->frames[*fsp - 1u];
        if (*vsp < caller->cur_entry_vsp + fn->n_params) nw_vm_trap(vm, NW_TRAP_COMPILE_ERR);
        uint32_t arg_base = *vsp - fn->n_params;
        const NwCanonType *ft = &vm->types[vm->funcs[func_id].type_id];
        const uint8_t *pkinds = &vm->sig_bytes[ft->data_off];
        if (gc_base_idx + fn->n_ref_locals >= gc_stack_cap(vm)) nw_vm_trap(vm, NW_TRAP_STACK_OVERFLOW);
        uint32_t si = 0, ri = 0;
        for (uint32_t i = 0; i < fn->n_params; i++) {
            uint8_t ak = vm->interp->vals[arg_base + i].kind;
            if ((pkinds[i] == NW_VAL_REF) != (ak == NW_VAL_REF)) nw_vm_trap(vm, NW_TRAP_COMPILE_ERR);
            uint64_t av = peek_val(vm, caller, arg_base + i);
            if (pkinds[i] == NW_VAL_REF) vm->gc_stack_base[gc_base_idx + ri++] = (uint32_t)av;
            else vm->interp->scalars[*ssp + si++] = av;
        }
        while (*vsp > arg_base) (void)pop_val(vm, caller, vsp, NULL);
    }

    for (uint32_t i = fn->n_scalar_params; i < fn->n_scalar_locals; i++) vm->interp->scalars[*ssp + i] = 0;
    for (uint32_t i = fn->n_ref_params; i < fn->n_ref_locals; i++) vm->gc_stack_base[gc_base_idx + i] = 0;

    InterpFrame *fr = &vm->interp->frames[(*fsp)++];
    fr->fn = fn;
    fr->mod = &vm->modules[fn->mod_id];
    fr->func_id = func_id;
    fr->pc = fn->code_start;
    fr->scalar_base = *ssp;
    fr->vsp_base = *vsp;
    fr->cur_entry_vsp = *vsp;
    fr->ctrl_base = *csp;
    fr->gc_base_idx = gc_base_idx;
    fr->gc_top = fn->n_ref_locals;
    fr->fn_exn_base = vm->exn_sp;
    fr->exn_depth = 0;
    fr->caller_expects_ret = expects_ret;

    *ssp += fn->n_scalar_locals;
    vm->interp->ctrls[(*csp)++] = (InterpActiveCtrl){
        fn->code_start, fn->code_end, *vsp, fn->n_ref_locals, 0, CTRL_FUNC, fn->ret_kind
    };
}

static void interp_branch(NwVM *vm, InterpFrame *fr, uint32_t *fsp, uint32_t *vsp, uint32_t *csp, uint32_t *ssp, uint32_t label) {
    uint32_t c_depth = *csp - fr->ctrl_base;
    if (label >= c_depth) nw_vm_trap(vm, NW_TRAP_COMPILE_ERR);
    uint32_t tgt_abs = *csp - 1u - label;
    InterpActiveCtrl tgt = vm->interp->ctrls[tgt_abs];

    uint64_t res = 0;
    uint8_t has_res = (tgt.kind != CTRL_LOOP && tgt.res_kind != NW_VAL_VOID);
    if (has_res) res = pop_typed(vm, fr, vsp, tgt.res_kind == NW_VAL_REF);

    if (fr->exn_depth > tgt.entry_exn_depth) {
        vm->exn_sp -= (fr->exn_depth - tgt.entry_exn_depth);
        fr->exn_depth = tgt.entry_exn_depth;
    }

    if (tgt.kind == CTRL_FUNC) {
        *vsp = fr->vsp_base;
        *csp = fr->ctrl_base;
        *ssp = fr->scalar_base;
        reset_gc_top(vm, fr, 0);
        uint8_t ret_k = fr->fn->ret_kind;
        uint8_t exp = fr->caller_expects_ret;
        (*fsp)--;
        if (*fsp > 0 && exp && ret_k != NW_VAL_VOID) {
            InterpFrame *caller = &vm->interp->frames[*fsp - 1u];
            if (ret_k == NW_VAL_REF) push_ref(vm, caller, vsp, (uint32_t)res);
            else push_scalar(vm, vsp, ret_k, res);
        } else if (*fsp == 0 && ret_k != NW_VAL_VOID) {
            push_scalar(vm, vsp, ret_k, res);
        }
        return;
    }

    *vsp = tgt.entry_vsp;
    reset_gc_top(vm, fr, tgt.entry_gtop);
    if (tgt.kind == CTRL_LOOP) {
        *csp = tgt_abs + 1u;
        fr->cur_entry_vsp = tgt.entry_vsp;
        fr->pc = tgt.loop_pc;
        if (--vm->interrupt_ctr <= 0) nw_vm_check_interrupt(vm);
    } else {
        *csp = tgt_abs;
        fr->cur_entry_vsp = (*csp > fr->ctrl_base) ? vm->interp->ctrls[*csp - 1u].entry_vsp : fr->vsp_base;
        fr->pc = tgt.end_pc;
        if (has_res) {
            if (tgt.res_kind == NW_VAL_REF) push_ref(vm, fr, vsp, (uint32_t)res);
            else push_scalar(vm, vsp, tgt.res_kind, res);
        }
    }
}

static void interp_call_func(
    NwVM *vm,
    uint32_t fid,
    uint32_t *fsp,
    uint32_t *vsp,
    uint32_t *csp,
    uint32_t *ssp,
    int is_tail
) {
    if (fid >= vm->func_count) nw_vm_trap(vm, NW_TRAP_COMPILE_ERR);
    if (--vm->interrupt_ctr <= 0) nw_vm_check_interrupt(vm);

    if (vm->func_offs[fid] != 0) {
        /* Host import call */
        const NwHostSlot *hs = &vm->host_slots[vm->func_offs[fid] - 1u];
        const NwCanonType *ft = &vm->types[vm->funcs[fid].type_id];
        InterpFrame *caller = &vm->interp->frames[*fsp - 1u];
        uint64_t raw_args[16] = {0};
        uint32_t n = ft->count;
        if (n > 16) nw_vm_trap(vm, NW_TRAP_COMPILE_ERR);
        const uint8_t *pkinds = &vm->sig_bytes[ft->data_off];
        for (uint32_t i = n; i > 0; i--) {
            raw_args[i - 1u] = pop_typed(vm, caller, vsp, pkinds[i - 1u] == NW_VAL_REF);
        }
        uint64_t res = hs->is_custom
            ? nw_host_invoke_custom(vm, hs->custom_idx, raw_args)
            : (uint64_t)(uint32_t)hs->builtin_fn(vm, raw_args);
        if ((uint8_t)ft->size_bytes != NW_VAL_VOID) {
            if ((uint8_t)ft->size_bytes == NW_VAL_REF) push_ref(vm, caller, vsp, (uint32_t)res);
            else push_scalar(vm, vsp, (uint8_t)ft->size_bytes, res);
        }
        if (is_tail) {
            uint32_t lbl = (*csp - caller->ctrl_base) - 1u;
            interp_branch(vm, caller, fsp, vsp, csp, ssp, lbl);
        }
        return;
    }

    InterpFrame *caller = &vm->interp->frames[*fsp - 1u];
    if (is_tail) {
        if (caller->exn_depth > 0) {
            vm->exn_sp -= caller->exn_depth;
            caller->exn_depth = 0;
        }
        *csp = caller->ctrl_base + 1u;
        caller->cur_entry_vsp = caller->vsp_base;
        caller->pc = caller->fn->code_end - 1u;
    }
    uint32_t gc_abs = caller->gc_base_idx + caller->gc_top;
    push_frame_from_args(vm, fid, fsp, vsp, csp, ssp, gc_abs, NULL, 0, 1);
}

static void interp_exec_mem(NwVM *vm, InterpFrame *fr, uint32_t *vsp, uint8_t op, uint32_t mem_off) {
    int is_store = (op >= 0x36);
    uint64_t val = is_store ? pop_scalar(vm, fr, vsp) : 0;
    uint32_t addr = (uint32_t)pop_scalar(vm, fr, vsp);
    uint32_t width = 4;
    if (op == 0x2C || op == 0x2D || op == 0x30 || op == 0x31 || op == 0x3A || op == 0x3C) width = 1;
    else if (op == 0x2E || op == 0x2F || op == 0x32 || op == 0x33 || op == 0x3B || op == 0x3D) width = 2;
    else if (op == 0x29 || op == 0x2B || op == 0x37 || op == 0x39) width = 8;

    uint64_t ea = (uint64_t)addr + (uint64_t)mem_off;
    if (!vm->has_memory || ea + width > vm->mem_size) nw_vm_trap(vm, NW_TRAP_OOB_MEMORY);
    uint8_t *p = vm->mem_base + ea;

    if (!is_store) {
        uint64_t r = 0; uint8_t rk = NW_VAL_I32;
        switch (op) {
            case 0x28: { uint32_t v; memcpy(&v, p, 4); r = v; rk = NW_VAL_I32; break; }
            case 0x29: { uint64_t v; memcpy(&v, p, 8); r = v; rk = NW_VAL_I64; break; }
            case 0x2A: { uint32_t v; memcpy(&v, p, 4); r = v; rk = NW_VAL_F32; break; }
            case 0x2B: { uint64_t v; memcpy(&v, p, 8); r = v; rk = NW_VAL_F64; break; }
            case 0x2C: r = (uint32_t)(int32_t)(int8_t)p[0]; rk = NW_VAL_I32; break;
            case 0x2D: r = (uint32_t)p[0]; rk = NW_VAL_I32; break;
            case 0x2E: { int16_t v; memcpy(&v, p, 2); r = (uint32_t)(int32_t)v; rk = NW_VAL_I32; break; }
            case 0x2F: { uint16_t v; memcpy(&v, p, 2); r = (uint32_t)v; rk = NW_VAL_I32; break; }
            case 0x30: r = (uint64_t)(int64_t)(int8_t)p[0]; rk = NW_VAL_I64; break;
            case 0x31: r = (uint64_t)p[0]; rk = NW_VAL_I64; break;
            case 0x32: { int16_t v; memcpy(&v, p, 2); r = (uint64_t)(int64_t)v; rk = NW_VAL_I64; break; }
            case 0x33: { uint16_t v; memcpy(&v, p, 2); r = (uint64_t)v; rk = NW_VAL_I64; break; }
            case 0x34: { int32_t v; memcpy(&v, p, 4); r = (uint64_t)(int64_t)v; rk = NW_VAL_I64; break; }
            case 0x35: { uint32_t v; memcpy(&v, p, 4); r = (uint64_t)v; rk = NW_VAL_I64; break; }
        }
        push_scalar(vm, vsp, rk, r);
    } else {
        if (width == 1) p[0] = (uint8_t)val;
        else if (width == 2) { uint16_t v = (uint16_t)val; memcpy(p, &v, 2); }
        else if (width == 4) { uint32_t v = (uint32_t)val; memcpy(p, &v, 4); }
        else memcpy(p, &val, 8);
    }
}

static void interp_exec_numeric(NwVM *vm, InterpFrame *fr, uint32_t *vsp, uint8_t op) {
    if (op == 0x45) { uint32_t a = (uint32_t)pop_scalar(vm, fr, vsp); push_scalar(vm, vsp, NW_VAL_I32, a == 0 ? 1u : 0u); return; }
    if (op == 0x50) { uint64_t a = pop_scalar(vm, fr, vsp); push_scalar(vm, vsp, NW_VAL_I32, a == 0 ? 1u : 0u); return; }

    if (op >= 0x46 && op <= 0x4F) {
        uint32_t b = (uint32_t)pop_scalar(vm, fr, vsp), a = (uint32_t)pop_scalar(vm, fr, vsp);
        int r = 0;
        switch (op) {
            case 0x46: r = (a == b); break; case 0x47: r = (a != b); break;
            case 0x48: r = ((int32_t)a < (int32_t)b); break; case 0x49: r = (a < b); break;
            case 0x4A: r = ((int32_t)a > (int32_t)b); break; case 0x4B: r = (a > b); break;
            case 0x4C: r = ((int32_t)a <= (int32_t)b); break; case 0x4D: r = (a <= b); break;
            case 0x4E: r = ((int32_t)a >= (int32_t)b); break; case 0x4F: r = (a >= b); break;
        }
        push_scalar(vm, vsp, NW_VAL_I32, (uint32_t)r); return;
    }
    if (op >= 0x51 && op <= 0x5A) {
        uint64_t b = pop_scalar(vm, fr, vsp), a = pop_scalar(vm, fr, vsp);
        int r = 0;
        switch (op) {
            case 0x51: r = (a == b); break; case 0x52: r = (a != b); break;
            case 0x53: r = ((int64_t)a < (int64_t)b); break; case 0x54: r = (a < b); break;
            case 0x55: r = ((int64_t)a > (int64_t)b); break; case 0x56: r = (a > b); break;
            case 0x57: r = ((int64_t)a <= (int64_t)b); break; case 0x58: r = (a <= b); break;
            case 0x59: r = ((int64_t)a >= (int64_t)b); break; case 0x5A: r = (a >= b); break;
        }
        push_scalar(vm, vsp, NW_VAL_I32, (uint32_t)r); return;
    }
    if (op >= 0x5B && op <= 0x60) {
        float b = u32_f32((uint32_t)pop_scalar(vm, fr, vsp)), a = u32_f32((uint32_t)pop_scalar(vm, fr, vsp));
        int r = 0;
        switch (op) {
            case 0x5B: r = (a == b); break; case 0x5C: r = (a != b); break;
            case 0x5D: r = (a < b); break;  case 0x5E: r = (a > b); break;
            case 0x5F: r = (a <= b); break; case 0x60: r = (a >= b); break;
        }
        push_scalar(vm, vsp, NW_VAL_I32, (uint32_t)r); return;
    }
    if (op >= 0x61 && op <= 0x66) {
        double b = u64_f64(pop_scalar(vm, fr, vsp)), a = u64_f64(pop_scalar(vm, fr, vsp));
        int r = 0;
        switch (op) {
            case 0x61: r = (a == b); break; case 0x62: r = (a != b); break;
            case 0x63: r = (a < b); break;  case 0x64: r = (a > b); break;
            case 0x65: r = (a <= b); break; case 0x66: r = (a >= b); break;
        }
        push_scalar(vm, vsp, NW_VAL_I32, (uint32_t)r); return;
    }

    switch (op) {
        case 0x67: push_scalar(vm, vsp, NW_VAL_I32, nw_hlp_i32_clz((uint32_t)pop_scalar(vm, fr, vsp))); return;
        case 0x68: push_scalar(vm, vsp, NW_VAL_I32, nw_hlp_i32_ctz((uint32_t)pop_scalar(vm, fr, vsp))); return;
        case 0x69: push_scalar(vm, vsp, NW_VAL_I32, nw_hlp_i32_popcnt((uint32_t)pop_scalar(vm, fr, vsp))); return;
        case 0x6A: { uint32_t b = (uint32_t)pop_scalar(vm, fr, vsp), a = (uint32_t)pop_scalar(vm, fr, vsp); push_scalar(vm, vsp, NW_VAL_I32, a + b); return; }
        case 0x6B: { uint32_t b = (uint32_t)pop_scalar(vm, fr, vsp), a = (uint32_t)pop_scalar(vm, fr, vsp); push_scalar(vm, vsp, NW_VAL_I32, a - b); return; }
        case 0x6C: { uint32_t b = (uint32_t)pop_scalar(vm, fr, vsp), a = (uint32_t)pop_scalar(vm, fr, vsp); push_scalar(vm, vsp, NW_VAL_I32, a * b); return; }
        case 0x6D: {
            int32_t b = (int32_t)pop_scalar(vm, fr, vsp), a = (int32_t)pop_scalar(vm, fr, vsp);
            if (b == 0) nw_vm_trap(vm, NW_TRAP_DIV_ZERO);
            if (a == INT32_MIN && b == -1) nw_vm_trap(vm, NW_TRAP_INT_OVERFLOW);
            push_scalar(vm, vsp, NW_VAL_I32, (uint32_t)(a / b)); return;
        }
        case 0x6E: {
            uint32_t b = (uint32_t)pop_scalar(vm, fr, vsp), a = (uint32_t)pop_scalar(vm, fr, vsp);
            if (b == 0) nw_vm_trap(vm, NW_TRAP_DIV_ZERO);
            push_scalar(vm, vsp, NW_VAL_I32, a / b); return;
        }
        case 0x6F: {
            int32_t b = (int32_t)pop_scalar(vm, fr, vsp), a = (int32_t)pop_scalar(vm, fr, vsp);
            if (b == 0) nw_vm_trap(vm, NW_TRAP_DIV_ZERO);
            push_scalar(vm, vsp, NW_VAL_I32, (a == INT32_MIN && b == -1) ? 0u : (uint32_t)(a % b)); return;
        }
        case 0x70: {
            uint32_t b = (uint32_t)pop_scalar(vm, fr, vsp), a = (uint32_t)pop_scalar(vm, fr, vsp);
            if (b == 0) nw_vm_trap(vm, NW_TRAP_DIV_ZERO);
            push_scalar(vm, vsp, NW_VAL_I32, a % b); return;
        }
        case 0x71: { uint32_t b = (uint32_t)pop_scalar(vm, fr, vsp), a = (uint32_t)pop_scalar(vm, fr, vsp); push_scalar(vm, vsp, NW_VAL_I32, a & b); return; }
        case 0x72: { uint32_t b = (uint32_t)pop_scalar(vm, fr, vsp), a = (uint32_t)pop_scalar(vm, fr, vsp); push_scalar(vm, vsp, NW_VAL_I32, a | b); return; }
        case 0x73: { uint32_t b = (uint32_t)pop_scalar(vm, fr, vsp), a = (uint32_t)pop_scalar(vm, fr, vsp); push_scalar(vm, vsp, NW_VAL_I32, a ^ b); return; }
        case 0x74: { uint32_t b = (uint32_t)pop_scalar(vm, fr, vsp), a = (uint32_t)pop_scalar(vm, fr, vsp); push_scalar(vm, vsp, NW_VAL_I32, a << (b & 31u)); return; }
        case 0x75: { uint32_t b = (uint32_t)pop_scalar(vm, fr, vsp); int32_t a = (int32_t)pop_scalar(vm, fr, vsp); push_scalar(vm, vsp, NW_VAL_I32, (uint32_t)(a >> (b & 31u))); return; }
        case 0x76: { uint32_t b = (uint32_t)pop_scalar(vm, fr, vsp), a = (uint32_t)pop_scalar(vm, fr, vsp); push_scalar(vm, vsp, NW_VAL_I32, a >> (b & 31u)); return; }
        case 0x77: { uint32_t b = (uint32_t)pop_scalar(vm, fr, vsp), a = (uint32_t)pop_scalar(vm, fr, vsp); push_scalar(vm, vsp, NW_VAL_I32, rotl32(a, b)); return; }
        case 0x78: { uint32_t b = (uint32_t)pop_scalar(vm, fr, vsp), a = (uint32_t)pop_scalar(vm, fr, vsp); push_scalar(vm, vsp, NW_VAL_I32, rotr32(a, b)); return; }

        case 0x79: push_scalar(vm, vsp, NW_VAL_I64, nw_hlp_i64_clz(pop_scalar(vm, fr, vsp))); return;
        case 0x7A: push_scalar(vm, vsp, NW_VAL_I64, nw_hlp_i64_ctz(pop_scalar(vm, fr, vsp))); return;
        case 0x7B: push_scalar(vm, vsp, NW_VAL_I64, nw_hlp_i64_popcnt(pop_scalar(vm, fr, vsp))); return;
        case 0x7C: { uint64_t b = pop_scalar(vm, fr, vsp), a = pop_scalar(vm, fr, vsp); push_scalar(vm, vsp, NW_VAL_I64, a + b); return; }
        case 0x7D: { uint64_t b = pop_scalar(vm, fr, vsp), a = pop_scalar(vm, fr, vsp); push_scalar(vm, vsp, NW_VAL_I64, a - b); return; }
        case 0x7E: { uint64_t b = pop_scalar(vm, fr, vsp), a = pop_scalar(vm, fr, vsp); push_scalar(vm, vsp, NW_VAL_I64, a * b); return; }
        case 0x7F: {
            int64_t b = (int64_t)pop_scalar(vm, fr, vsp), a = (int64_t)pop_scalar(vm, fr, vsp);
            if (b == 0) nw_vm_trap(vm, NW_TRAP_DIV_ZERO);
            if (a == INT64_MIN && b == -1) nw_vm_trap(vm, NW_TRAP_INT_OVERFLOW);
            push_scalar(vm, vsp, NW_VAL_I64, (uint64_t)(a / b)); return;
        }
        case 0x80: {
            uint64_t b = pop_scalar(vm, fr, vsp), a = pop_scalar(vm, fr, vsp);
            if (b == 0) nw_vm_trap(vm, NW_TRAP_DIV_ZERO);
            push_scalar(vm, vsp, NW_VAL_I64, a / b); return;
        }
        case 0x81: {
            int64_t b = (int64_t)pop_scalar(vm, fr, vsp), a = (int64_t)pop_scalar(vm, fr, vsp);
            if (b == 0) nw_vm_trap(vm, NW_TRAP_DIV_ZERO);
            push_scalar(vm, vsp, NW_VAL_I64, (a == INT64_MIN && b == -1) ? 0ULL : (uint64_t)(a % b)); return;
        }
        case 0x82: {
            uint64_t b = pop_scalar(vm, fr, vsp), a = pop_scalar(vm, fr, vsp);
            if (b == 0) nw_vm_trap(vm, NW_TRAP_DIV_ZERO);
            push_scalar(vm, vsp, NW_VAL_I64, a % b); return;
        }
        case 0x83: { uint64_t b = pop_scalar(vm, fr, vsp), a = pop_scalar(vm, fr, vsp); push_scalar(vm, vsp, NW_VAL_I64, a & b); return; }
        case 0x84: { uint64_t b = pop_scalar(vm, fr, vsp), a = pop_scalar(vm, fr, vsp); push_scalar(vm, vsp, NW_VAL_I64, a | b); return; }
        case 0x85: { uint64_t b = pop_scalar(vm, fr, vsp), a = pop_scalar(vm, fr, vsp); push_scalar(vm, vsp, NW_VAL_I64, a ^ b); return; }
        case 0x86: { uint64_t b = pop_scalar(vm, fr, vsp), a = pop_scalar(vm, fr, vsp); push_scalar(vm, vsp, NW_VAL_I64, a << (b & 63u)); return; }
        case 0x87: { uint64_t b = pop_scalar(vm, fr, vsp); int64_t a = (int64_t)pop_scalar(vm, fr, vsp); push_scalar(vm, vsp, NW_VAL_I64, (uint64_t)(a >> (b & 63u))); return; }
        case 0x88: { uint64_t b = pop_scalar(vm, fr, vsp), a = pop_scalar(vm, fr, vsp); push_scalar(vm, vsp, NW_VAL_I64, a >> (b & 63u)); return; }
        case 0x89: { uint64_t b = pop_scalar(vm, fr, vsp), a = pop_scalar(vm, fr, vsp); push_scalar(vm, vsp, NW_VAL_I64, rotl64(a, b)); return; }
        case 0x8A: { uint64_t b = pop_scalar(vm, fr, vsp), a = pop_scalar(vm, fr, vsp); push_scalar(vm, vsp, NW_VAL_I64, rotr64(a, b)); return; }

        case 0x8B: push_scalar(vm, vsp, NW_VAL_F32, (uint32_t)pop_scalar(vm, fr, vsp) & 0x7FFFFFFFu); return;
        case 0x8C: push_scalar(vm, vsp, NW_VAL_F32, (uint32_t)pop_scalar(vm, fr, vsp) ^ 0x80000000u); return;
        case 0x8D: push_scalar(vm, vsp, NW_VAL_F32, nw_hlp_f32_ceil((uint32_t)pop_scalar(vm, fr, vsp))); return;
        case 0x8E: push_scalar(vm, vsp, NW_VAL_F32, nw_hlp_f32_floor((uint32_t)pop_scalar(vm, fr, vsp))); return;
        case 0x8F: push_scalar(vm, vsp, NW_VAL_F32, nw_hlp_f32_trunc((uint32_t)pop_scalar(vm, fr, vsp))); return;
        case 0x90: push_scalar(vm, vsp, NW_VAL_F32, nw_hlp_f32_nearest((uint32_t)pop_scalar(vm, fr, vsp))); return;
        case 0x91: push_scalar(vm, vsp, NW_VAL_F32, f32_u32(sqrtf(u32_f32((uint32_t)pop_scalar(vm, fr, vsp))))); return;
        case 0x92: { float b = u32_f32((uint32_t)pop_scalar(vm, fr, vsp)), a = u32_f32((uint32_t)pop_scalar(vm, fr, vsp)); push_scalar(vm, vsp, NW_VAL_F32, f32_u32(a + b)); return; }
        case 0x93: { float b = u32_f32((uint32_t)pop_scalar(vm, fr, vsp)), a = u32_f32((uint32_t)pop_scalar(vm, fr, vsp)); push_scalar(vm, vsp, NW_VAL_F32, f32_u32(a - b)); return; }
        case 0x94: { float b = u32_f32((uint32_t)pop_scalar(vm, fr, vsp)), a = u32_f32((uint32_t)pop_scalar(vm, fr, vsp)); push_scalar(vm, vsp, NW_VAL_F32, f32_u32(a * b)); return; }
        case 0x95: { float b = u32_f32((uint32_t)pop_scalar(vm, fr, vsp)), a = u32_f32((uint32_t)pop_scalar(vm, fr, vsp)); push_scalar(vm, vsp, NW_VAL_F32, f32_u32(a / b)); return; }
        case 0x96: { uint32_t b = (uint32_t)pop_scalar(vm, fr, vsp), a = (uint32_t)pop_scalar(vm, fr, vsp); push_scalar(vm, vsp, NW_VAL_F32, nw_hlp_f32_min(a, b)); return; }
        case 0x97: { uint32_t b = (uint32_t)pop_scalar(vm, fr, vsp), a = (uint32_t)pop_scalar(vm, fr, vsp); push_scalar(vm, vsp, NW_VAL_F32, nw_hlp_f32_max(a, b)); return; }
        case 0x98: { uint32_t b = (uint32_t)pop_scalar(vm, fr, vsp), a = (uint32_t)pop_scalar(vm, fr, vsp); push_scalar(vm, vsp, NW_VAL_F32, (a & 0x7FFFFFFFu) | (b & 0x80000000u)); return; }

        case 0x99: push_scalar(vm, vsp, NW_VAL_F64, pop_scalar(vm, fr, vsp) & 0x7FFFFFFFFFFFFFFFULL); return;
        case 0x9A: push_scalar(vm, vsp, NW_VAL_F64, pop_scalar(vm, fr, vsp) ^ 0x8000000000000000ULL); return;
        case 0x9B: push_scalar(vm, vsp, NW_VAL_F64, nw_hlp_f64_ceil(pop_scalar(vm, fr, vsp))); return;
        case 0x9C: push_scalar(vm, vsp, NW_VAL_F64, nw_hlp_f64_floor(pop_scalar(vm, fr, vsp))); return;
        case 0x9D: push_scalar(vm, vsp, NW_VAL_F64, nw_hlp_f64_trunc(pop_scalar(vm, fr, vsp))); return;
        case 0x9E: push_scalar(vm, vsp, NW_VAL_F64, nw_hlp_f64_nearest(pop_scalar(vm, fr, vsp))); return;
        case 0x9F: push_scalar(vm, vsp, NW_VAL_F64, f64_u64(sqrt(u64_f64(pop_scalar(vm, fr, vsp))))); return;
        case 0xA0: { double b = u64_f64(pop_scalar(vm, fr, vsp)), a = u64_f64(pop_scalar(vm, fr, vsp)); push_scalar(vm, vsp, NW_VAL_F64, f64_u64(a + b)); return; }
        case 0xA1: { double b = u64_f64(pop_scalar(vm, fr, vsp)), a = u64_f64(pop_scalar(vm, fr, vsp)); push_scalar(vm, vsp, NW_VAL_F64, f64_u64(a - b)); return; }
        case 0xA2: { double b = u64_f64(pop_scalar(vm, fr, vsp)), a = u64_f64(pop_scalar(vm, fr, vsp)); push_scalar(vm, vsp, NW_VAL_F64, f64_u64(a * b)); return; }
        case 0xA3: { double b = u64_f64(pop_scalar(vm, fr, vsp)), a = u64_f64(pop_scalar(vm, fr, vsp)); push_scalar(vm, vsp, NW_VAL_F64, f64_u64(a / b)); return; }
        case 0xA4: { uint64_t b = pop_scalar(vm, fr, vsp), a = pop_scalar(vm, fr, vsp); push_scalar(vm, vsp, NW_VAL_F64, nw_hlp_f64_min(a, b)); return; }
        case 0xA5: { uint64_t b = pop_scalar(vm, fr, vsp), a = pop_scalar(vm, fr, vsp); push_scalar(vm, vsp, NW_VAL_F64, nw_hlp_f64_max(a, b)); return; }
        case 0xA6: { uint64_t b = pop_scalar(vm, fr, vsp), a = pop_scalar(vm, fr, vsp); push_scalar(vm, vsp, NW_VAL_F64, (a & 0x7FFFFFFFFFFFFFFFULL) | (b & 0x8000000000000000ULL)); return; }

        case 0xA7: push_scalar(vm, vsp, NW_VAL_I32, (uint32_t)pop_scalar(vm, fr, vsp)); return;
        case 0xA8: push_scalar(vm, vsp, NW_VAL_I32, (uint32_t)nw_hlp_i32_trunc_f32_s(vm, (uint32_t)pop_scalar(vm, fr, vsp))); return;
        case 0xA9: push_scalar(vm, vsp, NW_VAL_I32, nw_hlp_i32_trunc_f32_u(vm, (uint32_t)pop_scalar(vm, fr, vsp))); return;
        case 0xAA: push_scalar(vm, vsp, NW_VAL_I32, (uint32_t)nw_hlp_i32_trunc_f64_s(vm, pop_scalar(vm, fr, vsp))); return;
        case 0xAB: push_scalar(vm, vsp, NW_VAL_I32, nw_hlp_i32_trunc_f64_u(vm, pop_scalar(vm, fr, vsp))); return;
        case 0xAC: push_scalar(vm, vsp, NW_VAL_I64, (uint64_t)(int64_t)(int32_t)pop_scalar(vm, fr, vsp)); return;
        case 0xAD: push_scalar(vm, vsp, NW_VAL_I64, (uint64_t)(uint32_t)pop_scalar(vm, fr, vsp)); return;
        case 0xAE: push_scalar(vm, vsp, NW_VAL_I64, (uint64_t)nw_hlp_i64_trunc_f32_s(vm, (uint32_t)pop_scalar(vm, fr, vsp))); return;
        case 0xAF: push_scalar(vm, vsp, NW_VAL_I64, nw_hlp_i64_trunc_f32_u(vm, (uint32_t)pop_scalar(vm, fr, vsp))); return;
        case 0xB0: push_scalar(vm, vsp, NW_VAL_I64, (uint64_t)nw_hlp_i64_trunc_f64_s(vm, pop_scalar(vm, fr, vsp))); return;
        case 0xB1: push_scalar(vm, vsp, NW_VAL_I64, nw_hlp_i64_trunc_f64_u(vm, pop_scalar(vm, fr, vsp))); return;
        case 0xB2: push_scalar(vm, vsp, NW_VAL_F32, f32_u32((float)(int32_t)pop_scalar(vm, fr, vsp))); return;
        case 0xB3: push_scalar(vm, vsp, NW_VAL_F32, f32_u32((float)(uint32_t)pop_scalar(vm, fr, vsp))); return;
        case 0xB4: push_scalar(vm, vsp, NW_VAL_F32, f32_u32((float)(int64_t)pop_scalar(vm, fr, vsp))); return;
        case 0xB5: push_scalar(vm, vsp, NW_VAL_F32, nw_hlp_f32_convert_i64_u(pop_scalar(vm, fr, vsp))); return;
        case 0xB6: push_scalar(vm, vsp, NW_VAL_F32, f32_u32((float)u64_f64(pop_scalar(vm, fr, vsp)))); return;
        case 0xB7: push_scalar(vm, vsp, NW_VAL_F64, f64_u64((double)(int32_t)pop_scalar(vm, fr, vsp))); return;
        case 0xB8: push_scalar(vm, vsp, NW_VAL_F64, f64_u64((double)(uint32_t)pop_scalar(vm, fr, vsp))); return;
        case 0xB9: push_scalar(vm, vsp, NW_VAL_F64, f64_u64((double)(int64_t)pop_scalar(vm, fr, vsp))); return;
        case 0xBA: push_scalar(vm, vsp, NW_VAL_F64, nw_hlp_f64_convert_i64_u(pop_scalar(vm, fr, vsp))); return;
        case 0xBB: push_scalar(vm, vsp, NW_VAL_F64, f64_u64((double)u32_f32((uint32_t)pop_scalar(vm, fr, vsp)))); return;
        case 0xBC: push_scalar(vm, vsp, NW_VAL_I32, (uint32_t)pop_scalar(vm, fr, vsp)); return;
        case 0xBD: push_scalar(vm, vsp, NW_VAL_I64, pop_scalar(vm, fr, vsp)); return;
        case 0xBE: push_scalar(vm, vsp, NW_VAL_F32, (uint32_t)pop_scalar(vm, fr, vsp)); return;
        case 0xBF: push_scalar(vm, vsp, NW_VAL_F64, pop_scalar(vm, fr, vsp)); return;
        case 0xC0: push_scalar(vm, vsp, NW_VAL_I32, (uint32_t)(int32_t)(int8_t)pop_scalar(vm, fr, vsp)); return;
        case 0xC1: push_scalar(vm, vsp, NW_VAL_I32, (uint32_t)(int32_t)(int16_t)pop_scalar(vm, fr, vsp)); return;
        case 0xC2: push_scalar(vm, vsp, NW_VAL_I64, (uint64_t)(int64_t)(int8_t)pop_scalar(vm, fr, vsp)); return;
        case 0xC3: push_scalar(vm, vsp, NW_VAL_I64, (uint64_t)(int64_t)(int16_t)pop_scalar(vm, fr, vsp)); return;
        case 0xC4: push_scalar(vm, vsp, NW_VAL_I64, (uint64_t)(int64_t)(int32_t)pop_scalar(vm, fr, vsp)); return;
        default: nw_vm_trap(vm, NW_TRAP_COMPILE_ERR);
    }
}

static void interp_exec_gc(NwVM *vm, InterpFrame *fr, uint32_t *fsp, uint32_t *vsp, uint32_t *csp, uint32_t *ssp) {
    const uint8_t *code = fr->fn->code;
    uint32_t end = fr->fn->code_end;
    int err = 0;
    uint32_t sub = rd_uleb32(code, &fr->pc, end, &err);
    if (err) nw_vm_trap(vm, NW_TRAP_COMPILE_ERR);
    switch (sub) {
        case 0: case 1: {
            uint32_t ltid = rd_uleb32(code, &fr->pc, end, &err);
            if (err) nw_vm_trap(vm, NW_TRAP_COMPILE_ERR);
            uint32_t ctid = interp_type_id(vm, fr, ltid, NW_TYPE_STRUCT);
            const NwCanonType *ct = &vm->types[ctid];
            uint32_t nf = (sub == 0) ? ct->count : 0;
            if (*vsp < fr->cur_entry_vsp + nf) nw_vm_trap(vm, NW_TRAP_COMPILE_ERR);
            uint32_t base_sp = *vsp - nf;
            const NwFieldDesc *fs = &vm->fields[ct->data_off];
            for (uint32_t i = 0; i < nf; i++) {
                uint8_t ak = vm->interp->vals[base_sp + i].kind;
                if ((fs[i].kind == NW_VAL_REF) != (ak == NW_VAL_REF)) nw_vm_trap(vm, NW_TRAP_COMPILE_ERR);
            }
            /* Keep field values rooted on stack during allocation! */
            uint32_t ref = nw_gc_alloc_slow(vm, ct->size_bytes, ctid, 0, cur_gc_sp(vm, fr));
            if (sub == 0 && nf > 0) {
                uint8_t *obj = vm->gc_base + ref;
                for (uint32_t i = 0; i < nf; i++) {
                    store_typed_field(obj + fs[i].offset, fs[i].kind, peek_val(vm, fr, base_sp + i));
                }
                while (*vsp > base_sp) (void)pop_val(vm, fr, vsp, NULL);
            }
            push_ref(vm, fr, vsp, ref);
            return;
        }
        case 2: case 3: case 4: {
            uint32_t ltid = rd_uleb32(code, &fr->pc, end, &err);
            uint32_t fidx = rd_uleb32(code, &fr->pc, end, &err);
            if (err) nw_vm_trap(vm, NW_TRAP_COMPILE_ERR);
            uint32_t ctid = interp_type_id(vm, fr, ltid, NW_TYPE_STRUCT);
            const NwCanonType *ct = &vm->types[ctid];
            if (fidx >= ct->count) nw_vm_trap(vm, NW_TRAP_COMPILE_ERR);
            uint32_t ref = pop_ref(vm, fr, vsp);
            nw_hlp_check_obj_type(vm, ref, ctid);
            NwFieldDesc fd = vm->fields[ct->data_off + fidx];
            uint8_t rk = NW_VAL_I32;
            uint64_t v = load_typed_field(vm->gc_base + ref + fd.offset, fd.kind, sub == 3, &rk);
            if (rk == NW_VAL_REF) push_ref(vm, fr, vsp, (uint32_t)v);
            else push_scalar(vm, vsp, rk, v);
            return;
        }
        case 5: {
            uint32_t ltid = rd_uleb32(code, &fr->pc, end, &err);
            uint32_t fidx = rd_uleb32(code, &fr->pc, end, &err);
            if (err) nw_vm_trap(vm, NW_TRAP_COMPILE_ERR);
            uint32_t ctid = interp_type_id(vm, fr, ltid, NW_TYPE_STRUCT);
            const NwCanonType *ct = &vm->types[ctid];
            if (fidx >= ct->count) nw_vm_trap(vm, NW_TRAP_COMPILE_ERR);
            NwFieldDesc fd = vm->fields[ct->data_off + fidx];
            uint64_t val = pop_typed(vm, fr, vsp, fd.kind == NW_VAL_REF);
            uint32_t ref = pop_ref(vm, fr, vsp);
            nw_hlp_check_obj_type(vm, ref, ctid);
            store_typed_field(vm->gc_base + ref + fd.offset, fd.kind, val);
            return;
        }
        case 6: case 7: {
            uint32_t ltid = rd_uleb32(code, &fr->pc, end, &err);
            if (err) nw_vm_trap(vm, NW_TRAP_COMPILE_ERR);
            uint32_t ctid = interp_type_id(vm, fr, ltid, NW_TYPE_ARRAY);
            const NwCanonType *ct = &vm->types[ctid];
            uint32_t len = (uint32_t)pop_scalar(vm, fr, vsp);
            if (sub == 6) {
                if (*vsp <= fr->cur_entry_vsp) nw_vm_trap(vm, NW_TRAP_COMPILE_ERR);
                uint8_t ik = vm->interp->vals[*vsp - 1u].kind;
                if ((ct->size_bytes == NW_VAL_REF) != (ik == NW_VAL_REF)) nw_vm_trap(vm, NW_TRAP_COMPILE_ERR);
            }
            /* init value stays rooted on stack across alloc! */
            uint32_t ref = nw_gc_alloc_array(vm, ctid, len, cur_gc_sp(vm, fr));
            if (sub == 6) {
                uint64_t init = pop_typed(vm, fr, vsp, ct->size_bytes == NW_VAL_REF);
                nw_hlp_array_fill(vm, ref, 0, init, len, ctid);
            }
            push_ref(vm, fr, vsp, ref);
            return;
        }
        case 8: {
            uint32_t ltid = rd_uleb32(code, &fr->pc, end, &err);
            uint32_t alen = rd_uleb32(code, &fr->pc, end, &err);
            if (err || alen > 4096u) nw_vm_trap(vm, NW_TRAP_COMPILE_ERR);
            uint32_t ctid = interp_type_id(vm, fr, ltid, NW_TYPE_ARRAY);
            const NwCanonType *ct = &vm->types[ctid];
            if (*vsp < fr->cur_entry_vsp + alen) nw_vm_trap(vm, NW_TRAP_COMPILE_ERR);
            uint32_t base_sp = *vsp - alen;
            for (uint32_t i = 0; i < alen; i++) {
                uint8_t ek = vm->interp->vals[base_sp + i].kind;
                if ((ct->size_bytes == NW_VAL_REF) != (ek == NW_VAL_REF)) nw_vm_trap(vm, NW_TRAP_COMPILE_ERR);
            }
            uint32_t ref = nw_gc_alloc_array(vm, ctid, alen, cur_gc_sp(vm, fr));
            uint8_t *p = vm->gc_base + ref + NW_OBJ_HDR_BYTES;
            for (uint32_t i = 0; i < alen; i++) {
                store_typed_field(p + (size_t)i * ct->count, (uint8_t)ct->size_bytes, peek_val(vm, fr, base_sp + i));
            }
            while (*vsp > base_sp) (void)pop_val(vm, fr, vsp, NULL);
            push_ref(vm, fr, vsp, ref);
            return;
        }
        case 9: {
            uint32_t ltid = rd_uleb32(code, &fr->pc, end, &err);
            uint32_t didx = rd_uleb32(code, &fr->pc, end, &err);
            if (err) nw_vm_trap(vm, NW_TRAP_COMPILE_ERR);
            uint32_t ctid = interp_type_id(vm, fr, ltid, NW_TYPE_ARRAY);
            if (vm->types[ctid].size_bytes == NW_VAL_REF) nw_vm_trap(vm, NW_TRAP_COMPILE_ERR);
            uint32_t len = (uint32_t)pop_scalar(vm, fr, vsp);
            uint32_t off = (uint32_t)pop_scalar(vm, fr, vsp);
            uint32_t ref = nw_gc_alloc_array_data(vm, fr->fn->mod_id, ctid, didx, off, len, cur_gc_sp(vm, fr));
            push_ref(vm, fr, vsp, ref);
            return;
        }
        case 11: case 12: case 13: {
            uint32_t ltid = rd_uleb32(code, &fr->pc, end, &err);
            if (err) nw_vm_trap(vm, NW_TRAP_COMPILE_ERR);
            uint32_t ctid = interp_type_id(vm, fr, ltid, NW_TYPE_ARRAY);
            const NwCanonType *ct = &vm->types[ctid];
            uint32_t idx = (uint32_t)pop_scalar(vm, fr, vsp);
            uint32_t ref = pop_ref(vm, fr, vsp);
            nw_hlp_check_obj_type(vm, ref, ctid);
            NwObjHeader *h = (NwObjHeader *)(vm->gc_base + ref);
            if (idx >= h->len_or_aux) nw_vm_trap(vm, NW_TRAP_OOB_ARRAY);
            uint8_t rk = NW_VAL_I32;
            uint64_t v = load_typed_field(vm->gc_base + ref + NW_OBJ_HDR_BYTES + (size_t)idx * ct->count,
                                          (uint8_t)ct->size_bytes, sub == 12, &rk);
            if (rk == NW_VAL_REF) push_ref(vm, fr, vsp, (uint32_t)v);
            else push_scalar(vm, vsp, rk, v);
            return;
        }
        case 14: {
            uint32_t ltid = rd_uleb32(code, &fr->pc, end, &err);
            if (err) nw_vm_trap(vm, NW_TRAP_COMPILE_ERR);
            uint32_t ctid = interp_type_id(vm, fr, ltid, NW_TYPE_ARRAY);
            const NwCanonType *ct = &vm->types[ctid];
            uint64_t val = pop_typed(vm, fr, vsp, ct->size_bytes == NW_VAL_REF);
            uint32_t idx = (uint32_t)pop_scalar(vm, fr, vsp);
            uint32_t ref = pop_ref(vm, fr, vsp);
            nw_hlp_check_obj_type(vm, ref, ctid);
            NwObjHeader *h = (NwObjHeader *)(vm->gc_base + ref);
            if (idx >= h->len_or_aux) nw_vm_trap(vm, NW_TRAP_OOB_ARRAY);
            store_typed_field(vm->gc_base + ref + NW_OBJ_HDR_BYTES + (size_t)idx * ct->count,
                              (uint8_t)ct->size_bytes, val);
            return;
        }
        case 15: {
            uint32_t ref = pop_ref(vm, fr, vsp);
            push_scalar(vm, vsp, NW_VAL_I32, nw_hlp_array_len(vm, ref));
            return;
        }
        case 16: {
            uint32_t ltid = rd_uleb32(code, &fr->pc, end, &err);
            if (err) nw_vm_trap(vm, NW_TRAP_COMPILE_ERR);
            uint32_t ctid = interp_type_id(vm, fr, ltid, NW_TYPE_ARRAY);
            const NwCanonType *ct = &vm->types[ctid];
            uint32_t len = (uint32_t)pop_scalar(vm, fr, vsp);
            uint64_t val = pop_typed(vm, fr, vsp, ct->size_bytes == NW_VAL_REF);
            uint32_t idx = (uint32_t)pop_scalar(vm, fr, vsp);
            uint32_t ref = pop_ref(vm, fr, vsp);
            nw_hlp_array_fill(vm, ref, idx, val, len, ctid);
            return;
        }
        case 17: {
            uint32_t dlt = rd_uleb32(code, &fr->pc, end, &err);
            uint32_t slt = rd_uleb32(code, &fr->pc, end, &err);
            if (err) nw_vm_trap(vm, NW_TRAP_COMPILE_ERR);
            uint32_t dctid = interp_type_id(vm, fr, dlt, NW_TYPE_ARRAY);
            uint32_t sctid = interp_type_id(vm, fr, slt, NW_TYPE_ARRAY);
            if (vm->types[dctid].size_bytes != vm->types[sctid].size_bytes ||
                vm->types[dctid].count != vm->types[sctid].count) {
                nw_vm_trap(vm, NW_TRAP_COMPILE_ERR);
            }
            uint32_t len = (uint32_t)pop_scalar(vm, fr, vsp);
            uint32_t si = (uint32_t)pop_scalar(vm, fr, vsp);
            uint32_t sr = pop_ref(vm, fr, vsp);
            uint32_t di = (uint32_t)pop_scalar(vm, fr, vsp);
            uint32_t dr = pop_ref(vm, fr, vsp);
            nw_hlp_array_copy(vm, dr, di, sr, si, len, dctid);
            return;
        }
        case 20: case 21: {
            int32_t ht = rd_sleb32(code, &fr->pc, end, &err);
            if (err) nw_vm_trap(vm, NW_TRAP_COMPILE_ERR);
            int32_t target_ht = interp_heap_type(vm, fr, ht);
            uint32_t ref = pop_ref(vm, fr, vsp);
            push_scalar(vm, vsp, NW_VAL_I32, (uint32_t)nw_ref_test_heap(vm, ref, target_ht, sub == 21));
            return;
        }
        case 22: case 23: {
            int32_t ht = rd_sleb32(code, &fr->pc, end, &err);
            if (err) nw_vm_trap(vm, NW_TRAP_COMPILE_ERR);
            int32_t target_ht = interp_heap_type(vm, fr, ht);
            uint32_t ref = pop_ref(vm, fr, vsp);
            if (!nw_ref_test_heap(vm, ref, target_ht, sub == 23)) nw_vm_trap(vm, NW_TRAP_BAD_CAST);
            push_ref(vm, fr, vsp, ref);
            return;
        }
        case 24: case 25: {
            if (fr->pc >= end) nw_vm_trap(vm, NW_TRAP_COMPILE_ERR);
            uint8_t flags = code[fr->pc++];
            uint32_t label = rd_uleb32(code, &fr->pc, end, &err);
            (void)rd_sleb32(code, &fr->pc, end, &err);
            int32_t ht2 = rd_sleb32(code, &fr->pc, end, &err);
            if (err || flags > 3u) nw_vm_trap(vm, NW_TRAP_COMPILE_ERR);
            int32_t target_ht = interp_heap_type(vm, fr, ht2);
            if (*vsp <= fr->cur_entry_vsp || vm->interp->vals[*vsp - 1u].kind != NW_VAL_REF) {
                nw_vm_trap(vm, NW_TRAP_COMPILE_ERR);
            }
            uint32_t ref = (uint32_t)peek_val(vm, fr, *vsp - 1u);
            int ok = nw_ref_test_heap(vm, ref, target_ht, (flags & 2u) != 0);
            if ((sub == 24 && ok) || (sub == 25 && !ok)) {
                interp_branch(vm, fr, fsp, vsp, csp, ssp, label);
            }
            return;
        }
        case 26: case 27: {
            if (*vsp <= fr->cur_entry_vsp || vm->interp->vals[*vsp - 1u].kind != NW_VAL_REF) {
                nw_vm_trap(vm, NW_TRAP_COMPILE_ERR);
            }
            return;
        }
        case 28: { uint32_t v = (uint32_t)pop_scalar(vm, fr, vsp); push_ref(vm, fr, vsp, NW_MAKE_I31(v)); return; }
        case 29: case 30: {
            uint32_t r = pop_ref(vm, fr, vsp);
            if (r == NW_REF_NULL) nw_vm_trap(vm, NW_TRAP_NULL_REF);
            if (!NW_REF_IS_I31(r)) nw_vm_trap(vm, NW_TRAP_BAD_CAST);
            push_scalar(vm, vsp, NW_VAL_I32, sub == 29 ? (uint32_t)NW_I31_GET_S(r) : NW_I31_GET_U(r));
            return;
        }
        default: nw_vm_trap(vm, NW_TRAP_COMPILE_ERR);
    }
}

static void interp_exec_misc(NwVM *vm, InterpFrame *fr, uint32_t *vsp) {
    const uint8_t *code = fr->fn->code;
    uint32_t end = fr->fn->code_end;
    int err = 0;
    uint32_t sub = rd_uleb32(code, &fr->pc, end, &err);
    if (err) nw_vm_trap(vm, NW_TRAP_COMPILE_ERR);
    switch (sub) {
        case 0: push_scalar(vm, vsp, NW_VAL_I32, (uint32_t)nw_hlp_i32_trunc_sat_f32_s((uint32_t)pop_scalar(vm, fr, vsp))); return;
        case 1: push_scalar(vm, vsp, NW_VAL_I32, nw_hlp_i32_trunc_sat_f32_u((uint32_t)pop_scalar(vm, fr, vsp))); return;
        case 2: push_scalar(vm, vsp, NW_VAL_I32, (uint32_t)nw_hlp_i32_trunc_sat_f64_s(pop_scalar(vm, fr, vsp))); return;
        case 3: push_scalar(vm, vsp, NW_VAL_I32, nw_hlp_i32_trunc_sat_f64_u(pop_scalar(vm, fr, vsp))); return;
        case 4: push_scalar(vm, vsp, NW_VAL_I64, (uint64_t)nw_hlp_i64_trunc_sat_f32_s((uint32_t)pop_scalar(vm, fr, vsp))); return;
        case 5: push_scalar(vm, vsp, NW_VAL_I64, nw_hlp_i64_trunc_sat_f32_u((uint32_t)pop_scalar(vm, fr, vsp))); return;
        case 6: push_scalar(vm, vsp, NW_VAL_I64, (uint64_t)nw_hlp_i64_trunc_sat_f64_s(pop_scalar(vm, fr, vsp))); return;
        case 7: push_scalar(vm, vsp, NW_VAL_I64, nw_hlp_i64_trunc_sat_f64_u(pop_scalar(vm, fr, vsp))); return;
        case 8: {
            uint32_t didx = rd_uleb32(code, &fr->pc, end, &err);
            if (err || fr->pc >= end || code[fr->pc++] != 0) nw_vm_trap(vm, NW_TRAP_COMPILE_ERR);
            uint32_t len = (uint32_t)pop_scalar(vm, fr, vsp);
            uint32_t src = (uint32_t)pop_scalar(vm, fr, vsp);
            uint32_t dst = (uint32_t)pop_scalar(vm, fr, vsp);
            nw_hlp_mem_init(vm, fr->fn->mod_id, didx, dst, src, len); return;
        }
        case 9: {
            uint32_t didx = rd_uleb32(code, &fr->pc, end, &err);
            if (err) nw_vm_trap(vm, NW_TRAP_COMPILE_ERR);
            nw_hlp_data_drop(vm, fr->fn->mod_id, didx); return;
        }
        case 10: {
            if (fr->pc + 2 > end || code[fr->pc] != 0 || code[fr->pc + 1] != 0) nw_vm_trap(vm, NW_TRAP_COMPILE_ERR);
            fr->pc += 2;
            uint32_t len = (uint32_t)pop_scalar(vm, fr, vsp);
            uint32_t src = (uint32_t)pop_scalar(vm, fr, vsp);
            uint32_t dst = (uint32_t)pop_scalar(vm, fr, vsp);
            nw_hlp_mem_copy(vm, dst, src, len); return;
        }
        case 11: {
            if (fr->pc >= end || code[fr->pc++] != 0) nw_vm_trap(vm, NW_TRAP_COMPILE_ERR);
            uint32_t len = (uint32_t)pop_scalar(vm, fr, vsp);
            uint32_t val = (uint32_t)pop_scalar(vm, fr, vsp);
            uint32_t dst = (uint32_t)pop_scalar(vm, fr, vsp);
            nw_hlp_mem_fill(vm, dst, val, len); return;
        }
        case 16: {
            uint32_t tidx = rd_uleb32(code, &fr->pc, end, &err);
            if (err || tidx != 0) nw_vm_trap(vm, NW_TRAP_COMPILE_ERR);
            push_scalar(vm, vsp, NW_VAL_I32, vm->table_size); return;
        }
        default: nw_vm_trap(vm, NW_TRAP_COMPILE_ERR);
    }
}

#if defined(__GNUC__) || defined(__clang__)
#define NW_NOINLINE __attribute__((noinline))
#else
#define NW_NOINLINE
#endif

static NW_NOINLINE void interp_handle_exn(
    NwVM *vm,
    volatile uint32_t *fsp_p,
    volatile uint32_t *vsp_p,
    volatile uint32_t *csp_p,
    volatile uint32_t *ssp_p
) {
    NwInterpState *is = vm->interp;
    uint32_t fsp = *fsp_p;
    uint32_t vsp = *vsp_p;
    uint32_t csp = *csp_p;
    uint32_t ssp = *ssp_p;

    /* Caught Wasm exception: unwind interpreter stacks to catching frame & control block */
    uint32_t target_fidx = is->unwind_frame_idx;
    for (uint32_t i = fsp; i > target_fidx + 1u; i--) {
        InterpFrame *dead = &is->frames[i - 1u];
        reset_gc_top(vm, dead, 0);
    }
    fsp = target_fidx + 1u;
    InterpFrame *fr = &is->frames[target_fidx];
    uint32_t tgt_abs = fr->ctrl_base + is->unwind_target_ctrl;
    InterpActiveCtrl tgt = is->ctrls[tgt_abs];
    ssp = fr->scalar_base + fr->fn->n_scalar_locals;
    vsp = tgt.entry_vsp;
    reset_gc_top(vm, fr, tgt.entry_gtop);
    fr->exn_depth = tgt.entry_exn_depth;

    uint32_t lv = vsp;
    if (is->unwind_catch_kind == 0) {
        if (is->unwind_has_payload) push_ref(vm, fr, &lv, vm->caught_val0);
    } else if (is->unwind_catch_kind == 1) {
        if (is->unwind_has_payload) push_ref(vm, fr, &lv, vm->caught_val0);
        push_ref(vm, fr, &lv, vm->caught_val1);
    } else if (is->unwind_catch_kind == 3) {
        push_ref(vm, fr, &lv, vm->caught_val0);
    }
    vsp = lv;

    if (tgt.kind == CTRL_FUNC) {
        uint64_t r = (tgt.res_kind != NW_VAL_VOID) ? pop_val(vm, fr, &lv, NULL) : 0;
        vsp = fr->vsp_base; csp = fr->ctrl_base; ssp = fr->scalar_base;
        reset_gc_top(vm, fr, 0);
        uint8_t rk = fr->fn->ret_kind, exp = fr->caller_expects_ret;
        fsp--;
        if (fsp > 0 && exp && rk != NW_VAL_VOID) {
            InterpFrame *caller = &is->frames[fsp - 1u];
            uint32_t cv = vsp;
            if (rk == NW_VAL_REF) push_ref(vm, caller, &cv, (uint32_t)r);
            else push_scalar(vm, &cv, rk, r);
            vsp = cv;
        } else if (fsp == 0 && rk != NW_VAL_VOID) {
            uint32_t cv = vsp;
            push_scalar(vm, &cv, rk, r);
            vsp = cv;
        }
    } else if (tgt.kind == CTRL_LOOP) {
        csp = tgt_abs + 1u;
        fr->cur_entry_vsp = tgt.entry_vsp;
        fr->pc = tgt.loop_pc;
    } else {
        csp = tgt_abs;
        fr->cur_entry_vsp = (csp > fr->ctrl_base) ? is->ctrls[csp - 1u].entry_vsp : fr->vsp_base;
        fr->pc = tgt.end_pc;
    }

    *fsp_p = fsp;
    *vsp_p = vsp;
    *csp_p = csp;
    *ssp_p = ssp;
}

static NW_NOINLINE void interp_run_loop(
    NwVM *vm,
    volatile uint32_t *fsp_p,
    volatile uint32_t *vsp_p,
    volatile uint32_t *csp_p,
    volatile uint32_t *ssp_p
) {
    NwInterpState *is = vm->interp;
    uint32_t lf = *fsp_p, lv = *vsp_p, lc = *csp_p, ls = *ssp_p;
    while (lf > 0) {
        *fsp_p = lf; *vsp_p = lv; *csp_p = lc; *ssp_p = ls;
        InterpFrame *fr = &is->frames[lf - 1u];
        const InterpFunc *fn = fr->fn;
        const uint8_t *code = fn->code;
        uint32_t end = fn->code_end;
        uint32_t op_pc = fr->pc;
        if (op_pc >= end) nw_vm_trap(vm, NW_TRAP_COMPILE_ERR);
        uint8_t op = code[fr->pc++];
        int err = 0;

        switch (op) {
            case 0x00: nw_vm_trap(vm, NW_TRAP_UNREACHABLE);
            case 0x01: break;
            case 0x02: case 0x03: {
                const InterpCtrlEntry *ce = find_ctrl_entry(fn, op_pc);
                if (!ce) nw_vm_trap(vm, NW_TRAP_COMPILE_ERR);
                (void)rd_blocktype(vm, fr->mod, code, &fr->pc, end, &err);
                ensure_ctrls(vm, lc + 1u);
                is->ctrls[lc++] = (InterpActiveCtrl){
                    fr->pc, ce->end_pc, lv, fr->gc_top, fr->exn_depth, ce->kind, ce->res_kind
                };
                fr->cur_entry_vsp = lv;
                break;
            }
            case 0x04: {
                const InterpCtrlEntry *ce = find_ctrl_entry(fn, op_pc);
                if (!ce) nw_vm_trap(vm, NW_TRAP_COMPILE_ERR);
                (void)rd_blocktype(vm, fr->mod, code, &fr->pc, end, &err);
                uint32_t cond = (uint32_t)pop_scalar(vm, fr, &lv);
                if (cond != 0) {
                    ensure_ctrls(vm, lc + 1u);
                    is->ctrls[lc++] = (InterpActiveCtrl){
                        fr->pc, ce->end_pc, lv, fr->gc_top, fr->exn_depth, CTRL_IF, ce->res_kind
                    };
                    fr->cur_entry_vsp = lv;
                } else if (ce->else_pc != 0) {
                    ensure_ctrls(vm, lc + 1u);
                    is->ctrls[lc++] = (InterpActiveCtrl){
                        ce->else_pc, ce->end_pc, lv, fr->gc_top, fr->exn_depth, CTRL_IF, ce->res_kind
                    };
                    fr->cur_entry_vsp = lv;
                    fr->pc = ce->else_pc;
                } else {
                    fr->pc = ce->end_pc;
                }
                break;
            }
            case 0x05: {
                if (lc <= fr->ctrl_base) nw_vm_trap(vm, NW_TRAP_COMPILE_ERR);
                InterpActiveCtrl b = is->ctrls[--lc];
                uint64_t r = 0; uint8_t has_r = (b.res_kind != NW_VAL_VOID);
                if (has_r) r = pop_typed(vm, fr, &lv, b.res_kind == NW_VAL_REF);
                lv = b.entry_vsp;
                fr->cur_entry_vsp = (lc > fr->ctrl_base) ? is->ctrls[lc - 1u].entry_vsp : fr->vsp_base;
                reset_gc_top(vm, fr, b.entry_gtop);
                if (has_r) {
                    if (b.res_kind == NW_VAL_REF) push_ref(vm, fr, &lv, (uint32_t)r);
                    else push_scalar(vm, &lv, b.res_kind, r);
                }
                fr->pc = b.end_pc;
                break;
            }
            case 0x0B: {
                if (lc <= fr->ctrl_base) nw_vm_trap(vm, NW_TRAP_COMPILE_ERR);
                InterpActiveCtrl b = is->ctrls[--lc];
                if (b.kind == CTRL_TRY && fr->exn_depth > 0) {
                    fr->exn_depth--;
                    if (vm->exn_sp > 0) vm->exn_sp--;
                }
                uint64_t r = 0; uint8_t has_r = (b.res_kind != NW_VAL_VOID);
                if (has_r) r = pop_typed(vm, fr, &lv, b.res_kind == NW_VAL_REF);
                if (b.kind == CTRL_FUNC) {
                    lv = fr->vsp_base; lc = fr->ctrl_base; ls = fr->scalar_base;
                    reset_gc_top(vm, fr, 0);
                    uint8_t rk = fn->ret_kind, exp = fr->caller_expects_ret;
                    lf--;
                    if (lf > 0 && exp && rk != NW_VAL_VOID) {
                        InterpFrame *caller = &is->frames[lf - 1u];
                        if (rk == NW_VAL_REF) push_ref(vm, caller, &lv, (uint32_t)r);
                        else push_scalar(vm, &lv, rk, r);
                    } else if (lf == 0 && rk != NW_VAL_VOID) {
                        push_scalar(vm, &lv, rk, r);
                    }
                } else {
                    lv = b.entry_vsp;
                    fr->cur_entry_vsp = (lc > fr->ctrl_base) ? is->ctrls[lc - 1u].entry_vsp : fr->vsp_base;
                    reset_gc_top(vm, fr, b.entry_gtop);
                    if (has_r) {
                        if (b.res_kind == NW_VAL_REF) push_ref(vm, fr, &lv, (uint32_t)r);
                        else push_scalar(vm, &lv, b.res_kind, r);
                    }
                }
                break;
            }
            case 0x1F: {
                const InterpCtrlEntry *ce = find_ctrl_entry(fn, op_pc);
                if (!ce) nw_vm_trap(vm, NW_TRAP_COMPILE_ERR);
                (void)rd_blocktype(vm, fr->mod, code, &fr->pc, end, &err);
                uint32_t nc = rd_uleb32(code, &fr->pc, end, &err);
                for (uint32_t i = 0; i < nc && !err; i++) {
                    if (fr->pc >= end) { err = 1; break; }
                    uint8_t ck = code[fr->pc++];
                    if (ck <= 1) (void)rd_uleb32(code, &fr->pc, end, &err);
                    (void)rd_uleb32(code, &fr->pc, end, &err);
                }
                if (err) nw_vm_trap(vm, NW_TRAP_COMPILE_ERR);
                uint64_t cnt_base = ((uint64_t)ce->clause_cnt << 32) | (uint64_t)fr->fn_exn_base;
                nw_hlp_push_exn_frame(vm, (uint64_t)(lf - 1u), (uint64_t)(lc - fr->ctrl_base),
                                      vm->gc_stack_base + fr->gc_base_idx,
                                      ce->clause_cnt ? &fn->clauses[ce->clause_off] : NULL, cnt_base);
                ensure_ctrls(vm, lc + 1u);
                is->ctrls[lc++] = (InterpActiveCtrl){
                    fr->pc, ce->end_pc, lv, fr->gc_top, fr->exn_depth, CTRL_TRY, ce->res_kind
                };
                fr->cur_entry_vsp = lv;
                fr->exn_depth++;
                break;
            }
            case 0x08: {
                uint32_t lt = rd_uleb32(code, &fr->pc, end, &err);
                if (err || lt >= fr->mod->tag_count) nw_vm_trap(vm, NW_TRAP_COMPILE_ERR);
                uint32_t gtid = fr->mod->tag_map[lt];
                if (gtid >= vm->tag_count) nw_vm_trap(vm, NW_TRAP_COMPILE_ERR);
                const NwCanonType *tt = &vm->types[vm->tag_types[gtid]];
                uint32_t pl = (tt->count > 0) ? pop_ref(vm, fr, &lv) : NW_REF_NULL;
                *fsp_p = lf; *vsp_p = lv; *csp_p = lc; *ssp_p = ls;
                nw_vm_throw(vm, gtid, pl, cur_gc_sp(vm, fr));
            }
            case 0x0A: {
                uint32_t exn = pop_ref(vm, fr, &lv);
                *fsp_p = lf; *vsp_p = lv; *csp_p = lc; *ssp_p = ls;
                nw_vm_throw_ref(vm, exn);
            }
            case 0x0C: {
                uint32_t lbl = rd_uleb32(code, &fr->pc, end, &err);
                if (err) nw_vm_trap(vm, NW_TRAP_COMPILE_ERR);
                interp_branch(vm, fr, &lf, &lv, &lc, &ls, lbl);
                break;
            }
            case 0x0D: {
                uint32_t lbl = rd_uleb32(code, &fr->pc, end, &err);
                if (err) nw_vm_trap(vm, NW_TRAP_COMPILE_ERR);
                if ((uint32_t)pop_scalar(vm, fr, &lv) != 0) {
                    interp_branch(vm, fr, &lf, &lv, &lc, &ls, lbl);
                }
                break;
            }
            case 0x0E: {
                uint32_t n = rd_uleb32(code, &fr->pc, end, &err);
                if (err || n > end - fr->pc || n > 65536u) nw_vm_trap(vm, NW_TRAP_COMPILE_ERR);
                uint32_t idx = (uint32_t)pop_scalar(vm, fr, &lv);
                uint32_t chosen = 0;
                for (uint32_t i = 0; i <= n && !err; i++) {
                    uint32_t l = rd_uleb32(code, &fr->pc, end, &err);
                    if (i == (idx < n ? idx : n)) chosen = l;
                }
                if (err) nw_vm_trap(vm, NW_TRAP_COMPILE_ERR);
                interp_branch(vm, fr, &lf, &lv, &lc, &ls, chosen);
                break;
            }
            case 0x0F: {
                uint32_t lbl = (lc - fr->ctrl_base) - 1u;
                interp_branch(vm, fr, &lf, &lv, &lc, &ls, lbl);
                break;
            }
            case 0x10: case 0x12: {
                uint32_t lfi = rd_uleb32(code, &fr->pc, end, &err);
                if (err || lfi >= fr->mod->func_count) nw_vm_trap(vm, NW_TRAP_COMPILE_ERR);
                interp_call_func(vm, fr->mod->func_map[lfi], &lf, &lv, &lc, &ls, op == 0x12);
                break;
            }
            case 0x11: case 0x13: {
                uint32_t lti = rd_uleb32(code, &fr->pc, end, &err);
                uint32_t tab = rd_uleb32(code, &fr->pc, end, &err);
                if (err || tab != 0) nw_vm_trap(vm, NW_TRAP_COMPILE_ERR);
                uint32_t ctid = interp_type_id(vm, fr, lti, NW_TYPE_FUNC);
                uint32_t tidx = (uint32_t)pop_scalar(vm, fr, &lv);
                uint32_t fid = nw_hlp_table_lookup(vm, tidx, ctid);
                interp_call_func(vm, fid, &lf, &lv, &lc, &ls, op == 0x13);
                break;
            }
            case 0x14: case 0x15: {
                uint32_t lti = rd_uleb32(code, &fr->pc, end, &err);
                if (err) nw_vm_trap(vm, NW_TRAP_COMPILE_ERR);
                uint32_t ctid = interp_type_id(vm, fr, lti, NW_TYPE_FUNC);
                uint32_t fref = pop_ref(vm, fr, &lv);
                uint32_t fid = nw_hlp_call_ref_lookup(vm, fref, ctid);
                interp_call_func(vm, fid, &lf, &lv, &lc, &ls, op == 0x15);
                break;
            }
            case 0x1A: (void)pop_val(vm, fr, &lv, NULL); break;
            case 0x1B: case 0x1C: {
                if (op == 0x1C) {
                    uint32_t n = rd_uleb32(code, &fr->pc, end, &err);
                    if (err || n > end - fr->pc || n > 64u) nw_vm_trap(vm, NW_TRAP_COMPILE_ERR);
                    for (uint32_t i = 0; i < n && !err; i++) (void)rd_valtype(code, &fr->pc, end, &err);
                    if (err) nw_vm_trap(vm, NW_TRAP_COMPILE_ERR);
                }
                uint32_t c = (uint32_t)pop_scalar(vm, fr, &lv);
                uint8_t k2 = 0, k1 = 0;
                uint64_t v2 = pop_val(vm, fr, &lv, &k2);
                uint64_t v1 = pop_val(vm, fr, &lv, &k1);
                if ((k1 == NW_VAL_REF) != (k2 == NW_VAL_REF)) nw_vm_trap(vm, NW_TRAP_COMPILE_ERR);
                uint64_t chosen = c ? v1 : v2;
                if (k1 == NW_VAL_REF) push_ref(vm, fr, &lv, (uint32_t)chosen);
                else push_scalar(vm, &lv, k1, chosen);
                break;
            }
            case 0x20: {
                uint32_t li = rd_uleb32(code, &fr->pc, end, &err);
                if (err || li >= fn->local_count) nw_vm_trap(vm, NW_TRAP_COMPILE_ERR);
                uint8_t lk = fn->local_kinds[li];
                uint16_t slot = fn->local_slots[li];
                if (lk == NW_VAL_REF) push_ref(vm, fr, &lv, vm->gc_stack_base[fr->gc_base_idx + slot]);
                else push_scalar(vm, &lv, lk, is->scalars[fr->scalar_base + slot]);
                break;
            }
            case 0x21: case 0x22: {
                uint32_t li = rd_uleb32(code, &fr->pc, end, &err);
                if (err || li >= fn->local_count) nw_vm_trap(vm, NW_TRAP_COMPILE_ERR);
                uint8_t lk = fn->local_kinds[li];
                uint16_t slot = fn->local_slots[li];
                uint64_t val = 0;
                if (op == 0x21) {
                    val = pop_typed(vm, fr, &lv, lk == NW_VAL_REF);
                } else {
                    if (lv <= fr->cur_entry_vsp) nw_vm_trap(vm, NW_TRAP_COMPILE_ERR);
                    if ((is->vals[lv - 1u].kind == NW_VAL_REF) != (lk == NW_VAL_REF)) {
                        nw_vm_trap(vm, NW_TRAP_COMPILE_ERR);
                    }
                    val = peek_val(vm, fr, lv - 1u);
                }
                if (lk == NW_VAL_REF) vm->gc_stack_base[fr->gc_base_idx + slot] = (uint32_t)val;
                else is->scalars[fr->scalar_base + slot] = val;
                break;
            }
            case 0x23: {
                uint32_t gi = rd_uleb32(code, &fr->pc, end, &err);
                if (err || gi >= fr->mod->global_count) nw_vm_trap(vm, NW_TRAP_COMPILE_ERR);
                uint32_t ggid = fr->mod->global_map[gi];
                NwGlobalMeta gm = vm->global_metas[ggid];
                uint64_t v = vm->globals[ggid];
                if ((gm.flags & 2u) && v == NW_REF_UNINIT) {
                    v = nw_eval_lazy_global(vm, ggid, cur_gc_sp(vm, fr));
                }
                if (gm.kind == NW_VAL_REF) push_ref(vm, fr, &lv, (uint32_t)v);
                else push_scalar(vm, &lv, gm.kind, v);
                break;
            }
            case 0x24: {
                uint32_t gi = rd_uleb32(code, &fr->pc, end, &err);
                if (err || gi >= fr->mod->global_count) nw_vm_trap(vm, NW_TRAP_COMPILE_ERR);
                uint32_t ggid = fr->mod->global_map[gi];
                NwGlobalMeta gm = vm->global_metas[ggid];
                vm->globals[ggid] = pop_typed(vm, fr, &lv, gm.kind == NW_VAL_REF);
                break;
            }
            case 0x25: {
                uint32_t tidx = rd_uleb32(code, &fr->pc, end, &err);
                if (err || tidx != 0) nw_vm_trap(vm, NW_TRAP_COMPILE_ERR);
                uint32_t idx = (uint32_t)pop_scalar(vm, fr, &lv);
                if (!vm->has_table || idx >= vm->table_size) nw_vm_trap(vm, NW_TRAP_OOB_ARRAY);
                push_ref(vm, fr, &lv, vm->table_funcs[idx]);
                break;
            }
            case 0x26: {
                uint32_t tidx = rd_uleb32(code, &fr->pc, end, &err);
                if (err || tidx != 0) nw_vm_trap(vm, NW_TRAP_COMPILE_ERR);
                uint32_t val = pop_ref(vm, fr, &lv);
                uint32_t idx = (uint32_t)pop_scalar(vm, fr, &lv);
                nw_hlp_table_set(vm, idx, val);
                break;
            }
            case 0x3F: {
                if (fr->pc >= end || code[fr->pc++] != 0) nw_vm_trap(vm, NW_TRAP_COMPILE_ERR);
                push_scalar(vm, &lv, NW_VAL_I32, (uint32_t)(vm->mem_size >> 16));
                break;
            }
            case 0x40: {
                if (fr->pc >= end || code[fr->pc++] != 0) nw_vm_trap(vm, NW_TRAP_COMPILE_ERR);
                uint32_t d = (uint32_t)pop_scalar(vm, fr, &lv);
                push_scalar(vm, &lv, NW_VAL_I32, (uint32_t)nw_mem_grow(vm, d));
                break;
            }
            case 0x41: {
                int32_t v = rd_sleb32(code, &fr->pc, end, &err);
                if (err) nw_vm_trap(vm, NW_TRAP_COMPILE_ERR);
                push_scalar(vm, &lv, NW_VAL_I32, (uint32_t)v); break;
            }
            case 0x42: {
                int64_t v = rd_sleb64(code, &fr->pc, end, &err);
                if (err) nw_vm_trap(vm, NW_TRAP_COMPILE_ERR);
                push_scalar(vm, &lv, NW_VAL_I64, (uint64_t)v); break;
            }
            case 0x43: {
                if (fr->pc + 4 > end) nw_vm_trap(vm, NW_TRAP_COMPILE_ERR);
                uint32_t v; memcpy(&v, code + fr->pc, 4); fr->pc += 4; push_scalar(vm, &lv, NW_VAL_F32, v); break;
            }
            case 0x44: {
                if (fr->pc + 8 > end) nw_vm_trap(vm, NW_TRAP_COMPILE_ERR);
                uint64_t v; memcpy(&v, code + fr->pc, 8); fr->pc += 8; push_scalar(vm, &lv, NW_VAL_F64, v); break;
            }
            case 0xD0: (void)rd_sleb32(code, &fr->pc, end, &err); if (err) nw_vm_trap(vm, NW_TRAP_COMPILE_ERR); push_ref(vm, fr, &lv, NW_REF_NULL); break;
            case 0xD1: { uint32_t r = pop_ref(vm, fr, &lv); push_scalar(vm, &lv, NW_VAL_I32, r == NW_REF_NULL ? 1u : 0u); break; }
            case 0xD2: {
                uint32_t lfi = rd_uleb32(code, &fr->pc, end, &err);
                if (err || lfi >= fr->mod->func_count) nw_vm_trap(vm, NW_TRAP_COMPILE_ERR);
                push_ref(vm, fr, &lv, NW_MAKE_FUNC(fr->mod->func_map[lfi])); break;
            }
            case 0xD3: { uint32_t b = pop_ref(vm, fr, &lv), a = pop_ref(vm, fr, &lv); push_scalar(vm, &lv, NW_VAL_I32, a == b ? 1u : 0u); break; }
            case 0xD4: { uint32_t r = pop_ref(vm, fr, &lv); if (r == NW_REF_NULL) nw_vm_trap(vm, NW_TRAP_NULL_REF); push_ref(vm, fr, &lv, r); break; }
            case 0xD5: {
                uint32_t lbl = rd_uleb32(code, &fr->pc, end, &err);
                if (err) nw_vm_trap(vm, NW_TRAP_COMPILE_ERR);
                uint32_t r = pop_ref(vm, fr, &lv);
                if (r == NW_REF_NULL) interp_branch(vm, fr, &lf, &lv, &lc, &ls, lbl);
                else push_ref(vm, fr, &lv, r);
                break;
            }
            case 0xD6: {
                uint32_t lbl = rd_uleb32(code, &fr->pc, end, &err);
                if (err || lv <= fr->cur_entry_vsp || is->vals[lv - 1u].kind != NW_VAL_REF) {
                    nw_vm_trap(vm, NW_TRAP_COMPILE_ERR);
                }
                uint32_t r = (uint32_t)peek_val(vm, fr, lv - 1u);
                if (r != NW_REF_NULL) interp_branch(vm, fr, &lf, &lv, &lc, &ls, lbl);
                else (void)pop_val(vm, fr, &lv, NULL);
                break;
            }
            case 0xFB: interp_exec_gc(vm, fr, &lf, &lv, &lc, &ls); break;
            case 0xFC: interp_exec_misc(vm, fr, &lv); break;
            default:
                if (op >= 0x28 && op <= 0x3E) {
                    (void)rd_uleb32(code, &fr->pc, end, &err);
                    uint32_t moff = rd_uleb32(code, &fr->pc, end, &err);
                    if (err) nw_vm_trap(vm, NW_TRAP_COMPILE_ERR);
                    interp_exec_mem(vm, fr, &lv, op, moff);
                } else if (op >= 0x45 && op <= 0xC4) {
                    interp_exec_numeric(vm, fr, &lv, op);
                } else {
                    nw_vm_trap(vm, NW_TRAP_COMPILE_ERR);
                }
                break;
        }
    }
    *fsp_p = lf;
    *vsp_p = lv;
    *csp_p = lc;
    *ssp_p = ls;
}

static NW_NOINLINE int interp_enter_initial(
    NwVM *vm,
    uint32_t func_id,
    const uint64_t *args,
    size_t arg_count,
    uint64_t *res_out,
    volatile uint32_t *fsp_p,
    volatile uint32_t *vsp_p,
    volatile uint32_t *csp_p,
    volatile uint32_t *ssp_p
) {
    if (vm->func_offs[func_id] != 0) {
        const NwHostSlot *hs = &vm->host_slots[vm->func_offs[func_id] - 1u];
        uint64_t raw[16] = {0};
        for (size_t i = 0; i < arg_count && i < 16; i++) raw[i] = args[i];
        uint64_t r = hs->is_custom
            ? nw_host_invoke_custom(vm, hs->custom_idx, raw)
            : (uint64_t)(uint32_t)hs->builtin_fn(vm, raw);
        if (res_out) *res_out = r;
        return 1;
    }
    uint32_t lf = 0, lv = 0, lc = 0, ls = 0;
    push_frame_from_args(vm, func_id, &lf, &lv, &lc, &ls, 0, args, arg_count, 1);
    *fsp_p = lf; *vsp_p = lv; *csp_p = lc; *ssp_p = ls;
    return 0;
}

int nw_exec_enter(NwVM *vm, uint32_t func_id, const uint64_t *args, size_t arg_count, uint64_t *res_out) {
    NwInterpState *is = vm->interp;
    if (!is) return 0;

    volatile uint32_t fsp = 0, vsp = 0, csp = 0, ssp = 0;
    vm->interp_active = 1;

    int jmp = setjmp(vm->interp_trap_jmp);
    if (jmp == 0) {
        if (interp_enter_initial(vm, func_id, args, arg_count, res_out, &fsp, &vsp, &csp, &ssp)) {
            vm->interp_active = 0;
            return 1;
        }
    } else if (jmp == INTERP_JMP_EXN) {
        interp_handle_exn(vm, &fsp, &vsp, &csp, &ssp);
    } else {
        /* Trap! */
        for (uint32_t i = fsp; i > 0; i--) reset_gc_top(vm, &is->frames[i - 1u], 0);
        vm->interp_active = 0;
        return 0;
    }

    interp_run_loop(vm, &fsp, &vsp, &csp, &ssp);

    if (res_out) {
        *res_out = (vsp > 0) ? is->vals[0].val : 0ULL;
    }
    vm->interp_active = 0;
    return 1;
}

#endif /* NW_BACKEND_INTERP */
