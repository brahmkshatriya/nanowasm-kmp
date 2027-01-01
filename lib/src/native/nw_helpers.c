#include "nanowasm.h"

#include <limits.h>
#include <math.h>
#include <stdarg.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

/* ============================================================================
 * Shared Helpers: Errors, Traps, Exceptions, Preemption, Numerics, Bulk Ops
 * ============================================================================ */

void nw_set_error(NwVM *vm, const char *fmt, ...) {
    if (!vm || !fmt) return;
    va_list ap;
    va_start(ap, fmt);
    vsnprintf(vm->error_msg, sizeof(vm->error_msg), fmt, ap);
    va_end(ap);
}

static const char *trap_code_name(uint32_t code) {
    switch (code) {
        case NW_TRAP_UNREACHABLE:    return "wasm trap: unreachable";
        case NW_TRAP_OOB_MEMORY:     return "wasm trap: out of bounds memory access";
        case NW_TRAP_NULL_REF:       return "wasm trap: null reference dereference";
        case NW_TRAP_BAD_CAST:       return "wasm trap: cast failure";
        case NW_TRAP_OOB_ARRAY:      return "wasm trap: out of bounds array access";
        case NW_TRAP_DIV_ZERO:       return "wasm trap: integer divide by zero";
        case NW_TRAP_INT_OVERFLOW:   return "wasm trap: integer overflow";
        case NW_TRAP_STACK_OVERFLOW: return "wasm trap: call stack exhausted";
        case NW_TRAP_TIMEOUT:        return "wasm execution deadline exceeded";
        case NW_TRAP_CANCELLED:      return "wasm execution cancelled";
        case NW_TRAP_FUEL:           return "wasm fuel exhausted";
        case NW_TRAP_OOM:            return "wasm out of memory";
        case NW_TRAP_PROC_EXIT:      return "wasi proc_exit";
        case NW_TRAP_UNCAUGHT_EXN:   return "wasm uncaught exception";
        case NW_TRAP_COMPILE_ERR:    return "wasm compile/validation error";
        case NW_TRAP_HOST_ERROR:     return "wasm host import error";
        case NW_TRAP_INDIRECT_CALL:  return "wasm trap: indirect call type mismatch or uninitialized element";
        default:                     return "wasm trap";
    }
}

void nw_vm_trap(NwVM *vm, uint32_t trap_code) {
    vm->trap_code = trap_code;
    if (vm->error_msg[0] == '\0') {
        nw_set_error(vm, "%s", trap_code_name(trap_code));
    }
    vm->exn_sp = 0;
    if (vm->interp_active) {
        longjmp(vm->interp_trap_jmp, (int)(trap_code ? trap_code : NW_TRAP_UNREACHABLE));
    }
    nw_exec_unwind(vm, vm->entry_unwind_rip, vm->entry_rbp, vm->entry_rsp, vm->gc_stack_base);
}

void nw_vm_throw_ref(NwVM *vm, uint32_t exn_ref) {
    if (exn_ref == NW_REF_NULL) nw_vm_trap(vm, NW_TRAP_NULL_REF);
    if (!NW_REF_IS_HEAP(exn_ref)) nw_vm_trap(vm, NW_TRAP_BAD_CAST);
    NwExnBox *eb = (NwExnBox *)(vm->gc_base + exn_ref);
    if ((eb->hdr.type_word & NW_TYPE_ID_MASK) != NW_TYPE_EXN_BOX) nw_vm_trap(vm, NW_TRAP_BAD_CAST);
    uint32_t tag_id = eb->tag_id;
    uint32_t payload = eb->payload_ref;

    while (vm->exn_sp > 0) {
        NwExnFrame frame = vm->exn_stack[--vm->exn_sp];
        for (uint32_t i = 0; i < frame.clause_count; i++) {
            const NwCatchClause *cl = &frame.clauses[i];
            int match = (cl->kind <= 1) ? (cl->tag_id == tag_id) : 1;
            if (!match) continue;
            if (cl->kind == 0) vm->caught_val0 = payload;
            else if (cl->kind == 1) { vm->caught_val0 = payload; vm->caught_val1 = exn_ref; }
            else if (cl->kind == 3) vm->caught_val0 = exn_ref;
            vm->exn_sp = frame.fn_exn_base + cl->target_exn_depth;
            uint32_t *target_gsp = frame.saved_gc_base + cl->target_gc_slots;
            nw_exec_unwind(vm, cl->target_rip, frame.saved_rbp, frame.saved_rsp, target_gsp);
        }
    }
    vm->uncaught_exn_ref = exn_ref;
    nw_vm_trap(vm, NW_TRAP_UNCAUGHT_EXN);
}

void nw_vm_throw(NwVM *vm, uint32_t tag_id, uint32_t payload_ref, uint32_t *cur_gc_sp) {
    if (cur_gc_sp >= vm->gc_stack_limit) nw_vm_trap(vm, NW_TRAP_STACK_OVERFLOW);
    *cur_gc_sp = payload_ref;
    uint32_t box_ref = nw_gc_alloc_slow(vm, (uint32_t)sizeof(NwExnBox), NW_TYPE_EXN_BOX, 0, cur_gc_sp + 1);
    uint32_t moved = *cur_gc_sp;
    NwExnBox *eb = (NwExnBox *)(vm->gc_base + box_ref);
    eb->tag_id = tag_id;
    eb->payload_ref = moved;
    nw_vm_throw_ref(vm, box_ref);
}

int nw_vm_check_deadline_exceeded(const NwVM *vm) {
    if (!vm || vm->call_deadline_ms == 0) return 0;
    if (atomic_load_explicit(&vm->deadline_paused, memory_order_acquire)) return 0;
    return nw_monotonic_ms() >= vm->call_deadline_ms + vm->deadline_paused_total_ms;
}

void nw_vm_check_interrupt(NwVM *vm) {
    if (atomic_load_explicit(&vm->cancel_requested, memory_order_acquire)) {
        nw_vm_trap(vm, NW_TRAP_CANCELLED);
    }
    if (vm->limits.fuel > 0) {
        if (vm->fuel_remaining <= 10000ULL) {
            vm->fuel_remaining = 0;
            nw_vm_trap(vm, NW_TRAP_FUEL);
        }
        vm->fuel_remaining -= 10000ULL;
    }
    if (nw_vm_check_deadline_exceeded(vm)) {
        nw_vm_trap(vm, NW_TRAP_TIMEOUT);
    }
    vm->interrupt_ctr = 10000;
}

void nw_vm_request_cancel(NwVM *vm) {
    if (!vm) return;
    atomic_store_explicit(&vm->cancel_requested, 1, memory_order_release);
    vm->interrupt_ctr = 1;
}

void nw_vm_clear_cancel(NwVM *vm) {
    if (!vm) return;
    atomic_store_explicit(&vm->cancel_requested, 0, memory_order_release);
}

void nw_vm_set_deadline_paused(NwVM *vm, int paused) {
    if (!vm) return;
    if (paused) {
        if (!atomic_exchange_explicit(&vm->deadline_paused, 1, memory_order_acq_rel)) {
            vm->deadline_pause_start_ms = nw_monotonic_ms();
        }
    } else if (atomic_load_explicit(&vm->deadline_paused, memory_order_acquire)) {
        uint64_t now = nw_monotonic_ms();
        if (now >= vm->deadline_pause_start_ms) {
            vm->deadline_paused_total_ms += now - vm->deadline_pause_start_ms;
        }
        atomic_store_explicit(&vm->deadline_paused, 0, memory_order_release);
    }
}

int nw_vm_call_generic(
    NwVM *vm,
    uint32_t func_id,
    const uint64_t *args,
    size_t arg_count,
    uint64_t *res_out
) {
    if (!vm || func_id >= vm->func_count) {
        nw_set_error(vm, "invalid function id %u", func_id);
        return 0;
    }
    uint32_t tid = vm->funcs[func_id].type_id;
    if (tid >= vm->type_count || nw_ct_kind(&vm->types[tid]) != NW_TYPE_FUNC) {
        nw_set_error(vm, "invalid function type for func %u", func_id);
        return 0;
    }
    const NwCanonType *ft = &vm->types[tid];
    if (ft->count != arg_count || ft->count > 64u) {
        nw_set_error(vm, "argument count mismatch for func %u (expected %u, got %zu)", func_id, ft->count, arg_count);
        return 0;
    }
    const uint8_t *pkinds = &vm->sig_bytes[ft->data_off];
    for (uint32_t i = 0; i < ft->count; i++) {
        if (pkinds[i] == NW_VAL_REF) {
            nw_set_error(vm, "direct host entry into ref-parameter func %u not supported", func_id);
            return 0;
        }
    }
    vm->trap_code = NW_TRAP_NONE;
    vm->error_msg[0] = '\0';
    vm->exn_sp = 0;
    vm->interrupt_ctr = 10000;
    vm->fuel_remaining = vm->limits.fuel;
    vm->deadline_paused_total_ms = 0;
    if (atomic_load_explicit(&vm->deadline_paused, memory_order_acquire)) {
        vm->deadline_pause_start_ms = nw_monotonic_ms();
    }
    vm->call_deadline_ms = vm->limits.max_execution_millis > 0
        ? nw_monotonic_ms() + vm->limits.max_execution_millis
        : 0;

    int ok = nw_exec_enter(vm, func_id, args, arg_count, res_out);
    if (!ok) nw_host_http_reset(vm);
    return ok;
}

int nw_vm_call_void(NwVM *vm, uint32_t func_id) {
    return nw_vm_call_generic(vm, func_id, NULL, 0, NULL);
}

int nw_vm_call_i32_2(NwVM *vm, uint32_t func_id, int32_t a, int32_t b, int32_t *res_out) {
    uint64_t args[2] = { (uint64_t)(uint32_t)a, (uint64_t)(uint32_t)b };
    uint64_t raw = 0;
    int ok = nw_vm_call_generic(vm, func_id, args, 2, &raw);
    if (ok && res_out) *res_out = (int32_t)raw;
    return ok;
}

/* ---------- Exact-Spec Float / Bit / Bulk / Table Helpers ---------- */

uint32_t nw_hlp_i32_clz(uint32_t x)    { return x ? (uint32_t)__builtin_clz(x) : 32u; }
uint32_t nw_hlp_i32_ctz(uint32_t x)    { return x ? (uint32_t)__builtin_ctz(x) : 32u; }
uint32_t nw_hlp_i32_popcnt(uint32_t x) { return (uint32_t)__builtin_popcount(x); }
uint64_t nw_hlp_i64_clz(uint64_t x)    { return x ? (uint64_t)__builtin_clzll(x) : 64ULL; }
uint64_t nw_hlp_i64_ctz(uint64_t x)    { return x ? (uint64_t)__builtin_ctzll(x) : 64ULL; }
uint64_t nw_hlp_i64_popcnt(uint64_t x) { return (uint64_t)__builtin_popcountll(x); }

static inline float u32_to_f32(uint32_t u)  { float f; memcpy(&f, &u, 4); return f; }
static inline uint32_t f32_to_u32(float f)  { uint32_t u; memcpy(&u, &f, 4); return u; }
static inline double u64_to_f64(uint64_t u) { double d; memcpy(&d, &u, 8); return d; }
static inline uint64_t f64_to_u64(double d) { uint64_t u; memcpy(&u, &d, 8); return u; }

uint32_t nw_hlp_f32_ceil(uint32_t x)    { return f32_to_u32(ceilf(u32_to_f32(x))); }
uint32_t nw_hlp_f32_floor(uint32_t x)   { return f32_to_u32(floorf(u32_to_f32(x))); }
uint32_t nw_hlp_f32_trunc(uint32_t x)   { return f32_to_u32(truncf(u32_to_f32(x))); }
uint32_t nw_hlp_f32_nearest(uint32_t x) { return f32_to_u32(nearbyintf(u32_to_f32(x))); }

uint32_t nw_hlp_f32_min(uint32_t a, uint32_t b) {
    float fa = u32_to_f32(a), fb = u32_to_f32(b);
    if (isnan(fa) || isnan(fb)) return 0x7FC00000u;
    if (fa == 0.0f && fb == 0.0f) return a | b;
    return fa < fb ? a : b;
}

uint32_t nw_hlp_f32_max(uint32_t a, uint32_t b) {
    float fa = u32_to_f32(a), fb = u32_to_f32(b);
    if (isnan(fa) || isnan(fb)) return 0x7FC00000u;
    if (fa == 0.0f && fb == 0.0f) return a & b;
    return fa > fb ? a : b;
}

uint64_t nw_hlp_f64_ceil(uint64_t x)    { return f64_to_u64(ceil(u64_to_f64(x))); }
uint64_t nw_hlp_f64_floor(uint64_t x)   { return f64_to_u64(floor(u64_to_f64(x))); }
uint64_t nw_hlp_f64_trunc(uint64_t x)   { return f64_to_u64(trunc(u64_to_f64(x))); }
uint64_t nw_hlp_f64_nearest(uint64_t x) { return f64_to_u64(nearbyint(u64_to_f64(x))); }

uint64_t nw_hlp_f64_min(uint64_t a, uint64_t b) {
    double da = u64_to_f64(a), db = u64_to_f64(b);
    if (isnan(da) || isnan(db)) return 0x7FF8000000000000ULL;
    if (da == 0.0 && db == 0.0) return a | b;
    return da < db ? a : b;
}

uint64_t nw_hlp_f64_max(uint64_t a, uint64_t b) {
    double da = u64_to_f64(a), db = u64_to_f64(b);
    if (isnan(da) || isnan(db)) return 0x7FF8000000000000ULL;
    if (da == 0.0 && db == 0.0) return a & b;
    return da > db ? a : b;
}

int32_t nw_hlp_i32_trunc_f32_s(NwVM *vm, uint32_t x) {
    float f = u32_to_f32(x);
    if (isnan(f) || f < -2147483648.0f || f >= 2147483648.0f) nw_vm_trap(vm, NW_TRAP_INT_OVERFLOW);
    return (int32_t)f;
}
uint32_t nw_hlp_i32_trunc_f32_u(NwVM *vm, uint32_t x) {
    float f = u32_to_f32(x);
    if (isnan(f) || f <= -1.0f || f >= 4294967296.0f) nw_vm_trap(vm, NW_TRAP_INT_OVERFLOW);
    return (uint32_t)f;
}
int32_t nw_hlp_i32_trunc_f64_s(NwVM *vm, uint64_t x) {
    double d = u64_to_f64(x);
    if (isnan(d) || d <= -2147483649.0 || d >= 2147483648.0) nw_vm_trap(vm, NW_TRAP_INT_OVERFLOW);
    return (int32_t)d;
}
uint32_t nw_hlp_i32_trunc_f64_u(NwVM *vm, uint64_t x) {
    double d = u64_to_f64(x);
    if (isnan(d) || d <= -1.0 || d >= 4294967296.0) nw_vm_trap(vm, NW_TRAP_INT_OVERFLOW);
    return (uint32_t)d;
}
int64_t nw_hlp_i64_trunc_f32_s(NwVM *vm, uint32_t x) {
    float f = u32_to_f32(x);
    if (isnan(f) || f < -9223372036854775808.0f || f >= 9223372036854775808.0f) nw_vm_trap(vm, NW_TRAP_INT_OVERFLOW);
    return (int64_t)f;
}
uint64_t nw_hlp_i64_trunc_f32_u(NwVM *vm, uint32_t x) {
    float f = u32_to_f32(x);
    if (isnan(f) || f <= -1.0f || f >= 18446744073709551616.0f) nw_vm_trap(vm, NW_TRAP_INT_OVERFLOW);
    return (uint64_t)f;
}
int64_t nw_hlp_i64_trunc_f64_s(NwVM *vm, uint64_t x) {
    double d = u64_to_f64(x);
    if (isnan(d) || d < -9223372036854775808.0 || d >= 9223372036854775808.0) nw_vm_trap(vm, NW_TRAP_INT_OVERFLOW);
    return (int64_t)d;
}
uint64_t nw_hlp_i64_trunc_f64_u(NwVM *vm, uint64_t x) {
    double d = u64_to_f64(x);
    if (isnan(d) || d <= -1.0 || d >= 18446744073709551616.0) nw_vm_trap(vm, NW_TRAP_INT_OVERFLOW);
    return (uint64_t)d;
}

int32_t nw_hlp_i32_trunc_sat_f32_s(uint32_t x) {
    float f = u32_to_f32(x);
    return isnan(f) ? 0 : (f <= -2147483648.0f ? INT32_MIN : (f >= 2147483648.0f ? INT32_MAX : (int32_t)f));
}
uint32_t nw_hlp_i32_trunc_sat_f32_u(uint32_t x) {
    float f = u32_to_f32(x);
    return (isnan(f) || f <= 0.0f) ? 0 : (f >= 4294967296.0f ? UINT32_MAX : (uint32_t)f);
}
int32_t nw_hlp_i32_trunc_sat_f64_s(uint64_t x) {
    double d = u64_to_f64(x);
    return isnan(d) ? 0 : (d <= -2147483648.0 ? INT32_MIN : (d >= 2147483647.0 ? INT32_MAX : (int32_t)d));
}
uint32_t nw_hlp_i32_trunc_sat_f64_u(uint64_t x) {
    double d = u64_to_f64(x);
    return (isnan(d) || d <= 0.0) ? 0 : (d >= 4294967295.0 ? UINT32_MAX : (uint32_t)d);
}
int64_t nw_hlp_i64_trunc_sat_f32_s(uint32_t x) {
    float f = u32_to_f32(x);
    return isnan(f) ? 0 : (f <= -9223372036854775808.0f ? INT64_MIN : (f >= 9223372036854775808.0f ? INT64_MAX : (int64_t)f));
}
uint64_t nw_hlp_i64_trunc_sat_f32_u(uint32_t x) {
    float f = u32_to_f32(x);
    return (isnan(f) || f <= 0.0f) ? 0 : (f >= 18446744073709551616.0f ? UINT64_MAX : (uint64_t)f);
}
int64_t nw_hlp_i64_trunc_sat_f64_s(uint64_t x) {
    double d = u64_to_f64(x);
    return isnan(d) ? 0 : (d <= -9223372036854775808.0 ? INT64_MIN : (d >= 9223372036854775808.0 ? INT64_MAX : (int64_t)d));
}
uint64_t nw_hlp_i64_trunc_sat_f64_u(uint64_t x) {
    double d = u64_to_f64(x);
    return (isnan(d) || d <= 0.0) ? 0 : (d >= 18446744073709551616.0 ? UINT64_MAX : (uint64_t)d);
}

uint32_t nw_hlp_f32_convert_i64_s(int64_t x)  { return f32_to_u32((float)x); }
uint32_t nw_hlp_f32_convert_i64_u(uint64_t x) { return f32_to_u32((float)x); }
uint64_t nw_hlp_f64_convert_i64_s(int64_t x)  { return f64_to_u64((double)x); }
uint64_t nw_hlp_f64_convert_i64_u(uint64_t x) { return f64_to_u64((double)x); }

int32_t nw_hlp_i32_div_s(NwVM *vm, int32_t a, int32_t b) {
    if (b == 0) nw_vm_trap(vm, NW_TRAP_DIV_ZERO);
    if (a == INT32_MIN && b == -1) nw_vm_trap(vm, NW_TRAP_INT_OVERFLOW);
    return a / b;
}

uint32_t nw_hlp_i32_div_u(NwVM *vm, uint32_t a, uint32_t b) {
    if (b == 0u) nw_vm_trap(vm, NW_TRAP_DIV_ZERO);
    return a / b;
}

int32_t nw_hlp_i32_rem_s(NwVM *vm, int32_t a, int32_t b) {
    if (b == 0) nw_vm_trap(vm, NW_TRAP_DIV_ZERO);
    if (a == INT32_MIN && b == -1) return 0;
    return a % b;
}

uint32_t nw_hlp_i32_rem_u(NwVM *vm, uint32_t a, uint32_t b) {
    if (b == 0u) nw_vm_trap(vm, NW_TRAP_DIV_ZERO);
    return a % b;
}

int64_t nw_hlp_i64_div_s(int64_t a, int64_t b, NwVM *vm) {
    if (b == 0) nw_vm_trap(vm, NW_TRAP_DIV_ZERO);
    if (a == INT64_MIN && b == -1) nw_vm_trap(vm, NW_TRAP_INT_OVERFLOW);
    return a / b;
}

uint64_t nw_hlp_i64_div_u(uint64_t a, uint64_t b, NwVM *vm) {
    if (b == 0ULL) nw_vm_trap(vm, NW_TRAP_DIV_ZERO);
    return a / b;
}

int64_t nw_hlp_i64_rem_s(int64_t a, int64_t b, NwVM *vm) {
    if (b == 0) nw_vm_trap(vm, NW_TRAP_DIV_ZERO);
    if (a == INT64_MIN && b == -1) return 0;
    return a % b;
}

uint64_t nw_hlp_i64_rem_u(uint64_t a, uint64_t b, NwVM *vm) {
    if (b == 0ULL) nw_vm_trap(vm, NW_TRAP_DIV_ZERO);
    return a % b;
}

uint64_t nw_hlp_i64_shl(uint64_t a, uint64_t b) {
    return a << (b & 63u);
}

int64_t nw_hlp_i64_shr_s(int64_t a, uint64_t b) {
    uint32_t s = (uint32_t)(b & 63u);
    if (s == 0u) return a;
    return a < 0 ? (int64_t)(~((~(uint64_t)a) >> s)) : (int64_t)((uint64_t)a >> s);
}

uint64_t nw_hlp_i64_shr_u(uint64_t a, uint64_t b) {
    return a >> (b & 63u);
}

uint64_t nw_hlp_i64_rotl(uint64_t a, uint64_t b) {
    uint32_t s = (uint32_t)(b & 63u);
    return s == 0u ? a : ((a << s) | (a >> (64u - s)));
}

uint64_t nw_hlp_i64_rotr(uint64_t a, uint64_t b) {
    uint32_t s = (uint32_t)(b & 63u);
    return s == 0u ? a : ((a >> s) | (a << (64u - s)));
}

void nw_hlp_mem_copy(NwVM *vm, uint32_t dst, uint32_t src, uint32_t len) {
    if (!vm->has_memory || (uint64_t)dst + len > vm->mem_size || (uint64_t)src + len > vm->mem_size) {
        nw_vm_trap(vm, NW_TRAP_OOB_MEMORY);
    }
    if (len > 0) memmove(vm->mem_base + dst, vm->mem_base + src, len);
}

void nw_hlp_mem_fill(NwVM *vm, uint32_t dst, uint32_t val, uint32_t len) {
    if (!vm->has_memory || (uint64_t)dst + len > vm->mem_size) {
        nw_vm_trap(vm, NW_TRAP_OOB_MEMORY);
    }
    if (len > 0) memset(vm->mem_base + dst, (uint8_t)val, len);
}

void nw_hlp_mem_init(NwVM *vm, uint32_t mod_id, uint32_t data_idx, uint32_t dst, uint32_t src, uint32_t len) {
    const NwModule *mod = &vm->modules[mod_id];
    if (!vm->has_memory || data_idx >= mod->data_seg_count) nw_vm_trap(vm, NW_TRAP_OOB_MEMORY);
    const NwDataSeg *seg = &mod->data_segs[data_idx];
    if ((uint64_t)dst + len > vm->mem_size ||
        (seg->dropped ? (src != 0 || len != 0) : (uint64_t)src + len > seg->len)) {
        nw_vm_trap(vm, NW_TRAP_OOB_MEMORY);
    }
    if (len > 0) memcpy(vm->mem_base + dst, mod->wasm + seg->off + src, len);
}

void nw_hlp_data_drop(NwVM *vm, uint32_t mod_id, uint32_t data_idx) {
    if (data_idx < vm->modules[mod_id].data_seg_count) {
        vm->modules[mod_id].data_segs[data_idx].dropped = 1;
    }
}

void nw_hlp_array_copy(NwVM *vm, uint32_t dr, uint32_t di, uint32_t sr, uint32_t si, uint32_t len, uint32_t tid) {
    int rc = nw_gc_array_copy(vm, dr, di, sr, si, len, tid);
    if (rc != NW_TRAP_NONE) nw_vm_trap(vm, (uint32_t)rc);
}

void nw_hlp_array_fill(NwVM *vm, uint32_t arr_ref, uint32_t idx, uint64_t val, uint32_t len, uint32_t tid) {
    if (tid >= vm->type_count) nw_vm_trap(vm, NW_TRAP_COMPILE_ERR);
    const NwCanonType *ct = &vm->types[tid];
    if (nw_ct_kind(ct) != NW_TYPE_ARRAY) nw_vm_trap(vm, NW_TRAP_COMPILE_ERR);
    if (arr_ref == NW_REF_NULL) nw_vm_trap(vm, NW_TRAP_NULL_REF);
    if (!NW_REF_IS_HEAP(arr_ref)) nw_vm_trap(vm, NW_TRAP_BAD_CAST);
    NwObjHeader *h = (NwObjHeader *)(vm->gc_base + arr_ref);
    uint32_t htid = h->type_word & NW_TYPE_ID_MASK;
    if (htid >= vm->type_count || !nw_type_is_subtype(vm, htid, tid)) nw_vm_trap(vm, NW_TRAP_BAD_CAST);
    if ((uint64_t)idx + len > h->len_or_aux) nw_vm_trap(vm, NW_TRAP_OOB_ARRAY);
    uint8_t *p = (uint8_t *)h + NW_OBJ_HDR_BYTES + (size_t)idx * ct->count;
    for (uint32_t i = 0; i < len; i++) {
        switch (ct->size_bytes) {
            case NW_VAL_I8:  p[i] = (uint8_t)val; break;
            case NW_VAL_I16: { uint16_t v = (uint16_t)val; memcpy(p + (size_t)i * 2u, &v, 2); break; }
            case NW_VAL_I32: case NW_VAL_F32: case NW_VAL_REF: {
                uint32_t v = (uint32_t)val; memcpy(p + (size_t)i * 4u, &v, 4); break;
            }
            case NW_VAL_I64: case NW_VAL_F64:
                memcpy(p + (size_t)i * 8u, &val, 8); break;
            default: break;
        }
    }
}

void nw_hlp_push_exn_frame(
    NwVM *vm,
    uint64_t s_rbp,
    uint64_t s_rsp,
    uint32_t *s_gcb,
    const NwCatchClause *cl,
    uint64_t cnt_base
) {
    if (vm->exn_sp >= vm->exn_cap) {
        uint32_t nc = vm->exn_cap ? vm->exn_cap * 2u : 256u;
        NwExnFrame *nf = (NwExnFrame *)realloc(vm->exn_stack, nc * sizeof(NwExnFrame));
        if (!nf) nw_vm_trap(vm, NW_TRAP_OOM);
        vm->exn_stack = nf;
        vm->exn_cap = nc;
    }
    vm->exn_stack[vm->exn_sp++] = (NwExnFrame){
        s_rbp,
        s_rsp,
        s_gcb,
        (uint32_t)(cnt_base & 0xFFFFFFFFULL),
        (uint32_t)(cnt_base >> 32),
        cl
    };
}

uint32_t nw_hlp_table_lookup(NwVM *vm, uint32_t table_idx, uint32_t expected_canon_tid) {
    if (!vm->has_table || table_idx >= vm->table_size) nw_vm_trap(vm, NW_TRAP_INDIRECT_CALL);
    uint32_t fref = vm->table_funcs[table_idx];
    if (!NW_REF_IS_FUNC(fref)) nw_vm_trap(vm, NW_TRAP_INDIRECT_CALL);
    uint32_t fid = NW_FUNC_ID(fref);
    if (fid >= vm->func_count || !nw_type_is_subtype(vm, vm->funcs[fid].type_id, expected_canon_tid)) {
        nw_vm_trap(vm, NW_TRAP_INDIRECT_CALL);
    }
    return fid;
}

uint32_t nw_hlp_call_ref_lookup(NwVM *vm, uint32_t func_ref, uint32_t expected_canon_tid) {
    if (func_ref == NW_REF_NULL) nw_vm_trap(vm, NW_TRAP_NULL_REF);
    if (!NW_REF_IS_FUNC(func_ref)) nw_vm_trap(vm, NW_TRAP_INDIRECT_CALL);
    uint32_t fid = NW_FUNC_ID(func_ref);
    if (fid >= vm->func_count || !nw_type_is_subtype(vm, vm->funcs[fid].type_id, expected_canon_tid)) {
        nw_vm_trap(vm, NW_TRAP_INDIRECT_CALL);
    }
    return fid;
}

void nw_hlp_check_obj_type(NwVM *vm, uint32_t ref, uint32_t expected_canon_tid) {
    if (ref == NW_REF_NULL) nw_vm_trap(vm, NW_TRAP_NULL_REF);
    if (!NW_REF_IS_HEAP(ref)) nw_vm_trap(vm, NW_TRAP_BAD_CAST);
    uint32_t tid = ((NwObjHeader *)(vm->gc_base + ref))->type_word & NW_TYPE_ID_MASK;
    if (tid == NW_TYPE_EXN_BOX || !nw_type_is_subtype(vm, tid, expected_canon_tid)) {
        nw_vm_trap(vm, NW_TRAP_BAD_CAST);
    }
}

uint32_t nw_hlp_array_len(NwVM *vm, uint32_t ref) {
    if (ref == NW_REF_NULL) nw_vm_trap(vm, NW_TRAP_NULL_REF);
    if (!NW_REF_IS_HEAP(ref)) nw_vm_trap(vm, NW_TRAP_BAD_CAST);
    NwObjHeader *h = (NwObjHeader *)(vm->gc_base + ref);
    uint32_t tid = h->type_word & NW_TYPE_ID_MASK;
    if (tid >= vm->type_count || nw_ct_kind(&vm->types[tid]) != NW_TYPE_ARRAY) {
        nw_vm_trap(vm, NW_TRAP_BAD_CAST);
    }
    return h->len_or_aux;
}

void nw_hlp_table_set(NwVM *vm, uint32_t table_idx, uint32_t val) {
    if (!vm->has_table || table_idx >= vm->table_size) nw_vm_trap(vm, NW_TRAP_OOB_ARRAY);
    if (val != NW_REF_NULL && (!NW_REF_IS_FUNC(val) || NW_FUNC_ID(val) >= vm->func_count)) {
        nw_vm_trap(vm, NW_TRAP_BAD_CAST);
    }
    vm->table_funcs[table_idx] = val;
}
