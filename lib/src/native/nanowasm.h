#ifndef NANOWASM_H
#define NANOWASM_H

#include "nw_platform.h"

#include <setjmp.h>
#include <stdbool.h>
#include <stddef.h>
#include <stdint.h>
#include <stdatomic.h>

/* ============================================================================
 * NanoWasm: Ultra-lean, cross-platform, sandboxed WasmGC + EH runtime
 *   Backends: x86-64 lazy JIT (SysV & Win64), ARM64 lazy JIT (AAPCS64),
 *             ARM32 (ARMv7-A + VFPv3-D16) lazy JIT (AAPCS),
 *             x86-32 (i686 + SSE2) lazy JIT (cdecl),
 *             RISC-V 64 (RV64IMAFD) lazy JIT (LP64D),
 *             Portable C11 WasmGC+EH Bytecode Interpreter (iOS & fallback)
 *
 * 32-bit Tagged Reference Encoding (uint32_t):
 *   0x00000000          : ref.null (also uninitialized lazy immutable GC global)
 *   (r & 7) == 0, r!=0  : 8-byte-aligned byte offset into vm->gc_base (up to 4 GiB)
 *   (r & 1) == 1        : i31ref: value = (int32_t)r >> 1 (signed) / (uint32_t)r >> 1
 *   (r & 7) == 2        : funcref: global func_id = r >> 3
 * ============================================================================ */

#define NW_REF_NULL        0u
#define NW_REF_UNINIT      0u
#define NW_REF_IS_HEAP(r)  (((r) != 0u) && (((r) & 7u) == 0u))
#define NW_REF_IS_I31(r)   (((r) & 1u) != 0u)
#define NW_REF_IS_FUNC(r)  (((r) & 7u) == 2u)
#define NW_MAKE_I31(v)     (((uint32_t)(v) << 1) | 1u)
#define NW_I31_GET_S(r)    ((int32_t)(r) >> 1)
#define NW_I31_GET_U(r)    (((uint32_t)(r) >> 1) & 0x7FFFFFFFu)
#define NW_MAKE_FUNC(id)   (((uint32_t)(id) << 3) | 2u)
#define NW_FUNC_ID(r)      ((uint32_t)(r) >> 3)

#define NW_TYPE_EXN_BOX    0x00FFFFFEu
#define NW_TYPE_FWD_MASK   0x80000000u
#define NW_TYPE_ID_MASK    0x00FFFFFFu
#define NW_OBJ_HDR_BYTES   8u
#define NW_SUPER_NONE      0xFFFFFFFFu

#define NW_MAX_HOST_SLOTS  256u
#define NW_MAX_HTTP_SLOTS  64
#define NW_MAX_TAGS        16u

typedef enum {
    NW_VAL_I32  = 0,
    NW_VAL_I64  = 1,
    NW_VAL_F32  = 2,
    NW_VAL_F64  = 3,
    NW_VAL_REF  = 4,
    NW_VAL_I8   = 5,
    NW_VAL_I16  = 6,
    NW_VAL_VOID = 7,
} NwValKind;

#define NW_HT_NOEXN    (-0x0c)
#define NW_HT_NOFUNC   (-0x0d)
#define NW_HT_NOEXTERN (-0x0e)
#define NW_HT_NONE     (-0x0f)
#define NW_HT_FUNC     (-0x10)
#define NW_HT_EXTERN   (-0x11)
#define NW_HT_ANY      (-0x12)
#define NW_HT_EQ       (-0x13)
#define NW_HT_I31      (-0x14)
#define NW_HT_STRUCT   (-0x15)
#define NW_HT_ARRAY    (-0x16)
#define NW_HT_EXN      (-0x17)

typedef enum {
    NW_TYPE_FUNC   = 0,
    NW_TYPE_STRUCT = 1,
    NW_TYPE_ARRAY  = 2,
} NwTypeKind;

#define NW_TYPE_FLAG_FINAL 0x01u

/* Compact field descriptor (4 bytes) */
typedef struct {
    uint16_t offset;
    uint8_t  kind;
    uint8_t  mut;
} NwFieldDesc;

/* Canonical type entry (16 bytes, full 32-bit super_id!) */
typedef struct {
    uint32_t data_off;   /* index into vm->fields (struct) or vm->sig_bytes (func) */
    uint32_t super_id;   /* NW_SUPER_NONE (0xFFFFFFFF) if no supertype */
    uint16_t count;      /* struct: field count; func: param count; array: elem_size */
    uint16_t size_bytes; /* struct: aligned total object size; func: ret_kind; array: elem_kind */
    uint8_t  kind_flags; /* bits 0..1: NwTypeKind; bit 2: FINAL; bit 3: has_refs/mut */
    uint8_t  depth;      /* inheritance depth (0..255) */
    uint16_t pad;
} NwCanonType;

static inline uint8_t nw_ct_kind(const NwCanonType *ct)     { return ct->kind_flags & 3u; }
static inline int     nw_ct_final(const NwCanonType *ct)    { return (ct->kind_flags & 4u) != 0; }
static inline int     nw_ct_has_refs(const NwCanonType *ct) { return (ct->kind_flags & 8u) != 0; }

/* Compact GC object header (8 bytes) */
typedef struct {
    uint32_t type_word;
    uint32_t len_or_aux;
} NwObjHeader;

typedef struct {
    NwObjHeader hdr;
    uint32_t    tag_id;
    uint32_t    payload_ref;
} NwExnBox;

#define NW_FUNC_FLAG_HOST   0x01u
#define NW_FUNC_FLAG_CUSTOM 0x02u

/* Function metadata (16 bytes, 100% read-only after load) */
typedef struct {
    uint32_t code_off;
    uint32_t code_len;
    uint32_t type_id;
    uint16_t mod_id;
    uint8_t  flags;
    uint8_t  pad;
} NwFuncMeta;

/* Global metadata (8 bytes, 100% read-only after load) */
typedef struct {
    uint32_t init_off;
    uint16_t mod_id;
    uint8_t  kind;
    uint8_t  flags; /* bit 0: mut, bit 1: lazy_gc */
} NwGlobalMeta;

/* Passive or active data segment reference (16 bytes) */
typedef struct {
    uint32_t off;
    uint32_t len;
    uint32_t active_mem_off;
    uint8_t  dropped;
    uint8_t  is_active;
    uint8_t  pad[2];
} NwDataSeg;

/* Exported root symbol entry */
typedef struct {
    char    *name;
    uint8_t  kind; /* 0 = func, 2 = memory */
    uint8_t  pad[3];
    uint32_t index;
} NwRootExport;

/* Per-module descriptor (full 32-bit maps -> no 65K limit!) */
typedef struct {
    const uint8_t  *wasm;
    size_t          wasm_len;
    NwMappedFile    mapped_file;
    int             wasm_ownership; /* 0=in nwm image, 1=mapped file, 2=malloc copy */

    const uint32_t *type_map;
    uint32_t        type_count;

    const uint32_t *func_map;
    uint32_t        func_count;

    const uint32_t *global_map;
    uint32_t        global_count;

    const uint32_t *tag_map;
    uint32_t        tag_count;

    NwDataSeg      *data_segs;
    uint32_t        data_seg_count;

    int32_t         start_func_id;
} NwModule;

typedef struct {
    uint8_t  kind;
    uint8_t  pad[3];
    uint32_t tag_id;
    void    *target_rip; /* JIT: machine code addr; Interp: bytecode offset cast to uintptr_t */
    uint32_t target_gc_slots;
    uint32_t target_exn_depth;
} NwCatchClause;

typedef struct {
    uint64_t             saved_rbp;
    uint64_t             saved_rsp;
    uint32_t            *saved_gc_base;
    uint32_t             fn_exn_base;
    uint32_t             clause_count;
    const NwCatchClause *clauses;
} NwExnFrame;

typedef enum {
    NW_TRAP_NONE = 0,
    NW_TRAP_UNREACHABLE = 1,
    NW_TRAP_OOB_MEMORY = 2,
    NW_TRAP_NULL_REF = 3,
    NW_TRAP_BAD_CAST = 4,
    NW_TRAP_OOB_ARRAY = 5,
    NW_TRAP_DIV_ZERO = 6,
    NW_TRAP_INT_OVERFLOW = 7,
    NW_TRAP_STACK_OVERFLOW = 8,
    NW_TRAP_TIMEOUT = 9,
    NW_TRAP_CANCELLED = 10,
    NW_TRAP_FUEL = 11,
    NW_TRAP_OOM = 12,
    NW_TRAP_PROC_EXIT = 13,
    NW_TRAP_UNCAUGHT_EXN = 14,
    NW_TRAP_COMPILE_ERR = 15,
    NW_TRAP_HOST_ERROR = 16,
    NW_TRAP_INDIRECT_CALL = 17,
} NwTrapCode;

typedef struct {
    const char    *name;
    const uint8_t *wasm;
    size_t         wasm_len;
} NwLinkedModule;

typedef struct {
    const char    *module;
    const char    *name;
    const int32_t *param_kinds;
    size_t         param_count;
    const int32_t *result_kinds;
    size_t         result_count;
    size_t         function_index;
} NwCustomHostFunc;

typedef struct NwVM NwVM;

typedef int (*NwCustomHostInvokeFn)(
    void *user_data,
    size_t function_index,
    NwVM *vm,
    const uint64_t *arg_bits,
    const int32_t *arg_kinds,
    size_t arg_count,
    uint64_t *res_bits,
    const int32_t *res_kinds,
    size_t res_count,
    char **error_out
);

typedef void (*NwCustomHostDisposeFn)(void *user_data);

typedef struct {
    void                  *user_data;
    NwCustomHostInvokeFn   invoke;
    NwCustomHostDisposeFn  dispose;
    const NwCustomHostFunc *functions;
    size_t                 function_count;
} NwCustomHostImports;

typedef struct {
    void *user_data;
    /* Synchronous blocking HTTP (ktor_wasi.request_execute) */
    int (*execute)(
        void *user_data,
        const uint8_t *req_meta, size_t req_meta_len,
        const uint8_t *req_body, size_t req_body_len,
        uint8_t **resp_meta_out, size_t *resp_meta_len_out,
        uint8_t **resp_body_out, size_t *resp_body_len_out
    );
    /* Non-blocking parallel HTTP (ktor_wasi.request_start / request_poll / request_poll_any) */
    int (*start_async)(
        void *user_data,
        int32_t slot_id,
        const uint8_t *req_meta, size_t req_meta_len,
        const uint8_t *req_body, size_t req_body_len
    );
    /* Returns: 0 = pending, 1 = done ok, -1 = error/cancelled */
    int (*poll_async)(
        void *user_data,
        int32_t slot_id,
        uint8_t **resp_meta_out, size_t *resp_meta_len_out,
        uint8_t **resp_body_out, size_t *resp_body_len_out
    );
    void (*cancel_async)(void *user_data, int32_t slot_id);
    void (*free_buffer)(void *user_data, uint8_t *buf, size_t len);
    void (*dispose)(void *user_data);
} NwHttpHandler;

typedef struct {
    const char *backing_path;
    const char *guest_path;
    int         read_only;
    int64_t     max_bytes;
    int32_t     max_entries;
    int64_t     max_file_bytes;
} NwStorageConfig;

typedef struct {
    uint64_t max_memory_bytes;
    uint64_t max_gc_bytes;
    uint64_t fuel;
    uint64_t max_execution_millis;
    uint64_t max_table_elements;
    size_t   max_host_call_bytes;
    uint64_t max_output_bytes;
    size_t   max_http_response_bytes;
    uint64_t max_wasi_poll_millis;
} NwLimits;

typedef struct NwWasiState   NwWasiState;
typedef struct NwHttpState   NwHttpState;
typedef struct NwJitArena    NwJitArena;
typedef struct NwInterpState NwInterpState;

typedef int32_t (*NwBuiltinHostFn)(NwVM *vm, const uint64_t *args);

typedef struct {
    uint32_t        func_id;
    uint32_t        tramp_off;
    uint8_t         is_custom;
    uint8_t         nargs;
    uint16_t        pad;
    NwBuiltinHostFn builtin_fn;
    uint32_t        custom_idx;
} NwHostSlot;

/* Owned copy of consumer host function metadata */
typedef struct {
    char    *module;
    char    *name;
    int32_t *param_kinds;
    size_t   param_count;
    int32_t *result_kinds;
    size_t   result_count;
    size_t   function_index;
} NwOwnedCustomFunc;

/* ============================================================================
 * Main VM State — Hot fields at top for disp8 / short-offset access!
 * ============================================================================ */
struct NwVM {
    uint32_t      *func_offs;       /* +0:   [func_count], 32-bit offset into jit_base (or slot+1 for interp) */
    uint64_t      *globals;         /* +8:   [global_count] */
    uint8_t       *mem_base;        /* +16:  linear memory base */
    uint64_t       mem_size;        /* +24:  linear memory current byte size */
    uint32_t       gc_bump;         /* +32:  next alloc offset in active semispace */
    uint32_t       gc_limit;        /* +36:  end offset of current alloc budget */
    int32_t        interrupt_ctr;   /* +40:  decremented at loops/calls */
    uint32_t       exn_sp;          /* +44:  current depth of exn_stack */
    NwExnFrame    *exn_stack;       /* +48:  dynamic try_table handler stack */
    uint64_t       stack_limit;     /* +56:  native sp guard address */
    uint32_t       caught_val0;     /* +64 */
    uint32_t       caught_val1;     /* +68 */
    uint8_t       *gc_base;         /* +72:  constant base of 2x semispace virtual arena */
    uint32_t      *gc_stack_base;   /* +80:  exact GC ref root stack */
    uint32_t      *gc_stack_limit;  /* +88 */
    uint32_t       exn_cap;         /* +96 */
    uint32_t       trap_code;       /* +100 */
    uint64_t       entry_rbp;       /* +104 */
    uint64_t       entry_rsp;       /* +112 */
    uint8_t       *jit_base;        /* +120: constant base of 16 MiB JIT arena */
    void          *entry_unwind_rip;/* +128 */

    /* Interpreter trap unwind point */
    int            interp_active;
    jmp_buf        interp_trap_jmp;

    /* Read-only metadata image (file-mapped .nwm or anonymous vmem) */
    uint8_t       *nwm_img;
    size_t         nwm_img_len;
    int            nwm_is_mapped_file;
    NwMappedFile   nwm_mapped_file;
    size_t         func_offs_len;
    size_t         globals_len;

    NwHostSlot     host_slots[NW_MAX_HOST_SLOTS];
    uint32_t       host_slot_count;

    const NwCanonType  *types;
    uint32_t            type_count;

    const NwFieldDesc  *fields;
    uint32_t            field_count;

    const uint8_t      *sig_bytes;
    uint32_t            sig_count;

    const NwFuncMeta   *funcs;
    uint32_t            func_count;

    const NwGlobalMeta *global_metas;
    uint32_t            global_count;

    const uint32_t     *ref_global_ids;
    uint32_t            ref_global_count;

    uint32_t            tag_count;
    uint32_t            tag_types[NW_MAX_TAGS];

    NwModule           *modules;
    uint32_t            module_count;

    /* Root exports (functions and memories) */
    NwRootExport       *exports;
    uint32_t            export_count;

    /* Single optional funcref table (multi-table modules are rejected) */
    uint32_t           *table_funcs;
    uint32_t            table_size;
    uint32_t            table_max;
    int                 has_table;

    /* Linear memory reservation */
    uint64_t            mem_max_bytes;
    uint64_t            mem_committed;
    int                 has_memory;

    /* GC semi-space arena */
    uint32_t            gc_space_size;
    uint32_t            gc_active_half;
    uint32_t            gc_committed[2];
    uint32_t            gc_threshold;
    uint64_t            gc_collections;
    uint64_t            gc_total_alloc_bytes;
    uint32_t            gc_last_live_bytes;

    /* Execution backend state */
    NwJitArena         *jit;
    NwInterpState      *interp;
    uint32_t            jit_compiled_count;
    size_t              jit_code_bytes;

    /* Execution limits / preemption */
    NwLimits            limits;
    atomic_int          cancel_requested;
    uint64_t            call_deadline_ms;
    uint64_t            fuel_remaining;
    atomic_int          deadline_paused;
    uint64_t            deadline_pause_start_ms;
    uint64_t            deadline_paused_total_ms;

    /* Fast-path exports for extension ABI */
    int32_t             ext_start_fn;
    int32_t             ext_arg_prepare;
    int32_t             ext_arg_window;
    int32_t             ext_arg_commit;
    int32_t             ext_call_start;
    int32_t             ext_call_poll;
    int32_t             ext_next_wake;
    int32_t             ext_cancel;
    int32_t             ext_res_len;
    int32_t             ext_res_win;
    int32_t             ext_err_len;
    int32_t             ext_err_win;

    /* Built-in and consumer host capabilities */
    NwWasiState          *wasi;
    NwHttpState          *http;
    void                 *custom_user_data;
    NwCustomHostInvokeFn  custom_invoke;
    NwCustomHostDisposeFn custom_dispose;
    NwOwnedCustomFunc    *custom_funcs;
    uint32_t              custom_func_count;

    char                  error_msg[512];
    uint32_t              uncaught_exn_ref;
    int32_t               proc_exit_code;
};

/* ---------- Public Core VM API ---------- */

void  nw_set_default_cache_dir(const char *dir);

NwVM *nw_vm_create(
    const NwLimits *limits,
    const NwHttpHandler *http,
    const NwStorageConfig *storage,
    const NwCustomHostImports *custom_imports
);
void  nw_vm_destroy(NwVM *vm);

int   nw_vm_load_extension(NwVM *vm, const char *runtime_dir, const uint8_t *ext_wasm, size_t ext_wasm_len);
int   nw_vm_load_modules(
    NwVM *vm,
    const NwLinkedModule *runtime_modules,
    size_t runtime_module_count,
    const uint8_t *root_wasm,
    size_t root_wasm_len
);
int   nw_vm_validate_wasm(const uint8_t *wasm, size_t wasm_len, char *err_buf, size_t err_cap);

int32_t nw_vm_find_export_func(const NwVM *vm, const char *name);
int     nw_vm_find_export_mem(const NwVM *vm, const char *name);

int   nw_vm_call_void(NwVM *vm, uint32_t func_id);
int   nw_vm_call_i32_2(NwVM *vm, uint32_t func_id, int32_t a, int32_t b, int32_t *res_out);
int   nw_vm_call_generic(
    NwVM *vm,
    uint32_t func_id,
    const uint64_t *args,
    size_t arg_count,
    uint64_t *res_out
);

int   nw_vm_mem_read(NwVM *vm, uint32_t offset, uint8_t *dst, size_t len);
int   nw_vm_mem_write(NwVM *vm, uint32_t offset, const uint8_t *src, size_t len);
void  nw_gc_collect(NwVM *vm, uint32_t *cur_gc_sp);
void  nw_vm_trim_idle(NwVM *vm, int evict_jit);
void  nw_vm_request_cancel(NwVM *vm);
void  nw_vm_clear_cancel(NwVM *vm);
void  nw_vm_set_deadline_paused(NwVM *vm, int paused);
int   nw_vm_check_deadline_exceeded(const NwVM *vm);

/* ---------- Internal Cross-Module API ---------- */
void     nw_set_error(NwVM *vm, const char *fmt, ...);

int      nw_gc_init(NwVM *vm);
void     nw_gc_destroy(NwVM *vm);
int      nw_mem_init(NwVM *vm, uint32_t initial_pages, uint32_t max_pages);
void     nw_mem_destroy(NwVM *vm);
int32_t  nw_mem_grow(NwVM *vm, uint32_t delta_pages);
uint32_t nw_gc_alloc_slow(NwVM *vm, uint32_t size_bytes, uint32_t type_word, uint32_t len_or_aux, uint32_t *cur_gc_sp);
uint32_t nw_gc_alloc_array(NwVM *vm, uint32_t canon_type_id, uint32_t len, uint32_t *cur_gc_sp);
uint32_t nw_gc_alloc_array_data(NwVM *vm, uint32_t mod_id, uint32_t canon_type_id, uint32_t data_idx, uint32_t data_off, uint32_t len, uint32_t *cur_gc_sp);
int      nw_gc_array_copy(NwVM *vm, uint32_t dst_ref, uint32_t dst_i, uint32_t src_ref, uint32_t src_i, uint32_t len, uint32_t dst_type_id);
int      nw_type_is_subtype(const NwVM *vm, uint32_t actual_id, uint32_t expected_id);
int      nw_ref_test_heap(const NwVM *vm, uint32_t ref, int32_t target_ht, int nullable);
uint32_t nw_eval_lazy_global(NwVM *vm, uint32_t global_id, uint32_t *cur_gc_sp);

/* Backend execution interface (implemented by jit_x64.c, jit_arm64.c, jit_arm32.c, jit_x86.c, jit_rv64.c, or interp.c) */
int      nw_exec_init(NwVM *vm);
void     nw_exec_destroy(NwVM *vm);
uint32_t nw_exec_bind_builtin_host(NwVM *vm, uint32_t func_id, NwBuiltinHostFn fn, uint32_t nargs);
uint32_t nw_exec_bind_custom_host(NwVM *vm, uint32_t func_id, uint32_t custom_idx, uint32_t nargs);
void     nw_exec_mark_evict_base(NwVM *vm);
void     nw_exec_evict_idle(NwVM *vm);
int      nw_exec_enter(NwVM *vm, uint32_t func_id, const uint64_t *args, size_t arg_count, uint64_t *res_out);
void     nw_vm_trap(NwVM *vm, uint32_t trap_code) __attribute__((noreturn));
void     nw_vm_throw(NwVM *vm, uint32_t tag_id, uint32_t payload_ref, uint32_t *cur_gc_sp) __attribute__((noreturn));
void     nw_vm_throw_ref(NwVM *vm, uint32_t exn_ref) __attribute__((noreturn));
void     nw_vm_check_interrupt(NwVM *vm);
void     nw_exec_unwind(NwVM *vm, void *rip, uint64_t rbp, uint64_t rsp, uint32_t *gc_sp) __attribute__((noreturn));

/* Host imports */
int      nw_host_init(NwVM *vm, const NwHttpHandler *http, const NwStorageConfig *storage, const NwCustomHostImports *custom);
void     nw_host_destroy(NwVM *vm);
void     nw_host_http_reset(NwVM *vm);
int      nw_host_bind_import(NwVM *vm, const char *mod_name, const char *field_name, uint32_t func_id);
uint64_t nw_host_invoke_custom(NwVM *vm, uint32_t custom_idx, const uint64_t *raw_args);
const NwHostSlot *nw_host_find_slot(const NwVM *vm, uint32_t func_id);

/* Shared exact-spec numeric / bulk / table helpers (implemented in nw_helpers.c) */
uint32_t nw_hlp_i32_clz(uint32_t x);
uint32_t nw_hlp_i32_ctz(uint32_t x);
uint32_t nw_hlp_i32_popcnt(uint32_t x);
uint64_t nw_hlp_i64_clz(uint64_t x);
uint64_t nw_hlp_i64_ctz(uint64_t x);
uint64_t nw_hlp_i64_popcnt(uint64_t x);
uint32_t nw_hlp_f32_ceil(uint32_t x);
uint32_t nw_hlp_f32_floor(uint32_t x);
uint32_t nw_hlp_f32_trunc(uint32_t x);
uint32_t nw_hlp_f32_nearest(uint32_t x);
uint32_t nw_hlp_f32_min(uint32_t a, uint32_t b);
uint32_t nw_hlp_f32_max(uint32_t a, uint32_t b);
uint64_t nw_hlp_f64_ceil(uint64_t x);
uint64_t nw_hlp_f64_floor(uint64_t x);
uint64_t nw_hlp_f64_trunc(uint64_t x);
uint64_t nw_hlp_f64_nearest(uint64_t x);
uint64_t nw_hlp_f64_min(uint64_t a, uint64_t b);
uint64_t nw_hlp_f64_max(uint64_t a, uint64_t b);
int32_t  nw_hlp_i32_trunc_f32_s(NwVM *vm, uint32_t x);
uint32_t nw_hlp_i32_trunc_f32_u(NwVM *vm, uint32_t x);
int32_t  nw_hlp_i32_trunc_f64_s(NwVM *vm, uint64_t x);
uint32_t nw_hlp_i32_trunc_f64_u(NwVM *vm, uint64_t x);
int64_t  nw_hlp_i64_trunc_f32_s(NwVM *vm, uint32_t x);
uint64_t nw_hlp_i64_trunc_f32_u(NwVM *vm, uint32_t x);
int64_t  nw_hlp_i64_trunc_f64_s(NwVM *vm, uint64_t x);
uint64_t nw_hlp_i64_trunc_f64_u(NwVM *vm, uint64_t x);
int32_t  nw_hlp_i32_trunc_sat_f32_s(uint32_t x);
uint32_t nw_hlp_i32_trunc_sat_f32_u(uint32_t x);
int32_t  nw_hlp_i32_trunc_sat_f64_s(uint64_t x);
uint32_t nw_hlp_i32_trunc_sat_f64_u(uint64_t x);
int64_t  nw_hlp_i64_trunc_sat_f32_s(uint32_t x);
uint64_t nw_hlp_i64_trunc_sat_f32_u(uint32_t x);
int64_t  nw_hlp_i64_trunc_sat_f64_s(uint64_t x);
uint64_t nw_hlp_i64_trunc_sat_f64_u(uint64_t x);
uint32_t nw_hlp_f32_convert_i64_s(int64_t x);
uint32_t nw_hlp_f32_convert_i64_u(uint64_t x);
uint64_t nw_hlp_f64_convert_i64_s(int64_t x);
uint64_t nw_hlp_f64_convert_i64_u(uint64_t x);
int32_t  nw_hlp_i32_div_s(NwVM *vm, int32_t a, int32_t b);
uint32_t nw_hlp_i32_div_u(NwVM *vm, uint32_t a, uint32_t b);
int32_t  nw_hlp_i32_rem_s(NwVM *vm, int32_t a, int32_t b);
uint32_t nw_hlp_i32_rem_u(NwVM *vm, uint32_t a, uint32_t b);
int64_t  nw_hlp_i64_div_s(int64_t a, int64_t b, NwVM *vm);
uint64_t nw_hlp_i64_div_u(uint64_t a, uint64_t b, NwVM *vm);
int64_t  nw_hlp_i64_rem_s(int64_t a, int64_t b, NwVM *vm);
uint64_t nw_hlp_i64_rem_u(uint64_t a, uint64_t b, NwVM *vm);
uint64_t nw_hlp_i64_shl(uint64_t a, uint64_t b);
int64_t  nw_hlp_i64_shr_s(int64_t a, uint64_t b);
uint64_t nw_hlp_i64_shr_u(uint64_t a, uint64_t b);
uint64_t nw_hlp_i64_rotl(uint64_t a, uint64_t b);
uint64_t nw_hlp_i64_rotr(uint64_t a, uint64_t b);
void     nw_hlp_mem_copy(NwVM *vm, uint32_t dst, uint32_t src, uint32_t len);
void     nw_hlp_mem_fill(NwVM *vm, uint32_t dst, uint32_t val, uint32_t len);
void     nw_hlp_mem_init(NwVM *vm, uint32_t mod_id, uint32_t data_idx, uint32_t dst, uint32_t src, uint32_t len);
void     nw_hlp_data_drop(NwVM *vm, uint32_t mod_id, uint32_t data_idx);
void     nw_hlp_array_copy(NwVM *vm, uint32_t dst_ref, uint32_t dst_i, uint32_t src_ref, uint32_t src_i, uint32_t len, uint32_t dst_tid);
void     nw_hlp_array_fill(NwVM *vm, uint32_t arr_ref, uint32_t idx, uint64_t val, uint32_t len, uint32_t tid);
void     nw_hlp_push_exn_frame(NwVM *vm, uint64_t saved_rbp, uint64_t saved_rsp, uint32_t *saved_gc_base, const NwCatchClause *clauses, uint64_t count_and_exn_base);
uint32_t nw_hlp_table_lookup(NwVM *vm, uint32_t table_idx, uint32_t expected_canon_tid);
uint32_t nw_hlp_call_ref_lookup(NwVM *vm, uint32_t func_ref, uint32_t expected_canon_tid);
void     nw_hlp_check_obj_type(NwVM *vm, uint32_t ref, uint32_t expected_canon_tid);
uint32_t nw_hlp_array_len(NwVM *vm, uint32_t ref);
void     nw_hlp_table_set(NwVM *vm, uint32_t table_idx, uint32_t val);

#endif /* NANOWASM_H */
