#include "nanowasm_kmp.h"
#include "nanowasm.h"

#include <stdatomic.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

/* ============================================================================
 * NanoWasm KMP C API Adapter
 *   - Bridges nanowasm_kmp_* C API onto core NwVM (JIT/Interpreter)
 *   - Supports concurrent 32-slot parallel async HTTP via execute_start/poll
 *   - Persistent per-instance async call thread for non-blocking poll + timeout
 * ============================================================================ */

static char *dup_err(const char *msg) {
    if (!msg || !msg[0]) msg = "unknown NanoWasm error";
    size_t n = strlen(msg) + 1u;
    char *c = (char *)malloc(n);
    if (c) memcpy(c, msg, n);
    return c;
}

static void set_err(char **error_out, const char *msg) {
    if (error_out) *error_out = dup_err(msg);
}

void nanowasm_kmp_set_default_cache_dir(const char *directory) {
    nw_set_default_cache_dir(directory);
}

void nanowasm_kmp_string_free(char *string) {
    free(string);
}

/* ---------- Compiled Module ---------- */

struct nanowasm_kmp_module {
    uint8_t *wasm;
    size_t   wasm_len;
};

nanowasm_kmp_module_t *nanowasm_kmp_compile(const uint8_t *wasm, size_t wasm_len, char **error_out) {
    if (error_out) *error_out = NULL;
    if (!wasm || wasm_len < 8) {
        set_err(error_out, "invalid wasm module");
        return NULL;
    }
    char err[256] = {0};
    if (!nw_vm_validate_wasm(wasm, wasm_len, err, sizeof(err))) {
        set_err(error_out, err[0] ? err : "wasm validation failed");
        return NULL;
    }
    nanowasm_kmp_module_t *mod = (nanowasm_kmp_module_t *)calloc(1, sizeof(*mod));
    if (!mod) { set_err(error_out, "out of memory"); return NULL; }
    mod->wasm = (uint8_t *)malloc(wasm_len);
    if (!mod->wasm) { free(mod); set_err(error_out, "out of memory"); return NULL; }
    memcpy(mod->wasm, wasm, wasm_len);
    mod->wasm_len = wasm_len;
    return mod;
}

void nanowasm_kmp_module_close(nanowasm_kmp_module_t *module) {
    if (!module) return;
    free(module->wasm);
    free(module);
}

/* ---------- HTTP Bridge (Sync + 32-Slot Parallel Async) ---------- */

typedef struct {
    nanowasm_kmp_http_handler_t kmp;
    NwVM                       *vm;
    void                       *async_ops[NW_MAX_HTTP_SLOTS + 1];
} ApiHttpBridge;

static int api_http_execute(
    void *ud,
    const uint8_t *rmeta, size_t rmlen,
    const uint8_t *rbody, size_t rblen,
    uint8_t **ometa, size_t *omlen,
    uint8_t **obody, size_t *oblen
) {
    ApiHttpBridge *b = (ApiHttpBridge *)ud;
    if (!b || !b->kmp.execute_start || !b->kmp.execute_poll) return 0;
    void *op = b->kmp.execute_start(b->kmp.user_data, rmeta, rmlen, rbody, rblen);
    if (!op) return 0;

    int status = 0;
    while (status == 0) {
        status = b->kmp.execute_poll(b->kmp.user_data, op, ometa, omlen, obody, oblen);
        if (status != 0) break;
        if (b->vm) {
            if (atomic_load_explicit(&b->vm->cancel_requested, memory_order_acquire)) {
                if (b->kmp.execute_dispose) b->kmp.execute_dispose(b->kmp.user_data, op);
                nw_vm_trap(b->vm, NW_TRAP_CANCELLED);
            }
            if (nw_vm_check_deadline_exceeded(b->vm)) {
                if (b->kmp.execute_dispose) b->kmp.execute_dispose(b->kmp.user_data, op);
                nw_vm_trap(b->vm, NW_TRAP_TIMEOUT);
            }
        }
        nw_sleep_ms(2);
    }
    if (b->kmp.execute_dispose) b->kmp.execute_dispose(b->kmp.user_data, op);
    return status > 0 ? 1 : 0;
}

static int api_http_start_async(
    void *ud, int32_t slot_id,
    const uint8_t *rmeta, size_t rmlen,
    const uint8_t *rbody, size_t rblen
) {
    ApiHttpBridge *b = (ApiHttpBridge *)ud;
    if (!b || !b->kmp.execute_start || slot_id <= 0 || slot_id > NW_MAX_HTTP_SLOTS) return 0;
    if (b->async_ops[slot_id] && b->kmp.execute_dispose) {
        b->kmp.execute_dispose(b->kmp.user_data, b->async_ops[slot_id]);
        b->async_ops[slot_id] = NULL;
    }
    void *op = b->kmp.execute_start(b->kmp.user_data, rmeta, rmlen, rbody, rblen);
    if (!op) return 0;
    b->async_ops[slot_id] = op;
    return 1;
}

static int api_http_poll_async(
    void *ud, int32_t slot_id,
    uint8_t **ometa, size_t *omlen,
    uint8_t **obody, size_t *oblen
) {
    ApiHttpBridge *b = (ApiHttpBridge *)ud;
    if (!b || !b->kmp.execute_poll || slot_id <= 0 || slot_id > NW_MAX_HTTP_SLOTS) return -1;
    void *op = b->async_ops[slot_id];
    if (!op) return -1;
    int status = b->kmp.execute_poll(b->kmp.user_data, op, ometa, omlen, obody, oblen);
    if (status != 0) {
        if (b->kmp.execute_dispose) b->kmp.execute_dispose(b->kmp.user_data, op);
        b->async_ops[slot_id] = NULL;
    }
    return status;
}

static void api_http_cancel_async(void *ud, int32_t slot_id) {
    ApiHttpBridge *b = (ApiHttpBridge *)ud;
    if (!b || slot_id <= 0 || slot_id > NW_MAX_HTTP_SLOTS) return;
    if (b->async_ops[slot_id]) {
        if (b->kmp.execute_dispose) b->kmp.execute_dispose(b->kmp.user_data, b->async_ops[slot_id]);
        b->async_ops[slot_id] = NULL;
    }
}

static void api_http_free_buffer(void *ud, uint8_t *buf, size_t len) {
    ApiHttpBridge *b = (ApiHttpBridge *)ud;
    if (b && b->kmp.free_buffer) b->kmp.free_buffer(b->kmp.user_data, buf, len);
    else free(buf);
}

static void api_http_dispose(void *ud) {
    ApiHttpBridge *b = (ApiHttpBridge *)ud;
    if (!b) return;
    for (int i = 1; i <= NW_MAX_HTTP_SLOTS; i++) {
        if (b->async_ops[i]) {
            if (b->kmp.execute_dispose) b->kmp.execute_dispose(b->kmp.user_data, b->async_ops[i]);
            b->async_ops[i] = NULL;
        }
    }
    if (b->kmp.dispose) b->kmp.dispose(b->kmp.user_data);
    free(b);
}

/* ---------- Custom Host Imports Bridge ---------- */

typedef struct {
    nanowasm_kmp_host_imports_t kmp;
} ApiCustomBridge;

struct nanowasm_kmp_caller {
    NwVM *vm;
};

static int api_custom_invoke(
    void *ud, size_t fn_idx, NwVM *vm,
    const uint64_t *arg_bits, const int32_t *arg_kinds, size_t arg_count,
    uint64_t *res_bits, const int32_t *res_kinds, size_t res_count,
    char **error_out
) {
    ApiCustomBridge *b = (ApiCustomBridge *)ud;
    if (!b || !b->kmp.invoke) { set_err(error_out, "custom host import handler unavailable"); return 0; }
    nanowasm_kmp_value_t args_stack[16];
    nanowasm_kmp_value_t res_stack[4];
    nanowasm_kmp_value_t *args = arg_count <= 16 ? args_stack : (nanowasm_kmp_value_t *)calloc(arg_count, sizeof(*args));
    nanowasm_kmp_value_t *res = res_count <= 4 ? res_stack : (nanowasm_kmp_value_t *)calloc(res_count, sizeof(*res));
    if ((arg_count > 16 && !args) || (res_count > 4 && !res)) {
        if (arg_count > 16) free(args);
        if (res_count > 4) free(res);
        set_err(error_out, "out of memory");
        return 0;
    }
    for (size_t i = 0; i < arg_count; i++) {
        args[i].kind = arg_kinds[i];
        args[i].bits = arg_bits[i];
    }
    for (size_t i = 0; i < res_count; i++) {
        res[i].kind = res_kinds[i];
        res[i].bits = 0;
    }
    nanowasm_kmp_caller_t caller = { vm };
    int ok = b->kmp.invoke(b->kmp.user_data, fn_idx, &caller, args, arg_count, res, res_count, error_out);
    if (ok) {
        for (size_t i = 0; i < res_count; i++) res_bits[i] = res[i].bits;
    }
    if (arg_count > 16) free(args);
    if (res_count > 4) free(res);
    return ok;
}

static void api_custom_dispose(void *ud) {
    ApiCustomBridge *b = (ApiCustomBridge *)ud;
    if (!b) return;
    if (b->kmp.dispose) b->kmp.dispose(b->kmp.user_data);
    free(b);
}

/* ---------- Instance, Functions & Persistent Async Executor ---------- */

struct nanowasm_kmp_func_i32_2_future {
    nanowasm_kmp_instance_t *inst;
    uint32_t                 func_id;
    int32_t                  first;
    int32_t                  second;
    int32_t                  result;
    char                    *error;
    atomic_int               status; /* 0 = pending, 1 = ok, -1 = err */
};

struct nanowasm_kmp_instance {
    NwVM                           *vm;
    NwMutex                        *exec_mu;
    NwMutex                        *async_mu;
    NwCond                         *async_cond;
    NwThread                       *async_thread;
    int                             async_started;
    int                             async_stop;
    nanowasm_kmp_func_i32_2_future_t *pending_future;
    int                             async_busy;
};

struct nanowasm_kmp_func_i32_2 {
    nanowasm_kmp_instance_t *inst;
    uint32_t                 func_id;
};

struct nanowasm_kmp_func {
    nanowasm_kmp_instance_t *inst;
    uint32_t                 func_id;
    int32_t                 *parameter_kinds;
    size_t                   parameter_count;
    int32_t                 *result_kinds;
    size_t                   result_count;
};

static void async_executor_main(void *arg) {
    nanowasm_kmp_instance_t *inst = (nanowasm_kmp_instance_t *)arg;
    nw_mutex_lock(inst->async_mu);
    for (;;) {
        while (!inst->async_stop && !inst->pending_future) {
            nw_cond_wait(inst->async_cond, inst->async_mu);
        }
        if (inst->async_stop && !inst->pending_future) break;
        nanowasm_kmp_func_i32_2_future_t *fut = inst->pending_future;
        inst->pending_future = NULL;
        inst->async_busy = 1;
        nw_mutex_unlock(inst->async_mu);

        nw_mutex_lock(inst->exec_mu);
        int32_t res = 0;
        int ok = nw_vm_call_i32_2(inst->vm, fut->func_id, fut->first, fut->second, &res);
        if (ok) {
            fut->result = res;
        } else {
            fut->error = dup_err(inst->vm->error_msg);
        }
        nw_mutex_unlock(inst->exec_mu);

        nw_mutex_lock(inst->async_mu);
        atomic_store_explicit(&fut->status, ok ? 1 : -1, memory_order_release);
        inst->async_busy = 0;
        nw_cond_broadcast(inst->async_cond);
    }
    nw_mutex_unlock(inst->async_mu);
}

static size_t clamp_i64_to_size(int64_t v) {
    if (v <= 0) return 0;
    if ((uint64_t)v > (uint64_t)SIZE_MAX) return SIZE_MAX;
    return (size_t)v;
}

static NwLimits translate_limits(const nanowasm_kmp_limits_t *l) {
    NwLimits out;
    memset(&out, 0, sizeof(out));
    if (!l) {
        out.max_memory_bytes = 64ULL * 1024 * 1024;
        out.max_gc_bytes = 64ULL * 1024 * 1024;
        return out;
    }
    out.max_memory_bytes = l->max_memory_bytes > 0 ? (uint64_t)l->max_memory_bytes : 64ULL * 1024 * 1024;
    out.max_gc_bytes = l->max_memory_bytes > 0 ? (uint64_t)l->max_memory_bytes : 64ULL * 1024 * 1024;
    if (out.max_gc_bytes < 16ULL * 1024 * 1024) out.max_gc_bytes = 16ULL * 1024 * 1024;
    if (out.max_gc_bytes > 128ULL * 1024 * 1024) out.max_gc_bytes = 128ULL * 1024 * 1024;
    out.fuel = l->fuel;
    out.max_execution_millis = l->max_execution_millis > 0 ? (uint64_t)l->max_execution_millis : 0;
    out.max_table_elements = l->max_table_elements > 0 ? (uint64_t)l->max_table_elements : 0;
    out.max_host_call_bytes = clamp_i64_to_size(l->max_host_call_bytes);
    out.max_output_bytes = l->max_output_bytes > 0 ? (uint64_t)l->max_output_bytes : 0;
    out.max_http_response_bytes = clamp_i64_to_size(l->max_http_response_bytes);
    out.max_wasi_poll_millis = l->max_wasi_poll_millis > 0 ? (uint64_t)l->max_wasi_poll_millis : 0;
    return out;
}

nanowasm_kmp_instance_t *nanowasm_kmp_load_with_runtime_and_imports(
    const uint8_t *wasm,
    size_t wasm_len,
    const nanowasm_kmp_linked_module_t *runtime_modules,
    size_t runtime_module_count,
    const nanowasm_kmp_host_function_t *host_functions,
    size_t host_function_count,
    const nanowasm_kmp_host_imports_t *host_imports,
    const nanowasm_kmp_limits_t *limits,
    const nanowasm_kmp_http_handler_t *http_handler,
    const nanowasm_kmp_storage_t *storage,
    char **error_out
) {
    if (error_out) *error_out = NULL;
    if (!wasm || wasm_len < 8) {
        if (http_handler && http_handler->dispose) http_handler->dispose(http_handler->user_data);
        if (host_imports && host_imports->dispose) host_imports->dispose(host_imports->user_data);
        set_err(error_out, "invalid wasm module");
        return NULL;
    }

    ApiHttpBridge *http_bridge = NULL;
    NwHttpHandler nw_http;
    memset(&nw_http, 0, sizeof(nw_http));
    if (http_handler) {
        http_bridge = (ApiHttpBridge *)calloc(1, sizeof(*http_bridge));
        if (!http_bridge) {
            if (http_handler->dispose) http_handler->dispose(http_handler->user_data);
            if (host_imports && host_imports->dispose) host_imports->dispose(host_imports->user_data);
            set_err(error_out, "out of memory");
            return NULL;
        }
        http_bridge->kmp = *http_handler;
        nw_http.user_data = http_bridge;
        nw_http.execute = api_http_execute;
        nw_http.start_async = api_http_start_async;
        nw_http.poll_async = api_http_poll_async;
        nw_http.cancel_async = api_http_cancel_async;
        nw_http.free_buffer = api_http_free_buffer;
        nw_http.dispose = api_http_dispose;
    }

    ApiCustomBridge *custom_bridge = NULL;
    NwCustomHostImports nw_custom;
    NwCustomHostFunc *nw_cfuncs = NULL;
    memset(&nw_custom, 0, sizeof(nw_custom));
    if (host_imports && host_function_count > 0 && host_functions) {
        custom_bridge = (ApiCustomBridge *)calloc(1, sizeof(*custom_bridge));
        nw_cfuncs = (NwCustomHostFunc *)calloc(host_function_count, sizeof(*nw_cfuncs));
        if (!custom_bridge || !nw_cfuncs) {
            free(custom_bridge); free(nw_cfuncs);
            if (http_bridge) api_http_dispose(http_bridge);
            if (host_imports->dispose) host_imports->dispose(host_imports->user_data);
            set_err(error_out, "out of memory");
            return NULL;
        }
        custom_bridge->kmp = *host_imports;
        for (size_t i = 0; i < host_function_count; i++) {
            nw_cfuncs[i].module = host_functions[i].module;
            nw_cfuncs[i].name = host_functions[i].name;
            nw_cfuncs[i].param_kinds = host_functions[i].parameter_kinds;
            nw_cfuncs[i].param_count = host_functions[i].parameter_count;
            nw_cfuncs[i].result_kinds = host_functions[i].result_kinds;
            nw_cfuncs[i].result_count = host_functions[i].result_count;
            nw_cfuncs[i].function_index = host_functions[i].function_index;
        }
        nw_custom.user_data = custom_bridge;
        nw_custom.invoke = api_custom_invoke;
        nw_custom.dispose = api_custom_dispose;
        nw_custom.functions = nw_cfuncs;
        nw_custom.function_count = host_function_count;
    } else if (host_imports && host_imports->dispose) {
        host_imports->dispose(host_imports->user_data);
    }

    NwStorageConfig nw_storage;
    memset(&nw_storage, 0, sizeof(nw_storage));
    const NwStorageConfig *storage_ptr = NULL;
    if (storage && storage->backing_path && storage->guest_path) {
        nw_storage.backing_path = storage->backing_path;
        nw_storage.guest_path = storage->guest_path;
        nw_storage.read_only = storage->read_only ? 1 : 0;
        nw_storage.max_bytes = storage->max_bytes;
        nw_storage.max_entries = (int32_t)storage->max_entries;
        nw_storage.max_file_bytes = storage->max_file_bytes;
        storage_ptr = &nw_storage;
    }

    NwLimits nw_lim = translate_limits(limits);
    NwVM *vm = nw_vm_create(
        &nw_lim,
        http_bridge ? &nw_http : NULL,
        storage_ptr,
        custom_bridge ? &nw_custom : NULL
    );
    free(nw_cfuncs);
    if (!vm) {
        set_err(error_out, "failed to create NanoWasm VM");
        return NULL;
    }
    if (http_bridge) http_bridge->vm = vm;

    NwLinkedModule *lmods = NULL;
    if (runtime_module_count > 0 && runtime_modules) {
        lmods = (NwLinkedModule *)calloc(runtime_module_count, sizeof(*lmods));
        if (!lmods) { nw_vm_destroy(vm); set_err(error_out, "out of memory"); return NULL; }
        for (size_t i = 0; i < runtime_module_count; i++) {
            lmods[i].name = runtime_modules[i].name;
            lmods[i].wasm = runtime_modules[i].wasm;
            lmods[i].wasm_len = runtime_modules[i].wasm_len;
        }
    }

    int loaded = nw_vm_load_modules(vm, lmods, runtime_module_count, wasm, wasm_len);
    free(lmods);
    if (!loaded) {
        set_err(error_out, vm->error_msg);
        nw_vm_destroy(vm);
        return NULL;
    }

    if (vm->ext_start_fn >= 0) {
        if (!nw_vm_call_void(vm, (uint32_t)vm->ext_start_fn)) {
            set_err(error_out, vm->error_msg);
            nw_vm_destroy(vm);
            return NULL;
        }
    }

    nanowasm_kmp_instance_t *inst = (nanowasm_kmp_instance_t *)calloc(1, sizeof(*inst));
    if (!inst) { nw_vm_destroy(vm); set_err(error_out, "out of memory"); return NULL; }
    inst->vm = vm;
    inst->exec_mu = nw_mutex_create();
    inst->async_mu = nw_mutex_create();
    inst->async_cond = nw_cond_create();
    if (!inst->exec_mu || !inst->async_mu || !inst->async_cond) {
        nanowasm_kmp_close(inst);
        set_err(error_out, "out of memory creating locks");
        return NULL;
    }
    return inst;
}

nanowasm_kmp_instance_t *nanowasm_kmp_instantiate_with_runtime_and_imports(
    nanowasm_kmp_module_t *module,
    const nanowasm_kmp_linked_module_t *runtime_modules,
    size_t runtime_module_count,
    const nanowasm_kmp_host_function_t *host_functions,
    size_t host_function_count,
    const nanowasm_kmp_host_imports_t *host_imports,
    const nanowasm_kmp_limits_t *limits,
    const nanowasm_kmp_http_handler_t *http_handler,
    const nanowasm_kmp_storage_t *storage,
    char **error_out
) {
    if (!module) {
        if (http_handler && http_handler->dispose) http_handler->dispose(http_handler->user_data);
        if (host_imports && host_imports->dispose) host_imports->dispose(host_imports->user_data);
        set_err(error_out, "module is null");
        return NULL;
    }
    return nanowasm_kmp_load_with_runtime_and_imports(
        module->wasm, module->wasm_len,
        runtime_modules, runtime_module_count,
        host_functions, host_function_count, host_imports,
        limits, http_handler, storage, error_out
    );
}

nanowasm_kmp_instance_t *nanowasm_kmp_instantiate(nanowasm_kmp_module_t *m, const nanowasm_kmp_limits_t *l, char **e) {
    return nanowasm_kmp_instantiate_with_runtime_and_imports(m, NULL, 0, NULL, 0, NULL, l, NULL, NULL, e);
}
nanowasm_kmp_instance_t *nanowasm_kmp_instantiate_with_capabilities(nanowasm_kmp_module_t *m, const nanowasm_kmp_limits_t *l, const nanowasm_kmp_http_handler_t *h, const nanowasm_kmp_storage_t *s, char **e) {
    return nanowasm_kmp_instantiate_with_runtime_and_imports(m, NULL, 0, NULL, 0, NULL, l, h, s, e);
}
nanowasm_kmp_instance_t *nanowasm_kmp_instantiate_with_runtime(nanowasm_kmp_module_t *m, const nanowasm_kmp_linked_module_t *r, size_t rc, const nanowasm_kmp_limits_t *l, const nanowasm_kmp_http_handler_t *h, const nanowasm_kmp_storage_t *s, char **e) {
    return nanowasm_kmp_instantiate_with_runtime_and_imports(m, r, rc, NULL, 0, NULL, l, h, s, e);
}
nanowasm_kmp_instance_t *nanowasm_kmp_load(const uint8_t *w, size_t wl, const nanowasm_kmp_limits_t *l, char **e) {
    return nanowasm_kmp_load_with_runtime_and_imports(w, wl, NULL, 0, NULL, 0, NULL, l, NULL, NULL, e);
}
nanowasm_kmp_instance_t *nanowasm_kmp_load_with_capabilities(const uint8_t *w, size_t wl, const nanowasm_kmp_limits_t *l, const nanowasm_kmp_http_handler_t *h, const nanowasm_kmp_storage_t *s, char **e) {
    return nanowasm_kmp_load_with_runtime_and_imports(w, wl, NULL, 0, NULL, 0, NULL, l, h, s, e);
}
nanowasm_kmp_instance_t *nanowasm_kmp_load_with_runtime(const uint8_t *w, size_t wl, const nanowasm_kmp_linked_module_t *r, size_t rc, const nanowasm_kmp_limits_t *l, const nanowasm_kmp_http_handler_t *h, const nanowasm_kmp_storage_t *s, char **e) {
    return nanowasm_kmp_load_with_runtime_and_imports(w, wl, r, rc, NULL, 0, NULL, l, h, s, e);
}

/* ---------- Calls & Exports ---------- */

nanowasm_kmp_func_i32_2_t *nanowasm_kmp_resolve_i32_2(
    nanowasm_kmp_instance_t *instance,
    const char *export_name,
    char **error_out
) {
    if (error_out) *error_out = NULL;
    if (!instance || !instance->vm || !export_name) {
        set_err(error_out, "invalid instance or export name");
        return NULL;
    }
    int32_t fid = nw_vm_find_export_func(instance->vm, export_name);
    if (fid < 0) {
        char buf[256];
        snprintf(buf, sizeof(buf), "export not found: %s", export_name);
        set_err(error_out, buf);
        return NULL;
    }
    const NwCanonType *ft = &instance->vm->types[instance->vm->funcs[fid].type_id];
    const uint8_t *pk = &instance->vm->sig_bytes[ft->data_off];
    if (ft->count != 2 || pk[0] != NW_VAL_I32 || pk[1] != NW_VAL_I32 || (uint8_t)ft->size_bytes != NW_VAL_I32) {
        char buf[256];
        snprintf(buf, sizeof(buf), "export '%s' does not have signature (i32, i32) -> i32", export_name);
        set_err(error_out, buf);
        return NULL;
    }
    nanowasm_kmp_func_i32_2_t *fn = (nanowasm_kmp_func_i32_2_t *)calloc(1, sizeof(*fn));
    if (!fn) { set_err(error_out, "out of memory"); return NULL; }
    fn->inst = instance;
    fn->func_id = (uint32_t)fid;
    return fn;
}

int nanowasm_kmp_func_i32_2_call(
    nanowasm_kmp_func_i32_2_t *function,
    int32_t first,
    int32_t second,
    int32_t *result_out,
    char **error_out
) {
    if (error_out) *error_out = NULL;
    if (!function || !function->inst || !function->inst->vm) {
        set_err(error_out, "function or instance is closed");
        return 0;
    }
    nw_mutex_lock(function->inst->exec_mu);
    int ok = nw_vm_call_i32_2(function->inst->vm, function->func_id, first, second, result_out);
    if (!ok) set_err(error_out, function->inst->vm->error_msg);
    nw_mutex_unlock(function->inst->exec_mu);
    return ok;
}

int nanowasm_kmp_func_i32_2_call_managed(
    nanowasm_kmp_func_i32_2_t *function,
    int32_t first,
    int32_t second,
    int32_t *result_out,
    char **error_out
) {
    return nanowasm_kmp_func_i32_2_call(function, first, second, result_out, error_out);
}

int nanowasm_kmp_call_i32_2(
    nanowasm_kmp_instance_t *instance,
    const char *export_name,
    int32_t first,
    int32_t second,
    int32_t *result_out,
    char **error_out
) {
    nanowasm_kmp_func_i32_2_t *fn = nanowasm_kmp_resolve_i32_2(instance, export_name, error_out);
    if (!fn) return 0;
    int ok = nanowasm_kmp_func_i32_2_call(fn, first, second, result_out, error_out);
    nanowasm_kmp_func_i32_2_close(fn);
    return ok;
}

nanowasm_kmp_func_i32_2_future_t *nanowasm_kmp_func_i32_2_call_async_start(
    nanowasm_kmp_func_i32_2_t *function,
    int32_t first,
    int32_t second,
    char **error_out
) {
    if (error_out) *error_out = NULL;
    if (!function || !function->inst || !function->inst->vm) {
        set_err(error_out, "function or instance is closed");
        return NULL;
    }
    nanowasm_kmp_instance_t *inst = function->inst;
    nanowasm_kmp_func_i32_2_future_t *fut = (nanowasm_kmp_func_i32_2_future_t *)calloc(1, sizeof(*fut));
    if (!fut) { set_err(error_out, "out of memory"); return NULL; }
    fut->inst = inst;
    fut->func_id = function->func_id;
    fut->first = first;
    fut->second = second;
    atomic_init(&fut->status, 0);

    nw_mutex_lock(inst->async_mu);
    if (!inst->async_started) {
        inst->async_thread = nw_thread_create(async_executor_main, inst);
        if (!inst->async_thread) {
            nw_mutex_unlock(inst->async_mu);
            free(fut);
            set_err(error_out, "failed to start async execution thread");
            return NULL;
        }
        inst->async_started = 1;
    }
    while (inst->pending_future || inst->async_busy) {
        nw_cond_wait(inst->async_cond, inst->async_mu);
    }
    inst->pending_future = fut;
    nw_cond_broadcast(inst->async_cond);
    nw_mutex_unlock(inst->async_mu);
    return fut;
}

int nanowasm_kmp_func_i32_2_call_async_poll(
    nanowasm_kmp_func_i32_2_future_t *future,
    int32_t *result_out,
    char **error_out
) {
    if (error_out) *error_out = NULL;
    if (!future) { set_err(error_out, "future is null"); return -1; }
    int st = atomic_load_explicit(&future->status, memory_order_acquire);
    if (st == 0) return 0;
    if (st > 0) {
        if (result_out) *result_out = future->result;
        return 1;
    }
    if (error_out) {
        *error_out = future->error;
        future->error = NULL;
    }
    return -1;
}

int nanowasm_kmp_func_i32_2_call_async_wait(
    nanowasm_kmp_func_i32_2_future_t *future,
    int32_t timeout_ms,
    int32_t *result_out,
    char **error_out
) {
    if (error_out) *error_out = NULL;
    if (!future) { set_err(error_out, "future is null"); return -1; }
    int st = atomic_load_explicit(&future->status, memory_order_acquire);
    if (st == 0 && timeout_ms > 0 && future->inst) {
        nanowasm_kmp_instance_t *inst = future->inst;
        nw_mutex_lock(inst->async_mu);
        st = atomic_load_explicit(&future->status, memory_order_acquire);
        if (st == 0) {
            nw_cond_timedwait_ms(inst->async_cond, inst->async_mu, (uint32_t)timeout_ms);
            st = atomic_load_explicit(&future->status, memory_order_acquire);
        }
        nw_mutex_unlock(inst->async_mu);
    }
    if (st == 0) return 0;
    if (st > 0) {
        if (result_out) *result_out = future->result;
        return 1;
    }
    if (error_out) {
        *error_out = future->error;
        future->error = NULL;
    }
    return -1;
}

void nanowasm_kmp_func_i32_2_call_async_close(nanowasm_kmp_func_i32_2_future_t *future) {
    if (!future) return;
    nanowasm_kmp_instance_t *inst = future->inst;
    if (inst && atomic_load_explicit(&future->status, memory_order_acquire) == 0) {
        nw_vm_request_cancel(inst->vm);
        nw_mutex_lock(inst->async_mu);
        while (atomic_load_explicit(&future->status, memory_order_acquire) == 0) {
            nw_cond_wait(inst->async_cond, inst->async_mu);
        }
        if (!inst->async_stop && inst->vm) {
            nw_vm_clear_cancel(inst->vm);
        }
        nw_mutex_unlock(inst->async_mu);
    }
    free(future->error);
    free(future);
}

void nanowasm_kmp_func_i32_2_close(nanowasm_kmp_func_i32_2_t *function) {
    free(function);
}

nanowasm_kmp_func_t *nanowasm_kmp_resolve_func(
    nanowasm_kmp_instance_t *instance,
    const char *export_name,
    const int32_t *parameter_kinds,
    size_t parameter_count,
    const int32_t *result_kinds,
    size_t result_count,
    char **error_out
) {
    if (error_out) *error_out = NULL;
    if (!instance || !instance->vm || !export_name) {
        set_err(error_out, "invalid instance or export name");
        return NULL;
    }
    int32_t fid = nw_vm_find_export_func(instance->vm, export_name);
    if (fid < 0) {
        char buf[256];
        snprintf(buf, sizeof(buf), "export not found: %s", export_name);
        set_err(error_out, buf);
        return NULL;
    }
    const NwCanonType *ft = &instance->vm->types[instance->vm->funcs[fid].type_id];
    const uint8_t *pk = &instance->vm->sig_bytes[ft->data_off];
    if (ft->count != parameter_count) {
        set_err(error_out, "function parameter count mismatch");
        return NULL;
    }
    for (size_t i = 0; i < parameter_count; i++) {
        if ((int32_t)pk[i] != parameter_kinds[i]) {
            set_err(error_out, "function parameter type mismatch");
            return NULL;
        }
    }
    if (result_count == 0) {
        if ((uint8_t)ft->size_bytes != NW_VAL_VOID) { set_err(error_out, "function result count mismatch"); return NULL; }
    } else if (result_count == 1) {
        if ((int32_t)(uint8_t)ft->size_bytes != result_kinds[0]) { set_err(error_out, "function result type mismatch"); return NULL; }
    } else {
        set_err(error_out, "multi-value results are not supported");
        return NULL;
    }

    nanowasm_kmp_func_t *fn = (nanowasm_kmp_func_t *)calloc(1, sizeof(*fn));
    if (!fn) { set_err(error_out, "out of memory"); return NULL; }
    fn->inst = instance;
    fn->func_id = (uint32_t)fid;
    fn->parameter_count = parameter_count;
    fn->result_count = result_count;
    if (parameter_count > 0) {
        fn->parameter_kinds = (int32_t *)malloc(parameter_count * sizeof(int32_t));
        if (!fn->parameter_kinds) { free(fn); set_err(error_out, "out of memory"); return NULL; }
        memcpy(fn->parameter_kinds, parameter_kinds, parameter_count * sizeof(int32_t));
    }
    if (result_count > 0) {
        fn->result_kinds = (int32_t *)malloc(result_count * sizeof(int32_t));
        if (!fn->result_kinds) { free(fn->parameter_kinds); free(fn); set_err(error_out, "out of memory"); return NULL; }
        memcpy(fn->result_kinds, result_kinds, result_count * sizeof(int32_t));
    }
    return fn;
}

int nanowasm_kmp_func_call(
    nanowasm_kmp_func_t *function,
    const nanowasm_kmp_value_t *arguments,
    size_t argument_count,
    nanowasm_kmp_value_t *results,
    size_t result_count,
    char **error_out
) {
    if (error_out) *error_out = NULL;
    if (!function || !function->inst || !function->inst->vm) {
        set_err(error_out, "function or instance is closed");
        return 0;
    }
    if (argument_count != function->parameter_count || result_count != function->result_count) {
        set_err(error_out, "function argument or result count mismatch");
        return 0;
    }
    uint64_t stack_args[16];
    uint64_t *raw_args = argument_count <= 16 ? stack_args : (uint64_t *)malloc(argument_count * sizeof(uint64_t));
    if (argument_count > 16 && !raw_args) { set_err(error_out, "out of memory"); return 0; }
    for (size_t i = 0; i < argument_count; i++) raw_args[i] = arguments[i].bits;

    nw_mutex_lock(function->inst->exec_mu);
    uint64_t res_bits = 0;
    int ok = nw_vm_call_generic(function->inst->vm, function->func_id, raw_args, argument_count,
                                result_count > 0 ? &res_bits : NULL);
    if (!ok) set_err(error_out, function->inst->vm->error_msg);
    nw_mutex_unlock(function->inst->exec_mu);

    if (argument_count > 16) free(raw_args);
    if (ok && result_count > 0 && results) {
        results[0].kind = function->result_kinds[0];
        results[0].bits = res_bits;
    }
    return ok;
}

size_t nanowasm_kmp_func_parameter_count(const nanowasm_kmp_func_t *f) { return f ? f->parameter_count : 0; }
size_t nanowasm_kmp_func_result_count(const nanowasm_kmp_func_t *f) { return f ? f->result_count : 0; }
int32_t nanowasm_kmp_func_parameter_kind(const nanowasm_kmp_func_t *f, size_t i) {
    return (f && i < f->parameter_count) ? f->parameter_kinds[i] : 0;
}

void nanowasm_kmp_func_close(nanowasm_kmp_func_t *function) {
    if (!function) return;
    free(function->parameter_kinds);
    free(function->result_kinds);
    free(function);
}

/* ---------- Memory Access ---------- */

static int check_mem_export(NwVM *vm, const char *export_name, char **error_out) {
    if (!vm || !vm->has_memory) { set_err(error_out, "instance has no linear memory"); return 0; }
    if (!export_name || !nw_vm_find_export_mem(vm, export_name)) {
        char buf[256];
        snprintf(buf, sizeof(buf), "memory export not found: %s", export_name ? export_name : "");
        set_err(error_out, buf);
        return 0;
    }
    return 1;
}

int nanowasm_kmp_memory_size(nanowasm_kmp_instance_t *inst, const char *name, size_t *size_out, char **err) {
    if (err) *err = NULL;
    if (!inst || !inst->vm || !size_out) { set_err(err, "invalid arguments"); return 0; }
    nw_mutex_lock(inst->exec_mu);
    int ok = check_mem_export(inst->vm, name, err);
    if (ok) *size_out = (size_t)inst->vm->mem_size;
    nw_mutex_unlock(inst->exec_mu);
    return ok;
}

int nanowasm_kmp_memory_read(nanowasm_kmp_instance_t *inst, const char *name, size_t off, uint8_t *dst, size_t len, char **err) {
    if (err) *err = NULL;
    if (!inst || !inst->vm) { set_err(err, "invalid instance"); return 0; }
    nw_mutex_lock(inst->exec_mu);
    int ok = check_mem_export(inst->vm, name, err);
    if (ok) {
        if (off > inst->vm->mem_size || len > inst->vm->mem_size - off) {
            set_err(err, "memory read out of bounds");
            ok = 0;
        } else if (len > 0) {
            memcpy(dst, inst->vm->mem_base + off, len);
        }
    }
    nw_mutex_unlock(inst->exec_mu);
    return ok;
}

int nanowasm_kmp_memory_write(nanowasm_kmp_instance_t *inst, const char *name, size_t off, const uint8_t *src, size_t len, char **err) {
    if (err) *err = NULL;
    if (!inst || !inst->vm) { set_err(err, "invalid instance"); return 0; }
    nw_mutex_lock(inst->exec_mu);
    int ok = check_mem_export(inst->vm, name, err);
    if (ok) {
        if (off > inst->vm->mem_size || len > inst->vm->mem_size - off) {
            set_err(err, "memory write out of bounds");
            ok = 0;
        } else if (len > 0) {
            memcpy(inst->vm->mem_base + off, src, len);
        }
    }
    nw_mutex_unlock(inst->exec_mu);
    return ok;
}

int nanowasm_kmp_caller_memory_size(nanowasm_kmp_caller_t *caller, const char *name, size_t *size_out, char **err) {
    if (err) *err = NULL;
    if (!caller || !caller->vm || !size_out) { set_err(err, "invalid caller"); return 0; }
    if (!check_mem_export(caller->vm, name, err)) return 0;
    *size_out = (size_t)caller->vm->mem_size;
    return 1;
}

int nanowasm_kmp_caller_memory_read(nanowasm_kmp_caller_t *caller, const char *name, size_t off, uint8_t *dst, size_t len, char **err) {
    if (err) *err = NULL;
    if (!caller || !caller->vm) { set_err(err, "invalid caller"); return 0; }
    if (!check_mem_export(caller->vm, name, err)) return 0;
    if (off > caller->vm->mem_size || len > caller->vm->mem_size - off) {
        set_err(err, "caller memory read out of bounds");
        return 0;
    }
    if (len > 0) memcpy(dst, caller->vm->mem_base + off, len);
    return 1;
}

int nanowasm_kmp_caller_memory_write(nanowasm_kmp_caller_t *caller, const char *name, size_t off, const uint8_t *src, size_t len, char **err) {
    if (err) *err = NULL;
    if (!caller || !caller->vm) { set_err(err, "invalid caller"); return 0; }
    if (!check_mem_export(caller->vm, name, err)) return 0;
    if (off > caller->vm->mem_size || len > caller->vm->mem_size - off) {
        set_err(err, "caller memory write out of bounds");
        return 0;
    }
    if (len > 0) memcpy(caller->vm->mem_base + off, src, len);
    return 1;
}

/* ---------- Lifecycle & Preemption ---------- */

void nanowasm_kmp_instance_set_deadline_paused(nanowasm_kmp_instance_t *inst, int paused) {
    if (inst && inst->vm) nw_vm_set_deadline_paused(inst->vm, paused);
}

void nanowasm_kmp_instance_interrupt(nanowasm_kmp_instance_t *inst) {
    if (inst && inst->vm) nw_vm_request_cancel(inst->vm);
}

void nanowasm_kmp_instance_clear_interrupt(nanowasm_kmp_instance_t *inst) {
    if (inst && inst->vm) nw_vm_clear_cancel(inst->vm);
}

void nanowasm_kmp_instance_gc(nanowasm_kmp_instance_t *inst) {
    if (!inst || !inst->vm) return;
    nw_mutex_lock(inst->exec_mu);
    nw_vm_trim_idle(inst->vm, 0);
    nw_mutex_unlock(inst->exec_mu);
}

void nanowasm_kmp_close(nanowasm_kmp_instance_t *inst) {
    if (!inst) return;
    if (inst->vm) nw_vm_request_cancel(inst->vm);
    if (inst->async_mu && inst->async_started) {
        nw_mutex_lock(inst->async_mu);
        inst->async_stop = 1;
        nw_cond_broadcast(inst->async_cond);
        nw_mutex_unlock(inst->async_mu);
        nw_thread_join(inst->async_thread);
        inst->async_thread = NULL;
    }
    nw_vm_destroy(inst->vm);
    nw_cond_destroy(inst->async_cond);
    nw_mutex_destroy(inst->async_mu);
    nw_mutex_destroy(inst->exec_mu);
    free(inst);
}
