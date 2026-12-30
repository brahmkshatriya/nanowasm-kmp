#ifndef NANOWASM_KMP_H
#define NANOWASM_KMP_H

#include <stdbool.h>
#include <stddef.h>
#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

typedef struct nanowasm_kmp_instance nanowasm_kmp_instance_t;
typedef struct nanowasm_kmp_module nanowasm_kmp_module_t;
typedef struct nanowasm_kmp_func_i32_2 nanowasm_kmp_func_i32_2_t;
typedef struct nanowasm_kmp_func_i32_2_future nanowasm_kmp_func_i32_2_future_t;
typedef struct nanowasm_kmp_func nanowasm_kmp_func_t;
typedef struct nanowasm_kmp_caller nanowasm_kmp_caller_t;

enum {
    NANOWASM_KMP_I32 = 0,
    NANOWASM_KMP_I64 = 1,
    NANOWASM_KMP_F32 = 2,
    NANOWASM_KMP_F64 = 3,
};

typedef struct nanowasm_kmp_value {
    int32_t  kind;
    uint64_t bits;
} nanowasm_kmp_value_t;

typedef struct nanowasm_kmp_host_function {
    const char    *module;
    const char    *name;
    const int32_t *parameter_kinds;
    size_t         parameter_count;
    const int32_t *result_kinds;
    size_t         result_count;
    size_t         function_index;
} nanowasm_kmp_host_function_t;

typedef int (*nanowasm_kmp_host_invoke_fn)(
    void *user_data,
    size_t function_index,
    nanowasm_kmp_caller_t *caller,
    const nanowasm_kmp_value_t *arguments,
    size_t argument_count,
    nanowasm_kmp_value_t *results,
    size_t result_count,
    char **error_out
);

typedef void (*nanowasm_kmp_host_dispose_fn)(void *user_data);

typedef struct nanowasm_kmp_host_imports {
    void                         *user_data;
    nanowasm_kmp_host_invoke_fn   invoke;
    nanowasm_kmp_host_dispose_fn  dispose;
} nanowasm_kmp_host_imports_t;

typedef struct nanowasm_kmp_limits {
    int64_t  max_memory_bytes;
    uint64_t fuel;
    int64_t  max_execution_millis;
    int64_t  max_table_elements;
    int64_t  max_host_call_bytes;
    int64_t  max_output_bytes;
    int64_t  max_http_response_bytes;
    int64_t  max_wasi_poll_millis;
} nanowasm_kmp_limits_t;

typedef struct nanowasm_kmp_storage {
    const char *backing_path;
    const char *guest_path;
    bool        read_only;
    int64_t     max_bytes;
    int64_t     max_entries;
    int64_t     max_file_bytes;
} nanowasm_kmp_storage_t;

typedef struct nanowasm_kmp_linked_module {
    const char    *name;
    const uint8_t *wasm;
    size_t         wasm_len;
} nanowasm_kmp_linked_module_t;

typedef void *(*nanowasm_kmp_http_execute_start_fn)(
    void *user_data,
    const uint8_t *request_metadata,
    size_t request_metadata_len,
    const uint8_t *request_body,
    size_t request_body_len
);

/* Returns 0 while pending, 1 on success, and -1 on failure. */
typedef int (*nanowasm_kmp_http_execute_poll_fn)(
    void *user_data,
    void *operation,
    uint8_t **response_metadata_out,
    size_t *response_metadata_len_out,
    uint8_t **response_body_out,
    size_t *response_body_len_out
);

typedef void (*nanowasm_kmp_http_execute_dispose_fn)(void *user_data, void *operation);
typedef void (*nanowasm_kmp_http_free_buffer_fn)(void *user_data, uint8_t *buffer, size_t buffer_len);
typedef void (*nanowasm_kmp_http_dispose_fn)(void *user_data);

typedef struct nanowasm_kmp_http_handler {
    void                                *user_data;
    nanowasm_kmp_http_execute_start_fn   execute_start;
    nanowasm_kmp_http_execute_poll_fn    execute_poll;
    nanowasm_kmp_http_execute_dispose_fn execute_dispose;
    nanowasm_kmp_http_free_buffer_fn     free_buffer;
    nanowasm_kmp_http_dispose_fn         dispose;
} nanowasm_kmp_http_handler_t;

void nanowasm_kmp_set_default_cache_dir(const char *directory);

nanowasm_kmp_module_t *nanowasm_kmp_compile(
    const uint8_t *wasm,
    size_t wasm_len,
    char **error_out
);

nanowasm_kmp_instance_t *nanowasm_kmp_instantiate(
    nanowasm_kmp_module_t *module,
    const nanowasm_kmp_limits_t *limits,
    char **error_out
);

nanowasm_kmp_instance_t *nanowasm_kmp_instantiate_with_capabilities(
    nanowasm_kmp_module_t *module,
    const nanowasm_kmp_limits_t *limits,
    const nanowasm_kmp_http_handler_t *http_handler,
    const nanowasm_kmp_storage_t *storage,
    char **error_out
);

nanowasm_kmp_instance_t *nanowasm_kmp_instantiate_with_runtime(
    nanowasm_kmp_module_t *module,
    const nanowasm_kmp_linked_module_t *runtime_modules,
    size_t runtime_module_count,
    const nanowasm_kmp_limits_t *limits,
    const nanowasm_kmp_http_handler_t *http_handler,
    const nanowasm_kmp_storage_t *storage,
    char **error_out
);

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
);

nanowasm_kmp_instance_t *nanowasm_kmp_load(
    const uint8_t *wasm,
    size_t wasm_len,
    const nanowasm_kmp_limits_t *limits,
    char **error_out
);

nanowasm_kmp_instance_t *nanowasm_kmp_load_with_capabilities(
    const uint8_t *wasm,
    size_t wasm_len,
    const nanowasm_kmp_limits_t *limits,
    const nanowasm_kmp_http_handler_t *http_handler,
    const nanowasm_kmp_storage_t *storage,
    char **error_out
);

nanowasm_kmp_instance_t *nanowasm_kmp_load_with_runtime(
    const uint8_t *wasm,
    size_t wasm_len,
    const nanowasm_kmp_linked_module_t *runtime_modules,
    size_t runtime_module_count,
    const nanowasm_kmp_limits_t *limits,
    const nanowasm_kmp_http_handler_t *http_handler,
    const nanowasm_kmp_storage_t *storage,
    char **error_out
);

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
);

int nanowasm_kmp_call_i32_2(
    nanowasm_kmp_instance_t *instance,
    const char *export_name,
    int32_t first,
    int32_t second,
    int32_t *result_out,
    char **error_out
);

nanowasm_kmp_func_i32_2_t *nanowasm_kmp_resolve_i32_2(
    nanowasm_kmp_instance_t *instance,
    const char *export_name,
    char **error_out
);

int nanowasm_kmp_func_i32_2_call(
    nanowasm_kmp_func_i32_2_t *function,
    int32_t first,
    int32_t second,
    int32_t *result_out,
    char **error_out
);

int nanowasm_kmp_func_i32_2_call_managed(
    nanowasm_kmp_func_i32_2_t *function,
    int32_t first,
    int32_t second,
    int32_t *result_out,
    char **error_out
);

nanowasm_kmp_func_i32_2_future_t *nanowasm_kmp_func_i32_2_call_async_start(
    nanowasm_kmp_func_i32_2_t *function,
    int32_t first,
    int32_t second,
    char **error_out
);

/* Returns 0 while pending, 1 on success, and -1 on failure. */
int nanowasm_kmp_func_i32_2_call_async_poll(
    nanowasm_kmp_func_i32_2_future_t *future,
    int32_t *result_out,
    char **error_out
);

/* Blocks up to timeout_ms waiting for completion, waking immediately when done.
 * Returns 0 while pending, 1 on success, and -1 on failure. */
int nanowasm_kmp_func_i32_2_call_async_wait(
    nanowasm_kmp_func_i32_2_future_t *future,
    int32_t timeout_ms,
    int32_t *result_out,
    char **error_out
);

void nanowasm_kmp_func_i32_2_call_async_close(nanowasm_kmp_func_i32_2_future_t *future);
void nanowasm_kmp_func_i32_2_close(nanowasm_kmp_func_i32_2_t *function);

nanowasm_kmp_func_t *nanowasm_kmp_resolve_func(
    nanowasm_kmp_instance_t *instance,
    const char *export_name,
    const int32_t *parameter_kinds,
    size_t parameter_count,
    const int32_t *result_kinds,
    size_t result_count,
    char **error_out
);

int nanowasm_kmp_func_call(
    nanowasm_kmp_func_t *function,
    const nanowasm_kmp_value_t *arguments,
    size_t argument_count,
    nanowasm_kmp_value_t *results,
    size_t result_count,
    char **error_out
);

size_t nanowasm_kmp_func_parameter_count(const nanowasm_kmp_func_t *function);
size_t nanowasm_kmp_func_result_count(const nanowasm_kmp_func_t *function);
int32_t nanowasm_kmp_func_parameter_kind(const nanowasm_kmp_func_t *function, size_t index);
void nanowasm_kmp_func_close(nanowasm_kmp_func_t *function);

int nanowasm_kmp_memory_size(
    nanowasm_kmp_instance_t *instance,
    const char *export_name,
    size_t *size_out,
    char **error_out
);

int nanowasm_kmp_memory_read(
    nanowasm_kmp_instance_t *instance,
    const char *export_name,
    size_t offset,
    uint8_t *target,
    size_t length,
    char **error_out
);

int nanowasm_kmp_memory_write(
    nanowasm_kmp_instance_t *instance,
    const char *export_name,
    size_t offset,
    const uint8_t *source,
    size_t length,
    char **error_out
);

int nanowasm_kmp_caller_memory_size(
    nanowasm_kmp_caller_t *caller,
    const char *export_name,
    size_t *size_out,
    char **error_out
);

int nanowasm_kmp_caller_memory_read(
    nanowasm_kmp_caller_t *caller,
    const char *export_name,
    size_t offset,
    uint8_t *target,
    size_t length,
    char **error_out
);

int nanowasm_kmp_caller_memory_write(
    nanowasm_kmp_caller_t *caller,
    const char *export_name,
    size_t offset,
    const uint8_t *source,
    size_t length,
    char **error_out
);

void nanowasm_kmp_instance_set_deadline_paused(nanowasm_kmp_instance_t *instance, int paused);
void nanowasm_kmp_instance_interrupt(nanowasm_kmp_instance_t *instance);
void nanowasm_kmp_instance_clear_interrupt(nanowasm_kmp_instance_t *instance);
void nanowasm_kmp_instance_gc(nanowasm_kmp_instance_t *instance);
void nanowasm_kmp_close(nanowasm_kmp_instance_t *instance);
void nanowasm_kmp_module_close(nanowasm_kmp_module_t *module);
void nanowasm_kmp_string_free(char *string);

#ifdef __cplusplus
}
#endif

#endif /* NANOWASM_KMP_H */
