#if defined(__ANDROID__) || defined(NANOWASM_KMP_JNI)

#include "nanowasm_kmp.h"

#include <jni.h>
#include <limits.h>
#include <stdlib.h>
#include <string.h>

/* ============================================================================
 * NanoWasm JNI Bridge (JVM & Android arm64-v8a / armeabi-v7a / x86 / x86_64 / riscv64)
 *   - Direct non-blocking parallel HTTP bridge (up to 32 concurrent ops!)
 *   - Full custom host imports + caller linear memory + async polling
 * ============================================================================ */

static inline jlong jni_ptr_to_handle(const void *ptr) {
    return (jlong)(uintptr_t)ptr;
}

static inline void *jni_handle_to_ptr(jlong handle) {
    return (void *)(uintptr_t)(uint64_t)handle;
}

static void jni_throw(JNIEnv *env, const char *msg) {
    jclass cls = (*env)->FindClass(env, "java/lang/IllegalStateException");
    if (cls) (*env)->ThrowNew(env, cls, msg ? msg : "unknown NanoWasm error");
}

static int jni_get_env(JavaVM *vm, JNIEnv **env_out, int *attached_out) {
    *attached_out = 0;
    if ((*vm)->GetEnv(vm, (void **)env_out, JNI_VERSION_1_6) == JNI_OK) return 1;
#ifdef __ANDROID__
    if ((*vm)->AttachCurrentThread(vm, env_out, NULL) != JNI_OK) return 0;
#else
    if ((*vm)->AttachCurrentThread(vm, (void **)env_out, NULL) != JNI_OK) return 0;
#endif
    *attached_out = 1;
    return 1;
}

static char *jni_dup_string(JNIEnv *env, jstring s) {
    if (!s) return NULL;
    const char *p = (*env)->GetStringUTFChars(env, s, NULL);
    if (!p) return NULL;
    size_t n = strlen(p) + 1u;
    char *copy = (char *)malloc(n);
    if (copy) memcpy(copy, p, n);
    (*env)->ReleaseStringUTFChars(env, s, p);
    return copy;
}

/* ---------- Non-Blocking Parallel JNI HTTP Handler Bridge ---------- */

typedef struct {
    JavaVM   *vm;
    jobject   bridge;
    jmethodID mid_start;
    jmethodID mid_close;
    jmethodID mid_op_poll_status;
    jmethodID mid_op_take_resp;
    jmethodID mid_op_cancel;
    jmethodID mid_resp_meta;
    jmethodID mid_resp_body;
} JniHttpState;

typedef struct {
    jobject java_op;
} JniHttpOp;

static int ensure_op_methods(JNIEnv *env, JniHttpState *st, jobject op) {
    if (st->mid_op_poll_status && st->mid_op_take_resp && st->mid_op_cancel) return 1;
    jclass cls = (*env)->GetObjectClass(env, op);
    if (!cls) return 0;
    st->mid_op_poll_status = (*env)->GetMethodID(env, cls, "pollStatus", "()I");
    st->mid_op_take_resp = (*env)->GetMethodID(
        env, cls, "takeResponse", "()Ldev/brahmkshatriya/nanowasm/internal/JniHttpResponse;"
    );
    st->mid_op_cancel = (*env)->GetMethodID(env, cls, "cancel", "()V");
    (*env)->DeleteLocalRef(env, cls);
    return st->mid_op_poll_status && st->mid_op_take_resp && st->mid_op_cancel;
}

static int ensure_resp_methods(JNIEnv *env, JniHttpState *st, jobject resp) {
    if (st->mid_resp_meta && st->mid_resp_body) return 1;
    jclass cls = (*env)->GetObjectClass(env, resp);
    if (!cls) return 0;
    st->mid_resp_meta = (*env)->GetMethodID(env, cls, "getMetadata", "()[B");
    st->mid_resp_body = (*env)->GetMethodID(env, cls, "getBody", "()[B");
    (*env)->DeleteLocalRef(env, cls);
    return st->mid_resp_meta && st->mid_resp_body;
}

static void *jni_http_start(
    void *ud,
    const uint8_t *rmeta, size_t rmlen,
    const uint8_t *rbody, size_t rblen
) {
    JniHttpState *st = (JniHttpState *)ud;
    if (!st || !st->bridge || !st->mid_start) return NULL;
    JNIEnv *env = NULL;
    int attached = 0;
    if (!jni_get_env(st->vm, &env, &attached)) return NULL;

    JniHttpOp *out = NULL;
    if ((*env)->PushLocalFrame(env, 16) == JNI_OK) {
        jbyteArray jmeta = (*env)->NewByteArray(env, (jsize)rmlen);
        jbyteArray jbody = (*env)->NewByteArray(env, (jsize)rblen);
        if (jmeta && jbody) {
            if (rmlen > 0) (*env)->SetByteArrayRegion(env, jmeta, 0, (jsize)rmlen, (const jbyte *)rmeta);
            if (rblen > 0) (*env)->SetByteArrayRegion(env, jbody, 0, (jsize)rblen, (const jbyte *)rbody);
            jobject op = (*env)->CallObjectMethod(env, st->bridge, st->mid_start, jmeta, jbody);
            if ((*env)->ExceptionCheck(env)) {
                (*env)->ExceptionClear(env);
            } else if (op && ensure_op_methods(env, st, op)) {
                jobject gop = (*env)->NewGlobalRef(env, op);
                if (gop) {
                    out = (JniHttpOp *)calloc(1, sizeof(*out));
                    if (out) out->java_op = gop;
                    else (*env)->DeleteGlobalRef(env, gop);
                }
            }
        }
        (*env)->PopLocalFrame(env, NULL);
    }
    if (attached) (*st->vm)->DetachCurrentThread(st->vm);
    return out;
}

static int jni_http_poll(
    void *ud, void *op_ptr,
    uint8_t **ometa, size_t *omlen,
    uint8_t **obody, size_t *oblen
) {
    JniHttpState *st = (JniHttpState *)ud;
    JniHttpOp *op = (JniHttpOp *)op_ptr;
    if (!st || !op || !op->java_op) return -1;
    JNIEnv *env = NULL;
    int attached = 0;
    if (!jni_get_env(st->vm, &env, &attached)) return -1;

    int rc = -1;
    if ((*env)->PushLocalFrame(env, 16) == JNI_OK) {
        jint status = (*env)->CallIntMethod(env, op->java_op, st->mid_op_poll_status);
        if ((*env)->ExceptionCheck(env)) {
            (*env)->ExceptionClear(env);
            rc = -1;
        } else if (status == 0) {
            rc = 0;
        } else if (status > 0) {
            jobject resp = (*env)->CallObjectMethod(env, op->java_op, st->mid_op_take_resp);
            if ((*env)->ExceptionCheck(env)) {
                (*env)->ExceptionClear(env);
                rc = -1;
            } else if (resp && ensure_resp_methods(env, st, resp)) {
                jbyteArray jm = (jbyteArray)(*env)->CallObjectMethod(env, resp, st->mid_resp_meta);
                jbyteArray jb = (jbyteArray)(*env)->CallObjectMethod(env, resp, st->mid_resp_body);
                if (!(*env)->ExceptionCheck(env) && jm && jb) {
                    jsize ml = (*env)->GetArrayLength(env, jm);
                    jsize bl = (*env)->GetArrayLength(env, jb);
                    uint8_t *mc = ml > 0 ? (uint8_t *)malloc((size_t)ml) : NULL;
                    uint8_t *bc = bl > 0 ? (uint8_t *)malloc((size_t)bl) : NULL;
                    if (ml > 0 && mc && (bl == 0 || bc)) {
                        (*env)->GetByteArrayRegion(env, jm, 0, ml, (jbyte *)mc);
                        if (bl > 0) (*env)->GetByteArrayRegion(env, jb, 0, bl, (jbyte *)bc);
                        if (!(*env)->ExceptionCheck(env)) {
                            *ometa = mc; *omlen = (size_t)ml;
                            *obody = bc; *oblen = (size_t)bl;
                            mc = NULL; bc = NULL;
                            rc = 1;
                        } else {
                            (*env)->ExceptionClear(env);
                        }
                    }
                    free(mc); free(bc);
                } else if ((*env)->ExceptionCheck(env)) {
                    (*env)->ExceptionClear(env);
                }
            }
        }
        (*env)->PopLocalFrame(env, NULL);
    }
    if (attached) (*st->vm)->DetachCurrentThread(st->vm);
    return rc;
}

static void jni_http_op_dispose(void *ud, void *op_ptr) {
    JniHttpState *st = (JniHttpState *)ud;
    JniHttpOp *op = (JniHttpOp *)op_ptr;
    if (!op) return;
    if (st && op->java_op) {
        JNIEnv *env = NULL;
        int attached = 0;
        if (jni_get_env(st->vm, &env, &attached)) {
            if (st->mid_op_cancel) {
                (*env)->CallVoidMethod(env, op->java_op, st->mid_op_cancel);
                if ((*env)->ExceptionCheck(env)) (*env)->ExceptionClear(env);
            }
            (*env)->DeleteGlobalRef(env, op->java_op);
            if (attached) (*st->vm)->DetachCurrentThread(st->vm);
        }
    }
    free(op);
}

static void jni_http_free_buf(void *ud, uint8_t *buf, size_t len) { (void)ud; (void)len; free(buf); }

static void jni_http_dispose(void *ud) {
    JniHttpState *st = (JniHttpState *)ud;
    if (!st) return;
    JNIEnv *env = NULL;
    int attached = 0;
    if (jni_get_env(st->vm, &env, &attached)) {
        if (st->bridge && st->mid_close) {
            (*env)->CallVoidMethod(env, st->bridge, st->mid_close);
            if ((*env)->ExceptionCheck(env)) (*env)->ExceptionClear(env);
        }
        if (st->bridge) (*env)->DeleteGlobalRef(env, st->bridge);
        if (attached) (*st->vm)->DetachCurrentThread(st->vm);
    }
    free(st);
}

static int jni_http_create(JNIEnv *env, jobject bridge, nanowasm_kmp_http_handler_t *out) {
    memset(out, 0, sizeof(*out));
    if (!bridge) return 1;
    JniHttpState *st = (JniHttpState *)calloc(1, sizeof(*st));
    if (!st) return 0;
    if ((*env)->GetJavaVM(env, &st->vm) != JNI_OK) { free(st); return 0; }
    st->bridge = (*env)->NewGlobalRef(env, bridge);
    jclass cls = (*env)->GetObjectClass(env, bridge);
    if (cls) {
        st->mid_start = (*env)->GetMethodID(
            env, cls, "start", "([B[B)Ldev/brahmkshatriya/nanowasm/internal/JniHttpOperation;"
        );
        st->mid_close = (*env)->GetMethodID(env, cls, "close", "()V");
        (*env)->DeleteLocalRef(env, cls);
    }
    if (!st->bridge || !st->mid_start) {
        if (st->bridge) (*env)->DeleteGlobalRef(env, st->bridge);
        free(st);
        return 0;
    }
    out->user_data = st;
    out->execute_start = jni_http_start;
    out->execute_poll = jni_http_poll;
    out->execute_dispose = jni_http_op_dispose;
    out->free_buffer = jni_http_free_buf;
    out->dispose = jni_http_dispose;
    return 1;
}

/* ---------- Runtime Modules & Host Imports JNI Marshaling ---------- */

typedef struct {
    jsize count;
    nanowasm_kmp_linked_module_t *modules;
    jstring *names;
    const char **name_chars;
    jbyteArray *arrays;
    jbyte **bytes;
} JniRuntimeMods;

static void jni_rt_dispose(JNIEnv *env, JniRuntimeMods *rt) {
    for (jsize i = 0; i < rt->count; i++) {
        if (rt->bytes && rt->bytes[i]) (*env)->ReleaseByteArrayElements(env, rt->arrays[i], rt->bytes[i], JNI_ABORT);
        if (rt->name_chars && rt->name_chars[i]) (*env)->ReleaseStringUTFChars(env, rt->names[i], rt->name_chars[i]);
        if (rt->arrays && rt->arrays[i]) (*env)->DeleteLocalRef(env, rt->arrays[i]);
        if (rt->names && rt->names[i]) (*env)->DeleteLocalRef(env, rt->names[i]);
    }
    free(rt->modules); free(rt->names); free(rt->name_chars); free(rt->arrays); free(rt->bytes);
    memset(rt, 0, sizeof(*rt));
}

static int jni_rt_create(JNIEnv *env, jobjectArray names, jobjectArray wasms, JniRuntimeMods *rt) {
    memset(rt, 0, sizeof(*rt));
    if (!names || !wasms) return 1;
    jsize n = (*env)->GetArrayLength(env, names);
    if ((*env)->GetArrayLength(env, wasms) != n) return 0;
    rt->count = n;
    if (n == 0) return 1;
    rt->modules = (nanowasm_kmp_linked_module_t *)calloc((size_t)n, sizeof(*rt->modules));
    rt->names = (jstring *)calloc((size_t)n, sizeof(jstring));
    rt->name_chars = (const char **)calloc((size_t)n, sizeof(const char *));
    rt->arrays = (jbyteArray *)calloc((size_t)n, sizeof(jbyteArray));
    rt->bytes = (jbyte **)calloc((size_t)n, sizeof(jbyte *));
    if (!rt->modules || !rt->names || !rt->name_chars || !rt->arrays || !rt->bytes) { jni_rt_dispose(env, rt); return 0; }
    for (jsize i = 0; i < n; i++) {
        rt->names[i] = (jstring)(*env)->GetObjectArrayElement(env, names, i);
        rt->arrays[i] = (jbyteArray)(*env)->GetObjectArrayElement(env, wasms, i);
        if (!rt->names[i] || !rt->arrays[i]) { jni_rt_dispose(env, rt); return 0; }
        rt->name_chars[i] = (*env)->GetStringUTFChars(env, rt->names[i], NULL);
        rt->bytes[i] = (*env)->GetByteArrayElements(env, rt->arrays[i], NULL);
        if (!rt->name_chars[i] || !rt->bytes[i]) { jni_rt_dispose(env, rt); return 0; }
        rt->modules[i].name = rt->name_chars[i];
        rt->modules[i].wasm = (const uint8_t *)rt->bytes[i];
        rt->modules[i].wasm_len = (size_t)(*env)->GetArrayLength(env, rt->arrays[i]);
    }
    return 1;
}

typedef struct {
    jsize count;
    nanowasm_kmp_host_function_t *funcs;
    char **mods;
    char **names;
    int32_t **pkinds;
    int32_t **rkinds;
} JniHostFuncs;

static void jni_hf_dispose(JniHostFuncs *hf) {
    for (jsize i = 0; i < hf->count; i++) {
        free(hf->mods ? hf->mods[i] : NULL);
        free(hf->names ? hf->names[i] : NULL);
        free(hf->pkinds ? hf->pkinds[i] : NULL);
        free(hf->rkinds ? hf->rkinds[i] : NULL);
    }
    free(hf->funcs); free(hf->mods); free(hf->names); free(hf->pkinds); free(hf->rkinds);
    memset(hf, 0, sizeof(*hf));
}

static int32_t *jni_copy_ints(JNIEnv *env, jintArray a, size_t *n_out) {
    jsize n = a ? (*env)->GetArrayLength(env, a) : 0;
    *n_out = (size_t)n;
    if (n == 0) return NULL;
    int32_t *p = (int32_t *)malloc((size_t)n * sizeof(int32_t));
    if (!p) return NULL;
    (*env)->GetIntArrayRegion(env, a, 0, n, (jint *)p);
    return p;
}

static int jni_hf_create(
    JNIEnv *env, jobjectArray mods, jobjectArray names,
    jobjectArray pks, jobjectArray rks, JniHostFuncs *hf
) {
    memset(hf, 0, sizeof(*hf));
    if (!mods || !names || !pks || !rks) return 1;
    jsize n = (*env)->GetArrayLength(env, mods);
    if ((*env)->GetArrayLength(env, names) != n || (*env)->GetArrayLength(env, pks) != n || (*env)->GetArrayLength(env, rks) != n) return 0;
    hf->count = n;
    if (n == 0) return 1;
    hf->funcs = (nanowasm_kmp_host_function_t *)calloc((size_t)n, sizeof(*hf->funcs));
    hf->mods = (char **)calloc((size_t)n, sizeof(char *));
    hf->names = (char **)calloc((size_t)n, sizeof(char *));
    hf->pkinds = (int32_t **)calloc((size_t)n, sizeof(int32_t *));
    hf->rkinds = (int32_t **)calloc((size_t)n, sizeof(int32_t *));
    if (!hf->funcs || !hf->mods || !hf->names || !hf->pkinds || !hf->rkinds) { jni_hf_dispose(hf); return 0; }
    for (jsize i = 0; i < n; i++) {
        jstring jm = (jstring)(*env)->GetObjectArrayElement(env, mods, i);
        jstring jn = (jstring)(*env)->GetObjectArrayElement(env, names, i);
        jintArray jp = (jintArray)(*env)->GetObjectArrayElement(env, pks, i);
        jintArray jr = (jintArray)(*env)->GetObjectArrayElement(env, rks, i);
        size_t pc = 0, rc = 0;
        hf->mods[i] = jni_dup_string(env, jm);
        hf->names[i] = jni_dup_string(env, jn);
        hf->pkinds[i] = jni_copy_ints(env, jp, &pc);
        hf->rkinds[i] = jni_copy_ints(env, jr, &rc);
        if (jm) (*env)->DeleteLocalRef(env, jm);
        if (jn) (*env)->DeleteLocalRef(env, jn);
        if (jp) (*env)->DeleteLocalRef(env, jp);
        if (jr) (*env)->DeleteLocalRef(env, jr);
        if (!hf->mods[i] || !hf->names[i]) { jni_hf_dispose(hf); return 0; }
        hf->funcs[i] = (nanowasm_kmp_host_function_t){
            hf->mods[i], hf->names[i], hf->pkinds[i], pc, hf->rkinds[i], rc, (size_t)i
        };
    }
    return 1;
}

typedef struct { JavaVM *vm; jobject bridge; } JniImportState;

static int jni_import_invoke(
    void *ud, size_t fn_idx, nanowasm_kmp_caller_t *caller,
    const nanowasm_kmp_value_t *args, size_t argc,
    nanowasm_kmp_value_t *res, size_t resc, char **err_out
) {
    JniImportState *st = (JniImportState *)ud;
    if (err_out) *err_out = NULL;
    JNIEnv *env = NULL; int attached = 0;
    if (!st || !st->bridge || !jni_get_env(st->vm, &env, &attached)) return 0;

    int ok = 0;
    if ((*env)->PushLocalFrame(env, 16) == JNI_OK) {
        jclass cls = (*env)->GetObjectClass(env, st->bridge);
        jmethodID mid_inv = cls ? (*env)->GetMethodID(env, cls, "invoke", "(IJ[J)[J") : NULL;
        jmethodID mid_err = cls ? (*env)->GetMethodID(env, cls, "consumeError", "()Ljava/lang/String;") : NULL;
        jlongArray jargs = mid_inv ? (*env)->NewLongArray(env, (jsize)argc) : NULL;
        if (jargs) {
            if (argc > 0) {
                jlong *tmp = (jlong *)malloc(argc * sizeof(jlong));
                if (tmp) {
                    for (size_t i = 0; i < argc; i++) tmp[i] = (jlong)args[i].bits;
                    (*env)->SetLongArrayRegion(env, jargs, 0, (jsize)argc, tmp);
                    free(tmp);
                }
            }
            jlongArray jres = (jlongArray)(*env)->CallObjectMethod(
                env, st->bridge, mid_inv, (jint)fn_idx, jni_ptr_to_handle(caller), jargs
            );
            if ((*env)->ExceptionCheck(env)) {
                (*env)->ExceptionClear(env);
            } else if (!jres) {
                if (mid_err) {
                    jstring je = (jstring)(*env)->CallObjectMethod(env, st->bridge, mid_err);
                    if (!(*env)->ExceptionCheck(env) && je && err_out) *err_out = jni_dup_string(env, je);
                    else if ((*env)->ExceptionCheck(env)) (*env)->ExceptionClear(env);
                }
            } else if ((*env)->GetArrayLength(env, jres) == (jsize)resc) {
                if (resc > 0) {
                    jlong *tmp = (jlong *)malloc(resc * sizeof(jlong));
                    if (tmp) {
                        (*env)->GetLongArrayRegion(env, jres, 0, (jsize)resc, tmp);
                        for (size_t i = 0; i < resc; i++) res[i].bits = (uint64_t)tmp[i];
                        free(tmp);
                        ok = 1;
                    }
                } else {
                    ok = 1;
                }
            }
        }
        (*env)->PopLocalFrame(env, NULL);
    }
    if (attached) (*st->vm)->DetachCurrentThread(st->vm);
    return ok;
}

static void jni_import_dispose(void *ud) {
    JniImportState *st = (JniImportState *)ud;
    if (!st) return;
    JNIEnv *env = NULL; int attached = 0;
    if (jni_get_env(st->vm, &env, &attached)) {
        if (st->bridge) (*env)->DeleteGlobalRef(env, st->bridge);
        if (attached) (*st->vm)->DetachCurrentThread(st->vm);
    }
    free(st);
}

static int jni_import_create(JNIEnv *env, jobject bridge, nanowasm_kmp_host_imports_t *out) {
    memset(out, 0, sizeof(*out));
    if (!bridge) return 1;
    JniImportState *st = (JniImportState *)calloc(1, sizeof(*st));
    if (!st) return 0;
    if ((*env)->GetJavaVM(env, &st->vm) != JNI_OK) { free(st); return 0; }
    st->bridge = (*env)->NewGlobalRef(env, bridge);
    if (!st->bridge) { free(st); return 0; }
    out->user_data = st;
    out->invoke = jni_import_invoke;
    out->dispose = jni_import_dispose;
    return 1;
}

/* ---------- Shared Instantiation Helper ---------- */

static jlong jni_instantiate_impl(
    JNIEnv *env,
    nanowasm_kmp_module_t *mod,
    const uint8_t *wasm_bytes, size_t wasm_len,
    jobjectArray rt_names, jobjectArray rt_wasms,
    jobjectArray imp_mods, jobjectArray imp_names,
    jobjectArray imp_pks, jobjectArray imp_rks, jobject imp_bridge,
    jlong max_mem, jlong fuel, jlong max_exec, jlong max_tbl,
    jint max_host, jlong max_out, jint max_http, jlong max_poll,
    jobject http_bridge,
    jstring st_back, jstring st_guest, jboolean st_ro,
    jlong st_bytes, jint st_entries, jlong st_file
) {
    JniRuntimeMods rt = {0};
    JniHostFuncs hf = {0};
    if (!jni_rt_create(env, rt_names, rt_wasms, &rt)) {
        jni_throw(env, "failed to marshal runtime modules"); return 0;
    }
    if (!jni_hf_create(env, imp_mods, imp_names, imp_pks, imp_rks, &hf)) {
        jni_rt_dispose(env, &rt);
        jni_throw(env, "failed to marshal host imports"); return 0;
    }
    nanowasm_kmp_http_handler_t hh = {0};
    if (!jni_http_create(env, http_bridge, &hh)) {
        jni_hf_dispose(&hf); jni_rt_dispose(env, &rt);
        jni_throw(env, "failed to create HTTP bridge"); return 0;
    }
    nanowasm_kmp_host_imports_t hi = {0};
    if (!jni_import_create(env, imp_bridge, &hi)) {
        if (hh.dispose) hh.dispose(hh.user_data);
        jni_hf_dispose(&hf); jni_rt_dispose(env, &rt);
        jni_throw(env, "failed to create host import bridge"); return 0;
    }

    const char *sb = st_back ? (*env)->GetStringUTFChars(env, st_back, NULL) : NULL;
    const char *sg = st_guest ? (*env)->GetStringUTFChars(env, st_guest, NULL) : NULL;
    nanowasm_kmp_storage_t st = { sb, sg, st_ro == JNI_TRUE, (int64_t)st_bytes, (int64_t)st_entries, (int64_t)st_file };
    nanowasm_kmp_limits_t lim = {
        (int64_t)max_mem, (uint64_t)fuel, (int64_t)max_exec, (int64_t)max_tbl,
        (int64_t)max_host, (int64_t)max_out, (int64_t)max_http, (int64_t)max_poll
    };

    char *err = NULL;
    nanowasm_kmp_instance_t *inst = mod
        ? nanowasm_kmp_instantiate_with_runtime_and_imports(
            mod, rt.modules, (size_t)rt.count, hf.funcs, (size_t)hf.count,
            imp_bridge ? &hi : NULL, &lim, http_bridge ? &hh : NULL, st_back ? &st : NULL, &err)
        : nanowasm_kmp_load_with_runtime_and_imports(
            wasm_bytes, wasm_len, rt.modules, (size_t)rt.count, hf.funcs, (size_t)hf.count,
            imp_bridge ? &hi : NULL, &lim, http_bridge ? &hh : NULL, st_back ? &st : NULL, &err);

    if (sb) (*env)->ReleaseStringUTFChars(env, st_back, sb);
    if (sg) (*env)->ReleaseStringUTFChars(env, st_guest, sg);
    jni_hf_dispose(&hf);
    jni_rt_dispose(env, &rt);

    if (!inst) {
        jni_throw(env, err);
        nanowasm_kmp_string_free(err);
        return 0;
    }
    return jni_ptr_to_handle(inst);
}

/* ---------- JNI Exports ---------- */

JNIEXPORT void JNICALL
Java_dev_brahmkshatriya_nanowasm_internal_NativeNanoWasm_nativeSetDefaultCacheDirectory(
    JNIEnv *env, jclass cls, jstring dir
) {
    (void)cls;
    if (!dir) { nanowasm_kmp_set_default_cache_dir(NULL); return; }
    const char *p = (*env)->GetStringUTFChars(env, dir, NULL);
    if (p) { nanowasm_kmp_set_default_cache_dir(p); (*env)->ReleaseStringUTFChars(env, dir, p); }
}

JNIEXPORT jlong JNICALL
Java_dev_brahmkshatriya_nanowasm_internal_NativeNanoWasm_nativeCompile(
    JNIEnv *env, jclass cls, jbyteArray wasm
) {
    (void)cls;
    jsize sz = (*env)->GetArrayLength(env, wasm);
    jbyte *bytes = (*env)->GetByteArrayElements(env, wasm, NULL);
    if (!bytes) return 0;
    char *err = NULL;
    nanowasm_kmp_module_t *mod = nanowasm_kmp_compile((const uint8_t *)bytes, (size_t)sz, &err);
    (*env)->ReleaseByteArrayElements(env, wasm, bytes, JNI_ABORT);
    if (!mod) { jni_throw(env, err); nanowasm_kmp_string_free(err); return 0; }
    return jni_ptr_to_handle(mod);
}

JNIEXPORT void JNICALL
Java_dev_brahmkshatriya_nanowasm_internal_NativeNanoWasm_nativeModuleClose(
    JNIEnv *env, jclass cls, jlong h
) { (void)env; (void)cls; nanowasm_kmp_module_close((nanowasm_kmp_module_t *)jni_handle_to_ptr(h)); }

JNIEXPORT jlong JNICALL
Java_dev_brahmkshatriya_nanowasm_internal_NativeNanoWasm_nativeInstantiate(
    JNIEnv *env, jclass cls, jlong mh,
    jlong mm, jlong fl, jlong me, jlong mt, jint mhc, jlong mo, jint mhr, jlong mwp,
    jobject hh, jstring sb, jstring sg, jboolean sro, jlong smb, jint sme, jlong smf
) {
    (void)cls;
    return jni_instantiate_impl(env, (nanowasm_kmp_module_t *)jni_handle_to_ptr(mh), NULL, 0,
        NULL, NULL, NULL, NULL, NULL, NULL, NULL,
        mm, fl, me, mt, mhc, mo, mhr, mwp, hh, sb, sg, sro, smb, sme, smf);
}

JNIEXPORT jlong JNICALL
Java_dev_brahmkshatriya_nanowasm_internal_NativeNanoWasm_nativeInstantiateWithRuntime(
    JNIEnv *env, jclass cls, jlong mh, jobjectArray rn, jobjectArray rm,
    jlong mm, jlong fl, jlong me, jlong mt, jint mhc, jlong mo, jint mhr, jlong mwp,
    jobject hh, jstring sb, jstring sg, jboolean sro, jlong smb, jint sme, jlong smf
) {
    (void)cls;
    return jni_instantiate_impl(env, (nanowasm_kmp_module_t *)jni_handle_to_ptr(mh), NULL, 0,
        rn, rm, NULL, NULL, NULL, NULL, NULL,
        mm, fl, me, mt, mhc, mo, mhr, mwp, hh, sb, sg, sro, smb, sme, smf);
}

JNIEXPORT jlong JNICALL
Java_dev_brahmkshatriya_nanowasm_internal_NativeNanoWasm_nativeInstantiateWithRuntimeAndImports(
    JNIEnv *env, jclass cls, jlong mh, jobjectArray rn, jobjectArray rm,
    jobjectArray im, jobjectArray in_, jobjectArray ip, jobjectArray ir, jobject ib,
    jlong mm, jlong fl, jlong me, jlong mt, jint mhc, jlong mo, jint mhr, jlong mwp,
    jobject hh, jstring sb, jstring sg, jboolean sro, jlong smb, jint sme, jlong smf
) {
    (void)cls;
    return jni_instantiate_impl(env, (nanowasm_kmp_module_t *)jni_handle_to_ptr(mh), NULL, 0,
        rn, rm, im, in_, ip, ir, ib,
        mm, fl, me, mt, mhc, mo, mhr, mwp, hh, sb, sg, sro, smb, sme, smf);
}

JNIEXPORT jlong JNICALL
Java_dev_brahmkshatriya_nanowasm_internal_NativeNanoWasm_nativeLoad(
    JNIEnv *env, jclass cls, jbyteArray wasm,
    jlong mm, jlong fl, jlong me, jlong mt, jint mhc, jlong mo, jint mhr, jlong mwp,
    jobject hh, jstring sb, jstring sg, jboolean sro, jlong smb, jint sme, jlong smf
) {
    (void)cls;
    jsize sz = (*env)->GetArrayLength(env, wasm);
    jbyte *bytes = (*env)->GetByteArrayElements(env, wasm, NULL);
    if (!bytes) return 0;
    jlong h = jni_instantiate_impl(env, NULL, (const uint8_t *)bytes, (size_t)sz,
        NULL, NULL, NULL, NULL, NULL, NULL, NULL,
        mm, fl, me, mt, mhc, mo, mhr, mwp, hh, sb, sg, sro, smb, sme, smf);
    (*env)->ReleaseByteArrayElements(env, wasm, bytes, JNI_ABORT);
    return h;
}

JNIEXPORT jlong JNICALL
Java_dev_brahmkshatriya_nanowasm_internal_NativeNanoWasm_nativeLoadWithRuntime(
    JNIEnv *env, jclass cls, jbyteArray wasm, jobjectArray rn, jobjectArray rm,
    jlong mm, jlong fl, jlong me, jlong mt, jint mhc, jlong mo, jint mhr, jlong mwp,
    jobject hh, jstring sb, jstring sg, jboolean sro, jlong smb, jint sme, jlong smf
) {
    (void)cls;
    jsize sz = (*env)->GetArrayLength(env, wasm);
    jbyte *bytes = (*env)->GetByteArrayElements(env, wasm, NULL);
    if (!bytes) return 0;
    jlong h = jni_instantiate_impl(env, NULL, (const uint8_t *)bytes, (size_t)sz,
        rn, rm, NULL, NULL, NULL, NULL, NULL,
        mm, fl, me, mt, mhc, mo, mhr, mwp, hh, sb, sg, sro, smb, sme, smf);
    (*env)->ReleaseByteArrayElements(env, wasm, bytes, JNI_ABORT);
    return h;
}

JNIEXPORT jlong JNICALL
Java_dev_brahmkshatriya_nanowasm_internal_NativeNanoWasm_nativeLoadWithRuntimeAndImports(
    JNIEnv *env, jclass cls, jbyteArray wasm, jobjectArray rn, jobjectArray rm,
    jobjectArray im, jobjectArray in_, jobjectArray ip, jobjectArray ir, jobject ib,
    jlong mm, jlong fl, jlong me, jlong mt, jint mhc, jlong mo, jint mhr, jlong mwp,
    jobject hh, jstring sb, jstring sg, jboolean sro, jlong smb, jint sme, jlong smf
) {
    (void)cls;
    jsize sz = (*env)->GetArrayLength(env, wasm);
    jbyte *bytes = (*env)->GetByteArrayElements(env, wasm, NULL);
    if (!bytes) return 0;
    jlong h = jni_instantiate_impl(env, NULL, (const uint8_t *)bytes, (size_t)sz,
        rn, rm, im, in_, ip, ir, ib,
        mm, fl, me, mt, mhc, mo, mhr, mwp, hh, sb, sg, sro, smb, sme, smf);
    (*env)->ReleaseByteArrayElements(env, wasm, bytes, JNI_ABORT);
    return h;
}

JNIEXPORT jlong JNICALL
Java_dev_brahmkshatriya_nanowasm_internal_NativeNanoWasm_nativeResolveFunction(
    JNIEnv *env, jclass cls, jlong ih, jstring ename, jintArray pks, jintArray rks
) {
    (void)cls;
    const char *name = (*env)->GetStringUTFChars(env, ename, NULL);
    if (!name) return 0;
    jsize pc = (*env)->GetArrayLength(env, pks);
    jsize rc = (*env)->GetArrayLength(env, rks);
    jint *pp = pc > 0 ? (*env)->GetIntArrayElements(env, pks, NULL) : NULL;
    jint *rp = rc > 0 ? (*env)->GetIntArrayElements(env, rks, NULL) : NULL;
    char *err = NULL;
    nanowasm_kmp_func_t *fn = nanowasm_kmp_resolve_func(
        (nanowasm_kmp_instance_t *)jni_handle_to_ptr(ih), name, (const int32_t *)pp, (size_t)pc,
        (const int32_t *)rp, (size_t)rc, &err
    );
    if (pp) (*env)->ReleaseIntArrayElements(env, pks, pp, JNI_ABORT);
    if (rp) (*env)->ReleaseIntArrayElements(env, rks, rp, JNI_ABORT);
    (*env)->ReleaseStringUTFChars(env, ename, name);
    if (!fn) { jni_throw(env, err); nanowasm_kmp_string_free(err); return 0; }
    return jni_ptr_to_handle(fn);
}

JNIEXPORT jlongArray JNICALL
Java_dev_brahmkshatriya_nanowasm_internal_NativeNanoWasm_nativeCallResolvedFunction(
    JNIEnv *env, jclass cls, jlong fh, jlongArray arg_bits
) {
    (void)cls;
    nanowasm_kmp_func_t *fn = (nanowasm_kmp_func_t *)jni_handle_to_ptr(fh);
    if (!fn) { jni_throw(env, "NanoWasm function is closed"); return NULL; }
    size_t ac = (size_t)(*env)->GetArrayLength(env, arg_bits);
    size_t rc = nanowasm_kmp_func_result_count(fn);
    if (ac != nanowasm_kmp_func_parameter_count(fn)) {
        jni_throw(env, "function argument count mismatch"); return NULL;
    }
    nanowasm_kmp_value_t *args = ac ? (nanowasm_kmp_value_t *)calloc(ac, sizeof(*args)) : NULL;
    nanowasm_kmp_value_t *res = rc ? (nanowasm_kmp_value_t *)calloc(rc, sizeof(*res)) : NULL;
    if (ac > 0) {
        jlong *b = (*env)->GetLongArrayElements(env, arg_bits, NULL);
        for (size_t i = 0; i < ac; i++) {
            args[i].kind = nanowasm_kmp_func_parameter_kind(fn, i);
            args[i].bits = (uint64_t)b[i];
        }
        (*env)->ReleaseLongArrayElements(env, arg_bits, b, JNI_ABORT);
    }
    char *err = NULL;
    int ok = nanowasm_kmp_func_call(fn, args, ac, res, rc, &err);
    free(args);
    if (!ok) { free(res); jni_throw(env, err); nanowasm_kmp_string_free(err); return NULL; }
    jlongArray out = (*env)->NewLongArray(env, (jsize)rc);
    if (out && rc > 0) {
        jlong *b = (jlong *)malloc(rc * sizeof(jlong));
        for (size_t i = 0; i < rc; i++) b[i] = (jlong)res[i].bits;
        (*env)->SetLongArrayRegion(env, out, 0, (jsize)rc, b);
        free(b);
    }
    free(res);
    return out;
}

JNIEXPORT void JNICALL
Java_dev_brahmkshatriya_nanowasm_internal_NativeNanoWasm_nativeGenericFunctionClose(
    JNIEnv *env, jclass cls, jlong fh
) { (void)env; (void)cls; nanowasm_kmp_func_close((nanowasm_kmp_func_t *)jni_handle_to_ptr(fh)); }

JNIEXPORT jint JNICALL
Java_dev_brahmkshatriya_nanowasm_internal_NativeNanoWasm_nativeMemorySize(
    JNIEnv *env, jclass cls, jlong ih, jstring ename
) {
    (void)cls;
    const char *name = (*env)->GetStringUTFChars(env, ename, NULL);
    if (!name) return 0;
    size_t sz = 0; char *err = NULL;
    int ok = nanowasm_kmp_memory_size((nanowasm_kmp_instance_t *)jni_handle_to_ptr(ih), name, &sz, &err);
    (*env)->ReleaseStringUTFChars(env, ename, name);
    if (!ok) { jni_throw(env, err); nanowasm_kmp_string_free(err); return 0; }
    return (jint)sz;
}

JNIEXPORT jbyteArray JNICALL
Java_dev_brahmkshatriya_nanowasm_internal_NativeNanoWasm_nativeMemoryRead(
    JNIEnv *env, jclass cls, jlong ih, jstring ename, jint off, jint len
) {
    (void)cls;
    if (off < 0 || len < 0) { jni_throw(env, "negative offset/length"); return NULL; }
    const char *name = (*env)->GetStringUTFChars(env, ename, NULL);
    if (!name) return NULL;
    jbyteArray out = (*env)->NewByteArray(env, len);
    jbyte *buf = (out && len > 0) ? (*env)->GetByteArrayElements(env, out, NULL) : NULL;
    char *err = NULL;
    int ok = out && nanowasm_kmp_memory_read((nanowasm_kmp_instance_t *)jni_handle_to_ptr(ih), name, (size_t)off, (uint8_t *)buf, (size_t)len, &err);
    if (buf) (*env)->ReleaseByteArrayElements(env, out, buf, 0);
    (*env)->ReleaseStringUTFChars(env, ename, name);
    if (!ok) { if (out) (*env)->DeleteLocalRef(env, out); jni_throw(env, err); nanowasm_kmp_string_free(err); return NULL; }
    return out;
}

JNIEXPORT void JNICALL
Java_dev_brahmkshatriya_nanowasm_internal_NativeNanoWasm_nativeMemoryWrite(
    JNIEnv *env, jclass cls, jlong ih, jstring ename, jint off, jbyteArray src
) {
    (void)cls;
    if (off < 0) { jni_throw(env, "negative offset"); return; }
    const char *name = (*env)->GetStringUTFChars(env, ename, NULL);
    if (!name) return;
    jsize len = (*env)->GetArrayLength(env, src);
    jbyte *buf = len > 0 ? (*env)->GetByteArrayElements(env, src, NULL) : NULL;
    char *err = NULL;
    int ok = nanowasm_kmp_memory_write((nanowasm_kmp_instance_t *)jni_handle_to_ptr(ih), name, (size_t)off, (const uint8_t *)buf, (size_t)len, &err);
    if (buf) (*env)->ReleaseByteArrayElements(env, src, buf, JNI_ABORT);
    (*env)->ReleaseStringUTFChars(env, ename, name);
    if (!ok) { jni_throw(env, err); nanowasm_kmp_string_free(err); }
}

JNIEXPORT void JNICALL
Java_dev_brahmkshatriya_nanowasm_internal_NativeNanoWasm_nativeMemoryReadInto(
    JNIEnv *env, jclass cls, jlong ih, jstring ename, jint off, jbyteArray dst, jint dst_off, jint len
) {
    (void)cls;
    jsize arr_len = (*env)->GetArrayLength(env, dst);
    if (off < 0 || dst_off < 0 || len < 0 || dst_off > arr_len || len > arr_len - dst_off) {
        jni_throw(env, "memory read range out of bounds"); return;
    }
    const char *name = (*env)->GetStringUTFChars(env, ename, NULL);
    if (!name) return;
    uint8_t *tmp = len > 0 ? (uint8_t *)malloc((size_t)len) : NULL;
    char *err = NULL;
    int ok = (len == 0 || tmp) && nanowasm_kmp_memory_read((nanowasm_kmp_instance_t *)jni_handle_to_ptr(ih), name, (size_t)off, tmp, (size_t)len, &err);
    if (ok && len > 0) (*env)->SetByteArrayRegion(env, dst, dst_off, len, (const jbyte *)tmp);
    free(tmp);
    (*env)->ReleaseStringUTFChars(env, ename, name);
    if (!ok) { jni_throw(env, err); nanowasm_kmp_string_free(err); }
}

JNIEXPORT void JNICALL
Java_dev_brahmkshatriya_nanowasm_internal_NativeNanoWasm_nativeMemoryWriteFrom(
    JNIEnv *env, jclass cls, jlong ih, jstring ename, jint off, jbyteArray src, jint src_off, jint len
) {
    (void)cls;
    jsize arr_len = (*env)->GetArrayLength(env, src);
    if (off < 0 || src_off < 0 || len < 0 || src_off > arr_len || len > arr_len - src_off) {
        jni_throw(env, "memory write range out of bounds"); return;
    }
    const char *name = (*env)->GetStringUTFChars(env, ename, NULL);
    if (!name) return;
    uint8_t *tmp = len > 0 ? (uint8_t *)malloc((size_t)len) : NULL;
    if (tmp && len > 0) (*env)->GetByteArrayRegion(env, src, src_off, len, (jbyte *)tmp);
    char *err = NULL;
    int ok = (len == 0 || tmp) && nanowasm_kmp_memory_write((nanowasm_kmp_instance_t *)jni_handle_to_ptr(ih), name, (size_t)off, tmp, (size_t)len, &err);
    free(tmp);
    (*env)->ReleaseStringUTFChars(env, ename, name);
    if (!ok) { jni_throw(env, err); nanowasm_kmp_string_free(err); }
}

JNIEXPORT jint JNICALL
Java_dev_brahmkshatriya_nanowasm_internal_NativeNanoWasm_nativeCallerMemorySize(
    JNIEnv *env, jclass cls, jlong ch, jstring ename
) {
    (void)cls;
    const char *name = (*env)->GetStringUTFChars(env, ename, NULL);
    if (!name) return 0;
    size_t sz = 0; char *err = NULL;
    int ok = nanowasm_kmp_caller_memory_size((nanowasm_kmp_caller_t *)jni_handle_to_ptr(ch), name, &sz, &err);
    (*env)->ReleaseStringUTFChars(env, ename, name);
    if (!ok) { jni_throw(env, err); nanowasm_kmp_string_free(err); return 0; }
    return (jint)sz;
}

JNIEXPORT jbyteArray JNICALL
Java_dev_brahmkshatriya_nanowasm_internal_NativeNanoWasm_nativeCallerMemoryRead(
    JNIEnv *env, jclass cls, jlong ch, jstring ename, jint off, jint len
) {
    (void)cls;
    if (off < 0 || len < 0) { jni_throw(env, "negative offset/length"); return NULL; }
    const char *name = (*env)->GetStringUTFChars(env, ename, NULL);
    if (!name) return NULL;
    jbyteArray out = (*env)->NewByteArray(env, len);
    jbyte *buf = (out && len > 0) ? (*env)->GetByteArrayElements(env, out, NULL) : NULL;
    char *err = NULL;
    int ok = out && nanowasm_kmp_caller_memory_read((nanowasm_kmp_caller_t *)jni_handle_to_ptr(ch), name, (size_t)off, (uint8_t *)buf, (size_t)len, &err);
    if (buf) (*env)->ReleaseByteArrayElements(env, out, buf, 0);
    (*env)->ReleaseStringUTFChars(env, ename, name);
    if (!ok) { if (out) (*env)->DeleteLocalRef(env, out); jni_throw(env, err); nanowasm_kmp_string_free(err); return NULL; }
    return out;
}

JNIEXPORT void JNICALL
Java_dev_brahmkshatriya_nanowasm_internal_NativeNanoWasm_nativeCallerMemoryWrite(
    JNIEnv *env, jclass cls, jlong ch, jstring ename, jint off, jbyteArray src
) {
    (void)cls;
    if (off < 0) { jni_throw(env, "negative offset"); return; }
    const char *name = (*env)->GetStringUTFChars(env, ename, NULL);
    if (!name) return;
    jsize len = (*env)->GetArrayLength(env, src);
    jbyte *buf = len > 0 ? (*env)->GetByteArrayElements(env, src, NULL) : NULL;
    char *err = NULL;
    int ok = nanowasm_kmp_caller_memory_write((nanowasm_kmp_caller_t *)jni_handle_to_ptr(ch), name, (size_t)off, (const uint8_t *)buf, (size_t)len, &err);
    if (buf) (*env)->ReleaseByteArrayElements(env, src, buf, JNI_ABORT);
    (*env)->ReleaseStringUTFChars(env, ename, name);
    if (!ok) { jni_throw(env, err); nanowasm_kmp_string_free(err); }
}

JNIEXPORT jint JNICALL
Java_dev_brahmkshatriya_nanowasm_internal_NativeNanoWasm_nativeCallI32(
    JNIEnv *env, jclass cls, jlong h, jstring ename, jint a, jint b
) {
    (void)cls;
    const char *name = (*env)->GetStringUTFChars(env, ename, NULL);
    if (!name) return 0;
    int32_t res = 0; char *err = NULL;
    int ok = nanowasm_kmp_call_i32_2((nanowasm_kmp_instance_t *)jni_handle_to_ptr(h), name, a, b, &res, &err);
    (*env)->ReleaseStringUTFChars(env, ename, name);
    if (!ok) { jni_throw(env, err); nanowasm_kmp_string_free(err); return 0; }
    return (jint)res;
}

JNIEXPORT jlong JNICALL
Java_dev_brahmkshatriya_nanowasm_internal_NativeNanoWasm_nativeResolveI32(
    JNIEnv *env, jclass cls, jlong h, jstring ename
) {
    (void)cls;
    const char *name = (*env)->GetStringUTFChars(env, ename, NULL);
    if (!name) return 0;
    char *err = NULL;
    nanowasm_kmp_func_i32_2_t *fn = nanowasm_kmp_resolve_i32_2((nanowasm_kmp_instance_t *)jni_handle_to_ptr(h), name, &err);
    (*env)->ReleaseStringUTFChars(env, ename, name);
    if (!fn) { jni_throw(env, err); nanowasm_kmp_string_free(err); return 0; }
    return jni_ptr_to_handle(fn);
}

JNIEXPORT jint JNICALL
Java_dev_brahmkshatriya_nanowasm_internal_NativeNanoWasm_nativeCallResolvedI32(
    JNIEnv *env, jclass cls, jlong fh, jint a, jint b
) {
    (void)cls;
    int32_t res = 0; char *err = NULL;
    int ok = nanowasm_kmp_func_i32_2_call_managed((nanowasm_kmp_func_i32_2_t *)jni_handle_to_ptr(fh), a, b, &res, &err);
    if (!ok) { jni_throw(env, err); nanowasm_kmp_string_free(err); return 0; }
    return (jint)res;
}

JNIEXPORT jlong JNICALL
Java_dev_brahmkshatriya_nanowasm_internal_NativeNanoWasm_nativeCallResolvedI32AsyncStart(
    JNIEnv *env, jclass cls, jlong fh, jint a, jint b
) {
    (void)cls;
    char *err = NULL;
    nanowasm_kmp_func_i32_2_future_t *fut = nanowasm_kmp_func_i32_2_call_async_start(
        (nanowasm_kmp_func_i32_2_t *)jni_handle_to_ptr(fh), a, b, &err
    );
    if (!fut) { jni_throw(env, err); nanowasm_kmp_string_free(err); return 0; }
    return jni_ptr_to_handle(fut);
}

JNIEXPORT jlong JNICALL
Java_dev_brahmkshatriya_nanowasm_internal_NativeNanoWasm_nativeCallResolvedI32AsyncPoll(
    JNIEnv *env, jclass cls, jlong futh
) {
    (void)cls;
    int32_t res = 0; char *err = NULL;
    int st = nanowasm_kmp_func_i32_2_call_async_poll((nanowasm_kmp_func_i32_2_future_t *)jni_handle_to_ptr(futh), &res, &err);
    if (st < 0) { jni_throw(env, err); nanowasm_kmp_string_free(err); return 0; }
    if (st == 0) return INT64_MIN;
    return (jlong)res;
}

JNIEXPORT jlong JNICALL
Java_dev_brahmkshatriya_nanowasm_internal_NativeNanoWasm_nativeCallResolvedI32AsyncWait(
    JNIEnv *env, jclass cls, jlong futh, jint timeoutMs
) {
    (void)cls;
    int32_t res = 0; char *err = NULL;
    int st = nanowasm_kmp_func_i32_2_call_async_wait(
        (nanowasm_kmp_func_i32_2_future_t *)jni_handle_to_ptr(futh),
        (int32_t)timeoutMs,
        &res,
        &err
    );
    if (st < 0) { jni_throw(env, err); nanowasm_kmp_string_free(err); return 0; }
    if (st == 0) return INT64_MIN;
    return (jlong)res;
}

JNIEXPORT void JNICALL
Java_dev_brahmkshatriya_nanowasm_internal_NativeNanoWasm_nativeCallResolvedI32AsyncClose(
    JNIEnv *env, jclass cls, jlong futh
) { (void)env; (void)cls; nanowasm_kmp_func_i32_2_call_async_close((nanowasm_kmp_func_i32_2_future_t *)jni_handle_to_ptr(futh)); }

JNIEXPORT void JNICALL
Java_dev_brahmkshatriya_nanowasm_internal_NativeNanoWasm_nativeFunctionClose(
    JNIEnv *env, jclass cls, jlong fh
) { (void)env; (void)cls; nanowasm_kmp_func_i32_2_close((nanowasm_kmp_func_i32_2_t *)jni_handle_to_ptr(fh)); }

JNIEXPORT void JNICALL
Java_dev_brahmkshatriya_nanowasm_internal_NativeNanoWasm_nativeSetDeadlinePaused(
    JNIEnv *env, jclass cls, jlong h, jboolean paused
) { (void)env; (void)cls; nanowasm_kmp_instance_set_deadline_paused((nanowasm_kmp_instance_t *)jni_handle_to_ptr(h), paused == JNI_TRUE); }

JNIEXPORT void JNICALL
Java_dev_brahmkshatriya_nanowasm_internal_NativeNanoWasm_nativeInterrupt(
    JNIEnv *env, jclass cls, jlong h
) { (void)env; (void)cls; nanowasm_kmp_instance_interrupt((nanowasm_kmp_instance_t *)jni_handle_to_ptr(h)); }

JNIEXPORT void JNICALL
Java_dev_brahmkshatriya_nanowasm_internal_NativeNanoWasm_nativeClearInterrupt(
    JNIEnv *env, jclass cls, jlong h
) { (void)env; (void)cls; nanowasm_kmp_instance_clear_interrupt((nanowasm_kmp_instance_t *)jni_handle_to_ptr(h)); }

JNIEXPORT void JNICALL
Java_dev_brahmkshatriya_nanowasm_internal_NativeNanoWasm_nativeGc(
    JNIEnv *env, jclass cls, jlong h
) { (void)env; (void)cls; nanowasm_kmp_instance_gc((nanowasm_kmp_instance_t *)jni_handle_to_ptr(h)); }

JNIEXPORT void JNICALL
Java_dev_brahmkshatriya_nanowasm_internal_NativeNanoWasm_nativeClose(
    JNIEnv *env, jclass cls, jlong h
) { (void)env; (void)cls; nanowasm_kmp_close((nanowasm_kmp_instance_t *)jni_handle_to_ptr(h)); }

#endif /* __ANDROID__ || NANOWASM_KMP_JNI */
