#ifndef NANOWASM_PLATFORM_H
#define NANOWASM_PLATFORM_H

#include <stddef.h>
#include <stdint.h>

#if defined(__APPLE__)
#include <TargetConditionals.h>
#endif

/* ---------- Execution Backend Selection ---------- */
#if defined(NW_FORCE_INTERPRETER) && NW_FORCE_INTERPRETER
#define NW_BACKEND_INTERP 1
#define NW_BACKEND_X64    0
#define NW_BACKEND_ARM64  0
#define NW_BACKEND_ARM32  0
#define NW_BACKEND_X86    0
#define NW_BACKEND_RV64   0
#elif defined(__APPLE__) && defined(TARGET_OS_IPHONE) && TARGET_OS_IPHONE
/* iOS / iOS Simulator forbid dynamic PROT_EXEC JIT pages; always use portable interpreter. */
#define NW_BACKEND_INTERP 1
#define NW_BACKEND_X64    0
#define NW_BACKEND_ARM64  0
#define NW_BACKEND_ARM32  0
#define NW_BACKEND_X86    0
#define NW_BACKEND_RV64   0
#elif defined(__x86_64__) || defined(_M_X64)
#define NW_BACKEND_INTERP 0
#define NW_BACKEND_X64    1
#define NW_BACKEND_ARM64  0
#define NW_BACKEND_ARM32  0
#define NW_BACKEND_X86    0
#define NW_BACKEND_RV64   0
#elif defined(__aarch64__) || defined(_M_ARM64)
#define NW_BACKEND_INTERP 0
#define NW_BACKEND_X64    0
#define NW_BACKEND_ARM64  1
#define NW_BACKEND_ARM32  0
#define NW_BACKEND_X86    0
#define NW_BACKEND_RV64   0
#elif defined(__arm__) && defined(__ARM_ARCH_ISA_ARM) && defined(__ARM_FP) && ((__ARM_FP & 0xC) == 0xC) && \
    (defined(__ARM_ARCH_7A__) || defined(__ARM_ARCH_7__) || (defined(__ARM_ARCH) && __ARM_ARCH >= 7))
#define NW_BACKEND_INTERP 0
#define NW_BACKEND_X64    0
#define NW_BACKEND_ARM64  0
#define NW_BACKEND_ARM32  1
#define NW_BACKEND_X86    0
#define NW_BACKEND_RV64   0
#elif (defined(__i386__) || defined(_M_IX86)) && defined(__SSE2__)
#define NW_BACKEND_INTERP 0
#define NW_BACKEND_X64    0
#define NW_BACKEND_ARM64  0
#define NW_BACKEND_ARM32  0
#define NW_BACKEND_X86    1
#define NW_BACKEND_RV64   0
#elif defined(__riscv) && (__riscv_xlen == 64) && defined(__riscv_m) && defined(__riscv_f) && defined(__riscv_d)
#define NW_BACKEND_INTERP 0
#define NW_BACKEND_X64    0
#define NW_BACKEND_ARM64  0
#define NW_BACKEND_ARM32  0
#define NW_BACKEND_X86    0
#define NW_BACKEND_RV64   1
#else
#define NW_BACKEND_INTERP 1
#define NW_BACKEND_X64    0
#define NW_BACKEND_ARM64  0
#define NW_BACKEND_ARM32  0
#define NW_BACKEND_X86    0
#define NW_BACKEND_RV64   0
#endif

#if defined(_WIN32)
#define NW_OS_WINDOWS 1
#else
#define NW_OS_WINDOWS 0
#endif

/* ---------- Virtual Memory ---------- */
size_t nw_os_page_size(void);
void  *nw_vmem_reserve(size_t size);
int    nw_vmem_commit_rw(void *addr, size_t size);
void   nw_vmem_decommit(void *addr, size_t size);
void   nw_vmem_dontneed(void *addr, size_t size);
void   nw_vmem_release(void *base, size_t size);

void  *nw_vmem_alloc_rw(size_t size);
void   nw_vmem_free_rw(void *base, size_t size);

/* ---------- JIT Executable Arena ---------- */
void  *nw_jit_vmem_reserve(size_t size);
int    nw_jit_vmem_commit(void *base, size_t offset, size_t size);
void   nw_jit_vmem_decommit(void *base, size_t offset, size_t size);
void   nw_jit_vmem_release(void *base, size_t size);
int    nw_jit_write_begin(void *addr, size_t size);
int    nw_jit_write_end(void *addr, size_t size);
void   nw_jit_flush_icache(void *addr, size_t size);

/* ---------- Read-Only File Mapping & Atomic Cache Write ---------- */
typedef struct {
    const uint8_t *data;
    size_t         len;
    void          *os_handle; /* Windows mapping handle, unused on POSIX */
} NwMappedFile;

int  nw_map_file_ro(const char *path, NwMappedFile *out);
void nw_unmap_file_ro(NwMappedFile *mf);
int  nw_write_file_atomic(const char *path, const uint8_t *data, size_t len);
int  nw_file_stat_info(const char *path, uint64_t *size_out, uint64_t *mtime_out);
void nw_mkdir_p(const char *dir);
void nw_default_cache_dir(char *out, size_t cap);
void nw_malloc_trim(void);

/* ---------- Time, Sleep & CSPRNG ---------- */
uint64_t nw_monotonic_ms(void);
uint64_t nw_monotonic_ns(void);
uint64_t nw_realtime_ns(void);
void     nw_sleep_ms(uint32_t ms);
int      nw_random_bytes(uint8_t *dst, size_t len);

/* ---------- Threads, Mutex & CondVar ---------- */
typedef struct NwMutex  NwMutex;
typedef struct NwCond   NwCond;
typedef struct NwThread NwThread;

NwMutex  *nw_mutex_create(void);
void      nw_mutex_destroy(NwMutex *m);
void      nw_mutex_lock(NwMutex *m);
void      nw_mutex_unlock(NwMutex *m);

NwCond   *nw_cond_create(void);
void      nw_cond_destroy(NwCond *c);
void      nw_cond_signal(NwCond *c);
void      nw_cond_broadcast(NwCond *c);
void      nw_cond_wait(NwCond *c, NwMutex *m);
void      nw_cond_timedwait_ms(NwCond *c, NwMutex *m, uint32_t ms);

typedef void (*NwThreadFn)(void *arg);
NwThread *nw_thread_create(NwThreadFn fn, void *arg);
void      nw_thread_join(NwThread *t);

#endif /* NANOWASM_PLATFORM_H */
