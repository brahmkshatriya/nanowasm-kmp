#if !defined(_WIN32)
#define _GNU_SOURCE
#endif

#include "nw_platform.h"

#include <errno.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#if NW_OS_WINDOWS

#define WIN32_LEAN_AND_MEAN
#include <windows.h>
#include <bcrypt.h>
#include <direct.h>
#include <io.h>
#include <process.h>
#include <sys/stat.h>

size_t nw_os_page_size(void) {
    SYSTEM_INFO si;
    GetSystemInfo(&si);
    return si.dwPageSize ? (size_t)si.dwPageSize : 4096u;
}

void *nw_vmem_reserve(size_t size) {
    return VirtualAlloc(NULL, size, MEM_RESERVE, PAGE_NOACCESS);
}

int nw_vmem_commit_rw(void *addr, size_t size) {
    if (size == 0) return 1;
    return VirtualAlloc(addr, size, MEM_COMMIT, PAGE_READWRITE) != NULL ? 1 : 0;
}

void nw_vmem_decommit(void *addr, size_t size) {
    if (!addr || size == 0) return;
    VirtualFree(addr, size, MEM_DECOMMIT);
}

void nw_vmem_dontneed(void *addr, size_t size) {
    (void)addr;
    (void)size;
}

void nw_vmem_release(void *base, size_t size) {
    (void)size;
    if (base) VirtualFree(base, 0, MEM_RELEASE);
}

void *nw_vmem_alloc_rw(size_t size) {
    return VirtualAlloc(NULL, size, MEM_RESERVE | MEM_COMMIT, PAGE_READWRITE);
}

void nw_vmem_free_rw(void *base, size_t size) {
    (void)size;
    if (base) VirtualFree(base, 0, MEM_RELEASE);
}

static void nw_jit_align_range(void *addr, size_t size, void **out_start, size_t *out_len) {
    size_t page = nw_os_page_size();
    uintptr_t a = (uintptr_t)addr;
    uintptr_t start = a & ~(uintptr_t)(page - 1u);
    uintptr_t end = (a + size + page - 1u) & ~(uintptr_t)(page - 1u);
    *out_start = (void *)start;
    *out_len = (size_t)(end - start);
}

void *nw_jit_vmem_reserve(size_t size) {
    return VirtualAlloc(NULL, size, MEM_RESERVE, PAGE_NOACCESS);
}

int nw_jit_vmem_commit(void *base, size_t offset, size_t size) {
    if (size == 0) return 1;
    return VirtualAlloc((uint8_t *)base + offset, size, MEM_COMMIT, PAGE_READWRITE) != NULL ? 1 : 0;
}

void nw_jit_vmem_decommit(void *base, size_t offset, size_t size) {
    if (!base || size == 0) return;
    VirtualFree((uint8_t *)base + offset, size, MEM_DECOMMIT);
}

void nw_jit_vmem_release(void *base, size_t size) {
    (void)size;
    if (base) VirtualFree(base, 0, MEM_RELEASE);
}

int nw_jit_write_begin(void *addr, size_t size) {
    if (!addr || size == 0) return 1;
    void *start = NULL;
    size_t len = 0;
    nw_jit_align_range(addr, size, &start, &len);
    DWORD old_prot = 0;
    return VirtualProtect(start, len, PAGE_READWRITE, &old_prot) != 0 ? 1 : 0;
}

int nw_jit_write_end(void *addr, size_t size) {
    if (!addr || size == 0) return 1;
    void *start = NULL;
    size_t len = 0;
    nw_jit_align_range(addr, size, &start, &len);
    DWORD old_prot = 0;
    return VirtualProtect(start, len, PAGE_EXECUTE_READ, &old_prot) != 0 ? 1 : 0;
}

void nw_jit_flush_icache(void *addr, size_t size) {
    if (addr && size > 0) FlushInstructionCache(GetCurrentProcess(), addr, size);
}

int nw_map_file_ro(const char *path, NwMappedFile *out) {
    memset(out, 0, sizeof(*out));
    HANDLE fh = CreateFileA(path, GENERIC_READ, FILE_SHARE_READ | FILE_SHARE_DELETE,
                            NULL, OPEN_EXISTING, FILE_ATTRIBUTE_NORMAL, NULL);
    if (fh == INVALID_HANDLE_VALUE) return 0;
    LARGE_INTEGER sz;
    if (!GetFileSizeEx(fh, &sz) || sz.QuadPart <= 0) {
        CloseHandle(fh);
        return 0;
    }
    HANDLE mh = CreateFileMappingA(fh, NULL, PAGE_READONLY, 0, 0, NULL);
    CloseHandle(fh);
    if (!mh) return 0;
    void *view = MapViewOfFile(mh, FILE_MAP_READ, 0, 0, 0);
    if (!view) {
        CloseHandle(mh);
        return 0;
    }
    out->data = (const uint8_t *)view;
    out->len = (size_t)sz.QuadPart;
    out->os_handle = (void *)mh;
    return 1;
}

void nw_unmap_file_ro(NwMappedFile *mf) {
    if (!mf) return;
    if (mf->data) UnmapViewOfFile(mf->data);
    if (mf->os_handle) CloseHandle((HANDLE)mf->os_handle);
    memset(mf, 0, sizeof(*mf));
}

int nw_write_file_atomic(const char *path, const uint8_t *data, size_t len) {
    char tmp[768];
    snprintf(tmp, sizeof(tmp), "%s.tmp.%lu", path, (unsigned long)GetCurrentProcessId());
    HANDLE fh = CreateFileA(tmp, GENERIC_WRITE, 0, NULL, CREATE_ALWAYS, FILE_ATTRIBUTE_NORMAL, NULL);
    if (fh == INVALID_HANDLE_VALUE) return 0;
    size_t wr = 0;
    int ok = 1;
    while (wr < len) {
        DWORD chunk = (len - wr) > 0x40000000u ? 0x40000000u : (DWORD)(len - wr);
        DWORD wrote = 0;
        if (!WriteFile(fh, data + wr, chunk, &wrote, NULL) || wrote == 0) { ok = 0; break; }
        wr += (size_t)wrote;
    }
    CloseHandle(fh);
    if (ok) {
        if (!MoveFileExA(tmp, path, MOVEFILE_REPLACE_EXISTING)) {
            DeleteFileA(tmp);
            ok = 0;
        }
    } else {
        DeleteFileA(tmp);
    }
    return ok;
}

int nw_file_stat_info(const char *path, uint64_t *size_out, uint64_t *mtime_out) {
    WIN32_FILE_ATTRIBUTE_DATA fad;
    if (!GetFileAttributesExA(path, GetFileExInfoStandard, &fad)) return 0;
    if (size_out) *size_out = ((uint64_t)fad.nFileSizeHigh << 32) | fad.nFileSizeLow;
    if (mtime_out) *mtime_out = ((uint64_t)fad.ftLastWriteTime.dwHighDateTime << 32) | fad.ftLastWriteTime.dwLowDateTime;
    return 1;
}

void nw_mkdir_p(const char *dir) {
    if (!dir || !dir[0]) return;
    char buf[768];
    snprintf(buf, sizeof(buf), "%s", dir);
    for (char *p = buf + 1; *p; p++) {
        if (*p == '/' || *p == '\\') {
            char saved = *p;
            *p = '\0';
            _mkdir(buf);
            *p = saved;
        }
    }
    _mkdir(buf);
}

void nw_default_cache_dir(char *out, size_t cap) {
    const char *base = getenv("LOCALAPPDATA");
    if (!base || !base[0]) base = getenv("TEMP");
    if (!base || !base[0]) base = ".";
    snprintf(out, cap, "%s\\nanowasm", base);
}

void nw_malloc_trim(void) {}

uint64_t nw_monotonic_ms(void) {
    return (uint64_t)GetTickCount64();
}

uint64_t nw_monotonic_ns(void) {
    static LARGE_INTEGER freq = {0};
    if (freq.QuadPart == 0) QueryPerformanceFrequency(&freq);
    LARGE_INTEGER cnt;
    QueryPerformanceCounter(&cnt);
    if (freq.QuadPart == 0) return nw_monotonic_ms() * 1000000ULL;
    uint64_t sec = (uint64_t)(cnt.QuadPart / freq.QuadPart);
    uint64_t rem = (uint64_t)(cnt.QuadPart % freq.QuadPart);
    return sec * 1000000000ULL + (rem * 1000000000ULL) / (uint64_t)freq.QuadPart;
}

uint64_t nw_realtime_ns(void) {
    FILETIME ft;
    GetSystemTimeAsFileTime(&ft);
    uint64_t t100 = ((uint64_t)ft.dwHighDateTime << 32) | ft.dwLowDateTime;
    const uint64_t epoch_diff = 116444736000000000ULL;
    if (t100 < epoch_diff) return 0;
    return (t100 - epoch_diff) * 100ULL;
}

void nw_sleep_ms(uint32_t ms) {
    Sleep(ms);
}

int nw_random_bytes(uint8_t *dst, size_t len) {
    if (len == 0) return 1;
    NTSTATUS st = BCryptGenRandom(NULL, (PUCHAR)dst, (ULONG)len, BCRYPT_USE_SYSTEM_PREFERRED_RNG);
    return st == 0 ? 1 : 0;
}

struct NwMutex { CRITICAL_SECTION cs; };
struct NwCond  { CONDITION_VARIABLE cv; };
struct NwThread {
    HANDLE     handle;
    NwThreadFn fn;
    void      *arg;
};

NwMutex *nw_mutex_create(void) {
    NwMutex *m = (NwMutex *)calloc(1, sizeof(NwMutex));
    if (m) InitializeCriticalSection(&m->cs);
    return m;
}
void nw_mutex_destroy(NwMutex *m) {
    if (!m) return;
    DeleteCriticalSection(&m->cs);
    free(m);
}
void nw_mutex_lock(NwMutex *m)   { EnterCriticalSection(&m->cs); }
void nw_mutex_unlock(NwMutex *m) { LeaveCriticalSection(&m->cs); }

NwCond *nw_cond_create(void) {
    NwCond *c = (NwCond *)calloc(1, sizeof(NwCond));
    if (c) InitializeConditionVariable(&c->cv);
    return c;
}
void nw_cond_destroy(NwCond *c) { free(c); }
void nw_cond_signal(NwCond *c) { WakeConditionVariable(&c->cv); }
void nw_cond_broadcast(NwCond *c) { WakeAllConditionVariable(&c->cv); }
void nw_cond_wait(NwCond *c, NwMutex *m) { SleepConditionVariableCS(&c->cv, &m->cs, INFINITE); }
void nw_cond_timedwait_ms(NwCond *c, NwMutex *m, uint32_t ms) { SleepConditionVariableCS(&c->cv, &m->cs, (DWORD)ms); }

static unsigned __stdcall win_thread_entry(void *raw) {
    NwThread *t = (NwThread *)raw;
    t->fn(t->arg);
    return 0;
}

NwThread *nw_thread_create(NwThreadFn fn, void *arg) {
    NwThread *t = (NwThread *)calloc(1, sizeof(NwThread));
    if (!t) return NULL;
    t->fn = fn;
    t->arg = arg;
    uintptr_t h = _beginthreadex(NULL, 0, win_thread_entry, t, 0, NULL);
    if (!h) { free(t); return NULL; }
    t->handle = (HANDLE)h;
    return t;
}

void nw_thread_join(NwThread *t) {
    if (!t) return;
    if (t->handle) {
        WaitForSingleObject(t->handle, INFINITE);
        CloseHandle(t->handle);
    }
    free(t);
}

#else /* POSIX (Linux, Android, macOS, iOS) */

#include <fcntl.h>
#include <pthread.h>
#include <sys/mman.h>
#include <sys/stat.h>
#include <time.h>
#include <unistd.h>
#if defined(__linux__) && defined(__GLIBC__)
#include <malloc.h>
#endif
#if defined(__APPLE__)
#include <libkern/OSCacheControl.h>
#endif

#ifndef MAP_NORESERVE
#define MAP_NORESERVE 0
#endif

size_t nw_os_page_size(void) {
    long p = sysconf(_SC_PAGESIZE);
    return p > 0 ? (size_t)p : 4096u;
}

void *nw_vmem_reserve(size_t size) {
    void *p = mmap(NULL, size, PROT_NONE, MAP_PRIVATE | MAP_ANONYMOUS | MAP_NORESERVE, -1, 0);
    return p == MAP_FAILED ? NULL : p;
}

int nw_vmem_commit_rw(void *addr, size_t size) {
    if (size == 0) return 1;
    return mprotect(addr, size, PROT_READ | PROT_WRITE) == 0 ? 1 : 0;
}

void nw_vmem_decommit(void *addr, size_t size) {
    if (!addr || size == 0) return;
    madvise(addr, size, MADV_DONTNEED);
    mprotect(addr, size, PROT_NONE);
}

void nw_vmem_dontneed(void *addr, size_t size) {
    if (!addr || size == 0) return;
    madvise(addr, size, MADV_DONTNEED);
}

void nw_vmem_release(void *base, size_t size) {
    if (base && size > 0) munmap(base, size);
}

void *nw_vmem_alloc_rw(size_t size) {
    void *p = mmap(NULL, size, PROT_READ | PROT_WRITE, MAP_PRIVATE | MAP_ANONYMOUS, -1, 0);
    return p == MAP_FAILED ? NULL : p;
}

void nw_vmem_free_rw(void *base, size_t size) {
    if (base && size > 0) munmap(base, size);
}

void *nw_jit_vmem_reserve(size_t size) {
#if defined(__APPLE__) && !defined(TARGET_OS_IPHONE)
    void *p = mmap(NULL, size, PROT_READ | PROT_WRITE | PROT_EXEC,
                   MAP_PRIVATE | MAP_ANONYMOUS | MAP_JIT, -1, 0);
    return p == MAP_FAILED ? NULL : p;
#elif defined(__APPLE__) && defined(TARGET_OS_IPHONE) && !TARGET_OS_IPHONE
    void *p = mmap(NULL, size, PROT_READ | PROT_WRITE | PROT_EXEC,
                   MAP_PRIVATE | MAP_ANONYMOUS | MAP_JIT, -1, 0);
    return p == MAP_FAILED ? NULL : p;
#else
    void *p = mmap(NULL, size, PROT_NONE, MAP_PRIVATE | MAP_ANONYMOUS | MAP_NORESERVE, -1, 0);
    return p == MAP_FAILED ? NULL : p;
#endif
}

#if !defined(__APPLE__) || (defined(TARGET_OS_IPHONE) && TARGET_OS_IPHONE)
static void nw_jit_align_range(void *addr, size_t size, void **out_start, size_t *out_len) {
    size_t page = nw_os_page_size();
    uintptr_t a = (uintptr_t)addr;
    uintptr_t start = a & ~(uintptr_t)(page - 1u);
    uintptr_t end = (a + size + page - 1u) & ~(uintptr_t)(page - 1u);
    *out_start = (void *)start;
    *out_len = (size_t)(end - start);
}
#endif

int nw_jit_vmem_commit(void *base, size_t offset, size_t size) {
    if (size == 0) return 1;
#if defined(__APPLE__) && (!defined(TARGET_OS_IPHONE) || !TARGET_OS_IPHONE)
    (void)base;
    (void)offset;
    return 1; /* MAP_JIT pages are lazily demand-committed by XNU */
#else
    return mprotect((uint8_t *)base + offset, size, PROT_READ | PROT_WRITE) == 0 ? 1 : 0;
#endif
}

void nw_jit_vmem_decommit(void *base, size_t offset, size_t size) {
    if (!base || size == 0) return;
#if defined(__APPLE__) && (!defined(TARGET_OS_IPHONE) || !TARGET_OS_IPHONE)
    madvise((uint8_t *)base + offset, size, MADV_DONTNEED);
#else
    madvise((uint8_t *)base + offset, size, MADV_DONTNEED);
    mprotect((uint8_t *)base + offset, size, PROT_NONE);
#endif
}

void nw_jit_vmem_release(void *base, size_t size) {
    if (base && size > 0) munmap(base, size);
}

int nw_jit_write_begin(void *addr, size_t size) {
    if (!addr || size == 0) return 1;
#if defined(__APPLE__) && (!defined(TARGET_OS_IPHONE) || !TARGET_OS_IPHONE)
    (void)addr;
    (void)size;
#if defined(__aarch64__)
    pthread_jit_write_protect_np(0);
#endif
    return 1;
#else
    void *start = NULL;
    size_t len = 0;
    nw_jit_align_range(addr, size, &start, &len);
    return mprotect(start, len, PROT_READ | PROT_WRITE) == 0 ? 1 : 0;
#endif
}

int nw_jit_write_end(void *addr, size_t size) {
    if (!addr || size == 0) return 1;
#if defined(__APPLE__) && (!defined(TARGET_OS_IPHONE) || !TARGET_OS_IPHONE)
    (void)addr;
    (void)size;
#if defined(__aarch64__)
    pthread_jit_write_protect_np(1);
#endif
    return 1;
#else
    void *start = NULL;
    size_t len = 0;
    nw_jit_align_range(addr, size, &start, &len);
    return mprotect(start, len, PROT_READ | PROT_EXEC) == 0 ? 1 : 0;
#endif
}

void nw_jit_flush_icache(void *addr, size_t size) {
    if (!addr || size == 0) return;
#if defined(__APPLE__)
    sys_icache_invalidate(addr, size);
#elif defined(__aarch64__) || defined(__arm__) || defined(__riscv)
    __builtin___clear_cache((char *)addr, (char *)addr + size);
#endif
}

int nw_map_file_ro(const char *path, NwMappedFile *out) {
    memset(out, 0, sizeof(*out));
    int fd = open(path, O_RDONLY | O_CLOEXEC);
    if (fd < 0) return 0;
    struct stat st;
    if (fstat(fd, &st) != 0 || st.st_size <= 0 || (uint64_t)st.st_size > (uint64_t)SIZE_MAX) {
        close(fd);
        return 0;
    }
    void *p = mmap(NULL, (size_t)st.st_size, PROT_READ, MAP_PRIVATE, fd, 0);
    close(fd);
    if (p == MAP_FAILED) return 0;
    out->data = (const uint8_t *)p;
    out->len = (size_t)st.st_size;
    return 1;
}

void nw_unmap_file_ro(NwMappedFile *mf) {
    if (!mf) return;
    if (mf->data && mf->len > 0) munmap((void *)mf->data, mf->len);
    memset(mf, 0, sizeof(*mf));
}

int nw_write_file_atomic(const char *path, const uint8_t *data, size_t len) {
    char tmp[768];
    snprintf(tmp, sizeof(tmp), "%s.tmp.%ld", path, (long)getpid());
    int fd = open(tmp, O_WRONLY | O_CREAT | O_TRUNC | O_CLOEXEC, 0600);
    if (fd < 0) return 0;
    size_t wr = 0;
    while (wr < len) {
        ssize_t n = write(fd, data + wr, len - wr);
        if (n < 0 && errno == EINTR) continue;
        if (n <= 0) break;
        wr += (size_t)n;
    }
    int ok = (wr == len) && (close(fd) == 0);
    if (ok) {
        if (rename(tmp, path) != 0) {
            unlink(tmp);
            ok = 0;
        }
    } else {
        unlink(tmp);
    }
    return ok;
}

int nw_file_stat_info(const char *path, uint64_t *size_out, uint64_t *mtime_out) {
    struct stat st;
    if (stat(path, &st) != 0) return 0;
    if (size_out) *size_out = (uint64_t)st.st_size;
    if (mtime_out) *mtime_out = (uint64_t)st.st_mtime;
    return 1;
}

void nw_mkdir_p(const char *dir) {
    if (!dir || !dir[0]) return;
    char buf[768];
    snprintf(buf, sizeof(buf), "%s", dir);
    for (char *p = buf + 1; *p; p++) {
        if (*p == '/') {
            *p = '\0';
            mkdir(buf, 0700);
            *p = '/';
        }
    }
    mkdir(buf, 0700);
}

void nw_default_cache_dir(char *out, size_t cap) {
    const char *xdg = getenv("XDG_CACHE_HOME");
    if (xdg && xdg[0] == '/') {
        snprintf(out, cap, "%s/nanowasm", xdg);
        return;
    }
    const char *home = getenv("HOME");
    if (home && home[0] == '/') {
        snprintf(out, cap, "%s/.cache/nanowasm", home);
        return;
    }
    const char *tmp = getenv("TMPDIR");
    if (tmp && tmp[0] == '/') {
        snprintf(out, cap, "%s/nanowasm-cache", tmp);
        return;
    }
    snprintf(out, cap, "/tmp/nanowasm-cache");
}

void nw_malloc_trim(void) {
#if defined(__linux__) && defined(__GLIBC__)
    malloc_trim(0);
#endif
}

uint64_t nw_monotonic_ms(void) {
    struct timespec ts;
    clock_gettime(CLOCK_MONOTONIC, &ts);
    return (uint64_t)ts.tv_sec * 1000ULL + (uint64_t)(ts.tv_nsec / 1000000L);
}

uint64_t nw_monotonic_ns(void) {
    struct timespec ts;
    clock_gettime(CLOCK_MONOTONIC, &ts);
    return (uint64_t)ts.tv_sec * 1000000000ULL + (uint64_t)ts.tv_nsec;
}

uint64_t nw_realtime_ns(void) {
    struct timespec ts;
    clock_gettime(CLOCK_REALTIME, &ts);
    return (uint64_t)ts.tv_sec * 1000000000ULL + (uint64_t)ts.tv_nsec;
}

void nw_sleep_ms(uint32_t ms) {
    struct timespec req;
    req.tv_sec = (time_t)(ms / 1000u);
    req.tv_nsec = (long)(ms % 1000u) * 1000000L;
    while (nanosleep(&req, &req) != 0 && errno == EINTR) {}
}

int nw_random_bytes(uint8_t *dst, size_t len) {
    if (len == 0) return 1;
#if defined(__APPLE__)
    arc4random_buf(dst, len);
    return 1;
#else
    int fd = open("/dev/urandom", O_RDONLY | O_CLOEXEC);
    if (fd < 0) return 0;
    size_t got = 0;
    while (got < len) {
        ssize_t n = read(fd, dst + got, len - got);
        if (n < 0 && errno == EINTR) continue;
        if (n <= 0) { close(fd); return 0; }
        got += (size_t)n;
    }
    close(fd);
    return 1;
#endif
}

struct NwMutex { pthread_mutex_t mu; };
struct NwCond  { pthread_cond_t  cv; };
struct NwThread {
    pthread_t  thr;
    NwThreadFn fn;
    void      *arg;
};

NwMutex *nw_mutex_create(void) {
    NwMutex *m = (NwMutex *)calloc(1, sizeof(NwMutex));
    if (m) pthread_mutex_init(&m->mu, NULL);
    return m;
}
void nw_mutex_destroy(NwMutex *m) {
    if (!m) return;
    pthread_mutex_destroy(&m->mu);
    free(m);
}
void nw_mutex_lock(NwMutex *m)   { pthread_mutex_lock(&m->mu); }
void nw_mutex_unlock(NwMutex *m) { pthread_mutex_unlock(&m->mu); }

NwCond *nw_cond_create(void) {
    NwCond *c = (NwCond *)calloc(1, sizeof(NwCond));
    if (!c) return NULL;
#if defined(__APPLE__)
    pthread_cond_init(&c->cv, NULL);
#else
    pthread_condattr_t attr;
    if (pthread_condattr_init(&attr) == 0) {
        if (pthread_condattr_setclock(&attr, CLOCK_MONOTONIC) == 0 &&
            pthread_cond_init(&c->cv, &attr) == 0) {
            pthread_condattr_destroy(&attr);
            return c;
        }
        pthread_condattr_destroy(&attr);
    }
    pthread_cond_init(&c->cv, NULL);
#endif
    return c;
}
void nw_cond_destroy(NwCond *c) {
    if (!c) return;
    pthread_cond_destroy(&c->cv);
    free(c);
}
void nw_cond_signal(NwCond *c)    { pthread_cond_signal(&c->cv); }
void nw_cond_broadcast(NwCond *c) { pthread_cond_broadcast(&c->cv); }
void nw_cond_wait(NwCond *c, NwMutex *m) { pthread_cond_wait(&c->cv, &m->mu); }

void nw_cond_timedwait_ms(NwCond *c, NwMutex *m, uint32_t ms) {
#if defined(__APPLE__)
    struct timespec rel;
    rel.tv_sec = (time_t)(ms / 1000u);
    rel.tv_nsec = (long)(ms % 1000u) * 1000000L;
    pthread_cond_timedwait_relative_np(&c->cv, &m->mu, &rel);
#else
    struct timespec ts;
    clock_gettime(CLOCK_MONOTONIC, &ts);
    ts.tv_sec += (time_t)(ms / 1000u);
    ts.tv_nsec += (long)(ms % 1000u) * 1000000L;
    if (ts.tv_nsec >= 1000000000L) {
        ts.tv_sec += 1;
        ts.tv_nsec -= 1000000000L;
    }
    pthread_cond_timedwait(&c->cv, &m->mu, &ts);
#endif
}

static void *posix_thread_entry(void *raw) {
    NwThread *t = (NwThread *)raw;
    t->fn(t->arg);
    return NULL;
}

NwThread *nw_thread_create(NwThreadFn fn, void *arg) {
    NwThread *t = (NwThread *)calloc(1, sizeof(NwThread));
    if (!t) return NULL;
    t->fn = fn;
    t->arg = arg;
    if (pthread_create(&t->thr, NULL, posix_thread_entry, t) != 0) {
        free(t);
        return NULL;
    }
    return t;
}

void nw_thread_join(NwThread *t) {
    if (!t) return;
    pthread_join(t->thr, NULL);
    free(t);
}

#endif /* NW_OS_WINDOWS */
