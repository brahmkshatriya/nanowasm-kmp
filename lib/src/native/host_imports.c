#if !defined(_WIN32)
#define _GNU_SOURCE
#endif

#include "nanowasm.h"

#include <errno.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#if NW_OS_WINDOWS
#define WIN32_LEAN_AND_MEAN
#include <windows.h>
#include <direct.h>
#include <fcntl.h>
#include <io.h>
#include <sys/stat.h>
#else
#include <dirent.h>
#include <fcntl.h>
#include <sys/stat.h>
#include <time.h>
#include <unistd.h>
#endif

/* ============================================================================
 * Cross-Platform Sandboxed WASI Preview-1 + ktor_wasi HTTP + Consumer Host API
 * ============================================================================ */

#define WASI_ESUCCESS    0
#define WASI_E2BIG       1
#define WASI_EACCES      2
#define WASI_EBADF       8
#define WASI_EEXIST     20
#define WASI_EFAULT     21
#define WASI_EFBIG      22
#define WASI_EINVAL     28
#define WASI_EIO        29
#define WASI_EISDIR     31
#define WASI_ENOENT     44
#define WASI_ENOSPC     51
#define WASI_ENOSYS     52
#define WASI_ENOTDIR    54
#define WASI_ENOTEMPTY  55
#define WASI_ENOTCAPABLE 76

#define WASI_PREOPEN_FD       3
#define WASI_FIRST_DYNAMIC_FD 4
#define WASI_MAX_FDS          128

typedef struct {
    int host_fd;
    int used;
    int is_dir;
    int readable;
    int writable;
} WasiFd;

struct NwWasiState {
    char    *guest_path;
    char    *backing_path;
    int      read_only;
    int      root_fd; /* POSIX root dir fd, or 1 on Windows when backing_path active */
    uint64_t output_bytes;
    uint64_t max_bytes;
    uint64_t max_file_bytes;
    int32_t  max_entries;
    WasiFd   fds[WASI_MAX_FDS];
};

#define NW_HTTP_FREE     0
#define NW_HTTP_CREATED  1
#define NW_HTTP_INFLIGHT 2
#define NW_HTTP_DONE_OK  3
#define NW_HTTP_DONE_ERR 4

typedef struct {
    int      state;
    int      delivered;
    uint8_t *req_meta;
    size_t   req_meta_len;
    uint8_t *req_body;
    size_t   req_body_len;
    size_t   req_body_off;
    uint8_t *resp_meta;
    size_t   resp_meta_len;
    uint8_t *resp_body;
    size_t   resp_body_len;
    size_t   resp_body_off;
} NwHttpSlot;

struct NwHttpState {
    NwHttpHandler handler;
    NwHttpSlot    slots[NW_MAX_HTTP_SLOTS];
};

static char *nw_strdup_s(const char *s) {
    if (!s) return NULL;
    size_t n = strlen(s) + 1u;
    char *c = (char *)malloc(n);
    if (c) memcpy(c, s, n);
    return c;
}

static uint16_t errno_to_wasi(int e) {
    switch (e) {
        case 0: return WASI_ESUCCESS;
        case EACCES: case EPERM: return WASI_EACCES;
        case EBADF: return WASI_EBADF;
        case EEXIST: return WASI_EEXIST;
        case EFAULT: return WASI_EFAULT;
        case EFBIG: return WASI_EFBIG;
        case EINVAL: return WASI_EINVAL;
        case EISDIR: return WASI_EISDIR;
        case ENOENT: return WASI_ENOENT;
        case ENOSPC: return WASI_ENOSPC;
        case ENOSYS: return WASI_ENOSYS;
        case ENOTDIR: return WASI_ENOTDIR;
        case ENOTEMPTY: return WASI_ENOTEMPTY;
        default: return WASI_EIO;
    }
}

static inline uint32_t mem_u32(const uint8_t *p) { uint32_t v; memcpy(&v, p, 4); return v; }
static inline uint64_t mem_u64(const uint8_t *p) { uint64_t v; memcpy(&v, p, 8); return v; }
static inline void put_u32(uint8_t *p, uint32_t v) { memcpy(p, &v, 4); }
static inline void put_u64(uint8_t *p, uint64_t v) { memcpy(p, &v, 8); }

static uint8_t *mem_ptr(NwVM *vm, uint32_t off, size_t len) {
    if (!vm->has_memory || (uint64_t)off + len > vm->mem_size) return NULL;
    return vm->mem_base + off;
}

#if !NW_OS_WINDOWS
static int path_part_safe(const char *s) {
    if (s[0] == '\0' || strcmp(s, ".") == 0 || strcmp(s, "..") == 0) return 0;
    for (const char *p = s; *p; p++) {
        if (*p == '\\' || *p == ':') return 0;
    }
    return 1;
}
#endif

static uint16_t copy_guest_path(NwVM *vm, uint32_t ptr, uint32_t len, char **out) {
    if (len == 0 || len > 4096) return WASI_EINVAL;
    const uint8_t *src = mem_ptr(vm, ptr, len);
    if (!src) return WASI_EFAULT;
    if (src[len - 1] == 0) len--;
    if (len == 0) return WASI_EINVAL;
    if (src[0] == '/' || src[0] == '\\') return WASI_ENOTCAPABLE;
    char *p = (char *)malloc(len + 1u);
    if (!p) return WASI_EIO;
    for (uint32_t i = 0; i < len; i++) {
        if (src[i] == 0 || src[i] == '\\' || src[i] == ':') { free(p); return WASI_ENOTCAPABLE; }
        p[i] = (char)src[i];
    }
    p[len] = '\0';

    /* Validate every segment */
    const char *cur = p;
    while (*cur) {
        const char *slash = strchr(cur, '/');
        size_t slen = slash ? (size_t)(slash - cur) : strlen(cur);
        if (slen == 0 || (slen == 1 && cur[0] == '.') || (slen == 2 && cur[0] == '.' && cur[1] == '.')) {
            free(p);
            return WASI_ENOTCAPABLE;
        }
        cur = slash ? slash + 1 : cur + slen;
    }
    *out = p;
    return WASI_ESUCCESS;
}

static WasiFd *lookup_fd(NwWasiState *ws, int fd) {
    if (!ws || fd < 0 || fd >= WASI_MAX_FDS || !ws->fds[fd].used) return NULL;
    return &ws->fds[fd];
}

/* ---------- Platform FS Helpers ---------- */

#if !NW_OS_WINDOWS

static uint64_t ts_ns(const struct timespec *ts) {
    return (uint64_t)ts->tv_sec * 1000000000ULL + (uint64_t)ts->tv_nsec;
}

static uint16_t open_parent_dir(NwWasiState *ws, char *path, int *parent_out, char **leaf_out) {
    if (!ws || ws->root_fd < 0) return WASI_EBADF;
    int cur = dup(ws->root_fd);
    if (cur < 0) return errno_to_wasi(errno);
    char *last = strrchr(path, '/');
    char *leaf = path;
    if (last) {
        *last = '\0';
        leaf = last + 1;
        char *save = NULL;
        for (char *part = strtok_r(path, "/", &save); part; part = strtok_r(NULL, "/", &save)) {
            int nx = openat(cur, part, O_RDONLY | O_DIRECTORY | O_CLOEXEC | O_NOFOLLOW);
            if (nx < 0) { uint16_t e = errno_to_wasi(errno); close(cur); return e; }
            close(cur);
            cur = nx;
        }
    }
    if (!path_part_safe(leaf)) { close(cur); return WASI_ENOTCAPABLE; }
    *parent_out = cur;
    *leaf_out = leaf;
    return WASI_ESUCCESS;
}

#else

static uint16_t win_build_contained_path(NwWasiState *ws, const char *rel, char *full_out, size_t cap) {
    if (!ws || ws->root_fd < 0 || !ws->backing_path) return WASI_EBADF;
    int n = snprintf(full_out, cap, "%s\\%s", ws->backing_path, rel);
    if (n <= 0 || (size_t)n >= cap) return WASI_E2BIG;
    for (char *p = full_out; *p; p++) {
        if (*p == '/') *p = '\\';
    }
    /* Reject reparse points/symlinks along existing path */
    DWORD attr = GetFileAttributesA(full_out);
    if (attr != INVALID_FILE_ATTRIBUTES && (attr & FILE_ATTRIBUTE_REPARSE_POINT)) {
        return WASI_ENOTCAPABLE;
    }
    return WASI_ESUCCESS;
}

#endif

/* ---------- WASI Preview-1 Implementations ---------- */

static int32_t h_clock_time_get(NwVM *vm, const uint64_t *a) {
    uint8_t *out = mem_ptr(vm, (uint32_t)a[2], 8);
    if (!out) return WASI_EFAULT;
    uint64_t ns = 0;
    switch ((int32_t)a[0]) {
        case 0: ns = nw_realtime_ns(); break;
        case 1: case 2: case 3: ns = nw_monotonic_ns(); break;
        default: return WASI_EINVAL;
    }
    put_u64(out, ns);
    return WASI_ESUCCESS;
}

static int32_t h_random_get(NwVM *vm, const uint64_t *a) {
    uint32_t ptr = (uint32_t)a[0], len = (uint32_t)a[1];
    if (vm->limits.max_host_call_bytes > 0 && len > vm->limits.max_host_call_bytes) return WASI_E2BIG;
    uint8_t *dst = mem_ptr(vm, ptr, len);
    if (!dst) return WASI_EFAULT;
    return nw_random_bytes(dst, len) ? WASI_ESUCCESS : WASI_EIO;
}

static int32_t h_fd_prestat_get(NwVM *vm, const uint64_t *a) {
    NwWasiState *ws = vm->wasi;
    if ((int32_t)a[0] != WASI_PREOPEN_FD || !ws || ws->root_fd < 0) return WASI_EBADF;
    uint8_t *dst = mem_ptr(vm, (uint32_t)a[1], 8);
    if (!dst) return WASI_EFAULT;
    memset(dst, 0, 8);
    put_u32(dst + 4, (uint32_t)strlen(ws->guest_path));
    return WASI_ESUCCESS;
}

static int32_t h_fd_prestat_dir_name(NwVM *vm, const uint64_t *a) {
    NwWasiState *ws = vm->wasi;
    if ((int32_t)a[0] != WASI_PREOPEN_FD || !ws || ws->root_fd < 0) return WASI_EBADF;
    size_t need = strlen(ws->guest_path);
    if ((uint32_t)a[2] < need) return WASI_EINVAL;
    uint8_t *dst = mem_ptr(vm, (uint32_t)a[1], need);
    if (!dst) return WASI_EFAULT;
    memcpy(dst, ws->guest_path, need);
    return WASI_ESUCCESS;
}

static int32_t h_fd_close(NwVM *vm, const uint64_t *a) {
    int fd = (int32_t)a[0];
    if (fd < WASI_FIRST_DYNAMIC_FD) return WASI_EBADF;
    WasiFd *e = lookup_fd(vm->wasi, fd);
    if (!e) return WASI_EBADF;
#if NW_OS_WINDOWS
    if (e->host_fd >= 0) _close(e->host_fd);
#else
    if (e->host_fd >= 0) close(e->host_fd);
#endif
    memset(e, 0, sizeof(*e));
    e->host_fd = -1;
    return WASI_ESUCCESS;
}

static int32_t h_fd_sync(NwVM *vm, const uint64_t *a) {
    WasiFd *e = lookup_fd(vm->wasi, (int32_t)a[0]);
    if (!e) return WASI_EBADF;
#if NW_OS_WINDOWS
    return _commit(e->host_fd) == 0 ? WASI_ESUCCESS : errno_to_wasi(errno);
#else
    return fsync(e->host_fd) == 0 ? WASI_ESUCCESS : errno_to_wasi(errno);
#endif
}

static int32_t h_fd_read(NwVM *vm, const uint64_t *a) {
    int gfd = (int32_t)a[0];
    uint32_t iovs = (uint32_t)a[1], n_iovs = (uint32_t)a[2], nread_p = (uint32_t)a[3];
    if (n_iovs > 1024) return WASI_E2BIG;
    uint8_t *nr = mem_ptr(vm, nread_p, 4);
    uint8_t *iv = mem_ptr(vm, iovs, (size_t)n_iovs * 8u);
    if (!nr || !iv) return WASI_EFAULT;
    if (gfd == 0) { put_u32(nr, 0); return WASI_ESUCCESS; }
    WasiFd *e = lookup_fd(vm->wasi, gfd);
    if (!e || !e->readable || e->is_dir) return WASI_EBADF;
    uint32_t total = 0;
    for (uint32_t i = 0; i < n_iovs; i++) {
        uint32_t ptr = mem_u32(iv + i * 8u), len = mem_u32(iv + i * 8u + 4u);
        uint8_t *dst = mem_ptr(vm, ptr, len);
        if (!dst) return WASI_EFAULT;
#if NW_OS_WINDOWS
        int n = _read(e->host_fd, dst, len);
        if (n < 0) return errno_to_wasi(errno);
        total += (uint32_t)n;
        if ((uint32_t)n < len) break;
#else
        ssize_t n;
        do { n = read(e->host_fd, dst, len); } while (n < 0 && errno == EINTR);
        if (n < 0) return errno_to_wasi(errno);
        total += (uint32_t)n;
        if ((uint32_t)n < len) break;
#endif
    }
    put_u32(nr, total);
    return WASI_ESUCCESS;
}

static int32_t h_fd_write(NwVM *vm, const uint64_t *a) {
    int gfd = (int32_t)a[0];
    uint32_t iovs = (uint32_t)a[1], n_iovs = (uint32_t)a[2], nwr_p = (uint32_t)a[3];
    if (n_iovs > 1024) return WASI_E2BIG;
    uint8_t *nw = mem_ptr(vm, nwr_p, 4);
    uint8_t *iv = mem_ptr(vm, iovs, (size_t)n_iovs * 8u);
    if (!nw || !iv) return WASI_EFAULT;

    int is_out = (gfd == 1 || gfd == 2);
    int hfd = -1;
    if (is_out) {
        hfd = (gfd == 1) ? 1 : 2;
    } else {
        WasiFd *e = lookup_fd(vm->wasi, gfd);
        if (!e || !e->writable || e->is_dir) return WASI_EBADF;
        hfd = e->host_fd;
    }
    uint32_t total = 0;
    for (uint32_t i = 0; i < n_iovs; i++) {
        uint32_t ptr = mem_u32(iv + i * 8u), len = mem_u32(iv + i * 8u + 4u);
        const uint8_t *src = mem_ptr(vm, ptr, len);
        if (!src) return WASI_EFAULT;
        if (is_out) {
            if (vm->limits.max_output_bytes > 0 && vm->wasi->output_bytes + len > vm->limits.max_output_bytes) {
                return WASI_ENOTCAPABLE;
            }
            uint8_t tmp[1024];
            size_t off = 0;
            while (off < len) {
                size_t ch = (len - off > sizeof(tmp)) ? sizeof(tmp) : (len - off);
                for (size_t k = 0; k < ch; k++) {
                    uint8_t c = src[off + k];
                    tmp[k] = (c == '\n' || c == '\r' || c == '\t' || (c >= 0x20 && c != 0x7F)) ? c : '?';
                }
#if NW_OS_WINDOWS
                (void)_write(hfd, tmp, (unsigned int)ch);
#else
                ssize_t w = write(hfd, tmp, ch);
                (void)w;
#endif
                off += ch;
            }
            vm->wasi->output_bytes += len;
        } else {
            size_t off = 0;
            while (off < len) {
#if NW_OS_WINDOWS
                int w = _write(hfd, src + off, (unsigned int)(len - off));
                if (w < 0) return errno_to_wasi(errno);
                off += (size_t)w;
#else
                ssize_t w = write(hfd, src + off, len - off);
                if (w < 0 && errno == EINTR) continue;
                if (w < 0) return errno_to_wasi(errno);
                off += (size_t)w;
#endif
            }
        }
        total += len;
    }
    put_u32(nw, total);
    return WASI_ESUCCESS;
}

static int32_t h_path_open(NwVM *vm, const uint64_t *a) {
    NwWasiState *ws = vm->wasi;
    if ((int32_t)a[0] != WASI_PREOPEN_FD || !ws || ws->root_fd < 0) return WASI_EBADF;
    char *path = NULL;
    uint16_t st = copy_guest_path(vm, (uint32_t)a[2], (uint32_t)a[3], &path);
    if (st != WASI_ESUCCESS) return st;

    uint32_t oflags = (uint32_t)a[4];
    uint64_t rights = a[5];
    uint32_t fdflags = (uint32_t)a[7];
    int wr = ((rights & (1ULL << 6)) != 0) || ((oflags & (1u | 8u)) != 0);
    int rd = ((rights & (1ULL << 1)) != 0);
    if (ws->read_only && wr) { free(path); return WASI_ENOTCAPABLE; }

    int hfd = -1;
    int is_dir = 0;
#if NW_OS_WINDOWS
    char full[1024];
    st = win_build_contained_path(ws, path, full, sizeof(full));
    free(path);
    if (st != WASI_ESUCCESS) return st;
    if (oflags & 2u) return WASI_EISDIR;
    int fl = _O_BINARY | (rd && wr ? _O_RDWR : (wr ? _O_WRONLY : _O_RDONLY));
    if (oflags & 1u) fl |= _O_CREAT;
    if (oflags & 4u) fl |= _O_EXCL;
    if (oflags & 8u) fl |= _O_TRUNC;
    if (fdflags & 1u) fl |= _O_APPEND;
    hfd = _open(full, fl, _S_IREAD | _S_IWRITE);
    if (hfd < 0) return errno_to_wasi(errno);
#else
    int parent = -1; char *leaf = NULL;
    st = open_parent_dir(ws, path, &parent, &leaf);
    if (st != WASI_ESUCCESS) { free(path); return st; }
    int fl = O_CLOEXEC | O_NOFOLLOW | (rd && wr ? O_RDWR : (wr ? O_WRONLY : O_RDONLY));
    if (oflags & 1u) fl |= O_CREAT;
    if (oflags & 2u) fl |= O_DIRECTORY;
    if (oflags & 4u) fl |= O_EXCL;
    if (oflags & 8u) fl |= O_TRUNC;
    if (fdflags & 1u) fl |= O_APPEND;
    hfd = openat(parent, leaf, fl, 0600);
    int se = errno;
    close(parent); free(path);
    if (hfd < 0) return errno_to_wasi(se);
    struct stat sb;
    if (fstat(hfd, &sb) != 0 || (!S_ISREG(sb.st_mode) && !S_ISDIR(sb.st_mode))) {
        close(hfd); return WASI_ENOTCAPABLE;
    }
    is_dir = S_ISDIR(sb.st_mode);
#endif

    int gfd = -1;
    for (int i = WASI_FIRST_DYNAMIC_FD; i < WASI_MAX_FDS; i++) {
        if (!ws->fds[i].used) {
            ws->fds[i] = (WasiFd){ hfd, 1, is_dir, rd, wr };
            gfd = i;
            break;
        }
    }
    if (gfd < 0) {
#if NW_OS_WINDOWS
        _close(hfd);
#else
        close(hfd);
#endif
        return WASI_E2BIG;
    }
    uint8_t *out = mem_ptr(vm, (uint32_t)a[8], 4);
    if (!out) {
#if NW_OS_WINDOWS
        _close(hfd);
#else
        close(hfd);
#endif
        ws->fds[gfd].used = 0;
        return WASI_EFAULT;
    }
    put_u32(out, (uint32_t)gfd);
    return WASI_ESUCCESS;
}

static int32_t h_path_filestat_get(NwVM *vm, const uint64_t *a) {
    NwWasiState *ws = vm->wasi;
    if ((int32_t)a[0] != WASI_PREOPEN_FD || !ws || ws->root_fd < 0) return WASI_EBADF;
    uint8_t *dst = mem_ptr(vm, (uint32_t)a[4], 64);
    if (!dst) return WASI_EFAULT;
    char *path = NULL;
    uint16_t st = copy_guest_path(vm, (uint32_t)a[2], (uint32_t)a[3], &path);
    if (st != WASI_ESUCCESS) return st;

#if NW_OS_WINDOWS
    char full[1024];
    st = win_build_contained_path(ws, path, full, sizeof(full));
    free(path);
    if (st != WASI_ESUCCESS) return st;
    struct _stat64 sb;
    if (_stat64(full, &sb) != 0) return errno_to_wasi(errno);
    memset(dst, 0, 64);
    dst[16] = (sb.st_mode & _S_IFDIR) ? 3 : ((sb.st_mode & _S_IFREG) ? 4 : 0);
    put_u64(dst + 24, 1);
    put_u64(dst + 32, (uint64_t)sb.st_size);
    put_u64(dst + 40, (uint64_t)sb.st_atime * 1000000000ULL);
    put_u64(dst + 48, (uint64_t)sb.st_mtime * 1000000000ULL);
    put_u64(dst + 56, (uint64_t)sb.st_ctime * 1000000000ULL);
    return WASI_ESUCCESS;
#else
    int parent = -1; char *leaf = NULL;
    st = open_parent_dir(ws, path, &parent, &leaf);
    if (st != WASI_ESUCCESS) { free(path); return st; }
    struct stat sb;
    int rc = fstatat(parent, leaf, &sb, AT_SYMLINK_NOFOLLOW);
    int se = errno;
    close(parent); free(path);
    if (rc != 0) return errno_to_wasi(se);
    memset(dst, 0, 64);
    put_u64(dst + 0, (uint64_t)sb.st_dev);
    put_u64(dst + 8, (uint64_t)sb.st_ino);
    dst[16] = S_ISDIR(sb.st_mode) ? 3 : (S_ISREG(sb.st_mode) ? 4 : 0);
    put_u64(dst + 24, (uint64_t)sb.st_nlink);
    put_u64(dst + 32, (uint64_t)sb.st_size);
#if defined(__APPLE__)
    put_u64(dst + 40, ts_ns(&sb.st_atimespec));
    put_u64(dst + 48, ts_ns(&sb.st_mtimespec));
    put_u64(dst + 56, ts_ns(&sb.st_ctimespec));
#else
    put_u64(dst + 40, ts_ns(&sb.st_atim));
    put_u64(dst + 48, ts_ns(&sb.st_mtim));
    put_u64(dst + 56, ts_ns(&sb.st_ctim));
#endif
    return WASI_ESUCCESS;
#endif
}

static int32_t h_path_create_directory(NwVM *vm, const uint64_t *a) {
    NwWasiState *ws = vm->wasi;
    if ((int32_t)a[0] != WASI_PREOPEN_FD || !ws || ws->root_fd < 0) return WASI_EBADF;
    if (ws->read_only) return WASI_ENOTCAPABLE;
    char *path = NULL;
    uint16_t st = copy_guest_path(vm, (uint32_t)a[1], (uint32_t)a[2], &path);
    if (st != WASI_ESUCCESS) return st;
#if NW_OS_WINDOWS
    char full[1024];
    st = win_build_contained_path(ws, path, full, sizeof(full));
    free(path);
    if (st != WASI_ESUCCESS) return st;
    return _mkdir(full) == 0 ? WASI_ESUCCESS : errno_to_wasi(errno);
#else
    int parent = -1; char *leaf = NULL;
    st = open_parent_dir(ws, path, &parent, &leaf);
    if (st != WASI_ESUCCESS) { free(path); return st; }
    int rc = mkdirat(parent, leaf, 0700);
    int se = errno;
    close(parent); free(path);
    return rc == 0 ? WASI_ESUCCESS : errno_to_wasi(se);
#endif
}

static int32_t h_path_unlink_file(NwVM *vm, const uint64_t *a) {
    NwWasiState *ws = vm->wasi;
    if ((int32_t)a[0] != WASI_PREOPEN_FD || !ws || ws->root_fd < 0) return WASI_EBADF;
    if (ws->read_only) return WASI_ENOTCAPABLE;
    char *path = NULL;
    uint16_t st = copy_guest_path(vm, (uint32_t)a[1], (uint32_t)a[2], &path);
    if (st != WASI_ESUCCESS) return st;
#if NW_OS_WINDOWS
    char full[1024];
    st = win_build_contained_path(ws, path, full, sizeof(full));
    free(path);
    if (st != WASI_ESUCCESS) return st;
    return _unlink(full) == 0 ? WASI_ESUCCESS : errno_to_wasi(errno);
#else
    int parent = -1; char *leaf = NULL;
    st = open_parent_dir(ws, path, &parent, &leaf);
    if (st != WASI_ESUCCESS) { free(path); return st; }
    int rc = unlinkat(parent, leaf, 0);
    int se = errno;
    close(parent); free(path);
    return rc == 0 ? WASI_ESUCCESS : errno_to_wasi(se);
#endif
}

static int32_t h_path_remove_directory(NwVM *vm, const uint64_t *a) {
    NwWasiState *ws = vm->wasi;
    if ((int32_t)a[0] != WASI_PREOPEN_FD || !ws || ws->root_fd < 0) return WASI_EBADF;
    if (ws->read_only) return WASI_ENOTCAPABLE;
    char *path = NULL;
    uint16_t st = copy_guest_path(vm, (uint32_t)a[1], (uint32_t)a[2], &path);
    if (st != WASI_ESUCCESS) return st;
#if NW_OS_WINDOWS
    char full[1024];
    st = win_build_contained_path(ws, path, full, sizeof(full));
    free(path);
    if (st != WASI_ESUCCESS) return st;
    return _rmdir(full) == 0 ? WASI_ESUCCESS : errno_to_wasi(errno);
#else
    int parent = -1; char *leaf = NULL;
    st = open_parent_dir(ws, path, &parent, &leaf);
    if (st != WASI_ESUCCESS) { free(path); return st; }
    int rc = unlinkat(parent, leaf, AT_REMOVEDIR);
    int se = errno;
    close(parent); free(path);
    return rc == 0 ? WASI_ESUCCESS : errno_to_wasi(se);
#endif
}

static int32_t h_path_rename(NwVM *vm, const uint64_t *a) {
    NwWasiState *ws = vm->wasi;
    if ((int32_t)a[0] != WASI_PREOPEN_FD || (int32_t)a[3] != WASI_PREOPEN_FD || !ws || ws->root_fd < 0) return WASI_EBADF;
    if (ws->read_only) return WASI_ENOTCAPABLE;
    char *op = NULL, *np = NULL;
    uint16_t st = copy_guest_path(vm, (uint32_t)a[1], (uint32_t)a[2], &op);
    if (st != WASI_ESUCCESS) return st;
    st = copy_guest_path(vm, (uint32_t)a[4], (uint32_t)a[5], &np);
    if (st != WASI_ESUCCESS) { free(op); return st; }
#if NW_OS_WINDOWS
    char f1[1024], f2[1024];
    st = win_build_contained_path(ws, op, f1, sizeof(f1));
    if (st == WASI_ESUCCESS) st = win_build_contained_path(ws, np, f2, sizeof(f2));
    free(op); free(np);
    if (st != WASI_ESUCCESS) return st;
    return MoveFileExA(f1, f2, MOVEFILE_REPLACE_EXISTING) ? WASI_ESUCCESS : WASI_EIO;
#else
    int p1 = -1, p2 = -1; char *l1 = NULL, *l2 = NULL;
    st = open_parent_dir(ws, op, &p1, &l1);
    if (st != WASI_ESUCCESS) { free(op); free(np); return st; }
    st = open_parent_dir(ws, np, &p2, &l2);
    if (st != WASI_ESUCCESS) { close(p1); free(op); free(np); return st; }
    int rc = renameat(p1, l1, p2, l2);
    int se = errno;
    close(p1); close(p2); free(op); free(np);
    return rc == 0 ? WASI_ESUCCESS : errno_to_wasi(se);
#endif
}

static int32_t h_fd_readdir(NwVM *vm, const uint64_t *a) {
    (void)vm; (void)a; return WASI_ENOSYS;
}

static int32_t h_path_enosys(NwVM *vm, const uint64_t *a) {
    (void)vm; (void)a; return WASI_ENOTCAPABLE;
}

static int32_t h_poll_oneoff(NwVM *vm, const uint64_t *a) {
    uint32_t in_p = (uint32_t)a[0], out_p = (uint32_t)a[1], nsub = (uint32_t)a[2], nev_p = (uint32_t)a[3];
    if (nsub == 0 || nsub > 64) return WASI_EINVAL;
    const uint8_t *in = mem_ptr(vm, in_p, (size_t)nsub * 48u);
    uint8_t *out = mem_ptr(vm, out_p, (size_t)nsub * 32u);
    uint8_t *nev = mem_ptr(vm, nev_p, 4);
    if (!in || !out || !nev) return WASI_EFAULT;

    uint64_t min_wait_ns = UINT64_MAX;
    for (uint32_t i = 0; i < nsub; i++) {
        const uint8_t *s = in + i * 48u;
        if (s[8] != 0) return WASI_ENOSYS;
        uint64_t timeout = mem_u64(s + 24);
        uint16_t flags = (uint16_t)(s[40] | (s[41] << 8));
        uint64_t wait_ns = timeout;
        if (flags & 1u) {
            uint64_t now_ns = (mem_u32(s + 16) == 0) ? nw_realtime_ns() : nw_monotonic_ns();
            wait_ns = timeout > now_ns ? (timeout - now_ns) : 0;
        }
        if (wait_ns < min_wait_ns) min_wait_ns = wait_ns;
    }
    if (min_wait_ns > 0 && min_wait_ns != UINT64_MAX) {
        uint64_t cap_ms = vm->limits.max_wasi_poll_millis ? vm->limits.max_wasi_poll_millis : 250ULL;
        uint64_t wait_ms = (min_wait_ns + 999999ULL) / 1000000ULL;
        if (wait_ms > cap_ms) wait_ms = cap_ms;
        if (wait_ms > 0) nw_sleep_ms((uint32_t)wait_ms);
    }
    for (uint32_t i = 0; i < nsub; i++) {
        const uint8_t *s = in + i * 48u;
        uint8_t *ev = out + i * 32u;
        memset(ev, 0, 32);
        memcpy(ev, s, 8);
    }
    put_u32(nev, nsub);
    return WASI_ESUCCESS;
}

static int32_t h_proc_exit(NwVM *vm, const uint64_t *a) {
    vm->proc_exit_code = (int32_t)a[0];
    nw_vm_trap(vm, NW_TRAP_PROC_EXIT);
}

/* ---------- ktor_wasi HTTP Bridge Implementations (Sync + Parallel Async) ---------- */

static void http_free_buf(NwHttpState *hs, uint8_t *buf, size_t len) {
    if (!buf) return;
    if (hs->handler.free_buffer) hs->handler.free_buffer(hs->handler.user_data, buf, len);
    else free(buf);
}

static void http_slot_reset(NwHttpState *hs, int32_t handle, NwHttpSlot *s) {
    if (s->state == NW_HTTP_INFLIGHT && hs->handler.cancel_async) {
        hs->handler.cancel_async(hs->handler.user_data, handle);
    }
    free(s->req_meta); s->req_meta = NULL; s->req_meta_len = 0;
    free(s->req_body); s->req_body = NULL; s->req_body_len = 0; s->req_body_off = 0;
    http_free_buf(hs, s->resp_meta, s->resp_meta_len);
    http_free_buf(hs, s->resp_body, s->resp_body_len);
    s->resp_meta = NULL; s->resp_meta_len = 0;
    s->resp_body = NULL; s->resp_body_len = 0; s->resp_body_off = 0;
    s->delivered = 0;
    s->state = NW_HTTP_FREE;
}

void nw_host_http_reset(NwVM *vm) {
    if (!vm || !vm->http) return;
    NwHttpState *hs = vm->http;
    for (int i = 0; i < NW_MAX_HTTP_SLOTS; i++) {
        if (hs->slots[i].state != NW_HTTP_FREE) {
            http_slot_reset(hs, i + 1, &hs->slots[i]);
        }
    }
}

static NwHttpSlot *http_slot(NwHttpState *hs, int32_t handle) {
    if (!hs || handle < 1 || handle > NW_MAX_HTTP_SLOTS) return NULL;
    NwHttpSlot *s = &hs->slots[handle - 1];
    return (s->state != NW_HTTP_FREE) ? s : NULL;
}

static int http_store_response(NwVM *vm, NwHttpState *hs, NwHttpSlot *s,
                               uint8_t *rm, size_t rml, uint8_t *rb, size_t rbl) {
    if (!rm || rml == 0 || rml > 65536 ||
        (vm->limits.max_http_response_bytes > 0 && rbl > vm->limits.max_http_response_bytes)) {
        http_free_buf(hs, rm, rml);
        http_free_buf(hs, rb, rbl);
        return 0;
    }
    s->resp_meta = rm; s->resp_meta_len = rml;
    s->resp_body = rb; s->resp_body_len = rbl;
    s->resp_body_off = 0;
    return 1;
}

static void http_refresh_slot(NwVM *vm, NwHttpState *hs, int32_t handle, NwHttpSlot *s) {
    if (s->state != NW_HTTP_INFLIGHT || !hs->handler.poll_async) return;
    uint8_t *rm = NULL, *rb = NULL;
    size_t rml = 0, rbl = 0;
    int st = hs->handler.poll_async(hs->handler.user_data, handle, &rm, &rml, &rb, &rbl);
    if (st == 0) return;
    if (st > 0 && http_store_response(vm, hs, s, rm, rml, rb, rbl)) {
        s->state = NW_HTTP_DONE_OK;
    } else {
        if (st <= 0) { http_free_buf(hs, rm, rml); http_free_buf(hs, rb, rbl); }
        s->state = NW_HTTP_DONE_ERR;
    }
}

static int32_t h_http_create(NwVM *vm, const uint64_t *a) {
    NwHttpState *hs = vm->http;
    int32_t mlen = (int32_t)a[0], blen = (int32_t)a[1];
    if (!hs || (!hs->handler.execute && !hs->handler.start_async)) return -1;
    if (mlen <= 0 || mlen > 65536 || blen < 0) return -1;
    if (vm->limits.max_host_call_bytes > 0 && (size_t)blen > vm->limits.max_host_call_bytes) return -1;

    int idx = -1;
    for (int i = 0; i < NW_MAX_HTTP_SLOTS; i++) {
        if (hs->slots[i].state == NW_HTTP_FREE) { idx = i; break; }
    }
    if (idx < 0) return -1;

    NwHttpSlot *s = &hs->slots[idx];
    s->req_meta = (uint8_t *)calloc((size_t)mlen, 1);
    s->req_body = blen ? (uint8_t *)calloc((size_t)blen, 1) : NULL;
    if (!s->req_meta || (blen && !s->req_body)) {
        http_slot_reset(hs, idx + 1, s);
        return -1;
    }
    s->req_meta_len = (size_t)mlen;
    s->req_body_len = (size_t)blen;
    s->req_body_off = 0;
    s->resp_body_off = 0;
    s->delivered = 0;
    s->state = NW_HTTP_CREATED;
    return idx + 1;
}

static int32_t h_http_req_meta_byte(NwVM *vm, const uint64_t *a) {
    NwHttpSlot *s = http_slot(vm->http, (int32_t)a[0]);
    int32_t idx = (int32_t)a[1], val = (int32_t)a[2];
    if (!s || s->state != NW_HTTP_CREATED || idx < 0 || (size_t)idx >= s->req_meta_len || val < 0 || val > 255) return -1;
    s->req_meta[idx] = (uint8_t)val;
    return 0;
}

static int32_t h_http_req_body_byte(NwVM *vm, const uint64_t *a) {
    NwHttpSlot *s = http_slot(vm->http, (int32_t)a[0]);
    int32_t idx = (int32_t)a[1], val = (int32_t)a[2];
    if (!s || s->state != NW_HTTP_CREATED || idx < 0 || (size_t)idx >= s->req_body_len || val < 0 || val > 255) return -1;
    s->req_body[idx] = (uint8_t)val;
    return 0;
}

static int32_t h_http_req_meta_copy(NwVM *vm, const uint64_t *a) {
    NwHttpSlot *s = http_slot(vm->http, (int32_t)a[0]);
    int32_t ptr = (int32_t)a[1], len = (int32_t)a[2];
    if (!s || s->state != NW_HTTP_CREATED || len < 0 || (size_t)len != s->req_meta_len) return -1;
    const uint8_t *src = len ? mem_ptr(vm, (uint32_t)ptr, (size_t)len) : NULL;
    if (len && !src) return -1;
    if (len) memcpy(s->req_meta, src, (size_t)len);
    return 0;
}

static int32_t h_http_req_body_copy(NwVM *vm, const uint64_t *a) {
    NwHttpSlot *s = http_slot(vm->http, (int32_t)a[0]);
    int32_t ptr = (int32_t)a[1], len = (int32_t)a[2];
    if (!s || s->state != NW_HTTP_CREATED || len < 0 || (size_t)len > s->req_body_len - s->req_body_off) return -1;
    const uint8_t *src = len ? mem_ptr(vm, (uint32_t)ptr, (size_t)len) : NULL;
    if (len && !src) return -1;
    if (len) { memcpy(s->req_body + s->req_body_off, src, (size_t)len); s->req_body_off += (size_t)len; }
    return 0;
}

static int32_t h_http_execute(NwVM *vm, const uint64_t *a) {
    NwHttpState *hs = vm->http;
    int32_t handle = (int32_t)a[0];
    NwHttpSlot *s = http_slot(hs, handle);
    if (!s || s->state != NW_HTTP_CREATED) return -1;

    uint8_t *rm = NULL, *rb = NULL;
    size_t rml = 0, rbl = 0;
    int ok = 0;

    if (hs->handler.execute) {
        ok = hs->handler.execute(
            hs->handler.user_data,
            s->req_meta, s->req_meta_len,
            s->req_body, s->req_body_len,
            &rm, &rml, &rb, &rbl
        );
    } else if (hs->handler.start_async && hs->handler.poll_async) {
        if (!hs->handler.start_async(hs->handler.user_data, handle,
                                     s->req_meta, s->req_meta_len,
                                     s->req_body, s->req_body_len)) {
            s->state = NW_HTTP_DONE_ERR;
            return -1;
        }
        s->state = NW_HTTP_INFLIGHT;
        for (;;) {
            if (atomic_load_explicit(&vm->cancel_requested, memory_order_acquire)) {
                if (hs->handler.cancel_async) hs->handler.cancel_async(hs->handler.user_data, handle);
                nw_vm_trap(vm, NW_TRAP_CANCELLED);
            }
            if (nw_vm_check_deadline_exceeded(vm)) {
                if (hs->handler.cancel_async) hs->handler.cancel_async(hs->handler.user_data, handle);
                nw_vm_trap(vm, NW_TRAP_TIMEOUT);
            }
            int st = hs->handler.poll_async(hs->handler.user_data, handle, &rm, &rml, &rb, &rbl);
            if (st != 0) { ok = (st > 0); break; }
            nw_sleep_ms(1);
        }
    } else {
        return -1;
    }

    if (atomic_load_explicit(&vm->cancel_requested, memory_order_acquire)) {
        http_free_buf(hs, rm, rml);
        http_free_buf(hs, rb, rbl);
        nw_vm_trap(vm, NW_TRAP_CANCELLED);
    }
    if (nw_vm_check_deadline_exceeded(vm)) {
        http_free_buf(hs, rm, rml);
        http_free_buf(hs, rb, rbl);
        nw_vm_trap(vm, NW_TRAP_TIMEOUT);
    }
    if (!ok || !http_store_response(vm, hs, s, rm, rml, rb, rbl)) {
        if (!ok) { http_free_buf(hs, rm, rml); http_free_buf(hs, rb, rbl); }
        s->state = NW_HTTP_DONE_ERR;
        return -1;
    }
    s->state = NW_HTTP_DONE_OK;
    return 0;
}

static int32_t h_http_start(NwVM *vm, const uint64_t *a) {
    NwHttpState *hs = vm->http;
    int32_t handle = (int32_t)a[0];
    NwHttpSlot *s = http_slot(hs, handle);
    if (!s || s->state != NW_HTTP_CREATED || !hs->handler.start_async) return -1;
    int ok = hs->handler.start_async(
        hs->handler.user_data, handle,
        s->req_meta, s->req_meta_len,
        s->req_body, s->req_body_len
    );
    free(s->req_meta); s->req_meta = NULL; s->req_meta_len = 0;
    free(s->req_body); s->req_body = NULL; s->req_body_len = 0; s->req_body_off = 0;
    if (!ok) { s->state = NW_HTTP_DONE_ERR; return -1; }
    s->delivered = 0;
    s->state = NW_HTTP_INFLIGHT;
    return 0;
}

static int32_t h_http_poll(NwVM *vm, const uint64_t *a) {
    NwHttpState *hs = vm->http;
    int32_t handle = (int32_t)a[0];
    NwHttpSlot *s = http_slot(hs, handle);
    if (!s) return -1;
    if (s->state == NW_HTTP_INFLIGHT) http_refresh_slot(vm, hs, handle, s);
    if (s->state == NW_HTTP_INFLIGHT) return 0;
    if (s->state == NW_HTTP_DONE_OK) return 1;
    return -1;
}

static int32_t h_http_poll_any(NwVM *vm, const uint64_t *a) {
    NwHttpState *hs = vm->http;
    if (!hs) return -1;
    uint32_t status_ptr = (uint32_t)a[0];
    int any_inflight = 0;
    for (int i = 0; i < NW_MAX_HTTP_SLOTS; i++) {
        NwHttpSlot *s = &hs->slots[i];
        if (s->state == NW_HTTP_INFLIGHT) http_refresh_slot(vm, hs, i + 1, s);
        if ((s->state == NW_HTTP_DONE_OK || s->state == NW_HTTP_DONE_ERR) && !s->delivered) {
            if (status_ptr != 0) {
                uint8_t *dst = mem_ptr(vm, status_ptr, 4);
                if (!dst) return -1;
                int32_t st = (s->state == NW_HTTP_DONE_OK) ? 1 : -1;
                put_u32(dst, (uint32_t)st);
            }
            s->delivered = 1;
            return i + 1;
        }
        if (s->state == NW_HTTP_INFLIGHT) any_inflight = 1;
    }
    return any_inflight ? 0 : -1;
}

static int32_t h_http_resp_meta_len(NwVM *vm, const uint64_t *a) {
    NwHttpSlot *s = http_slot(vm->http, (int32_t)a[0]);
    if (!s || s->state != NW_HTTP_DONE_OK) return -1;
    return (int32_t)s->resp_meta_len;
}

static int32_t h_http_resp_meta_byte(NwVM *vm, const uint64_t *a) {
    NwHttpSlot *s = http_slot(vm->http, (int32_t)a[0]);
    int32_t idx = (int32_t)a[1];
    if (!s || s->state != NW_HTTP_DONE_OK || idx < 0 || (size_t)idx >= s->resp_meta_len) return -1;
    return (int32_t)s->resp_meta[idx];
}

static int32_t h_http_resp_body_len(NwVM *vm, const uint64_t *a) {
    NwHttpSlot *s = http_slot(vm->http, (int32_t)a[0]);
    if (!s || s->state != NW_HTTP_DONE_OK) return -1;
    return (int32_t)s->resp_body_len;
}

static int32_t h_http_resp_body_byte(NwVM *vm, const uint64_t *a) {
    NwHttpSlot *s = http_slot(vm->http, (int32_t)a[0]);
    int32_t idx = (int32_t)a[1];
    if (!s || s->state != NW_HTTP_DONE_OK || idx < 0 || (size_t)idx >= s->resp_body_len) return -1;
    return (int32_t)s->resp_body[idx];
}

static int32_t h_http_resp_meta_copy(NwVM *vm, const uint64_t *a) {
    NwHttpSlot *s = http_slot(vm->http, (int32_t)a[0]);
    int32_t ptr = (int32_t)a[1], len = (int32_t)a[2];
    if (!s || s->state != NW_HTTP_DONE_OK || len < 0 || (size_t)len != s->resp_meta_len) return -1;
    uint8_t *dst = len ? mem_ptr(vm, (uint32_t)ptr, (size_t)len) : NULL;
    if (len && !dst) return -1;
    if (len) memcpy(dst, s->resp_meta, (size_t)len);
    return 0;
}

static int32_t h_http_resp_body_copy(NwVM *vm, const uint64_t *a) {
    NwHttpSlot *s = http_slot(vm->http, (int32_t)a[0]);
    int32_t ptr = (int32_t)a[1], len = (int32_t)a[2];
    if (!s || s->state != NW_HTTP_DONE_OK || len < 0 || (size_t)len > s->resp_body_len - s->resp_body_off) return -1;
    uint8_t *dst = len ? mem_ptr(vm, (uint32_t)ptr, (size_t)len) : NULL;
    if (len && !dst) return -1;
    if (len) { memcpy(dst, s->resp_body + s->resp_body_off, (size_t)len); s->resp_body_off += (size_t)len; }
    return 0;
}

static int32_t h_http_close(NwVM *vm, const uint64_t *a) {
    NwHttpState *hs = vm->http;
    int32_t handle = (int32_t)a[0];
    NwHttpSlot *s = http_slot(hs, handle);
    if (!s) return -1;
    http_slot_reset(hs, handle, s);
    return 0;
}

/* ---------- Consumer Custom Host Import Dispatcher ---------- */

uint64_t nw_host_invoke_custom(NwVM *vm, uint32_t custom_idx, const uint64_t *raw_args) {
    if (!vm || !vm->custom_invoke || custom_idx >= vm->custom_func_count) {
        nw_set_error(vm, "invalid custom host function index %u", custom_idx);
        nw_vm_trap(vm, NW_TRAP_HOST_ERROR);
    }
    const NwOwnedCustomFunc *fn = &vm->custom_funcs[custom_idx];
    uint64_t res_bits[4] = {0};
    char *err = NULL;
    int ok = vm->custom_invoke(
        vm->custom_user_data,
        fn->function_index,
        vm,
        raw_args,
        fn->param_kinds,
        fn->param_count,
        fn->result_count ? res_bits : NULL,
        fn->result_kinds,
        fn->result_count,
        &err
    );
    if (!ok) {
        if (err) {
            nw_set_error(vm, "%s", err);
            free(err);
        } else {
            nw_set_error(vm, "host import %s.%s failed", fn->module, fn->name);
        }
        nw_vm_trap(vm, NW_TRAP_HOST_ERROR);
    }
    if (err) free(err);
    return fn->result_count > 0 ? res_bits[0] : 0ULL;
}

static int custom_sig_matches(const NwVM *vm, uint32_t func_id, const NwOwnedCustomFunc *cf) {
    const NwCanonType *ct = &vm->types[vm->funcs[func_id].type_id];
    if (ct->count != cf->param_count) return 0;
    const uint8_t *pkinds = &vm->sig_bytes[ct->data_off];
    for (size_t i = 0; i < cf->param_count; i++) {
        if ((int32_t)pkinds[i] != cf->param_kinds[i]) return 0;
    }
    if (cf->result_count == 0) return ct->size_bytes == NW_VAL_VOID;
    if (cf->result_count == 1) return (int32_t)ct->size_bytes == cf->result_kinds[0];
    return 0;
}

int nw_host_bind_import(NwVM *vm, const char *mod_name, const char *field_name, uint32_t func_id) {
    if (vm->host_slot_count >= NW_MAX_HOST_SLOTS) {
        nw_set_error(vm, "too many host imports (max %u)", NW_MAX_HOST_SLOTS);
        return 0;
    }

    /* 1. Consumer-defined custom host imports */
    for (uint32_t i = 0; i < vm->custom_func_count; i++) {
        const NwOwnedCustomFunc *cf = &vm->custom_funcs[i];
        if (strcmp(cf->module, mod_name) == 0 && strcmp(cf->name, field_name) == 0) {
            if (!custom_sig_matches(vm, func_id, cf)) {
                nw_set_error(vm, "host import signature mismatch for %s.%s", mod_name, field_name);
                return 0;
            }
            uint32_t toff = nw_exec_bind_custom_host(vm, func_id, i, (uint32_t)cf->param_count);
            if (!toff) {
                nw_set_error(vm, "failed to bind custom host import %s.%s", mod_name, field_name);
                return 0;
            }
            vm->func_offs[func_id] = toff;
            vm->host_slots[vm->host_slot_count++] = (NwHostSlot){
                func_id, toff, 1, (uint8_t)cf->param_count, 0, NULL, i
            };
            return 1;
        }
    }

    /* 2. Built-in WASI Preview-1 and ktor_wasi host imports */
    static const struct { const char *m; const char *f; NwBuiltinHostFn fn; uint32_t nargs; } table[] = {
        { "wasi_snapshot_preview1", "clock_time_get",           h_clock_time_get,        3 },
        { "wasi_snapshot_preview1", "random_get",               h_random_get,            2 },
        { "wasi_snapshot_preview1", "fd_prestat_get",           h_fd_prestat_get,        2 },
        { "wasi_snapshot_preview1", "fd_prestat_dir_name",      h_fd_prestat_dir_name,   3 },
        { "wasi_snapshot_preview1", "fd_close",                 h_fd_close,              1 },
        { "wasi_snapshot_preview1", "fd_sync",                  h_fd_sync,               1 },
        { "wasi_snapshot_preview1", "fd_read",                  h_fd_read,               4 },
        { "wasi_snapshot_preview1", "fd_write",                 h_fd_write,              4 },
        { "wasi_snapshot_preview1", "fd_readdir",               h_fd_readdir,            5 },
        { "wasi_snapshot_preview1", "path_open",                h_path_open,             9 },
        { "wasi_snapshot_preview1", "path_filestat_get",        h_path_filestat_get,     5 },
        { "wasi_snapshot_preview1", "path_create_directory",    h_path_create_directory, 3 },
        { "wasi_snapshot_preview1", "path_unlink_file",         h_path_unlink_file,      3 },
        { "wasi_snapshot_preview1", "path_remove_directory",    h_path_remove_directory, 3 },
        { "wasi_snapshot_preview1", "path_rename",              h_path_rename,           6 },
        { "wasi_snapshot_preview1", "path_readlink",            h_path_enosys,           6 },
        { "wasi_snapshot_preview1", "path_symlink",             h_path_enosys,           5 },
        { "wasi_snapshot_preview1", "poll_oneoff",              h_poll_oneoff,           4 },
        { "wasi_snapshot_preview1", "proc_exit",                h_proc_exit,             1 },
        { "ktor_wasi",              "request_create",           h_http_create,           2 },
        { "ktor_wasi",              "request_metadata_byte",    h_http_req_meta_byte,    3 },
        { "ktor_wasi",              "request_body_byte",        h_http_req_body_byte,    3 },
        { "ktor_wasi",              "request_metadata_copy",    h_http_req_meta_copy,    3 },
        { "ktor_wasi",              "request_body_copy",        h_http_req_body_copy,    3 },
        { "ktor_wasi",              "request_execute",          h_http_execute,          1 },
        { "ktor_wasi",              "request_start",            h_http_start,            1 },
        { "ktor_wasi",              "request_poll",             h_http_poll,             1 },
        { "ktor_wasi",              "request_poll_any",         h_http_poll_any,         1 },
        { "ktor_wasi",              "response_metadata_length", h_http_resp_meta_len,    1 },
        { "ktor_wasi",              "response_metadata_byte",   h_http_resp_meta_byte,   2 },
        { "ktor_wasi",              "response_body_length",     h_http_resp_body_len,    1 },
        { "ktor_wasi",              "response_body_byte",       h_http_resp_body_byte,   2 },
        { "ktor_wasi",              "response_metadata_copy",   h_http_resp_meta_copy,   3 },
        { "ktor_wasi",              "response_body_copy",       h_http_resp_body_copy,   3 },
        { "ktor_wasi",              "request_close",            h_http_close,            1 },
    };

    for (size_t i = 0; i < sizeof(table) / sizeof(table[0]); i++) {
        if (strcmp(table[i].m, mod_name) == 0 && strcmp(table[i].f, field_name) == 0) {
            const NwCanonType *ct = &vm->types[vm->funcs[func_id].type_id];
            const uint8_t *pkinds = &vm->sig_bytes[ct->data_off];
            uint8_t exp_ret = (strcmp(field_name, "proc_exit") == 0) ? NW_VAL_VOID : NW_VAL_I32;
            int sig_ok = (ct->count == table[i].nargs && (uint8_t)ct->size_bytes == exp_ret);
            for (uint32_t p = 0; sig_ok && p < ct->count; p++) {
                if (pkinds[p] == NW_VAL_REF) sig_ok = 0;
            }
            if (!sig_ok) {
                nw_set_error(vm, "built-in host import signature mismatch for %s.%s", mod_name, field_name);
                return 0;
            }
            uint32_t toff = nw_exec_bind_builtin_host(vm, func_id, table[i].fn, table[i].nargs);
            if (!toff) {
                nw_set_error(vm, "failed to bind built-in host import %s.%s", mod_name, field_name);
                return 0;
            }
            vm->func_offs[func_id] = toff;
            vm->host_slots[vm->host_slot_count++] = (NwHostSlot){
                func_id, toff, 0, (uint8_t)table[i].nargs, 0, table[i].fn, 0
            };
            return 1;
        }
    }

    nw_set_error(vm, "unresolved host import %s.%s", mod_name, field_name);
    return 0;
}

const NwHostSlot *nw_host_find_slot(const NwVM *vm, uint32_t func_id) {
    for (uint32_t i = 0; i < vm->host_slot_count; i++) {
        if (vm->host_slots[i].func_id == func_id) return &vm->host_slots[i];
    }
    return NULL;
}

int nw_host_init(
    NwVM *vm,
    const NwHttpHandler *http,
    const NwStorageConfig *storage,
    const NwCustomHostImports *custom
) {
    vm->wasi = (NwWasiState *)calloc(1, sizeof(NwWasiState));
    vm->http = (NwHttpState *)calloc(1, sizeof(NwHttpState));
    if (!vm->wasi || !vm->http) return 0;
    vm->wasi->root_fd = -1;
    for (int i = 0; i < WASI_MAX_FDS; i++) vm->wasi->fds[i].host_fd = -1;

    if (storage && storage->backing_path && storage->guest_path) {
#if NW_OS_WINDOWS
        DWORD attr = GetFileAttributesA(storage->backing_path);
        if (attr == INVALID_FILE_ATTRIBUTES || !(attr & FILE_ATTRIBUTE_DIRECTORY) ||
            (attr & FILE_ATTRIBUTE_REPARSE_POINT)) {
            nw_set_error(vm, "invalid storage backing directory: %s", storage->backing_path);
            return 0;
        }
        vm->wasi->root_fd = 1;
        vm->wasi->backing_path = nw_strdup_s(storage->backing_path);
#else
        vm->wasi->root_fd = open(storage->backing_path, O_RDONLY | O_DIRECTORY | O_CLOEXEC | O_NOFOLLOW);
        if (vm->wasi->root_fd < 0) {
            nw_set_error(vm, "failed to open storage backing directory: %s", storage->backing_path);
            return 0;
        }
#endif
        vm->wasi->guest_path = nw_strdup_s(storage->guest_path);
        vm->wasi->read_only = storage->read_only;
        vm->wasi->max_bytes = storage->max_bytes > 0 ? (uint64_t)storage->max_bytes : 0;
        vm->wasi->max_file_bytes = storage->max_file_bytes > 0 ? (uint64_t)storage->max_file_bytes : 0;
        vm->wasi->max_entries = storage->max_entries;
    }

    if (http) vm->http->handler = *http;

    if (custom && custom->function_count > 0 && custom->functions) {
        vm->custom_user_data = custom->user_data;
        vm->custom_invoke = custom->invoke;
        vm->custom_dispose = custom->dispose;
        vm->custom_func_count = (uint32_t)custom->function_count;
        vm->custom_funcs = (NwOwnedCustomFunc *)calloc(custom->function_count, sizeof(NwOwnedCustomFunc));
        if (!vm->custom_funcs) return 0;
        for (size_t i = 0; i < custom->function_count; i++) {
            const NwCustomHostFunc *src = &custom->functions[i];
            NwOwnedCustomFunc *dst = &vm->custom_funcs[i];
            dst->module = nw_strdup_s(src->module);
            dst->name = nw_strdup_s(src->name);
            dst->param_count = src->param_count;
            dst->result_count = src->result_count;
            dst->function_index = src->function_index;
            if (src->param_count > 0) {
                dst->param_kinds = (int32_t *)malloc(src->param_count * sizeof(int32_t));
                if (!dst->param_kinds) return 0;
                memcpy(dst->param_kinds, src->param_kinds, src->param_count * sizeof(int32_t));
            }
            if (src->result_count > 0) {
                dst->result_kinds = (int32_t *)malloc(src->result_count * sizeof(int32_t));
                if (!dst->result_kinds) return 0;
                memcpy(dst->result_kinds, src->result_kinds, src->result_count * sizeof(int32_t));
            }
        }
    }
    return 1;
}

void nw_host_destroy(NwVM *vm) {
    if (!vm) return;
    nw_host_http_reset(vm);
    if (vm->http) {
        if (vm->http->handler.dispose) {
            vm->http->handler.dispose(vm->http->handler.user_data);
        }
        free(vm->http);
        vm->http = NULL;
    }
    if (vm->wasi) {
        for (int i = 0; i < WASI_MAX_FDS; i++) {
            if (vm->wasi->fds[i].used && vm->wasi->fds[i].host_fd >= 0) {
#if NW_OS_WINDOWS
                _close(vm->wasi->fds[i].host_fd);
#else
                close(vm->wasi->fds[i].host_fd);
#endif
            }
        }
#if !NW_OS_WINDOWS
        if (vm->wasi->root_fd >= 0) close(vm->wasi->root_fd);
#endif
        free(vm->wasi->guest_path);
        free(vm->wasi->backing_path);
        free(vm->wasi);
        vm->wasi = NULL;
    }
    if (vm->custom_funcs) {
        for (uint32_t i = 0; i < vm->custom_func_count; i++) {
            free(vm->custom_funcs[i].module);
            free(vm->custom_funcs[i].name);
            free(vm->custom_funcs[i].param_kinds);
            free(vm->custom_funcs[i].result_kinds);
        }
        free(vm->custom_funcs);
        vm->custom_funcs = NULL;
        vm->custom_func_count = 0;
    }
    if (vm->custom_dispose) {
        vm->custom_dispose(vm->custom_user_data);
        vm->custom_dispose = NULL;
        vm->custom_user_data = NULL;
    }
}
