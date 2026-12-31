#if !defined(_WIN32)
#define _GNU_SOURCE
#endif

#include "nanowasm.h"

#include <errno.h>
#include <limits.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#if NW_OS_WINDOWS
#define WIN32_LEAN_AND_MEAN
#include <winsock2.h>
#include <ws2tcpip.h>
#include <windows.h>
typedef SOCKET nw_sock_t;
#define NW_INVALID_SOCK INVALID_SOCKET
#else
#include <arpa/inet.h>
#include <fcntl.h>
#include <netinet/in.h>
#include <netinet/tcp.h>
#include <signal.h>
#include <sys/socket.h>
#include <sys/wait.h>
#include <unistd.h>
#if defined(__linux__)
#include <sys/prctl.h>
#endif
typedef int nw_sock_t;
#define NW_INVALID_SOCK (-1)
#endif

/* ============================================================================
 * NanoWasm Cross-Platform Isolated Extension Worker (Linux, macOS, Windows)
 *   - 32-slot parallel async HTTP over multiplexed TCP IPC
 *   - Event-driven condvar wakeup, deadline pause/resume, cancellation
 *   - Linux --zygote fork mode + automatic idle page/JIT trim (~3 MiB RSS!)
 * ============================================================================ */

#define WORKER_FRAME_AUTH               1
#define WORKER_FRAME_INIT               2
#define WORKER_FRAME_INIT_OK            3
#define WORKER_FRAME_INIT_ERROR         4
#define WORKER_FRAME_GUEST_INVOKE       5
#define WORKER_FRAME_GUEST_INVOKE_OK    6
#define WORKER_FRAME_GUEST_INVOKE_ERROR 7
#define WORKER_FRAME_HOST_HTTP          8
#define WORKER_FRAME_HOST_HTTP_OK       9
#define WORKER_FRAME_HOST_HTTP_ERROR   10
#define WORKER_FRAME_SHUTDOWN          11
#define WORKER_FRAME_SHUTDOWN_OK       12
#define WORKER_FRAME_ZYGOTE_SPAWN      13
#define WORKER_FRAME_ZYGOTE_SPAWN_OK   14
#define WORKER_FRAME_ZYGOTE_SPAWN_ERROR 15
#define WORKER_FRAME_DEADLINE_PAUSE    16
#define WORKER_FRAME_DEADLINE_RESUME   17
#define WORKER_FRAME_CANCEL            18
#define WORKER_FRAME_ZYGOTE_KILL       19
#define WORKER_FRAME_GUEST_INVOKE_UNBOUNDED 20

#define FRAME_HEADER_BYTES        9
#define MAX_FRAME_PAYLOAD_BYTES   (64 * 1024 * 1024)
#define MAX_RESULT_BYTES          (16 * 1024 * 1024)
#define BULK_WINDOW_BYTES         (256 * 1024)

#define EXT_STATE_PENDING   0
#define EXT_STATE_SUCCESS   1
#define EXT_STATE_FAILURE   2
#define EXT_STATE_CANCELLED 3

typedef struct job_node {
    uint8_t          type;
    int32_t          req_id;
    uint8_t         *payload;
    size_t           payload_len;
    struct job_node *next;
} job_node_t;

#define WORKER_MAX_HTTP_OPS (NW_MAX_HTTP_SLOTS + 2)
#define WORKER_MAX_MUX_CALLS 64

typedef struct {
    int      active;
    int      unbounded;
    int32_t  req_id;
    int32_t  call_id;
    uint64_t start_ms;
    uint64_t paused_base_ms;
} mux_slot_t;

typedef struct {
    int      state;
    int32_t  req_id;
    int32_t  slot_id;
    uint8_t *resp_meta;
    size_t   resp_meta_len;
    uint8_t *resp_body;
    size_t   resp_body_len;
} http_op_t;

typedef struct {
    nw_sock_t   sock_fd;
    const char *runtime_dir;
    NwMutex    *write_mu;
    NwMutex    *state_mu;
    NwCond     *job_cond;
    NwCond     *http_cond;

    job_node_t *job_head;
    job_node_t *job_tail;
    int         shutting_down;
    int32_t     active_invoke_req_id;
    int         active_invoke_cancelled;

    int32_t     next_http_req_id;
    int         http_async_ready;
    http_op_t   http_ops[WORKER_MAX_HTTP_OPS];

    int         mux_enabled;
    int32_t     mux_open;
    int32_t     mux_arg_window;
    int32_t     mux_arg_commit;
    int32_t     mux_start;
    int32_t     mux_poll;
    int32_t     mux_next_wake;
    int32_t     mux_status;
    int32_t     mux_cancel;
    int32_t     mux_payload_len;
    int32_t     mux_payload_win;
    int32_t     mux_close;
    mux_slot_t  mux_slots[WORKER_MAX_MUX_CALLS];
    int         mux_active_count;

    int32_t     max_result_bytes;
    int64_t     max_exec_ms;
    NwVM       *vm;
} worker_ctx_t;

static char *dup_bytes_str(const uint8_t *p, size_t n) {
    char *s = (char *)malloc(n + 1u);
    if (!s) return NULL;
    if (n > 0) memcpy(s, p, n);
    s[n] = '\0';
    return s;
}

static uint32_t rd_u32_be(const uint8_t *p) {
    return ((uint32_t)p[0] << 24) | ((uint32_t)p[1] << 16) | ((uint32_t)p[2] << 8) | p[3];
}
static int32_t rd_i32_be(const uint8_t *p) { return (int32_t)rd_u32_be(p); }
static int64_t rd_i64_be(const uint8_t *p) {
    return (int64_t)(((uint64_t)rd_u32_be(p) << 32) | rd_u32_be(p + 4));
}
static uint32_t rd_u32_le(const uint8_t *p) {
    return (uint32_t)p[0] | ((uint32_t)p[1] << 8) | ((uint32_t)p[2] << 16) | ((uint32_t)p[3] << 24);
}
static void wr_u32_be(uint8_t *p, uint32_t v) {
    p[0] = (uint8_t)(v >> 24); p[1] = (uint8_t)(v >> 16);
    p[2] = (uint8_t)(v >> 8);  p[3] = (uint8_t)v;
}
#ifdef __linux__
static void wr_u64_be(uint8_t *p, uint64_t v) {
    wr_u32_be(p, (uint32_t)(v >> 32));
    wr_u32_be(p + 4, (uint32_t)v);
}
#endif

typedef struct { const uint8_t *d; size_t len; size_t pos; } br_t;
static int br_u8(br_t *r, uint8_t *o) { if (r->pos + 1 > r->len) return 0; *o = r->d[r->pos++]; return 1; }
static int br_i32(br_t *r, int32_t *o) { if (r->pos + 4 > r->len) return 0; *o = rd_i32_be(r->d + r->pos); r->pos += 4; return 1; }
static int br_i64(br_t *r, int64_t *o) { if (r->pos + 8 > r->len) return 0; *o = rd_i64_be(r->d + r->pos); r->pos += 8; return 1; }
static int br_bytes(br_t *r, const uint8_t **p, size_t *n) {
    int32_t sz = 0;
    if (!br_i32(r, &sz) || sz < 0 || r->pos + (size_t)sz > r->len) return 0;
    *p = r->d + r->pos; *n = (size_t)sz; r->pos += (size_t)sz; return 1;
}

static void sock_close(nw_sock_t fd) {
    if (fd == NW_INVALID_SOCK) return;
#if NW_OS_WINDOWS
    shutdown(fd, SD_BOTH);
    closesocket(fd);
#else
    shutdown(fd, SHUT_RDWR);
    close(fd);
#endif
}

static nw_sock_t sock_connect_loopback(int port) {
#if NW_OS_WINDOWS
    WSADATA wsa;
    if (WSAStartup(MAKEWORD(2, 2), &wsa) != 0) return NW_INVALID_SOCK;
    nw_sock_t fd = socket(AF_INET, SOCK_STREAM, 0);
#elif defined(__linux__) && defined(SOCK_CLOEXEC)
    nw_sock_t fd = socket(AF_INET, SOCK_STREAM | SOCK_CLOEXEC, 0);
#else
    nw_sock_t fd = socket(AF_INET, SOCK_STREAM, 0);
#endif
    if (fd == NW_INVALID_SOCK) return NW_INVALID_SOCK;
    int one = 1;
    setsockopt(fd, IPPROTO_TCP, TCP_NODELAY, (const char *)&one, sizeof(one));
#if defined(__APPLE__) && defined(SO_NOSIGPIPE)
    setsockopt(fd, SOL_SOCKET, SO_NOSIGPIPE, &one, sizeof(one));
#endif
    struct sockaddr_in addr;
    memset(&addr, 0, sizeof(addr));
    addr.sin_family = AF_INET;
    addr.sin_port = htons((uint16_t)port);
    addr.sin_addr.s_addr = htonl(INADDR_LOOPBACK);
    if (connect(fd, (struct sockaddr *)&addr, sizeof(addr)) != 0) {
        sock_close(fd);
        return NW_INVALID_SOCK;
    }
    return fd;
}

static int read_exact(nw_sock_t fd, uint8_t *buf, size_t len) {
    size_t got = 0;
    while (got < len) {
#if NW_OS_WINDOWS
        int chunk = (len - got) > (size_t)INT_MAX ? INT_MAX : (int)(len - got);
        int n = recv(fd, (char *)(buf + got), chunk, 0);
        if (n <= 0) return 0;
        got += (size_t)n;
#else
        ssize_t n = recv(fd, buf + got, len - got, 0);
        if (n < 0 && errno == EINTR) continue;
        if (n <= 0) return 0;
        got += (size_t)n;
#endif
    }
    return 1;
}

static int write_exact(nw_sock_t fd, const uint8_t *buf, size_t len) {
    size_t sent = 0;
    while (sent < len) {
#if NW_OS_WINDOWS
        int chunk = (len - sent) > (size_t)INT_MAX ? INT_MAX : (int)(len - sent);
        int n = send(fd, (const char *)(buf + sent), chunk, 0);
        if (n <= 0) return 0;
        sent += (size_t)n;
#else
        int flags = 0;
#ifdef MSG_NOSIGNAL
        flags = MSG_NOSIGNAL;
#endif
        ssize_t n = send(fd, buf + sent, len - sent, flags);
        if (n < 0 && errno == EINTR) continue;
        if (n <= 0) return 0;
        sent += (size_t)n;
#endif
    }
    return 1;
}

static int send_frame_raw(nw_sock_t fd, NwMutex *mu, uint8_t type, int32_t req_id, const uint8_t *pl, size_t len) {
    uint8_t hdr[FRAME_HEADER_BYTES];
    hdr[0] = type;
    wr_u32_be(hdr + 1, (uint32_t)req_id);
    wr_u32_be(hdr + 5, (uint32_t)len);
    if (mu) nw_mutex_lock(mu);
    int ok = write_exact(fd, hdr, sizeof(hdr));
    if (ok && len > 0) ok = write_exact(fd, pl, len);
    if (mu) nw_mutex_unlock(mu);
    return ok;
}

static int send_frame(worker_ctx_t *ctx, uint8_t type, int32_t req_id, const uint8_t *pl, size_t len) {
    return send_frame_raw(ctx->sock_fd, ctx->write_mu, type, req_id, pl, len);
}

static void send_invoke_error(worker_ctx_t *ctx, int32_t req_id, const char *rtype, const char *msg, const char *trace) {
    if (!rtype || !rtype[0]) rtype = "Throwable";
    if (!msg) msg = "";
    size_t tl = strlen(rtype), ml = strlen(msg), sl = (trace && trace[0]) ? strlen(trace) : 0;
    size_t total = 4 + tl + 4 + ml + 1 + (sl ? 4 + sl : 0);
    uint8_t *buf = (uint8_t *)malloc(total);
    if (!buf) return;
    size_t p = 0;
    wr_u32_be(buf + p, (uint32_t)tl); p += 4; memcpy(buf + p, rtype, tl); p += tl;
    wr_u32_be(buf + p, (uint32_t)ml); p += 4; memcpy(buf + p, msg, ml); p += ml;
    if (!sl) buf[p++] = 0;
    else { buf[p++] = 1; wr_u32_be(buf + p, (uint32_t)sl); p += 4; memcpy(buf + p, trace, sl); p += sl; }
    send_frame(ctx, WORKER_FRAME_GUEST_INVOKE_ERROR, req_id, buf, total);
    free(buf);
}

/* ---------- Parallel & Sync HTTP over Worker IPC ---------- */

static uint8_t *encode_http_frame(const uint8_t *meta, size_t mlen, const uint8_t *body, size_t blen, size_t *out_len) {
    const uint8_t *fields[512];
    size_t flens[512], nf = 0, st = 0;
    for (size_t i = 0; i < mlen; i++) {
        if (meta[i] == 0) {
            if (nf >= 512) return NULL;
            fields[nf] = meta + st; flens[nf] = i - st; nf++; st = i + 1;
        }
    }
    if (st != mlen || nf < 2 || ((nf - 2) % 2) != 0) return NULL;
    size_t total = 4 + flens[0] + 4 + flens[1] + 4 + 4 + blen;
    for (size_t i = 2; i < nf; i++) total += 4 + flens[i];
    uint8_t *buf = (uint8_t *)malloc(total);
    if (!buf) return NULL;
    size_t p = 0;
    wr_u32_be(buf + p, (uint32_t)flens[0]); p += 4; memcpy(buf + p, fields[0], flens[0]); p += flens[0];
    wr_u32_be(buf + p, (uint32_t)flens[1]); p += 4; memcpy(buf + p, fields[1], flens[1]); p += flens[1];
    wr_u32_be(buf + p, (uint32_t)((nf - 2) / 2)); p += 4;
    for (size_t i = 2; i < nf; i++) {
        wr_u32_be(buf + p, (uint32_t)flens[i]); p += 4; memcpy(buf + p, fields[i], flens[i]); p += flens[i];
    }
    wr_u32_be(buf + p, (uint32_t)blen); p += 4;
    if (blen) memcpy(buf + p, body, blen);
    *out_len = total;
    return buf;
}

static void http_op_clear(worker_ctx_t *ctx, http_op_t *op) {
    if (op->slot_id > 0 && (op->state == 2 || op->state == -1) && ctx->http_async_ready > 0) {
        ctx->http_async_ready--;
    }
    free(op->resp_meta); op->resp_meta = NULL; op->resp_meta_len = 0;
    free(op->resp_body); op->resp_body = NULL; op->resp_body_len = 0;
    op->state = 0; op->req_id = 0; op->slot_id = 0;
}

static http_op_t *http_op_alloc_locked(worker_ctx_t *ctx, int32_t slot_id, int32_t *rid_out) {
    for (int i = 0; i < WORKER_MAX_HTTP_OPS; i++) {
        if (ctx->http_ops[i].state != 0 && ctx->http_ops[i].slot_id == slot_id) {
            http_op_clear(ctx, &ctx->http_ops[i]);
        }
    }
    for (int i = 0; i < WORKER_MAX_HTTP_OPS; i++) {
        if (ctx->http_ops[i].state == 0) {
            int32_t rid = ++ctx->next_http_req_id;
            if (rid <= 0) rid = ctx->next_http_req_id = 1;
            ctx->http_ops[i] = (http_op_t){ 1, rid, slot_id, NULL, 0, NULL, 0 };
            *rid_out = rid;
            return &ctx->http_ops[i];
        }
    }
    return NULL;
}

static int worker_http_execute(
    void *ud,
    const uint8_t *rmeta, size_t rmlen,
    const uint8_t *rbody, size_t rblen,
    uint8_t **ometa, size_t *omlen,
    uint8_t **obody, size_t *oblen
) {
    worker_ctx_t *ctx = (worker_ctx_t *)ud;
    size_t plen = 0;
    uint8_t *pl = encode_http_frame(rmeta, rmlen, rbody, rblen, &plen);
    if (!pl) return 0;

    nw_mutex_lock(ctx->state_mu);
    if (ctx->shutting_down || ctx->active_invoke_cancelled) {
        nw_mutex_unlock(ctx->state_mu); free(pl); return 0;
    }
    int32_t rid = 0;
    http_op_t *op = http_op_alloc_locked(ctx, 0, &rid);
    nw_mutex_unlock(ctx->state_mu);
    if (!op) { free(pl); return 0; }

    int sent = send_frame(ctx, WORKER_FRAME_HOST_HTTP, rid, pl, plen);
    free(pl);
    if (!sent) {
        nw_mutex_lock(ctx->state_mu); http_op_clear(ctx, op); nw_mutex_unlock(ctx->state_mu);
        return 0;
    }

    nw_mutex_lock(ctx->state_mu);
    while (op->state == 1 && !ctx->shutting_down && !ctx->active_invoke_cancelled) {
        if (ctx->vm && nw_vm_check_deadline_exceeded(ctx->vm)) break;
        nw_cond_timedwait_ms(ctx->http_cond, ctx->state_mu, 20);
    }
    int ok = (op->state == 2 && !ctx->shutting_down && !ctx->active_invoke_cancelled);
    if (ok) {
        *ometa = op->resp_meta; *omlen = op->resp_meta_len;
        *obody = op->resp_body; *oblen = op->resp_body_len;
        op->resp_meta = NULL; op->resp_meta_len = 0;
        op->resp_body = NULL; op->resp_body_len = 0;
    }
    http_op_clear(ctx, op);
    nw_mutex_unlock(ctx->state_mu);
    return ok;
}

static int worker_http_start_async(
    void *ud, int32_t slot_id,
    const uint8_t *rmeta, size_t rmlen,
    const uint8_t *rbody, size_t rblen
) {
    worker_ctx_t *ctx = (worker_ctx_t *)ud;
    if (slot_id <= 0) return 0;
    size_t plen = 0;
    uint8_t *pl = encode_http_frame(rmeta, rmlen, rbody, rblen, &plen);
    if (!pl) return 0;

    nw_mutex_lock(ctx->state_mu);
    if (ctx->shutting_down || ctx->active_invoke_cancelled) {
        nw_mutex_unlock(ctx->state_mu); free(pl); return 0;
    }
    int32_t rid = 0;
    http_op_t *op = http_op_alloc_locked(ctx, slot_id, &rid);
    nw_mutex_unlock(ctx->state_mu);
    if (!op) { free(pl); return 0; }

    int sent = send_frame(ctx, WORKER_FRAME_HOST_HTTP, rid, pl, plen);
    free(pl);
    if (!sent) {
        nw_mutex_lock(ctx->state_mu); http_op_clear(ctx, op); nw_mutex_unlock(ctx->state_mu);
        return 0;
    }
    return 1;
}

static int worker_http_poll_async(
    void *ud, int32_t slot_id,
    uint8_t **ometa, size_t *omlen,
    uint8_t **obody, size_t *oblen
) {
    worker_ctx_t *ctx = (worker_ctx_t *)ud;
    int rc = -1;
    nw_mutex_lock(ctx->state_mu);
    for (int i = 0; i < WORKER_MAX_HTTP_OPS; i++) {
        http_op_t *op = &ctx->http_ops[i];
        if (op->state == 0 || op->slot_id != slot_id) continue;
        if (op->state == 1) { rc = 0; break; }
        if (op->state == 2) {
            *ometa = op->resp_meta; *omlen = op->resp_meta_len;
            *obody = op->resp_body; *oblen = op->resp_body_len;
            op->resp_meta = NULL; op->resp_meta_len = 0;
            op->resp_body = NULL; op->resp_body_len = 0;
            rc = 1;
        } else {
            rc = -1;
        }
        http_op_clear(ctx, op);
        break;
    }
    nw_mutex_unlock(ctx->state_mu);
    return rc;
}

static void worker_http_cancel_async(void *ud, int32_t slot_id) {
    worker_ctx_t *ctx = (worker_ctx_t *)ud;
    nw_mutex_lock(ctx->state_mu);
    for (int i = 0; i < WORKER_MAX_HTTP_OPS; i++) {
        if (ctx->http_ops[i].state != 0 && ctx->http_ops[i].slot_id == slot_id) {
            http_op_clear(ctx, &ctx->http_ops[i]);
        }
    }
    nw_mutex_unlock(ctx->state_mu);
}

static void worker_http_free(void *ud, uint8_t *buf, size_t len) { (void)ud; (void)len; free(buf); }

static void complete_http_reply(worker_ctx_t *ctx, int32_t rid, int ok, const uint8_t *pl, size_t len) {
    uint8_t *meta = NULL, *body = NULL;
    size_t mlen = 0, blen = 0;
    int decoded = 0;
    if (ok) {
        br_t r = {pl, len, 0};
        int32_t status = 0, hc = 0;
        if (br_i32(&r, &status) && br_i32(&r, &hc) && hc >= 0 && hc <= 4096) {
            char sbuf[32];
            int sl = snprintf(sbuf, sizeof(sbuf), "%d", status);
            size_t cap = (size_t)sl + 1 + 256;
            meta = (uint8_t *)malloc(cap);
            if (meta) {
                mlen = (size_t)sl + 1;
                memcpy(meta, sbuf, mlen);
                int hok = 1;
                for (int32_t i = 0; i < hc; i++) {
                    const uint8_t *k, *v; size_t kl, vl;
                    if (!br_bytes(&r, &k, &kl) || !br_bytes(&r, &v, &vl)) { hok = 0; break; }
                    size_t need = mlen + kl + 1 + vl + 1;
                    if (need > cap) {
                        while (cap < need) cap *= 2;
                        uint8_t *g = (uint8_t *)realloc(meta, cap);
                        if (!g) { hok = 0; break; }
                        meta = g;
                    }
                    memcpy(meta + mlen, k, kl); mlen += kl; meta[mlen++] = 0;
                    memcpy(meta + mlen, v, vl); mlen += vl; meta[mlen++] = 0;
                }
                const uint8_t *bp = NULL;
                if (hok && br_bytes(&r, &bp, &blen)) {
                    if (blen > 0) {
                        body = (uint8_t *)malloc(blen);
                        if (body) memcpy(body, bp, blen); else hok = 0;
                    }
                    decoded = hok;
                }
            }
        }
    }
    nw_mutex_lock(ctx->state_mu);
    for (int i = 0; i < WORKER_MAX_HTTP_OPS; i++) {
        http_op_t *op = &ctx->http_ops[i];
        if (op->state == 1 && op->req_id == rid) {
            if (decoded) {
                op->resp_meta = meta; op->resp_meta_len = mlen;
                op->resp_body = body; op->resp_body_len = blen;
                meta = NULL; body = NULL;
                op->state = 2;
            } else {
                op->state = -1;
            }
            if (op->slot_id > 0) ctx->http_async_ready++;
            nw_cond_broadcast(ctx->http_cond);
            break;
        }
    }
    nw_mutex_unlock(ctx->state_mu);
    free(meta); free(body);
}

/* ---------- Extension Protocol Calls ---------- */

static uint8_t *read_ext_bytes(NwVM *vm, int32_t fn_len, int32_t fn_win, int32_t max_res, size_t *out_len) {
    int32_t total = 0;
    if (!nw_vm_call_i32_2(vm, (uint32_t)fn_len, 0, 0, &total)) return NULL;
    if (total < 0 || total > max_res) { nw_set_error(vm, "invalid extension payload length"); return NULL; }
    *out_len = (size_t)total;
    if (total == 0) return (uint8_t *)calloc(1, 1);
    uint8_t *buf = (uint8_t *)malloc((size_t)total);
    if (!buf) return NULL;
    size_t off = 0;
    while (off < (size_t)total) {
        size_t chunk = (size_t)total - off;
        if (chunk > BULK_WINDOW_BYTES) chunk = BULK_WINDOW_BYTES;
        int32_t ptr = 0;
        if (!nw_vm_call_i32_2(vm, (uint32_t)fn_win, (int32_t)off, (int32_t)chunk, &ptr) || ptr < 0) {
            free(buf); return NULL;
        }
        if (!nw_vm_mem_read(vm, (uint32_t)ptr, buf + off, chunk)) { free(buf); return NULL; }
        off += chunk;
    }
    return buf;
}

static int invoke_extension_method(
    worker_ctx_t *ctx, NwVM *vm, int32_t method_id,
    const uint8_t *args, size_t args_len, int32_t max_res,
    uint8_t **resp_out, size_t *resp_len_out, int *is_guest_err_out
) {
    *is_guest_err_out = 0;
    int32_t ret = 0;
    if (!nw_vm_call_i32_2(vm, (uint32_t)vm->ext_arg_prepare, (int32_t)args_len, 0, &ret) || ret != 0) {
        int32_t dummy = 0;
        if (vm->ext_cancel >= 0) (void)nw_vm_call_i32_2(vm, (uint32_t)vm->ext_cancel, 0, 0, &dummy);
        if (!nw_vm_call_i32_2(vm, (uint32_t)vm->ext_arg_prepare, (int32_t)args_len, 0, &ret) || ret != 0) return 0;
    }
    size_t off = 0;
    while (off < args_len) {
        size_t chunk = args_len - off;
        if (chunk > BULK_WINDOW_BYTES) chunk = BULK_WINDOW_BYTES;
        int32_t ptr = 0;
        if (!nw_vm_call_i32_2(vm, (uint32_t)vm->ext_arg_window, (int32_t)chunk, 0, &ptr) || ptr < 0) return 0;
        if (!nw_vm_mem_write(vm, (uint32_t)ptr, args + off, chunk)) return 0;
        if (!nw_vm_call_i32_2(vm, (uint32_t)vm->ext_arg_commit, (int32_t)off, (int32_t)chunk, &ret) || ret != 0) return 0;
        off += chunk;
    }

    uint64_t call_start_ms = nw_monotonic_ms();
    int32_t state = EXT_STATE_PENDING;
    if (!nw_vm_call_i32_2(vm, (uint32_t)vm->ext_call_start, method_id, 0, &state)) return 0;

    uint64_t last_poll = nw_monotonic_ms();
    while (state == EXT_STATE_PENDING) {
        int32_t wake_ms = -1;
        if (vm->ext_next_wake >= 0) {
            if (!nw_vm_call_i32_2(vm, (uint32_t)vm->ext_next_wake, 0, 0, &wake_ms)) return 0;
        }
        uint32_t wait_ms = (wake_ms < 0 || wake_ms > 50) ? 50u : (uint32_t)wake_ms;

        nw_mutex_lock(ctx->state_mu);
        if (wait_ms > 0 && ctx->http_async_ready == 0 && !ctx->shutting_down && !ctx->active_invoke_cancelled) {
            nw_cond_timedwait_ms(ctx->http_cond, ctx->state_mu, wait_ms);
        }
        int cancelled = ctx->active_invoke_cancelled || ctx->shutting_down;
        nw_mutex_unlock(ctx->state_mu);

        if (cancelled) {
            nw_host_http_reset(vm);
            int32_t dummy = 0;
            if (!ctx->shutting_down) {
                nw_vm_clear_cancel(vm);
                if (vm->ext_cancel >= 0) (void)nw_vm_call_i32_2(vm, (uint32_t)vm->ext_cancel, 0, 0, &dummy);
            }
            nw_set_error(vm, "wasm execution cancelled");
            return 0;
        }
        uint64_t now = nw_monotonic_ms();
        if (ctx->max_exec_ms > 0 && !atomic_load_explicit(&vm->deadline_paused, memory_order_acquire) &&
            now >= call_start_ms + (uint64_t)ctx->max_exec_ms + vm->deadline_paused_total_ms) {
            nw_host_http_reset(vm);
            int32_t dummy = 0;
            if (vm->ext_cancel >= 0) (void)nw_vm_call_i32_2(vm, (uint32_t)vm->ext_cancel, 0, 0, &dummy);
            nw_set_error(vm, "wasm execution deadline exceeded");
            return 0;
        }
        int32_t elapsed = (now >= last_poll) ? (int32_t)(now - last_poll) : 0;
        last_poll = now;
        if (!nw_vm_call_i32_2(vm, (uint32_t)vm->ext_call_poll, elapsed, 0, &state)) return 0;
    }

    nw_host_http_reset(vm);
    if (state == EXT_STATE_SUCCESS) {
        *resp_out = read_ext_bytes(vm, vm->ext_res_len, vm->ext_res_win, max_res, resp_len_out);
        return *resp_out != NULL;
    }
    *is_guest_err_out = 1;
    *resp_out = read_ext_bytes(vm, vm->ext_err_len, vm->ext_err_win, max_res, resp_len_out);
    return 0;
}

static void handle_init(worker_ctx_t *ctx, int32_t req_id, const uint8_t *pl, size_t len) {
    br_t r = {pl, len, 0};
    int64_t max_mem, fuel, max_exec, max_table, max_out, max_poll;
    int32_t max_host, max_http_resp, max_mod, max_res;
    uint8_t has_http, has_storage;
    if (!br_i64(&r, &max_mem) || !br_i64(&r, &fuel) || !br_i64(&r, &max_exec) ||
        !br_i64(&r, &max_table) || !br_i32(&r, &max_host) || !br_i64(&r, &max_out) ||
        !br_i32(&r, &max_http_resp) || !br_i64(&r, &max_poll) ||
        !br_i32(&r, &max_mod) || !br_i32(&r, &max_res) ||
        !br_u8(&r, &has_http) || !br_u8(&r, &has_storage)) {
        const char *m = "invalid INIT payload";
        send_frame(ctx, WORKER_FRAME_INIT_ERROR, req_id, (const uint8_t *)m, strlen(m));
        return;
    }
    NwStorageConfig scfg;
    memset(&scfg, 0, sizeof(scfg));
    const NwStorageConfig *sptr = NULL;
    char *bp_s = NULL, *gp_s = NULL;
    if (has_storage) {
        const uint8_t *bp, *gp; size_t bl, gl;
        uint8_t ro; int64_t sb, sf; int32_t se;
        if (!br_bytes(&r, &bp, &bl) || !br_bytes(&r, &gp, &gl) || !br_u8(&r, &ro) ||
            !br_i64(&r, &sb) || !br_i32(&r, &se) || !br_i64(&r, &sf)) {
            const char *m = "invalid INIT storage";
            send_frame(ctx, WORKER_FRAME_INIT_ERROR, req_id, (const uint8_t *)m, strlen(m));
            return;
        }
        bp_s = dup_bytes_str(bp, bl);
        gp_s = dup_bytes_str(gp, gl);
        scfg = (NwStorageConfig){ bp_s, gp_s, ro != 0, sb, se, sf };
        sptr = &scfg;
    }
    const uint8_t *wasm = NULL; size_t wlen = 0;
    if (!br_bytes(&r, &wasm, &wlen) || (max_mod > 0 && wlen > (size_t)max_mod)) {
        free(bp_s); free(gp_s);
        const char *m = "invalid INIT wasm";
        send_frame(ctx, WORKER_FRAME_INIT_ERROR, req_id, (const uint8_t *)m, strlen(m));
        return;
    }

    NwLimits lim = {
        .max_memory_bytes = max_mem > 0 ? (uint64_t)max_mem : 128ULL * 1024 * 1024,
        .max_gc_bytes = max_mem > 0 ? (uint64_t)max_mem : 128ULL * 1024 * 1024,
        .fuel = fuel > 0 ? (uint64_t)fuel : 0,
        .max_execution_millis = max_exec > 0 ? (uint64_t)max_exec : 0,
        .max_table_elements = max_table > 0 ? (uint64_t)max_table : 0,
        .max_host_call_bytes = max_host > 0 ? (size_t)max_host : 0,
        .max_output_bytes = max_out > 0 ? (uint64_t)max_out : 0,
        .max_http_response_bytes = max_http_resp > 0 ? (size_t)max_http_resp : 0,
        .max_wasi_poll_millis = max_poll > 0 ? (uint64_t)max_poll : 0,
    };
    NwHttpHandler hh = {
        .user_data = ctx,
        .execute = worker_http_execute,
        .start_async = worker_http_start_async,
        .poll_async = worker_http_poll_async,
        .cancel_async = worker_http_cancel_async,
        .free_buffer = worker_http_free,
        .dispose = NULL,
    };
    NwVM *vm = nw_vm_create(&lim, has_http ? &hh : NULL, sptr, NULL);
    free(bp_s); free(gp_s);
    int loaded = 0;
    if (vm) {
        if (ctx->runtime_dir && ctx->runtime_dir[0]) {
            loaded = nw_vm_load_extension(vm, ctx->runtime_dir, wasm, wlen);
        } else {
            loaded = nw_vm_load_modules(vm, NULL, 0, wasm, wlen);
        }
    }
    if (!loaded) {
        const char *msg = (vm && vm->error_msg[0]) ? vm->error_msg : "failed to load extension";
        send_frame(ctx, WORKER_FRAME_INIT_ERROR, req_id, (const uint8_t *)msg, strlen(msg));
        nw_vm_destroy(vm);
        return;
    }
    if (vm->ext_start_fn >= 0) {
        if (!nw_vm_call_void(vm, (uint32_t)vm->ext_start_fn)) {
            const char *msg = vm->error_msg[0] ? vm->error_msg : "extension _initialize failed";
            send_frame(ctx, WORKER_FRAME_INIT_ERROR, req_id, (const uint8_t *)msg, strlen(msg));
            nw_vm_destroy(vm);
            return;
        }
    }
    if (vm->ext_arg_prepare < 0 || vm->ext_call_start < 0 || vm->ext_res_len < 0) {
        const char *msg = "missing __nanowasm_extension_* exports";
        send_frame(ctx, WORKER_FRAME_INIT_ERROR, req_id, (const uint8_t *)msg, strlen(msg));
        nw_vm_destroy(vm);
        return;
    }

    nw_mutex_lock(ctx->state_mu);
    ctx->vm = vm;
    ctx->max_result_bytes = max_res > 0 ? max_res : MAX_RESULT_BYTES;
    ctx->max_exec_ms = max_exec;
    ctx->mux_open = nw_vm_find_export_func(vm, "__nanowasm_extension_mux_open");
    ctx->mux_arg_window = nw_vm_find_export_func(vm, "__nanowasm_extension_mux_arg_window");
    ctx->mux_arg_commit = nw_vm_find_export_func(vm, "__nanowasm_extension_mux_arg_commit");
    ctx->mux_start = nw_vm_find_export_func(vm, "__nanowasm_extension_mux_start");
    ctx->mux_poll = nw_vm_find_export_func(vm, "__nanowasm_extension_mux_poll");
    ctx->mux_next_wake = nw_vm_find_export_func(vm, "__nanowasm_extension_mux_next_wake_millis");
    ctx->mux_status = nw_vm_find_export_func(vm, "__nanowasm_extension_mux_status");
    ctx->mux_cancel = nw_vm_find_export_func(vm, "__nanowasm_extension_mux_cancel");
    ctx->mux_payload_len = nw_vm_find_export_func(vm, "__nanowasm_extension_mux_payload_length");
    ctx->mux_payload_win = nw_vm_find_export_func(vm, "__nanowasm_extension_mux_payload_window");
    ctx->mux_close = nw_vm_find_export_func(vm, "__nanowasm_extension_mux_close");
    ctx->mux_enabled = (
        ctx->mux_open >= 0 && ctx->mux_arg_window >= 0 && ctx->mux_arg_commit >= 0 &&
        ctx->mux_start >= 0 && ctx->mux_poll >= 0 && ctx->mux_next_wake >= 0 &&
        ctx->mux_status >= 0 && ctx->mux_cancel >= 0 && ctx->mux_payload_len >= 0 &&
        ctx->mux_payload_win >= 0 && ctx->mux_close >= 0
    );
    nw_mutex_unlock(ctx->state_mu);

    nw_vm_trim_idle(vm, 1);
    uint8_t init_caps = ctx->mux_enabled ? 1u : 0u;
    send_frame(ctx, WORKER_FRAME_INIT_OK, req_id, &init_caps, 1u);
}

static void send_guest_error_bytes(worker_ctx_t *ctx, int32_t req_id, const uint8_t *out, size_t olen) {
    if (out && olen >= 4 &&
        ((out[0] == 'W' && out[1] == 'E' && out[2] == 'X') ||
         (out[0] == 'N' && out[1] == 'W' && out[2] == 'X'))) {
        size_t o = 4;
        char *parts[3] = {NULL, NULL, NULL};
        for (int i = 0; i < 3 && o + 4 <= olen; i++) {
            uint32_t fl = rd_u32_le(out + o); o += 4;
            if (o + fl > olen) break;
            parts[i] = dup_bytes_str(out + o, fl); o += fl;
        }
        send_invoke_error(ctx, req_id, parts[0], parts[1], parts[2]);
        free(parts[0]); free(parts[1]); free(parts[2]);
        return;
    }
    const char *msg = (ctx->vm && ctx->vm->error_msg[0]) ? ctx->vm->error_msg : "extension call failed";
    const char *etype = strstr(msg, "deadline exceeded") ? "NanoWasmTimeoutException" : "RuntimeException";
    send_invoke_error(ctx, req_id, etype, msg, NULL);
}

static uint8_t *read_mux_payload(worker_ctx_t *ctx, int32_t call_id, size_t *out_len) {
    NwVM *vm = ctx->vm;
    int32_t total = 0;
    if (!nw_vm_call_i32_2(vm, (uint32_t)ctx->mux_payload_len, call_id, 0, &total)) return NULL;
    if (total < 0 || total > ctx->max_result_bytes) {
        nw_set_error(vm, "invalid extension payload length");
        return NULL;
    }
    *out_len = (size_t)total;
    if (total == 0) return (uint8_t *)calloc(1, 1);
    uint8_t *buf = (uint8_t *)malloc((size_t)total);
    if (!buf) return NULL;
    size_t off = 0;
    while (off < (size_t)total) {
        size_t chunk = (size_t)total - off;
        if (chunk > BULK_WINDOW_BYTES) chunk = BULK_WINDOW_BYTES;
        int32_t ptr = 0;
        if (!nw_vm_call_i32_2(vm, (uint32_t)ctx->mux_payload_win, call_id, (int32_t)off, &ptr) || ptr < 0) {
            free(buf);
            return NULL;
        }
        if (!nw_vm_mem_read(vm, (uint32_t)ptr, buf + off, chunk)) {
            free(buf);
            return NULL;
        }
        off += chunk;
    }
    return buf;
}

static void mux_finish_call(worker_ctx_t *ctx, int32_t req_id, int32_t call_id, int32_t state) {
    size_t olen = 0;
    uint8_t *out = read_mux_payload(ctx, call_id, &olen);
    int32_t dummy = 0;
    (void)nw_vm_call_i32_2(ctx->vm, (uint32_t)ctx->mux_close, call_id, 0, &dummy);
    if (state == EXT_STATE_SUCCESS && out) {
        send_frame(ctx, WORKER_FRAME_GUEST_INVOKE_OK, req_id, out, olen);
    } else {
        send_guest_error_bytes(ctx, req_id, out, olen);
    }
    free(out);
}

static void mux_fail_all_slots(worker_ctx_t *ctx, const char *etype, const char *msg) {
    for (int i = 0; i < WORKER_MAX_MUX_CALLS; i++) {
        if (!ctx->mux_slots[i].active) continue;
        int32_t rid = ctx->mux_slots[i].req_id;
        ctx->mux_slots[i].active = 0;
        send_invoke_error(ctx, rid, etype, msg, NULL);
    }
    ctx->mux_active_count = 0;
}

static void mux_drain_completed(worker_ctx_t *ctx) {
    NwVM *vm = ctx->vm;
    if (!vm || ctx->mux_active_count == 0) return;
    for (int i = 0; i < WORKER_MAX_MUX_CALLS; i++) {
        if (!ctx->mux_slots[i].active) continue;
        int32_t st = EXT_STATE_PENDING;
        if (!nw_vm_call_i32_2(vm, (uint32_t)ctx->mux_status, ctx->mux_slots[i].call_id, 0, &st)) {
            const char *msg = vm->error_msg[0] ? vm->error_msg : "extension call failed";
            mux_fail_all_slots(ctx, "RuntimeException", msg);
            return;
        }
        if (st == EXT_STATE_PENDING) continue;
        int32_t rid = ctx->mux_slots[i].req_id;
        int32_t cid = ctx->mux_slots[i].call_id;
        ctx->mux_slots[i].active = 0;
        ctx->mux_active_count--;
        mux_finish_call(ctx, rid, cid, st);
    }
}

static void mux_start_invoke(worker_ctx_t *ctx, int32_t req_id, const uint8_t *pl, size_t len, int unbounded) {
    NwVM *vm = ctx->vm;
    if (!vm) {
        send_invoke_error(ctx, req_id, "IllegalStateException", "Worker not initialized", NULL);
        return;
    }
    br_t r = {pl, len, 0};
    int32_t mid = 0;
    const uint8_t *args = NULL; size_t alen = 0;
    if (!br_i32(&r, &mid) || !br_bytes(&r, &args, &alen)) {
        send_invoke_error(ctx, req_id, "IllegalArgumentException", "Invalid GUEST_INVOKE", NULL);
        return;
    }
    int slot_idx = -1;
    for (int i = 0; i < WORKER_MAX_MUX_CALLS; i++) {
        if (!ctx->mux_slots[i].active) { slot_idx = i; break; }
    }
    if (slot_idx < 0) {
        send_invoke_error(ctx, req_id, "IllegalStateException", "Too many concurrent extension calls", NULL);
        return;
    }
    nw_vm_clear_cancel(vm);
    int32_t call_id = -1;
    if (!nw_vm_call_i32_2(vm, (uint32_t)ctx->mux_open, (int32_t)alen, 0, &call_id) || call_id <= 0) {
        const char *msg = vm->error_msg[0] ? vm->error_msg : "extension rejected multiplexed call open";
        send_invoke_error(ctx, req_id, "RuntimeException", msg, NULL);
        return;
    }
    size_t off = 0;
    while (off < alen) {
        size_t chunk = alen - off;
        if (chunk > BULK_WINDOW_BYTES) chunk = BULK_WINDOW_BYTES;
        int32_t ptr = -1, rc = -1;
        if (!nw_vm_call_i32_2(vm, (uint32_t)ctx->mux_arg_window, call_id, (int32_t)chunk, &ptr) || ptr < 0 ||
            !nw_vm_mem_write(vm, (uint32_t)ptr, args + off, chunk) ||
            !nw_vm_call_i32_2(vm, (uint32_t)ctx->mux_arg_commit, call_id, (int32_t)off, &rc) || rc != 0) {
            int32_t dummy = 0;
            (void)nw_vm_call_i32_2(vm, (uint32_t)ctx->mux_close, call_id, 0, &dummy);
            const char *msg = vm->error_msg[0] ? vm->error_msg : "extension rejected multiplexed arguments";
            send_invoke_error(ctx, req_id, "RuntimeException", msg, NULL);
            return;
        }
        off += chunk;
    }
    int32_t state = EXT_STATE_PENDING;
    if (!nw_vm_call_i32_2(vm, (uint32_t)ctx->mux_start, call_id, mid, &state)) {
        int32_t dummy = 0;
        (void)nw_vm_call_i32_2(vm, (uint32_t)ctx->mux_close, call_id, 0, &dummy);
        const char *msg = vm->error_msg[0] ? vm->error_msg : "extension call failed";
        send_invoke_error(ctx, req_id, "RuntimeException", msg, NULL);
        return;
    }
    if (state != EXT_STATE_PENDING) {
        mux_finish_call(ctx, req_id, call_id, state);
    } else {
        ctx->mux_slots[slot_idx] = (mux_slot_t){
            .active = 1,
            .unbounded = unbounded,
            .req_id = req_id,
            .call_id = call_id,
            .start_ms = nw_monotonic_ms(),
            .paused_base_ms = vm->deadline_paused_total_ms,
        };
        ctx->mux_active_count++;
    }
    mux_drain_completed(ctx);
}

static void mux_cancel_req(worker_ctx_t *ctx, int32_t req_id) {
    NwVM *vm = ctx->vm;
    if (!vm) return;
    for (int i = 0; i < WORKER_MAX_MUX_CALLS; i++) {
        if (!ctx->mux_slots[i].active || ctx->mux_slots[i].req_id != req_id) continue;
        int32_t cid = ctx->mux_slots[i].call_id;
        ctx->mux_slots[i].active = 0;
        ctx->mux_active_count--;
        int32_t dummy = 0;
        (void)nw_vm_call_i32_2(vm, (uint32_t)ctx->mux_cancel, cid, 0, &dummy);
        (void)nw_vm_call_i32_2(vm, (uint32_t)ctx->mux_close, cid, 0, &dummy);
        mux_drain_completed(ctx);
        return;
    }
}

static void mux_check_deadlines(worker_ctx_t *ctx, uint64_t now) {
    NwVM *vm = ctx->vm;
    if (!vm || ctx->max_exec_ms <= 0 || ctx->mux_active_count == 0) return;
    if (atomic_load_explicit(&vm->deadline_paused, memory_order_acquire)) return;
    for (int i = 0; i < WORKER_MAX_MUX_CALLS; i++) {
        if (!ctx->mux_slots[i].active || ctx->mux_slots[i].unbounded) continue;
        uint64_t paused_delta = vm->deadline_paused_total_ms - ctx->mux_slots[i].paused_base_ms;
        if (now < ctx->mux_slots[i].start_ms + (uint64_t)ctx->max_exec_ms + paused_delta) continue;
        int32_t rid = ctx->mux_slots[i].req_id;
        int32_t cid = ctx->mux_slots[i].call_id;
        ctx->mux_slots[i].active = 0;
        ctx->mux_active_count--;
        int32_t dummy = 0;
        (void)nw_vm_call_i32_2(vm, (uint32_t)ctx->mux_cancel, cid, 0, &dummy);
        (void)nw_vm_call_i32_2(vm, (uint32_t)ctx->mux_close, cid, 0, &dummy);
        send_invoke_error(ctx, rid, "NanoWasmTimeoutException", "wasm execution deadline exceeded", NULL);
    }
}

static job_node_t *pop_job_locked(worker_ctx_t *ctx) {
    job_node_t *job = ctx->job_head;
    if (!job) return NULL;
    ctx->job_head = job->next;
    if (!ctx->job_head) ctx->job_tail = NULL;
    return job;
}

static void run_mux_exec_loop(worker_ctx_t *ctx) {
    int trim_stage = 0;
    uint64_t last_poll = nw_monotonic_ms();
    while (1) {
        nw_mutex_lock(ctx->state_mu);
        job_node_t *batch = ctx->job_head;
        ctx->job_head = NULL;
        ctx->job_tail = NULL;
        int shutdown = ctx->shutting_down;
        nw_mutex_unlock(ctx->state_mu);

        if (shutdown) {
            while (batch) {
                job_node_t *nx = batch->next;
                free(batch->payload);
                free(batch);
                batch = nx;
            }
            break;
        }
        while (batch) {
            job_node_t *job = batch;
            batch = job->next;
            if (job->type == WORKER_FRAME_GUEST_INVOKE || job->type == WORKER_FRAME_GUEST_INVOKE_UNBOUNDED) {
                if (ctx->mux_active_count == 0) last_poll = nw_monotonic_ms();
                mux_start_invoke(ctx, job->req_id, job->payload, job->payload_len,
                    job->type == WORKER_FRAME_GUEST_INVOKE_UNBOUNDED);
                trim_stage = (ctx->mux_active_count == 0) ? 1 : 0;
            } else if (job->type == WORKER_FRAME_CANCEL) {
                mux_cancel_req(ctx, job->req_id);
                if (ctx->mux_active_count == 0) trim_stage = 1;
            }
            free(job->payload);
            free(job);
        }

        if (ctx->mux_active_count > 0) {
            uint64_t now = nw_monotonic_ms();
            mux_check_deadlines(ctx, now);
            if (ctx->mux_active_count > 0) {
                int32_t elapsed = (now >= last_poll) ? (int32_t)(now - last_poll) : 0;
                last_poll = now;
                int32_t completed_cnt = 0;
                if (!nw_vm_call_i32_2(ctx->vm, (uint32_t)ctx->mux_poll, elapsed, 0, &completed_cnt)) {
                    const char *msg = ctx->vm->error_msg[0] ? ctx->vm->error_msg : "extension poll failed";
                    mux_fail_all_slots(ctx, "RuntimeException", msg);
                    nw_host_http_reset(ctx->vm);
                    trim_stage = 1;
                    continue;
                }
                if (completed_cnt > 0) mux_drain_completed(ctx);
            }
            if (ctx->mux_active_count == 0) {
                trim_stage = 1;
                continue;
            }
            int32_t wake_ms = -1;
            if (!nw_vm_call_i32_2(ctx->vm, (uint32_t)ctx->mux_next_wake, 0, 0, &wake_ms)) wake_ms = 50;
            uint32_t wait_ms = (wake_ms < 0 || wake_ms > 50) ? 50u : (uint32_t)wake_ms;
            nw_mutex_lock(ctx->state_mu);
            if (wait_ms > 0 && !ctx->job_head && ctx->http_async_ready == 0 && !ctx->shutting_down) {
                nw_cond_timedwait_ms(ctx->http_cond, ctx->state_mu, wait_ms);
            }
            nw_mutex_unlock(ctx->state_mu);
            continue;
        }

        nw_mutex_lock(ctx->state_mu);
        if (!ctx->job_head && !ctx->shutting_down && trim_stage > 0) {
            uint32_t wait_ms = (trim_stage == 1) ? 1000u : 4000u;
            nw_cond_timedwait_ms(ctx->http_cond, ctx->state_mu, wait_ms);
            if (!ctx->job_head && !ctx->shutting_down) {
                int evict_jit = (trim_stage == 2);
                trim_stage = (trim_stage == 1) ? 2 : 0;
                nw_mutex_unlock(ctx->state_mu);
                if (ctx->vm) nw_vm_trim_idle(ctx->vm, evict_jit);
                continue;
            }
        }
        while (!ctx->job_head && !ctx->shutting_down) {
            nw_cond_wait(ctx->http_cond, ctx->state_mu);
        }
        nw_mutex_unlock(ctx->state_mu);
    }
}

static void handle_invoke(worker_ctx_t *ctx, int32_t req_id, const uint8_t *pl, size_t len) {
    if (!ctx->vm) {
        send_invoke_error(ctx, req_id, "IllegalStateException", "Worker not initialized", NULL);
        return;
    }
    br_t r = {pl, len, 0};
    int32_t mid = 0;
    const uint8_t *args = NULL; size_t alen = 0;
    if (!br_i32(&r, &mid) || !br_bytes(&r, &args, &alen)) {
        send_invoke_error(ctx, req_id, "IllegalArgumentException", "Invalid GUEST_INVOKE", NULL);
        return;
    }
    nw_vm_clear_cancel(ctx->vm);
    uint8_t *out = NULL; size_t olen = 0; int is_gerr = 0;
    if (invoke_extension_method(ctx, ctx->vm, mid, args, alen, ctx->max_result_bytes, &out, &olen, &is_gerr)) {
        send_frame(ctx, WORKER_FRAME_GUEST_INVOKE_OK, req_id, out, olen);
        free(out);
    } else if (is_gerr) {
        send_guest_error_bytes(ctx, req_id, out, olen);
        free(out);
    } else {
        free(out);
        send_guest_error_bytes(ctx, req_id, NULL, 0);
    }
}

static void exec_thread_fn(void *arg) {
    worker_ctx_t *ctx = (worker_ctx_t *)arg;
    int trim_stage = 0;
    while (1) {
        nw_mutex_lock(ctx->state_mu);
        if (!ctx->job_head && !ctx->shutting_down && trim_stage > 0) {
            uint32_t wait_ms = (trim_stage == 1) ? 1000u : 4000u;
            nw_cond_timedwait_ms(ctx->job_cond, ctx->state_mu, wait_ms);
            if (!ctx->job_head && !ctx->shutting_down) {
                int evict_jit = (trim_stage == 2);
                trim_stage = (trim_stage == 1) ? 2 : 0;
                nw_mutex_unlock(ctx->state_mu);
                if (ctx->vm) nw_vm_trim_idle(ctx->vm, evict_jit);
                continue;
            }
        }
        while (!ctx->job_head && !ctx->shutting_down) {
            nw_cond_wait(ctx->job_cond, ctx->state_mu);
        }
        if (ctx->shutting_down) { nw_mutex_unlock(ctx->state_mu); break; }
        job_node_t *job = pop_job_locked(ctx);
        if (job->type == WORKER_FRAME_GUEST_INVOKE || job->type == WORKER_FRAME_GUEST_INVOKE_UNBOUNDED) {
            ctx->active_invoke_req_id = job->req_id;
            ctx->active_invoke_cancelled = 0;
        }
        nw_mutex_unlock(ctx->state_mu);

        if (job->type == WORKER_FRAME_INIT) {
            handle_init(ctx, job->req_id, job->payload, job->payload_len);
            free(job->payload);
            free(job);
            trim_stage = 0;
            if (ctx->mux_enabled) {
                run_mux_exec_loop(ctx);
                break;
            }
            continue;
        }
        if (job->type == WORKER_FRAME_GUEST_INVOKE || job->type == WORKER_FRAME_GUEST_INVOKE_UNBOUNDED) {
            handle_invoke(ctx, job->req_id, job->payload, job->payload_len);
            nw_mutex_lock(ctx->state_mu);
            ctx->active_invoke_req_id = 0;
            ctx->active_invoke_cancelled = 0;
            if (ctx->vm && !ctx->shutting_down) nw_vm_clear_cancel(ctx->vm);
            nw_mutex_unlock(ctx->state_mu);
            trim_stage = 1;
        }
        free(job->payload);
        free(job);
    }
    nw_vm_destroy(ctx->vm);
    ctx->vm = NULL;
}

static int run_worker(int port, const char *token, const char *runtime_dir) {
    nw_sock_t fd = sock_connect_loopback(port);
    if (fd == NW_INVALID_SOCK) return 1;

    worker_ctx_t ctx;
    memset(&ctx, 0, sizeof(ctx));
    ctx.sock_fd = fd;
    ctx.runtime_dir = runtime_dir;
    ctx.write_mu = nw_mutex_create();
    ctx.state_mu = nw_mutex_create();
    ctx.job_cond = nw_cond_create();
    ctx.http_cond = nw_cond_create();
    if (!ctx.write_mu || !ctx.state_mu || !ctx.job_cond || !ctx.http_cond) {
        sock_close(fd); return 1;
    }

    if (!send_frame(&ctx, WORKER_FRAME_AUTH, 0, (const uint8_t *)token, strlen(token))) {
        sock_close(fd); return 1;
    }
    NwThread *th = nw_thread_create(exec_thread_fn, &ctx);
    if (!th) { sock_close(fd); return 1; }

    int32_t sd_req = -1;
    uint8_t hdr[FRAME_HEADER_BYTES];
    while (read_exact(fd, hdr, sizeof(hdr))) {
        uint8_t type = hdr[0];
        int32_t rid = rd_i32_be(hdr + 1);
        uint32_t plen = rd_u32_be(hdr + 5);
        if (plen > MAX_FRAME_PAYLOAD_BYTES) break;
        uint8_t *pl = plen ? (uint8_t *)malloc(plen) : NULL;
        if (plen && (!pl || !read_exact(fd, pl, plen))) { free(pl); break; }

        if (type == WORKER_FRAME_INIT ||
            type == WORKER_FRAME_GUEST_INVOKE ||
            type == WORKER_FRAME_GUEST_INVOKE_UNBOUNDED) {
            job_node_t *n = (job_node_t *)calloc(1, sizeof(job_node_t));
            if (n) {
                n->type = type; n->req_id = rid; n->payload = pl; n->payload_len = plen;
                nw_mutex_lock(ctx.state_mu);
                if (ctx.job_tail) ctx.job_tail->next = n; else ctx.job_head = n;
                ctx.job_tail = n;
                nw_cond_signal(ctx.job_cond);
                nw_cond_broadcast(ctx.http_cond);
                nw_mutex_unlock(ctx.state_mu);
            } else { free(pl); }
        } else if (type == WORKER_FRAME_HOST_HTTP_OK || type == WORKER_FRAME_HOST_HTTP_ERROR) {
            complete_http_reply(&ctx, rid, type == WORKER_FRAME_HOST_HTTP_OK, pl, plen);
            free(pl);
        } else if (type == WORKER_FRAME_CANCEL) {
            free(pl);
            nw_mutex_lock(ctx.state_mu);
            if (ctx.mux_enabled) {
                job_node_t *n = (job_node_t *)calloc(1, sizeof(job_node_t));
                if (n) {
                    n->type = WORKER_FRAME_CANCEL; n->req_id = rid;
                    if (ctx.job_tail) ctx.job_tail->next = n; else ctx.job_head = n;
                    ctx.job_tail = n;
                }
                nw_cond_broadcast(ctx.http_cond);
            } else if (ctx.active_invoke_req_id == rid) {
                ctx.active_invoke_cancelled = 1;
                if (ctx.vm) nw_vm_request_cancel(ctx.vm);
                nw_cond_broadcast(ctx.http_cond);
            }
            nw_mutex_unlock(ctx.state_mu);
        } else if (type == WORKER_FRAME_DEADLINE_PAUSE || type == WORKER_FRAME_DEADLINE_RESUME) {
            free(pl);
            nw_mutex_lock(ctx.state_mu);
            if (ctx.vm) nw_vm_set_deadline_paused(ctx.vm, type == WORKER_FRAME_DEADLINE_PAUSE);
            nw_mutex_unlock(ctx.state_mu);
        } else if (type == WORKER_FRAME_SHUTDOWN) {
            sd_req = rid; free(pl); break;
        } else {
            free(pl);
        }
    }

    nw_mutex_lock(ctx.state_mu);
    ctx.shutting_down = 1;
    if (ctx.vm) nw_vm_request_cancel(ctx.vm);
    nw_cond_broadcast(ctx.http_cond);
    nw_cond_broadcast(ctx.job_cond);
    nw_mutex_unlock(ctx.state_mu);
    nw_thread_join(th);
    if (sd_req >= 0) send_frame(&ctx, WORKER_FRAME_SHUTDOWN_OK, sd_req, NULL, 0);
    sock_close(fd);
    nw_cond_destroy(ctx.http_cond);
    nw_cond_destroy(ctx.job_cond);
    nw_mutex_destroy(ctx.state_mu);
    nw_mutex_destroy(ctx.write_mu);
    return 0;
}

#if defined(__linux__)
static int run_zygote(int port, const char *token, const char *runtime_dir, const char *prefix, const char *zname) {
    if (zname && zname[0]) prctl(PR_SET_NAME, zname, 0, 0, 0);
    signal(SIGCHLD, SIG_IGN);

    nw_sock_t fd = sock_connect_loopback(port);
    if (fd == NW_INVALID_SOCK) return 1;
    if (!send_frame_raw(fd, NULL, WORKER_FRAME_AUTH, 0, (const uint8_t *)token, strlen(token))) {
        sock_close(fd); return 1;
    }

    uint8_t hdr[FRAME_HEADER_BYTES];
    while (read_exact(fd, hdr, sizeof(hdr))) {
        uint8_t type = hdr[0];
        int32_t rid = rd_i32_be(hdr + 1);
        uint32_t plen = rd_u32_be(hdr + 5);
        if (plen > MAX_FRAME_PAYLOAD_BYTES) break;
        uint8_t *pl = plen ? (uint8_t *)malloc(plen) : NULL;
        if (plen && (!pl || !read_exact(fd, pl, plen))) { free(pl); break; }

        if (type == WORKER_FRAME_ZYGOTE_SPAWN) {
            br_t r = {pl, plen, 0};
            int32_t wport = 0;
            const uint8_t *wtok = NULL, *wname = NULL, *wid = NULL;
            size_t wtok_l = 0, wname_l = 0, wid_l = 0;
            if (!br_i32(&r, &wport) || !br_bytes(&r, &wtok, &wtok_l) ||
                !br_bytes(&r, &wname, &wname_l) || !br_bytes(&r, &wid, &wid_l) || wport <= 0) {
                const char *err = "invalid ZYGOTE_SPAWN payload";
                send_frame_raw(fd, NULL, WORKER_FRAME_ZYGOTE_SPAWN_ERROR, rid, (const uint8_t *)err, strlen(err));
                free(pl);
                continue;
            }
            char *tok_s = dup_bytes_str(wtok, wtok_l);
            char *name_s = dup_bytes_str(wname, wname_l);
            pid_t pid = fork();
            if (pid < 0) {
                const char *err = "fork() failed";
                send_frame_raw(fd, NULL, WORKER_FRAME_ZYGOTE_SPAWN_ERROR, rid, (const uint8_t *)err, strlen(err));
            } else if (pid == 0) {
                close(fd);
                signal(SIGCHLD, SIG_DFL);
                prctl(PR_SET_PDEATHSIG, SIGKILL);
                char pname[32];
                snprintf(pname, sizeof(pname), "%.15s", (name_s && name_s[0]) ? name_s : (prefix ? prefix : "nanowasm"));
                prctl(PR_SET_NAME, pname, 0, 0, 0);
                int rc = run_worker(wport, tok_s, runtime_dir);
                _exit(rc);
            } else {
                uint8_t out[8];
                wr_u64_be(out, (uint64_t)(int64_t)pid);
                send_frame_raw(fd, NULL, WORKER_FRAME_ZYGOTE_SPAWN_OK, rid, out, sizeof(out));
            }
            free(tok_s); free(name_s); free(pl);
        } else if (type == WORKER_FRAME_ZYGOTE_KILL) {
            br_t r = {pl, plen, 0};
            int64_t kpid = 0; uint8_t force = 0;
            if (br_i64(&r, &kpid) && br_u8(&r, &force) && kpid > 0) {
                kill((pid_t)kpid, force ? SIGKILL : SIGTERM);
            }
            free(pl);
        } else if (type == WORKER_FRAME_SHUTDOWN) {
            send_frame_raw(fd, NULL, WORKER_FRAME_SHUTDOWN_OK, rid, NULL, 0);
            free(pl);
            break;
        } else {
            free(pl);
        }
    }
    sock_close(fd);
    return 0;
}
#endif

int main(int argc, char **argv) {
#if !NW_OS_WINDOWS
    signal(SIGPIPE, SIG_IGN);
#endif
    int is_worker = 0, is_zygote = 0, port = 0;
    const char *token = NULL, *runtime_dir = NULL, *prefix = "nanowasm-", *zname = "nanowasm-zygote", *name = NULL;

    for (int i = 1; i < argc; i++) {
        if (strcmp(argv[i], "--wasm-worker") == 0) is_worker = 1;
        else if (strcmp(argv[i], "--zygote") == 0) is_zygote = 1;
        else if (strcmp(argv[i], "--port") == 0 && i + 1 < argc) port = atoi(argv[++i]);
        else if (strcmp(argv[i], "--token") == 0 && i + 1 < argc) token = argv[++i];
        else if (strcmp(argv[i], "--runtime-dir") == 0 && i + 1 < argc) runtime_dir = argv[++i];
        else if (strcmp(argv[i], "--process-prefix") == 0 && i + 1 < argc) prefix = argv[++i];
        else if (strcmp(argv[i], "--zygote-name") == 0 && i + 1 < argc) zname = argv[++i];
        else if (strcmp(argv[i], "--name") == 0 && i + 1 < argc) name = argv[++i];
    }

#if defined(__linux__)
    prctl(PR_SET_PDEATHSIG, SIGKILL);
    if (is_worker && name && name[0]) {
        char pname[32];
        snprintf(pname, sizeof(pname), "%.15s", name);
        prctl(PR_SET_NAME, pname, 0, 0, 0);
    }
    if (is_zygote && port > 0 && token) {
        return run_zygote(port, token, runtime_dir, prefix, zname);
    }
#else
    (void)is_zygote; (void)prefix; (void)zname; (void)name;
#endif
    if (is_worker && port > 0 && token) {
        return run_worker(port, token, runtime_dir);
    }
    fprintf(stderr, "Usage: nanowasm-kmp-worker --wasm-worker|--zygote --port P --token T [--runtime-dir DIR]\n");
    return 2;
}
