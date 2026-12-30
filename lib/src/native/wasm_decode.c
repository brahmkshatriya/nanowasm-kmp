#include "nanowasm.h"

#include <stdio.h>
#include <stdlib.h>
#include <string.h>

/* ============================================================================
 * Cross-Platform WasmGC + EH Linker & Flat Read-Only .nwm Image Builder
 *   - Supports both disk-cached zero-copy .nwm (runtime_dir) AND in-memory
 *     multi-module / standalone module instantiation (nw_vm_load_modules).
 *   - Full 32-bit type/func/global/tag indices (no 65,535 limit!).
 *   - Strict multi-memory (>1) and multi-table (>1) validation.
 *   - Active data segments, single funcref table + elem segments, named exports.
 *   - Auto-loads kotlinx-datetime-zoneinfo whenever kotlinx-datetime is used.
 * ============================================================================ */

#define NWM_MAGIC   0x334D574Eu /* "NWM3" */
#define NWM_VERSION 3u

static char g_default_cache_dir[512] = {0};

void nw_set_default_cache_dir(const char *dir) {
    if (!dir || !dir[0]) {
        g_default_cache_dir[0] = '\0';
        return;
    }
    snprintf(g_default_cache_dir, sizeof(g_default_cache_dir), "%s", dir);
}

static char *dec_strdup_len(const char *s, size_t n) {
    char *c = (char *)malloc(n + 1u);
    if (!c) return NULL;
    if (n > 0) memcpy(c, s, n);
    c[n] = '\0';
    return c;
}

/* ---------- Temporary Virtual-Memory Bump Arena (Zero heap fragmentation!) ---------- */

typedef struct ArenaBlock {
    struct ArenaBlock *next;
    size_t used;
    size_t cap;
} ArenaBlock;

typedef struct {
    ArenaBlock *head;
} TempArena;

static void *arena_alloc(TempArena *a, size_t sz) {
    sz = (sz + 7u) & ~7u;
    ArenaBlock *b = a->head;
    if (!b || b->used + sz > b->cap) {
        size_t cap = sz + sizeof(ArenaBlock);
        if (cap < 256u * 1024u) cap = 256u * 1024u;
        cap = (cap + 4095u) & ~4095u;
        ArenaBlock *nb = (ArenaBlock *)nw_vmem_alloc_rw(cap);
        if (!nb) return NULL;
        nb->next = a->head;
        nb->used = (sizeof(ArenaBlock) + 7u) & ~7u;
        nb->cap = cap;
        a->head = nb;
        b = nb;
    }
    void *p = (uint8_t *)b + b->used;
    b->used += sz;
    return p;
}

static void arena_destroy(TempArena *a) {
    ArenaBlock *b = a->head;
    while (b) {
        ArenaBlock *nx = b->next;
        nw_vmem_free_rw(b, b->cap);
        b = nx;
    }
    a->head = NULL;
}

/* ---------- Binary Reader ---------- */

typedef struct { const uint8_t *buf; size_t len; size_t pos; } BinR;

static inline int br_u8(BinR *r, uint8_t *o) { if (r->pos >= r->len) return 0; *o = r->buf[r->pos++]; return 1; }

static int br_uleb32(BinR *r, uint32_t *o) {
    uint32_t res = 0; unsigned s = 0;
    for (int i = 0; i < 5; i++) {
        if (r->pos >= r->len) return 0;
        uint8_t b = r->buf[r->pos++];
        res |= (uint32_t)(b & 0x7Fu) << s;
        if (!(b & 0x80u)) { *o = res; return 1; }
        s += 7;
    }
    return 0;
}

static int br_sleb32(BinR *r, int32_t *o) {
    uint32_t res = 0; unsigned s = 0;
    for (int i = 0; i < 5; i++) {
        if (r->pos >= r->len) return 0;
        uint8_t b = r->buf[r->pos++];
        res |= (uint32_t)(b & 0x7Fu) << s; s += 7;
        if (!(b & 0x80u)) { if (s < 32 && (b & 0x40u)) res |= (~0u << s); *o = (int32_t)res; return 1; }
    }
    return 0;
}

static int br_sleb64(BinR *r, int64_t *o) {
    uint64_t res = 0; unsigned s = 0;
    for (int i = 0; i < 10; i++) {
        if (r->pos >= r->len) return 0;
        uint8_t b = r->buf[r->pos++];
        res |= (uint64_t)(b & 0x7Fu) << s; s += 7;
        if (!(b & 0x80u)) { if (s < 64 && (b & 0x40u)) res |= (~0ULL << s); *o = (int64_t)res; return 1; }
    }
    return 0;
}

static int br_str(BinR *r, const char **p, uint32_t *n) {
    uint32_t len = 0;
    if (!br_uleb32(r, &len) || len > r->len - r->pos) return 0;
    *p = (const char *)(r->buf + r->pos); *n = len; r->pos += len; return 1;
}

typedef struct { uint8_t kind; uint8_t nullable; int32_t heap_type; } RawValType;

static int br_valtype(BinR *r, RawValType *o) {
    uint8_t b = 0;
    if (!br_u8(r, &b)) return 0;
    o->nullable = 0; o->heap_type = 0;
    switch (b) {
        case 0x7F: o->kind = NW_VAL_I32; return 1;
        case 0x7E: o->kind = NW_VAL_I64; return 1;
        case 0x7D: o->kind = NW_VAL_F32; return 1;
        case 0x7C: o->kind = NW_VAL_F64; return 1;
        case 0x7B: o->kind = NW_VAL_I64; return 1;
        case 0x63: o->kind = NW_VAL_REF; o->nullable = 1; return br_sleb32(r, &o->heap_type);
        case 0x64: o->kind = NW_VAL_REF; o->nullable = 0; return br_sleb32(r, &o->heap_type);
        default:
            if (b >= 0x69 && b <= 0x74) {
                o->kind = NW_VAL_REF; o->nullable = 1;
                o->heap_type = (int32_t)(int8_t)(b | 0x80u);
                return 1;
            }
            return 0;
    }
}

static int br_storagetype(BinR *r, RawValType *o) {
    if (r->pos >= r->len) return 0;
    uint8_t pk = r->buf[r->pos];
    if (pk == 0x78) { r->pos++; *o = (RawValType){ NW_VAL_I8, 0, 0 }; return 1; }
    if (pk == 0x77) { r->pos++; *o = (RawValType){ NW_VAL_I16, 0, 0 }; return 1; }
    return br_valtype(r, o);
}

static int br_limits(BinR *r, uint32_t *lo, uint32_t *hi, int *hm) {
    uint8_t fl = 0;
    if (!br_u8(r, &fl) || !br_uleb32(r, lo)) return 0;
    *hm = (fl & 1u) != 0; *hi = 0;
    if (*hm && !br_uleb32(r, hi)) return 0;
    return 1;
}

static uint32_t valkind_size(uint8_t k) {
    switch (k) {
        case NW_VAL_I8: return 1; case NW_VAL_I16: return 2;
        case NW_VAL_I64: case NW_VAL_F64: return 8;
        default: return 4;
    }
}

/* ---------- Hash & Build Context ---------- */

static uint64_t fnv1a_bytes(const uint8_t *p, size_t n) {
    uint64_t h = 14695981039346656037ULL;
    for (size_t i = 0; i < n; i++) { h ^= p[i]; h *= 1099511628211ULL; }
    return h ? h : 1ULL;
}

static uint64_t hash_mf(const char *m, size_t ml, const char *f, size_t fl) {
    uint64_t h = 14695981039346656037ULL;
    for (size_t i = 0; i < ml; i++) { h ^= (uint8_t)m[i]; h *= 1099511628211ULL; }
    h ^= 0xFFu; h *= 1099511628211ULL;
    for (size_t i = 0; i < fl; i++) { h ^= (uint8_t)f[i]; h *= 1099511628211ULL; }
    return h ? h : 1ULL;
}

typedef struct { uint64_t hash; const uint8_t *key; uint32_t klen; uint32_t base_id; } RecEnt;
typedef struct {
    uint64_t hash; const char *m; uint32_t ml; const char *f; uint32_t fl;
    uint8_t kind; uint32_t idx;
} ExpEnt;

typedef struct {
    char     mod_name[64];
    char     field_name[64];
    uint32_t func_id;
} HostBinding;

typedef struct {
    uint32_t  rt_file_idx; /* UINT32_MAX for root module */
    uint32_t *type_map;    uint32_t type_count;
    uint32_t *func_map;    uint32_t func_count;
    uint32_t *global_map;  uint32_t global_count;
    uint32_t *tag_map;     uint32_t tag_count;
    NwDataSeg *data_segs;  uint32_t data_seg_count;
    int32_t   start_func_id;
} BuildMod;

typedef struct {
    char     name[128];
    uint8_t  kind;
    uint8_t  pad[3];
    uint32_t index;
} BuildRootExport;

typedef struct {
    uint32_t table_idx;
    uint32_t func_ref;
} BuildElemInit;

typedef struct {
    TempArena       arena;
    RecEnt         *rec_tab;   size_t rec_cap, rec_cnt;
    ExpEnt         *exp_tab;   size_t exp_cap, exp_cnt;

    NwCanonType    *types;     uint32_t type_cnt, type_cap;
    NwFieldDesc    *fields;    uint32_t field_cnt, field_cap;
    uint8_t        *sigs;      uint32_t sig_cnt, sig_cap;
    NwFuncMeta     *funcs;     uint32_t func_cnt, func_cap;
    NwGlobalMeta   *gmetas;    uint32_t g_cnt, g_cap;
    uint64_t       *g_init_vals;

    uint32_t        tag_cnt;
    uint32_t        tag_types[NW_MAX_TAGS];
    int             has_mem;
    uint32_t        mem_init_pages, mem_max_pages;

    int             has_table;
    uint32_t        table_init, table_max;
    BuildElemInit  *elem_inits;
    uint32_t        elem_init_cnt, elem_init_cap;

    HostBinding     hosts[NW_MAX_HOST_SLOTS];
    uint32_t        host_cnt;

    BuildMod        mods[96];
    uint32_t        mod_cnt;

    BuildRootExport *root_exports;
    uint32_t        root_export_cnt, root_export_cap;

    int32_t         ext_fns[12];
} BuildCtx;

static void *vmem_grow(void *old_p, size_t old_bytes, size_t new_bytes) {
    new_bytes = (new_bytes + 4095u) & ~4095u;
    void *np = nw_vmem_alloc_rw(new_bytes);
    if (!np) return NULL;
    if (old_p && old_bytes > 0) {
        memcpy(np, old_p, old_bytes);
        nw_vmem_free_rw(old_p, (old_bytes + 4095u) & ~4095u);
    }
    return np;
}

static void build_ctx_destroy(BuildCtx *b) {
    if (b->rec_tab)     nw_vmem_free_rw(b->rec_tab,     (b->rec_cap * sizeof(RecEnt) + 4095u) & ~4095u);
    if (b->exp_tab)     nw_vmem_free_rw(b->exp_tab,     (b->exp_cap * sizeof(ExpEnt) + 4095u) & ~4095u);
    if (b->types)       nw_vmem_free_rw(b->types,       (b->type_cap * sizeof(NwCanonType) + 4095u) & ~4095u);
    if (b->fields)      nw_vmem_free_rw(b->fields,      (b->field_cap * sizeof(NwFieldDesc) + 4095u) & ~4095u);
    if (b->sigs)        nw_vmem_free_rw(b->sigs,        (b->sig_cap + 4095u) & ~4095u);
    if (b->funcs)       nw_vmem_free_rw(b->funcs,       (b->func_cap * sizeof(NwFuncMeta) + 4095u) & ~4095u);
    if (b->gmetas)      nw_vmem_free_rw(b->gmetas,      (b->g_cap * sizeof(NwGlobalMeta) + 4095u) & ~4095u);
    if (b->g_init_vals) nw_vmem_free_rw(b->g_init_vals, (b->g_cap * sizeof(uint64_t) + 4095u) & ~4095u);
    free(b->root_exports);
    free(b->elem_inits);
    arena_destroy(&b->arena);
}

static int bc_ensure_types(BuildCtx *b, uint32_t ex) {
    if (b->type_cnt + ex <= b->type_cap) return 1;
    uint32_t nc = b->type_cap ? b->type_cap * 2 : 16384;
    while (nc < b->type_cnt + ex) nc *= 2;
    NwCanonType *np = (NwCanonType *)vmem_grow(b->types, b->type_cap * sizeof(NwCanonType), nc * sizeof(NwCanonType));
    if (!np) return 0;
    b->types = np; b->type_cap = nc; return 1;
}
static int bc_ensure_fields(BuildCtx *b, uint32_t ex) {
    if (b->field_cnt + ex <= b->field_cap) return 1;
    uint32_t nc = b->field_cap ? b->field_cap * 2 : 65536;
    while (nc < b->field_cnt + ex) nc *= 2;
    NwFieldDesc *np = (NwFieldDesc *)vmem_grow(b->fields, b->field_cap * sizeof(NwFieldDesc), nc * sizeof(NwFieldDesc));
    if (!np) return 0;
    b->fields = np; b->field_cap = nc; return 1;
}
static int bc_ensure_sigs(BuildCtx *b, uint32_t ex) {
    if (b->sig_cnt + ex <= b->sig_cap) return 1;
    uint32_t nc = b->sig_cap ? b->sig_cap * 2 : 32768;
    while (nc < b->sig_cnt + ex) nc *= 2;
    uint8_t *np = (uint8_t *)vmem_grow(b->sigs, b->sig_cap, nc);
    if (!np) return 0;
    b->sigs = np; b->sig_cap = nc; return 1;
}
static int bc_ensure_funcs(BuildCtx *b, uint32_t ex) {
    if (b->func_cnt + ex <= b->func_cap) return 1;
    uint32_t nc = b->func_cap ? b->func_cap * 2 : 32768;
    while (nc < b->func_cnt + ex) nc *= 2;
    NwFuncMeta *np = (NwFuncMeta *)vmem_grow(b->funcs, b->func_cap * sizeof(NwFuncMeta), nc * sizeof(NwFuncMeta));
    if (!np) return 0;
    b->funcs = np; b->func_cap = nc; return 1;
}
static int bc_ensure_globals(BuildCtx *b, uint32_t ex) {
    if (b->g_cnt + ex <= b->g_cap) return 1;
    uint32_t nc = b->g_cap ? b->g_cap * 2 : 8192;
    while (nc < b->g_cnt + ex) nc *= 2;
    NwGlobalMeta *gm = (NwGlobalMeta *)vmem_grow(b->gmetas, b->g_cap * sizeof(NwGlobalMeta), nc * sizeof(NwGlobalMeta));
    uint64_t *gv = (uint64_t *)vmem_grow(b->g_init_vals, b->g_cap * sizeof(uint64_t), nc * sizeof(uint64_t));
    if (!gm || !gv) return 0;
    b->gmetas = gm; b->g_init_vals = gv; b->g_cap = nc; return 1;
}

static int bc_add_root_export(BuildCtx *b, const char *name, uint32_t len, uint8_t kind, uint32_t index) {
    if (len == 0 || len >= 128) return 1;
    /* Overwrite if duplicate name (e.g. root overrides runtime) */
    for (uint32_t i = 0; i < b->root_export_cnt; i++) {
        if (b->root_exports[i].kind == kind &&
            strlen(b->root_exports[i].name) == len &&
            memcmp(b->root_exports[i].name, name, len) == 0) {
            b->root_exports[i].index = index;
            return 1;
        }
    }
    if (b->root_export_cnt >= b->root_export_cap) {
        uint32_t nc = b->root_export_cap ? b->root_export_cap * 2u : 64u;
        BuildRootExport *ne = (BuildRootExport *)realloc(b->root_exports, nc * sizeof(BuildRootExport));
        if (!ne) return 0;
        b->root_exports = ne; b->root_export_cap = nc;
    }
    BuildRootExport *e = &b->root_exports[b->root_export_cnt++];
    memset(e, 0, sizeof(*e));
    memcpy(e->name, name, len);
    e->name[len] = '\0';
    e->kind = kind;
    e->index = index;
    return 1;
}

static int bc_add_elem_init(BuildCtx *b, uint32_t tidx, uint32_t fref) {
    if (b->elem_init_cnt >= b->elem_init_cap) {
        uint32_t nc = b->elem_init_cap ? b->elem_init_cap * 2u : 64u;
        BuildElemInit *ne = (BuildElemInit *)realloc(b->elem_inits, nc * sizeof(BuildElemInit));
        if (!ne) return 0;
        b->elem_inits = ne; b->elem_init_cap = nc;
    }
    b->elem_inits[b->elem_init_cnt++] = (BuildElemInit){ tidx, fref };
    return 1;
}

static int rec_put(BuildCtx *b, const uint8_t *key, uint32_t kl, uint64_t h, uint32_t id) {
    if (b->rec_cnt * 2 >= b->rec_cap) {
        size_t nc = b->rec_cap ? b->rec_cap * 2 : 16384;
        RecEnt *nt = (RecEnt *)nw_vmem_alloc_rw((nc * sizeof(RecEnt) + 4095u) & ~4095u);
        if (!nt) return 0;
        size_t m = nc - 1;
        for (size_t i = 0; i < b->rec_cap; i++) {
            if (!b->rec_tab[i].key) continue;
            size_t s = (size_t)b->rec_tab[i].hash & m;
            while (nt[s].key) s = (s + 1) & m;
            nt[s] = b->rec_tab[i];
        }
        if (b->rec_tab) nw_vmem_free_rw(b->rec_tab, (b->rec_cap * sizeof(RecEnt) + 4095u) & ~4095u);
        b->rec_tab = nt; b->rec_cap = nc;
    }
    uint8_t *kc = (uint8_t *)arena_alloc(&b->arena, kl);
    if (!kc) return 0;
    memcpy(kc, key, kl);
    size_t m = b->rec_cap - 1, s = (size_t)h & m;
    while (b->rec_tab[s].key) s = (s + 1) & m;
    b->rec_tab[s] = (RecEnt){ h, kc, kl, id };
    b->rec_cnt++;
    return 1;
}

static int rec_get(const BuildCtx *b, const uint8_t *key, uint32_t kl, uint64_t h, uint32_t *out) {
    if (!b->rec_cap) return 0;
    size_t m = b->rec_cap - 1, s = (size_t)h & m;
    while (b->rec_tab[s].key) {
        if (b->rec_tab[s].hash == h && b->rec_tab[s].klen == kl && memcmp(b->rec_tab[s].key, key, kl) == 0) {
            *out = b->rec_tab[s].base_id; return 1;
        }
        s = (s + 1) & m;
    }
    return 0;
}

static int exp_put(BuildCtx *b, const char *mn, uint32_t ml, const char *fn, uint32_t fl, uint8_t k, uint32_t idx) {
    if (b->exp_cnt * 2 >= b->exp_cap) {
        size_t nc = b->exp_cap ? b->exp_cap * 2 : 32768;
        ExpEnt *nt = (ExpEnt *)nw_vmem_alloc_rw((nc * sizeof(ExpEnt) + 4095u) & ~4095u);
        if (!nt) return 0;
        size_t m = nc - 1;
        for (size_t i = 0; i < b->exp_cap; i++) {
            if (!b->exp_tab[i].m) continue;
            size_t s = (size_t)b->exp_tab[i].hash & m;
            while (nt[s].m) s = (s + 1) & m;
            nt[s] = b->exp_tab[i];
        }
        if (b->exp_tab) nw_vmem_free_rw(b->exp_tab, (b->exp_cap * sizeof(ExpEnt) + 4095u) & ~4095u);
        b->exp_tab = nt; b->exp_cap = nc;
    }
    uint64_t h = hash_mf(mn, ml, fn, fl);
    size_t m = b->exp_cap - 1, s = (size_t)h & m;
    while (b->exp_tab[s].m) {
        if (b->exp_tab[s].hash == h && b->exp_tab[s].ml == ml && b->exp_tab[s].fl == fl &&
            memcmp(b->exp_tab[s].m, mn, ml) == 0 && memcmp(b->exp_tab[s].f, fn, fl) == 0) {
            b->exp_tab[s].kind = k; b->exp_tab[s].idx = idx; return 1;
        }
        s = (s + 1) & m;
    }
    char *mc = (char *)arena_alloc(&b->arena, ml);
    char *fc = (char *)arena_alloc(&b->arena, fl);
    if (!mc || !fc) return 0;
    memcpy(mc, mn, ml); memcpy(fc, fn, fl);
    b->exp_tab[s] = (ExpEnt){ h, mc, ml, fc, fl, k, idx };
    b->exp_cnt++;
    return 1;
}

static const ExpEnt *exp_get(const BuildCtx *b, const char *mn, uint32_t ml, const char *fn, uint32_t fl) {
    if (!b->exp_cap) return NULL;
    uint64_t h = hash_mf(mn, ml, fn, fl);
    size_t m = b->exp_cap - 1, s = (size_t)h & m;
    while (b->exp_tab[s].m) {
        if (b->exp_tab[s].hash == h && b->exp_tab[s].ml == ml && b->exp_tab[s].fl == fl &&
            memcmp(b->exp_tab[s].m, mn, ml) == 0 && memcmp(b->exp_tab[s].f, fn, fl) == 0) {
            return &b->exp_tab[s];
        }
        s = (s + 1) & m;
    }
    return NULL;
}

/* ---------- Type Section Parser (Iso-Recursive Canonicalization) ---------- */

typedef struct { uint8_t *d; uint32_t len, cap; } KBuf;
static int kb_put(KBuf *k, const void *p, uint32_t n) {
    if (k->len + n > k->cap) {
        uint32_t nc = k->cap ? k->cap * 2 : 512;
        while (nc < k->len + n) nc *= 2;
        uint8_t *nd = (uint8_t *)realloc(k->d, nc); if (!nd) return 0;
        k->d = nd; k->cap = nc;
    }
    memcpy(k->d + k->len, p, n); k->len += n; return 1;
}
static int kb_u8(KBuf *k, uint8_t v)   { return kb_put(k, &v, 1); }
static int kb_u32(KBuf *k, uint32_t v) { return kb_put(k, &v, 4); }
static int kb_ht(KBuf *k, int32_t ht, uint32_t rs, uint32_t rl, const uint32_t *l2c) {
    if (ht < 0) return kb_u8(k, 1) && kb_u32(k, (uint32_t)ht);
    uint32_t u = (uint32_t)ht;
    if (u >= rs && u < rs + rl) return kb_u8(k, 2) && kb_u32(k, u - rs);
    if (u >= rs) return 0;
    return kb_u8(k, 3) && kb_u32(k, l2c[u]);
}
static int kb_vt(KBuf *k, const RawValType *v, uint32_t rs, uint32_t rl, const uint32_t *l2c) {
    if (!kb_u8(k, v->kind)) return 0;
    return v->kind == NW_VAL_REF ? (kb_u8(k, v->nullable) && kb_ht(k, v->heap_type, rs, rl, l2c)) : 1;
}

typedef struct {
    uint8_t fin, kind; int32_t sup; uint32_t ni, nr;
    RawValType *items; uint8_t *muts;
} PSub;

static int parse_sub(BinR *r, PSub *s) {
    memset(s, 0, sizeof(*s)); s->fin = 1; s->sup = -1;
    uint8_t lead = 0; if (!br_u8(r, &lead)) return 0;
    if (lead == 0x50 || lead == 0x4F) {
        s->fin = (lead == 0x4F);
        uint32_t ns = 0; if (!br_uleb32(r, &ns) || ns > 1) return 0;
        if (ns == 1) {
            uint32_t si = 0;
            if (!br_uleb32(r, &si) || si > 0x7FFFFFFFu) return 0;
            s->sup = (int32_t)si;
        }
        if (!br_u8(r, &lead)) return 0;
    }
    if (lead == 0x60) {
        s->kind = NW_TYPE_FUNC;
        uint32_t np = 0, nr = 0;
        if (!br_uleb32(r, &np) || np > 1024u) return 0;
        RawValType *tp = np ? (RawValType *)malloc(np * sizeof(RawValType)) : NULL;
        if (np && !tp) return 0;
        for (uint32_t i = 0; i < np; i++) if (!br_valtype(r, &tp[i])) { free(tp); return 0; }
        if (!br_uleb32(r, &nr) || nr > 1u) { free(tp); return 0; }
        s->items = (np + nr) ? (RawValType *)malloc((np + nr) * sizeof(RawValType)) : NULL;
        if ((np + nr) && !s->items) { free(tp); return 0; }
        if (np) memcpy(s->items, tp, np * sizeof(RawValType));
        free(tp);
        for (uint32_t i = 0; i < nr; i++) if (!br_valtype(r, &s->items[np + i])) return 0;
        s->ni = np; s->nr = nr; return 1;
    }
    if (lead == 0x5F) {
        s->kind = NW_TYPE_STRUCT;
        uint32_t nf = 0;
        if (!br_uleb32(r, &nf) || nf > 4096u) return 0;
        s->ni = nf;
        if (nf) {
            s->items = (RawValType *)malloc(nf * sizeof(RawValType));
            s->muts = (uint8_t *)malloc(nf);
            if (!s->items || !s->muts) return 0;
            for (uint32_t i = 0; i < nf; i++) if (!br_storagetype(r, &s->items[i]) || !br_u8(r, &s->muts[i])) return 0;
        }
        return 1;
    }
    if (lead == 0x5E) {
        s->kind = NW_TYPE_ARRAY; s->ni = 1;
        s->items = (RawValType *)malloc(sizeof(RawValType));
        s->muts = (uint8_t *)malloc(1);
        if (!s->items || !s->muts) return 0;
        return br_storagetype(r, &s->items[0]) && br_u8(r, &s->muts[0]);
    }
    return 0;
}

static int validate_subtype_layout(const BuildCtx *b, uint32_t sub_id, uint32_t sup_id) {
    const NwCanonType *ct = &b->types[sub_id];
    const NwCanonType *sup = &b->types[sup_id];
    if (nw_ct_final(sup) || nw_ct_kind(ct) != nw_ct_kind(sup)) return 0;
    uint8_t k = nw_ct_kind(ct);
    if (k == NW_TYPE_STRUCT) {
        if (ct->count < sup->count) return 0;
        for (uint32_t j = 0; j < sup->count; j++) {
            NwFieldDesc f1 = b->fields[ct->data_off + j];
            NwFieldDesc f2 = b->fields[sup->data_off + j];
            if (f1.kind != f2.kind || f1.offset != f2.offset) return 0;
        }
        return 1;
    }
    if (k == NW_TYPE_ARRAY) {
        return ct->size_bytes == sup->size_bytes && ct->count == sup->count;
    }
    if (ct->count != sup->count || ct->size_bytes != sup->size_bytes) return 0;
    for (uint32_t j = 0; j < sup->count; j++) {
        if (b->sigs[ct->data_off + j] != b->sigs[sup->data_off + j]) return 0;
    }
    return 1;
}

static int parse_types_bc(BuildCtx *b, BuildMod *bm, BinR *r) {
    uint32_t ng = 0;
    if (!br_uleb32(r, &ng) || ng > r->len || ng > 262144u) return 0;
    uint32_t mcap = ng + 64u, lcnt = 0;
    uint32_t *l2c = (uint32_t *)malloc(mcap * sizeof(uint32_t));
    if (!l2c) return 0;
    KBuf kb = {0};

    for (uint32_t g = 0; g < ng; g++) {
        uint32_t rl = 1;
        if (r->pos >= r->len) goto fail;
        if (r->buf[r->pos] == 0x4E) {
            r->pos++;
            if (!br_uleb32(r, &rl) || rl == 0 || rl > r->len - r->pos || rl > 65536u) goto fail;
        }
        if (lcnt > 524288u - rl) goto fail;
        if (lcnt + rl > mcap) {
            while (mcap < lcnt + rl) mcap *= 2u;
            uint32_t *g2 = (uint32_t *)realloc(l2c, mcap * sizeof(uint32_t));
            if (!g2) goto fail;
            l2c = g2;
        }
        PSub *subs = (PSub *)calloc(rl, sizeof(PSub));
        if (!subs) goto fail;
        for (uint32_t i = 0; i < rl; i++) {
            if (!parse_sub(r, &subs[i])) {
                for (uint32_t k = 0; k < rl; k++) { free(subs[k].items); free(subs[k].muts); }
                free(subs); goto fail;
            }
            if (subs[i].sup >= 0 && (uint32_t)subs[i].sup >= lcnt + i) {
                for (uint32_t k = 0; k < rl; k++) { free(subs[k].items); free(subs[k].muts); }
                free(subs); goto fail;
            }
        }
        kb.len = 0;
        if (!kb_u32(&kb, rl)) {
            for (uint32_t k = 0; k < rl; k++) { free(subs[k].items); free(subs[k].muts); }
            free(subs); goto fail;
        }
        for (uint32_t i = 0; i < rl; i++) {
            PSub *st = &subs[i];
            int ok = kb_u8(&kb, st->fin) && kb_u8(&kb, st->kind);
            if (ok && st->sup >= 0) ok = kb_u8(&kb, 1) && kb_ht(&kb, st->sup, lcnt, rl, l2c);
            else if (ok) ok = kb_u8(&kb, 0);
            ok = ok && kb_u32(&kb, st->ni) && kb_u32(&kb, st->nr);
            for (uint32_t j = 0; ok && j < st->ni + st->nr; j++) {
                ok = kb_vt(&kb, &st->items[j], lcnt, rl, l2c);
                if (ok && st->muts && j < st->ni) ok = kb_u8(&kb, st->muts[j]);
            }
            if (!ok) {
                for (uint32_t k = 0; k < rl; k++) { free(subs[k].items); free(subs[k].muts); }
                free(subs); goto fail;
            }
        }
        uint64_t h = fnv1a_bytes(kb.d, kb.len);
        uint32_t base_id = 0;
        if (!rec_get(b, kb.d, kb.len, h, &base_id)) {
            if (!bc_ensure_types(b, rl) || b->type_cnt + rl >= NW_TYPE_EXN_BOX) {
                for (uint32_t k = 0; k < rl; k++) { free(subs[k].items); free(subs[k].muts); }
                free(subs); goto fail;
            }
            base_id = b->type_cnt; b->type_cnt += rl;
            if (!rec_put(b, kb.d, kb.len, h, base_id)) {
                for (uint32_t k = 0; k < rl; k++) { free(subs[k].items); free(subs[k].muts); }
                free(subs); goto fail;
            }
            for (uint32_t i = 0; i < rl; i++) {
                PSub *st = &subs[i];
                NwCanonType *ct = &b->types[base_id + i];
                memset(ct, 0, sizeof(*ct));
                uint8_t kf = (uint8_t)(st->kind & 3u) | (st->fin ? 4u : 0u);
                if (st->sup >= 0) {
                    uint32_t su = (uint32_t)st->sup;
                    uint32_t sid = (su >= lcnt) ? (base_id + (su - lcnt)) : l2c[su];
                    if (sid >= base_id + i || b->types[sid].depth >= 254u) {
                        for (uint32_t k = 0; k < rl; k++) { free(subs[k].items); free(subs[k].muts); }
                        free(subs); goto fail;
                    }
                    ct->super_id = sid;
                    ct->depth = (uint8_t)(b->types[sid].depth + 1u);
                } else {
                    ct->super_id = NW_SUPER_NONE;
                    ct->depth = 0;
                }
                if (st->kind == NW_TYPE_FUNC) {
                    ct->count = (uint16_t)st->ni;
                    ct->size_bytes = st->nr ? st->items[st->ni].kind : NW_VAL_VOID;
                    if (!bc_ensure_sigs(b, st->ni)) {
                        for (uint32_t k = 0; k < rl; k++) { free(subs[k].items); free(subs[k].muts); }
                        free(subs); goto fail;
                    }
                    ct->data_off = b->sig_cnt;
                    for (uint32_t j = 0; j < st->ni; j++) b->sigs[b->sig_cnt++] = st->items[j].kind;
                } else if (st->kind == NW_TYPE_STRUCT) {
                    ct->count = (uint16_t)st->ni;
                    if (!bc_ensure_fields(b, st->ni)) {
                        for (uint32_t k = 0; k < rl; k++) { free(subs[k].items); free(subs[k].muts); }
                        free(subs); goto fail;
                    }
                    ct->data_off = b->field_cnt;
                    uint32_t off = NW_OBJ_HDR_BYTES;
                    for (uint32_t j = 0; j < st->ni; j++) {
                        uint8_t fk = st->items[j].kind;
                        uint32_t fsz = valkind_size(fk);
                        off = (off + fsz - 1u) & ~(fsz - 1u);
                        if (off + fsz > 65520u) {
                            for (uint32_t k = 0; k < rl; k++) { free(subs[k].items); free(subs[k].muts); }
                            free(subs); goto fail;
                        }
                        b->fields[b->field_cnt++] = (NwFieldDesc){ (uint16_t)off, fk, st->muts[j] };
                        if (fk == NW_VAL_REF) kf |= 8u;
                        off += fsz;
                    }
                    ct->size_bytes = (uint16_t)((off + 7u) & ~7u);
                } else {
                    if (st->ni < 1 || !st->items || !st->muts) {
                        for (uint32_t k = 0; k < rl; k++) { free(subs[k].items); free(subs[k].muts); }
                        free(subs); goto fail;
                    }
                    uint8_t ek = st->items[0].kind;
                    ct->count = (uint16_t)valkind_size(ek);
                    ct->size_bytes = ek;
                    if (st->muts[0]) kf |= 8u;
                }
                ct->kind_flags = kf;
                if (ct->super_id != NW_SUPER_NONE && !validate_subtype_layout(b, base_id + i, ct->super_id)) {
                    for (uint32_t k = 0; k < rl; k++) { free(subs[k].items); free(subs[k].muts); }
                    free(subs); goto fail;
                }
            }
        }
        for (uint32_t i = 0; i < rl; i++) l2c[lcnt + i] = base_id + i;
        lcnt += rl;
        for (uint32_t k = 0; k < rl; k++) { free(subs[k].items); free(subs[k].muts); }
        free(subs);
    }
    free(kb.d);
    bm->type_map = lcnt ? (uint32_t *)arena_alloc(&b->arena, lcnt * sizeof(uint32_t)) : NULL;
    if (lcnt && !bm->type_map) { free(l2c); return 0; }
    if (lcnt) memcpy(bm->type_map, l2c, lcnt * sizeof(uint32_t));
    bm->type_count = lcnt;
    free(l2c);
    return 1;
fail:
    free(kb.d); free(l2c); return 0;
}

static int scan_const_bc(const BuildCtx *b, const BuildMod *bm, uint32_t init_g_count, BinR *r, int *has_gc) {
    *has_gc = 0;
    while (r->pos < r->len) {
        uint8_t op = r->buf[r->pos++];
        if (op == 0x0B) return 1;
        if (op == 0xFB) {
            uint32_t sub = 0; if (!br_uleb32(r, &sub)) return 0;
            *has_gc = 1;
            uint32_t x, y;
            if (sub == 0 || sub == 1 || sub == 6 || sub == 7) {
                if (!br_uleb32(r, &x) || x >= bm->type_count) return 0;
            } else if (sub == 8) {
                if (!br_uleb32(r, &x) || !br_uleb32(r, &y) || x >= bm->type_count || y > 512u) return 0;
            } else if (sub != 28) {
                return 0;
            }
        } else if (op == 0x41) { int32_t v; if (!br_sleb32(r, &v)) return 0; }
        else if (op == 0x42)   { int64_t v; if (!br_sleb64(r, &v)) return 0; }
        else if (op == 0x43)   { if (r->pos + 4 > r->len) return 0; r->pos += 4; }
        else if (op == 0x44)   { if (r->pos + 8 > r->len) return 0; r->pos += 8; }
        else if (op == 0xD0)   { int32_t v; if (!br_sleb32(r, &v)) return 0; }
        else if (op == 0xD2)   { uint32_t v; if (!br_uleb32(r, &v) || v >= bm->func_count) return 0; }
        else if (op == 0x23) {
            uint32_t gi = 0; if (!br_uleb32(r, &gi) || gi >= init_g_count) return 0;
            if (b->gmetas[bm->global_map[gi]].flags & 2u) *has_gc = 1;
        } else if (op != 0x6A && op != 0x6B && op != 0x6C && op != 0x7C && op != 0x7D && op != 0x7E) return 0;
    }
    return 0;
}

static int eval_scalar_bc(
    const BuildCtx *b, const BuildMod *bm, uint32_t init_g_count, BinR *r,
    int expect_ref, uint64_t *out
) {
    uint64_t st[32]; uint8_t is_ref[32]; int sp = 0;
    while (r->pos < r->len) {
        uint8_t op = r->buf[r->pos++];
        if (op == 0x0B) {
            if (sp != 1 || is_ref[0] != (uint8_t)(expect_ref ? 1 : 0)) return 0;
            *out = st[0]; return 1;
        }
        if (op == 0x41) { int32_t v; if (sp >= 32 || !br_sleb32(r, &v)) return 0; is_ref[sp] = 0; st[sp++] = (uint32_t)v; }
        else if (op == 0x42) { int64_t v; if (sp >= 32 || !br_sleb64(r, &v)) return 0; is_ref[sp] = 0; st[sp++] = (uint64_t)v; }
        else if (op == 0x43) { uint32_t v; if (sp >= 32 || r->pos + 4 > r->len) return 0; memcpy(&v, r->buf + r->pos, 4); r->pos += 4; is_ref[sp] = 0; st[sp++] = v; }
        else if (op == 0x44) { uint64_t v; if (sp >= 32 || r->pos + 8 > r->len) return 0; memcpy(&v, r->buf + r->pos, 8); r->pos += 8; is_ref[sp] = 0; st[sp++] = v; }
        else if (op == 0xD0) { int32_t v; if (sp >= 32 || !br_sleb32(r, &v)) return 0; is_ref[sp] = 1; st[sp++] = NW_REF_NULL; }
        else if (op == 0xD2) { uint32_t fi; if (sp >= 32 || !br_uleb32(r, &fi) || fi >= bm->func_count) return 0; is_ref[sp] = 1; st[sp++] = NW_MAKE_FUNC(bm->func_map[fi]); }
        else if (op == 0x23) {
            uint32_t gi; if (sp >= 32 || !br_uleb32(r, &gi) || gi >= init_g_count) return 0;
            uint32_t ggid = bm->global_map[gi];
            if (b->gmetas[ggid].flags & 2u) return 0;
            is_ref[sp] = (b->gmetas[ggid].kind == NW_VAL_REF) ? 1 : 0;
            st[sp++] = b->g_init_vals[ggid];
        } else if (op == 0x6A || op == 0x6B || op == 0x6C || op == 0x7C || op == 0x7D || op == 0x7E) {
            if (sp < 2 || is_ref[sp - 1] || is_ref[sp - 2]) return 0;
            uint64_t x = st[--sp];
            if (op == 0x6A) st[sp - 1] = (uint32_t)((uint32_t)st[sp - 1] + (uint32_t)x);
            else if (op == 0x6B) st[sp - 1] = (uint32_t)((uint32_t)st[sp - 1] - (uint32_t)x);
            else if (op == 0x6C) st[sp - 1] = (uint32_t)((uint32_t)st[sp - 1] * (uint32_t)x);
            else if (op == 0x7C) st[sp - 1] += x;
            else if (op == 0x7D) st[sp - 1] -= x;
            else st[sp - 1] *= x;
        } else return 0;
    }
    return 0;
}

static void match_ext_abi_export(BuildCtx *b, const char *en, uint32_t el, uint32_t gi) {
    const char *s = NULL;
    size_t sl = 0;
    if (el > 21 && memcmp(en, "__nanowasm_extension_", 21) == 0) {
        s = en + 21; sl = el - 21;
    } else if (el > 21 && memcmp(en, "__wasmtime_extension_", 21) == 0) {
        s = en + 21; sl = el - 21;
    } else {
        return;
    }
    static const char *names[11] = {
        "argument_prepare", "argument_window", "argument_commit", "start", "poll",
        "next_wake_millis", "cancel", "result_length", "result_window", "error_length", "error_window"
    };
    for (int n = 0; n < 11; n++) {
        if (strlen(names[n]) == sl && memcmp(s, names[n], sl) == 0) {
            b->ext_fns[1 + n] = (int32_t)gi;
            return;
        }
    }
}

static int link_module_bc(
    NwVM *vm, BuildCtx *b, const char *mod_name, uint32_t rt_file_idx,
    const uint8_t *wasm, size_t wlen, int is_ext
) {
    if (wlen < 8 || memcmp(wasm, "\0asm", 4) != 0) {
        nw_set_error(vm, "invalid wasm header in %s", mod_name);
        return 0;
    }
    uint32_t ver = 0;
    memcpy(&ver, wasm + 4, 4);
    if (ver != 1u) {
        nw_set_error(vm, "unsupported wasm version %u in %s", ver, mod_name);
        return 0;
    }
    if (b->mod_cnt >= 96) {
        nw_set_error(vm, "too many linked wasm modules");
        return 0;
    }
    uint16_t mid = (uint16_t)b->mod_cnt++;
    BuildMod *bm = &b->mods[mid];
    memset(bm, 0, sizeof(*bm));
    bm->rt_file_idx = rt_file_idx;
    bm->start_func_id = -1;

    struct { size_t off, len; } secs[16];
    memset(secs, 0, sizeof(secs));
    BinR r = {wasm, wlen, 8};
    while (r.pos < r.len) {
        uint8_t sid = 0; uint32_t ssz = 0;
        if (!br_u8(&r, &sid) || !br_uleb32(&r, &ssz) || ssz > r.len - r.pos) {
            nw_set_error(vm, "malformed wasm section in %s", mod_name);
            return 0;
        }
        if (sid > 0 && sid < 16) { secs[sid].off = r.pos; secs[sid].len = ssz; }
        r.pos += ssz;
    }

    if (secs[1].len > 0) {
        BinR sr = {wasm + secs[1].off, secs[1].len, 0};
        if (!parse_types_bc(b, bm, &sr)) { nw_set_error(vm, "type parse err in %s", mod_name); return 0; }
    }

    uint32_t im_f = 0, im_g = 0, im_t = 0, im_mem = 0, im_tab = 0;
    uint32_t df_f = 0, df_g = 0, df_t = 0;
    if (secs[3].len)  { BinR sr = {wasm + secs[3].off, secs[3].len, 0}; if (!br_uleb32(&sr, &df_f) || df_f > sr.len || df_f > 262144u) return 0; }
    if (secs[6].len)  { BinR sr = {wasm + secs[6].off, secs[6].len, 0}; if (!br_uleb32(&sr, &df_g) || df_g > sr.len || df_g > 262144u) return 0; }
    if (secs[13].len) { BinR sr = {wasm + secs[13].off, secs[13].len, 0}; if (!br_uleb32(&sr, &df_t) || df_t > sr.len || df_t > NW_MAX_TAGS) return 0; }
    if (secs[2].len) {
        BinR sr = {wasm + secs[2].off, secs[2].len, 0};
        uint32_t c = 0; if (!br_uleb32(&sr, &c) || c > sr.len || c > 262144u) return 0;
        for (uint32_t i = 0; i < c; i++) {
            const char *mn = NULL, *fn = NULL; uint32_t ml = 0, fl = 0; uint8_t k = 0;
            if (!br_str(&sr, &mn, &ml) || !br_str(&sr, &fn, &fl) || !br_u8(&sr, &k)) return 0;
            if (k == 0) { uint32_t x; if (!br_uleb32(&sr, &x)) return 0; im_f++; }
            else if (k == 1) { RawValType v; uint32_t x, y; int h; if (!br_valtype(&sr, &v) || !br_limits(&sr, &x, &y, &h)) return 0; im_tab++; }
            else if (k == 2) { uint32_t x, y; int h; if (!br_limits(&sr, &x, &y, &h)) return 0; im_mem++; }
            else if (k == 3) { RawValType v; uint8_t m; if (!br_valtype(&sr, &v) || !br_u8(&sr, &m)) return 0; im_g++; }
            else if (k == 4) { uint8_t a; uint32_t x; if (!br_u8(&sr, &a) || !br_uleb32(&sr, &x)) return 0; im_t++; }
            else return 0;
        }
    }

    /* Validate table section (reject > 1 table per module) */
    if (secs[4].len) {
        BinR sr = {wasm + secs[4].off, secs[4].len, 0};
        uint32_t tc = 0; if (!br_uleb32(&sr, &tc) || tc > sr.len) return 0;
        if (tc + im_tab > 1u) {
            nw_set_error(vm, "multi-table module rejected (%u tables)", tc + im_tab);
            return 0;
        }
        for (uint32_t i = 0; i < tc; i++) {
            RawValType vt; uint32_t lo = 0, hi = 0; int hm = 0;
            if (!br_valtype(&sr, &vt) || !br_limits(&sr, &lo, &hi, &hm)) return 0;
            if (vt.kind != NW_VAL_REF || (hm && hi < lo)) return 0;
            if (vm && vm->limits.max_table_elements > 0 && lo > vm->limits.max_table_elements) {
                nw_set_error(vm, "table initial size %u exceeds max_table_elements %llu",
                             lo, (unsigned long long)vm->limits.max_table_elements);
                return 0;
            }
            if (!b->has_table) {
                b->has_table = 1;
                b->table_init = lo;
                b->table_max = hm ? hi : (vm && vm->limits.max_table_elements ? (uint32_t)vm->limits.max_table_elements : 1000000u);
            }
        }
    }

    /* Validate memory section (reject > 1 memory per module) */
    if (secs[5].len) {
        BinR sr = {wasm + secs[5].off, secs[5].len, 0};
        uint32_t mc = 0; if (!br_uleb32(&sr, &mc) || mc > sr.len) return 0;
        if (mc + im_mem > 1u) {
            nw_set_error(vm, "multi-memory module rejected (%u memories)", mc + im_mem);
            return 0;
        }
        for (uint32_t i = 0; i < mc; i++) {
            uint32_t lo = 0, hi = 0; int hm = 0;
            if (!br_limits(&sr, &lo, &hi, &hm) || lo > 65536u || (hm && hi < lo)) return 0;
            if (!b->has_mem) { b->has_mem = 1; b->mem_init_pages = lo; b->mem_max_pages = hm ? hi : 65536u; }
        }
    }

    bm->func_count = im_f + df_f;
    bm->func_map = bm->func_count ? (uint32_t *)arena_alloc(&b->arena, bm->func_count * sizeof(uint32_t)) : NULL;
    if (bm->func_count && !bm->func_map) return 0;
    bm->global_count = im_g + df_g;
    bm->global_map = bm->global_count ? (uint32_t *)arena_alloc(&b->arena, bm->global_count * sizeof(uint32_t)) : NULL;
    if (bm->global_count && !bm->global_map) return 0;
    bm->tag_count = im_t + df_t;
    bm->tag_map = bm->tag_count ? (uint32_t *)arena_alloc(&b->arena, bm->tag_count * sizeof(uint32_t)) : NULL;
    if (bm->tag_count && !bm->tag_map) return 0;

    if (secs[2].len) {
        BinR sr = {wasm + secs[2].off, secs[2].len, 0};
        uint32_t c = 0; if (!br_uleb32(&sr, &c)) return 0;
        uint32_t fi = 0, gi = 0, ti = 0;
        for (uint32_t i = 0; i < c; i++) {
            const char *mn = NULL, *fn = NULL; uint32_t ml = 0, fl = 0; uint8_t k = 0;
            if (!br_str(&sr, &mn, &ml) || !br_str(&sr, &fn, &fl) || !br_u8(&sr, &k)) return 0;
            if (k == 0) {
                uint32_t lti = 0; if (!br_uleb32(&sr, &lti) || lti >= bm->type_count) return 0;
                if (nw_ct_kind(&b->types[bm->type_map[lti]]) != NW_TYPE_FUNC) return 0;
                const ExpEnt *ex = exp_get(b, mn, ml, fn, fl);
                if (ex && ex->kind == 0) {
                    const NwCanonType *et = &b->types[b->funcs[ex->idx].type_id];
                    const NwCanonType *it = &b->types[bm->type_map[lti]];
                    if (et->count != it->count || et->size_bytes != it->size_bytes) return 0;
                    for (uint32_t p = 0; p < et->count; p++) {
                        if (b->sigs[et->data_off + p] != b->sigs[it->data_off + p]) return 0;
                    }
                    bm->func_map[fi++] = ex->idx;
                } else {
                    if (b->host_cnt >= NW_MAX_HOST_SLOTS || !bc_ensure_funcs(b, 1)) return 0;
                    uint32_t gid = b->func_cnt++;
                    b->funcs[gid] = (NwFuncMeta){ 0, 0, bm->type_map[lti], mid, NW_FUNC_FLAG_HOST, 0 };
                    HostBinding *hb = &b->hosts[b->host_cnt++];
                    size_t mc = ml < 63 ? ml : 63, fc = fl < 63 ? fl : 63;
                    memcpy(hb->mod_name, mn, mc); hb->mod_name[mc] = '\0';
                    memcpy(hb->field_name, fn, fc); hb->field_name[fc] = '\0';
                    hb->func_id = gid;
                    bm->func_map[fi++] = gid;
                }
            } else if (k == 1) { RawValType v; uint32_t x, y; int h; if (!br_valtype(&sr, &v) || !br_limits(&sr, &x, &y, &h)) return 0; }
            else if (k == 2) { uint32_t x, y; int h; if (!br_limits(&sr, &x, &y, &h)) return 0; }
            else if (k == 3) {
                RawValType v; uint8_t m; if (!br_valtype(&sr, &v) || !br_u8(&sr, &m)) return 0;
                const ExpEnt *ex = exp_get(b, mn, ml, fn, fl);
                if (!ex || ex->kind != 3 || b->gmetas[ex->idx].kind != v.kind) {
                    nw_set_error(vm, "unresolved or mismatched global import in %s", mod_name);
                    return 0;
                }
                bm->global_map[gi++] = ex->idx;
            } else if (k == 4) {
                uint8_t a; uint32_t x; if (!br_u8(&sr, &a) || !br_uleb32(&sr, &x)) return 0;
                const ExpEnt *ex = exp_get(b, mn, ml, fn, fl);
                if (!ex || ex->kind != 4) { nw_set_error(vm, "unresolved tag import in %s", mod_name); return 0; }
                bm->tag_map[ti++] = ex->idx;
            }
        }
    }

    if (df_f > 0) {
        if (!secs[10].len || !bc_ensure_funcs(b, df_f)) return 0;
        BinR fr = {wasm + secs[3].off, secs[3].len, 0};
        BinR cr = {wasm + secs[10].off, secs[10].len, 0};
        uint32_t fc = 0, cc = 0;
        if (!br_uleb32(&fr, &fc) || !br_uleb32(&cr, &cc) || fc != cc || fc != df_f) {
            nw_set_error(vm, "function/code section count mismatch in %s", mod_name);
            return 0;
        }
        for (uint32_t i = 0; i < df_f; i++) {
            uint32_t lti = 0, bsz = 0;
            if (!br_uleb32(&fr, &lti) || lti >= bm->type_count ||
                nw_ct_kind(&b->types[bm->type_map[lti]]) != NW_TYPE_FUNC ||
                !br_uleb32(&cr, &bsz) || bsz > cr.len - cr.pos) return 0;
            uint32_t gid = b->func_cnt++;
            b->funcs[gid] = (NwFuncMeta){ (uint32_t)(secs[10].off + cr.pos), bsz, bm->type_map[lti], mid, 0, 0 };
            cr.pos += bsz;
            bm->func_map[im_f + i] = gid;
        }
    }

    if (df_t > 0) {
        BinR sr = {wasm + secs[13].off, secs[13].len, 0};
        uint32_t tc = 0; if (!br_uleb32(&sr, &tc) || tc != df_t) return 0;
        for (uint32_t i = 0; i < tc; i++) {
            uint8_t a = 0; uint32_t lti = 0;
            if (!br_u8(&sr, &a) || !br_uleb32(&sr, &lti)) return 0;
            if (b->tag_cnt >= NW_MAX_TAGS || lti >= bm->type_count) return 0;
            const NwCanonType *tt = &b->types[bm->type_map[lti]];
            if (nw_ct_kind(tt) != NW_TYPE_FUNC || tt->size_bytes != NW_VAL_VOID) return 0;
            if (tt->count > 1u || (tt->count == 1u && b->sigs[tt->data_off] != NW_VAL_REF)) return 0;
            uint32_t gt = b->tag_cnt++;
            b->tag_types[gt] = bm->type_map[lti];
            bm->tag_map[im_t + i] = gt;
        }
    }

    if (df_g > 0) {
        if (!bc_ensure_globals(b, df_g)) return 0;
        BinR sr = {wasm + secs[6].off, secs[6].len, 0};
        uint32_t gc = 0; if (!br_uleb32(&sr, &gc) || gc != df_g) return 0;
        for (uint32_t i = 0; i < gc; i++) {
            RawValType vt; uint8_t mut = 0;
            if (!br_valtype(&sr, &vt) || !br_u8(&sr, &mut)) return 0;
            size_t est = sr.pos; int hgc = 0;
            if (!scan_const_bc(b, bm, im_g + i, &sr, &hgc)) return 0;
            if (hgc && vt.kind != NW_VAL_REF) return 0;
            uint32_t ggid = b->g_cnt++;
            bm->global_map[im_g + i] = ggid;
            b->gmetas[ggid] = (NwGlobalMeta){
                (uint32_t)(secs[6].off + est), mid, vt.kind,
                (uint8_t)((mut ? 1u : 0u) | (hgc ? 2u : 0u))
            };
            if (hgc) {
                b->g_init_vals[ggid] = NW_REF_UNINIT;
            } else {
                BinR er = {wasm + secs[6].off + est, sr.pos - est, 0};
                uint64_t val = 0;
                if (!eval_scalar_bc(b, bm, im_g + i, &er, vt.kind == NW_VAL_REF, &val)) return 0;
                b->g_init_vals[ggid] = val;
            }
        }
    }

    /* Element section (section 9): active table initializers + declarative segments */
    if (secs[9].len) {
        BinR sr = {wasm + secs[9].off, secs[9].len, 0};
        uint32_t ec = 0; if (!br_uleb32(&sr, &ec) || ec > sr.len) return 0;
        for (uint32_t i = 0; i < ec; i++) {
            uint32_t flags = 0; if (!br_uleb32(&sr, &flags)) return 0;
            int is_active = ((flags & 1u) == 0);
            int has_table_idx = is_active && ((flags & 2u) != 0);
            int has_exprs = ((flags & 4u) != 0);
            uint32_t tbl_idx = 0;
            uint64_t off_v = 0;
            if (has_table_idx && !br_uleb32(&sr, &tbl_idx)) return 0;
            if (is_active && !eval_scalar_bc(b, bm, bm->global_count, &sr, 0, &off_v)) return 0;
            if ((flags & 3u) != 0) {
                if (has_exprs) { RawValType rt; if (!br_valtype(&sr, &rt)) return 0; }
                else { uint8_t ek = 0; if (!br_u8(&sr, &ek)) return 0; }
            }
            uint32_t n = 0; if (!br_uleb32(&sr, &n) || n > sr.len - sr.pos) return 0;
            for (uint32_t k = 0; k < n; k++) {
                uint32_t fref = NW_REF_NULL;
                if (has_exprs) {
                    uint64_t ev = 0;
                    if (!eval_scalar_bc(b, bm, bm->global_count, &sr, 1, &ev)) return 0;
                    fref = (uint32_t)ev;
                    if (fref != NW_REF_NULL && (!NW_REF_IS_FUNC(fref) || NW_FUNC_ID(fref) >= b->func_cnt)) return 0;
                } else {
                    uint32_t lfi = 0; if (!br_uleb32(&sr, &lfi) || lfi >= bm->func_count) return 0;
                    fref = NW_MAKE_FUNC(bm->func_map[lfi]);
                }
                if (is_active && tbl_idx == 0) {
                    uint64_t tidx = (uint64_t)(uint32_t)off_v + k;
                    if (tidx > UINT32_MAX || !bc_add_elem_init(b, (uint32_t)tidx, fref)) return 0;
                }
            }
        }
    }

    if (secs[11].len) {
        BinR sr = {wasm + secs[11].off, secs[11].len, 0};
        uint32_t dc = 0; if (!br_uleb32(&sr, &dc) || dc > sr.len || dc > 65536u) return 0;
        bm->data_seg_count = dc;
        bm->data_segs = dc ? (NwDataSeg *)arena_alloc(&b->arena, dc * sizeof(NwDataSeg)) : NULL;
        if (dc && !bm->data_segs) return 0;
        for (uint32_t i = 0; i < dc; i++) {
            uint32_t mode = 0; if (!br_uleb32(&sr, &mode)) return 0;
            if (mode == 1) {
                uint32_t dl = 0; if (!br_uleb32(&sr, &dl) || dl > sr.len - sr.pos) return 0;
                bm->data_segs[i] = (NwDataSeg){ (uint32_t)(secs[11].off + sr.pos), dl, 0, 0, 0, {0} };
                sr.pos += dl;
            } else if (mode == 0) {
                uint64_t off_v = 0; if (!eval_scalar_bc(b, bm, bm->global_count, &sr, 0, &off_v)) return 0;
                uint32_t dl = 0; if (!br_uleb32(&sr, &dl) || dl > sr.len - sr.pos) return 0;
                bm->data_segs[i] = (NwDataSeg){ (uint32_t)(secs[11].off + sr.pos), dl, (uint32_t)off_v, 1, 1, {0} };
                sr.pos += dl;
            } else {
                nw_set_error(vm, "unsupported data segment mode %u", mode);
                return 0;
            }
        }
    }

    if (secs[7].len) {
        BinR sr = {wasm + secs[7].off, secs[7].len, 0};
        uint32_t ec = 0; if (!br_uleb32(&sr, &ec) || ec > sr.len) return 0;
        uint32_t mnl = (uint32_t)strlen(mod_name);
        for (uint32_t i = 0; i < ec; i++) {
            const char *en = NULL; uint32_t el = 0, idx = 0; uint8_t k = 0;
            if (!br_str(&sr, &en, &el) || !br_u8(&sr, &k) || !br_uleb32(&sr, &idx)) return 0;
            uint32_t gi = idx;
            if (k == 0) {
                if (idx >= bm->func_count) return 0;
                gi = bm->func_map[idx];
                if (is_ext && el == 6 && memcmp(en, "_start", 6) == 0) b->ext_fns[0] = (int32_t)gi;
                match_ext_abi_export(b, en, el, gi);
                if (is_ext || (el > 21 && (memcmp(en, "__nanowasm_extension_", 21) == 0 ||
                                           memcmp(en, "__wasmtime_extension_", 21) == 0))) {
                    bc_add_root_export(b, en, el, 0, gi);
                }
            } else if (k == 2) {
                /* Exported linear memory (root OR runtime module such as <kotlin>) */
                bc_add_root_export(b, en, el, 2, 0);
            } else if (k == 3) {
                if (idx >= bm->global_count) return 0;
                gi = bm->global_map[idx];
            } else if (k == 4) {
                if (idx >= bm->tag_count) return 0;
                gi = bm->tag_map[idx];
            }
            if (!is_ext && !exp_put(b, mod_name, mnl, en, el, k, gi)) return 0;
        }
    }

    if (secs[8].len) {
        BinR sr = {wasm + secs[8].off, secs[8].len, 0};
        uint32_t sfi = 0;
        if (!br_uleb32(&sr, &sfi) || sfi >= bm->func_count) return 0;
        uint32_t gfi = bm->func_map[sfi];
        const NwCanonType *st = &b->types[b->funcs[gfi].type_id];
        if (st->count != 0 || st->size_bytes != NW_VAL_VOID) return 0;
        bm->start_func_id = (int32_t)gfi;
    }
    return 1;
}

/* ---------- Flat .nwm Image Format ---------- */

typedef struct {
    uint32_t magic;
    uint32_t version;
    uint64_t content_hash;
    uint32_t type_count;       uint32_t types_off;
    uint32_t field_count;      uint32_t fields_off;
    uint32_t sig_count;        uint32_t sigs_off;
    uint32_t func_count;       uint32_t funcs_off;
    uint32_t global_count;     uint32_t gmetas_off;
    uint32_t g_nonzero_count;  uint32_t g_nonzero_off;
    uint32_t ref_g_count;      uint32_t ref_g_off;
    uint32_t host_count;       uint32_t hosts_off;
    uint32_t mod_count;        uint32_t mods_off;
    uint32_t root_exp_count;   uint32_t root_exp_off;
    uint32_t elem_init_count;  uint32_t elem_init_off;
    uint32_t ext_wasm_len;     uint32_t ext_wasm_off;
    uint32_t tag_count;
    uint32_t tag_types[NW_MAX_TAGS];
    uint32_t has_mem;
    uint32_t mem_init_pages;
    uint32_t mem_max_pages;
    uint32_t has_table;
    uint32_t table_init;
    uint32_t table_max;
    int32_t  ext_fns[12];
} NwmHeader;

typedef struct {
    uint32_t rt_file_idx;
    int32_t  start_func_id;
    uint32_t type_count;     uint32_t type_map_off;
    uint32_t func_count;     uint32_t func_map_off;
    uint32_t global_count;   uint32_t global_map_off;
    uint32_t tag_count;      uint32_t tag_map_off;
    uint32_t data_seg_count; uint32_t data_segs_off;
} NwmModDesc;

typedef struct { uint32_t gid; uint32_t pad; uint64_t val; } NwmNonZeroGlob;

typedef struct {
    char          *name;
    const uint8_t *wasm;
    size_t         len;
    NwMappedFile   mf;
    int            is_mapped_file;
} RawRtMod;

static int scan_imports_needed(const uint8_t *wasm, size_t len, const RawRtMod *mods, size_t nmods, uint8_t *needed) {
    if (len < 8 || memcmp(wasm, "\0asm", 4) != 0) return 0;
    BinR r = {wasm, len, 8};
    while (r.pos < r.len) {
        uint8_t sid; uint32_t ssz;
        if (!br_u8(&r, &sid) || !br_uleb32(&r, &ssz) || ssz > r.len - r.pos) return 0;
        size_t send = r.pos + ssz;
        if (sid != 2) { r.pos = send; continue; }
        uint32_t cnt = 0; if (!br_uleb32(&r, &cnt)) return 0;
        for (uint32_t i = 0; i < cnt; i++) {
            const char *mn = NULL, *fn = NULL; uint32_t ml = 0, fl = 0; uint8_t k = 0;
            if (!br_str(&r, &mn, &ml) || !br_str(&r, &fn, &fl) || !br_u8(&r, &k)) return 0;
            for (size_t m = 0; m < nmods; m++) {
                if (strlen(mods[m].name) == ml && memcmp(mods[m].name, mn, ml) == 0) needed[m] = 1;
            }
            if (k == 0) { uint32_t x; if (!br_uleb32(&r, &x)) return 0; }
            else if (k == 1) { RawValType v; uint32_t x, y; int h; if (!br_valtype(&r, &v) || !br_limits(&r, &x, &y, &h)) return 0; }
            else if (k == 2) { uint32_t x, y; int h; if (!br_limits(&r, &x, &y, &h)) return 0; }
            else if (k == 3) { RawValType v; uint8_t m; if (!br_valtype(&r, &v) || !br_u8(&r, &m)) return 0; }
            else if (k == 4) { uint8_t a; uint32_t x; if (!br_u8(&r, &a) || !br_uleb32(&r, &x)) return 0; }
            else return 0;
        }
        return 1;
    }
    return 1;
}

static void mark_spi_providers_needed(const RawRtMod *mods, size_t nmods, uint8_t *needed) {
    /* If kotlinx-datetime is imported, eagerly activate its SPI zoneinfo module so TimeZone.of() works! */
    int need_datetime = 0;
    for (size_t i = 0; i < nmods; i++) {
        if (needed[i] && strstr(mods[i].name, "kotlinx-datetime") != NULL &&
            strstr(mods[i].name, "zoneinfo") == NULL) {
            need_datetime = 1;
            break;
        }
    }
    if (need_datetime) {
        for (size_t i = 0; i < nmods; i++) {
            if (strstr(mods[i].name, "kotlinx-datetime-zoneinfo") != NULL) {
                needed[i] = 1;
            }
        }
    }
}

static void make_cache_path(uint64_t content_hash, char *out, size_t cap) {
    char dir[512];
    if (g_default_cache_dir[0]) {
        snprintf(dir, sizeof(dir), "%s", g_default_cache_dir);
    } else {
        nw_default_cache_dir(dir, sizeof(dir));
    }
    nw_mkdir_p(dir);
    snprintf(out, cap, "%s/%016llx-v%u.nwm", dir, (unsigned long long)content_hash, NWM_VERSION);
}

static uint8_t *serialize_nwm_image(
    uint64_t content_hash,
    const BuildCtx *b,
    const uint8_t *ext,
    size_t ext_len,
    size_t *out_len
) {
    uint32_t nz_cnt = 0, rg_cnt = 0;
    for (uint32_t i = 0; i < b->g_cnt; i++) {
        if (b->g_init_vals[i] != 0) nz_cnt++;
        if (b->gmetas[i].kind == NW_VAL_REF) rg_cnt++;
    }

    NwmHeader hdr;
    memset(&hdr, 0, sizeof(hdr));
    hdr.magic = NWM_MAGIC;
    hdr.version = NWM_VERSION;
    hdr.content_hash = content_hash;
    hdr.tag_count = b->tag_cnt;
    memcpy(hdr.tag_types, b->tag_types, sizeof(hdr.tag_types));
    hdr.has_mem = (uint32_t)b->has_mem;
    hdr.mem_init_pages = b->mem_init_pages;
    hdr.mem_max_pages = b->mem_max_pages;
    hdr.has_table = (uint32_t)b->has_table;
    hdr.table_init = b->table_init;
    hdr.table_max = b->table_max;
    memcpy(hdr.ext_fns, b->ext_fns, sizeof(hdr.ext_fns));

    size_t pos = (sizeof(NwmHeader) + 7u) & ~7u;
    #define PLACE(cnt_f, off_f, cnt_v, elem_sz) do { \
        hdr.cnt_f = (cnt_v); hdr.off_f = (uint32_t)pos; \
        pos = (pos + (size_t)(cnt_v) * (elem_sz) + 7u) & ~7u; \
    } while (0)

    PLACE(type_count, types_off, b->type_cnt, sizeof(NwCanonType));
    PLACE(field_count, fields_off, b->field_cnt, sizeof(NwFieldDesc));
    PLACE(sig_count, sigs_off, b->sig_cnt, 1u);
    PLACE(func_count, funcs_off, b->func_cnt, sizeof(NwFuncMeta));
    PLACE(global_count, gmetas_off, b->g_cnt, sizeof(NwGlobalMeta));
    PLACE(g_nonzero_count, g_nonzero_off, nz_cnt, sizeof(NwmNonZeroGlob));
    PLACE(ref_g_count, ref_g_off, rg_cnt, sizeof(uint32_t));
    PLACE(host_count, hosts_off, b->host_cnt, sizeof(HostBinding));
    PLACE(mod_count, mods_off, b->mod_cnt, sizeof(NwmModDesc));
    PLACE(root_exp_count, root_exp_off, b->root_export_cnt, sizeof(BuildRootExport));
    PLACE(elem_init_count, elem_init_off, b->elem_init_cnt, sizeof(BuildElemInit));

    NwmModDesc mdescs[96];
    memset(mdescs, 0, sizeof(mdescs));
    for (uint32_t i = 0; i < b->mod_cnt; i++) {
        const BuildMod *bm = &b->mods[i];
        mdescs[i].rt_file_idx = bm->rt_file_idx;
        mdescs[i].start_func_id = bm->start_func_id;
        mdescs[i].type_count = bm->type_count;         mdescs[i].type_map_off = (uint32_t)pos;   pos = (pos + bm->type_count * 4u + 7u) & ~7u;
        mdescs[i].func_count = bm->func_count;         mdescs[i].func_map_off = (uint32_t)pos;   pos = (pos + bm->func_count * 4u + 7u) & ~7u;
        mdescs[i].global_count = bm->global_count;     mdescs[i].global_map_off = (uint32_t)pos; pos = (pos + bm->global_count * 4u + 7u) & ~7u;
        mdescs[i].tag_count = bm->tag_count;           mdescs[i].tag_map_off = (uint32_t)pos;    pos = (pos + bm->tag_count * 4u + 7u) & ~7u;
        mdescs[i].data_seg_count = bm->data_seg_count; mdescs[i].data_segs_off = (uint32_t)pos;  pos = (pos + bm->data_seg_count * sizeof(NwDataSeg) + 7u) & ~7u;
    }
    PLACE(ext_wasm_len, ext_wasm_off, (uint32_t)ext_len, 1u);
    #undef PLACE

    if (pos > 256ULL * 1024 * 1024) return NULL;
    size_t pg = nw_os_page_size();
    size_t alloc_len = (pos + pg - 1u) & ~(pg - 1u);
    uint8_t *img = (uint8_t *)nw_vmem_alloc_rw(alloc_len);
    if (!img) return NULL;

    memcpy(img, &hdr, sizeof(hdr));
    if (b->type_cnt)        memcpy(img + hdr.types_off,     b->types,        b->type_cnt * sizeof(NwCanonType));
    if (b->field_cnt)       memcpy(img + hdr.fields_off,    b->fields,       b->field_cnt * sizeof(NwFieldDesc));
    if (b->sig_cnt)         memcpy(img + hdr.sigs_off,      b->sigs,         b->sig_cnt);
    if (b->func_cnt)        memcpy(img + hdr.funcs_off,     b->funcs,        b->func_cnt * sizeof(NwFuncMeta));
    if (b->g_cnt)           memcpy(img + hdr.gmetas_off,    b->gmetas,       b->g_cnt * sizeof(NwGlobalMeta));
    if (b->host_cnt)        memcpy(img + hdr.hosts_off,     b->hosts,        b->host_cnt * sizeof(HostBinding));
    if (b->mod_cnt)         memcpy(img + hdr.mods_off,      mdescs,          b->mod_cnt * sizeof(NwmModDesc));
    if (b->root_export_cnt) memcpy(img + hdr.root_exp_off,  b->root_exports, b->root_export_cnt * sizeof(BuildRootExport));
    if (b->elem_init_cnt)   memcpy(img + hdr.elem_init_off, b->elem_inits,   b->elem_init_cnt * sizeof(BuildElemInit));

    NwmNonZeroGlob *nzp = (NwmNonZeroGlob *)(img + hdr.g_nonzero_off);
    uint32_t *rgp = (uint32_t *)(img + hdr.ref_g_off);
    uint32_t nzi = 0, rgi = 0;
    for (uint32_t i = 0; i < b->g_cnt; i++) {
        if (b->g_init_vals[i] != 0) nzp[nzi++] = (NwmNonZeroGlob){ i, 0, b->g_init_vals[i] };
        if (b->gmetas[i].kind == NW_VAL_REF) rgp[rgi++] = i;
    }
    for (uint32_t i = 0; i < b->mod_cnt; i++) {
        const BuildMod *bm = &b->mods[i];
        if (bm->type_count)     memcpy(img + mdescs[i].type_map_off,   bm->type_map,   bm->type_count * 4u);
        if (bm->func_count)     memcpy(img + mdescs[i].func_map_off,   bm->func_map,   bm->func_count * 4u);
        if (bm->global_count)   memcpy(img + mdescs[i].global_map_off, bm->global_map, bm->global_count * 4u);
        if (bm->tag_count)      memcpy(img + mdescs[i].tag_map_off,    bm->tag_map,    bm->tag_count * 4u);
        if (bm->data_seg_count) memcpy(img + mdescs[i].data_segs_off,  bm->data_segs,  bm->data_seg_count * sizeof(NwDataSeg));
    }
    memcpy(img + hdr.ext_wasm_off, ext, ext_len);
    *out_len = pos;
    return img;
}

static int mount_nwm_image(
    NwVM *vm,
    uint8_t *img,
    size_t img_len,
    int is_mapped_file,
    const NwMappedFile *mf,
    uint64_t expected_hash,
    const RawRtMod *rt_mods,
    size_t rt_cnt
) {
    if (img_len < sizeof(NwmHeader)) return 0;
    const NwmHeader *h = (const NwmHeader *)img;
    if (h->magic != NWM_MAGIC || h->version != NWM_VERSION || h->content_hash != expected_hash) return 0;

    vm->types = (const NwCanonType *)(img + h->types_off);
    vm->type_count = h->type_count;
    vm->fields = (const NwFieldDesc *)(img + h->fields_off);
    vm->field_count = h->field_count;
    vm->sig_bytes = img + h->sigs_off;
    vm->sig_count = h->sig_count;
    vm->funcs = (const NwFuncMeta *)(img + h->funcs_off);
    vm->func_count = h->func_count;
    vm->global_metas = (const NwGlobalMeta *)(img + h->gmetas_off);
    vm->global_count = h->global_count;
    vm->ref_global_ids = (const uint32_t *)(img + h->ref_g_off);
    vm->ref_global_count = h->ref_g_count;
    vm->tag_count = h->tag_count;
    memcpy(vm->tag_types, h->tag_types, sizeof(vm->tag_types));

    vm->ext_start_fn    = h->ext_fns[0];
    vm->ext_arg_prepare = h->ext_fns[1];
    vm->ext_arg_window  = h->ext_fns[2];
    vm->ext_arg_commit  = h->ext_fns[3];
    vm->ext_call_start  = h->ext_fns[4];
    vm->ext_call_poll   = h->ext_fns[5];
    vm->ext_next_wake   = h->ext_fns[6];
    vm->ext_cancel      = h->ext_fns[7];
    vm->ext_res_len     = h->ext_fns[8];
    vm->ext_res_win     = h->ext_fns[9];
    vm->ext_err_len     = h->ext_fns[10];
    vm->ext_err_win     = h->ext_fns[11];

    /* Root exports table */
    if (h->root_exp_count > 0) {
        const BuildRootExport *re = (const BuildRootExport *)(img + h->root_exp_off);
        vm->exports = (NwRootExport *)calloc(h->root_exp_count, sizeof(NwRootExport));
        if (!vm->exports) return 0;
        vm->export_count = h->root_exp_count;
        for (uint32_t i = 0; i < h->root_exp_count; i++) {
            vm->exports[i].name = dec_strdup_len(re[i].name, strlen(re[i].name));
            vm->exports[i].kind = re[i].kind;
            vm->exports[i].index = re[i].index;
        }
    }

    size_t pg = nw_os_page_size();
    vm->func_offs_len = ((size_t)h->func_count * sizeof(uint32_t) + pg - 1u) & ~(pg - 1u);
    if (vm->func_offs_len < pg) vm->func_offs_len = pg;
    vm->func_offs = (uint32_t *)nw_vmem_alloc_rw(vm->func_offs_len);
    if (!vm->func_offs) return 0;

    vm->globals_len = ((size_t)h->global_count * sizeof(uint64_t) + pg - 1u) & ~(pg - 1u);
    if (vm->globals_len < pg) vm->globals_len = pg;
    vm->globals = (uint64_t *)nw_vmem_alloc_rw(vm->globals_len);
    if (!vm->globals) return 0;

    const NwmNonZeroGlob *nz = (const NwmNonZeroGlob *)(img + h->g_nonzero_off);
    for (uint32_t i = 0; i < h->g_nonzero_count; i++) {
        vm->globals[nz[i].gid] = nz[i].val;
    }

    /* Bind host imports */
    const HostBinding *hb = (const HostBinding *)(img + h->hosts_off);
    vm->host_slot_count = 0;
    for (uint32_t i = 0; i < h->host_count; i++) {
        if (!nw_host_bind_import(vm, hb[i].mod_name, hb[i].field_name, hb[i].func_id)) {
            return 0;
        }
    }
    nw_exec_mark_evict_base(vm);

    if (h->has_mem && !nw_mem_init(vm, h->mem_init_pages, h->mem_max_pages)) return 0;

    /* Initialize optional funcref table + active elem segments */
    if (h->has_table) {
        vm->has_table = 1;
        vm->table_size = h->table_init;
        vm->table_max = h->table_max;
        if (h->table_init > 0) {
            vm->table_funcs = (uint32_t *)calloc(h->table_init, sizeof(uint32_t));
            if (!vm->table_funcs) return 0;
        }
        const BuildElemInit *ei = (const BuildElemInit *)(img + h->elem_init_off);
        for (uint32_t i = 0; i < h->elem_init_count; i++) {
            if (ei[i].table_idx >= vm->table_size) {
                nw_set_error(vm, "elem segment out of table bounds");
                return 0;
            }
            vm->table_funcs[ei[i].table_idx] = ei[i].func_ref;
        }
    }

    /* Mount module descriptors + apply active data segments */
    vm->module_count = h->mod_count;
    vm->modules = (NwModule *)calloc(h->mod_count, sizeof(NwModule));
    if (!vm->modules) return 0;
    const NwmModDesc *md = (const NwmModDesc *)(img + h->mods_off);
    for (uint32_t i = 0; i < h->mod_count; i++) {
        NwModule *m = &vm->modules[i];
        m->start_func_id = md[i].start_func_id;
        m->type_count = md[i].type_count;     m->type_map = (const uint32_t *)(img + md[i].type_map_off);
        m->func_count = md[i].func_count;     m->func_map = (const uint32_t *)(img + md[i].func_map_off);
        m->global_count = md[i].global_count; m->global_map = (const uint32_t *)(img + md[i].global_map_off);
        m->tag_count = md[i].tag_count;       m->tag_map = (const uint32_t *)(img + md[i].tag_map_off);
        m->data_seg_count = md[i].data_seg_count;
        if (md[i].data_seg_count > 0) {
            m->data_segs = (NwDataSeg *)malloc(md[i].data_seg_count * sizeof(NwDataSeg));
            if (!m->data_segs) return 0;
            memcpy(m->data_segs, img + md[i].data_segs_off, md[i].data_seg_count * sizeof(NwDataSeg));
        }
        if (md[i].rt_file_idx == UINT32_MAX) {
            m->wasm = img + h->ext_wasm_off;
            m->wasm_len = h->ext_wasm_len;
            m->wasm_ownership = 0;
        } else if (md[i].rt_file_idx < rt_cnt) {
            if (rt_mods[md[i].rt_file_idx].is_mapped_file) {
                m->wasm = rt_mods[md[i].rt_file_idx].wasm;
                m->wasm_len = rt_mods[md[i].rt_file_idx].len;
                m->mapped_file = rt_mods[md[i].rt_file_idx].mf;
                m->wasm_ownership = 1;
            } else {
                uint8_t *copy = (uint8_t *)malloc(rt_mods[md[i].rt_file_idx].len);
                if (!copy) return 0;
                memcpy(copy, rt_mods[md[i].rt_file_idx].wasm, rt_mods[md[i].rt_file_idx].len);
                m->wasm = copy;
                m->wasm_len = rt_mods[md[i].rt_file_idx].len;
                m->wasm_ownership = 2;
            }
        } else {
            return 0;
        }

        /* Copy active data segments into linear memory! */
        for (uint32_t d = 0; d < m->data_seg_count; d++) {
            const NwDataSeg *seg = &m->data_segs[d];
            if (!seg->is_active) continue;
            if (!vm->has_memory || (uint64_t)seg->active_mem_off + seg->len > vm->mem_size) {
                nw_set_error(vm, "active data segment out of bounds (off=%u len=%u mem=%llu)",
                             seg->active_mem_off, seg->len, (unsigned long long)vm->mem_size);
                return 0;
            }
            if (seg->len > 0) {
                memcpy(vm->mem_base + seg->active_mem_off, m->wasm + seg->off, seg->len);
            }
        }
    }
    vm->nwm_img = img;
    vm->nwm_img_len = img_len;
    vm->nwm_is_mapped_file = is_mapped_file;
    if (mf) vm->nwm_mapped_file = *mf;
    return 1;
}

/* ---------- Public VM Lifecycle & Load Entry Points ---------- */

NwVM *nw_vm_create(
    const NwLimits *limits,
    const NwHttpHandler *http,
    const NwStorageConfig *storage,
    const NwCustomHostImports *custom_imports
) {
    NwVM *vm = (NwVM *)calloc(1, sizeof(NwVM));
    if (!vm) return NULL;
    if (limits) vm->limits = *limits;
    if (vm->limits.max_memory_bytes == 0) vm->limits.max_memory_bytes = 128ULL * 1024 * 1024;
    if (vm->limits.max_gc_bytes == 0) vm->limits.max_gc_bytes = 64ULL * 1024 * 1024;
    vm->ext_start_fn = vm->ext_arg_prepare = vm->ext_arg_window = vm->ext_arg_commit = -1;
    vm->ext_call_start = vm->ext_call_poll = vm->ext_next_wake = vm->ext_cancel = -1;
    vm->ext_res_len = vm->ext_res_win = vm->ext_err_len = vm->ext_err_win = -1;

    vm->exn_cap = 256;
    vm->exn_stack = (NwExnFrame *)calloc(vm->exn_cap, sizeof(NwExnFrame));
    if (!vm->exn_stack ||
        !nw_gc_init(vm) ||
        !nw_exec_init(vm) ||
        !nw_host_init(vm, http, storage, custom_imports)) {
        nw_vm_destroy(vm);
        return NULL;
    }
    return vm;
}

void nw_vm_destroy(NwVM *vm) {
    if (!vm) return;
    nw_host_destroy(vm);
    nw_exec_destroy(vm);
    nw_gc_destroy(vm);
    nw_mem_destroy(vm);

    for (uint32_t i = 0; i < vm->module_count; i++) {
        if (vm->modules[i].wasm_ownership == 1) {
            nw_unmap_file_ro(&vm->modules[i].mapped_file);
        } else if (vm->modules[i].wasm_ownership == 2) {
            free((void *)vm->modules[i].wasm);
        }
        free(vm->modules[i].data_segs);
    }
    free(vm->modules);

    for (uint32_t i = 0; i < vm->export_count; i++) free(vm->exports[i].name);
    free(vm->exports);
    free(vm->table_funcs);

    if (vm->func_offs) nw_vmem_free_rw(vm->func_offs, vm->func_offs_len);
    if (vm->globals)   nw_vmem_free_rw(vm->globals, vm->globals_len);
    if (vm->nwm_img) {
        if (vm->nwm_is_mapped_file) {
            nw_unmap_file_ro(&vm->nwm_mapped_file);
        } else {
            size_t pg = nw_os_page_size();
            nw_vmem_free_rw(vm->nwm_img, (vm->nwm_img_len + pg - 1u) & ~(pg - 1u));
        }
    }
    free(vm->exn_stack);
    free(vm);
}

int32_t nw_vm_find_export_func(const NwVM *vm, const char *name) {
    if (!vm || !name) return -1;
    for (uint32_t i = 0; i < vm->export_count; i++) {
        if (vm->exports[i].kind == 0 && strcmp(vm->exports[i].name, name) == 0) {
            return (int32_t)vm->exports[i].index;
        }
    }
    return -1;
}

int nw_vm_find_export_mem(const NwVM *vm, const char *name) {
    if (!vm || !name || !vm->has_memory) return 0;
    for (uint32_t i = 0; i < vm->export_count; i++) {
        if (vm->exports[i].kind == 2 && strcmp(vm->exports[i].name, name) == 0) {
            return 1;
        }
    }
    return 0;
}

static int run_module_start_functions(NwVM *vm, int run_ext_start) {
    for (uint32_t i = 0; i < vm->module_count; i++) {
        if (vm->modules[i].start_func_id >= 0) {
            if (!nw_vm_call_void(vm, (uint32_t)vm->modules[i].start_func_id)) return 0;
        }
    }
    if (run_ext_start && vm->ext_start_fn >= 0) {
        if (!nw_vm_call_void(vm, (uint32_t)vm->ext_start_fn)) return 0;
    }
    return 1;
}

static int build_and_mount_in_memory(
    NwVM *vm,
    const RawRtMod *rt_mods,
    size_t rt_cnt,
    const uint8_t *root_wasm,
    size_t root_wasm_len,
    uint64_t chash,
    int use_disk_cache
) {
    char cache_path[768];
    NwMappedFile nwm_mf;
    if (use_disk_cache) {
        make_cache_path(chash, cache_path, sizeof(cache_path));
        if (nw_map_file_ro(cache_path, &nwm_mf)) {
            if (mount_nwm_image(vm, (uint8_t *)nwm_mf.data, nwm_mf.len, 1, &nwm_mf, chash, rt_mods, rt_cnt)) {
                return 1;
            }
            nw_unmap_file_ro(&nwm_mf);
        }
    }

    uint8_t needed[96];
    uint8_t scanned[96];
    memset(needed, 0, sizeof(needed));
    memset(scanned, 0, sizeof(scanned));

    if (rt_cnt > 0) {
        scan_imports_needed(root_wasm, root_wasm_len, rt_mods, rt_cnt, needed);
        int prog = 1;
        while (prog) {
            prog = 0;
            mark_spi_providers_needed(rt_mods, rt_cnt, needed);
            for (size_t i = 0; i < rt_cnt; i++) {
                if (!needed[i] || scanned[i]) continue;
                scanned[i] = 1; prog = 1;
                scan_imports_needed(rt_mods[i].wasm, rt_mods[i].len, rt_mods, rt_cnt, needed);
            }
        }
    }

    BuildCtx bc;
    memset(&bc, 0, sizeof(bc));
    for (int i = 0; i < 12; i++) bc.ext_fns[i] = -1;

    int lok = 1;
    for (size_t i = 0; i < rt_cnt && lok; i++) {
        if (!needed[i]) continue;
        lok = link_module_bc(vm, &bc, rt_mods[i].name, (uint32_t)i, rt_mods[i].wasm, rt_mods[i].len, 0);
    }
    if (lok) lok = link_module_bc(vm, &bc, "__ext__", UINT32_MAX, root_wasm, root_wasm_len, 1);

    size_t img_len = 0;
    uint8_t *img = lok ? serialize_nwm_image(chash, &bc, root_wasm, root_wasm_len, &img_len) : NULL;
    build_ctx_destroy(&bc);
    if (!img) return 0;

    size_t pg = nw_os_page_size();
    size_t img_alloc = (img_len + pg - 1u) & ~(pg - 1u);
    if (use_disk_cache) {
        int wrote = nw_write_file_atomic(cache_path, img, img_len);
        if (wrote && nw_map_file_ro(cache_path, &nwm_mf)) {
            nw_vmem_free_rw(img, img_alloc);
            if (mount_nwm_image(vm, (uint8_t *)nwm_mf.data, nwm_mf.len, 1, &nwm_mf, chash, rt_mods, rt_cnt)) {
                return 1;
            }
            nw_unmap_file_ro(&nwm_mf);
            return 0;
        }
    }

    int mounted = mount_nwm_image(vm, img, img_len, 0, NULL, chash, rt_mods, rt_cnt);
    if (!mounted) {
        nw_vmem_free_rw(img, img_alloc);
        return 0;
    }
    return 1;
}

int nw_vm_load_modules(
    NwVM *vm,
    const NwLinkedModule *runtime_modules,
    size_t runtime_module_count,
    const uint8_t *root_wasm,
    size_t root_wasm_len
) {
    if (!vm || !root_wasm || root_wasm_len < 8) {
        nw_set_error(vm, "empty or invalid wasm module");
        return 0;
    }
    if (runtime_module_count > 95) {
        nw_set_error(vm, "too many runtime modules (%zu)", runtime_module_count);
        return 0;
    }
    RawRtMod rt_mods[96];
    memset(rt_mods, 0, sizeof(rt_mods));
    uint64_t chash = fnv1a_bytes(root_wasm, root_wasm_len);
    chash ^= (uint64_t)runtime_module_count; chash *= 1099511628211ULL;
    for (size_t i = 0; i < runtime_module_count; i++) {
        const char *rname = runtime_modules[i].name ? runtime_modules[i].name : "";
        rt_mods[i].name = (char *)rname;
        rt_mods[i].wasm = runtime_modules[i].wasm;
        rt_mods[i].len = runtime_modules[i].wasm_len;
        rt_mods[i].is_mapped_file = 0;
        chash ^= fnv1a_bytes((const uint8_t *)rname, strlen(rname)); chash *= 1099511628211ULL;
        chash ^= (uint64_t)runtime_modules[i].wasm_len; chash *= 1099511628211ULL;
        if (runtime_modules[i].wasm && runtime_modules[i].wasm_len > 0) {
            chash ^= fnv1a_bytes(runtime_modules[i].wasm, runtime_modules[i].wasm_len);
            chash *= 1099511628211ULL;
        }
    }

    int use_disk_cache = (runtime_module_count > 0 || root_wasm_len >= 65536u);
    if (!build_and_mount_in_memory(vm, rt_mods, runtime_module_count, root_wasm, root_wasm_len, chash, use_disk_cache)) {
        return 0;
    }
    /* For standalone/low-level instantiation, run module `start` sections (not `_start`, which Kotlin calls on demand) */
    return run_module_start_functions(vm, 0);
}

int nw_vm_load_extension(NwVM *vm, const char *runtime_dir, const uint8_t *ext_wasm, size_t ext_wasm_len) {
    if (!vm || !ext_wasm || ext_wasm_len < 8) return 0;

    RawRtMod rt_mods[96];
    memset(rt_mods, 0, sizeof(rt_mods));
    size_t rt_cnt = 0;
    uint64_t chash = fnv1a_bytes(ext_wasm, ext_wasm_len);

    if (runtime_dir && runtime_dir[0]) {
        char tsv[4096];
        snprintf(tsv, sizeof(tsv), "%s/runtime.tsv", runtime_dir);
        FILE *f = fopen(tsv, "r");
        if (!f) { nw_set_error(vm, "cannot open %s", tsv); return 0; }
        char line[1024];
        while (fgets(line, sizeof(line), f) && rt_cnt < 95) {
            char *tab = strchr(line, '\t');
            if (!tab) continue;
            *tab = '\0';
            char *fn = tab + 1;
            char *e = strpbrk(fn, "\r\n\t"); if (e) *e = '\0';
            if (!line[0] || !fn[0]) continue;
            char full[4096];
            snprintf(full, sizeof(full), "%s/%s", runtime_dir, fn);
            uint64_t fsz = 0, fmtime = 0;
            NwMappedFile mf;
            if (!nw_file_stat_info(full, &fsz, &fmtime) || !nw_map_file_ro(full, &mf)) {
                fclose(f);
                for (size_t r = 0; r < rt_cnt; r++) {
                    free(rt_mods[r].name);
                    if (rt_mods[r].is_mapped_file) nw_unmap_file_ro(&rt_mods[r].mf);
                }
                return 0;
            }
            chash ^= fnv1a_bytes((const uint8_t *)line, strlen(line)); chash *= 1099511628211ULL;
            chash ^= fsz ^ (fmtime << 32); chash *= 1099511628211ULL;
            rt_mods[rt_cnt].name = dec_strdup_len(line, strlen(line));
            rt_mods[rt_cnt].wasm = mf.data;
            rt_mods[rt_cnt].len = mf.len;
            rt_mods[rt_cnt].mf = mf;
            rt_mods[rt_cnt].is_mapped_file = 1;
            rt_cnt++;
        }
        fclose(f);
    }

    char cache_path[768];
    make_cache_path(chash, cache_path, sizeof(cache_path));

    NwMappedFile nwm_mf;
    int mounted = 0;
    if (nw_map_file_ro(cache_path, &nwm_mf)) {
        mounted = mount_nwm_image(vm, (uint8_t *)nwm_mf.data, nwm_mf.len, 1, &nwm_mf, chash, rt_mods, rt_cnt);
        if (!mounted) nw_unmap_file_ro(&nwm_mf);
    }

    if (!mounted) {
        uint8_t needed[96], scanned[96];
        memset(needed, 0, sizeof(needed));
        memset(scanned, 0, sizeof(scanned));
        scan_imports_needed(ext_wasm, ext_wasm_len, rt_mods, rt_cnt, needed);
        int prog = 1;
        while (prog) {
            prog = 0;
            mark_spi_providers_needed(rt_mods, rt_cnt, needed);
            for (size_t i = 0; i < rt_cnt; i++) {
                if (!needed[i] || scanned[i]) continue;
                scanned[i] = 1; prog = 1;
                scan_imports_needed(rt_mods[i].wasm, rt_mods[i].len, rt_mods, rt_cnt, needed);
            }
        }

        BuildCtx bc;
        memset(&bc, 0, sizeof(bc));
        for (int i = 0; i < 12; i++) bc.ext_fns[i] = -1;

        int lok = 1;
        for (size_t i = 0; i < rt_cnt && lok; i++) {
            if (!needed[i]) continue;
            lok = link_module_bc(vm, &bc, rt_mods[i].name, (uint32_t)i, rt_mods[i].wasm, rt_mods[i].len, 0);
        }
        if (lok) lok = link_module_bc(vm, &bc, "__ext__", UINT32_MAX, ext_wasm, ext_wasm_len, 1);

        size_t img_len = 0;
        uint8_t *img = lok ? serialize_nwm_image(chash, &bc, ext_wasm, ext_wasm_len, &img_len) : NULL;
        build_ctx_destroy(&bc);

        if (img) {
            size_t pg = nw_os_page_size();
            size_t img_alloc = (img_len + pg - 1u) & ~(pg - 1u);
            int wrote = nw_write_file_atomic(cache_path, img, img_len);
            if (wrote && nw_map_file_ro(cache_path, &nwm_mf)) {
                nw_vmem_free_rw(img, img_alloc);
                mounted = mount_nwm_image(vm, (uint8_t *)nwm_mf.data, nwm_mf.len, 1, &nwm_mf, chash, rt_mods, rt_cnt);
                if (!mounted) nw_unmap_file_ro(&nwm_mf);
            } else {
                /* Fallback to in-memory image if cache directory is read-only */
                mounted = mount_nwm_image(vm, img, img_len, 0, NULL, chash, rt_mods, rt_cnt);
                if (!mounted) nw_vmem_free_rw(img, img_alloc);
            }
        }
    }

    uint8_t used_rt[96];
    memset(used_rt, 0, sizeof(used_rt));
    for (uint32_t i = 0; i < vm->module_count; i++) {
        for (size_t r = 0; r < rt_cnt; r++) {
            if (vm->modules[i].wasm == rt_mods[r].wasm) used_rt[r] = 1;
        }
    }
    for (size_t r = 0; r < rt_cnt; r++) {
        free(rt_mods[r].name);
        if (!used_rt[r] && rt_mods[r].is_mapped_file) nw_unmap_file_ro(&rt_mods[r].mf);
    }

    if (!mounted) return 0;

    for (uint32_t i = 0; i < vm->module_count; i++) {
        if (vm->modules[i].wasm_ownership == 1 && vm->modules[i].wasm) {
            nw_vmem_dontneed((void *)vm->modules[i].wasm, vm->modules[i].wasm_len);
        }
    }

    return run_module_start_functions(vm, 1);
}

int nw_vm_validate_wasm(const uint8_t *wasm, size_t wasm_len, char *err_buf, size_t err_cap) {
    if (!wasm || wasm_len < 8 || memcmp(wasm, "\0asm", 4) != 0) {
        if (err_buf && err_cap) snprintf(err_buf, err_cap, "invalid WebAssembly magic header");
        return 0;
    }
    uint32_t ver = 0;
    memcpy(&ver, wasm + 4, 4);
    if (ver != 1u) {
        if (err_buf && err_cap) snprintf(err_buf, err_cap, "unsupported WebAssembly version %u", ver);
        return 0;
    }
    BinR r = {wasm, wasm_len, 8};
    uint32_t im_mem = 0, im_tab = 0, df_mem = 0, df_tab = 0;
    while (r.pos < r.len) {
        uint8_t sid = 0; uint32_t ssz = 0;
        if (!br_u8(&r, &sid) || !br_uleb32(&r, &ssz) || ssz > r.len - r.pos) {
            if (err_buf && err_cap) snprintf(err_buf, err_cap, "truncated WebAssembly section");
            return 0;
        }
        BinR sr = {wasm + r.pos, ssz, 0};
        if (sid == 2) {
            uint32_t c = 0; if (!br_uleb32(&sr, &c)) return 0;
            for (uint32_t i = 0; i < c; i++) {
                const char *mn, *fn; uint32_t ml, fl; uint8_t k = 0;
                if (!br_str(&sr, &mn, &ml) || !br_str(&sr, &fn, &fl) || !br_u8(&sr, &k)) return 0;
                if (k == 0) { uint32_t x; if (!br_uleb32(&sr, &x)) return 0; }
                else if (k == 1) { RawValType v; uint32_t x, y; int h; if (!br_valtype(&sr, &v) || !br_limits(&sr, &x, &y, &h)) return 0; im_tab++; }
                else if (k == 2) { uint32_t x, y; int h; if (!br_limits(&sr, &x, &y, &h)) return 0; im_mem++; }
                else if (k == 3) { RawValType v; uint8_t m; if (!br_valtype(&sr, &v) || !br_u8(&sr, &m)) return 0; }
                else if (k == 4) { uint8_t a; uint32_t x; if (!br_u8(&sr, &a) || !br_uleb32(&sr, &x)) return 0; }
                else return 0;
            }
        } else if (sid == 4) {
            if (!br_uleb32(&sr, &df_tab)) return 0;
        } else if (sid == 5) {
            if (!br_uleb32(&sr, &df_mem)) return 0;
        }
        r.pos += ssz;
    }
    if (im_mem + df_mem > 1u) {
        if (err_buf && err_cap) snprintf(err_buf, err_cap, "multi-memory modules are not supported");
        return 0;
    }
    if (im_tab + df_tab > 1u) {
        if (err_buf && err_cap) snprintf(err_buf, err_cap, "multi-table modules are not supported");
        return 0;
    }
    return 1;
}
