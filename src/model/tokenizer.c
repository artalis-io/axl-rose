/*
 * XLM-R / BGE-M3 tokenizer: an exact C port of the Hugging Face tokenizers
 * 0.23.3 pipeline that BAAI/bge-m3 and BAAI/bge-reranker-v2-m3 declare in
 * tokenizer.json:
 *
 *   normalizer     Sequence[Precompiled, (Strip right,) Replace(" {2,}")]
 *   pre_tokenizer  Metaspace("▁", prepend always, split)
 *   model          Unigram (Viterbi, fused unknowns, no byte fallback)
 *   post_processor TemplateProcessing <s> A </s> / <s> A </s></s> B </s>
 *
 * Ported from tokenizers/src/normalizers/precompiled.rs, spm_precompiled
 * 0.1.4 (DoubleArray::common_prefix_search, Precompiled::transform),
 * normalizers/replace.rs, normalizers/strip.rs, pre_tokenizers/metaspace.rs,
 * models/unigram/{model,trie}.rs (encode_optimized) and
 * utils/truncation.rs.
 *
 * Deliberate deviation (design.md section 4, owner decision 2026-12-06):
 * input text is literal. The added/control pieces (<s>, <pad>, </s>, <unk>,
 * <mask>) are left out of the Viterbi trie, so they are never produced from
 * user text; HF keeps them in the Unigram trie even with
 * split_special_tokens=True.
 *
 * Offsets are byte spans of the caller's original text. Every normalized
 * byte carries the original span it came from: a replaced grapheme or code
 * point maps to its whole source span, a collapsed run of spaces to the whole
 * run, and the prepended "▁" to an empty span at the start of the following
 * text. A token spans from the first to the last non-empty origin it covers.
 *
 * Copyright 2026 Artalis. Licensed under the Apache License, Version 2.0.
 */
#include <math.h>
#include <stdlib.h>
#include <string.h>

#include "internal.h"

#define VOCAB_SIZE 250002u
#define MASK_ID 250001u
#define UNK_PENALTY 10.0

struct axl_tokenizer {
    /* Precompiled charsmap: darts-clone double array + NUL-separated strings. */
    const uint32_t *da;
    size_t da_n;
    const uint8_t *norm;
    size_t norm_n;
    bool strip_right; /* bge-reranker-v2-m3 normalizer */

    /* Unigram. */
    uint32_t vocab_size;
    uint32_t unk_id;
    const double *score;
    double unk_score;

    /* Byte trie of the vocabulary (control pieces excluded). Node 0 is the
     * root, whose children are looked up through root[]; every other node's
     * children are contiguous from child_begin, sorted by label. */
    uint32_t root[256];
    const uint32_t *child_begin;
    const uint16_t *child_count;
    const uint8_t *label;
    const int32_t *value; /* piece id or -1 */
    uint32_t nodes;
};

/* ---- small helpers -------------------------------------------------------- */

static bool str_eq(const axl_json *v, const char *s, size_t n) {
    return v && v->kind == AXL_JSON_STRING && v->u.string.length == n &&
           !memcmp(v->u.string.data, s, n);
}

static bool is_bool(const axl_json *v, bool want) {
    return v && v->kind == (want ? AXL_JSON_TRUE : AXL_JSON_FALSE);
}

/* Object has exactly the listed keys (each present at most once by the parser). */
static bool keys_exactly(const axl_json *obj, const char *const *keys, size_t n_required,
                         size_t n_total) {
    if (!obj || obj->kind != AXL_JSON_OBJECT)
        return false;
    size_t found_required = 0;
    for (size_t i = 0; i < obj->u.object.count; i++) {
        const axl_json_member *m = &obj->u.object.members[i];
        size_t k = 0;
        for (; k < n_total; k++)
            if (strlen(keys[k]) == m->key_length && !memcmp(keys[k], m->key, m->key_length))
                break;
        if (k == n_total)
            return false;
        if (k < n_required)
            found_required++;
    }
    return found_required == n_required;
}

/* Length of the valid UTF-8 sequence at p (1..4) or 0 (Rust str rules). */
static size_t utf8_len(const uint8_t *p, size_t avail) {
    uint8_t c = p[0];
    if (c < 0x80)
        return 1;
    size_t n;
    uint32_t cp, min;
    if (c >= 0xC2 && c <= 0xDF)
        n = 2, cp = c & 0x1Fu, min = 0x80;
    else if (c >= 0xE0 && c <= 0xEF)
        n = 3, cp = c & 0x0Fu, min = 0x800;
    else if (c >= 0xF0 && c <= 0xF4)
        n = 4, cp = c & 0x07u, min = 0x10000;
    else
        return 0;
    if (avail < n)
        return 0;
    for (size_t i = 1; i < n; i++) {
        if ((p[i] & 0xC0) != 0x80)
            return 0;
        cp = cp << 6 | (p[i] & 0x3Fu);
    }
    if (cp < min || cp > 0x10FFFF || (cp >= 0xD800 && cp <= 0xDFFF))
        return 0;
    return n;
}

static bool utf8_valid(const uint8_t *p, size_t n) {
    for (size_t i = 0; i < n;) {
        size_t k = utf8_len(p + i, n - i);
        if (!k)
            return false;
        i += k;
    }
    return true;
}

/* Byte length of the (valid) UTF-8 sequence starting with lead byte c. */
static inline size_t lead_len(uint8_t c) {
    return c < 0x80 ? 1 : c < 0xE0 ? 2 : c < 0xF0 ? 3 : 4;
}

static uint32_t decode_at(const uint8_t *p) {
    uint8_t c = p[0];
    if (c < 0x80)
        return c;
    if (c < 0xE0)
        return (c & 0x1Fu) << 6 | (p[1] & 0x3Fu);
    if (c < 0xF0)
        return (c & 0x0Fu) << 12 | (p[1] & 0x3Fu) << 6 | (p[2] & 0x3Fu);
    return (c & 0x07u) << 18 | (p[1] & 0x3Fu) << 12 | (p[2] & 0x3Fu) << 6 | (p[3] & 0x3Fu);
}

/* Rust char::is_whitespace (Unicode White_Space). */
static bool is_white_space(uint32_t c) {
    return (c >= 0x09 && c <= 0x0D) || c == 0x20 || c == 0x85 || c == 0xA0 || c == 0x1680 ||
           (c >= 0x2000 && c <= 0x200A) || c == 0x2028 || c == 0x2029 || c == 0x202F ||
           c == 0x205F || c == 0x3000;
}

/* ---- base64 (RFC 4648 standard alphabet, padded) --------------------------- */

static int b64v(uint8_t c) {
    if (c >= 'A' && c <= 'Z')
        return c - 'A';
    if (c >= 'a' && c <= 'z')
        return c - 'a' + 26;
    if (c >= '0' && c <= '9')
        return c - '0' + 52;
    if (c == '+')
        return 62;
    if (c == '/')
        return 63;
    return -1;
}

static axl_status b64_decode(axl_arena *arena, const char *s, size_t n, uint8_t **out,
                             size_t *out_n) {
    if (n == 0 || n % 4)
        return axl_fail(AXL_ERROR_MODEL,
                        "tokenizer.json: precompiled_charsmap is not padded base64");
    size_t pad = (s[n - 1] == '=') + (s[n - 1] == '=' && s[n - 2] == '=');
    size_t len = n / 4 * 3 - pad;
    uint8_t *b = axl_arena_alloc(arena, len ? len : 1, 4);
    if (!b)
        return axl_fail(AXL_ERROR_OUT_OF_MEMORY, "tokenizer: out of memory");
    size_t o = 0;
    for (size_t i = 0; i < n; i += 4) {
        int v[4];
        for (int k = 0; k < 4; k++) {
            uint8_t c = (uint8_t)s[i + k];
            v[k] = (c == '=' && i + 4 == n && k >= 4 - (int)pad) ? 0 : b64v(c);
            if (v[k] < 0)
                return axl_fail(AXL_ERROR_MODEL,
                                "tokenizer.json: invalid base64 in precompiled_charsmap");
        }
        uint32_t w =
            (uint32_t)v[0] << 18 | (uint32_t)v[1] << 12 | (uint32_t)v[2] << 6 | (uint32_t)v[3];
        uint8_t bytes[3] = {(uint8_t)(w >> 16), (uint8_t)(w >> 8), (uint8_t)w};
        size_t take = (i + 4 == n) ? 3 - pad : 3;
        /* Non-canonical trailing bits are rejected. */
        if (i + 4 == n && pad && (w & ((1u << (8 * pad)) - 1)))
            return axl_fail(AXL_ERROR_MODEL,
                            "tokenizer.json: non-canonical base64 in precompiled_charsmap");
        memcpy(b + o, bytes, take);
        o += take;
    }
    *out = b;
    *out_n = len;
    return AXL_OK;
}

/* ---- Precompiled charsmap (spm_precompiled) ------------------------------- */

static inline uint32_t da_has_leaf(uint32_t u) {
    return (u >> 8) & 1u;
}

static inline uint32_t da_value(uint32_t u) {
    return u & ((1u << 31) - 1);
}

static inline uint32_t da_label(uint32_t u) {
    return u & ((1u << 31) | 0xFFu);
}

static inline size_t da_offset(uint32_t u) {
    return (size_t)(u >> 10) << ((u & (1u << 9)) >> 6);
}

/* Checks every array index and string offset reachable by
 * common_prefix_search from any byte key, so lookups cannot go out of bounds.
 * The walk is over trie states, visited once each: O(units * 255). */
static axl_status charsmap_validate(axl_arena *arena, const uint32_t *a, size_t n,
                                    const uint8_t *norm, size_t norm_n) {
    const axl_alloc *al = arena->alloc;
    uint8_t *seen = axl_calloc(al, n, 1);
    size_t *stack = axl_calloc(al, n + 1, sizeof *stack);
    axl_status s = AXL_OK;
    if (!seen || !stack) {
        s = axl_fail(AXL_ERROR_OUT_OF_MEMORY, "tokenizer: out of memory");
        goto done;
    }
    size_t sp = 0;
    stack[sp++] = da_offset(a[0]); /* root state */
    while (sp) {
        size_t st = stack[--sp];
        for (unsigned c = 1; c < 256; c++) {
            size_t p = st ^ c;
            if (p >= n) {
                s = axl_fail(AXL_ERROR_MODEL,
                             "tokenizer.json: precompiled_charsmap index out of bounds");
                goto done;
            }
            uint32_t u = a[p];
            if (da_label(u) != c)
                continue;
            size_t next = p ^ da_offset(u);
            if (next >= n) {
                s = axl_fail(AXL_ERROR_MODEL,
                             "tokenizer.json: precompiled_charsmap index out of bounds");
                goto done;
            }
            if (da_has_leaf(u)) {
                size_t v = da_value(a[next]);
                if (v > norm_n || (v < norm_n && (norm[v] & 0xC0) == 0x80)) {
                    s = axl_fail(AXL_ERROR_MODEL,
                                 "tokenizer.json: precompiled_charsmap string offset invalid");
                    goto done;
                }
            }
            if (!seen[next]) {
                seen[next] = 1;
                stack[sp++] = next;
            }
        }
    }
done:
    axl_free(al, seen);
    axl_free(al, stack);
    return s;
}

static axl_status charsmap_load(axl_arena *arena, const axl_json *b64, axl_tokenizer *t) {
    uint8_t *raw = NULL;
    size_t n = 0;
    axl_status s = b64_decode(arena, b64->u.string.data, b64->u.string.length, &raw, &n);
    if (s)
        return s;
    if (n < 4)
        return axl_fail(AXL_ERROR_MODEL, "tokenizer.json: precompiled_charsmap too short");
    uint32_t trie_size =
        (uint32_t)raw[0] | (uint32_t)raw[1] << 8 | (uint32_t)raw[2] << 16 | (uint32_t)raw[3] << 24;
    if (trie_size == 0 || trie_size % 4 || trie_size > n - 4)
        return axl_fail(AXL_ERROR_MODEL, "tokenizer.json: precompiled_charsmap trie size invalid");
    size_t units = trie_size / 4;
    uint32_t *a = axl_arena_alloc(arena, units * sizeof *a, _Alignof(uint32_t));
    if (!a)
        return axl_fail(AXL_ERROR_OUT_OF_MEMORY, "tokenizer: out of memory");
    for (size_t i = 0; i < units; i++) {
        const uint8_t *q = raw + 4 + 4 * i;
        a[i] = (uint32_t)q[0] | (uint32_t)q[1] << 8 | (uint32_t)q[2] << 16 | (uint32_t)q[3] << 24;
    }
    const uint8_t *norm = raw + 4 + trie_size;
    size_t norm_n = n - 4 - trie_size;
    if (!utf8_valid(norm, norm_n))
        return axl_fail(AXL_ERROR_MODEL,
                        "tokenizer.json: precompiled_charsmap strings are not UTF-8");
    s = charsmap_validate(arena, a, units, norm, norm_n);
    if (s)
        return s;
    t->da = a;
    t->da_n = units;
    t->norm = norm;
    t->norm_n = norm_n;
    return AXL_OK;
}

/* Precompiled::transform: offset of the replacement for the shortest prefix
 * of key that has a leaf, or -1. */
static int64_t charsmap_transform(const axl_tokenizer *t, const uint8_t *key, size_t n) {
    const uint32_t *a = t->da;
    size_t pos = da_offset(a[0]);
    for (size_t i = 0; i < n; i++) {
        uint8_t c = key[i];
        if (c == 0)
            break;
        pos ^= c;
        if (pos >= t->da_n)
            return -1; /* unreachable after validation */
        uint32_t u = a[pos];
        if (da_label(u) != c)
            return -1;
        pos ^= da_offset(u);
        if (da_has_leaf(u))
            return pos < t->da_n ? (int64_t)da_value(a[pos]) : -1;
    }
    return -1;
}

/* ---- vocabulary trie ------------------------------------------------------- */

typedef struct {
    const uint8_t *s;
    uint32_t n;
    uint32_t id;
} piece_key;

static int piece_cmp(const void *x, const void *y) {
    const piece_key *a = x, *b = y;
    uint32_t m = a->n < b->n ? a->n : b->n;
    int c = m ? memcmp(a->s, b->s, m) : 0;
    if (c)
        return c;
    if (a->n != b->n)
        return a->n < b->n ? -1 : 1;
    return a->id < b->id ? -1
                         : a->id > b->id; /* later duplicates overwrite: HashMap insert order */
}

static inline uint32_t trie_child(const axl_tokenizer *t, uint32_t node, uint8_t b) {
    if (node == 0)
        return t->root[b];
    uint32_t lo = t->child_begin[node], hi = lo + t->child_count[node];
    const uint8_t *lab = t->label;
    while (lo < hi) {
        uint32_t mid = lo + (hi - lo) / 2;
        if (lab[mid] < b)
            lo = mid + 1;
        else
            hi = mid;
    }
    return (lo < t->child_begin[node] + t->child_count[node] && lab[lo] == b) ? lo : 0;
}

static axl_status trie_build(axl_arena *arena, piece_key *keys, size_t nk, axl_tokenizer *t) {
    const axl_alloc *al = arena->alloc;
    qsort(keys, nk, sizeof *keys, piece_cmp);
    size_t total = 1, maxlen = 0;
    for (size_t i = 0; i < nk; i++) {
        total += keys[i].n;
        if (keys[i].n > maxlen)
            maxlen = keys[i].n;
    }
    if (total > INT32_MAX)
        return axl_fail(AXL_ERROR_MODEL, "tokenizer.json: vocabulary too large");
    uint32_t *first = axl_malloc(al, total * sizeof *first),
             *next = axl_malloc(al, total * sizeof *next),
             *last = axl_malloc(al, total * sizeof *last),
             *path = axl_malloc(al, (maxlen + 1) * sizeof *path),
             *order = axl_malloc(al, total * sizeof *order);
    uint8_t *lab = axl_malloc(al, total);
    int32_t *val = axl_malloc(al, total * sizeof *val);
    axl_status s = AXL_OK;
    if (!first || !next || !last || !path || !order || !lab || !val) {
        s = axl_fail(AXL_ERROR_OUT_OF_MEMORY, "tokenizer: out of memory");
        goto done;
    }
    uint32_t nodes = 1;
    first[0] = next[0] = last[0] = 0;
    lab[0] = 0;
    val[0] = -1;
    path[0] = 0;
    const piece_key *prev = NULL;
    for (size_t i = 0; i < nk; i++) {
        const piece_key *k = &keys[i];
        uint32_t lcp = 0;
        if (prev) {
            uint32_t m = prev->n < k->n ? prev->n : k->n;
            while (lcp < m && prev->s[lcp] == k->s[lcp])
                lcp++;
        }
        for (uint32_t d = lcp; d < k->n; d++) {
            uint32_t parent = path[d], c = nodes++;
            lab[c] = k->s[d];
            val[c] = -1;
            first[c] = next[c] = last[c] = 0;
            if (first[parent] == 0)
                first[parent] = c;
            else
                next[last[parent]] = c;
            last[parent] = c;
            path[d + 1] = c;
        }
        if (k->n)
            val[path[k->n]] = (int32_t)k->id; /* empty pieces are never matched */
        prev = k;
    }
    /* Breadth-first renumbering: children become contiguous, sorted by label. */
    uint32_t *cb = axl_arena_alloc(arena, nodes * sizeof *cb, _Alignof(uint32_t));
    uint16_t *cc = axl_arena_alloc(arena, nodes * sizeof *cc, _Alignof(uint16_t));
    uint8_t *flab = axl_arena_alloc(arena, nodes, 1);
    int32_t *fval = axl_arena_alloc(arena, nodes * sizeof *fval, _Alignof(int32_t));
    if (!cb || !cc || !flab || !fval) {
        s = axl_fail(AXL_ERROR_OUT_OF_MEMORY, "tokenizer: out of memory");
        goto done;
    }
    uint32_t tail = 1;
    order[0] = 0;
    for (uint32_t k = 0; k < tail; k++) {
        uint32_t o = order[k];
        flab[k] = lab[o];
        fval[k] = val[o];
        cb[k] = tail;
        uint32_t cnt = 0;
        for (uint32_t c = first[o]; c; c = next[c])
            order[tail++] = c, cnt++;
        cc[k] = (uint16_t)cnt; /* at most 256 distinct byte labels */
    }
    memset(t->root, 0, sizeof t->root);
    for (uint32_t c = cb[0]; c < cb[0] + cc[0]; c++)
        t->root[flab[c]] = c;
    t->child_begin = cb;
    t->child_count = cc;
    t->label = flab;
    t->value = fval;
    t->nodes = nodes;
done:
    axl_free(al, first);
    axl_free(al, next);
    axl_free(al, last);
    axl_free(al, path);
    axl_free(al, order);
    axl_free(al, lab);
    axl_free(al, val);
    return s;
}

/* Exact lookup (used for fused unknown runs, as Unigram::tokenize does). */
static int32_t trie_find(const axl_tokenizer *t, const uint8_t *s, size_t n) {
    uint32_t node = 0;
    for (size_t i = 0; i < n; i++) {
        node = trie_child(t, node, s[i]);
        if (!node)
            return -1;
    }
    return n ? t->value[node] : -1;
}

/* ---- tokenizer.json validation -------------------------------------------- */

static const char *const control_piece[5] = {"<s>", "<pad>", "</s>", "<unk>", "<mask>"};
static const uint32_t control_id[5] = {0, 1, 2, 3, MASK_ID};

static axl_status bad(const char *what) {
    return axl_fail(AXL_ERROR_MODEL, "tokenizer.json: unsupported %s", what);
}

static bool check_added_tokens(const axl_json *v) {
    if (!v || v->kind != AXL_JSON_ARRAY || v->u.array.count != 5)
        return false;
    static const char *const keys[] = {"id",     "content",    "single_word", "lstrip",
                                       "rstrip", "normalized", "special"};
    for (size_t i = 0; i < 5; i++) {
        const axl_json *e = v->u.array.items[i];
        uint64_t id;
        if (!keys_exactly(e, keys, 7, 7) || !axl_json_u64(axl_json_get(e, "id"), &id) ||
            id != control_id[i] ||
            !axl_json_is_string(axl_json_get(e, "content"), control_piece[i]) ||
            !is_bool(axl_json_get(e, "single_word"), false) ||
            !is_bool(axl_json_get(e, "lstrip"), i == 4) ||
            !is_bool(axl_json_get(e, "rstrip"), false) ||
            !is_bool(axl_json_get(e, "normalized"), false) ||
            !is_bool(axl_json_get(e, "special"), true))
            return false;
    }
    return true;
}

static bool is_replace(const axl_json *n, const char *content) {
    static const char *const keys[] = {"type", "pattern", "content"};
    static const char *const pkeys[] = {"Regex"};
    const axl_json *p = axl_json_get(n, "pattern");
    return keys_exactly(n, keys, 3, 3) && axl_json_is_string(axl_json_get(n, "type"), "Replace") &&
           keys_exactly(p, pkeys, 1, 1) && axl_json_is_string(axl_json_get(p, "Regex"), " {2,}") &&
           axl_json_is_string(axl_json_get(n, "content"), content);
}

/* Accepts exactly the two normalizer chains of the supported models. */
static axl_status check_normalizer(const axl_json *v, const axl_json **charsmap,
                                   bool *strip_right) {
    static const char *const seq_keys[] = {"type", "normalizers"};
    static const char *const pc_keys[] = {"type", "precompiled_charsmap"};
    static const char *const strip_keys[] = {"type", "strip_left", "strip_right"};
    if (!keys_exactly(v, seq_keys, 2, 2) ||
        !axl_json_is_string(axl_json_get(v, "type"), "Sequence"))
        return bad("normalizer");
    const axl_json *list = axl_json_get(v, "normalizers");
    if (!list || list->kind != AXL_JSON_ARRAY || list->u.array.count < 2)
        return bad("normalizer");
    const axl_json *const *it = (const axl_json *const *)list->u.array.items;
    size_t n = list->u.array.count;
    const axl_json *pc = it[0];
    if (!keys_exactly(pc, pc_keys, 2, 2) ||
        !axl_json_is_string(axl_json_get(pc, "type"), "Precompiled") ||
        axl_json_get(pc, "precompiled_charsmap")->kind != AXL_JSON_STRING)
        return bad("normalizer (Precompiled)");
    *charsmap = axl_json_get(pc, "precompiled_charsmap");
    if (n == 2 && is_replace(it[1], " ")) { /* bge-m3 */
        *strip_right = false;
        return AXL_OK;
    }
    if (n == 3 && keys_exactly(it[1], strip_keys, 3, 3) &&
        axl_json_is_string(axl_json_get(it[1], "type"), "Strip") &&
        is_bool(axl_json_get(it[1], "strip_left"), false) &&
        is_bool(axl_json_get(it[1], "strip_right"), true) &&
        is_replace(it[2], "\xE2\x96\x81")) { /* bge-reranker-v2-m3 */
        *strip_right = true;
        return AXL_OK;
    }
    return bad("normalizer chain");
}

static bool check_metaspace(const axl_json *v, bool decoder) {
    static const char *const keys[] = {"type", "replacement", "add_prefix_space", "prepend_scheme",
                                       "split"};
    if (!keys_exactly(v, keys, 2, 5) || !axl_json_is_string(axl_json_get(v, "type"), "Metaspace") ||
        !axl_json_is_string(axl_json_get(v, "replacement"), "\xE2\x96\x81"))
        return false;
    const axl_json *aps = axl_json_get(v, "add_prefix_space"),
                   *ps = axl_json_get(v, "prepend_scheme"), *sp = axl_json_get(v, "split");
    if (aps && !is_bool(aps, true))
        return false;
    if (ps && !axl_json_is_string(ps, "always"))
        return false;
    if (sp && !is_bool(sp, true))
        return false;
    (void)decoder;
    return true;
}

static bool template_item(const axl_json *e, const char *kind, const char *id) {
    static const char *const keys[] = {"id", "type_id"};
    if (!e || e->kind != AXL_JSON_OBJECT || e->u.object.count != 1)
        return false;
    const axl_json *x = axl_json_get(e, kind);
    uint64_t ty;
    return keys_exactly(x, keys, 2, 2) && axl_json_is_string(axl_json_get(x, "id"), id) &&
           axl_json_u64(axl_json_get(x, "type_id"), &ty) && ty == 0;
}

static bool template_special(const axl_json *st, const char *name, uint64_t want) {
    static const char *const keys[] = {"id", "ids", "tokens"};
    const axl_json *x = axl_json_get(st, name), *ids = axl_json_get(x, "ids"),
                   *tok = axl_json_get(x, "tokens");
    uint64_t id;
    return keys_exactly(x, keys, 3, 3) && axl_json_is_string(axl_json_get(x, "id"), name) && ids &&
           ids->kind == AXL_JSON_ARRAY && ids->u.array.count == 1 &&
           axl_json_u64(ids->u.array.items[0], &id) && id == want && tok &&
           tok->kind == AXL_JSON_ARRAY && tok->u.array.count == 1 &&
           axl_json_is_string(tok->u.array.items[0], name);
}

static bool check_post_processor(const axl_json *v) {
    static const char *const keys[] = {"type", "single", "pair", "special_tokens"};
    if (!keys_exactly(v, keys, 4, 4) ||
        !axl_json_is_string(axl_json_get(v, "type"), "TemplateProcessing"))
        return false;
    const axl_json *single = axl_json_get(v, "single"), *pair = axl_json_get(v, "pair"),
                   *st = axl_json_get(v, "special_tokens");
    if (single->kind != AXL_JSON_ARRAY || single->u.array.count != 3 ||
        pair->kind != AXL_JSON_ARRAY || pair->u.array.count != 6 || !st ||
        st->kind != AXL_JSON_OBJECT || st->u.object.count != 2)
        return false;
    axl_json **s = single->u.array.items, **p = pair->u.array.items;
    return template_item(s[0], "SpecialToken", "<s>") && template_item(s[1], "Sequence", "A") &&
           template_item(s[2], "SpecialToken", "</s>") &&
           template_item(p[0], "SpecialToken", "<s>") && template_item(p[1], "Sequence", "A") &&
           template_item(p[2], "SpecialToken", "</s>") &&
           template_item(p[3], "SpecialToken", "</s>") && template_item(p[4], "Sequence", "B") &&
           template_item(p[5], "SpecialToken", "</s>") && template_special(st, "<s>", 0) &&
           template_special(st, "</s>", 2);
}

axl_status axl_tokenizer_build(axl_arena *arena, const axl_json *root, axl_tokenizer **out) {
    *out = NULL;
    static const char *const top[] = {"version",        "truncation", "padding",
                                      "added_tokens",   "normalizer", "pre_tokenizer",
                                      "post_processor", "decoder",    "model"};
    if (!keys_exactly(root, top, 9, 9))
        return bad("top-level layout");
    if (!axl_json_is_string(axl_json_get(root, "version"), "1.0"))
        return bad("version");
    if (axl_json_get(root, "truncation")->kind != AXL_JSON_NULL)
        return bad("truncation (must be null)");
    if (axl_json_get(root, "padding")->kind != AXL_JSON_NULL)
        return bad("padding (must be null)");
    if (!check_added_tokens(axl_json_get(root, "added_tokens")))
        return bad("added_tokens");
    if (!check_metaspace(axl_json_get(root, "pre_tokenizer"), false))
        return bad("pre_tokenizer");
    if (!check_metaspace(axl_json_get(root, "decoder"), true))
        return bad("decoder");
    if (!check_post_processor(axl_json_get(root, "post_processor")))
        return bad("post_processor");

    axl_tokenizer *t = axl_arena_alloc(arena, sizeof *t, _Alignof(axl_tokenizer));
    if (!t)
        return axl_fail(AXL_ERROR_OUT_OF_MEMORY, "tokenizer: out of memory");
    memset(t, 0, sizeof *t);
    const axl_json *charsmap = NULL;
    axl_status s = check_normalizer(axl_json_get(root, "normalizer"), &charsmap, &t->strip_right);
    if (s)
        return s;
    s = charsmap_load(arena, charsmap, t);
    if (s)
        return s;

    const axl_json *model = axl_json_get(root, "model");
    static const char *const mkeys[] = {"type", "unk_id", "vocab", "byte_fallback"};
    uint64_t unk;
    if (!keys_exactly(model, mkeys, 3, 4) ||
        !axl_json_is_string(axl_json_get(model, "type"), "Unigram") ||
        !axl_json_u64(axl_json_get(model, "unk_id"), &unk) || unk != AXL_TOKEN_UNK)
        return bad("model");
    const axl_json *bf = axl_json_get(model, "byte_fallback");
    if (bf && !is_bool(bf, false))
        return bad("model (byte_fallback)");
    const axl_json *vocab = axl_json_get(model, "vocab");
    if (!vocab || vocab->kind != AXL_JSON_ARRAY || vocab->u.array.count != VOCAB_SIZE)
        return bad("model vocabulary size");
    size_t nv = vocab->u.array.count;

    double *score = axl_arena_alloc(arena, nv * sizeof *score, _Alignof(double));
    piece_key *keys = axl_calloc(arena->alloc, nv, sizeof *keys);
    if (!score || !keys) {
        axl_free(arena->alloc, keys);
        return axl_fail(AXL_ERROR_OUT_OF_MEMORY, "tokenizer: out of memory");
    }
    double min_score = INFINITY;
    size_t nk = 0, ci = 0;
    for (size_t i = 0; i < nv; i++) {
        const axl_json *e = vocab->u.array.items[i];
        if (e->kind != AXL_JSON_ARRAY || e->u.array.count != 2 ||
            e->u.array.items[0]->kind != AXL_JSON_STRING ||
            e->u.array.items[1]->kind != AXL_JSON_NUMBER) {
            axl_free(arena->alloc, keys);
            return axl_fail(AXL_ERROR_MODEL, "tokenizer.json: malformed vocabulary entry %zu", i);
        }
        const axl_json *p = e->u.array.items[0];
        double sc = e->u.array.items[1]->u.number;
        score[i] = sc;
        if (sc < min_score)
            min_score = sc;
        if (p->u.string.length > UINT32_MAX) {
            axl_free(arena->alloc, keys);
            return bad("vocabulary piece length");
        }
        if (ci < 5 && i == control_id[ci]) {
            if (!str_eq(p, control_piece[ci], strlen(control_piece[ci]))) {
                axl_free(arena->alloc, keys);
                return bad("control piece");
            }
            ci++;
            continue; /* literal text: never matched from input */
        }
        keys[nk++] = (piece_key){(const uint8_t *)p->u.string.data, (uint32_t)p->u.string.length,
                                 (uint32_t)i};
    }
    if (!isfinite(min_score)) {
        axl_free(arena->alloc, keys);
        return bad("vocabulary scores");
    }
    s = trie_build(arena, keys, nk, t);
    axl_free(arena->alloc, keys);
    if (s)
        return s;
    t->vocab_size = (uint32_t)nv;
    t->unk_id = (uint32_t)unk;
    t->score = score;
    t->unk_score = min_score - UNK_PENALTY;
    *out = t;
    return AXL_OK;
}

uint32_t axl_tokenizer_vocab_size(const axl_tokenizer *t) {
    return t->vocab_size;
}

/* ---- normalization with origin tracking ------------------------------------ */

typedef struct {
    const axl_alloc *alloc;
    uint8_t *b;   /* bytes */
    uint32_t *ob; /* origin begin per byte */
    uint32_t *oe; /* origin end per byte */
    size_t n, cap;
    bool oom;
    bool too_long; /* would exceed NB_MAX (the lattice's int32 positions) */
} nbuf;

#define NB_MAX ((size_t)INT32_MAX - 1)

static bool nb_reserve(nbuf *x, size_t extra) {
    if (x->oom)
        return false;
    if (extra <= x->cap - x->n)
        return true;
    if (extra > NB_MAX - x->n) /* stop growing at the limit, before allocating for it */
        return x->too_long = x->oom = true, false;
    size_t need = x->n + extra, cap = x->cap ? x->cap : 64;
    while (cap < need) {
        if (cap > SIZE_MAX / 2 / sizeof(uint32_t))
            return x->oom = true, false;
        cap *= 2;
    }
    uint8_t *b = axl_realloc(x->alloc, x->b, cap);
    if (!b)
        return x->oom = true, false;
    x->b = b;
    uint32_t *ob = axl_realloc(x->alloc, x->ob, cap * sizeof *ob);
    if (!ob)
        return x->oom = true, false;
    x->ob = ob;
    uint32_t *oe = axl_realloc(x->alloc, x->oe, cap * sizeof *oe);
    if (!oe)
        return x->oom = true, false;
    x->oe = oe;
    x->cap = cap;
    return true;
}

static void nb_put(nbuf *x, const uint8_t *s, size_t n, uint32_t ob, uint32_t oe) {
    if (!n || !nb_reserve(x, n))
        return;
    memcpy(x->b + x->n, s, n);
    for (size_t i = 0; i < n; i++)
        x->ob[x->n + i] = ob, x->oe[x->n + i] = oe;
    x->n += n;
}

static void nb_free(nbuf *x) {
    axl_free(x->alloc, x->b);
    axl_free(x->alloc, x->ob);
    axl_free(x->alloc, x->oe);
}

/* Emits the NUL-terminated replacement string at offset v. */
static void put_replacement(const axl_tokenizer *t, nbuf *x, size_t v, uint32_t ob, uint32_t oe) {
    size_t e = v;
    while (e < t->norm_n && t->norm[e])
        e++;
    nb_put(x, t->norm + v, e - v, ob, oe);
}

/* Precompiled::normalize over extended grapheme clusters. */
static void normalize_precompiled(const axl_tokenizer *t, const uint8_t *text, size_t len,
                                  nbuf *x) {
    size_t pos = 0;
    while (pos < len && !x->oom) {
        size_t g = axl_grapheme_next(text, len, pos);
        if (g <= pos || g > len)
            g = pos + lead_len(text[pos]); /* defensive: never stall */
        if (g - pos < 6) {
            int64_t v = charsmap_transform(t, text + pos, g - pos);
            if (v >= 0) {
                put_replacement(t, x, (size_t)v, (uint32_t)pos, (uint32_t)g);
                pos = g;
                continue;
            }
        }
        while (pos < g) {
            size_t cl = lead_len(text[pos]);
            int64_t v = charsmap_transform(t, text + pos, cl);
            if (v >= 0)
                put_replacement(t, x, (size_t)v, (uint32_t)pos, (uint32_t)(pos + cl));
            else
                nb_put(x, text + pos, cl, (uint32_t)pos, (uint32_t)(pos + cl));
            pos += cl;
        }
    }
}

/* Strip(right) on the reranker chain: drop trailing White_Space code points. */
static void strip_right(nbuf *x) {
    while (x->n) {
        size_t s = x->n - 1;
        while (s && (x->b[s] & 0xC0) == 0x80)
            s--;
        if (!is_white_space(decode_at(x->b + s)))
            break;
        x->n = s;
    }
}

static const uint8_t META[3] = {0xE2, 0x96, 0x81}; /* U+2581 */

/* Replace(" {2,}") followed by Metaspace: every maximal run of U+0020 becomes
 * one "▁" (either directly, or via " " then Metaspace), then "▁" is prepended
 * unless the string already starts with it. */
static void metaspace(const nbuf *in, nbuf *x) {
    if (!in->n)
        return;
    if (in->b[0] != ' ' && !(in->n >= 3 && !memcmp(in->b, META, 3)))
        nb_put(x, META, 3, in->ob[0], in->ob[0]);
    size_t i = 0;
    while (i < in->n && !x->oom) {
        if (in->b[i] == ' ') {
            size_t j = i;
            while (j < in->n && in->b[j] == ' ')
                j++;
            nb_put(x, META, 3, in->ob[i], in->oe[j - 1]);
            i = j;
        } else {
            size_t j = i + 1;
            while (j < in->n && in->b[j] != ' ')
                j++;
            if (!nb_reserve(x, j - i))
                return;
            memcpy(x->b + x->n, in->b + i, j - i);
            memcpy(x->ob + x->n, in->ob + i, (j - i) * sizeof *x->ob);
            memcpy(x->oe + x->n, in->oe + i, (j - i) * sizeof *x->oe);
            x->n += j - i;
            i = j;
        }
    }
}

/* ---- Unigram Viterbi (encode_optimized) ------------------------------------ */

typedef struct {
    const axl_alloc *alloc;
    axl_token *v;
    size_t n, cap;
} toks;

static bool tk_push(toks *k, uint32_t id, uint32_t b, uint32_t e) {
    if (k->n == k->cap) {
        size_t cap = k->cap ? k->cap * 2 : 256;
        size_t bytes;
        if (axl_mul_overflow(cap, sizeof *k->v, &bytes))
            return false;
        axl_token *v = axl_realloc(k->alloc, k->v, bytes);
        if (!v)
            return false;
        k->v = v;
        k->cap = cap;
    }
    k->v[k->n++] = (axl_token){id, b, e};
    return true;
}

typedef struct {
    double *score;
    int32_t *start;
    uint32_t *id;
} lattice;

/* Original span of normalized bytes [a, b). */
static void span_of(const nbuf *x, size_t a, size_t b, uint32_t *ob, uint32_t *oe) {
    size_t i = a, j = b;
    while (i < b && x->ob[i] == x->oe[i])
        i++;
    if (i == b) {
        *ob = *oe = x->ob[a];
        return;
    }
    while (j > i && x->ob[j - 1] == x->oe[j - 1])
        j--;
    *ob = x->ob[i];
    *oe = x->oe[j - 1];
}

/* Viterbi over one pre-token word x->b[ws, we). Tokens are appended to out
 * in order. */
static bool viterbi(const axl_tokenizer *t, const nbuf *x, size_t ws, size_t we, lattice *L,
                    toks *out) {
    const uint8_t *w = x->b + ws;
    size_t n = we - ws;
    for (size_t i = 0; i <= n; i++)
        L->start[i] = -1;
    L->score[0] = 0.0;
    size_t pos = 0;
    while (pos < n) {
        double base = L->score[pos];
        size_t mblen = lead_len(w[pos]);
        bool single = false;
        uint32_t node = 0;
        for (size_t j = pos; j < n; j++) {
            node = trie_child(t, node, w[j]);
            if (!node)
                break;
            int32_t id = t->value[node];
            if (id < 0)
                continue;
            size_t end = j + 1;
            double cand = t->score[id] + base;
            if (L->start[end] < 0 || cand > L->score[end]) {
                L->score[end] = cand;
                L->start[end] = (int32_t)pos;
                L->id[end] = (uint32_t)id;
            }
            if (!single && end - pos == mblen)
                single = true;
        }
        if (!single) {
            size_t end = pos + mblen;
            double cand = t->unk_score + base;
            if (L->start[end] < 0 || cand > L->score[end]) {
                L->score[end] = cand;
                L->start[end] = (int32_t)pos;
                L->id[end] = t->unk_id;
            }
        }
        pos += mblen;
    }
    /* Backtrack, fusing consecutive unknowns; tokens are collected in reverse. */
    size_t first = out->n;
    size_t end = n;
    while (end > 0) {
        size_t s = (size_t)L->start[end];
        uint32_t id = L->id[end];
        if (id == t->unk_id) {
            size_t e = end;
            while (s > 0 && L->id[s] == t->unk_id)
                s = (size_t)L->start[s];
            int32_t found = trie_find(t, w + s, e - s);
            id = found >= 0 ? (uint32_t)found : t->unk_id;
        }
        uint32_t ob, oe;
        span_of(x, ws + s, ws + end, &ob, &oe);
        if (!tk_push(out, id, ob, oe))
            return false;
        end = s;
    }
    for (size_t i = first, j = out->n; i + 1 < j; i++, j--) {
        axl_token tmp = out->v[i];
        out->v[i] = out->v[j - 1];
        out->v[j - 1] = tmp;
    }
    return true;
}

/* Normalizes, pre-tokenizes and segments one text: content tokens only. */
static axl_status encode_content(const axl_tokenizer *t, const axl_alloc *alloc, const char *text,
                                 size_t length, toks *out) {
    out->alloc = alloc;
    if (length && !text)
        return axl_fail(AXL_ERROR_INVALID_ARGUMENT, "tokenize: NULL text");
    if (length > AXL_MAX_TEXT_BYTES)
        return axl_fail(AXL_ERROR_REQUEST, "tokenize: text too long");
    const uint8_t *s = (const uint8_t *)text;
    if (!utf8_valid(s, length))
        return axl_fail(AXL_ERROR_INVALID_ARGUMENT, "tokenize: text is not valid UTF-8");
    nbuf a = {alloc, NULL, NULL, NULL, 0, 0, false, false}, b = a;
    lattice L = {NULL, NULL, NULL};
    axl_status st = AXL_OK;
    normalize_precompiled(t, s, length, &a);
    if (t->strip_right)
        strip_right(&a);
    metaspace(&a, &b);
    bool too_long = a.too_long || b.too_long, oom = a.oom || b.oom;
    nb_free(&a); /* consumed: release before the lattice is allocated */
    a = (nbuf){alloc, NULL, NULL, NULL, 0, 0, false, false};
    if (too_long || b.n >= INT32_MAX) {
        st = axl_fail(AXL_ERROR_REQUEST, "tokenize: normalized text too long");
        goto done;
    }
    if (oom)
        goto oom;
    if (b.n) {
        L.score = axl_malloc(alloc, (b.n + 1) * sizeof *L.score);
        L.start = axl_malloc(alloc, (b.n + 1) * sizeof *L.start);
        L.id = axl_malloc(alloc, (b.n + 1) * sizeof *L.id);
        if (!L.score || !L.start || !L.id)
            goto oom;
        /* Metaspace split, MergedWithNext: every "▁" starts a new word. */
        size_t ws = 0;
        for (size_t i = 3; i <= b.n; i++) {
            if (i == b.n || (b.b[i] == META[0] && i + 3 <= b.n && b.b[i + 1] == META[1] &&
                             b.b[i + 2] == META[2])) {
                if (!viterbi(t, &b, ws, i, &L, out))
                    goto oom;
                ws = i;
            }
        }
    }
    goto done;
oom:
    st = axl_fail(AXL_ERROR_OUT_OF_MEMORY, "tokenize: out of memory");
    axl_free(alloc, out->v);
    out->v = NULL;
    out->n = out->cap = 0;
done:
    nb_free(&a);
    nb_free(&b);
    axl_free(alloc, L.score);
    axl_free(alloc, L.start);
    axl_free(alloc, L.id);
    return st;
}

/* ---- post-processing -------------------------------------------------------- */

axl_status axl_tokenizer_encode(const axl_tokenizer *t, const axl_alloc *alloc, const char *text,
                                size_t length, bool add_special, uint32_t max_tokens,
                                axl_token_list *out) {
    *out = (axl_token_list){0};
    if (add_special && max_tokens == 1)
        return axl_fail(AXL_ERROR_INVALID_ARGUMENT,
                        "tokenize: max_tokens must be at least 2 with special tokens");
    toks c = {alloc, NULL, 0, 0};
    axl_status s = encode_content(t, alloc, text, length, &c);
    if (s)
        return s;
    size_t extra = add_special ? 2 : 0;
    size_t budget = max_tokens ? max_tokens - extra : SIZE_MAX;
    size_t keep = c.n < budget ? c.n : budget;
    size_t total = keep + extra;
    axl_token *v = axl_malloc(alloc, (total ? total : 1) * sizeof *v);
    if (!v) {
        axl_free(alloc, c.v);
        return axl_fail(AXL_ERROR_OUT_OF_MEMORY, "tokenize: out of memory");
    }
    size_t k = 0;
    if (add_special)
        v[k++] = (axl_token){AXL_TOKEN_BOS, 0, 0};
    if (keep)
        memcpy(v + k, c.v, keep * sizeof *v);
    k += keep;
    if (add_special)
        v[k++] = (axl_token){AXL_TOKEN_EOS, (uint32_t)length, (uint32_t)length};
    axl_free(alloc, c.v);
    out->tokens = v;
    out->count = total;
    out->untruncated_count = c.n + extra;
    out->truncated = keep < c.n;
    return AXL_OK;
}

axl_status axl_tokenizer_encode_pair(const axl_tokenizer *t, const axl_alloc *alloc, const char *a,
                                     size_t a_len, const char *b, size_t b_len, uint32_t max_tokens,
                                     axl_token_list *out) {
    *out = (axl_token_list){0};
    if (max_tokens && max_tokens < 4)
        return axl_fail(AXL_ERROR_INVALID_ARGUMENT,
                        "tokenize: max_tokens must be at least 4 for a pair");
    toks x = {alloc, NULL, 0, 0}, y = {alloc, NULL, 0, 0};
    axl_status s = encode_content(t, alloc, a, a_len, &x);
    if (s)
        return s;
    s = encode_content(t, alloc, b, b_len, &y);
    if (s) {
        axl_free(alloc, x.v);
        return s;
    }
    /* truncate_encodings, LongestFirst, on the content budget max - 4. */
    size_t n1 = x.n, n2 = y.n;
    if (max_tokens) {
        size_t m = max_tokens - 4;
        if (n1 + n2 > m) {
            size_t lo = n1 < n2 ? n1 : n2, hi;
            bool swap = n1 > n2;
            if (lo > m)
                hi = lo;
            else
                hi = lo > m - lo ? lo : m - lo;
            if (lo + hi > m) {
                lo = m / 2;
                hi = lo + m % 2;
            }
            size_t k1 = swap ? hi : lo, k2 = swap ? lo : hi;
            if (k1 < n1)
                n1 = k1;
            if (k2 < n2)
                n2 = k2;
        }
    }
    size_t total = n1 + n2 + 4;
    axl_token *v = axl_malloc(alloc, total * sizeof *v);
    if (!v) {
        axl_free(alloc, x.v);
        axl_free(alloc, y.v);
        return axl_fail(AXL_ERROR_OUT_OF_MEMORY, "tokenize: out of memory");
    }
    size_t k = 0;
    v[k++] = (axl_token){AXL_TOKEN_BOS, 0, 0};
    if (n1)
        memcpy(v + k, x.v, n1 * sizeof *v);
    k += n1;
    v[k++] = (axl_token){AXL_TOKEN_EOS, (uint32_t)a_len, (uint32_t)a_len};
    v[k++] = (axl_token){AXL_TOKEN_EOS, 0, 0};
    if (n2)
        memcpy(v + k, y.v, n2 * sizeof *v);
    k += n2;
    v[k++] = (axl_token){AXL_TOKEN_EOS, (uint32_t)b_len, (uint32_t)b_len};
    out->tokens = v;
    out->count = total;
    out->untruncated_count = x.n + y.n + 4;
    out->truncated = n1 < x.n || n2 < y.n;
    axl_free(alloc, x.v);
    axl_free(alloc, y.v);
    return AXL_OK;
}
