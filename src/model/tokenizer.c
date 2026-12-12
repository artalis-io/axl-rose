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

#define MASK_ID 250001u
/* Longest vocabulary piece accepted, in bytes. The supported models' longest
 * is 48. Encoding buffers about this many bytes before it can settle, and
 * spends time proportional to it per byte, so a hostile tokenizer.json must
 * not choose it freely (2026-12-10 audit). */
#define MAX_PIECE_BYTES 1024u
/* All vocabulary pieces together, in bytes (the supported models': 2.58 MB).
 * The pieces stay referenced by the trie for the model's lifetime, so a
 * hostile tokenizer.json must not choose their total freely (2026-12-12
 * audit). formal/tokenizer narrows it. */
#ifndef MAX_VOCAB_BYTES
#define MAX_VOCAB_BYTES (8u << 20)
#endif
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
    uint32_t max_piece; /* longest piece in bytes */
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
        for (; k < n_total; k++) {
            size_t n = strlen(keys[k]);
            if (n == m->key_length && !memcmp(keys[k], m->key, n))
                break;
        }
        if (k == n_total)
            return false;
        if (k < n_required)
            found_required++;
    }
    return found_required == n_required;
}

/* Every byte of p[0..n) in a well-formed UTF-8 sequence (Unicode Table 3-7,
 * as Rust's str): the proved axl_utf8_valid (formal/json), sequence by
 * sequence. */
static bool utf8_valid(const uint8_t *p, size_t n) {
    for (size_t i = 0; i < n;) {
        size_t k = axl_utf8_valid(p + i, n - i);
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

/* The labels a state's children can carry: every byte but NUL. A formal
 * harness narrows the alphabet to keep its arrays small. */
#ifndef AXL_CHARSMAP_LABELS
#define AXL_CHARSMAP_LABELS 256
#endif
/* Longest charsmap replacement, in bytes, up to its NUL (the supported
 * models': 33). Normalizing scans the replacement on every lookup, so a
 * hostile tokenizer.json must not choose its length (2026-12-12 audit).
 * formal/tokenizer narrows it. */
#ifndef AXL_CHARSMAP_MAX_REPLACEMENT
#define AXL_CHARSMAP_MAX_REPLACEMENT 64u
#endif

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
        for (unsigned c = 1; c < AXL_CHARSMAP_LABELS; c++) {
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
                size_t e = v;
                while (e < norm_n && norm[e] && e - v <= AXL_CHARSMAP_MAX_REPLACEMENT)
                    e++;
                if (e - v > AXL_CHARSMAP_MAX_REPLACEMENT) {
                    s = axl_fail(AXL_ERROR_MODEL,
                                 "tokenizer.json: precompiled_charsmap replacement too long");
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
        if (k->n > t->max_piece)
            t->max_piece = k->n;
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

/* added_tokens[i]: control token i. */
static bool added_token(const axl_json *e, size_t i) {
    static const char *const keys[] = {"id",     "content",    "single_word", "lstrip",
                                       "rstrip", "normalized", "special"};
    uint64_t id;
    return keys_exactly(e, keys, 7, 7) && axl_json_u64(axl_json_get(e, "id"), &id) &&
           id == control_id[i] &&
           axl_json_is_string(axl_json_get(e, "content"), control_piece[i]) &&
           is_bool(axl_json_get(e, "single_word"), false) &&
           is_bool(axl_json_get(e, "lstrip"), i == 4) &&
           is_bool(axl_json_get(e, "rstrip"), false) &&
           is_bool(axl_json_get(e, "normalized"), false) &&
           is_bool(axl_json_get(e, "special"), true);
}

static bool check_added_tokens(const axl_json *v) {
    if (!v || v->kind != AXL_JSON_ARRAY || v->u.array.count != 5)
        return false;
    axl_json *const *items = v->u.array.items;
    for (size_t i = 0; i < 5; i++)
        if (!added_token(items[i], i))
            return false;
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
    if (!keys_exactly(x, keys, 3, 3) || !axl_json_is_string(axl_json_get(x, "id"), name) || !ids ||
        ids->kind != AXL_JSON_ARRAY || ids->u.array.count != 1 || !tok ||
        tok->kind != AXL_JSON_ARRAY || tok->u.array.count != 1)
        return false;
    axl_json *const *id_items = ids->u.array.items, *const *tok_items = tok->u.array.items;
    uint64_t id;
    return axl_json_u64(id_items[0], &id) && id == want && axl_json_is_string(tok_items[0], name);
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

/* The vocabulary's entries: each piece's score, and the trie keys of every
 * piece but the control pieces, which must sit at their ids. *min_score is
 * the lowest score, which must be finite. */
static axl_status vocab_load(const axl_json *vocab, double *score, piece_key *keys, size_t *nk,
                             double *min_score) {
    axl_json *const *entries = vocab->u.array.items;
    size_t nv = vocab->u.array.count, n = 0, ci = 0, bytes = 0;
    double lowest = INFINITY;
    for (size_t i = 0; i < nv; i++) {
        const axl_json *e = entries[i];
        if (e->kind != AXL_JSON_ARRAY || e->u.array.count != 2)
            return axl_fail(AXL_ERROR_MODEL, "tokenizer.json: malformed vocabulary entry %zu", i);
        axl_json *const *pair = e->u.array.items;
        const axl_json *p = pair[0];
        if (p->kind != AXL_JSON_STRING || pair[1]->kind != AXL_JSON_NUMBER)
            return axl_fail(AXL_ERROR_MODEL, "tokenizer.json: malformed vocabulary entry %zu", i);
        double sc = pair[1]->u.number;
        score[i] = sc;
        if (sc < lowest)
            lowest = sc;
        if (p->u.string.length > MAX_PIECE_BYTES)
            return bad("vocabulary piece length");
        bytes += p->u.string.length;
        if (bytes > MAX_VOCAB_BYTES)
            return bad("vocabulary size in bytes");
        if (ci < 5 && i == control_id[ci]) {
            if (!str_eq(p, control_piece[ci], strlen(control_piece[ci])))
                return bad("control piece");
            ci++;
            continue; /* literal text: never matched from input */
        }
        keys[n++] = (piece_key){(const uint8_t *)p->u.string.data, (uint32_t)p->u.string.length,
                                (uint32_t)i};
    }
    if (!isfinite(lowest))
        return bad("vocabulary scores");
    *nk = n;
    *min_score = lowest;
    return AXL_OK;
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
    if (!vocab || vocab->kind != AXL_JSON_ARRAY || vocab->u.array.count != AXL_VOCAB)
        return bad("model vocabulary size");
    size_t nv = vocab->u.array.count;

    double *score = axl_arena_alloc(arena, nv * sizeof *score, _Alignof(double));
    piece_key *keys = axl_calloc(arena->alloc, nv, sizeof *keys);
    if (!score || !keys) {
        axl_free(arena->alloc, keys);
        return axl_fail(AXL_ERROR_OUT_OF_MEMORY, "tokenizer: out of memory");
    }
    size_t nk = 0;
    double min_score = 0;
    s = vocab_load(vocab, score, keys, &nk, &min_score);
    if (!s)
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

double axl_tokenizer_score(const axl_tokenizer *t, uint32_t id) {
    return id < t->vocab_size ? t->score[id] : t->unk_score;
}

/* ---- streaming encoder -------------------------------------------------------
 * Tokenization runs as a pipeline over the text with memory that does not grow
 * with its length:
 *   charsmap pieces -> Strip(right) -> Replace(" {2,}") + Metaspace -> words
 *   -> Unigram Viterbi,
 * and gives the tokens and offsets of running each stage over the whole text.
 *
 * Tokens of a word depend only on that word (Metaspace split). Inside a long
 * word, the prefix of the best path is emitted as soon as every path that can
 * still become the best one agrees on it ("settling"). A word whose prefix
 * does not settle within WORD_LIMIT bytes (periodic text such as "aaaa...",
 * where the first token depends on the word's length) is finished with
 * checkpoints instead: a forward pass keeps a window of the lattice and a
 * checkpoint every SEGMENT bytes; the best path is then traced back segment
 * by segment, regenerating each segment's bytes from the text. */

/* One normalizer output piece: a charsmap replacement or one input code point.
 * Every byte of it has the origin [ob, oe) in the input. */
typedef struct {
    const uint8_t *s;
    size_t n;
    uint32_t ob, oe;
} piece;

/* Precompiled::normalize over extended grapheme clusters, as an iterator. A
 * grapheme is replaced whole when the charsmap has it (clusters under 6 bytes),
 * otherwise code point by code point. */
typedef struct {
    size_t pos; /* next grapheme */
    size_t g;   /* end of the grapheme being split into code points */
    size_t cp;  /* next code point inside it */
    bool inside;
} norm_it;

static const uint8_t *replacement(const axl_tokenizer *t, size_t v, size_t *n) {
    size_t e = v;
    while (e < t->norm_n && t->norm[e])
        e++;
    *n = e - v;
    return t->norm + v;
}

static bool norm_next(const axl_tokenizer *t, const uint8_t *text, size_t len, norm_it *it,
                      piece *p) {
    if (!it->inside) {
        if (it->pos >= len)
            return false;
        size_t pos = it->pos, g = axl_grapheme_next(text, len, pos);
        if (g <= pos || g > len)
            g = pos + lead_len(text[pos]); /* defensive: never stall */
        if (g - pos < 6) {
            int64_t v = charsmap_transform(t, text + pos, g - pos);
            if (v >= 0) {
                p->s = replacement(t, (size_t)v, &p->n);
                p->ob = (uint32_t)pos;
                p->oe = (uint32_t)g;
                it->pos = g;
                return true;
            }
        }
        it->g = g;
        it->cp = pos;
        it->inside = true;
    }
    size_t cp = it->cp, cl = lead_len(text[cp]);
    int64_t v = charsmap_transform(t, text + cp, cl);
    if (v >= 0) {
        p->s = replacement(t, (size_t)v, &p->n);
    } else {
        p->s = text + cp;
        p->n = cl;
    }
    p->ob = (uint32_t)cp;
    p->oe = (uint32_t)(cp + cl);
    it->cp = cp + cl;
    if (it->cp >= it->g) {
        it->pos = it->g;
        it->inside = false;
    }
    return true;
}

/* One normalized, pre-tokenized code point with its origin. */
typedef struct {
    uint8_t b[4];
    uint8_t n;
    uint32_t ob, oe;
} unit;

static const uint8_t META[3] = {0xE2, 0x96, 0x81}; /* U+2581 */

static bool unit_is(const unit *u, const uint8_t *s, size_t n) {
    return u->n == n && !memcmp(u->b, s, n);
}

typedef struct {
    const axl_tokenizer *t;
    const uint8_t *text;
    size_t len;
} source_in;

/* The pipeline up to words, as a pull iterator. Its state is a plain value:
 * a copy resumes the stream from the same point. */
typedef struct {
    norm_it it;
    piece p;
    size_t k; /* next byte of p */
    bool have;
    size_t idx;  /* code points read */
    size_t safe; /* Strip(right): code points before this index precede a non-space */
    bool started, in_space, ended;
    uint32_t space_ob, space_oe;
    unit q[2]; /* output queue */
    uint8_t qn, qi;
} source;

static bool raw_unit(const source_in *in, norm_it *it, piece *p, size_t *k, bool *have, unit *u) {
    while (!*have || *k >= p->n) {
        if (!norm_next(in->t, in->text, in->len, it, p))
            return false;
        *have = true;
        *k = 0;
    }
    size_t cl = lead_len(p->s[*k]);
    memcpy(u->b, p->s + *k, cl);
    u->n = (uint8_t)cl;
    u->ob = p->ob;
    u->oe = p->oe;
    *k += cl;
    return true;
}

static void queue_unit(source *S, const uint8_t *b, size_t n, uint32_t ob, uint32_t oe) {
    unit *u = &S->q[S->qn++];
    memcpy(u->b, b, n);
    u->n = (uint8_t)n;
    u->ob = ob;
    u->oe = oe;
}

/* Next unit after Strip(right), Replace(" {2,}") and Metaspace: every maximal
 * run of U+0020 becomes one "▁" spanning the run, and "▁" is prepended unless
 * the text starts with a space or "▁". Every "▁" starts a word. */
static bool source_next(const source_in *in, source *S, unit *out) {
    for (;;) {
        if (S->qi < S->qn) {
            *out = S->q[S->qi++];
            return true;
        }
        S->qi = S->qn = 0;
        if (S->ended)
            return false;
        unit u;
        bool got = raw_unit(in, &S->it, &S->p, &S->k, &S->have, &u);
        if (got && in->t->strip_right && S->idx >= S->safe && is_white_space(decode_at(u.b))) {
            /* Strip(right): white space is dropped only at the end of the
             * text, so look ahead for a code point that is not. */
            norm_it it = S->it;
            piece p = S->p;
            size_t k = S->k, run = 0;
            bool have = S->have, more = false;
            unit v;
            while (raw_unit(in, &it, &p, &k, &have, &v)) {
                if (!is_white_space(decode_at(v.b))) {
                    more = true;
                    break;
                }
                run++;
            }
            if (more)
                S->safe = S->idx + 1 + run;
            else
                got = false;
        }
        if (!got) {
            S->ended = true;
            if (S->in_space) {
                S->in_space = false;
                queue_unit(S, META, 3, S->space_ob, S->space_oe);
            }
            continue;
        }
        S->idx++;
        bool space = unit_is(&u, (const uint8_t *)" ", 1), meta = unit_is(&u, META, 3);
        if (!S->started) {
            S->started = true;
            if (!space && !meta)
                queue_unit(S, META, 3, u.ob, u.ob);
        }
        if (space) {
            if (!S->in_space)
                S->in_space = true, S->space_ob = u.ob;
            S->space_oe = u.oe;
            continue;
        }
        if (S->in_space) {
            S->in_space = false;
            queue_unit(S, META, 3, S->space_ob, S->space_oe);
        }
        queue_unit(S, u.b, u.n, u.ob, u.oe);
    }
}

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

/* Tokens arriving last-first; keeps the `limit` that come first in the text. */
typedef struct {
    toks v;
    size_t limit, count;
} ring;

static bool ring_push(ring *r, axl_token tk) {
    if (r->count < r->limit) {
        if (!tk_push(&r->v, tk.id, tk.begin, tk.end))
            return false;
    } else if (r->limit) {
        r->v.v[r->count % r->limit] = tk;
    }
    r->count++;
    return true;
}

#define UNSET SIZE_MAX
/* Tuning; tests build with small values to exercise every path. SEGMENT must
 * exceed twice the longest piece. */
#ifndef AXL_TOKENIZER_SETTLE
#define AXL_TOKENIZER_SETTLE 4096u /* first settle attempt, and after each success */
#endif
#ifndef AXL_TOKENIZER_WORD_LIMIT
#define AXL_TOKENIZER_WORD_LIMIT (64u << 10) /* buffered bytes before checkpoints */
#endif
#ifndef AXL_TOKENIZER_SEGMENT
#define AXL_TOKENIZER_SEGMENT (64u << 10) /* checkpoint spacing */
#endif
/* Checked build (test_tokenizer_stream): counts violations of the premises and
 * the conclusions of the settling theorem and of checkpoint replay
 * (formal/settle/Settle.lean). */
#ifdef AXL_TOKENIZER_CHECK
size_t axl_tokenizer_check_failures, axl_tokenizer_check_settles, axl_tokenizer_check_replays;
#define TOKENIZER_CHECK(c) ((c) ? (void)0 : (void)axl_tokenizer_check_failures++)
#endif
#define SETTLE_BYTES AXL_TOKENIZER_SETTLE
#define SNAPSHOT_BYTES AXL_TOKENIZER_SETTLE /* source snapshots while a word is buffered */
#define WORD_LIMIT AXL_TOKENIZER_WORD_LIMIT
#define SEGMENT                                                                                    \
    ((size_t)AXL_TOKENIZER_SEGMENT > 2 * E->span ? (size_t)AXL_TOKENIZER_SEGMENT : 2 * E->span + 1)

/* A run of unknowns longer than the longest piece, already dropped: it fuses
 * into one <unk> (Unigram fuses runs; a run this long cannot be a piece).
 * first: origin of its first byte; [ob, oe): outer origins of its bytes with
 * a non-empty origin (has). */
typedef struct {
    bool on, has;
    uint32_t first, ob, oe;
} unk_run;

/* A fused unknown traced back to `s`, whose start is still to be found. */
typedef struct {
    bool on, has, long_;
    size_t s, len;
    uint8_t *bytes; /* the run's bytes while it is at most max_piece long */
    uint32_t first, ob, oe;
} carry;

typedef struct {
    size_t pos;
    source src; /* yields the unit at word position pos */
} snapshot;

/* Forward state at word position f: bytes [lo, hi), lattice [lo, hi]
 * (final up to f), and the source from word position src_pos <= hi. */
typedef struct {
    size_t f, lo, hi, src_pos;
    source src;
    uint8_t *b;
    uint32_t *ob, *oe, *id;
    double *score;
    size_t *start;
} checkpoint;

#ifdef AXL_TOKENIZER_CHECK
/* The forward pass's final lattice at one position of a checkpointed word,
 * and the byte at that position. */
typedef struct {
    double score;
    size_t start;
    uint32_t id, ob, oe;
    uint8_t b;
} check_pos;
#endif

typedef struct {
    const axl_tokenizer *t;
    const axl_alloc *alloc;
    const source_in *in;
    /* Current word, positions relative to its start: bytes [base, base + n),
     * lattice positions [base, base + n]. */
    uint8_t *b, *mark;
    uint32_t *ob, *oe, *id;
    double *score;
    size_t *start; /* UNSET until reached */
    size_t base, n, cap;
    size_t front;       /* next position whose outgoing edges are relaxed */
    size_t next_settle; /* front position of the next settle attempt */
    size_t span;        /* longest edge: max(longest piece, 4 bytes) */
    unk_run run;        /* dropped unknowns ending at base */
    snapshot *snaps;
    size_t nsnaps, snaps_cap;
    /* Checkpoint mode. */
    bool deferred;
    checkpoint *cps;
    size_t ncps, cps_cap, last_cp;
    unk_run base_run;
    carry cy;
    /* Output. */
    toks out;
    ring path;
    size_t keep;  /* tokens to keep */
    size_t total; /* tokens seen */
    bool count_all, stop, oom;
#ifdef AXL_TOKENIZER_CHECK
    size_t check_front; /* front of the last settle; 0 when none */
    size_t check_reach; /* max(x + span) over the positions x relaxed so far */
    /* Checkpointed word: the forward lattice at [check_lo, check_lo + check_n). */
    check_pos *check_rec;
    size_t check_lo, check_n, check_cap;
#endif
} encoder;

static bool word_reserve(encoder *E, size_t extra) {
    if (extra <= E->cap - E->n)
        return true;
    size_t cap = E->cap ? E->cap : 256;
    if (extra > SIZE_MAX / 2 - E->n)
        return false;
    size_t need = E->n + extra;
    while (cap < need) {
        if (cap > SIZE_MAX / 4 / sizeof(double))
            return false;
        cap *= 2;
    }
    size_t positions = cap + 1;
#define GROW(field)                                                                                \
    do {                                                                                           \
        void *p_ = axl_realloc(E->alloc, E->field, positions * sizeof *E->field);                  \
        if (!p_)                                                                                   \
            return false;                                                                          \
        E->field = p_;                                                                             \
    } while (0)
    GROW(b);
    GROW(mark);
    GROW(ob);
    GROW(oe);
    GROW(id);
    GROW(score);
    GROW(start);
#undef GROW
    E->cap = cap;
    return true;
}

static void word_append(encoder *E, const uint8_t *s, size_t n, uint32_t ob, uint32_t oe) {
    if (E->oom || E->stop)
        return;
    if (!word_reserve(E, n)) {
        E->oom = true;
        return;
    }
    for (size_t i = 0; i < n; i++) {
        E->b[E->n] = s[i];
        E->ob[E->n] = ob;
        E->oe[E->n] = oe;
        E->mark[E->n] = 0;
        E->n++;
        E->start[E->n] = UNSET;
        E->mark[E->n] = 0;
    }
}

/* Relaxes the edges leaving position pos (Unigram encode_optimized). */
static void relax(encoder *E, size_t pos) {
    const axl_tokenizer *t = E->t;
    size_t i = pos - E->base;
    double base = E->score[i];
    size_t mblen = lead_len(E->b[i]);
    bool single = false;
    uint32_t node = 0;
#ifdef AXL_TOKENIZER_CHECK
    if (pos + E->span > E->check_reach)
        E->check_reach = pos + E->span;
#endif
    for (size_t j = i; j < E->n; j++) {
        node = trie_child(t, node, E->b[j]);
        if (!node)
            break;
        int32_t id = t->value[node];
        if (id < 0)
            continue;
        size_t end = j + 1;
        double cand = t->score[id] + base;
#ifdef AXL_TOKENIZER_CHECK
        TOKENIZER_CHECK(end - i <= E->span && E->base + end > E->check_front);
#endif
        if (E->start[end] == UNSET || cand > E->score[end]) {
            E->score[end] = cand;
            E->start[end] = pos;
            E->id[end] = (uint32_t)id;
        }
        if (!single && end - i == mblen)
            single = true;
    }
    if (!single) {
        size_t end = i + mblen;
        double cand = t->unk_score + base;
#ifdef AXL_TOKENIZER_CHECK
        TOKENIZER_CHECK(end - i <= E->span && E->base + end > E->check_front);
#endif
        if (E->start[end] == UNSET || cand > E->score[end]) {
            E->score[end] = cand;
            E->start[end] = pos;
            E->id[end] = t->unk_id;
        }
    }
}

static void deliver(encoder *E, axl_token tk) {
    if (E->total < E->keep && !tk_push(&E->out, tk.id, tk.begin, tk.end)) {
        E->oom = true;
        return;
    }
    E->total++;
    if (!E->count_all && E->total > E->keep)
        E->stop = true; /* one token past the budget: truncation is known */
}

/* Outer origins of the buffered bytes [a, z) with a non-empty origin. */
static bool span_nonempty(const encoder *E, size_t a, size_t z, uint32_t *ob, uint32_t *oe) {
    size_t i = a - E->base, j = z - E->base;
    while (i < j && E->ob[i] == E->oe[i])
        i++;
    if (i == j)
        return false;
    while (j > i && E->ob[j - 1] == E->oe[j - 1])
        j--;
    *ob = E->ob[i];
    *oe = E->oe[j - 1];
    return true;
}

/* Prepends the buffered bytes [a, z) to the fused unknown being traced. */
static void carry_absorb(encoder *E, size_t a, size_t z) {
    carry *c = &E->cy;
    uint32_t ob, oe;
    if (span_nonempty(E, a, z, &ob, &oe)) {
        if (!c->has)
            c->oe = oe;
        c->has = true;
        c->ob = ob;
    }
    c->first = E->ob[a - E->base];
    if (!c->long_ && c->len + (z - a) <= E->t->max_piece) {
        memmove(c->bytes + (z - a), c->bytes, c->len);
        memcpy(c->bytes, E->b + (a - E->base), z - a);
    } else {
        c->long_ = true;
    }
    c->len += z - a;
    c->s = a;
}

/* Traces the best path back from node `end` to `floor`, pushing tokens
 * last-first. Consecutive unknowns fuse into one token, as Unigram::tokenize
 * does. `first`: floor is the start of what remains of the word, where an
 * unknown run may continue into `run`. Otherwise a fused unknown that
 * reaches floor stays in E->cy for the segment before. Returns the node
 * reached. */
static size_t trace(encoder *E, size_t end, size_t floor, bool first, unk_run *run, ring *out) {
    const axl_tokenizer *t = E->t;
    carry *c = &E->cy;
    bool merged = false;
    for (;;) {
        if (c->on) {
            size_t s = c->s;
            while (s > floor && E->id[s - E->base] == t->unk_id) {
                size_t up = E->start[s - E->base];
                carry_absorb(E, up, s);
                s = up;
            }
            if (s <= floor && !first)
                return s; /* continues in the segment before */
            uint32_t id = t->unk_id, ob, oe;
            if (s == floor && first && run->on) {
                merged = true;
                ob = run->has ? run->ob : c->has ? c->ob : run->first;
                oe = c->has ? c->oe : run->has ? run->oe : run->first;
            } else {
                if (!c->long_) {
                    int32_t found = trie_find(t, c->bytes, c->len);
                    if (found >= 0)
                        id = (uint32_t)found;
                }
                ob = c->has ? c->ob : c->first;
                oe = c->has ? c->oe : c->first;
            }
            c->on = false;
            if (!ring_push(out, (axl_token){id, ob, oe}))
                return E->oom = true, s;
            end = s;
        }
        if (end <= floor)
            break;
        size_t s = E->start[end - E->base];
        uint32_t id = E->id[end - E->base];
        if (id == t->unk_id) {
            *c = (carry){true, false, false, end, 0, c->bytes, 0, 0, 0};
            carry_absorb(E, s, end);
            continue;
        }
        uint32_t ob, oe;
        if (!span_nonempty(E, s, end, &ob, &oe))
            ob = oe = E->ob[s - E->base];
        if (!ring_push(out, (axl_token){id, ob, oe}))
            return E->oom = true, s;
        end = s;
    }
    if (first && run->on && !merged) {
        /* The dropped run ended exactly at floor. */
        uint32_t ob = run->has ? run->ob : run->first;
        if (!ring_push(out, (axl_token){t->unk_id, ob, run->has ? run->oe : ob}))
            E->oom = true;
    }
    if (first)
        run->on = false;
    return end;
}

static void drop_before(encoder *E, size_t to) {
    size_t d = to - E->base, keep = E->n - d;
    memmove(E->b, E->b + d, keep);
    memmove(E->mark, E->mark + d, keep + 1);
    memmove(E->ob, E->ob + d, keep * sizeof *E->ob);
    memmove(E->oe, E->oe + d, keep * sizeof *E->oe);
    memmove(E->id, E->id + d, (keep + 1) * sizeof *E->id);
    memmove(E->score, E->score + d, (keep + 1) * sizeof *E->score);
    memmove(E->start, E->start + d, (keep + 1) * sizeof *E->start);
    E->base = to;
    E->n = keep;
    /* Keep the last source snapshot at or before the new base. */
    size_t k = 0;
    while (k + 1 < E->nsnaps && E->snaps[k + 1].pos <= to)
        k++;
    if (k) {
        memmove(E->snaps, E->snaps + k, (E->nsnaps - k) * sizeof *E->snaps);
        E->nsnaps -= k;
    }
}

/* Delivers the best path from base to node `to` and drops the bytes before it. */
static void emit_path(encoder *E, size_t to) {
    E->path.count = 0;
    E->path.v.n = 0;
    E->path.limit = SIZE_MAX;
    trace(E, to, E->base, true, &E->run, &E->path);
    for (size_t k = E->path.v.n; k-- > 0 && !E->oom && !E->stop;)
        deliver(E, E->path.v.v[k]);
    drop_before(E, to);
}

/* Emits the prefix of the word that every surviving path shares. The final
 * best path has a node in (front - span, front], and every position up to
 * front is final, so the common ancestor of the reached positions there lies
 * on it. The prefix stops before a run of unknowns, which may still fuse with
 * what follows. Linear in the buffered positions. */
static void settle(encoder *E) {
    size_t base = E->base, front = E->front;
    size_t lo = front + 1 > E->span ? front + 1 - E->span : 0;
    if (lo < base)
        lo = base;
    size_t live = 0;
    for (size_t r = lo; r <= front; r++)
        if (r == base || E->start[r - base] != UNSET)
            E->mark[r - base] = 1, live++;
    size_t a0 = base;
    for (size_t x = front + 1; x-- > base;) {
        if (!E->mark[x - base])
            continue;
        E->mark[x - base] = 0;
        if (live == 1) {
            a0 = x;
            break;
        }
        live--;
        size_t up = E->start[x - base];
        if (!E->mark[up - base])
            E->mark[up - base] = 1, live++;
    }
#ifdef AXL_TOKENIZER_CHECK
    /* The theorem's window, computed independently of `lo` above: a0 must lie
     * on the backtrace of every reached position in (front - span, front]. */
    axl_tokenizer_check_settles++;
    E->check_front = front;
    for (size_t r = front + 1 > E->span ? front + 1 - E->span : 0; r <= front; r++) {
        if (r < base || (r != base && E->start[r - base] == UNSET))
            continue;
        size_t x = r;
        while (x > a0)
            x = E->start[x - base];
        TOKENIZER_CHECK(x == a0);
    }
#endif
    size_t a = a0;
    while (a > base && E->id[a - base] == E->t->unk_id)
        a = E->start[a - base];
    if (a > base)
        emit_path(E, a);
    if (E->oom || E->stop || a0 <= E->base)
        return;
    /* [base, a0) is a run of unknowns on the best path. Once it is longer
     * than any piece it fuses into <unk> whatever follows: keep its origins. */
    if (E->run.on || a0 - E->base > E->t->max_piece) {
        uint32_t ob, oe;
        if (!E->run.on)
            E->run = (unk_run){true, false, E->ob[0], 0, 0};
        if (span_nonempty(E, E->base, a0, &ob, &oe)) {
            if (!E->run.has)
                E->run.ob = ob;
            E->run.has = true;
            E->run.oe = oe;
        }
        drop_before(E, a0);
    }
}

#ifdef AXL_TOKENIZER_CHECK
/* Records the lattice of a checkpointed word as the forward pass finalises
 * it: every position up to front (each edge into it has been relaxed). */
static void check_record(encoder *E) {
    while (!E->oom && E->check_lo + E->check_n <= E->front) {
        if (E->check_n == E->check_cap) {
            size_t cap = E->check_cap ? E->check_cap * 2 : 1024, bytes;
            check_pos *r;
            if (axl_mul_overflow(cap, sizeof *r, &bytes) ||
                !(r = axl_realloc(E->alloc, E->check_rec, bytes))) {
                E->oom = true;
                return;
            }
            E->check_rec = r;
            E->check_cap = cap;
        }
        size_t y = E->check_lo + E->check_n, i = y - E->base;
        check_pos *p = &E->check_rec[E->check_n++];
        *p = (check_pos){0.0, E->start[i], 0, 0, 0, 0};
        if (p->start != UNSET || y == E->check_lo)
            p->score = E->score[i], p->id = E->id[i];
        if (i < E->n)
            p->b = E->b[i], p->ob = E->ob[i], p->oe = E->oe[i];
    }
}

/* Whether position y holds the forward pass's final lattice. */
static bool check_same(const encoder *E, size_t y) {
    if (y < E->check_lo || y - E->check_lo >= E->check_n || y < E->base || y > E->base + E->n)
        return false;
    const check_pos *p = &E->check_rec[y - E->check_lo];
    size_t i = y - E->base;
    if (p->start != E->start[i])
        return false;
    return (p->start == UNSET && y != E->check_lo) ||
           (memcmp(&p->score, &E->score[i], sizeof p->score) == 0 && p->id == E->id[i]);
}

/* Segment j has been replayed up to limit. Checks checkpoint_replay's premise
 * that the regenerated bytes are the forward pass's up to limit, and the
 * conclusions: for j > 0 every position of [f, limit] holds the forward
 * lattice (checkpoint_replay); for checkpoint 0, replayed from base alone,
 * the backtrace from node to base does (restart_same). */
static void check_segment(encoder *E, const checkpoint *c, size_t j, size_t limit, size_t node) {
    axl_tokenizer_check_replays++;
    TOKENIZER_CHECK(E->base == c->lo && E->base + E->n >= limit);
    for (size_t y = c->lo; y < limit && y < E->base + E->n; y++) {
        size_t i = y - E->base;
        const check_pos *p = y >= E->check_lo && y - E->check_lo < E->check_n
                                 ? &E->check_rec[y - E->check_lo]
                                 : NULL;
        TOKENIZER_CHECK(p && p->b == E->b[i] && p->ob == E->ob[i] && p->oe == E->oe[i]);
    }
    if (j > 0) {
        for (size_t y = c->f; y <= limit; y++)
            TOKENIZER_CHECK(check_same(E, y));
        return;
    }
    size_t y = node;
    while (check_same(E, y) && y > c->f)
        y = E->start[y - E->base];
    TOKENIZER_CHECK(y == c->f && check_same(E, y));
}
#endif

static void free_checkpoints(encoder *E) {
    for (size_t i = 0; i < E->ncps; i++)
        axl_free(E->alloc, E->cps[i].b);
    E->ncps = 0;
}

/* Records the forward state at front: lattice and bytes from front - span. */
static bool add_checkpoint(encoder *E, size_t f, size_t lo, size_t hi, size_t src_pos,
                           const source *src) {
    if (E->ncps == E->cps_cap) {
        size_t cap = E->cps_cap ? E->cps_cap * 2 : 16, bytes;
        if (axl_mul_overflow(cap, sizeof *E->cps, &bytes))
            return false;
        checkpoint *c = axl_realloc(E->alloc, E->cps, bytes);
        if (!c)
            return false;
        E->cps = c;
        E->cps_cap = cap;
    }
    size_t nb = hi - lo, np = nb + 1;
    size_t per = 1 + 3 * sizeof(uint32_t) + sizeof(double) + sizeof(size_t), bytes;
    if (axl_mul_overflow(np, per, &bytes))
        return false;
    uint8_t *mem = axl_malloc(E->alloc, bytes);
    if (!mem)
        return false;
    checkpoint *c = &E->cps[E->ncps++];
    *c = (checkpoint){f, lo, hi, src_pos, *src, NULL, NULL, NULL, NULL, NULL, NULL};
    size_t i = lo - E->base;
    c->score = (double *)(void *)mem;
    c->start = (size_t *)(void *)(mem + np * sizeof(double));
    c->ob = (uint32_t *)(void *)(mem + np * (sizeof(double) + sizeof(size_t)));
    c->oe = c->ob + np;
    c->id = c->oe + np;
    c->b = mem; /* the block; bytes follow the id array */
    uint8_t *bytes_at = (uint8_t *)(c->id + np);
    memcpy(c->score, E->score + i, np * sizeof *c->score);
    memcpy(c->start, E->start + i, np * sizeof *c->start);
    memcpy(c->ob, E->ob + i, nb * sizeof *c->ob);
    memcpy(c->oe, E->oe + i, nb * sizeof *c->oe);
    memcpy(c->id, E->id + i, np * sizeof *c->id);
    memcpy(bytes_at, E->b + i, nb);
    return true;
}

/* Switches the word to checkpoints: the source snapshot at or before base
 * regenerates it, and the best path through base (a settled node) needs
 * nothing before it. */
static void defer_word(encoder *E) {
    E->deferred = true;
#ifdef AXL_TOKENIZER_CHECK
    E->check_front = 0; /* checkpoints replay the lattice from their own state */
    E->check_lo = E->base;
    E->check_n = 0;
    check_record(E);
#endif
    E->base_run = E->run;
    E->run.on = false;
    const snapshot *s = &E->snaps[0];
    if (!add_checkpoint(E, E->base, E->base, E->base, s->pos, &s->src)) {
        E->oom = true;
        return;
    }
    E->last_cp = E->base;
    E->nsnaps = 0;
}

/* Relaxes what the buffered bytes allow; `final` at the end of the word. */
static void advance(encoder *E, bool final, const source *src) {
    while (!E->oom && !E->stop && E->front < E->base + E->n &&
           (final || E->base + E->n - E->front >= E->span)) {
        relax(E, E->front);
        E->front += lead_len(E->b[E->front - E->base]);
#ifdef AXL_TOKENIZER_CHECK
        if (E->deferred)
            check_record(E);
#endif
        if (final)
            continue;
        if (!E->deferred) {
            if (E->front >= E->next_settle) {
                size_t before = E->base;
                settle(E);
                /* Back off while nothing settles, so attempts stay linear. */
                size_t gap = E->base == before ? E->front - E->base : 0;
                E->next_settle = E->front + (gap > SETTLE_BYTES ? gap : SETTLE_BYTES);
            }
            if (E->n > WORD_LIMIT && !E->oom && !E->stop)
                defer_word(E);
        } else {
            if (E->front - E->last_cp >= SEGMENT) {
                E->last_cp = E->front;
                size_t lo = E->front - E->span > E->base ? E->front - E->span : E->base;
#ifdef AXL_TOKENIZER_CHECK
                /* checkpoint_replay's premises: lo <= f, and every relax so
                 * far wrote within hi (x + span <= hi). */
                TOKENIZER_CHECK(lo <= E->front && E->check_reach <= E->base + E->n);
#endif
                if (!add_checkpoint(E, E->front, lo, E->base + E->n, E->base + E->n, src))
                    E->oom = true;
            }
            if (E->front - E->base > SEGMENT + E->span)
                drop_before(E, E->front - E->span);
        }
    }
}

/* Loads checkpoint j into the buffer and regenerates its bytes up to `to`. */
static void load_segment(encoder *E, const checkpoint *c, size_t to) {
    size_t nb = c->hi - c->lo, np = nb + 1;
    E->base = c->lo;
    E->n = 0;
    if (!word_reserve(E, nb + (to > c->hi ? to - c->hi : 0) + 4)) {
        E->oom = true;
        return;
    }
    memcpy(E->score, c->score, np * sizeof *E->score);
    memcpy(E->start, c->start, np * sizeof *E->start);
    memcpy(E->id, c->id, np * sizeof *E->id);
    memcpy(E->ob, c->ob, nb * sizeof *E->ob);
    memcpy(E->oe, c->oe, nb * sizeof *E->oe);
    memcpy(E->b, (const uint8_t *)(c->id + np), nb);
    memset(E->mark, 0, np);
    E->n = nb;
    source S = c->src;
    size_t pos = c->src_pos;
    unit u;
    while (pos < to && !E->oom && source_next(E->in, &S, &u)) {
        if (pos >= c->hi)
            word_append(E, u.b, u.n, u.ob, u.oe);
        pos += u.n;
    }
}

/* Finishes a checkpointed word: traces the best path back segment by
 * segment, regenerating and relaxing each one again. */
static void finish_deferred(encoder *E) {
    size_t end = E->base + E->n;
    ring r = {{E->alloc, NULL, 0, 0}, 0, 0};
    r.limit = E->keep > E->total ? E->keep - E->total : 0;
    if (!E->count_all && r.limit < SIZE_MAX)
        r.limit++;
    E->cy.on = false;
    size_t node = end;
    for (size_t j = E->ncps; j-- > 0 && !E->oom;) {
        const checkpoint *c = &E->cps[j];
        size_t limit = j + 1 < E->ncps ? E->cps[j + 1].f : end;
        load_segment(E, c, limit); /* tokens ending by limit need no byte past it */
        for (size_t x = c->f; x < limit && !E->oom;) {
            relax(E, x);
            x += lead_len(E->b[x - E->base]);
        }
#ifdef AXL_TOKENIZER_CHECK
        if (!E->oom)
            check_segment(E, c, j, limit, node);
#endif
        if (!E->oom)
            node = trace(E, node, c->f, j == 0, &E->base_run, &r);
    }
    size_t n_out = r.count < r.limit ? r.count : r.limit;
    for (size_t k = 0; k < n_out && !E->oom && !E->stop; k++)
        deliver(E, r.v.v[(r.count - 1 - k) % (r.limit ? r.limit : 1)]);
    if (E->count_all && !E->oom)
        E->total += r.count - n_out;
    axl_free(E->alloc, r.v.v);
    free_checkpoints(E);
}

static void word_end(encoder *E) {
    if (E->oom || E->stop || (!E->n && !E->run.on && !E->deferred))
        return;
    advance(E, true, NULL);
    if (E->oom || E->stop)
        return;
    if (E->deferred)
        finish_deferred(E);
    else
        emit_path(E, E->base + E->n);
}

static void word_begin(encoder *E, const source *src) {
    E->base = E->n = E->front = 0;
#ifdef AXL_TOKENIZER_CHECK
    E->check_front = E->check_reach = E->check_n = 0;
#endif
    E->next_settle = SETTLE_BYTES;
    E->run.on = false;
    E->deferred = false;
    E->score[0] = 0.0;
    E->start[0] = UNSET;
    E->mark[0] = 0;
    E->nsnaps = 0;
    E->snaps[E->nsnaps++] = (snapshot){0, *src};
}

static void add_snapshot(encoder *E, const source *src) {
    size_t pos = E->base + E->n;
    if (E->deferred || pos - E->snaps[E->nsnaps - 1].pos < SNAPSHOT_BYTES)
        return;
    if (E->nsnaps == E->snaps_cap) {
        size_t cap = E->snaps_cap * 2, bytes;
        if (axl_mul_overflow(cap, sizeof *E->snaps, &bytes)) {
            E->oom = true;
            return;
        }
        snapshot *s = axl_realloc(E->alloc, E->snaps, bytes);
        if (!s) {
            E->oom = true;
            return;
        }
        E->snaps = s;
        E->snaps_cap = cap;
    }
    E->snaps[E->nsnaps++] = (snapshot){pos, *src};
}

/* Normalizes, pre-tokenizes and segments one text: content tokens only. Keeps
 * the first `keep` tokens in *out. With count_all, *total is the exact token
 * count; otherwise encoding stops one token past `keep` (*total = keep + 1). */
static axl_status encode_content(const axl_tokenizer *t, const axl_alloc *alloc, const char *text,
                                 size_t length, size_t keep, bool count_all, toks *out,
                                 size_t *total) {
    *out = (toks){alloc, NULL, 0, 0};
    *total = 0;
    if (length && !text)
        return axl_fail(AXL_ERROR_INVALID_ARGUMENT, "tokenize: NULL text");
    if (length > AXL_MAX_TEXT_BYTES)
        return axl_fail(AXL_ERROR_REQUEST, "tokenize: text too long");
    const uint8_t *s = (const uint8_t *)text;
    if (!utf8_valid(s, length))
        return axl_fail(AXL_ERROR_INVALID_ARGUMENT, "tokenize: text is not valid UTF-8");
    source_in in = {t, s, length};
    encoder E = {0};
    E.t = t;
    E.alloc = alloc;
    E.in = &in;
    E.span = t->max_piece > 4 ? t->max_piece : 4;
    E.out = *out;
    E.path = (ring){{alloc, NULL, 0, 0}, SIZE_MAX, 0};
    E.keep = keep;
    E.count_all = count_all;
    E.snaps_cap = 16;
    E.snaps = axl_malloc(alloc, E.snaps_cap * sizeof *E.snaps);
    E.cy.bytes = axl_malloc(alloc, t->max_piece + 1);
    source S = {0}, prev;
    if (!E.snaps || !E.cy.bytes || !word_reserve(&E, 256))
        E.oom = true;
    else
        word_begin(&E, &S);
    unit u;
    while (!E.oom && !E.stop) {
        prev = S;
        if (!source_next(&in, &S, &u))
            break;
        if (unit_is(&u, META, 3) && (E.n || E.run.on || E.deferred)) {
            word_end(&E); /* Metaspace split: every "▁" starts a new word */
            if (E.oom || E.stop)
                break;
            word_begin(&E, &prev);
        }
        word_append(&E, u.b, u.n, u.ob, u.oe);
        add_snapshot(&E, &S);
        advance(&E, false, &S);
    }
    word_end(&E);
    free_checkpoints(&E);
    axl_free(alloc, E.cps);
    axl_free(alloc, E.snaps);
    axl_free(alloc, E.cy.bytes);
#ifdef AXL_TOKENIZER_CHECK
    axl_free(alloc, E.check_rec);
#endif
    axl_free(alloc, E.b);
    axl_free(alloc, E.mark);
    axl_free(alloc, E.ob);
    axl_free(alloc, E.oe);
    axl_free(alloc, E.id);
    axl_free(alloc, E.score);
    axl_free(alloc, E.start);
    axl_free(alloc, E.path.v.v);
    if (E.oom) {
        axl_free(alloc, E.out.v);
        return axl_fail(AXL_ERROR_OUT_OF_MEMORY, "tokenize: out of memory");
    }
    *out = E.out;
    *total = E.total;
    return AXL_OK;
}

/* ---- post-processing -------------------------------------------------------- */

axl_status axl_tokenizer_encode(const axl_tokenizer *t, const axl_alloc *alloc, const char *text,
                                size_t length, bool add_special, uint32_t max_tokens,
                                bool count_all, axl_token_list *out) {
    *out = (axl_token_list){0};
    if (add_special && max_tokens == 1)
        return axl_fail(AXL_ERROR_INVALID_ARGUMENT,
                        "tokenize: max_tokens must be at least 2 with special tokens");
    size_t extra = add_special ? 2 : 0;
    size_t budget = max_tokens ? max_tokens - extra : SIZE_MAX;
    toks c;
    size_t n;
    axl_status s = encode_content(t, alloc, text, length, budget, count_all, &c, &n);
    if (s)
        return s;
    size_t keep = c.n, total = keep + extra;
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
    out->untruncated_count = n + extra;
    out->truncated = keep < n;
    return AXL_OK;
}

axl_status axl_tokenizer_pair(const axl_alloc *alloc, const axl_token_list *a, size_t a_len,
                              const axl_token_list *b, size_t b_len, uint32_t max_tokens,
                              axl_token_list *out) {
    *out = (axl_token_list){0};
    if (max_tokens && max_tokens < 4)
        return axl_fail(AXL_ERROR_INVALID_ARGUMENT,
                        "tokenize: max_tokens must be at least 4 for a pair");
    /* truncate_encodings, LongestFirst, on the content budget max - 4, over
     * the full lengths; neither list holds more than that budget. */
    size_t m = max_tokens ? (size_t)max_tokens - 4 : SIZE_MAX;
    size_t nx = a->untruncated_count, ny = b->untruncated_count;
    size_t n1 = nx, n2 = ny;
    if (max_tokens)
        axl_pair_truncation(nx, ny, m, &n1, &n2);
    if (n1 > a->count || n2 > b->count)
        return axl_fail(AXL_ERROR_INTERNAL, "tokenize: pair texts were not encoded to the budget");
    size_t total = n1 + n2 + 4;
    axl_token *v = axl_malloc(alloc, total * sizeof *v);
    if (!v)
        return axl_fail(AXL_ERROR_OUT_OF_MEMORY, "tokenize: out of memory");
    size_t k = 0;
    v[k++] = (axl_token){AXL_TOKEN_BOS, 0, 0};
    if (n1)
        memcpy(v + k, a->tokens, n1 * sizeof *v);
    k += n1;
    v[k++] = (axl_token){AXL_TOKEN_EOS, (uint32_t)a_len, (uint32_t)a_len};
    v[k++] = (axl_token){AXL_TOKEN_EOS, 0, 0};
    if (n2)
        memcpy(v + k, b->tokens, n2 * sizeof *v);
    k += n2;
    v[k++] = (axl_token){AXL_TOKEN_EOS, (uint32_t)b_len, (uint32_t)b_len};
    out->tokens = v;
    out->count = total;
    out->untruncated_count = nx + ny + 4;
    out->truncated = n1 < nx || n2 < ny;
    return AXL_OK;
}

axl_status axl_tokenizer_encode_pair(const axl_tokenizer *t, const axl_alloc *alloc, const char *a,
                                     size_t a_len, const char *b, size_t b_len, uint32_t max_tokens,
                                     axl_token_list *out) {
    *out = (axl_token_list){0};
    if (max_tokens && max_tokens < 4)
        return axl_fail(AXL_ERROR_INVALID_ARGUMENT,
                        "tokenize: max_tokens must be at least 4 for a pair");
    /* longest_first compares the full lengths, so both texts are counted to
     * the end; neither keeps more than the content budget. */
    size_t m = max_tokens ? (size_t)max_tokens - 4 : SIZE_MAX;
    toks x, y;
    size_t nx, ny;
    axl_status s = encode_content(t, alloc, a, a_len, m, true, &x, &nx);
    if (s)
        return s;
    s = encode_content(t, alloc, b, b_len, m, true, &y, &ny);
    if (!s) {
        axl_token_list la = {x.v, x.n, nx, x.n < nx}, lb = {y.v, y.n, ny, y.n < ny};
        s = axl_tokenizer_pair(alloc, &la, a_len, &lb, b_len, max_tokens, out);
        axl_free(alloc, y.v);
    }
    axl_free(alloc, x.v);
    return s;
}
