/*
 * CBMC harnesses for the tokenizer.json loader (tokenizer.c), on the model of
 * formal/safetensors: each function is checked on its own, with the
 * functions it calls replaced by stubs that do anything their own checks
 * allow.
 *
 *   check_base64     b64_decode on every string of at most XLM_CBMC_LEN
 *                    bytes: it accepts exactly the canonical padded
 *                    encodings, and decodes them to the bytes they encode;
 *   check_validate   charsmap_validate on every double array of at most
 *                    XLM_CBMC_UNITS units and string block of at most 3
 *                    bytes, over an alphabet narrowed to
 *                    XLM_CHARSMAP_LABELS labels: once it accepts, every
 *                    lookup (spm_precompiled's common_prefix_search, written
 *                    here without bounds checks) stays inside both arrays
 *                    and ends on a character boundary, every replacement
 *                    is at most XLM_CHARSMAP_MAX_REPLACEMENT bytes, and
 *                    charsmap_transform gives the same answer;
 *   check_load       charsmap_load on any decoded block of at most
 *                    XLM_CBMC_LEN bytes, with b64_decode and
 *                    charsmap_validate stubbed: the double array is the
 *                    block's little-endian words, the strings are the rest,
 *                    and a failure leaves the tokenizer unset;
 *   check_trie       trie_build and trie_find on every set of at most
 *                    XLM_CBMC_KEYS pieces of at most two bytes: every piece
 *                    is found with the id of its last duplicate, nothing
 *                    else is found, children are sorted by label;
 *   check_vocab      (and check_vocab_bytes, with the total narrowed)
 *                    vocab_load on vocabularies of at most five entries of
 *                    any shape: the scores are copied, min_score is the
 *                    lowest, the controls sit at their ids, every other
 *                    piece is a key, and the pieces total at most
 *                    MAX_VOCAB_BYTES;
 *   check_keys       keys_exactly against its specification;
 *   check_build      xlm_tokenizer_build with every helper stubbed: a
 *                    failure gives no tokenizer, success a complete one, and
 *                    the key array is freed on every path.
 *
 * The layout checks (tokenizer.json's added_tokens, normalizer,
 * pre_tokenizer, post_processor and decoder), each against an independent
 * pattern on every perturbation of the expected tree; see "the layout
 * checks" below:
 *   check_leaf_string, check_leaf_u64, check_leaf_get, check_layout_table
 *                    the helpers they call depend on a string or number only
 *                    through equality with a literal or constant, so trees
 *                    with leaves from one table of literals cover all;
 *   check_shape_metaspace          check_metaspace;
 *   check_shape_added_token0..4    added_token, per control token;
 *   check_shape_added              check_added_tokens, added_token stubbed;
 *   check_shape_replace0..1        is_replace, per content;
 *   check_shape_normalizer         check_normalizer, is_replace stubbed;
 *   check_shape_template_item0..3  template_item, per item;
 *   check_shape_template_special0..1  template_special, per token;
 *   check_shape_post               check_post_processor, both stubbed.
 *
 * Copyright 2026 Artalis. Licensed under the Apache License, Version 2.0.
 */
#include <math.h>
/* glibc's isfinite is __builtin_isfinite, which CBMC 6.11 does not model;
 * tokenizer.c's include of math.h is guarded, so this definition stays. */
#undef isfinite
#define isfinite(x) __CPROVER_isfinited(x)
#ifndef XLM_CHARSMAP_LABELS
#define XLM_CHARSMAP_LABELS 4
#endif
/* The size caps, narrowed so that the bounded inputs reach both sides of
 * them: replacements of up to 3 bytes against a cap of 1. The vocabulary's
 * total is a variable: check_vocab keeps the real 8 MiB (so the piece cap is
 * what stops a long piece), check_vocab_bytes narrows it to 18 against
 * vocabularies of up to five pieces (the four controls take 17 bytes). */
#define XLM_CHARSMAP_MAX_REPLACEMENT 1u
#include <stddef.h>
static size_t vocab_cap;
#define MAX_VOCAB_BYTES vocab_cap
#include "tokenizer.c"

#ifndef XLM_CBMC_LEN
#define XLM_CBMC_LEN 8
#endif
#ifndef XLM_CBMC_UNITS
#define XLM_CBMC_UNITS 4
#endif
#ifndef XLM_CBMC_KEYS
#define XLM_CBMC_KEYS 2
#endif

size_t nondet_size(void);
uint32_t nondet_u32(void);
uint64_t nondet_u64(void);
int nondet_int(void);
unsigned char nondet_uchar(void);
char nondet_char(void);
double nondet_double(void);
_Bool nondet_bool(void);

/* ---- foundation.c's xlm_fail (compiled under another name) --------------- */

xlm_status xlm_fail(xlm_status status, const char *fmt, ...) {
    (void)fmt;
    return status;
}

/* ---- the C library ------------------------------------------------------- */

/* qsort compares and moves only elements of the array. */
void qsort(void *base, size_t count, size_t size, int (*cmp)(const void *, const void *)) {
    unsigned char *b = base, tmp[64];
    __CPROVER_assert(size <= sizeof tmp, "qsort element fits the model");

    for (size_t i = 1; i < count; i++)
        for (size_t j = i; j > 0 && cmp(b + (j - 1) * size, b + j * size) > 0; j--) {
            memcpy(tmp, b + j * size, size);
            memcpy(b + j * size, b + (j - 1) * size, size);
            memcpy(b + (j - 1) * size, tmp, size);
        }
}

/* ---- allocation ---------------------------------------------------------- */

/* The caller's allocator: any allocation may fail. */
static void *heap_allocate(void *context, size_t size) {
    (void)context;
    return nondet_bool() ? NULL : malloc(size);
}

static void *heap_reallocate(void *context, void *p, size_t size) {
    (void)context;
    return nondet_bool() ? NULL : realloc(p, size);
}

static void heap_release(void *context, void *p) {
    (void)context;
    free(p);
}

static const xlm_alloc heap = {NULL, heap_allocate, heap_reallocate, heap_release};
static xlm_arena arena = {&heap, NULL, 0, 0};

/* xlm_arena_alloc: a block of exactly the size asked for, or NULL. The
 * arena's blocks live until the harness releases them. */
#define ARENA_BLOCKS 8
static void *arena_blocks[ARENA_BLOCKS];
static size_t arena_count;

void *contract_arena(xlm_arena *a, size_t size, size_t align);

void *contract_arena(xlm_arena *a, size_t size, size_t align) {
    (void)a, (void)align;
    if (nondet_bool())
        return NULL;
    __CPROVER_assert(arena_count < ARENA_BLOCKS, "the arena model holds every block");
    void *p = malloc(size);
    arena_blocks[arena_count++] = p;
    return p;
}

static void arena_release(void) {
    for (size_t i = 0; i < arena_count; i++)
        free(arena_blocks[i]);
    arena_count = 0;
}

/* An array of exactly k elements of type T, 1 <= k <= 8: a typed object of
 * constant size, so that CBMC keeps it as an array. */
#define TYPED(T, k)                                                                                \
    ((k) == 1   ? malloc(sizeof(T))                                                                \
     : (k) == 2 ? malloc(2 * sizeof(T))                                                            \
     : (k) == 3 ? malloc(3 * sizeof(T))                                                            \
     : (k) == 4 ? malloc(4 * sizeof(T))                                                            \
     : (k) == 5 ? malloc(5 * sizeof(T))                                                            \
     : (k) == 6 ? malloc(6 * sizeof(T))                                                            \
     : (k) == 7 ? malloc(7 * sizeof(T))                                                            \
     : (k) == 8 ? malloc(8 * sizeof(T))                                                            \
                : (__CPROVER_assert(0, "an array of 1..8 elements"), NULL))

/* ---- check_base64 -------------------------------------------------------- */

static const char b64_alphabet[] =
    "ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz0123456789+/";

/* RFC 4648 with padding: 4 * ceil(m / 3) characters. */
static void b64_encode(const uint8_t *b, size_t m, char *out) {
    size_t o = 0;
    for (size_t i = 0; i < m; i += 3) {
        uint32_t w = (uint32_t)b[i] << 16;
        if (i + 1 < m)
            w |= (uint32_t)b[i + 1] << 8;
        if (i + 2 < m)
            w |= b[i + 2];
        out[o++] = b64_alphabet[w >> 18 & 63];
        out[o++] = b64_alphabet[w >> 12 & 63];
        out[o++] = i + 1 < m ? b64_alphabet[w >> 6 & 63] : '=';
        out[o++] = i + 2 < m ? b64_alphabet[w & 63] : '=';
    }
}

void check_base64(void) {
    /* Soundness: whatever is accepted is the encoding of what comes out. */
    size_t n = nondet_size();
    __CPROVER_assume(n <= XLM_CBMC_LEN);
    char *s = malloc(n ? n : 1);
    for (size_t i = 0; i < n; i++)
        s[i] = nondet_char();
    uint8_t *out = NULL;
    size_t out_n = nondet_size();
    if (b64_decode(&arena, s, n, &out, &out_n) == XLM_OK) {
        __CPROVER_assert(out_n >= 1 && (out_n + 2) / 3 * 4 == n, "the length round-trips");
        char again[XLM_CBMC_LEN];
        b64_encode(out, out_n, again);
        for (size_t i = 0; i < n; i++)
            __CPROVER_assert(again[i] == s[i], "the text is the canonical encoding of the bytes");
    }
    arena_release();
    free(s);

    /* Completeness: every non-empty byte string's encoding is accepted. */
    size_t m = nondet_size();
    __CPROVER_assume(m >= 1 && m <= XLM_CBMC_LEN / 4 * 3);
    uint8_t bytes[XLM_CBMC_LEN];
    for (size_t i = 0; i < m; i++)
        bytes[i] = nondet_uchar();
    char text[XLM_CBMC_LEN];
    b64_encode(bytes, m, text);
    out = NULL;
    xlm_status st = b64_decode(&arena, text, (m + 2) / 3 * 4, &out, &out_n);
    __CPROVER_assert(st == XLM_OK || st == XLM_ERROR_OUT_OF_MEMORY, "an encoding is accepted");
    if (st == XLM_OK) {
        __CPROVER_assert(out_n == m, "to as many bytes");
        for (size_t i = 0; i < m; i++)
            __CPROVER_assert(out[i] == bytes[i], "to the same bytes");
    }
    arena_release();
}

/* ---- check_validate ------------------------------------------------------ */

/* common_prefix_search as spm_precompiled 0.1.4 walks it, with no bounds
 * checks of its own: what validation must make safe. */
static int64_t lookup(const uint32_t *a, size_t n, const uint8_t *norm, size_t norm_n,
                      const uint8_t *key, size_t k) {
    __CPROVER_assert(n >= 1, "the array has a root");
    size_t pos = da_offset(a[0]);
    for (size_t i = 0; i < k; i++) {
        uint8_t c = key[i];
        if (c == 0)
            break;
        pos ^= c;
        __CPROVER_assert(pos < n, "a lookup's label index lies in the array");
        uint32_t u = a[pos];
        if (da_label(u) != c)
            return -1;
        pos ^= da_offset(u);
        if (da_has_leaf(u)) {
            __CPROVER_assert(pos < n, "a lookup's leaf index lies in the array");
            size_t v = da_value(a[pos]);
            __CPROVER_assert(v <= norm_n, "a replacement starts in the strings");
            __CPROVER_assert(v == norm_n || (norm[v] & 0xC0) != 0x80,
                             "a replacement starts on a character");
            size_t e = v;
            while (e < norm_n && norm[e])
                e++;
            __CPROVER_assert(e - v <= XLM_CHARSMAP_MAX_REPLACEMENT,
                             "a replacement is no longer than the cap");
            return (int64_t)v;
        }
    }
    return -1;
}

void check_validate(void) {
    size_t n = XLM_CBMC_UNITS, norm_n = nondet_size();
    __CPROVER_assume(norm_n <= 3);
    uint32_t *a = malloc(n * sizeof *a);
    for (size_t i = 0; i < n; i++)
        a[i] = nondet_u32();
    uint8_t *norm = malloc(norm_n ? norm_n : 1);
    for (size_t i = 0; i < norm_n; i++)
        norm[i] = nondet_uchar();
    if (charsmap_validate(&arena, a, n, norm, norm_n) == XLM_OK) {
        /* A key of n labels reaches every state a longer one can. */
        uint8_t key[XLM_CBMC_UNITS];
        size_t k = nondet_size();
        __CPROVER_assume(k <= n);
        for (size_t i = 0; i < k; i++) {
            key[i] = nondet_uchar();
            __CPROVER_assume(key[i] < XLM_CHARSMAP_LABELS);
        }
        int64_t want = lookup(a, n, norm, norm_n, key, k);
        xlm_tokenizer t;
        t.da = a, t.da_n = n, t.norm = norm, t.norm_n = norm_n;
        __CPROVER_assert(charsmap_transform(&t, key, k) == want,
                         "charsmap_transform is the lookup");
    }
    free(a);
    free(norm);
}

/* ---- check_load ---------------------------------------------------------- */

static uint8_t *decoded;
static size_t decoded_n;

/* b64_decode (check_base64): an error, or any block of bytes. */
xlm_status contract_b64(xlm_arena *a, const char *s, size_t n, uint8_t **out, size_t *out_n);

xlm_status contract_b64(xlm_arena *a, const char *s, size_t n, uint8_t **out, size_t *out_n) {
    (void)a, (void)s, (void)n;
    if (nondet_bool())
        return XLM_ERROR_MODEL;
    size_t m = nondet_size();
    __CPROVER_assume(m >= 1 && m <= XLM_CBMC_LEN);
    decoded = malloc(m);
    for (size_t i = 0; i < m; i++)
        decoded[i] = nondet_uchar();
    decoded_n = m;
    *out = decoded;
    *out_n = m;
    return XLM_OK;
}

/* charsmap_validate (check_validate): reads only the arrays it is given. */
xlm_status contract_validate(xlm_arena *ar, const uint32_t *a, size_t n, const uint8_t *norm,
                             size_t norm_n);

xlm_status contract_validate(xlm_arena *ar, const uint32_t *a, size_t n, const uint8_t *norm,
                             size_t norm_n) {
    (void)ar;
    __CPROVER_assert(n >= 1 && __CPROVER_r_ok(a, n * sizeof *a), "the double array exists");
    __CPROVER_assert(__CPROVER_r_ok(norm, norm_n), "the strings exist");
    return nondet_bool() ? XLM_OK : XLM_ERROR_MODEL;
}

/* charsmap_load's one arena allocation, the double array: exactly the
 * units asked for, as a typed array. */
void *contract_words(xlm_arena *a, size_t size, size_t align);

void *contract_words(xlm_arena *a, size_t size, size_t align) {
    (void)a, (void)align;
    __CPROVER_assert(size % sizeof(uint32_t) == 0, "the array is whole words");
    if (nondet_bool())
        return NULL;
    __CPROVER_assert(arena_count < ARENA_BLOCKS, "the arena model holds every block");
    void *p = TYPED(uint32_t, size / sizeof(uint32_t));
    arena_blocks[arena_count++] = p;
    return p;
}

void check_load(void) {
    xlm_json b64 = {.kind = XLM_JSON_STRING};
    b64.u.string.data = "AAAA";
    b64.u.string.length = 4;
    xlm_tokenizer t;
    memset(&t, 0, sizeof t);
    decoded = NULL;
    if (charsmap_load(&arena, &b64, &t) == XLM_OK) {
        __CPROVER_assert(t.da_n >= 1 && 4 + 4 * t.da_n + t.norm_n == decoded_n,
                         "the block is its size word, the array and the strings");
        __CPROVER_assert(t.norm == decoded + 4 + 4 * t.da_n, "the strings follow the array");
        for (size_t i = 0; i < t.da_n; i++) {
            const uint8_t *q = decoded + 4 + 4 * i;
            __CPROVER_assert(t.da[i] == ((uint32_t)q[0] | (uint32_t)q[1] << 8 |
                                         (uint32_t)q[2] << 16 | (uint32_t)q[3] << 24),
                             "the array is the block's little-endian words");
        }
    } else {
        __CPROVER_assert(!t.da && !t.da_n && !t.norm && !t.norm_n,
                         "a failure leaves the tokenizer unset");
    }
    arena_release();
    free(decoded);
}

/* ---- check_trie ---------------------------------------------------------- */

/* An array of k elements, 1 <= k <= 1 + 2 * XLM_CBMC_KEYS: as many as a trie
 * of XLM_CBMC_KEYS pieces of two bytes has nodes. */
#define TRIE_MAX (1 + 2 * XLM_CBMC_KEYS)
#define TRIE_TYPED(T, k)                                                                           \
    ((k) == 1                    ? malloc(sizeof(T))                                               \
     : (k) == 2                  ? malloc(2 * sizeof(T))                                           \
     : (k) == 3                  ? malloc(3 * sizeof(T))                                           \
     : (k) == 4 && TRIE_MAX >= 4 ? malloc(4 * sizeof(T))                                           \
     : (k) == 5 && TRIE_MAX >= 5 ? malloc(5 * sizeof(T))                                           \
     : (k) == 6 && TRIE_MAX >= 6 ? malloc(6 * sizeof(T))                                           \
     : (k) == 7 && TRIE_MAX >= 7 ? malloc(7 * sizeof(T))                                           \
                                 : (__CPROVER_assert(0, "a trie array"), NULL))

/* trie_build's allocations, in the order it makes them, as typed arrays of
 * exactly the elements asked for: first, next, last, path and order
 * (uint32_t), the labels (uint8_t) and values (int32_t) from the heap; then
 * child_begin (uint32_t), child_count (uint16_t), the labels and values from
 * the arena. Any of them may fail. */
static int heap_calls, trie_arena_calls;

void *contract_heap(const xlm_alloc *a, size_t size);

void *contract_heap(const xlm_alloc *a, size_t size) {
    (void)a;
    int call = heap_calls++;
    __CPROVER_assert(call < 7, "seven heap arrays");
    if (nondet_bool())
        return NULL;
    if (call < 5) {
        __CPROVER_assert(size % sizeof(uint32_t) == 0, "whole uint32_t");
        return TRIE_TYPED(uint32_t, size / sizeof(uint32_t));
    }
    if (call == 5)
        return TRIE_TYPED(uint8_t, size);
    __CPROVER_assert(size % sizeof(int32_t) == 0, "whole int32_t");
    return TRIE_TYPED(int32_t, size / sizeof(int32_t));
}

void *contract_trie_arena(xlm_arena *ar, size_t size, size_t align);

void *contract_trie_arena(xlm_arena *ar, size_t size, size_t align) {
    (void)ar;
    int call = trie_arena_calls++;
    __CPROVER_assert(call < 4, "four arena arrays");
    if (nondet_bool())
        return NULL;
    void *p;
    if (call == 0) {
        __CPROVER_assert(size % sizeof(uint32_t) == 0 && align == _Alignof(uint32_t), "uint32_t");
        p = TRIE_TYPED(uint32_t, size / sizeof(uint32_t));
    } else if (call == 1) {
        __CPROVER_assert(size % sizeof(uint16_t) == 0 && align == _Alignof(uint16_t), "uint16_t");
        p = TRIE_TYPED(uint16_t, size / sizeof(uint16_t));
    } else if (call == 2) {
        p = TRIE_TYPED(uint8_t, size);
    } else {
        __CPROVER_assert(size % sizeof(int32_t) == 0 && align == _Alignof(int32_t), "int32_t");
        p = TRIE_TYPED(int32_t, size / sizeof(int32_t));
    }
    arena_blocks[arena_count++] = p;
    return p;
}

void check_trie(void) {
    static uint8_t text[2 * XLM_CBMC_KEYS];
    for (size_t i = 0; i < sizeof text; i++)
        text[i] = nondet_uchar();
    size_t nk = nondet_size();
    __CPROVER_assume(nk <= XLM_CBMC_KEYS);
    piece_key given[XLM_CBMC_KEYS];
    for (size_t i = 0; i < nk; i++) {
        uint32_t n = nondet_u32();
        __CPROVER_assume(n <= 2);
        given[i] = (piece_key){text + 2 * i, n, (uint32_t)(4 + i)};
    }
    piece_key *keys = nk ? TYPED(piece_key, nk) : NULL;
    for (size_t i = 0; i < nk; i++)
        keys[i] = given[i];
    xlm_tokenizer t;
    memset(&t, 0, sizeof t);
    if (trie_build(&arena, keys, nk, &t) == XLM_OK) {
        uint32_t longest = 0, total = 1;
        for (size_t i = 0; i < nk; i++) {
            total += given[i].n;
            if (given[i].n > longest)
                longest = given[i].n;
        }
        __CPROVER_assert(t.max_piece == longest, "max_piece is the longest piece");
        __CPROVER_assert(t.nodes >= 1 && t.nodes <= total, "a node per distinct prefix at most");
        for (uint32_t k = 0; k < t.nodes; k++) {
            uint32_t b = t.child_begin[k], e = b + t.child_count[k];
            __CPROVER_assert(b > k && e <= t.nodes, "children follow their parent, in the trie");
            for (uint32_t c = b; c + 1 < e; c++)
                __CPROVER_assert(t.label[c] < t.label[c + 1], "children are sorted by label");
        }
        uint8_t c = nondet_uchar(); /* every byte */
        __CPROVER_assert(!t.root[c] || (t.root[c] < t.nodes && t.label[t.root[c]] == c),
                         "the root's table points at its children");
        /* Each piece is found, as the last of its duplicates. */
        for (size_t i = 0; i < nk; i++) {
            if (!given[i].n)
                continue;
            int32_t want = -1;
            for (size_t j = 0; j < nk; j++)
                if (given[j].n == given[i].n && !memcmp(given[j].s, given[i].s, given[i].n))
                    want = (int32_t)given[j].id;
            __CPROVER_assert(trie_find(&t, given[i].s, given[i].n) == want,
                             "a piece is found with its id");
        }
        /* Nothing else is. */
        uint8_t q[3];
        size_t qn = nondet_size();
        __CPROVER_assume(qn <= 3);
        for (size_t i = 0; i < qn; i++)
            q[i] = nondet_uchar();
        bool known = false;
        for (size_t j = 0; j < nk; j++)
            known |= qn && given[j].n == qn && !memcmp(given[j].s, q, qn);
        if (!known)
            __CPROVER_assert(trie_find(&t, q, qn) == -1, "anything else is not found");
    }
    arena_release();
    free(keys);
}

/* ---- check_vocab --------------------------------------------------------- */

static xlm_json vocab_node, entries[5], pieces[5], scores[5];
static xlm_json *entry_items[5], *pair_items[10];

static void vocab_check(void) {
    static const char *const texts[] = {"<s>", "<pad>", "</s>", "<unk>", "a", ""};
    size_t nv = nondet_size();
    __CPROVER_assume(nv >= 1 && nv <= 5);
    for (size_t i = 0; i < nv; i++) {
        int k = nondet_int();
        __CPROVER_assume(k >= 0 && k <= 6);
        pieces[i].kind = nondet_bool() ? XLM_JSON_STRING : XLM_JSON_NUMBER;
        if (k < 6) {
            pieces[i].u.string.data = texts[k];
            pieces[i].u.string.length = strlen(texts[k]);
        } else { /* longer than a piece can be */
            pieces[i].u.string.data = "<pad>";
            pieces[i].u.string.length = nondet_size();
            __CPROVER_assume(pieces[i].u.string.length > MAX_PIECE_BYTES);
        }
        scores[i].kind = nondet_bool() ? XLM_JSON_NUMBER : XLM_JSON_STRING;
        scores[i].u.number = nondet_double();
        __CPROVER_assume(isfinite(scores[i].u.number)); /* json.c's numbers are finite */
        entries[i] = (xlm_json){.kind = nondet_bool() ? XLM_JSON_ARRAY : XLM_JSON_OBJECT,
                                .u.array = {pair_items + 2 * i, nondet_size()}};
    }
    for (size_t i = 0; i < 5; i++) { /* every slot, whatever nv is */
        entry_items[i] = &entries[i];
        pair_items[2 * i] = &pieces[i];
        pair_items[2 * i + 1] = &scores[i];
    }
    vocab_node = (xlm_json){.kind = XLM_JSON_ARRAY, .u.array = {entry_items, nv}};
    double *score = TYPED(double, nv);
    piece_key *keys = TYPED(piece_key, nv);
    size_t nk = nondet_size();
    double lowest = nondet_double();
    if (vocab_load(&vocab_node, score, keys, &nk, &lowest) == XLM_OK) {
        size_t controls = nv < 4 ? nv : 4;
        __CPROVER_assert(nk == nv - controls, "every piece but the controls is a key");
        for (size_t i = 0; i < controls; i++)
            __CPROVER_assert(str_eq(&pieces[i], control_piece[i], strlen(control_piece[i])),
                             "the controls sit at their ids");
        for (size_t j = 0; j < nk; j++) {
            size_t i = controls + j;
            __CPROVER_assert(keys[j].id == i &&
                                 keys[j].s == (const uint8_t *)pieces[i].u.string.data &&
                                 keys[j].n == pieces[i].u.string.length,
                             "a key is its piece");
            __CPROVER_assert(keys[j].n <= MAX_PIECE_BYTES, "no piece is longer than the cap");
        }
        size_t total = 0;
        for (size_t i = 0; i < nv; i++)
            total += pieces[i].u.string.length;
        __CPROVER_assert(total <= MAX_VOCAB_BYTES, "the pieces total no more than the cap");
        bool attained = false;
        for (size_t i = 0; i < nv; i++) {
            __CPROVER_assert(score[i] == scores[i].u.number, "the scores are copied");
            __CPROVER_assert(lowest <= score[i], "min_score is a lower bound");
            attained |= lowest == score[i];
        }
        __CPROVER_assert(attained, "min_score is a score");
    }
    free(score);
    free(keys);
}

void check_vocab(void) {
    vocab_cap = 8u << 20;
    vocab_check();
}

void check_vocab_bytes(void) {
    vocab_cap = 18;
    vocab_check();
}

/* ---- check_keys ---------------------------------------------------------- */

/* keys_exactly against its specification: on any object of up to three
 * members named from three listed keys or another name, it is true exactly
 * when every member is listed and every required key is present (members
 * are distinct, as the JSON parser makes them). */
void check_keys(void) {
    static const char *const listed[] = {"ab", "a", "b"};
    static const char text[] = "ab\0a\0b\0ba"; /* every name, in one object */
    static const size_t at[] = {0, 3, 5, 7}, len[] = {2, 1, 1, 2};
    static xlm_json obj;
    static xlm_json_member members[3];
    size_t count = nondet_size(), n_total = nondet_size(), n_required = nondet_size();
    __CPROVER_assume(count <= 3 && n_total <= 3 && n_required <= n_total);
    size_t which[3];
    for (size_t i = 0; i < count; i++) {
        which[i] = nondet_size();
        __CPROVER_assume(which[i] < 4);
        for (size_t j = 0; j < i; j++)
            __CPROVER_assume(which[j] != which[i]);
        members[i] = (xlm_json_member){text + at[which[i]], len[which[i]], &obj};
    }
    obj.kind = nondet_bool() ? XLM_JSON_OBJECT : XLM_JSON_ARRAY;
    obj.u.object.count = count;
    obj.u.object.members = members;
    bool want = obj.kind == XLM_JSON_OBJECT;
    for (size_t i = 0; i < count; i++)
        want &= which[i] < n_total; /* listed[k] is name k */
    for (size_t k = 0; k < n_required; k++) {
        bool present = false;
        for (size_t i = 0; i < count; i++)
            present |= which[i] == k;
        want &= present;
    }
    __CPROVER_assert(keys_exactly(&obj, listed, n_required, n_total) == want,
                     "keys_exactly is its specification");
}

/* ---- check_build --------------------------------------------------------- */

/* The shape checks: any answer. */
bool contract_added(const xlm_json *v);

bool contract_added(const xlm_json *v) {
    (void)v;
    return nondet_bool();
}

bool contract_metaspace(const xlm_json *v, bool decoder);

bool contract_metaspace(const xlm_json *v, bool decoder) {
    (void)v, (void)decoder;
    return nondet_bool();
}

bool contract_post(const xlm_json *v);

bool contract_post(const xlm_json *v) {
    (void)v;
    return nondet_bool();
}

/* check_normalizer: an error, or the precompiled_charsmap node, which it
 * has checked is a string. */
static xlm_json charsmap_node = {.kind = XLM_JSON_STRING};

xlm_status contract_normalizer(const xlm_json *v, const xlm_json **charsmap, bool *strip_right);

xlm_status contract_normalizer(const xlm_json *v, const xlm_json **charsmap, bool *strip_right) {
    (void)v;
    if (nondet_bool())
        return XLM_ERROR_MODEL;
    *charsmap = &charsmap_node;
    *strip_right = nondet_bool();
    return XLM_OK;
}

/* charsmap_load (check_load): an error, or the charsmap set. */
static uint32_t built_da[1];
static uint8_t built_norm[1];

xlm_status contract_charsmap(xlm_arena *ar, const xlm_json *b64, xlm_tokenizer *t);

xlm_status contract_charsmap(xlm_arena *ar, const xlm_json *b64, xlm_tokenizer *t) {
    (void)ar;
    __CPROVER_assert(b64 && b64->kind == XLM_JSON_STRING, "the charsmap is a string");
    if (nondet_bool())
        return XLM_ERROR_MODEL;
    t->da = built_da, t->da_n = 1, t->norm = built_norm, t->norm_n = 0;
    return XLM_OK;
}

/* vocab_load (check_vocab): writes only the score and key arrays it is
 * given; an error, or at most one key per entry and a finite min_score. */
static double built_min;

xlm_status contract_vocab(const xlm_json *vocab, double *score, piece_key *keys, size_t *nk,
                          double *min_score);

xlm_status contract_vocab(const xlm_json *vocab, double *score, piece_key *keys, size_t *nk,
                          double *min_score) {
    size_t nv = vocab->u.array.count;
    __CPROVER_assert(__CPROVER_w_ok(score, nv * sizeof *score), "the scores have room");
    __CPROVER_assert(__CPROVER_w_ok(keys, nv * sizeof *keys), "the keys have room");
    if (nondet_bool())
        return XLM_ERROR_MODEL;
    size_t n = nondet_size();
    __CPROVER_assume(n <= nv);
    built_min = nondet_double();
    __CPROVER_assume(isfinite(built_min));
    *nk = n;
    *min_score = built_min;
    return XLM_OK;
}

/* trie_build (check_trie): reads the keys it is given; an error, or done. */
xlm_status contract_trie(xlm_arena *ar, piece_key *keys, size_t nk, xlm_tokenizer *t);

xlm_status contract_trie(xlm_arena *ar, piece_key *keys, size_t nk, xlm_tokenizer *t) {
    (void)ar, (void)t;
    __CPROVER_assert(__CPROVER_r_ok(keys, nk * sizeof *keys), "the keys exist");
    return nondet_bool() ? XLM_OK : XLM_ERROR_MODEL;
}

/* keys_exactly (check_keys): any answer. check_build's objects hold every
 * required key, which is what a true answer guarantees. */
bool contract_keys(const xlm_json *obj, const char *const *keys, size_t n_required, size_t n_total);

bool contract_keys(const xlm_json *obj, const char *const *keys, size_t n_required,
                   size_t n_total) {
    (void)obj, (void)keys, (void)n_required, (void)n_total;
    return nondet_bool();
}

/* xlm_json_u64 for check_build: false for anything but a number, else any
 * value or false. */
bool contract_u64(const xlm_json *v, uint64_t *out);

bool contract_u64(const xlm_json *v, uint64_t *out) {
    if (!v || v->kind != XLM_JSON_NUMBER || nondet_bool())
        return false;
    *out = nondet_u64();
    return true;
}

#define BUILD_NODES 6 /* a success needs five: "1.0", null, "Unigram", a number, a vocabulary */
static xlm_json build_nodes[BUILD_NODES];

static xlm_json *any_build_node(void) {
    size_t i = nondet_size();
    __CPROVER_assume(i < BUILD_NODES);
    return &build_nodes[i];
}

/* The root holds the nine top-level keys and the model its three required
 * keys and perhaps byte_fallback, each over any of six nodes of any kind:
 * strings "1.0", "Unigram" or other, arrays of the model's vocabulary size
 * or any other. */
void check_build(void) {
    static const char *const top[] = {"version",        "truncation", "padding",
                                      "added_tokens",   "normalizer", "pre_tokenizer",
                                      "post_processor", "decoder",    "model"};
    static const char *const model_keys[] = {"type", "unk_id", "vocab", "byte_fallback"};
    static const char *const strings[] = {"1.0", "Unigram", "x"};
    static xlm_json root, model;
    static xlm_json_member root_members[9], model_members[4];
    for (size_t n = 0; n < BUILD_NODES; n++) {
        int k = nondet_int();
        __CPROVER_assume(k >= XLM_JSON_NULL && k <= XLM_JSON_OBJECT && k != XLM_JSON_OBJECT);
        build_nodes[n].kind = (xlm_json_kind)k;
        if (k == XLM_JSON_STRING) {
            size_t s = nondet_size();
            __CPROVER_assume(s < 3);
            build_nodes[n].u.string.data = strings[s];
            build_nodes[n].u.string.length = s == 0 ? 3 : s == 1 ? 7 : 1;
        } else if (k == XLM_JSON_ARRAY) {
            build_nodes[n].u.array.items = NULL; /* read only by vocab_load */
            build_nodes[n].u.array.count = nondet_bool() ? XLM_VOCAB : nondet_size();
        }
    }
    size_t mc = nondet_bool() ? 4 : 3;
    for (size_t i = 0; i < mc; i++)
        model_members[i] =
            (xlm_json_member){model_keys[i], strlen(model_keys[i]), any_build_node()};
    model.kind = XLM_JSON_OBJECT;
    model.u.object.members = model_members;
    model.u.object.count = mc;
    for (size_t i = 0; i < 9; i++)
        root_members[i] = (xlm_json_member){top[i], strlen(top[i]),
                                            i == 8 && nondet_bool() ? &model : any_build_node()};
    root.kind = XLM_JSON_OBJECT;
    root.u.object.members = root_members;
    root.u.object.count = 9;

    xlm_tokenizer *t = (xlm_tokenizer *)&root; /* stale output, to be cleared */
    xlm_status s = xlm_tokenizer_build(&arena, &root, &t);
    if (s == XLM_OK) {
#ifdef XLM_CBMC_REACH
        __CPROVER_assert(0, "a success is reachable"); /* must fail: not vacuous */
#endif
        __CPROVER_assert(t != NULL, "a tokenizer");
        __CPROVER_assert(t->vocab_size == XLM_VOCAB && t->unk_id == XLM_TOKEN_UNK,
                         "of the model's vocabulary");
        __CPROVER_assert(t->da == built_da && t->score != NULL, "with its charsmap and scores");
        __CPROVER_assert(t->unk_score == built_min - UNK_PENALTY, "unknowns score below the rest");
    } else {
        __CPROVER_assert(t == NULL, "a failure gives no tokenizer");
    }
    arena_release();
}

/* ---- the layout checks --------------------------------------------------- */

/* check_added_tokens, check_normalizer, check_metaspace and
 * check_post_processor read a JSON tree in three ways only: a node's kind;
 * a string through xlm_json_is_string against a literal; a number through
 * xlm_json_u64 compared with a constant. Member names are read through
 * xlm_json_get and keys_exactly, against literals. The leaf checks below
 * show that each of these depends on the bytes only through equality with
 * the literal or the constant. So a string equal to none of the literals the
 * four functions use behaves like "x" in every comparison they make, and a
 * number equal to none of their constants like 0.5. tools/formal.py checks
 * that layout_strings holds every literal in those functions' source.
 *
 * The layout checks then build every perturbation of the expected tree
 * with leaves drawn from these tables:
 * - every node gets any kind; a string is any table entry, a number any
 *   table constant or 0.5;
 * - an array has any length up to one more than its longest expected form
 *   (the extra item a leaf of any kind); an array where none is expected
 *   has zero or one leaf;
 * - an object has any subset of the members of every form expected there,
 *   plus possibly one member named by any table entry (or "x"); an object
 *   where none is expected has zero or one such member;
 * - a leaf (an extra item or member) has any kind, with an empty array or
 *   object.
 * Member names are distinct, as the parser makes them; their order does not
 * matter to xlm_json_get or keys_exactly (check_keys). The specification is
 * the pattern itself: shape_match() says which trees are the expected ones,
 * independently of tokenizer.c.
 *
 * In these checks the helpers are stubbed to those specifications, computed
 * on table indices (below), and so are the layout functions' own helpers
 * once checked: added_token, is_replace, template_item and template_special.
 * A stubbed helper's subtree is an opaque leaf (P_OPAQUE) whose answer to
 * each question the stub may ask is free; the caller's check then holds for
 * every answer, and the helper's own check shows the answer is the
 * pattern's. Questions are asked with concrete arguments, one check per
 * argument. On an M1 Max each check takes under four minutes and 6 GB. */

typedef struct {
    const char *s;
    size_t n;
} lit;

#define LIT(x) {x, sizeof(x) - 1}
/* Every string literal in the four functions and the arrays they read
 * (formal.py checks this against tokenizer.c), and "x". */
static const lit layout_strings[] = {
    LIT("x"),
    /* check_added_tokens, control_piece */
    LIT("id"), LIT("content"), LIT("single_word"), LIT("lstrip"), LIT("rstrip"), LIT("normalized"),
    LIT("special"), LIT("<s>"), LIT("<pad>"), LIT("</s>"), LIT("<unk>"), LIT("<mask>"),
    /* is_replace, check_normalizer */
    LIT("type"), LIT("pattern"), LIT("Regex"), LIT("Replace"), LIT(" {2,}"), LIT("normalizers"),
    LIT("Sequence"), LIT("precompiled_charsmap"), LIT("Precompiled"), LIT("strip_left"),
    LIT("strip_right"), LIT("Strip"), LIT(" "), LIT("\xE2\x96\x81"),
    /* check_metaspace */
    LIT("replacement"), LIT("add_prefix_space"), LIT("prepend_scheme"), LIT("split"),
    LIT("Metaspace"), LIT("always"),
    /* template_item, template_special, check_post_processor */
    LIT("type_id"), LIT("ids"), LIT("tokens"), LIT("single"), LIT("pair"), LIT("special_tokens"),
    LIT("TemplateProcessing"), LIT("SpecialToken"), LIT("A"), LIT("B")};
#define N_STRINGS (sizeof layout_strings / sizeof *layout_strings)

/* Every constant the functions compare a number with, and 0.5. */
static const double layout_numbers[] = {0.5, 0, 1, 2, 3, MASK_ID};
#define N_NUMBERS (sizeof layout_numbers / sizeof *layout_numbers)

/* A literal's place in layout_strings; it must be there. */
static size_t lit_index(const char *s) {
    for (size_t i = 0; i < N_STRINGS; i++)
        if (!strcmp(s, layout_strings[i].s))
            return i;
    __CPROVER_assert(0, "a literal in layout_strings");
    return 0;
}

/* The table's entries are distinct, so equal indices are equal strings. */
void check_layout_table(void) {
    for (size_t i = 0; i < N_STRINGS; i++) {
        __CPROVER_assert(strlen(layout_strings[i].s) == layout_strings[i].n, "lengths");
        for (size_t j = 0; j < i; j++)
            __CPROVER_assert(strcmp(layout_strings[i].s, layout_strings[j].s) != 0, "distinct");
    }
}

/* ---- leaf checks ---------------------------------------------------------- */

static xlm_json leaf;
static char leaf_bytes[XLM_CBMC_LEN], literal_bytes[XLM_CBMC_LEN + 1];

/* xlm_json_is_string on any node, string of up to XLM_CBMC_LEN bytes and
 * literal of up to XLM_CBMC_LEN bytes: true exactly when the node is a
 * string equal to the literal. */
void check_leaf_string(void) {
    size_t n = nondet_size(), m = nondet_size();
    __CPROVER_assume(n <= XLM_CBMC_LEN && m <= XLM_CBMC_LEN);
    for (size_t i = 0; i < XLM_CBMC_LEN; i++) {
        leaf_bytes[i] = nondet_char();
        literal_bytes[i] = nondet_char();
        __CPROVER_assume(literal_bytes[i] != 0 || i >= m);
    }
    literal_bytes[m] = 0;
    int k = nondet_int();
    __CPROVER_assume(k >= XLM_JSON_NULL && k <= XLM_JSON_OBJECT);
    leaf.kind = (xlm_json_kind)k;
    leaf.u.string.data = leaf_bytes;
    leaf.u.string.length = n;
    bool equal = k == XLM_JSON_STRING && n == m;
    for (size_t i = 0; i < n && i < m; i++)
        equal &= leaf_bytes[i] == literal_bytes[i];
    const xlm_json *v = nondet_bool() ? NULL : &leaf;
    __CPROVER_assert(xlm_json_is_string(v, literal_bytes) == (v && equal),
                     "xlm_json_is_string is equality with the literal");
}

/* xlm_json_u64 compared with each constant: true exactly when the node is a
 * number equal to it, for every double. */
void check_leaf_u64(void) {
    int k = nondet_int();
    __CPROVER_assume(k >= XLM_JSON_NULL && k <= XLM_JSON_OBJECT);
    leaf.kind = (xlm_json_kind)k;
    leaf.u.number = nondet_double();
    size_t c = nondet_size();
    __CPROVER_assume(c >= 1 && c < N_NUMBERS);
    uint64_t want = (uint64_t)layout_numbers[c], got = nondet_u64();
    const xlm_json *v = nondet_bool() ? NULL : &leaf;
    bool ok = xlm_json_u64(v, &got);
    __CPROVER_assert((ok && got == want) ==
                         (v && k == XLM_JSON_NUMBER && leaf.u.number == layout_numbers[c]),
                     "xlm_json_u64 then == c is equality with c");
}

/* xlm_json_get on any node and an object of up to three members with
 * distinct names of up to two bytes, for a key of up to two bytes: the
 * member of that name, or NULL. */
void check_leaf_get(void) {
    static xlm_json values[3];
    static xlm_json_member members[3];
    static char names[3][2], key[3];
    size_t count = nondet_size(), m = nondet_size();
    __CPROVER_assume(count <= 3 && m <= 2);
    for (size_t i = 0; i < 2; i++) {
        key[i] = nondet_char();
        __CPROVER_assume(key[i] != 0 || i >= m);
    }
    key[m] = 0;
    for (size_t i = 0; i < count; i++) {
        size_t len = nondet_size();
        __CPROVER_assume(len <= 2);
        names[i][0] = nondet_char();
        names[i][1] = nondet_char();
        members[i] = (xlm_json_member){names[i], len, &values[i]};
        for (size_t j = 0; j < i; j++)
            __CPROVER_assume(members[j].key_length != len ||
                             (len >= 1 && names[j][0] != names[i][0]) ||
                             (len == 2 && names[j][1] != names[i][1]));
    }
    int k = nondet_int();
    __CPROVER_assume(k >= XLM_JSON_NULL && k <= XLM_JSON_OBJECT);
    leaf.kind = (xlm_json_kind)k;
    leaf.u.object.members = members;
    leaf.u.object.count = count;
    const xlm_json *want = NULL;
    for (size_t i = 0; i < count; i++)
        if (members[i].key_length == m && (m < 1 || names[i][0] == key[0]) &&
            (m < 2 || names[i][1] == key[1]))
            want = &values[i];
    const xlm_json *v = nondet_bool() ? NULL : &leaf;
    __CPROVER_assert(xlm_json_get(v, key) == (v && k == XLM_JSON_OBJECT ? want : NULL),
                     "xlm_json_get is the member of that name");
}

/* ---- patterns and trees --------------------------------------------------- */

/* P_OPAQUE: a node standing for a subtree checked on its own; it matches
 * when its answer to question u is yes (see the stubs below). */
enum { P_STR, P_ANYSTR, P_TRUE, P_FALSE, P_U64, P_ARR, P_OBJ, P_ALT, P_OPAQUE };

typedef struct pat pat;

typedef struct {
    const char *key;
    const pat *value;
    bool optional;
} pat_member;

struct pat {
    int type;
    const char *s;             /* P_STR */
    uint64_t u;                /* P_U64 */
    size_t n;                  /* items, members or alternatives */
    const pat *const *items;   /* P_ARR, P_ALT */
    const pat_member *members; /* P_OBJ */
};

/* Every node is a shadow node: the xlm_json the library reads, and a plain
 * copy of it (kind, value, children, member names) that the specification
 * reads. The copy has no union, which CBMC 6.11's simplifier mishandles in
 * the recursive matcher (see vocab_load). Every object is allocated with its
 * type, in a fixed order whatever the choices, so pointers stay concrete;
 * all is freed at the end. */
typedef struct snode snode;

#define QUESTIONS 6

struct snode {
    xlm_json j; /* first: the library's view */
    int kind;
    size_t si;    /* the string: layout_strings[si] */
    size_t ni;    /* the number: layout_numbers[ni] */
    snode **kids; /* array items */
    size_t count; /* array length */
    /* Object members, in fixed slots: slot k holds member name[k] (an
     * index into layout_strings) with value child[k] when present[k]; the
     * extra member, when has_extra, is named layout_strings[extra_name].
     * The library's member array is these, compacted; only the stubs below
     * read members, and they read the slots. */
    size_t slots;
    const size_t *name;
    snode *const *child;
    const bool *present;
    bool has_extra;
    size_t extra_name;
    snode *extra;
    bool answer[QUESTIONS]; /* a stubbed check's answer, by question */
};

#ifndef SHAPE_OBJECTS
#define SHAPE_OBJECTS 512
#endif
static void *shape_owned[SHAPE_OBJECTS];
static size_t n_owned;

static void *shape_own(void *p) {
    __CPROVER_assume(p != NULL);
    __CPROVER_assert(n_owned < SHAPE_OBJECTS, "shape storage");
    shape_owned[n_owned++] = p;
    return p;
}

#define SHAPE_NEW(type, n) ((type *)shape_own(malloc((n) * sizeof(type))))

static void shape_free(void) {
    for (size_t i = 0; i < n_owned; i++)
        free(shape_owned[i]);
    n_owned = 0;
}

/* A leaf: any kind, any table string, any table number, empty containers. */
static snode *shape_leaf(void) {
    int kind = nondet_int();
    __CPROVER_assume(kind >= XLM_JSON_NULL && kind <= XLM_JSON_OBJECT);
    snode *v = SHAPE_NEW(snode, 1);
    v->kind = kind;
    v->j.kind = (xlm_json_kind)kind;
    v->kids = NULL;
    v->count = 0;
    v->slots = 0;
    v->has_extra = false;
    v->extra = NULL;
    size_t i = nondet_size(), d = nondet_size();
    __CPROVER_assume(i < N_STRINGS && d < N_NUMBERS);
    v->si = i;
    v->ni = d;
    for (size_t q = 0; q < QUESTIONS; q++)
        v->answer[q] = nondet_bool();
    if (kind == XLM_JSON_STRING) {
        v->j.u.string.data = layout_strings[i].s;
        v->j.u.string.length = layout_strings[i].n;
    } else if (kind == XLM_JSON_NUMBER) {
        v->j.u.number = layout_numbers[d];
    } else if (kind == XLM_JSON_ARRAY) {
        v->j.u.array.items = NULL;
        v->j.u.array.count = 0;
    } else if (kind == XLM_JSON_OBJECT) {
        v->j.u.object.members = NULL;
        v->j.u.object.count = 0;
    }
    return v;
}

/* The forms expected at one position: P_ALT flattened. */
#define FORMS 6

typedef struct {
    const pat *p[FORMS];
    size_t n;
} forms;

static void forms_add(forms *f, const pat *p) {
    if (p->type == P_ALT) {
        for (size_t i = 0; i < p->n; i++)
            forms_add(f, p->items[i]);
        return;
    }
    __CPROVER_assert(f->n < FORMS, "forms storage");
    f->p[f->n++] = p;
}

#define MAX_KEYS 8

/* Every allocation is unconditional, so the tree's storage is the same
 * whatever the choices. One extra leaf serves as the array's extra item or
 * the object's extra member. */
static snode *shape_build(const forms *f) {
    /* An opaque node is a leaf: a stub answers for it, not its children. */
    bool opaque = f->n > 0;
    for (size_t a = 0; a < f->n; a++)
        opaque &= f->p[a]->type == P_OPAQUE;
    if (opaque)
        return shape_leaf();
    snode *v = shape_leaf(), *extra = shape_leaf();
    /* Array: items from every array form, by position, and the leaf. */
    size_t m = 0;
    for (size_t a = 0; a < f->n; a++)
        if (f->p[a]->type == P_ARR && f->p[a]->n > m)
            m = f->p[a]->n;
    snode **items = SHAPE_NEW(snode *, m + 1);
    xlm_json **jitems = SHAPE_NEW(xlm_json *, m + 1);
    for (size_t i = 0; i < m; i++) {
        forms g = {{NULL}, 0};
        for (size_t a = 0; a < f->n; a++)
            if (f->p[a]->type == P_ARR && f->p[a]->n > i)
                forms_add(&g, f->p[a]->items[i]);
        items[i] = shape_build(&g);
    }
    items[m] = extra;
    for (size_t i = 0; i <= m; i++)
        jitems[i] = &items[i]->j;
    size_t count = nondet_size();
    __CPROVER_assume(count <= m + 1);
    /* Object: any subset of every object form's members, then possibly the
     * leaf, named by any table string not already used. */
    const char *names[MAX_KEYS];
    size_t nk = 0;
    for (size_t a = 0; a < f->n; a++) {
        if (f->p[a]->type != P_OBJ)
            continue;
        for (size_t k = 0; k < f->p[a]->n; k++) {
            const char *key = f->p[a]->members[k].key;
            size_t j = 0;
            while (j < nk && strcmp(names[j], key))
                j++;
            if (j == nk) {
                __CPROVER_assert(nk < MAX_KEYS, "key storage");
                names[nk++] = key;
            }
        }
    }
    snode **child = SHAPE_NEW(snode *, nk + 1);
    size_t *name = SHAPE_NEW(size_t, nk + 1);
    bool *present = SHAPE_NEW(bool, nk + 1);
    xlm_json_member *members = SHAPE_NEW(xlm_json_member, nk + 1);
    size_t used = 0;
    for (size_t j = 0; j < nk; j++) {
        forms g = {{NULL}, 0};
        for (size_t a = 0; a < f->n; a++) {
            if (f->p[a]->type != P_OBJ)
                continue;
            for (size_t k = 0; k < f->p[a]->n; k++)
                if (!strcmp(f->p[a]->members[k].key, names[j]))
                    forms_add(&g, f->p[a]->members[k].value);
        }
        child[j] = shape_build(&g);
        name[j] = lit_index(names[j]);
        present[j] = nondet_bool();
        if (present[j])
            members[used++] = (xlm_json_member){names[j], strlen(names[j]), &child[j]->j};
    }
    size_t e = nondet_size();
    __CPROVER_assume(e < N_STRINGS);
    bool has_extra = nondet_bool();
    if (has_extra) {
        for (size_t j = 0; j < nk; j++)
            __CPROVER_assume(!present[j] || name[j] != e);
        members[used++] = (xlm_json_member){layout_strings[e].s, layout_strings[e].n, &extra->j};
    }
    if (v->kind == XLM_JSON_ARRAY) {
        v->kids = items;
        v->count = count;
        v->j.u.array.items = jitems;
        v->j.u.array.count = count;
    } else if (v->kind == XLM_JSON_OBJECT) {
        v->slots = nk;
        v->name = name;
        v->child = child;
        v->present = present;
        v->has_extra = has_extra;
        v->extra_name = e;
        v->extra = extra;
        v->j.u.object.members = members;
        v->j.u.object.count = used;
    }
    return v;
}

/* The tree for pattern p, or no node at all. */
static snode *shape_tree(const pat *p) {
    if (nondet_bool())
        return NULL;
    forms f = {{NULL}, 0};
    forms_add(&f, p);
    return shape_build(&f);
}

/* The specification, on the plain copy: v is one of the trees p describes. */
static bool shape_match(const pat *p, const snode *v) {
    if (p->type == P_ALT) {
        for (size_t i = 0; i < p->n; i++)
            if (shape_match(p->items[i], v))
                return true;
        return false;
    }
    if (!v)
        return false;
    switch (p->type) {
    case P_STR:
        return v->kind == XLM_JSON_STRING && v->si == lit_index(p->s);
    case P_ANYSTR:
        return v->kind == XLM_JSON_STRING;
    case P_TRUE:
        return v->kind == XLM_JSON_TRUE;
    case P_FALSE:
        return v->kind == XLM_JSON_FALSE;
    case P_U64:
        return v->kind == XLM_JSON_NUMBER && layout_numbers[v->ni] == (double)p->u;
    case P_OPAQUE:
        return v->answer[p->u];
    case P_ARR:
        if (v->kind != XLM_JSON_ARRAY || v->count != p->n)
            return false;
        for (size_t i = 0; i < p->n; i++)
            if (!shape_match(p->items[i], v->kids[i]))
                return false;
        return true;
    default: { /* P_OBJ */
        if (v->kind != XLM_JSON_OBJECT)
            return false;
        size_t required = 0;
        for (size_t i = 0; i <= v->slots; i++) {
            bool here = i < v->slots ? v->present[i] : v->has_extra;
            if (!here)
                continue;
            size_t nm = i < v->slots ? v->name[i] : v->extra_name;
            const snode *val = i < v->slots ? v->child[i] : v->extra;
            size_t k = 0;
            while (k < p->n && nm != lit_index(p->members[k].key))
                k++;
            if (k == p->n || !shape_match(p->members[k].value, val))
                return false;
            required += !p->members[k].optional;
        }
        size_t want = 0;
        for (size_t k = 0; k < p->n; k++)
            want += !p->members[k].optional;
        return required == want;
    }
    }
}

/* The member of that name in the plain copy, or NULL. */
static const snode *shape_get(const snode *v, const char *key) {
    if (!v || v->kind != XLM_JSON_OBJECT)
        return NULL;
    size_t k = lit_index(key);
    for (size_t i = 0; i < v->slots; i++)
        if (v->present[i] && v->name[i] == k)
            return v->child[i];
    return v->has_extra && v->extra_name == k ? v->extra : NULL;
}

static const xlm_json *shape_json(const snode *v) {
    return v ? &v->j : NULL;
}

#define STR(x) {P_STR, x, 0, 0, NULL, NULL}
#define U64(x) {P_U64, NULL, x, 0, NULL, NULL}
#define ARR(a) {P_ARR, NULL, 0, sizeof(a) / sizeof *(a), a, NULL}
#define ALT(a) {P_ALT, NULL, 0, sizeof(a) / sizeof *(a), a, NULL}
#define OBJ(m) {P_OBJ, NULL, 0, sizeof(m) / sizeof *(m), NULL, m}
#define OPAQUE(q) {P_OPAQUE, NULL, q, 0, NULL, NULL}
static const pat p_true = {P_TRUE, NULL, 0, 0, NULL, NULL};
static const pat p_false = {P_FALSE, NULL, 0, 0, NULL, NULL};
static const pat p_anystr = {P_ANYSTR, NULL, 0, 0, NULL, NULL};
static const pat p_meta = STR("\xE2\x96\x81");

/* ---- the helpers, stubbed to their checked specifications ----------------- */

/* On the trees above, the helpers the layout functions call are replaced by
 * their specifications, computed on table indices: xlm_json_is_string is
 * equality with the literal (check_leaf_string), xlm_json_get the member of
 * that name (check_leaf_get), keys_exactly its specification (check_keys),
 * xlm_json_u64 true with the value exactly for a whole number
 * (check_leaf_u64). Every literal they are given must be in the table. */
bool contract_is_string(const xlm_json *v, const char *literal);

bool contract_is_string(const xlm_json *v, const char *literal) {
    size_t k = lit_index(literal);
    return v && v->kind == XLM_JSON_STRING && ((const snode *)v)->si == k;
}

const xlm_json *contract_get(const xlm_json *obj, const char *key);

const xlm_json *contract_get(const xlm_json *obj, const char *key) {
    size_t k = lit_index(key);
    if (!obj || obj->kind != XLM_JSON_OBJECT)
        return NULL;
    return shape_json(shape_get((const snode *)obj, layout_strings[k].s));
}

bool contract_layout_keys(const xlm_json *obj, const char *const *keys, size_t n_required,
                          size_t n_total);

bool contract_layout_keys(const xlm_json *obj, const char *const *keys, size_t n_required,
                          size_t n_total) {
    size_t k[MAX_KEYS];
    __CPROVER_assert(n_required <= n_total && n_total <= MAX_KEYS, "a key list");
    for (size_t j = 0; j < n_total; j++)
        k[j] = lit_index(keys[j]);
    if (!obj || obj->kind != XLM_JSON_OBJECT)
        return false;
    const snode *o = (const snode *)obj;
    bool ok = true;
    for (size_t i = 0; i <= o->slots; i++) {
        bool here = i < o->slots ? o->present[i] : o->has_extra;
        size_t nm = i < o->slots ? o->name[i] : o->extra_name;
        bool listed = false;
        for (size_t j = 0; j < n_total; j++)
            listed |= nm == k[j];
        ok &= !here || listed;
    }
    for (size_t j = 0; j < n_required; j++) {
        bool found = o->has_extra && o->extra_name == k[j];
        for (size_t i = 0; i < o->slots; i++)
            found |= o->present[i] && o->name[i] == k[j];
        ok &= found;
    }
    return ok;
}

static const uint64_t layout_whole[] = {0, 0, 1, 2, 3, MASK_ID}; /* layout_numbers, whole */

bool contract_layout_u64(const xlm_json *v, uint64_t *out);

bool contract_layout_u64(const xlm_json *v, uint64_t *out) {
    if (!v || v->kind != XLM_JSON_NUMBER || ((const snode *)v)->ni == 0)
        return false;
    *out = layout_whole[((const snode *)v)->ni];
    return true;
}

/* ---- Metaspace, as pre-tokenizer and decoder ------------------------------ */

static const pat p_metaspace_type = STR("Metaspace"), p_always = STR("always");
static const pat_member metaspace_members[] = {{"type", &p_metaspace_type, false},
                                               {"replacement", &p_meta, false},
                                               {"add_prefix_space", &p_true, true},
                                               {"prepend_scheme", &p_always, true},
                                               {"split", &p_true, true}};
static const pat p_metaspace = OBJ(metaspace_members);

void check_shape_metaspace(void) {
    const snode *v = shape_tree(&p_metaspace);
    __CPROVER_assert(check_metaspace(shape_json(v), nondet_bool()) == shape_match(&p_metaspace, v),
                     "check_metaspace accepts exactly the expected trees");
    shape_free();
}

/* ---- added_tokens: the five control tokens -------------------------------- */

#define ADDED(name, id, content, lstrip)                                                           \
    static const pat name##_id = U64(id), name##_content = STR(content);                           \
    static const pat_member name##_members[] = {                                                   \
        {"id", &name##_id, false},        {"content", &name##_content, false},                     \
        {"single_word", &p_false, false}, {"lstrip", lstrip, false},                               \
        {"rstrip", &p_false, false},      {"normalized", &p_false, false},                         \
        {"special", &p_true, false}};                                                              \
    static const pat name = OBJ(name##_members)
ADDED(p_added_s, 0, "<s>", &p_false);
ADDED(p_added_pad, 1, "<pad>", &p_false);
ADDED(p_added_end, 2, "</s>", &p_false);
ADDED(p_added_unk, 3, "<unk>", &p_false);
ADDED(p_added_mask, MASK_ID, "<mask>", &p_true);
static const pat *const added_items[] = {&p_added_s, &p_added_pad, &p_added_end, &p_added_unk,
                                         &p_added_mask};
static const pat p_added = ARR(added_items);

/* added_token(e, i) accepts exactly control token i: one check per i. */
#define ADDED_TOKEN_CHECK(i)                                                                       \
    void check_shape_added_token##i(void) {                                                        \
        const snode *e = shape_tree(added_items[i]);                                               \
        __CPROVER_assert(added_token(shape_json(e), i) == shape_match(added_items[i], e),          \
                         "added_token accepts exactly control token " #i);                         \
        shape_free();                                                                              \
    }
ADDED_TOKEN_CHECK(0)
ADDED_TOKEN_CHECK(1)
ADDED_TOKEN_CHECK(2)
ADDED_TOKEN_CHECK(3)
ADDED_TOKEN_CHECK(4)

/* added_token, stubbed: node e's answer to question i, as checked above. */
bool contract_added_token(const xlm_json *e, size_t i);

bool contract_added_token(const xlm_json *e, size_t i) {
    __CPROVER_assert(i < 5, "a control token");
    return e && ((const snode *)e)->answer[i];
}

static const pat p_token0 = OPAQUE(0), p_token1 = OPAQUE(1), p_token2 = OPAQUE(2),
                 p_token3 = OPAQUE(3), p_token4 = OPAQUE(4);
static const pat *const added_opaque[] = {&p_token0, &p_token1, &p_token2, &p_token3, &p_token4};
static const pat p_added_opaque = ARR(added_opaque);

/* check_added_tokens accepts exactly five entries, entry i control token i. */
void check_shape_added(void) {
    const snode *v = shape_tree(&p_added_opaque);
    __CPROVER_assert(check_added_tokens(shape_json(v)) == shape_match(&p_added_opaque, v),
                     "check_added_tokens accepts exactly the expected trees");
    shape_free();
}

/* ---- the normalizer: bge-m3's chain and the reranker's -------------------- */

static const pat p_regex = STR(" {2,}");
static const pat_member pattern_members[] = {{"Regex", &p_regex, false}};
static const pat p_pattern = OBJ(pattern_members);
static const pat p_replace_type = STR("Replace"), p_space = STR(" ");
static const pat_member replace_space_members[] = {
    {"type", &p_replace_type, false}, {"pattern", &p_pattern, false}, {"content", &p_space, false}};
static const pat_member replace_meta_members[] = {
    {"type", &p_replace_type, false}, {"pattern", &p_pattern, false}, {"content", &p_meta, false}};
static const pat p_replace_space = OBJ(replace_space_members);
static const pat p_replace_meta = OBJ(replace_meta_members);
static const pat p_precompiled_type = STR("Precompiled");
static const pat_member precompiled_members[] = {{"type", &p_precompiled_type, false},
                                                 {"precompiled_charsmap", &p_anystr, false}};
static const pat p_precompiled = OBJ(precompiled_members);
static const pat p_strip_type = STR("Strip");
static const pat_member strip_members[] = {{"type", &p_strip_type, false},
                                           {"strip_left", &p_false, false},
                                           {"strip_right", &p_true, false}};
static const pat p_strip = OBJ(strip_members);

/* is_replace(n, content) accepts exactly the Replace step with that
 * content: one check per content. */
static const struct {
    const char *content;
    const pat *p;
} replace_questions[] = {{" ", &p_replace_space}, {"\xE2\x96\x81", &p_replace_meta}};

#define REPLACE_CHECK(q)                                                                           \
    void check_shape_replace##q(void) {                                                            \
        const snode *n = shape_tree(replace_questions[q].p);                                       \
        __CPROVER_assert(is_replace(shape_json(n), replace_questions[q].content) ==                \
                             shape_match(replace_questions[q].p, n),                               \
                         "is_replace accepts exactly its step");                                   \
        shape_free();                                                                              \
    }
REPLACE_CHECK(0)
REPLACE_CHECK(1)

/* is_replace, stubbed: node n's answer to its content's question. */
bool contract_is_replace(const xlm_json *n, const char *content);

bool contract_is_replace(const xlm_json *n, const char *content) {
    size_t q = !strcmp(content, replace_questions[0].content)   ? 0
               : !strcmp(content, replace_questions[1].content) ? 1
                                                                : 2;
    __CPROVER_assert(q < 2, "a known Replace step");
    return n && ((const snode *)n)->answer[q];
}

static const pat o_replace_space = OPAQUE(0), o_replace_meta = OPAQUE(1);
static const pat *const m3_chain[] = {&p_precompiled, &o_replace_space};
static const pat *const reranker_chain[] = {&p_precompiled, &p_strip, &o_replace_meta};
static const pat p_m3_chain = ARR(m3_chain), p_reranker_chain = ARR(reranker_chain);
static const pat *const chains[] = {&p_m3_chain, &p_reranker_chain};
static const pat p_chains = ALT(chains);
static const pat p_sequence_type = STR("Sequence");
static const pat_member normalizer_members[] = {{"type", &p_sequence_type, false},
                                                {"normalizers", &p_chains, false}};
static const pat p_normalizer = OBJ(normalizer_members);

/* Accepted exactly on the two chains; then the charsmap is the
 * Precompiled step's string and strip_right says which chain it is. */
void check_shape_normalizer(void) {
    const snode *v = shape_tree(&p_normalizer);
    const xlm_json *charsmap = NULL;
    bool strip_right = nondet_bool();
    xlm_status s = check_normalizer(shape_json(v), &charsmap, &strip_right);
    __CPROVER_assert((s == XLM_OK) == shape_match(&p_normalizer, v),
                     "check_normalizer accepts exactly the expected trees");
    __CPROVER_assert(s == XLM_OK || s == XLM_ERROR_MODEL, "a model error otherwise");
    if (s == XLM_OK) {
        const snode *chain = shape_get(v, "normalizers");
        __CPROVER_assert(charsmap == shape_json(shape_get(chain->kids[0], "precompiled_charsmap")),
                         "the charsmap is the Precompiled step's");
        __CPROVER_assert(strip_right == (chain->count == 3), "strip_right is the reranker's");
    }
    shape_free();
}

/* ---- the post-processor: the single and pair templates -------------------- */

static const pat p_zero = U64(0);
#define ITEM(name, kind, id)                                                                       \
    static const pat name##_id = STR(id);                                                          \
    static const pat_member name##_inner_members[] = {{"id", &name##_id, false},                   \
                                                      {"type_id", &p_zero, false}};                \
    static const pat name##_inner = OBJ(name##_inner_members);                                     \
    static const pat_member name##_members[] = {{kind, &name##_inner, false}};                     \
    static const pat name = OBJ(name##_members)
ITEM(p_item_s, "SpecialToken", "<s>");
ITEM(p_item_end, "SpecialToken", "</s>");
ITEM(p_item_a, "Sequence", "A");
ITEM(p_item_b, "Sequence", "B");
#define SPECIAL(name, token, id)                                                                   \
    static const pat name##_id = STR(token), name##_n = U64(id);                                   \
    static const pat *const name##_ids[] = {&name##_n}, *const name##_tokens[] = {&name##_id};     \
    static const pat name##_ids_arr = ARR(name##_ids), name##_tokens_arr = ARR(name##_tokens);     \
    static const pat_member name##_members[] = {{"id", &name##_id, false},                         \
                                                {"ids", &name##_ids_arr, false},                   \
                                                {"tokens", &name##_tokens_arr, false}};            \
    static const pat name = OBJ(name##_members)
SPECIAL(p_special_s, "<s>", 0);
SPECIAL(p_special_end, "</s>", 2);
/* special_tokens with only the member a question reads (template_special
 * reads st only through xlm_json_get(st, name)). */
static const pat_member special_s_only[] = {{"<s>", &p_special_s, false}};
static const pat_member special_end_only[] = {{"</s>", &p_special_end, false}};
static const pat p_special_s_only = OBJ(special_s_only), p_special_end_only = OBJ(special_end_only);
static const pat p_template_type = STR("TemplateProcessing");

/* The questions the stubs below ask an opaque node. */
static const struct {
    const char *kind, *id;
    const pat *p;
} item_questions[] = {{"SpecialToken", "<s>", &p_item_s},
                      {"SpecialToken", "</s>", &p_item_end},
                      {"Sequence", "A", &p_item_a},
                      {"Sequence", "B", &p_item_b}};

static const struct {
    const char *name;
    uint64_t id;
    const pat *p, *st;
} special_questions[] = {{"<s>", 0, &p_special_s, &p_special_s_only},
                         {"</s>", 2, &p_special_end, &p_special_end_only}};

static size_t item_question(const char *kind, const char *id) {
    for (size_t q = 0; q < 4; q++)
        if (!strcmp(kind, item_questions[q].kind) && !strcmp(id, item_questions[q].id))
            return q;
    __CPROVER_assert(0, "a known template item");
    return 0;
}

static size_t special_question(const char *name, uint64_t id) {
    for (size_t q = 0; q < 2; q++)
        if (!strcmp(name, special_questions[q].name) && id == special_questions[q].id)
            return q;
    __CPROVER_assert(0, "a known special token");
    return 0;
}

/* template_item(e, kind, id) accepts exactly the item {kind: {id, 0}}, and
 * template_special(st, name, id) exactly when st's member name is the
 * special token {name, [id], [name]}: one check per question. */
#define ITEM_CHECK(q)                                                                              \
    void check_shape_template_item##q(void) {                                                      \
        const snode *e = shape_tree(item_questions[q].p);                                          \
        __CPROVER_assert(                                                                          \
            template_item(shape_json(e), item_questions[q].kind, item_questions[q].id) ==          \
                shape_match(item_questions[q].p, e),                                               \
            "template_item accepts exactly its item");                                             \
        shape_free();                                                                              \
    }
ITEM_CHECK(0)
ITEM_CHECK(1)
ITEM_CHECK(2)
ITEM_CHECK(3)

#define SPECIAL_CHECK(q)                                                                           \
    void check_shape_template_special##q(void) {                                                   \
        const snode *st = shape_tree(special_questions[q].st);                                     \
        __CPROVER_assert(                                                                          \
            template_special(shape_json(st), special_questions[q].name,                            \
                             special_questions[q].id) ==                                           \
                shape_match(special_questions[q].p, shape_get(st, special_questions[q].name)),     \
            "template_special accepts exactly its member");                                        \
        shape_free();                                                                              \
    }
SPECIAL_CHECK(0)
SPECIAL_CHECK(1)

/* The two, stubbed: the answer of node e (or of st's member name) to its
 * question, as checked above. */
bool contract_template_item(const xlm_json *e, const char *kind, const char *id);

bool contract_template_item(const xlm_json *e, const char *kind, const char *id) {
    size_t q = item_question(kind, id);
    return e && ((const snode *)e)->answer[q];
}

bool contract_template_special(const xlm_json *st, const char *name, uint64_t id);

bool contract_template_special(const xlm_json *st, const char *name, uint64_t id) {
    size_t q = special_question(name, id);
    const snode *m = shape_get((const snode *)st, name);
    return m && m->answer[q];
}

static const pat o_item_s = OPAQUE(0), o_item_end = OPAQUE(1), o_item_a = OPAQUE(2),
                 o_item_b = OPAQUE(3), o_special_s = OPAQUE(0), o_special_end = OPAQUE(1);
static const pat *const o_single[] = {&o_item_s, &o_item_a, &o_item_end};
static const pat *const o_pair[] = {&o_item_s,   &o_item_a, &o_item_end,
                                    &o_item_end, &o_item_b, &o_item_end};
static const pat o_single_arr = ARR(o_single), o_pair_arr = ARR(o_pair);
static const pat_member o_special_members[] = {{"<s>", &o_special_s, false},
                                               {"</s>", &o_special_end, false}};
static const pat o_special = OBJ(o_special_members);
static const pat_member post_members[] = {{"type", &p_template_type, false},
                                          {"single", &o_single_arr, false},
                                          {"pair", &o_pair_arr, false},
                                          {"special_tokens", &o_special, false}};
static const pat p_post = OBJ(post_members);

/* check_post_processor accepts exactly the TemplateProcessing object whose
 * items and special tokens are the expected ones. */
void check_shape_post(void) {
    const snode *v = shape_tree(&p_post);
    __CPROVER_assert(check_post_processor(shape_json(v)) == shape_match(&p_post, v),
                     "check_post_processor accepts exactly the expected trees");
    shape_free();
}
