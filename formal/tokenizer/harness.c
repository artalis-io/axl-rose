/*
 * CBMC harnesses for the tokenizer.json loader (tokenizer.c), on the model of
 * formal/safetensors: each function is checked on its own, with the
 * functions it calls replaced by stubs that do anything their own checks
 * allow.
 *
 *   check_base64     b64_decode on every string of at most AXL_CBMC_LEN
 *                    bytes: it accepts exactly the canonical padded
 *                    encodings, and decodes them to the bytes they encode;
 *   check_validate   charsmap_validate on every double array of at most
 *                    AXL_CBMC_UNITS units and string block of at most 3
 *                    bytes, over an alphabet narrowed to
 *                    AXL_CHARSMAP_LABELS labels: once it accepts, every
 *                    lookup (spm_precompiled's common_prefix_search, written
 *                    here without bounds checks) stays inside both arrays
 *                    and ends on a character boundary, and
 *                    charsmap_transform gives the same answer;
 *   check_load       charsmap_load on any decoded block of at most
 *                    AXL_CBMC_LEN bytes, with b64_decode and
 *                    charsmap_validate stubbed: the double array is the
 *                    block's little-endian words, the strings are the rest,
 *                    and a failure leaves the tokenizer unset;
 *   check_trie       trie_build and trie_find on every set of at most
 *                    AXL_CBMC_KEYS pieces of at most two bytes: every piece
 *                    is found with the id of its last duplicate, nothing
 *                    else is found, children are sorted by label;
 *   check_vocab      vocab_load on vocabularies of at most five entries of
 *                    any shape: the scores are copied, min_score is the
 *                    lowest, the controls sit at their ids and every other
 *                    piece is a key;
 *   check_keys       keys_exactly against its specification;
 *   check_build      axl_tokenizer_build with every helper stubbed: a
 *                    failure gives no tokenizer, success a complete one, and
 *                    the key array is freed on every path.
 *
 *   check_shape_metaspace
 *                    check_metaspace on every perturbation of the Metaspace
 *                    object: it accepts exactly the expected trees.
 *
 * The other shape checks (check_added_tokens, check_normalizer,
 * check_post_processor) are stubbed in check_build and not checked here:
 * their trees exceed the memory budget, even one part open at a time.
 * test_tokenizer's layout sweep tries every single deviation from the real
 * tokenizer.json files instead.
 *
 * Copyright 2026 Artalis. Licensed under the Apache License, Version 2.0.
 */
#include <math.h>
/* glibc's isfinite is __builtin_isfinite, which CBMC 6.11 does not model;
 * tokenizer.c's include of math.h is guarded, so this definition stays. */
#undef isfinite
#define isfinite(x) __CPROVER_isfinited(x)
#ifndef AXL_CHARSMAP_LABELS
#define AXL_CHARSMAP_LABELS 4
#endif
#include "tokenizer.c"

#ifndef AXL_CBMC_LEN
#define AXL_CBMC_LEN 8
#endif
#ifndef AXL_CBMC_UNITS
#define AXL_CBMC_UNITS 4
#endif
#ifndef AXL_CBMC_KEYS
#define AXL_CBMC_KEYS 2
#endif

size_t nondet_size(void);
uint32_t nondet_u32(void);
uint64_t nondet_u64(void);
int nondet_int(void);
unsigned char nondet_uchar(void);
char nondet_char(void);
double nondet_double(void);
_Bool nondet_bool(void);

/* ---- foundation.c's axl_fail (compiled under another name) --------------- */

axl_status axl_fail(axl_status status, const char *fmt, ...) {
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

static const axl_alloc heap = {NULL, heap_allocate, heap_reallocate, heap_release};
static axl_arena arena = {&heap, NULL, 0, 0};

/* axl_arena_alloc: a block of exactly the size asked for, or NULL. The
 * arena's blocks live until the harness releases them. */
#define ARENA_BLOCKS 8
static void *arena_blocks[ARENA_BLOCKS];
static size_t arena_count;

void *contract_arena(axl_arena *a, size_t size, size_t align);

void *contract_arena(axl_arena *a, size_t size, size_t align) {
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
    __CPROVER_assume(n <= AXL_CBMC_LEN);
    char *s = malloc(n ? n : 1);
    for (size_t i = 0; i < n; i++)
        s[i] = nondet_char();
    uint8_t *out = NULL;
    size_t out_n = nondet_size();
    if (b64_decode(&arena, s, n, &out, &out_n) == AXL_OK) {
        __CPROVER_assert(out_n >= 1 && (out_n + 2) / 3 * 4 == n, "the length round-trips");
        char again[AXL_CBMC_LEN];
        b64_encode(out, out_n, again);
        for (size_t i = 0; i < n; i++)
            __CPROVER_assert(again[i] == s[i], "the text is the canonical encoding of the bytes");
    }
    arena_release();
    free(s);

    /* Completeness: every non-empty byte string's encoding is accepted. */
    size_t m = nondet_size();
    __CPROVER_assume(m >= 1 && m <= AXL_CBMC_LEN / 4 * 3);
    uint8_t bytes[AXL_CBMC_LEN];
    for (size_t i = 0; i < m; i++)
        bytes[i] = nondet_uchar();
    char text[AXL_CBMC_LEN];
    b64_encode(bytes, m, text);
    out = NULL;
    axl_status st = b64_decode(&arena, text, (m + 2) / 3 * 4, &out, &out_n);
    __CPROVER_assert(st == AXL_OK || st == AXL_ERROR_OUT_OF_MEMORY, "an encoding is accepted");
    if (st == AXL_OK) {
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
            return (int64_t)v;
        }
    }
    return -1;
}

void check_validate(void) {
    size_t n = AXL_CBMC_UNITS, norm_n = nondet_size();
    __CPROVER_assume(norm_n <= 3);
    uint32_t *a = malloc(n * sizeof *a);
    for (size_t i = 0; i < n; i++)
        a[i] = nondet_u32();
    uint8_t *norm = malloc(norm_n ? norm_n : 1);
    for (size_t i = 0; i < norm_n; i++)
        norm[i] = nondet_uchar();
    if (charsmap_validate(&arena, a, n, norm, norm_n) == AXL_OK) {
        /* A key of n labels reaches every state a longer one can. */
        uint8_t key[AXL_CBMC_UNITS];
        size_t k = nondet_size();
        __CPROVER_assume(k <= n);
        for (size_t i = 0; i < k; i++) {
            key[i] = nondet_uchar();
            __CPROVER_assume(key[i] < AXL_CHARSMAP_LABELS);
        }
        int64_t want = lookup(a, n, norm, norm_n, key, k);
        axl_tokenizer t;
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
axl_status contract_b64(axl_arena *a, const char *s, size_t n, uint8_t **out, size_t *out_n);

axl_status contract_b64(axl_arena *a, const char *s, size_t n, uint8_t **out, size_t *out_n) {
    (void)a, (void)s, (void)n;
    if (nondet_bool())
        return AXL_ERROR_MODEL;
    size_t m = nondet_size();
    __CPROVER_assume(m >= 1 && m <= AXL_CBMC_LEN);
    decoded = malloc(m);
    for (size_t i = 0; i < m; i++)
        decoded[i] = nondet_uchar();
    decoded_n = m;
    *out = decoded;
    *out_n = m;
    return AXL_OK;
}

/* charsmap_validate (check_validate): reads only the arrays it is given. */
axl_status contract_validate(axl_arena *ar, const uint32_t *a, size_t n, const uint8_t *norm,
                             size_t norm_n);

axl_status contract_validate(axl_arena *ar, const uint32_t *a, size_t n, const uint8_t *norm,
                             size_t norm_n) {
    (void)ar;
    __CPROVER_assert(n >= 1 && __CPROVER_r_ok(a, n * sizeof *a), "the double array exists");
    __CPROVER_assert(__CPROVER_r_ok(norm, norm_n), "the strings exist");
    return nondet_bool() ? AXL_OK : AXL_ERROR_MODEL;
}

/* charsmap_load's one arena allocation, the double array: exactly the
 * units asked for, as a typed array. */
void *contract_words(axl_arena *a, size_t size, size_t align);

void *contract_words(axl_arena *a, size_t size, size_t align) {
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
    axl_json b64 = {.kind = AXL_JSON_STRING};
    b64.u.string.data = "AAAA";
    b64.u.string.length = 4;
    axl_tokenizer t;
    memset(&t, 0, sizeof t);
    decoded = NULL;
    if (charsmap_load(&arena, &b64, &t) == AXL_OK) {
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

/* An array of k elements, 1 <= k <= 1 + 2 * AXL_CBMC_KEYS: as many as a trie
 * of AXL_CBMC_KEYS pieces of two bytes has nodes. */
#define TRIE_MAX (1 + 2 * AXL_CBMC_KEYS)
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

void *contract_heap(const axl_alloc *a, size_t size);

void *contract_heap(const axl_alloc *a, size_t size) {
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

void *contract_trie_arena(axl_arena *ar, size_t size, size_t align);

void *contract_trie_arena(axl_arena *ar, size_t size, size_t align) {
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
    static uint8_t text[2 * AXL_CBMC_KEYS];
    for (size_t i = 0; i < sizeof text; i++)
        text[i] = nondet_uchar();
    size_t nk = nondet_size();
    __CPROVER_assume(nk <= AXL_CBMC_KEYS);
    piece_key given[AXL_CBMC_KEYS];
    for (size_t i = 0; i < nk; i++) {
        uint32_t n = nondet_u32();
        __CPROVER_assume(n <= 2);
        given[i] = (piece_key){text + 2 * i, n, (uint32_t)(4 + i)};
    }
    piece_key *keys = nk ? TYPED(piece_key, nk) : NULL;
    for (size_t i = 0; i < nk; i++)
        keys[i] = given[i];
    axl_tokenizer t;
    memset(&t, 0, sizeof t);
    if (trie_build(&arena, keys, nk, &t) == AXL_OK) {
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

static axl_json vocab_node, entries[5], pieces[5], scores[5];
static axl_json *entry_items[5], *pair_items[10];

void check_vocab(void) {
    static const char *const texts[] = {"<s>", "<pad>", "</s>", "<unk>", "a", ""};
    size_t nv = nondet_size();
    __CPROVER_assume(nv >= 1 && nv <= 5);
    for (size_t i = 0; i < nv; i++) {
        int k = nondet_int();
        __CPROVER_assume(k >= 0 && k <= 6);
        pieces[i].kind = nondet_bool() ? AXL_JSON_STRING : AXL_JSON_NUMBER;
        if (k < 6) {
            pieces[i].u.string.data = texts[k];
            pieces[i].u.string.length = strlen(texts[k]);
        } else { /* longer than a piece can be */
            pieces[i].u.string.data = "<pad>";
            pieces[i].u.string.length = nondet_size();
            __CPROVER_assume(pieces[i].u.string.length > MAX_PIECE_BYTES);
        }
        scores[i].kind = nondet_bool() ? AXL_JSON_NUMBER : AXL_JSON_STRING;
        scores[i].u.number = nondet_double();
        __CPROVER_assume(isfinite(scores[i].u.number)); /* json.c's numbers are finite */
        entries[i] = (axl_json){.kind = nondet_bool() ? AXL_JSON_ARRAY : AXL_JSON_OBJECT,
                                .u.array = {pair_items + 2 * i, nondet_size()}};
    }
    for (size_t i = 0; i < 5; i++) { /* every slot, whatever nv is */
        entry_items[i] = &entries[i];
        pair_items[2 * i] = &pieces[i];
        pair_items[2 * i + 1] = &scores[i];
    }
    vocab_node = (axl_json){.kind = AXL_JSON_ARRAY, .u.array = {entry_items, nv}};
    double *score = TYPED(double, nv);
    piece_key *keys = TYPED(piece_key, nv);
    size_t nk = nondet_size();
    double lowest = nondet_double();
    if (vocab_load(&vocab_node, score, keys, &nk, &lowest) == AXL_OK) {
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

/* ---- check_keys ---------------------------------------------------------- */

/* keys_exactly against its specification: on any object of up to three
 * members named from three listed keys or another name, it is true exactly
 * when every member is listed and every required key is present (members
 * are distinct, as the JSON parser makes them). */
void check_keys(void) {
    static const char *const listed[] = {"ab", "a", "b"};
    static const char text[] = "ab\0a\0b\0ba"; /* every name, in one object */
    static const size_t at[] = {0, 3, 5, 7}, len[] = {2, 1, 1, 2};
    static axl_json obj;
    static axl_json_member members[3];
    size_t count = nondet_size(), n_total = nondet_size(), n_required = nondet_size();
    __CPROVER_assume(count <= 3 && n_total <= 3 && n_required <= n_total);
    size_t which[3];
    for (size_t i = 0; i < count; i++) {
        which[i] = nondet_size();
        __CPROVER_assume(which[i] < 4);
        for (size_t j = 0; j < i; j++)
            __CPROVER_assume(which[j] != which[i]);
        members[i] = (axl_json_member){text + at[which[i]], len[which[i]], &obj};
    }
    obj.kind = nondet_bool() ? AXL_JSON_OBJECT : AXL_JSON_ARRAY;
    obj.u.object.count = count;
    obj.u.object.members = members;
    bool want = obj.kind == AXL_JSON_OBJECT;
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
bool contract_added(const axl_json *v);

bool contract_added(const axl_json *v) {
    (void)v;
    return nondet_bool();
}

bool contract_metaspace(const axl_json *v, bool decoder);

bool contract_metaspace(const axl_json *v, bool decoder) {
    (void)v, (void)decoder;
    return nondet_bool();
}

bool contract_post(const axl_json *v);

bool contract_post(const axl_json *v) {
    (void)v;
    return nondet_bool();
}

/* check_normalizer: an error, or the precompiled_charsmap node, which it
 * has checked is a string. */
static axl_json charsmap_node = {.kind = AXL_JSON_STRING};

axl_status contract_normalizer(const axl_json *v, const axl_json **charsmap, bool *strip_right);

axl_status contract_normalizer(const axl_json *v, const axl_json **charsmap, bool *strip_right) {
    (void)v;
    if (nondet_bool())
        return AXL_ERROR_MODEL;
    *charsmap = &charsmap_node;
    *strip_right = nondet_bool();
    return AXL_OK;
}

/* charsmap_load (check_load): an error, or the charsmap set. */
static uint32_t built_da[1];
static uint8_t built_norm[1];

axl_status contract_charsmap(axl_arena *ar, const axl_json *b64, axl_tokenizer *t);

axl_status contract_charsmap(axl_arena *ar, const axl_json *b64, axl_tokenizer *t) {
    (void)ar;
    __CPROVER_assert(b64 && b64->kind == AXL_JSON_STRING, "the charsmap is a string");
    if (nondet_bool())
        return AXL_ERROR_MODEL;
    t->da = built_da, t->da_n = 1, t->norm = built_norm, t->norm_n = 0;
    return AXL_OK;
}

/* vocab_load (check_vocab): writes only the score and key arrays it is
 * given; an error, or at most one key per entry and a finite min_score. */
static double built_min;

axl_status contract_vocab(const axl_json *vocab, double *score, piece_key *keys, size_t *nk,
                          double *min_score);

axl_status contract_vocab(const axl_json *vocab, double *score, piece_key *keys, size_t *nk,
                          double *min_score) {
    size_t nv = vocab->u.array.count;
    __CPROVER_assert(__CPROVER_w_ok(score, nv * sizeof *score), "the scores have room");
    __CPROVER_assert(__CPROVER_w_ok(keys, nv * sizeof *keys), "the keys have room");
    if (nondet_bool())
        return AXL_ERROR_MODEL;
    size_t n = nondet_size();
    __CPROVER_assume(n <= nv);
    built_min = nondet_double();
    __CPROVER_assume(isfinite(built_min));
    *nk = n;
    *min_score = built_min;
    return AXL_OK;
}

/* trie_build (check_trie): reads the keys it is given; an error, or done. */
axl_status contract_trie(axl_arena *ar, piece_key *keys, size_t nk, axl_tokenizer *t);

axl_status contract_trie(axl_arena *ar, piece_key *keys, size_t nk, axl_tokenizer *t) {
    (void)ar, (void)t;
    __CPROVER_assert(__CPROVER_r_ok(keys, nk * sizeof *keys), "the keys exist");
    return nondet_bool() ? AXL_OK : AXL_ERROR_MODEL;
}

/* keys_exactly (check_keys): any answer. check_build's objects hold every
 * required key, which is what a true answer guarantees. */
bool contract_keys(const axl_json *obj, const char *const *keys, size_t n_required, size_t n_total);

bool contract_keys(const axl_json *obj, const char *const *keys, size_t n_required,
                   size_t n_total) {
    (void)obj, (void)keys, (void)n_required, (void)n_total;
    return nondet_bool();
}

/* axl_json_u64 for check_build: false for anything but a number, else any
 * value or false. */
bool contract_u64(const axl_json *v, uint64_t *out);

bool contract_u64(const axl_json *v, uint64_t *out) {
    if (!v || v->kind != AXL_JSON_NUMBER || nondet_bool())
        return false;
    *out = nondet_u64();
    return true;
}

#define BUILD_NODES 6 /* a success needs five: "1.0", null, "Unigram", a number, a vocabulary */
static axl_json build_nodes[BUILD_NODES];

static axl_json *any_build_node(void) {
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
    static axl_json root, model;
    static axl_json_member root_members[9], model_members[4];
    for (size_t n = 0; n < BUILD_NODES; n++) {
        int k = nondet_int();
        __CPROVER_assume(k >= AXL_JSON_NULL && k <= AXL_JSON_OBJECT && k != AXL_JSON_OBJECT);
        build_nodes[n].kind = (axl_json_kind)k;
        if (k == AXL_JSON_STRING) {
            size_t s = nondet_size();
            __CPROVER_assume(s < 3);
            build_nodes[n].u.string.data = strings[s];
            build_nodes[n].u.string.length = s == 0 ? 3 : s == 1 ? 7 : 1;
        } else if (k == AXL_JSON_ARRAY) {
            build_nodes[n].u.array.items = NULL; /* read only by vocab_load */
            build_nodes[n].u.array.count = nondet_bool() ? AXL_VOCAB : nondet_size();
        }
    }
    size_t mc = nondet_bool() ? 4 : 3;
    for (size_t i = 0; i < mc; i++)
        model_members[i] =
            (axl_json_member){model_keys[i], strlen(model_keys[i]), any_build_node()};
    model.kind = AXL_JSON_OBJECT;
    model.u.object.members = model_members;
    model.u.object.count = mc;
    for (size_t i = 0; i < 9; i++)
        root_members[i] = (axl_json_member){top[i], strlen(top[i]),
                                            i == 8 && nondet_bool() ? &model : any_build_node()};
    root.kind = AXL_JSON_OBJECT;
    root.u.object.members = root_members;
    root.u.object.count = 9;

    axl_tokenizer *t = (axl_tokenizer *)&root; /* stale output, to be cleared */
    axl_status s = axl_tokenizer_build(&arena, &root, &t);
    if (s == AXL_OK) {
#ifdef AXL_CBMC_REACH
        __CPROVER_assert(0, "a success is reachable"); /* must fail: not vacuous */
#endif
        __CPROVER_assert(t != NULL, "a tokenizer");
        __CPROVER_assert(t->vocab_size == AXL_VOCAB && t->unk_id == AXL_TOKEN_UNK,
                         "of the model's vocabulary");
        __CPROVER_assert(t->da == built_da && t->score != NULL, "with its charsmap and scores");
        __CPROVER_assert(t->unk_score == built_min - UNK_PENALTY, "unknowns score below the rest");
    } else {
        __CPROVER_assert(t == NULL, "a failure gives no tokenizer");
    }
    arena_release();
}

/* ---- the shape checks ---------------------------------------------------- */

/* check_metaspace is checked on every perturbation of the Metaspace object
 * it expects: every node gets any kind (an array or object of the wrong
 * kind is empty), every string any bytes and any length up to one more than
 * expected, and the object any subset of its members plus possibly one
 * member of another name. Members keep the expected order, and names are
 * distinct, as the parser makes them. The specification is the pattern
 * itself: shape_match() says which trees are the expected ones,
 * independently of tokenizer.c. The other shape checks are not checked
 * here (their trees exceed the memory budget); test_tokenizer's layout
 * sweep tries every single deviation from them. */

enum { P_STR, P_ANYSTR, P_TRUE, P_FALSE, P_U64, P_ARR, P_OBJ, P_ALT };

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

/* Every node is a shadow node: the axl_json the library reads, and a plain
 * copy of it (kind, value, children, member names) that the specification
 * reads. The copy has no union, which CBMC 6.11's simplifier mishandles in
 * the recursive matcher (see vocab_load). Every object is allocated with its
 * type, in a fixed order whatever the choices, so pointers stay concrete;
 * exact subtrees are built once per pattern and shared; all is freed at the
 * end. */
typedef struct snode snode;

struct snode {
    axl_json j; /* first: the library's view */
    int kind;
    double number;
    const char *s;
    size_t len;
    snode **kids;      /* items, or member values */
    const char **keys; /* member names */
    size_t count;
};

#define SHAPE_OBJECTS 192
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

/* Set a node's kind; the value and children are set by the caller. */
static snode *shape_new(int kind) {
    snode *v = SHAPE_NEW(snode, 1);
    v->kind = kind;
    v->j.kind = (axl_json_kind)kind;
    v->kids = NULL;
    v->keys = NULL;
    v->count = 0;
    v->s = NULL;
    v->len = 0;
    v->number = 0;
    return v;
}

static void shape_set_string(snode *v, const char *s, size_t len) {
    v->s = s;
    v->len = len;
    v->j.u.string.data = s;
    v->j.u.string.length = len;
}

static void shape_set_number(snode *v, double d) {
    v->number = d;
    v->j.u.number = d;
}

static void shape_set_array(snode *v, snode **kids, size_t count) {
    axl_json **items = SHAPE_NEW(axl_json *, count ? count : 1);
    for (size_t i = 0; i < count; i++)
        items[i] = &kids[i]->j;
    v->kids = kids;
    v->count = count;
    v->j.u.array.items = items;
    v->j.u.array.count = count;
}

static void shape_set_object(snode *v, const char **keys, snode **kids, size_t count) {
    axl_json_member *members = SHAPE_NEW(axl_json_member, count ? count : 1);
    for (size_t i = 0; i < count; i++) {
        members[i].key = keys[i];
        members[i].key_length = strlen(keys[i]);
        members[i].value = &kids[i]->j;
    }
    v->keys = keys;
    v->kids = kids;
    v->count = count;
    v->j.u.object.members = members;
    v->j.u.object.count = count;
}

/* A node of any kind: a string of any bytes and any length up to cap, any
 * number, or an empty array or object. */
static snode *shape_node(size_t cap) {
    int kind = nondet_int();
    __CPROVER_assume(kind >= AXL_JSON_NULL && kind <= AXL_JSON_OBJECT);
    snode *v = shape_new(kind);
    char *buf = SHAPE_NEW(char, cap);
    for (size_t i = 0; i < cap; i++)
        buf[i] = nondet_char();
    size_t len = nondet_size();
    __CPROVER_assume(len <= cap);
    if (kind == AXL_JSON_NUMBER)
        shape_set_number(v, nondet_double());
    else if (kind == AXL_JSON_STRING)
        shape_set_string(v, buf, len);
    else if (kind == AXL_JSON_ARRAY)
        shape_set_array(v, NULL, 0);
    else if (kind == AXL_JSON_OBJECT)
        shape_set_object(v, NULL, NULL, 0);
    return v;
}

/* Every node open: any kind, any string, any number; an array of any
 * length up to one more than expected (the extra item a leaf of any kind);
 * an object with any subset of its members, in order, and possibly one
 * member of another name. */
static snode *shape_build(const pat *p) {
    snode *v = shape_node(p->type == P_STR ? strlen(p->s) + 1 : 1);
    if (p->type == P_ARR) {
        snode **kids = SHAPE_NEW(snode *, p->n + 1);
        for (size_t i = 0; i < p->n; i++)
            kids[i] = shape_build(p->items[i]);
        kids[p->n] = shape_node(1);
        size_t count = nondet_size();
        __CPROVER_assume(count <= p->n + 1);
        if (v->kind == AXL_JSON_ARRAY)
            shape_set_array(v, kids, count);
    } else if (p->type == P_OBJ) {
        snode **kids = SHAPE_NEW(snode *, p->n + 1);
        const char **keys = SHAPE_NEW(const char *, p->n + 1);
        size_t count = 0;
        for (size_t i = 0; i < p->n; i++) {
            snode *c = shape_build(p->members[i].value);
            if (nondet_bool()) {
                kids[count] = c;
                keys[count++] = p->members[i].key;
            }
        }
        snode *extra = shape_node(1);
        if (nondet_bool()) {
            kids[count] = extra;
            keys[count++] = "x";
        }
        if (v->kind == AXL_JSON_OBJECT)
            shape_set_object(v, keys, kids, count);
    }
    return v;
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
        return v->kind == AXL_JSON_STRING && v->len == strlen(p->s) && !memcmp(v->s, p->s, v->len);
    case P_ANYSTR:
        return v->kind == AXL_JSON_STRING;
    case P_TRUE:
        return v->kind == AXL_JSON_TRUE;
    case P_FALSE:
        return v->kind == AXL_JSON_FALSE;
    case P_U64:
        return v->kind == AXL_JSON_NUMBER && v->number == (double)p->u;
    case P_ARR:
        if (v->kind != AXL_JSON_ARRAY || v->count != p->n)
            return false;
        for (size_t i = 0; i < p->n; i++)
            if (!shape_match(p->items[i], v->kids[i]))
                return false;
        return true;
    default: { /* P_OBJ */
        if (v->kind != AXL_JSON_OBJECT)
            return false;
        size_t required = 0;
        for (size_t i = 0; i < v->count; i++) {
            size_t k = 0;
            while (k < p->n && strcmp(v->keys[i], p->members[k].key))
                k++;
            if (k == p->n || !shape_match(p->members[k].value, v->kids[i]))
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

static const axl_json *shape_json(const snode *v) {
    return v ? &v->j : NULL;
}

#define STR(x) {P_STR, x, 0, 0, NULL, NULL}
static const pat p_true = {P_TRUE, NULL, 0, 0, NULL, NULL};
static const pat p_meta = STR("\xE2\x96\x81");

/* Metaspace, as pre-tokenizer and decoder. */
static const pat p_metaspace_type = STR("Metaspace"), p_always = STR("always");
static const pat_member metaspace_members[] = {{"type", &p_metaspace_type, false},
                                               {"replacement", &p_meta, false},
                                               {"add_prefix_space", &p_true, true},
                                               {"prepend_scheme", &p_always, true},
                                               {"split", &p_true, true}};
static const pat p_metaspace = {P_OBJ, NULL, 0, 5, NULL, metaspace_members};

void check_shape_metaspace(void) {
    const snode *v = nondet_bool() ? NULL : shape_build(&p_metaspace);
    __CPROVER_assert(check_metaspace(shape_json(v), nondet_bool()) == shape_match(&p_metaspace, v),
                     "check_metaspace accepts exactly the expected trees");
    shape_free();
}
