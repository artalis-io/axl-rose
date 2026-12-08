/*
 * Streaming tokenizer invariants (needs a tokenizer.json; part of make check
 * with AXL_ARTEFACTS).
 *
 * src/model/tokenizer.c is compiled three times:
 * - the library build (default tuning);
 * - ref_*: settling and checkpoints disabled, so every word is segmented by
 *   one Viterbi pass over the whole word, the algorithm of Unigram::encode;
 * - small_*: tiny limits, so settling, dropped unknown runs and checkpointed
 *   words occur within a few hundred bytes.
 * All three must give identical tokens, offsets and counts on generated
 * hostile text (long unspaced words, periodic text, unknown runs, white space,
 * NFKC expansions), with and without early stop, for single texts and pairs.
 * Exactness against Hugging Face is the M0 gate (tools/tokenizer_gate.sh).
 *
 * The small_* build is also checked (AXL_TOKENIZER_CHECK): on every settle it
 * counts violations of the premises of formal/settle/Settle.lean (no lattice
 * edge longer than span; no relaxation writes at or before a settled front)
 * and of its conclusion (the emitted prefix ends on the backtrace of every
 * reached position in the window).
 */
#include "internal.h"

#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#define DECLARE(prefix)                                                                            \
    axl_status prefix##_tokenizer_encode(const axl_tokenizer *, const axl_alloc *, const char *,   \
                                         size_t, bool, uint32_t, bool, axl_token_list *);          \
    axl_status prefix##_tokenizer_encode_pair(const axl_tokenizer *, const axl_alloc *,            \
                                              const char *, size_t, const char *, size_t,          \
                                              uint32_t, axl_token_list *);
DECLARE(ref)
DECLARE(small)
extern size_t small_tokenizer_check_failures, small_tokenizer_check_settles;

static axl_alloc A;
static long checks, failures;

static uint64_t rs = 0x9E3779B97F4A7C15ull;

static uint64_t rnd(void) {
    rs ^= rs << 13;
    rs ^= rs >> 7;
    rs ^= rs << 17;
    return rs;
}

static size_t pick(size_t n) {
    return (size_t)(rnd() % n);
}

static char *buf;
static size_t len, cap;

static void put(uint32_t c) {
    if (len + 4 >= cap) {
        cap = cap ? cap * 2 : 1u << 16;
        buf = realloc(buf, cap);
        if (!buf)
            abort();
    }
    if (c < 0x80) {
        buf[len++] = (char)c;
    } else if (c < 0x800) {
        buf[len++] = (char)(0xC0 | c >> 6);
        buf[len++] = (char)(0x80 | (c & 63));
    } else if (c < 0x10000) {
        buf[len++] = (char)(0xE0 | c >> 12);
        buf[len++] = (char)(0x80 | (c >> 6 & 63));
        buf[len++] = (char)(0x80 | (c & 63));
    } else {
        buf[len++] = (char)(0xF0 | c >> 18);
        buf[len++] = (char)(0x80 | (c >> 12 & 63));
        buf[len++] = (char)(0x80 | (c >> 6 & 63));
        buf[len++] = (char)(0x80 | (c & 63));
    }
}

static const uint32_t white[] = {' ',  ' ',    ' ',    '\t', '\n',  '\r',
                                 0xA0, 0x3000, 0x2003, 0x85, 0x2028};
static const uint32_t odd[] = {0xFDFA, 0x2581, 0x2122, 0xFB01, 0x3392, 0x1F600, 0x1F1ED, 0x1F1FA,
                               0xAC00, 0x0E01, 0x0627, 0x05D0, 0xE9,   0x151,   0x301,   0x200D};

static uint32_t cp(int pool) {
    switch (pool) {
    case 0:
        return 'a' + (uint32_t)pick(26);
    case 1:
        return 0x4E00 + (uint32_t)pick(0x5000); /* CJK */
    case 2:
        return 0x13000 + (uint32_t)pick(0x400); /* hieroglyphs: not in the vocabulary */
    case 3:
        return odd[pick(sizeof odd / sizeof *odd)];
    case 4:
        return white[pick(sizeof white / sizeof *white)];
    default:
        return 0x3041 + (uint32_t)pick(0x50); /* hiragana */
    }
}

static void generate(int kind, size_t n) {
    len = 0;
    int a = (int)pick(6), b = (int)pick(6);
    size_t spaces = pick(4) * 7; /* one in 0, 7, 14 or 21 */
    for (size_t i = 0; i < n; i++) {
        switch (kind) {
        case 0: /* mixed pools */
            put(spaces && pick(spaces) == 0 ? ' ' : cp(pick(2) ? a : b));
            break;
        case 1: /* one long unspaced word */
            put(cp(pick(4) ? 1 : 5));
            break;
        case 2: /* periodic: the first token depends on the word's length */
            put(pick(500) ? 'a' : 'b');
            break;
        case 3: /* periodic text (checkpoints), then unknown runs across segments */
            for (size_t k = 0, m = 600 + pick(1500); k < m && i < n; k++, i++)
                put('a');
            while (i < n) {
                for (size_t k = 0, m = 1 + pick(60); k < m && i < n; k++, i++)
                    put(cp(2));
                for (size_t k = 0, m = pick(300); k < m && i < n; k++, i++)
                    put('a');
            }
            break;
        case 4: /* a dropped unknown run, then periodic text */
            for (size_t k = 0, m = pick(5); k < m && i < n; k++, i++)
                put(cp(0));
            for (size_t k = 0, m = 13 + pick(100); k < m && i < n; k++, i++)
                put(cp(2));
            for (size_t k = 0, m = 600 + pick(3000); k < m && i < n; k++, i++)
                put('a');
            break;
        default: /* white-space heavy, with odd code points */
            put(pick(3) ? cp(4) : cp(pick(2) ? 3 : 0));
        }
    }
    for (size_t k = pick(2) ? pick(30) : 0; k > 0; k--)
        put(cp(4)); /* trailing white space (Strip on the reranker) */
}

static int same(const axl_token_list *x, const axl_token_list *y, int exact_count) {
    return x->count == y->count && x->truncated == y->truncated &&
           (exact_count ? x->untruncated_count == y->untruncated_count
                        : y->untruncated_count <= x->untruncated_count) &&
           !memcmp(x->tokens, y->tokens, x->count * sizeof *x->tokens);
}

static void expect(int ok, const char *what, uint32_t limit) {
    checks++;
    if (!ok && failures++ < 10)
        fprintf(stderr, "test_tokenizer_stream: %s differs (limit %u, %zu bytes)\n", what, limit,
                len);
}

static void compare(const axl_tokenizer *t) {
    static const uint32_t limits[] = {0, 1, 2, 3, 17, 512, 8192};
    for (size_t li = 0; li < 8; li++) {
        uint32_t m = li < 7 ? limits[li] : 1 + (uint32_t)pick(4000);
        for (int special = 0; special < 2; special++) {
            if (special && m == 1)
                continue;
            axl_token_list r, d, s, e;
            if (ref_tokenizer_encode(t, &A, buf, len, special, m, true, &r) ||
                axl_tokenizer_encode(t, &A, buf, len, special, m, true, &d) ||
                small_tokenizer_encode(t, &A, buf, len, special, m, true, &s) ||
                small_tokenizer_encode(t, &A, buf, len, special, m, false, &e)) {
                expect(0, "status", m);
                return;
            }
            expect(same(&r, &d, 1), "default build", m);
            expect(same(&r, &s, 1), "small-limit build", m);
            expect(same(&r, &e, 0), "early stop", m);
            axl_free(&A, r.tokens);
            axl_free(&A, d.tokens);
            axl_free(&A, s.tokens);
            axl_free(&A, e.tokens);
        }
        if (m == 0 || m >= 4) {
            size_t cut = len ? pick(len) : 0;
            while (cut < len && ((unsigned char)buf[cut] & 0xC0) == 0x80)
                cut++;
            axl_token_list r, s;
            if (ref_tokenizer_encode_pair(t, &A, buf, cut, buf + cut, len - cut, m, &r) ||
                small_tokenizer_encode_pair(t, &A, buf, cut, buf + cut, len - cut, m, &s)) {
                expect(0, "pair status", m);
                return;
            }
            expect(same(&r, &s, 1), "pair", m);
            axl_free(&A, r.tokens);
            axl_free(&A, s.tokens);
        }
    }
}

static int run(const char *path) {
    axl_arena json, arena;
    axl_arena_init(&json, &A, 1u << 24);
    axl_arena_init(&arena, &A, 1u << 20);
    uint8_t *file = NULL;
    size_t n;
    axl_json *root;
    axl_tokenizer *t;
    if (axl_read_file(&A, path, 64u << 20, &file, &n) ||
        axl_json_parse(&json, (const char *)file, n, "tokenizer.json", &root) ||
        axl_tokenizer_build(&arena, root, &t)) {
        fprintf(stderr, "test_tokenizer_stream: cannot load %s: %s\n", path, axl_last_error());
        return 1;
    }
    long before = checks;
    for (int round = 0; round < 150; round++) {
        size_t n_cp = round % 10 == 9 ? 3000 + pick(30000) : 1 + pick(round % 2 ? 200 : 6000);
        generate(round % 6, n_cp);
        compare(t);
    }
    printf("  %s: %ld comparisons\n", path, checks - before);
    axl_arena_free(&arena);
    axl_arena_free(&json);
    axl_free(&A, file);
    return 0;
}

int main(int argc, char **argv) {
    axl_alloc_init(&A, NULL);
    if (argc < 2) {
        printf("test_tokenizer_stream: skipped (pass the artefact directory)\n");
        return 0;
    }
    char path[4096];
    const char *models[] = {"bge-m3", "bge-reranker-v2-m3"};
    for (int i = 0; i < 2; i++) {
        snprintf(path, sizeof path, "%s/%s/tokenizer.json", argv[1], models[i]);
        if (run(path))
            return 1;
    }
    free(buf);
    printf("  settling check (small build): %zu settles, %zu violations\n",
           small_tokenizer_check_settles, small_tokenizer_check_failures);
    if (small_tokenizer_check_failures || !small_tokenizer_check_settles)
        failures++;
    if (failures) {
        fprintf(stderr, "test_tokenizer_stream: %ld of %ld comparisons failed\n", failures, checks);
        return 1;
    }
    printf("test_tokenizer_stream: ok\n");
    return 0;
}
