/*
 * Tokenizer tests.
 *
 *   test_tokenizer                          (nothing to do without data; exits 0)
 *   test_tokenizer ARTEFACTS                unit tests on ARTEFACTS/{bge-m3,bge-reranker-v2-m3}
 *                                           (tokenizer.json, plus the public model API
 *                                           when model.safetensors is present)
 *   test_tokenizer --tokenizer-json FILE... unit tests on tokenizer.json files only
 *   test_tokenizer --refs SRC REFS.jsonl [--offset-diffs OUT.jsonl] [--max-report N]
 *                                           differential comparison with Hugging Face
 *                                           references (tools/tokenizer_reference.py).
 *                                           SRC is an artefact directory (public API,
 *                                           weight hash skipped) or a tokenizer.json.
 */
#define _POSIX_C_SOURCE 200809L
#if defined(__APPLE__)
#define _DARWIN_C_SOURCE /* mkdtemp */
#endif
#include <fenv.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <time.h>

#include "encoder.h"
#include "internal.h"
#include "test_platform.h"

static int failures;
#define CHECK(c)                                                                                   \
    do {                                                                                           \
        if (!(c)) {                                                                                \
            fprintf(stderr, "%s:%d: CHECK(%s) failed (%s)\n", __FILE__, __LINE__, #c,              \
                    axl_last_error());                                                             \
            failures++;                                                                            \
        }                                                                                          \
    } while (0)

static double now(void) {
    return axl_test_seconds();
}

/* ---- counting allocator with failure injection ------------------------------ */

typedef struct {
    size_t calls;
    size_t fail_at; /* allocation number that fails; SIZE_MAX = never */
} counter;

static void *c_alloc(void *ctx, size_t n) {
    counter *c = ctx;
    if (c->calls++ == c->fail_at)
        return NULL;
    return malloc(n ? n : 1);
}

static void *c_realloc(void *ctx, void *p, size_t n) {
    counter *c = ctx;
    if (c->calls++ == c->fail_at)
        return NULL;
    return realloc(p, n ? n : 1);
}

static void c_free(void *ctx, void *p) {
    (void)ctx;
    free(p);
}

static axl_alloc A; /* C library */

/* ---- loading a bare tokenizer.json --------------------------------------------- */

typedef struct {
    axl_arena json_arena, arena;
    axl_json *root;
    uint8_t *buf;
    axl_tokenizer *tok;
} loaded;

static axl_status load_json(const char *path, const axl_alloc *al, loaded *L) {
    memset(L, 0, sizeof *L);
    axl_arena_init(&L->json_arena, al, 1u << 24);
    axl_arena_init(&L->arena, al, 1u << 20);
    size_t n;
    axl_status s = axl_read_file(al, path, 64u << 20, &L->buf, &n);
    if (s)
        return s;
    return axl_json_parse(&L->json_arena, (const char *)L->buf, n, "tokenizer.json", &L->root);
}

static void unload(const axl_alloc *al, loaded *L) {
    axl_arena_free(&L->arena);
    axl_arena_free(&L->json_arena);
    axl_free(al, L->buf);
}

static axl_status build_fresh(loaded *L, axl_arena *arena, axl_tokenizer **out) {
    axl_arena_init(arena, &A, 1u << 20);
    return axl_tokenizer_build(arena, L->root, out);
}

/* ---- helpers --------------------------------------------------------------------- */

static int encode_ids(const axl_tokenizer *t, const char *s, size_t n, uint32_t *ids, size_t cap,
                      size_t *count) {
    axl_token_list l;
    if (axl_tokenizer_encode(t, &A, s, n, true, 0, true, &l))
        return 0;
    *count = l.count;
    for (size_t i = 0; i < l.count && i < cap; i++)
        ids[i] = l.tokens[i].id;
    axl_free(&A, l.tokens);
    return 1;
}

typedef struct {
    const char *text;
    size_t len;
    int model; /* 1 = bge-m3 only, 2 = reranker only, 3 = both */
    uint32_t ids[16];
    size_t n;
} fixture;

#define S(x) x, sizeof(x) - 1
/* Expected ids from HF tokenizers 0.23.3 (split_special_tokens=True), except the
 * control-string rows, which are the literal-text expectations. */
static const fixture FIX[] = {
    {S("Hello  world  "), 1, {0, 35378, 8999, 6, 2}, 5},
    {S("Hello  world  "), 2, {0, 35378, 8999, 2}, 4},
    {S("\t a\xc2\xa0"
       "b\xe3\x80\x80"
       "c\n"),
     1,
     {0, 10, 876, 501, 6, 2},
     6},
    {S("\t a\xc2\xa0"
       "b\xe3\x80\x80"
       "c\n"),
     2,
     {0, 10, 876, 501, 2},
     5},
    {S("\xe4\xbd\xa0\xe5\xa5\xbd"), 3, {0, 6, 124084, 2}, 4},
    {S("\xe2\x84\xa2 \xef\xac\x81 \xe2\x91\xa0"), 3, {0, 50523, 809, 106, 2}, 5},
    {S("e\xcc\x81 \xef\xbc\xa1\xcc\x81"),
     3,
     {0, 393, 62, 2},
     4}, /* whole-grapheme replacement drops U+0301 */
    {S(""), 3, {0, 2}, 2},
    {S("   "), 1, {0, 6, 2}, 3},
    {S("   "), 2, {0, 2}, 2},
    {S("a\x1e"
       "b"),
     3,
     {0, 1563, 2},
     3},
    {S("\xc3\x81rv\xc3\xadzt\xc5\xb1r\xc5\x91 t\xc3\xbck\xc3\xb6rf\xc3\xbar\xc3\xb3g\xc3\xa9p"),
     3,
     {0, 24133, 62579, 18, 70017, 2983, 221997, 420, 12595, 209360, 2},
     11},
    {S("<s> x <mask>"), 3, {0, 4426, 7, 2740, 1022, 4426, 1510, 92, 2740, 2}, 10},
    {S("<unk></s><pad>"), 3, {0, 4426, 3678, 172132, 7, 74047, 4299, 2740, 2}, 9},
};

static void test_fixtures(const axl_tokenizer *t, int model) {
    for (size_t i = 0; i < sizeof FIX / sizeof FIX[0]; i++) {
        if (!(FIX[i].model & model))
            continue;
        uint32_t ids[64];
        size_t n = 0;
        CHECK(encode_ids(t, FIX[i].text, FIX[i].len, ids, 64, &n));
        int ok = n == FIX[i].n && !memcmp(ids, FIX[i].ids, n * sizeof *ids);
        if (!ok)
            fprintf(stderr, "fixture %zu (model %d) mismatch\n", i, model);
        CHECK(ok);
    }
}

static void test_offsets(const axl_tokenizer *t) {
    /* "™ x": ™ expands to "TM"; offsets map to the whole source character. */
    axl_token_list l;
    CHECK(axl_tokenizer_encode(t, &A, S("\xe2\x84\xa2 x"), true, 0, true, &l) == AXL_OK);
    CHECK(l.count == 4 && l.tokens[1].begin == 0 && l.tokens[1].end == 3 &&
          l.tokens[2].begin == 3 && l.tokens[2].end == 5);
    CHECK(l.tokens[0].begin == l.tokens[0].end && l.tokens[3].begin == l.tokens[3].end);
    axl_free(&A, l.tokens);
    /* Prepended "▁" alone: empty span at the next character. */
    CHECK(axl_tokenizer_encode(t, &A, S("\xe4\xbd\xa0\xe5\xa5\xbd"), true, 0, true, &l) == AXL_OK);
    CHECK(l.count == 4 && l.tokens[1].begin == 0 && l.tokens[1].end == 0 &&
          l.tokens[2].begin == 0 && l.tokens[2].end == 6);
    axl_free(&A, l.tokens);
}

static void test_truncation(const axl_tokenizer *t) {
    axl_token_list l;
    const char *s = "one two three four five six";
    size_t n = strlen(s);
    CHECK(axl_tokenizer_encode(t, &A, s, n, true, 0, true, &l) == AXL_OK);
    size_t full = l.count;
    CHECK(!l.truncated && l.untruncated_count == full && full > 5);
    axl_free(&A, l.tokens);
    for (uint32_t m = 2; m < full + 3; m++) {
        CHECK(axl_tokenizer_encode(t, &A, s, n, true, m, true, &l) == AXL_OK);
        size_t want = m < full ? m : full;
        CHECK(l.count == want && l.untruncated_count == full &&
              l.truncated == (uint32_t)(m < full));
        CHECK(l.tokens[0].id == AXL_TOKEN_BOS && l.tokens[l.count - 1].id == AXL_TOKEN_EOS);
        axl_free(&A, l.tokens);
    }
    CHECK(axl_tokenizer_encode(t, &A, s, n, true, 1, true, &l) == AXL_ERROR_INVALID_ARGUMENT);
    CHECK(axl_tokenizer_encode(t, &A, s, n, false, 1, true, &l) == AXL_OK && l.count == 1 &&
          l.truncated);
    axl_free(&A, l.tokens);
    CHECK(axl_tokenizer_encode(t, &A, "", 0, false, 0, true, &l) == AXL_OK && l.count == 0);
    axl_free(&A, l.tokens);
    CHECK(axl_tokenizer_encode(t, &A, NULL, 0, true, 0, true, &l) == AXL_OK && l.count == 2);
    axl_free(&A, l.tokens);
    /* Invalid UTF-8 is rejected. */
    CHECK(axl_tokenizer_encode(t, &A, "\xff", 1, true, 0, true, &l) == AXL_ERROR_INVALID_ARGUMENT);
    CHECK(axl_tokenizer_encode(t, &A, "\xed\xa0\x80", 3, true, 0, true, &l) ==
          AXL_ERROR_INVALID_ARGUMENT);
    CHECK(axl_tokenizer_encode(t, &A, "\xc0\x80", 2, true, 0, true, &l) ==
          AXL_ERROR_INVALID_ARGUMENT);
    CHECK(axl_tokenizer_encode(t, &A, "a\xe2\x82", 3, true, 0, true, &l) ==
          AXL_ERROR_INVALID_ARGUMENT);
    /* Embedded NUL is ordinary text. */
    CHECK(axl_tokenizer_encode(t, &A, "a\0b", 3, true, 0, true, &l) == AXL_OK);
    axl_free(&A, l.tokens);

    /* Pair: <s> A </s></s> B </s> and longest_first. */
    CHECK(axl_tokenizer_encode_pair(t, &A, "a b c", 5, "d e f g h i", 11, 0, &l) == AXL_OK);
    size_t pf = l.count;
    CHECK(l.tokens[0].id == AXL_TOKEN_BOS && l.tokens[pf - 1].id == AXL_TOKEN_EOS && !l.truncated);
    axl_free(&A, l.tokens);
    CHECK(axl_tokenizer_encode_pair(t, &A, "a b c", 5, "d e f g h i", 11, 4, &l) == AXL_OK &&
          l.count == 4 && l.truncated);
    axl_free(&A, l.tokens);
    CHECK(axl_tokenizer_encode_pair(t, &A, "a", 1, "b", 1, 3, &l) == AXL_ERROR_INVALID_ARGUMENT);
}

/* Literal text: control strings never produce control ids. */
static void test_literal(const axl_tokenizer *t) {
    const char *cases[] = {"<s>",
                           "</s>",
                           "<pad>",
                           "<unk>",
                           "<mask>",
                           "a<s>b</s>c",
                           "\xef\xbc\x9cs\xef\xbc\x9e",
                           "<mask><mask>",
                           " <unk> "};
    for (size_t i = 0; i < sizeof cases / sizeof cases[0]; i++) {
        axl_token_list l;
        CHECK(axl_tokenizer_encode(t, &A, cases[i], strlen(cases[i]), true, 0, true, &l) == AXL_OK);
        for (size_t k = 1; k + 1 < l.count; k++) {
            uint32_t id = l.tokens[k].id;
            CHECK(id != 0 && id != 1 && id != 2 && id != 250001);
        }
        axl_free(&A, l.tokens);
    }
}

static void test_encode_oom(const axl_tokenizer *t) {
    counter c = {0, SIZE_MAX};
    axl_alloc ca = {&c, c_alloc, c_realloc, c_free};
    const char *s =
        "Árvíztűrő tükörfúrógép \xe2\x84\xa2 and a long-ish tail to force growth of the buffers. ";
    char big[4096];
    size_t n = 0;
    while (n + strlen(s) < sizeof big) {
        memcpy(big + n, s, strlen(s));
        n += strlen(s);
    }
    int successes = 0;
    for (size_t k = 0; k < 200 && !successes; k++) {
        c.calls = 0;
        c.fail_at = k;
        axl_token_list l;
        axl_status st = axl_tokenizer_encode(t, &ca, big, n, true, 0, true, &l);
        if (st == AXL_OK) {
            successes++;
            axl_free(&A, l.tokens);
        } else {
            CHECK(st == AXL_ERROR_OUT_OF_MEMORY && l.tokens == NULL);
        }
        c.calls = 0;
        c.fail_at = k;
        st = axl_tokenizer_encode_pair(t, &ca, big, n, s, strlen(s), 64, &l);
        if (st == AXL_OK)
            axl_free(&A, l.tokens);
        else
            CHECK(st == AXL_ERROR_OUT_OF_MEMORY && l.tokens == NULL);
    }
    CHECK(successes == 1);
}

/* ---- text size limit and transient memory ------------------------------------------- */

static size_t peak_cur, peak_max;

static void *p_alloc(void *ctx, size_t n) {
    (void)ctx;
    size_t *p = malloc(n + 16);
    if (!p)
        return NULL;
    p[0] = n;
    peak_cur += n;
    if (peak_cur > peak_max)
        peak_max = peak_cur;
    return (char *)p + 16;
}

static void *p_realloc(void *ctx, void *q, size_t n) {
    if (!q)
        return p_alloc(ctx, n);
    size_t *p = (size_t *)((char *)q - 16), old = p[0];
    p = realloc(p, n + 16);
    if (!p)
        return NULL;
    p[0] = n;
    peak_cur = peak_cur - old + n;
    if (peak_cur > peak_max)
        peak_max = peak_cur;
    return (char *)p + 16;
}

static void p_free(void *ctx, void *q) {
    (void)ctx;
    if (!q)
        return;
    size_t *p = (size_t *)((char *)q - 16);
    peak_cur -= p[0];
    free(p);
}

/* Texts over AXL_MAX_TEXT_BYTES are rejected before any work. Below it,
 * tokenization streams: transient memory has a fixed bound whatever the text
 * (it was ~535x the input for U+FDFA before 2026-12-07), and stopping early
 * gives the same tokens as counting to the end. */
static void test_text_limits(const axl_tokenizer *t) {
    size_t over = (size_t)AXL_MAX_TEXT_BYTES + 1;
    char *big = malloc(over);
    CHECK(big != NULL);
    if (!big)
        return;
    memset(big, 'a', over);
    axl_token_list l;
    CHECK(axl_tokenizer_encode(t, &A, big, over, true, 8192, true, &l) == AXL_ERROR_REQUEST &&
          l.tokens == NULL);
    CHECK(axl_tokenizer_encode_pair(t, &A, "q", 1, big, over, 512, &l) == AXL_ERROR_REQUEST &&
          l.tokens == NULL);

    /* Memory does not grow with the text: 1 MiB of each hostile pattern stays
     * under a fixed bound, counting to the end or stopping early. */
    static const struct {
        const char *name, *unit;
    } pat[] = {
        {"U+FDFA (NFKC x18)", "\xef\xb7\xba"},
        {"periodic 'a'", "a"},
        {"CJK without spaces", "\xe4\xb8\x80\xe6\x96\x87"},
        {"unknown (U+13000)", "\xf0\x93\x80\x80"},
    };

    axl_alloc pa = {NULL, p_alloc, p_realloc, p_free};
    for (size_t k = 0; k < sizeof pat / sizeof *pat; k++) {
        size_t n = 0, ul = strlen(pat[k].unit);
        for (; n + ul <= (1u << 20); n += ul)
            memcpy(big + n, pat[k].unit, ul);
        size_t peak[2];
        axl_token_list r[2];
        for (int early = 0; early < 2; early++) {
            peak_cur = peak_max = 0;
            axl_status st = axl_tokenizer_encode(t, &pa, big, n, true, 8192, !early, &r[early]);
            CHECK(st == AXL_OK);
            peak[early] = peak_max;
            if (st)
                r[early] = (axl_token_list){0};
        }
        CHECK(r[0].count == r[1].count && r[0].truncated == r[1].truncated &&
              !memcmp(r[0].tokens, r[1].tokens, r[0].count * sizeof *r[0].tokens));
        CHECK(peak[0] < (8u << 20) && peak[1] < (8u << 20));
        printf("text limits: %s, 1 MiB -> %zu tokens: peak %.2f MiB (early stop %.2f MiB)\n",
               pat[k].name, r[0].untruncated_count, (double)peak[0] / 1048576.0,
               (double)peak[1] / 1048576.0);
        axl_free(&pa, r[0].tokens);
        axl_free(&pa, r[1].tokens);
    }
    free(big);
}

/* ---- malformed tokenizer.json ------------------------------------------------------ */

static const char B64[] = "ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz0123456789+/";

static char *b64_encode(const uint8_t *p, size_t n, size_t *out_n) {
    size_t m = (n + 2) / 3 * 4;
    char *o = malloc(m + 1);
    size_t k = 0;
    for (size_t i = 0; i < n; i += 3) {
        uint32_t w = (uint32_t)p[i] << 16 | (i + 1 < n ? (uint32_t)p[i + 1] << 8 : 0) |
                     (i + 2 < n ? p[i + 2] : 0);
        o[k++] = B64[w >> 18 & 63];
        o[k++] = B64[w >> 12 & 63];
        o[k++] = i + 1 < n ? B64[w >> 6 & 63] : '=';
        o[k++] = i + 2 < n ? B64[w & 63] : '=';
    }
    o[k] = 0;
    *out_n = k;
    return o;
}

static uint8_t *b64_decode_t(const char *s, size_t n, size_t *out_n) {
    uint8_t *o = malloc(n / 4 * 3 + 3);
    size_t k = 0;
    uint32_t w = 0;
    int bits = 0;
    for (size_t i = 0; i < n && s[i] != '='; i++) {
        w = w << 6 | (uint32_t)(strchr(B64, s[i]) - B64);
        bits += 6;
        if (bits >= 8) {
            bits -= 8;
            o[k++] = (uint8_t)(w >> bits);
        }
    }
    *out_n = k;
    return o;
}

static axl_json *jget(axl_json *o, const char *k) {
    return (axl_json *)axl_json_get(o, k);
}

static axl_status build_with(loaded *L) {
    axl_arena ar;
    axl_tokenizer *t;
    axl_status s = build_fresh(L, &ar, &t);
    axl_arena_free(&ar);
    return s;
}

#define MUTATE(target, value)                                                                      \
    do {                                                                                           \
        axl_json saved = *(target);                                                                \
        *(target) = (value);                                                                       \
        axl_status st_ = build_with(L);                                                            \
        if (st_ != AXL_ERROR_MODEL)                                                                \
            fprintf(stderr, "mutation %s accepted\n", #target " := " #value);                      \
        CHECK(st_ == AXL_ERROR_MODEL);                                                             \
        *(target) = saved;                                                                         \
    } while (0)

static axl_json jstr(const char *s) {
    axl_json v;
    memset(&v, 0, sizeof v);
    v.kind = AXL_JSON_STRING;
    v.u.string.data = s;
    v.u.string.length = strlen(s);
    return v;
}

static axl_json jnum(double d) {
    axl_json v;
    memset(&v, 0, sizeof v);
    v.kind = AXL_JSON_NUMBER;
    v.u.number = d;
    return v;
}

static axl_json jkind(axl_json_kind k) {
    axl_json v;
    memset(&v, 0, sizeof v);
    v.kind = k;
    return v;
}

/* Builds with a replaced charsmap (raw bytes); returns the status. */
static axl_status with_charsmap(loaded *L, axl_json *cm, const uint8_t *raw, size_t n, int probe) {
    size_t bn;
    char *b = b64_encode(raw, n, &bn);
    axl_json saved = *cm;
    cm->u.string.data = b;
    cm->u.string.length = bn;
    axl_arena ar;
    axl_tokenizer *t;
    axl_status s = build_fresh(L, &ar, &t);
    if (!s && probe) {
        /* Whatever the table, lookups must stay in bounds (ASan). */
        const char *texts[] = {"abc",
                               "\xe2\x84\xa2\xef\xac\x81",
                               "Ő\xcc\x81 x",
                               "\xf0\x9f\x98\x80\xe2\x80\x8d",
                               "\x01\x7f\xc2\x80",
                               "\xef\xbc\xa1\xef\xbc\xa2"};
        for (size_t i = 0; i < sizeof texts / sizeof texts[0]; i++) {
            axl_token_list l;
            if (axl_tokenizer_encode(t, &A, texts[i], strlen(texts[i]), true, 0, true, &l) ==
                AXL_OK)
                axl_free(&A, l.tokens);
        }
    }
    axl_arena_free(&ar);
    *cm = saved;
    free(b);
    return s;
}

static void test_malformed(loaded *L, int model) {
    axl_json *root = L->root;
    axl_json *norm = jget(root, "normalizer"), *list = jget(norm, "normalizers");
    axl_json **items = list->u.array.items;
    axl_json *pc = items[0], *cm = jget(pc, "precompiled_charsmap");
    axl_json *rep = items[list->u.array.count - 1];
    axl_json *model_j = jget(root, "model"), *vocab = jget(model_j, "vocab");
    axl_json *pre = jget(root, "pre_tokenizer"), *post = jget(root, "post_processor");
    axl_json *added = jget(root, "added_tokens");

    MUTATE(jget(rep, "content"), jstr("x"));
    MUTATE(jget(jget(rep, "pattern"), "Regex"), jstr(" {3,}"));
    MUTATE(jget(pc, "type"), jstr("Precompiledx"));
    MUTATE(jget(norm, "type"), jstr("NFKC"));
    MUTATE(jget(pre, "replacement"), jstr("_"));
    MUTATE(jget(pre, "add_prefix_space"), jkind(AXL_JSON_FALSE));
    MUTATE(jget(model_j, "unk_id"), jnum(0));
    MUTATE(jget(model_j, "type"), jstr("BPE"));
    MUTATE(jget(root, "truncation"), jkind(AXL_JSON_OBJECT));
    MUTATE(jget(root, "version"), jstr("2.0"));
    MUTATE(jget(added->u.array.items[4], "lstrip"), jkind(AXL_JSON_FALSE));
    MUTATE(jget(jget(jget(post, "special_tokens"), "<s>"), "id"), jstr("<x>"));
    MUTATE(vocab->u.array.items[0]->u.array.items[0], jstr("<S>"));
    MUTATE(vocab->u.array.items[5]->u.array.items[1], jstr("-1"));
    MUTATE(cm, jstr("AAAA"));
    MUTATE(cm, jstr("not base64!"));
    MUTATE(cm, jstr("QUJD"));
    if (model == 2)
        MUTATE(jget(items[1], "strip_right"), jkind(AXL_JSON_FALSE));
    { /* a piece longer than 1024 bytes (2026-12-10 audit): rejected; 1024 is not */
        static char piece[1026];
        memset(piece, 'a', 1025);
        axl_json *p = vocab->u.array.items[1000]->u.array.items[0];
        MUTATE(p, jstr(piece));
        axl_json saved = *p;
        piece[1024] = 0;
        *p = jstr(piece);
        CHECK(build_with(L) == AXL_OK);
        *p = saved;
    }
    {
        size_t saved = vocab->u.array.count;
        vocab->u.array.count = saved - 1;
        CHECK(build_with(L) == AXL_ERROR_MODEL);
        vocab->u.array.count = saved;
        saved = list->u.array.count;
        list->u.array.count = 1;
        CHECK(build_with(L) == AXL_ERROR_MODEL);
        list->u.array.count = saved;
    }

    /* Crafted charsmaps. */
    size_t n;
    uint8_t *raw = b64_decode_t(cm->u.string.data, cm->u.string.length, &n);
    uint8_t *m = malloc(n + 8);
    memcpy(m, raw, n);
    m[0] ^= 1; /* trie size not a multiple of 4 */
    CHECK(with_charsmap(L, cm, m, n, 0) == AXL_ERROR_MODEL);
    memcpy(m, raw, n);
    m[3] = 0x7f; /* trie larger than the blob */
    CHECK(with_charsmap(L, cm, m, n, 0) == AXL_ERROR_MODEL);
    memcpy(m, raw, n);
    m[n] = 0xff; /* invalid UTF-8 in the strings */
    CHECK(with_charsmap(L, cm, m, n + 1, 0) == AXL_ERROR_MODEL);
    CHECK(with_charsmap(L, cm, raw, n, 1) == AXL_OK); /* unmodified round trip */
    {
        /* 256-unit synthetic tables. */
        uint8_t syn[4 + 1024 + 4];
        uint32_t u[256];
        memset(u, 0, sizeof u);
        u[0x61] = 0x61u | 1u << 8; /* 'a' leaf, offset 0: value unit is itself -> offset 0x161 */
        syn[0] = 0, syn[1] = 4, syn[2] = 0, syn[3] = 0;
        for (int i = 0; i < 256; i++)
            for (int k = 0; k < 4; k++)
                syn[4 + 4 * i + k] = (uint8_t)(u[i] >> (8 * k));
        memcpy(syn + 1028, "b\0c\0", 4);
        CHECK(with_charsmap(L, cm, syn, sizeof syn, 0) ==
              AXL_ERROR_MODEL);               /* string offset out of range */
        u[0x61] = 0x61u | 1u << 8 | 1u << 10; /* offset 1 -> value unit 0x60 */
        u[0x60] = 0x80000000u;                /* value 0, never a label */
        for (int i = 0; i < 256; i++)
            for (int k = 0; k < 4; k++)
                syn[4 + 4 * i + k] = (uint8_t)(u[i] >> (8 * k));
        size_t bn;
        char *b = b64_encode(syn, sizeof syn, &bn);
        axl_json saved = *cm;
        cm->u.string.data = b;
        cm->u.string.length = bn;
        axl_arena ar;
        axl_tokenizer *t;
        CHECK(build_fresh(L, &ar, &t) == AXL_OK);
        if (t) {
            uint32_t x[32], y[32];
            size_t nx = 0, ny = 0;
            CHECK(encode_ids(t, "aaa xa", 6, x, 32, &nx) && encode_ids(t, "bbb xb", 6, y, 32, &ny));
            CHECK(nx == ny && !memcmp(x, y, nx * sizeof *x));
        }
        axl_arena_free(&ar);
        *cm = saved;
        free(b);
        syn[1] = 2; /* 128 units: XOR walk leaves the array */
        CHECK(with_charsmap(L, cm, syn, 4 + 512 + 4, 0) == AXL_ERROR_MODEL);
        /* A replacement of up to 64 bytes is accepted, a longer one rejected
         * (2026-12-12 audit): lookups scan it on every character. */
        syn[1] = 4;
        uint8_t *lng = malloc(4 + 1024 + 66);
        memcpy(lng, syn, 4 + 1024);
        memset(lng + 1028, 'b', 64);
        lng[1028 + 64] = 0;
        CHECK(with_charsmap(L, cm, lng, 4 + 1024 + 65, 1) == AXL_OK);
        lng[1028 + 64] = 'b';
        lng[1028 + 65] = 0;
        CHECK(with_charsmap(L, cm, lng, 4 + 1024 + 66, 0) == AXL_ERROR_MODEL);
        free(lng);
    }
    { /* The pieces together: up to 8 MiB accepted, more rejected (2026-12-12
       * audit). Pieces from id 1000 on are replaced by 1,024-byte ones until
       * the total passes the cap. */
        static char piece[1025];
        memset(piece, 'p', 1024);
        size_t nv = vocab->u.array.count, total = 0, k = 0;
        for (size_t i = 0; i < nv; i++)
            total += vocab->u.array.items[i]->u.array.items[0]->u.string.length;
        axl_json *saved = malloc(nv * sizeof *saved);
        while (total <= (8u << 20) && 1000 + k < nv - 2) {
            axl_json *p = vocab->u.array.items[1000 + k]->u.array.items[0];
            saved[k++] = *p;
            total += 1024 - p->u.string.length;
            *p = jstr(piece);
        }
        CHECK(total > (8u << 20) && build_with(L) == AXL_ERROR_MODEL);
        *vocab->u.array.items[1000 + k - 1]->u.array.items[0] = saved[k - 1];
        total -= 1024 - saved[k - 1].u.string.length;
        CHECK(total <= (8u << 20) && build_with(L) == AXL_OK);
        while (k)
            k--, *vocab->u.array.items[1000 + k]->u.array.items[0] = saved[k];
        free(saved);
    }
    /* Random corruption: must be rejected or behave (no out-of-bounds access). */
    srand(7);
    int accepted = 0, rejected = 0;
    for (int it = 0; it < 24; it++) {
        memcpy(m, raw, n);
        int flips = 1 + rand() % 4;
        for (int f = 0; f < flips; f++)
            m[4 + (size_t)rand() % (n - 4)] ^= (uint8_t)(1u << (rand() % 8));
        axl_status s = with_charsmap(L, cm, m, n, 1);
        CHECK(s == AXL_OK || s == AXL_ERROR_MODEL);
        s ? rejected++ : accepted++;
    }
    printf("  charsmap corruption: %d rejected, %d accepted and probed\n", rejected, accepted);
    free(m);
    free(raw);

    /* Truncated JSON text. */
    axl_arena ar;
    axl_arena_init(&ar, &A, 1u << 20);
    axl_json *j;
    CHECK(axl_json_parse(&ar, (const char *)L->buf, 100000, "tokenizer.json", &j) ==
          AXL_ERROR_MODEL);
    axl_arena_free(&ar);
}

/* Every single deviation from the layout sections is rejected: each node of
 * added_tokens, normalizer, pre_tokenizer, post_processor and decoder is
 * changed to every other kind; strings gain or lose a byte; numbers move;
 * arrays get shorter or longer; objects lose, rename or gain a member. The
 * exceptions are the ones the format allows: Metaspace's optional members
 * may go, and the charsmap's base64 is checked by formal/tokenizer. This
 * complements formal/tokenizer's CBMC check of check_metaspace, which over
 * the other sections exceeded the memory budget. */
typedef struct {
    loaded *L;
    int tried, wrong;
} sweep;

static void sweep_expect(sweep *w, axl_status want, const char *path, const char *what) {
    axl_status s = build_with(w->L);
    w->tried++;
    if (s != want) {
        w->wrong++;
        fprintf(stderr, "  %s: %s gave %d, expected %d\n", path, what, (int)s, (int)want);
    }
}

static int optional_member(const char *path, const char *key) {
    int metaspace = strstr(path, "pre_tokenizer") == path || strstr(path, "decoder") == path;
    return metaspace && strchr(path, '.') == NULL &&
           (!strcmp(key, "add_prefix_space") || !strcmp(key, "prepend_scheme") ||
            !strcmp(key, "split"));
}

static void sweep_node(sweep *w, axl_json *v, const char *path) {
    if (strstr(path, "precompiled_charsmap"))
        return; /* base64 content: formal/tokenizer */
    axl_json saved = *v;
    for (int k = AXL_JSON_NULL; k <= AXL_JSON_OBJECT; k++) {
        if (k == (int)saved.kind)
            continue;
        *v = jkind((axl_json_kind)k);
        if (k == AXL_JSON_STRING)
            *v = jstr("");
        sweep_expect(w, AXL_ERROR_MODEL, path, "kind changed");
    }
    *v = saved;
    if (saved.kind == AXL_JSON_STRING) {
        size_t n = saved.u.string.length;
        char *b = malloc(n + 2);
        memcpy(b, saved.u.string.data, n);
        b[n] = 'x';
        v->u.string.data = b;
        v->u.string.length = n + 1;
        sweep_expect(w, AXL_ERROR_MODEL, path, "string lengthened");
        if (n) {
            v->u.string.length = n - 1;
            sweep_expect(w, AXL_ERROR_MODEL, path, "string shortened");
            memcpy(b, saved.u.string.data, n);
            b[n - 1] ^= 1;
            v->u.string.length = n;
            sweep_expect(w, AXL_ERROR_MODEL, path, "string's last byte changed");
        }
        *v = saved;
        free(b);
    } else if (saved.kind == AXL_JSON_NUMBER) {
        static const double delta[] = {1, -1, 0.5};
        for (size_t i = 0; i < 3; i++) {
            v->u.number = saved.u.number + delta[i];
            sweep_expect(w, AXL_ERROR_MODEL, path, "number changed");
        }
        *v = saved;
    } else if (saved.kind == AXL_JSON_ARRAY) {
        size_t n = saved.u.array.count;
        axl_json **items = malloc((n + 1) * sizeof *items);
        axl_json extra = jkind(AXL_JSON_NULL);
        memcpy(items, saved.u.array.items, n * sizeof *items);
        items[n] = &extra;
        v->u.array.items = items;
        v->u.array.count = n + 1;
        sweep_expect(w, AXL_ERROR_MODEL, path, "array lengthened");
        if (n) {
            v->u.array.count = n - 1;
            sweep_expect(w, AXL_ERROR_MODEL, path, "array shortened");
        }
        *v = saved;
        free(items);
        char sub[256];
        for (size_t i = 0; i < n; i++) {
            snprintf(sub, sizeof sub, "%s[%zu]", path, i);
            sweep_node(w, saved.u.array.items[i], sub);
        }
    } else if (saved.kind == AXL_JSON_OBJECT) {
        size_t n = saved.u.object.count;
        axl_json_member *m = malloc((n + 1) * sizeof *m);
        axl_json extra = jkind(AXL_JSON_NULL);
        memcpy(m, saved.u.object.members, n * sizeof *m);
        m[n] = (axl_json_member){"x", 1, &extra};
        v->u.object.members = m;
        v->u.object.count = n + 1;
        sweep_expect(w, AXL_ERROR_MODEL, path, "member added");
        if (optional_member(path, "split")) { /* Metaspace: the optional members it lacks */
            static const char *const opt[] = {"add_prefix_space", "prepend_scheme", "split"};
            axl_json always = jstr("always");
            for (size_t o = 0; o < 3; o++) {
                if (axl_json_get(&saved, opt[o]))
                    continue;
                m[n].key = opt[o];
                m[n].key_length = strlen(opt[o]);
                for (int k = AXL_JSON_NULL; k <= AXL_JSON_OBJECT; k++) {
                    if (k == AXL_JSON_TRUE && o != 1)
                        continue; /* the right value: below */
                    extra = k == AXL_JSON_STRING ? jstr("") : jkind((axl_json_kind)k);
                    sweep_expect(w, AXL_ERROR_MODEL, path, "optional member of a wrong value");
                }
                extra = o == 1 ? always : jkind(AXL_JSON_TRUE);
                sweep_expect(w, AXL_OK, path, "optional member added");
                extra = o == 1 ? jkind(AXL_JSON_TRUE) : jkind(AXL_JSON_FALSE);
                sweep_expect(w, AXL_ERROR_MODEL, path, "optional member of a wrong value");
            }
            m[n] = (axl_json_member){"x", 1, &extra};
            extra = jkind(AXL_JSON_NULL);
        }
        char sub[256];
        for (size_t i = 0; i < n; i++) {
            const axl_json_member *orig = &saved.u.object.members[i];
            /* remove member i */
            for (size_t j = 0, k = 0; j < n; j++)
                if (j != i)
                    m[k++] = saved.u.object.members[j];
            v->u.object.count = n - 1;
            snprintf(sub, sizeof sub, "%s%s%.*s", path, *path ? "." : "", (int)orig->key_length,
                     orig->key);
            char key[128];
            snprintf(key, sizeof key, "%.*s", (int)orig->key_length, orig->key);
            sweep_expect(w, optional_member(path, key) ? AXL_OK : AXL_ERROR_MODEL, sub,
                         "member removed");
            /* rename member i */
            memcpy(m, saved.u.object.members, n * sizeof *m);
            m[i].key = "x";
            m[i].key_length = 1;
            v->u.object.count = n;
            sweep_expect(w, AXL_ERROR_MODEL, sub, "member renamed");
            memcpy(m, saved.u.object.members, n * sizeof *m);
        }
        *v = saved;
        free(m);
        for (size_t i = 0; i < n; i++) {
            const axl_json_member *mm = &saved.u.object.members[i];
            snprintf(sub, sizeof sub, "%s%s%.*s", path, *path ? "." : "", (int)mm->key_length,
                     mm->key);
            sweep_node(w, mm->value, sub);
        }
    }
}

static void test_layout_sweep(loaded *L) {
    static const char *const sections[] = {"added_tokens", "normalizer", "pre_tokenizer",
                                           "post_processor", "decoder"};
    sweep w = {L, 0, 0};
    for (size_t i = 0; i < 5; i++)
        sweep_node(&w, jget(L->root, sections[i]), sections[i]);
    CHECK(w.wrong == 0);
    CHECK(build_with(L) == AXL_OK);
    printf("  layout sweep: %d single deviations, %d not as expected\n", w.tried, w.wrong);
}

static void test_build_oom(loaded *L) {
    static const size_t points[] = {0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 12, 15, 20, 30};
    for (size_t i = 0; i < sizeof points / sizeof points[0]; i++) {
        counter c = {0, points[i]};
        axl_alloc ca = {&c, c_alloc, c_realloc, c_free};
        axl_arena ar;
        axl_arena_init(&ar, &ca, 1u << 20);
        axl_tokenizer *t;
        axl_status s = axl_tokenizer_build(&ar, L->root, &t);
        CHECK(s == AXL_OK || s == AXL_ERROR_OUT_OF_MEMORY);
        axl_arena_free(&ar);
    }
}

static void perf_long(const axl_tokenizer *t, const char *name) {
    static const char *para =
        "A munkáltató a munkaviszonyt felmondással megszüntetheti, ha a munkavállaló magatartása "
        "ezt indokolja. "
        "The Court held that the appellant's dismissal was contrary to Article 14 of the "
        "Constitution. "
        "Съешь же ещё этих мягких французских булок. 我能吞下玻璃而不伤身体。 नमस्ते दुनिया ";
    size_t pl = strlen(para), n = 0, cap = 64000;
    char *buf = malloc(cap);
    while (n + pl < cap)
        memcpy(buf + n, para, pl), n += pl;
    axl_token_list l;
    double best = 1e9;
    size_t count = 0;
    for (int r = 0; r < 5; r++) {
        double t0 = now();
        CHECK(axl_tokenizer_encode(t, &A, buf, n, true, 0, true, &l) == AXL_OK);
        double dt = now() - t0;
        if (dt < best)
            best = dt;
        count = l.count;
        axl_free(&A, l.tokens);
    }
    CHECK(axl_tokenizer_encode(t, &A, buf, n, true, 8192, true, &l) == AXL_OK);
    CHECK(l.count == 8192 && l.truncated && l.untruncated_count == count);
    axl_free(&A, l.tokens);
    printf("  %s: %zu bytes -> %zu tokens in %.2f ms (%.0f tokens/s)\n", name, n, count, best * 1e3,
           count / best);
    free(buf);
}

static void test_tokenizer_json(const char *path, int model) {
    printf("%s\n", path);
    loaded L;
    double t0 = now();
    CHECK(load_json(path, &A, &L) == AXL_OK);
    if (!L.root)
        return;
    double t1 = now();
    CHECK(axl_tokenizer_build(&L.arena, L.root, &L.tok) == AXL_OK);
    double t2 = now();
    if (!L.tok) {
        unload(&A, &L);
        return;
    }
    printf("  JSON parse %.0f ms, tokenizer build %.0f ms\n", (t1 - t0) * 1e3, (t2 - t1) * 1e3);
    CHECK(axl_tokenizer_vocab_size(L.tok) == 250002);
    test_fixtures(L.tok, model);
    test_offsets(L.tok);
    test_truncation(L.tok);
    test_literal(L.tok);
    test_encode_oom(L.tok);
    test_text_limits(L.tok);
    perf_long(L.tok, model == 1 ? "bge-m3" : "bge-reranker-v2-m3");
    test_malformed(&L, model);
    test_layout_sweep(&L);
    test_build_oom(&L);
    unload(&A, &L);
}

/* Both models must share the vocabulary and charsmap. */
static void test_same_vocab(const char *p1, const char *p2) {
    loaded a = {0}, b = {0};
    CHECK(load_json(p1, &A, &a) == AXL_OK && load_json(p2, &A, &b) == AXL_OK);
    if (a.root && b.root) {
        const axl_json *va = axl_json_get(axl_json_get(a.root, "model"), "vocab"),
                       *vb = axl_json_get(axl_json_get(b.root, "model"), "vocab");
        int same = va && vb && va->u.array.count == vb->u.array.count;
        for (size_t i = 0; same && i < va->u.array.count; i++) {
            const axl_json *x = va->u.array.items[i], *y = vb->u.array.items[i];
            const axl_json *xs = x->u.array.items[0], *ys = y->u.array.items[0];
            same = xs->u.string.length == ys->u.string.length &&
                   !memcmp(xs->u.string.data, ys->u.string.data, xs->u.string.length) &&
                   x->u.array.items[1]->u.number == y->u.array.items[1]->u.number;
        }
        CHECK(same);
        const axl_json
            *ca = axl_json_get(axl_json_get(a.root, "normalizer"), "normalizers")->u.array.items[0],
            *cb = axl_json_get(axl_json_get(b.root, "normalizer"), "normalizers")->u.array.items[0];
        const axl_json *sa = axl_json_get(ca, "precompiled_charsmap"),
                       *sb = axl_json_get(cb, "precompiled_charsmap");
        CHECK(sa->u.string.length == sb->u.string.length &&
              !memcmp(sa->u.string.data, sb->u.string.data, sa->u.string.length));
    }
    unload(&A, &a);
    unload(&A, &b);
}

/* ---- public model API --------------------------------------------------------- */

static int file_exists(const char *p) {
    return axl_test_exists(p);
}

/* Loading does not depend on the caller's rounding mode: the scores are
 * parsed with strtod, which follows it (2026-12-10 audit, L1). */
static void test_model_fenv(const char *dir) {
    axl_model_options o = AXL_MODEL_OPTIONS_INIT;
    o.flags = AXL_LOAD_SKIP_WEIGHT_HASH;
    axl_model *base = NULL, *down = NULL;
    CHECK(axl_model_load(dir, &o, &base) == AXL_OK);
    fenv_t saved;
    fegetenv(&saved);
    fesetround(FE_DOWNWARD);
    axl_status s = axl_model_load(dir, &o, &down);
    int mode = fegetround();
    fesetenv(&saved);
    CHECK(s == AXL_OK && mode == FE_DOWNWARD);
    if (base && down) {
        const axl_tokenizer *a = axl_model_tokenizer(base), *b = axl_model_tokenizer(down);
        uint32_t n = axl_tokenizer_vocab_size(a), differ = 0;
        for (uint32_t i = 0; i <= n; i++) { /* i == n: the unknown score */
            double x = axl_tokenizer_score(a, i), y = axl_tokenizer_score(b, i);
            differ += memcmp(&x, &y, sizeof x) != 0;
        }
        CHECK(differ == 0);
        printf("  axl_model_load under FE_DOWNWARD: %u of %u scores differ\n", differ, n + 1);
    }
    axl_model_free(base);
    axl_model_free(down);
}

static void test_model_api(const char *dir, const char *name, axl_model_kind kind, int full_hash) {
    axl_model_options o = AXL_MODEL_OPTIONS_INIT;
    if (!full_hash)
        o.flags = AXL_LOAD_SKIP_WEIGHT_HASH;
    axl_model *m = NULL;
    double t0 = now();
    axl_status s = axl_model_load(dir, &o, &m);
    double dt = now() - t0;
    CHECK(s == AXL_OK);
    if (s)
        return;
    printf("  %s: axl_model_load %.0f ms (%s)\n", name, dt * 1e3,
           full_hash ? "weights hashed" : "weight hash skipped");
    axl_model_info info;
    memset(&info, 0, sizeof info);
    info.struct_size = sizeof info;
    CHECK(axl_model_get_info(m, &info) == AXL_OK);
    CHECK(info.kind == kind && !strcmp(info.model_name, name) && info.vocab_size == 250002 &&
          info.max_positions == 8192 && strlen(info.tokenizer_sha256) == 64);
    axl_tokens *t = NULL;
    axl_string txt = {"Hello  world", 12};
    CHECK(axl_tokenize(m, txt, NULL, &t) == AXL_OK);
    CHECK(t && t->count == 4 && t->tokens[1].id == 35378 && t->tokens[2].id == 8999 &&
          !t->truncated);
    axl_tokens_free(m, t);
    axl_tokenize_options to = AXL_TOKENIZE_OPTIONS_INIT;
    to.max_tokens = 3;
    CHECK(axl_tokenize(m, txt, &to, &t) == AXL_OK && t->count == 3 && t->truncated &&
          t->untruncated_count == 4);
    axl_tokens_free(m, t);
    to.max_tokens = 8193;
    CHECK(axl_tokenize(m, txt, &to, &t) == AXL_ERROR_INVALID_ARGUMENT && t == NULL);
    to.max_tokens = 0;
    to.add_special = 0;
    CHECK(axl_tokenize(m, txt, &to, &t) == AXL_OK && t->count == 2);
    axl_tokens_free(m, t);
    to.struct_size = 4;
    CHECK(axl_tokenize(m, txt, &to, &t) == AXL_ERROR_INVALID_ARGUMENT);
    axl_model_free(m);

    /* Bad options. */
    o.api_version = 99;
    CHECK(axl_model_load(dir, &o, &m) == AXL_ERROR_INVALID_ARGUMENT && m == NULL);
    CHECK(axl_model_load("/nonexistent", NULL, &m) == AXL_ERROR_IO && m == NULL);

    /* Load-time OOM propagation at sampled allocation points. */
    static const size_t points[] = {0, 1, 2, 3, 5, 8, 13};
    for (size_t i = 0; i < sizeof points / sizeof points[0]; i++) {
        counter c = {0, points[i]};
        axl_model_options oo = AXL_MODEL_OPTIONS_INIT;
        oo.flags = AXL_LOAD_SKIP_WEIGHT_HASH;
        oo.allocator.context = &c;
        oo.allocator.allocate = c_alloc;
        oo.allocator.reallocate = c_realloc;
        oo.allocator.release = c_free;
        s = axl_model_load(dir, &oo, &m);
        CHECK(s == AXL_OK || s == AXL_ERROR_OUT_OF_MEMORY);
        axl_model_free(m);
    }
}

/* ---- the manifest ----------------------------------------------------------------- */

#ifndef _WIN32
#include <unistd.h>

/* Writes `text` with its first (or last) occurrence of `from` replaced by `to`
 * into dir/name; returns 0 when `from` was found and the file written. */
static int write_variant(const char *dir, const char *name, const char *text, const char *from,
                         const char *to, int last) {
    const char *at = strstr(text, from);
    if (!at)
        return -1;
    for (const char *nx; last && (nx = strstr(at + 1, from));)
        at = nx;
    char path[1024];
    snprintf(path, sizeof path, "%s/%s", dir, name);
    FILE *f = fopen(path, "wb");
    if (!f)
        return -1;
    fwrite(text, 1, (size_t)(at - text), f);
    fputs(to, f);
    fputs(at + strlen(from), f);
    return fclose(f);
}

/* Every manifest field is checked (the 2026-12-12 audit found no test that
 * tampered with one), and an oversized tokenizer.json is refused before it
 * is parsed. A scratch directory holds the variant manifest next to links
 * to the real files. */
static void test_manifest(const char *dir) {
    char tmp[] = "/tmp/axl-manifest-XXXXXX", src[1024], dst[1100];
    if (!mkdtemp(tmp)) {
        fprintf(stderr, "test_manifest: cannot create a directory\n");
        failures++;
        return;
    }
    snprintf(src, sizeof src, "%s/axl-manifest.json", dir);
    uint8_t *text = NULL;
    size_t n;
    CHECK(axl_read_file(&A, src, 1u << 20, &text, &n) == AXL_OK);
    const char *links[] = {"model.safetensors", "tokenizer.json"};
    for (int i = 0; i < 2; i++) {
        snprintf(src, sizeof src, "%s/%s", dir, links[i]);
        snprintf(dst, sizeof dst, "%s/%s", tmp, links[i]);
        CHECK(symlink(src, dst) == 0);
    }

    static const struct {
        const char *from, *to;
        int last;
    } cases[] = {
        {"\"axl-rose-artefact/1\"", "\"axl-rose-artefact/2\"", 0},
        {"\"model\": \"bge-m3\"", "\"model\": \"bge-m4\"", 0},
        {"\"model\": \"bge-m3\"", "\"model\": \"bge-reranker-v2-m3\"", 0}, /* weights' metadata */
        {"\"model.safetensors\": \"7", "\"model.safetensors\": \"G", 0},
        {"\"model.safetensors\": \"7", "\"model.safetensors\": \"76", 0}, /* 65 digits */
        {"\"tokenizer.json\": \"2", "\"tokenizer.json\": \"3", 1},        /* hash mismatch */
        {"\"tokenizer.json\": \"2", "\"tokenizer.json\": \"A", 1},        /* not lower-case hex */
        {"\"dtype\": \"F32\"", "\"dtype\": \"F16\"", 0},
        {"\"tensors\": 391", "\"tensors\": 390", 0},
        {"\"tensors\": 391", "\"tensorz\": 391", 0},
        {"\"layers\": 24", "\"layers\": 25", 0},
        {"\"hidden\": 1024", "\"hidden\": 1024.5", 0},
        {"\"heads\": 16", "\"head\": 16", 0},
        {"\"intermediate\": 4096", "\"intermediate\": 4095", 0},
        {"\"vocab\": 250002", "\"vocab\": 250003", 0},
        {"\"positions\": 8194", "\"positions\": 8194, \"extra\": 1", 0},
        {"\"geometry\": {", "\"geometry\": [], \"g\": {", 0},
    };

    axl_model_options o = AXL_MODEL_OPTIONS_INIT;
    o.flags = AXL_LOAD_SKIP_WEIGHT_HASH;
    axl_model *m = NULL;
    if (text) {
        /* The unmodified manifest loads from the scratch directory. */
        CHECK(write_variant(tmp, "axl-manifest.json", (const char *)text, "{", "{", 0) == 0);
        CHECK(axl_model_load(tmp, &o, &m) == AXL_OK);
        axl_model_free(m);
        int refused = 0;
        for (size_t i = 0; i < sizeof cases / sizeof cases[0]; i++) {
            m = NULL;
            CHECK(write_variant(tmp, "axl-manifest.json", (const char *)text, cases[i].from,
                                cases[i].to, cases[i].last) == 0);
            axl_status s = axl_model_load(tmp, &o, &m);
            if (s != AXL_ERROR_MODEL || m)
                fprintf(stderr, "manifest variant %zu (%s -> %s) loaded\n", i, cases[i].from,
                        cases[i].to);
            CHECK(s == AXL_ERROR_MODEL && !m);
            refused += s == AXL_ERROR_MODEL;
            axl_model_free(m);
        }
        printf("  manifest: %d of %zu tampered variants refused\n", refused,
               sizeof cases / sizeof cases[0]);
        /* A tokenizer.json one byte over 24 MiB fails before it is parsed. */
        CHECK(write_variant(tmp, "axl-manifest.json", (const char *)text, "{", "{", 0) == 0);
        snprintf(dst, sizeof dst, "%s/tokenizer.json", tmp);
        unlink(dst);
        FILE *f = fopen(dst, "wb");
        CHECK(f != NULL);
        if (f) {
            for (size_t i = 0; i < (24u << 20) + 1; i++)
                fputc(' ', f);
            fclose(f);
            m = NULL;
            CHECK(axl_model_load(tmp, &o, &m) == AXL_ERROR_MODEL && !m &&
                  strstr(axl_last_error(), "limit"));
        }
        unlink(dst);
    }
    snprintf(dst, sizeof dst, "%s/axl-manifest.json", tmp);
    unlink(dst);
    snprintf(dst, sizeof dst, "%s/model.safetensors", tmp);
    unlink(dst);
    snprintf(dst, sizeof dst, "%s/tokenizer.json", tmp);
    unlink(dst);
    rmdir(tmp);
    axl_free(&A, text);
}
#else
static void test_manifest(const char *dir) {
    (void)dir; /* needs symbolic links; covered on POSIX */
}
#endif

/* ---- differential comparison ----------------------------------------------------- */

static int ids_equal_json(const axl_json *ids, const axl_token *t, size_t n) {
    if (!ids || ids->kind != AXL_JSON_ARRAY || ids->u.array.count != n)
        return 0;
    for (size_t i = 0; i < n; i++) {
        uint64_t v;
        if (!axl_json_u64(ids->u.array.items[i], &v) || v != t[i].id)
            return 0;
    }
    return 1;
}

static void json_escape(FILE *f, const char *s, size_t n) {
    fputc('"', f);
    for (size_t i = 0; i < n; i++) {
        unsigned char c = (unsigned char)s[i];
        if (c == '"' || c == '\\')
            fprintf(f, "\\%c", c);
        else if (c < 0x20)
            fprintf(f, "\\u%04x", c);
        else
            fputc(c, f);
    }
    fputc('"', f);
}

static int run_refs(const char *src, const char *refs, const char *diff_path, int max_report) {
    axl_model *model = NULL;
    loaded L;
    memset(&L, 0, sizeof L);
    char *mpath = axl_path_join(&A, src, "model.safetensors");
    int use_api = file_exists(mpath);
    axl_free(&A, mpath);
    double t0 = now();
    if (use_api) {
        axl_model_options o = AXL_MODEL_OPTIONS_INIT;
        o.flags = AXL_LOAD_SKIP_WEIGHT_HASH;
        if (axl_model_load(src, &o, &model)) {
            fprintf(stderr, "load failed: %s\n", axl_last_error());
            return 2;
        }
    }
    {
        /* The pair encoder is internal: build a tokenizer from tokenizer.json too. */
        char *tj = use_api ? axl_path_join(&A, src, "tokenizer.json") : NULL;
        if (load_json(tj ? tj : src, &A, &L) || axl_tokenizer_build(&L.arena, L.root, &L.tok)) {
            fprintf(stderr, "tokenizer load failed: %s\n", axl_last_error());
            return 2;
        }
        axl_free(&A, tj);
        axl_arena_free(&L.json_arena);
        axl_free(&A, L.buf);
        L.buf = NULL;
    }
    double load_s = now() - t0;
    axl_mapping f;
    if (axl_map_file(refs, &f)) {
        fprintf(stderr, "%s\n", axl_last_error());
        return 2;
    }
    FILE *diffs = diff_path ? fopen(diff_path, "wb") : NULL;
    size_t gate = 0, gate_ok = 0, lit = 0, lit_ok = 0, lit_vs_split = 0, lit_ctrl = 0, trunc_ok = 0,
           trunc = 0;
    size_t off_tok = 0, off_tok_ok = 0, off_rec = 0, off_rec_ok = 0, total_tokens = 0, reported = 0;
    size_t off_bucket[4] = {0}; /* begin differs only, end differs only, both, ... */
    double enc_s = 0, worst = 0;
    size_t worst_tokens = 0;
    const char *p = (const char *)f.data, *end = p + f.size;
    while (p < end) {
        const char *nl = memchr(p, '\n', (size_t)(end - p));
        size_t len = nl ? (size_t)(nl - p) : (size_t)(end - p);
        axl_arena ar;
        axl_arena_init(&ar, &A, 1u << 16);
        axl_json *r;
        if (len && axl_json_parse(&ar, p, len, "refs", &r) == AXL_OK) {
            const axl_json *text = axl_json_get(r, "text"), *ids = axl_json_get(r, "ids"),
                           *offs = axl_json_get(r, "offsets"), *pair = axl_json_get(r, "pair"),
                           *id = axl_json_get(r, "id"), *mt = axl_json_get(r, "max_tokens"),
                           *untr = axl_json_get(r, "untruncated");
            int is_lit = axl_json_get(r, "literal") != NULL;
            uint64_t max = 0, un = 0;
            if (mt)
                axl_json_u64(mt, &max);
            if (untr)
                axl_json_u64(untr, &un);
            const axl_token *tk = NULL;
            size_t n = 0, untrunc = 0;
            uint32_t truncated = 0;
            axl_tokens *at = NULL;
            axl_token_list tl = {0};
            double e0 = now();
            axl_status st;
            if (pair) {
                st = axl_tokenizer_encode_pair(L.tok, &A, text->u.string.data,
                                               text->u.string.length, pair->u.string.data,
                                               pair->u.string.length, (uint32_t)max, &tl);
                tk = tl.tokens, n = tl.count, untrunc = tl.untruncated_count,
                truncated = tl.truncated;
            } else if (model && (mt || ids->u.array.count <= 8192)) {
                /* Public API (bounded by the 8192-token model maximum). */
                axl_tokenize_options o = AXL_TOKENIZE_OPTIONS_INIT;
                o.max_tokens = (uint32_t)max;
                axl_string s = {text->u.string.data, text->u.string.length};
                st = axl_tokenize(model, s, &o, &at);
                if (!st)
                    tk = at->tokens, n = at->count, untrunc = at->untruncated_count,
                    truncated = at->truncated;
            } else {
                /* Internal encoder: references longer than the model maximum are
                 * untruncated HF tokenizations, compared without a limit. */
                st = axl_tokenizer_encode(L.tok, &A, text->u.string.data, text->u.string.length,
                                          true, (uint32_t)max, true, &tl);
                tk = tl.tokens, n = tl.count, untrunc = tl.untruncated_count,
                truncated = tl.truncated;
            }
            double dt = now() - e0;
            enc_s += dt;
            total_tokens += n;
            if (dt > worst)
                worst = dt, worst_tokens = n;
            int ok = st == AXL_OK && ids_equal_json(ids, tk, n);
            if (ok && mt) {
                trunc++;
                int tok_ok = untrunc == un && truncated == (uint32_t)(un > n);
                trunc_ok += tok_ok;
                ok = tok_ok;
            }
            if (is_lit) {
                lit++;
                lit_ok += ok;
                lit_vs_split += !ids_equal_json(axl_json_get(r, "ids_hf_split"), tk, n);
                for (size_t i = 1; st == AXL_OK && i + 1 < n; i++) {
                    uint32_t v = tk[i].id;
                    if (!pair && (v == 0 || v == 1 || v == 2 || v == 250001))
                        lit_ctrl++;
                }
            } else {
                gate++;
                gate_ok += ok;
            }
            if (!ok && reported < (size_t)max_report) {
                reported++;
                fprintf(stderr, "MISMATCH %.*s (status %u): ours", (int)id->u.string.length,
                        id->u.string.data, st);
                for (size_t i = 0; i < n && i < 40; i++)
                    fprintf(stderr, " %u", tk[i].id);
                fprintf(stderr, "\n");
            }
            /* Offsets (secondary): content tokens of id-exact single records. */
            if (ok && !pair && offs && offs->kind == AXL_JSON_ARRAY && offs->u.array.count == n) {
                int all = 1;
                for (size_t i = 1; i + 1 < n; i++) {
                    const axl_json *o = offs->u.array.items[i];
                    uint64_t b = 0, e = 0;
                    axl_json_u64(o->u.array.items[0], &b);
                    axl_json_u64(o->u.array.items[1], &e);
                    int good = b == tk[i].begin && e == tk[i].end;
                    off_tok++;
                    off_tok_ok += good;
                    if (!good) {
                        all = 0;
                        off_bucket[(b != tk[i].begin) + 2 * (e != tk[i].end) - 1]++;
                        if (diffs) {
                            const char *tx = text->u.string.data;
                            size_t tlen = text->u.string.length;
                            fprintf(diffs, "{\"id\":");
                            json_escape(diffs, id->u.string.data, id->u.string.length);
                            fprintf(diffs,
                                    ",\"i\":%zu,\"token\":%u,\"ours\":[%u,%u],\"hf\":[%llu,%llu],"
                                    "\"ours_text\":",
                                    i, tk[i].id, tk[i].begin, tk[i].end, (unsigned long long)b,
                                    (unsigned long long)e);
                            json_escape(diffs, tx + tk[i].begin, tk[i].end - tk[i].begin);
                            fprintf(diffs, ",\"hf_text\":");
                            if (b <= e && e <= tlen)
                                json_escape(diffs, tx + b, (size_t)(e - b));
                            else
                                fprintf(diffs, "null");
                            fprintf(diffs, "}\n");
                        }
                    }
                }
                off_rec++;
                off_rec_ok += all;
            }
            if (at)
                axl_tokens_free(model, at);
            axl_free(&A, tl.tokens);
        } else if (len) {
            fprintf(stderr, "bad reference line: %s\n", axl_last_error());
            failures++;
        }
        axl_arena_free(&ar);
        p += len + 1;
    }
    axl_unmap(&f);
    if (diffs)
        fclose(diffs);
    printf("{\"refs\":\"%s\",\"load_ms\":%.0f,\"gate_exact\":%zu,\"gate_total\":%zu,"
           "\"truncation_exact\":%zu,\"truncation_total\":%zu,"
           "\"literal_exact\":%zu,\"literal_total\":%zu,\"literal_differs_from_hf_split\":%zu,"
           "\"control_ids_from_text\":%zu,\"offset_tokens_agree\":%zu,\"offset_tokens\":%zu,"
           "\"offset_records_agree\":%zu,\"offset_records\":%zu,\"offset_diff_begin\":%zu,"
           "\"offset_diff_end\":%zu,\"offset_diff_both\":%zu,\"tokens\":%zu,\"encode_s\":%.3f,"
           "\"tokens_per_s\":%.0f,\"slowest_ms\":%.2f,\"slowest_tokens\":%zu}\n",
           refs, load_s * 1e3, gate_ok, gate, trunc_ok, trunc, lit_ok, lit, lit_vs_split, lit_ctrl,
           off_tok_ok, off_tok, off_rec_ok, off_rec, off_bucket[0], off_bucket[1], off_bucket[2],
           total_tokens, enc_s, total_tokens / (enc_s > 0 ? enc_s : 1), worst * 1e3, worst_tokens);
    axl_model_free(model);
    axl_arena_free(&L.arena);
    return gate_ok == gate && lit_ok == lit && lit_ctrl == 0 && !failures ? 0 : 1;
}

int main(int argc, char **argv) {
    axl_alloc_init(&A, NULL);
    if (argc >= 4 && !strcmp(argv[1], "--refs")) {
        const char *diffs = NULL;
        int max_report = 20;
        for (int i = 4; i + 1 < argc; i += 2) {
            if (!strcmp(argv[i], "--offset-diffs"))
                diffs = argv[i + 1];
            else if (!strcmp(argv[i], "--max-report"))
                max_report = atoi(argv[i + 1]);
        }
        return run_refs(argv[2], argv[3], diffs, max_report);
    }
    if (argc >= 3 && !strcmp(argv[1], "--tokenizer-json")) {
        for (int i = 2; i < argc; i++)
            test_tokenizer_json(argv[i], strstr(argv[i], "reranker") ? 2 : 1);
        if (argc == 4)
            test_same_vocab(argv[2], argv[3]);
    } else if (argc > 1) {
        char *d1 = axl_path_join(&A, argv[1], "bge-m3"),
             *d2 = axl_path_join(&A, argv[1], "bge-reranker-v2-m3");
        char *t1 = axl_path_join(&A, d1, "tokenizer.json"),
             *t2 = axl_path_join(&A, d2, "tokenizer.json");
        test_tokenizer_json(t1, 1);
        test_tokenizer_json(t2, 2);
        test_same_vocab(t1, t2);
        char *w1 = axl_path_join(&A, d1, "model.safetensors");
        if (file_exists(w1)) {
            test_model_api(d1, "bge-m3", AXL_MODEL_BGE_M3, getenv("AXL_FULL_HASH") != NULL);
            test_model_api(d2, "bge-reranker-v2-m3", AXL_MODEL_BGE_RERANKER_V2_M3, 0);
            test_model_fenv(d1);
            test_manifest(d1);
        }
        axl_free(&A, w1);
        axl_free(&A, d1);
        axl_free(&A, d2);
        axl_free(&A, t1);
        axl_free(&A, t2);
    } else {
        printf("test_tokenizer: no artefacts given, skipped\n");
        return 0;
    }
    if (failures) {
        fprintf(stderr, "%d failure(s)\n", failures);
        return 1;
    }
    printf("test_tokenizer: ok\n");
    return 0;
}
