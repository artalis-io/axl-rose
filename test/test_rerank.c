/*
 * M2 reranker qualification against golden fixtures (tools/golden_rerank.py).
 *
 *   test_rerank ARTEFACTS_DIR GOLDEN_DIR(bge-reranker-v2-m3) [--long]
 *
 * For every case: token ids equal the golden ids (both truncation policies),
 * the truncation flag matches, and the logit is within 1e-3 of the FP32
 * reference (error against float64 is reported too). Also checks bit-identical
 * results for serial and pool sessions, batch consistency, model-kind checks
 * and argument validation.
 */
#define _POSIX_C_SOURCE 200809L
#include <math.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#include "axl.h"
#include "encoder.h" /* axl_model_tokenizer */
#include "internal.h"
#include "test_exec.h"

static int failures;
#define CHECK(c, ...)                                                                              \
    do {                                                                                           \
        if (!(c)) {                                                                                \
            fprintf(stderr, "FAIL %s:%d: ", __FILE__, __LINE__);                                   \
            fprintf(stderr, __VA_ARGS__);                                                          \
            fprintf(stderr, " [%s]\n", axl_last_error());                                          \
            failures++;                                                                            \
        }                                                                                          \
    } while (0)

static axl_alloc A;

/* Expected ids for the passage policy, from public tokenization (independent of session.c). */
static size_t passage_policy_ids(const axl_model *m, const char *q, const char *p,
                                 uint32_t max_tokens, uint32_t max_query, uint32_t *out) {
    axl_tokenize_options to = AXL_TOKENIZE_OPTIONS_INIT;
    to.add_special = 0;
    axl_tokens *qt = NULL, *pt = NULL;
    axl_string qs = {q, strlen(q)}, ps = {p, strlen(p)};
    if (axl_tokenize(m, qs, &to, &qt) || axl_tokenize(m, ps, &to, &pt))
        return 0;
    size_t qn = qt->count < max_query ? qt->count : max_query, room = max_tokens - 4 - qn;
    size_t pn = pt->count < room ? pt->count : room, k = 0;
    out[k++] = 0;
    for (size_t i = 0; i < qn; i++)
        out[k++] = qt->tokens[i].id;
    out[k++] = 2;
    out[k++] = 2;
    for (size_t i = 0; i < pn; i++)
        out[k++] = pt->tokens[i].id;
    out[k++] = 2;
    axl_tokens_free(m, qt);
    axl_tokens_free(m, pt);
    return k;
}

int main(int argc, char **argv) {
    if (argc < 3) {
        fprintf(stderr, "usage: test_rerank ARTEFACTS_DIR GOLDEN_DIR [--long]\n");
        return 2;
    }
    int want_long = argc > 3 && !strcmp(argv[3], "--long");
    axl_alloc_init(&A, NULL);
    char path[1024];
    snprintf(path, sizeof path, "%s/bge-reranker-v2-m3", argv[1]);
    axl_model_options mo = AXL_MODEL_OPTIONS_INIT;
    mo.flags = AXL_LOAD_SKIP_WEIGHT_HASH;
    axl_model *m = NULL;
    if (axl_model_load(path, &mo, &m)) {
        fprintf(stderr, "load: %s\n", axl_last_error());
        return 1;
    }
    axl_session *pool = NULL, *serial = NULL;
    axl_session_options so = AXL_SESSION_OPTIONS_INIT;
    CHECK(axl_session_create(m, &so, &serial) == AXL_OK, "serial session");
    so.mode = AXL_EXEC_POOL;
    so.threads = 8;
    CHECK(axl_session_create(m, &so, &pool) == AXL_OK, "pool session");

    snprintf(path, sizeof path, "%s/cases.jsonl", argv[2]);
    uint8_t *buf;
    size_t len;
    if (axl_read_file(&A, path, 64u << 20, &buf, &len)) {
        fprintf(stderr, "%s\n", axl_last_error());
        return 1;
    }
    uint32_t *ids = malloc(8192 * sizeof *ids);
    double worst32 = 0, worst64 = 0;
    const char *p = (const char *)buf, *end = p + len;
    while (p < end) {
        const char *nl = memchr(p, '\n', (size_t)(end - p));
        size_t ln = nl ? (size_t)(nl - p) : (size_t)(end - p);
        if (!ln) {
            p++;
            continue;
        }
        axl_arena ar;
        axl_arena_init(&ar, &A, 1 << 16);
        axl_json *c;
        CHECK(axl_json_parse(&ar, p, ln, "case", &c) == AXL_OK, "parse case");
        const char *name = axl_json_get(c, "name")->u.string.data;
        const axl_json *q = axl_json_get(c, "query"), *ps = axl_json_get(c, "passage"),
                       *gid = axl_json_get(c, "ids");
        uint64_t mt, mq, tr;
        axl_json_u64(axl_json_get(c, "max_tokens"), &mt);
        axl_json_u64(axl_json_get(c, "max_query_tokens"), &mq);
        axl_json_u64(axl_json_get(c, "truncated"), &tr);
        int lf = axl_json_is_string(axl_json_get(c, "policy"), "longest_first");
        if (mt > 2048 && !want_long) {
            axl_arena_free(&ar);
            p += ln + 1;
            continue;
        }
        /* ids */
        size_t n = 0;
        if (lf) {
            axl_token_list tl = {0};
            CHECK(axl_tokenizer_encode_pair(axl_model_tokenizer(m), &A, q->u.string.data,
                                            q->u.string.length, ps->u.string.data,
                                            ps->u.string.length, (uint32_t)mt, &tl) == AXL_OK,
                  "%s: pair encode", name);
            n = tl.count;
            for (size_t i = 0; i < n; i++)
                ids[i] = tl.tokens[i].id;
            axl_free(&A, tl.tokens);
        } else
            n = passage_policy_ids(m, q->u.string.data, ps->u.string.data, (uint32_t)mt,
                                   (uint32_t)mq, ids);
        int ids_ok = n == gid->u.array.count;
        for (size_t i = 0; ids_ok && i < n; i++) {
            uint64_t v;
            axl_json_u64(gid->u.array.items[i], &v);
            ids_ok = ids[i] == v;
        }
        CHECK(ids_ok, "%s: pair ids differ from golden (%zu vs %zu)", name, n, gid->u.array.count);

        /* score through the public API */
        axl_rerank_options ro = AXL_RERANK_OPTIONS_INIT;
        ro.max_tokens = (uint32_t)mt;
        ro.max_query_tokens = (uint32_t)mq;
        ro.truncation = lf ? AXL_TRUNCATE_LONGEST_FIRST : AXL_TRUNCATE_PASSAGE;
        axl_string qs = {q->u.string.data, q->u.string.length},
                   pss = {ps->u.string.data, ps->u.string.length};
        float sp = 0, ss = 0;
        uint32_t tp = 9;
        CHECK(axl_rerank(pool, qs, &pss, 1, &ro, &sp, &tp) == AXL_OK, "%s: rerank", name);
        if (n <= 256) {
            CHECK(axl_rerank(serial, qs, &pss, 1, &ro, &ss, NULL) == AXL_OK, "%s: serial rerank",
                  name);
            CHECK(!memcmp(&sp, &ss, sizeof sp), "%s: serial and pool scores differ", name);
        }
        double g32 = axl_json_get(c, "logit_f32")->u.number,
               g64 = axl_json_get(c, "logit_f64")->u.number;
        double e32 = fabs(sp - g32), e64 = fabs(sp - g64);
        if (e32 > worst32)
            worst32 = e32;
        if (e64 > worst64)
            worst64 = e64;
        CHECK(e32 <= 1e-3, "%s: logit %.6f vs reference %.6f", name, sp, g32);
        CHECK(tp == tr, "%s: truncated flag %u, golden %llu", name, tp, (unsigned long long)tr);
        printf("%-22s %5zu tokens  %-13s logit %+.6f  |d f32| %.1e  |d f64| %.1e%s\n", name, n,
               lf ? "longest_first" : "passage", sp, e32, e64, tp ? "  truncated" : "");
        axl_arena_free(&ar);
        p += ln + 1;
    }

    /* batch: one call over several passages equals single calls */
    {
        const char *qtext = "Mikor kezdődhet a felmondási idő?";
        axl_string q = {qtext, strlen(qtext)};
        const char *texts[3] = {"A felmondási idő harminc nap.", "Az apixabán adagja.", ""};
        axl_string ps[3];
        for (int i = 0; i < 3; i++)
            ps[i] = (axl_string){texts[i], strlen(texts[i])};
        float batch[3], one;
        CHECK(axl_rerank(pool, q, ps, 3, NULL, batch, NULL) == AXL_OK, "batch rerank");
        for (int i = 0; i < 3; i++) {
            CHECK(axl_rerank(pool, q, &ps[i], 1, NULL, &one, NULL) == AXL_OK, "single rerank");
            CHECK(!memcmp(&one, &batch[i], sizeof one), "batch result %d differs from single call",
                  i);
        }
        CHECK(batch[0] > batch[1], "relevant passage should outscore an unrelated one");
    }

    /* Caller executor on the rerank path, and independence from the caller's
     * floating-point environment: serial, pool and caller sessions give the
     * same bits, also with rounding upward and flush-to-zero on the caller. */
    {
        axl_session *caller = NULL;
        axl_session_options co = AXL_SESSION_OPTIONS_INIT;
        co.mode = AXL_EXEC_CALLER;
        co.parallel_for = caller_for;
        co.executor_context = (void *)(uintptr_t)5;
        CHECK(axl_session_create(m, &co, &caller) == AXL_OK, "caller session");
        const char *qtext = "Mikor kezdődhet a felmondási idő?";
        const char *texts[3] = {"A felmondási idő a felmondás közlését követő napon kezdődik.",
                                "Az apixabán adagja napi kétszer 5 mg.", "-"};
        axl_string q = {qtext, strlen(qtext)}, ps[3];
        for (int i = 0; i < 3; i++)
            ps[i] = (axl_string){texts[i], strlen(texts[i])};
        float ref[3], sc[3][3];
        CHECK(axl_rerank(serial, q, ps, 3, NULL, ref, NULL) == AXL_OK, "serial rerank");
        caller_calls = 0;
        CHECK(axl_rerank(caller, q, ps, 3, NULL, sc[0], NULL) == AXL_OK, "caller rerank");
        CHECK(caller_calls > 0, "caller executor was never used");
        CHECK(!memcmp(ref, sc[0], sizeof ref), "caller executor scores differ from serial");
        perturb_fpenv();
        axl_status s0 = axl_rerank(serial, q, ps, 3, NULL, sc[0], NULL),
                   s1 = axl_rerank(pool, q, ps, 3, NULL, sc[1], NULL),
                   s2 = axl_rerank(caller, q, ps, 3, NULL, sc[2], NULL);
        int restored = fpenv_perturbed() && test_worker_restored;
        reset_fpenv();
        CHECK(!s0 && !s1 && !s2, "rerank under a perturbed environment");
        CHECK(restored, "caller's floating-point environment not restored");
        for (int k = 0; k < 3; k++)
            CHECK(!memcmp(ref, sc[k], sizeof ref),
                  "scores depend on the caller's floating-point environment (session %d)", k);
        axl_session_free(caller);
    }

    /* validation */
    {
        axl_string q = {"x", 1}, ps = {"y", 1};
        float sc = 1;
        axl_rerank_options ro = AXL_RERANK_OPTIONS_INIT;
        ro.max_tokens = 5;
        CHECK(axl_rerank(pool, q, &ps, 1, &ro, &sc, NULL) == AXL_ERROR_INVALID_ARGUMENT,
              "max_tokens 5 rejected");
        ro.max_tokens = 64;
        ro.max_query_tokens = 60;
        CHECK(axl_rerank(pool, q, &ps, 1, &ro, &sc, NULL) == AXL_ERROR_INVALID_ARGUMENT,
              "max_query_tokens > max_tokens-5 rejected");
        ro.max_query_tokens = 0;
        ro.truncation = 7;
        CHECK(axl_rerank(pool, q, &ps, 1, &ro, &sc, NULL) == AXL_ERROR_INVALID_ARGUMENT,
              "unknown policy rejected");
        axl_string bad = {"\xff", 1};
        CHECK(axl_rerank(pool, q, &bad, 1, NULL, &sc, NULL) != AXL_OK && sc == 0,
              "invalid UTF-8 rejected, score 0");
        axl_embedding *e = (axl_embedding *)1;
        CHECK(axl_embed(pool, &q, 1, NULL, &e) == AXL_ERROR_INVALID_ARGUMENT && !e,
              "embed on reranker rejected");
        /* Defaults fit a small session: 64 tokens, query budget 59. */
        axl_session_options small_opts = AXL_SESSION_OPTIONS_INIT;
        small_opts.max_tokens = 64;
        axl_session *small = NULL;
        CHECK(axl_session_create(m, &small_opts, &small) == AXL_OK, "64-token session");
        if (small) {
            axl_string lq = {"Mikor kell a felmondási időt számolni?", 0},
                       lp = {"A felmondási idő a felmondás közlését követő napon kezdődik, "
                             "és legalább harminc nap.",
                             0};
            lq.length = strlen(lq.data);
            lp.length = strlen(lp.data);
            float d = 0, x = 1;
            uint32_t td = 9, tx = 9;
            CHECK(axl_rerank(small, lq, &lp, 1, NULL, &d, &td) == AXL_OK,
                  "NULL options on a 64-token session");
            ro = (axl_rerank_options)AXL_RERANK_OPTIONS_INIT;
            ro.max_tokens = 64;
            ro.max_query_tokens = 59;
            CHECK(axl_rerank(small, lq, &lp, 1, &ro, &x, &tx) == AXL_OK && d == x && td == tx,
                  "defaults equal max_tokens 64, max_query_tokens 59");
            axl_session_free(small);
        }
    }
    printf("worst |d| vs FP32 reference %.2e, vs float64 %.2e\n", worst32, worst64);
    free(ids);
    axl_free(&A, buf);
    axl_session_free(pool);
    axl_session_free(serial);
    axl_model_free(m);
    if (failures) {
        fprintf(stderr, "%d failure(s)\n", failures);
        return 1;
    }
    printf("test_rerank: ok\n");
    return 0;
}
