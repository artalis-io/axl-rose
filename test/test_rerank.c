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

#include "xlm.h"
#include "encoder.h" /* xlm_model_tokenizer */
#include "internal.h"
#include "test_exec.h"

static int failures;
#define CHECK(c, ...)                                                                              \
    do {                                                                                           \
        if (!(c)) {                                                                                \
            fprintf(stderr, "FAIL %s:%d: ", __FILE__, __LINE__);                                   \
            fprintf(stderr, __VA_ARGS__);                                                          \
            fprintf(stderr, " [%s]\n", xlm_last_error());                                          \
            failures++;                                                                            \
        }                                                                                          \
    } while (0)

static xlm_alloc A;

/* Expected ids for the passage policy, from public tokenization (independent of session.c). */
static size_t passage_policy_ids(const xlm_model *m, const char *q, const char *p,
                                 uint32_t max_tokens, uint32_t max_query, uint32_t *out) {
    xlm_tokenize_options to = XLM_TOKENIZE_OPTIONS_INIT;
    to.add_special = 0;
    xlm_tokens *qt = NULL, *pt = NULL;
    xlm_string qs = {q, strlen(q)}, ps = {p, strlen(p)};
    if (xlm_tokenize(m, qs, &to, &qt) || xlm_tokenize(m, ps, &to, &pt))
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
    xlm_tokens_free(m, qt);
    xlm_tokens_free(m, pt);
    return k;
}

/* Digest of the reranker's logits on the golden cases of up to 2,048 tokens,
 * as test_api's model digest: every CI model job must print this value. */
#define XLM_RERANK_DIGEST UINT64_C(0x971254920766a9d4)

/* A caller executor that, once the first batch has scored, calls xlm_rerank
 * again on the same session with the running call's own output arrays. */
typedef struct {
    xlm_session *session;
    xlm_string query;
    const xlm_string *passages;
    size_t n;
    float *scores;
    uint32_t *truncated;
    int entered;
    xlm_status inner;
} reenter_state;

static void reenter_for(void *context, size_t n, xlm_task_fn fn, void *arg) {
    reenter_state *r = context;
    if (!r->entered && r->scores[0] != 0) {
        r->entered = 1;
        r->inner =
            xlm_rerank(r->session, r->query, r->passages, r->n, NULL, r->scores, r->truncated);
    }
    fn(arg, 0, n);
}

int main(int argc, char **argv) {
    if (argc < 3) {
        fprintf(stderr, "usage: test_rerank ARTEFACTS_DIR GOLDEN_DIR [--long]\n");
        return 2;
    }
    int want_long = argc > 3 && !strcmp(argv[3], "--long");
    xlm_alloc_init(&A, NULL);
    char path[1024];
    snprintf(path, sizeof path, "%s/bge-reranker-v2-m3", argv[1]);
    xlm_model_options mo = XLM_MODEL_OPTIONS_INIT;
    mo.flags = XLM_LOAD_SKIP_WEIGHT_HASH;
    xlm_model *m = NULL;
    if (xlm_model_load(path, &mo, &m)) {
        fprintf(stderr, "load: %s\n", xlm_last_error());
        return 1;
    }
    xlm_session *pool = NULL, *serial = NULL;
    xlm_session_options so = XLM_SESSION_OPTIONS_INIT;
    CHECK(xlm_session_create(m, &so, &serial) == XLM_OK, "serial session");
    so.mode = XLM_EXEC_POOL;
    so.threads = 8;
    CHECK(xlm_session_create(m, &so, &pool) == XLM_OK, "pool session");

    snprintf(path, sizeof path, "%s/cases.jsonl", argv[2]);
    uint8_t *buf;
    size_t len;
    if (xlm_read_file(&A, path, 64u << 20, &buf, &len)) {
        fprintf(stderr, "%s\n", xlm_last_error());
        return 1;
    }
    uint32_t *ids = malloc(8192 * sizeof *ids);
    double worst32 = 0, worst64 = 0;
    uint64_t digest = UINT64_C(0xcbf29ce484222325);
    const char *p = (const char *)buf, *end = p + len;
    while (p < end) {
        const char *nl = memchr(p, '\n', (size_t)(end - p));
        size_t ln = nl ? (size_t)(nl - p) : (size_t)(end - p);
        if (!ln) {
            p++;
            continue;
        }
        xlm_arena ar;
        xlm_arena_init(&ar, &A, 1 << 16);
        xlm_json *c;
        CHECK(xlm_json_parse(&ar, p, ln, "case", &c) == XLM_OK, "parse case");
        const char *name = xlm_json_get(c, "name")->u.string.data;
        const xlm_json *q = xlm_json_get(c, "query"), *ps = xlm_json_get(c, "passage"),
                       *gid = xlm_json_get(c, "ids");
        uint64_t mt, mq, tr;
        xlm_json_u64(xlm_json_get(c, "max_tokens"), &mt);
        xlm_json_u64(xlm_json_get(c, "max_query_tokens"), &mq);
        xlm_json_u64(xlm_json_get(c, "truncated"), &tr);
        int lf = xlm_json_is_string(xlm_json_get(c, "policy"), "longest_first");
        if (mt > 2048 && !want_long) {
            xlm_arena_free(&ar);
            p += ln + 1;
            continue;
        }
        /* ids */
        size_t n = 0;
        if (lf) {
            xlm_token_list tl = {0};
            CHECK(xlm_tokenizer_encode_pair(xlm_model_tokenizer(m), &A, q->u.string.data,
                                            q->u.string.length, ps->u.string.data,
                                            ps->u.string.length, (uint32_t)mt, &tl) == XLM_OK,
                  "%s: pair encode", name);
            n = tl.count;
            for (size_t i = 0; i < n; i++)
                ids[i] = tl.tokens[i].id;
            xlm_free(&A, tl.tokens);
        } else
            n = passage_policy_ids(m, q->u.string.data, ps->u.string.data, (uint32_t)mt,
                                   (uint32_t)mq, ids);
        int ids_ok = n == gid->u.array.count;
        for (size_t i = 0; ids_ok && i < n; i++) {
            uint64_t v;
            xlm_json_u64(gid->u.array.items[i], &v);
            ids_ok = ids[i] == v;
        }
        CHECK(ids_ok, "%s: pair ids differ from golden (%zu vs %zu)", name, n, gid->u.array.count);

        /* score through the public API */
        xlm_rerank_options ro = XLM_RERANK_OPTIONS_INIT;
        ro.max_tokens = (uint32_t)mt;
        ro.max_query_tokens = (uint32_t)mq;
        ro.truncation = lf ? XLM_TRUNCATE_LONGEST_FIRST : XLM_TRUNCATE_PASSAGE;
        xlm_string qs = {q->u.string.data, q->u.string.length},
                   pss = {ps->u.string.data, ps->u.string.length};
        float sp = 0, ss = 0;
        uint32_t tp = 9;
        CHECK(xlm_rerank(pool, qs, &pss, 1, &ro, &sp, &tp) == XLM_OK, "%s: rerank", name);
        if (n <= 256) {
            CHECK(xlm_rerank(serial, qs, &pss, 1, &ro, &ss, NULL) == XLM_OK, "%s: serial rerank",
                  name);
            CHECK(!memcmp(&sp, &ss, sizeof sp), "%s: serial and pool scores differ", name);
        }
        if (mt <= 2048) {
            unsigned char bytes[sizeof sp + sizeof tp];
            memcpy(bytes, &sp, sizeof sp);
            memcpy(bytes + sizeof sp, &tp, sizeof tp);
            for (size_t i = 0; i < sizeof bytes; i++)
                digest = (digest ^ bytes[i]) * UINT64_C(0x100000001b3);
        }
        double g32 = xlm_json_get(c, "logit_f32")->u.number,
               g64 = xlm_json_get(c, "logit_f64")->u.number;
        double e32 = fabs(sp - g32), e64 = fabs(sp - g64);
        if (e32 > worst32)
            worst32 = e32;
        if (e64 > worst64)
            worst64 = e64;
        CHECK(e32 <= 1e-3, "%s: logit %.6f vs reference %.6f", name, sp, g32);
        CHECK(tp == tr, "%s: truncated flag %u, golden %llu", name, tp, (unsigned long long)tr);
        printf("%-22s %5zu tokens  %-13s logit %+.6f  |d f32| %.1e  |d f64| %.1e%s\n", name, n,
               lf ? "longest_first" : "passage", sp, e32, e64, tp ? "  truncated" : "");
        xlm_arena_free(&ar);
        p += ln + 1;
    }

    /* batch: one call over several passages equals single calls */
    {
        const char *qtext = "Mikor kezdődhet a felmondási idő?";
        xlm_string q = {qtext, strlen(qtext)};
        const char *texts[3] = {"A felmondási idő harminc nap.", "Az apixabán adagja.", ""};
        xlm_string ps[3];
        for (int i = 0; i < 3; i++)
            ps[i] = (xlm_string){texts[i], strlen(texts[i])};
        float batch[3], one;
        CHECK(xlm_rerank(pool, q, ps, 3, NULL, batch, NULL) == XLM_OK, "batch rerank");
        for (int i = 0; i < 3; i++) {
            CHECK(xlm_rerank(pool, q, &ps[i], 1, NULL, &one, NULL) == XLM_OK, "single rerank");
            CHECK(!memcmp(&one, &batch[i], sizeof one), "batch result %d differs from single call",
                  i);
        }
        CHECK(batch[0] > batch[1], "relevant passage should outscore an unrelated one");
    }

    /* Caller executor on the rerank path, and independence from the caller's
     * floating-point environment: serial, pool and caller sessions give the
     * same bits, also with rounding upward and flush-to-zero on the caller. */
    {
        xlm_session *caller = NULL;
        xlm_session_options co = XLM_SESSION_OPTIONS_INIT;
        co.mode = XLM_EXEC_CALLER;
        co.parallel_for = caller_for;
        co.executor_context = (void *)(uintptr_t)5;
        CHECK(xlm_session_create(m, &co, &caller) == XLM_OK, "caller session");
        const char *qtext = "Mikor kezdődhet a felmondási idő?";
        const char *texts[3] = {"A felmondási idő a felmondás közlését követő napon kezdődik.",
                                "Az apixabán adagja napi kétszer 5 mg.", "-"};
        xlm_string q = {qtext, strlen(qtext)}, ps[3];
        for (int i = 0; i < 3; i++)
            ps[i] = (xlm_string){texts[i], strlen(texts[i])};
        float ref[3], sc[3][3];
        CHECK(xlm_rerank(serial, q, ps, 3, NULL, ref, NULL) == XLM_OK, "serial rerank");
        caller_calls = 0;
        CHECK(xlm_rerank(caller, q, ps, 3, NULL, sc[0], NULL) == XLM_OK, "caller rerank");
        CHECK(caller_calls > 0, "caller executor was never used");
        CHECK(!memcmp(ref, sc[0], sizeof ref), "caller executor scores differ from serial");
        perturb_fpenv();
        xlm_status s0 = xlm_rerank(serial, q, ps, 3, NULL, sc[0], NULL),
                   s1 = xlm_rerank(pool, q, ps, 3, NULL, sc[1], NULL),
                   s2 = xlm_rerank(caller, q, ps, 3, NULL, sc[2], NULL);
        int restored = fpenv_perturbed() && test_worker_restored;
        reset_fpenv();
        CHECK(!s0 && !s1 && !s2, "rerank under a perturbed environment");
        CHECK(restored, "caller's floating-point environment not restored");
        for (int k = 0; k < 3; k++)
            CHECK(!memcmp(ref, sc[k], sizeof ref),
                  "scores depend on the caller's floating-point environment (session %d)", k);
        /* The default tier equals scalar on the rerank path too. */
        xlm_session *scalar = NULL;
        xlm_session_options xo = XLM_SESSION_OPTIONS_INIT;
        xo.kernels = "scalar";
        CHECK(xlm_session_create(m, &xo, &scalar) == XLM_OK, "scalar session");
        if (scalar) {
            CHECK(xlm_rerank(scalar, q, ps, 3, NULL, sc[0], NULL) == XLM_OK, "scalar rerank");
            CHECK(!memcmp(ref, sc[0], sizeof ref), "default tier (%s) differs from scalar",
                  xlm_session_kernels(serial));
            xlm_session_free(scalar);
        }
        xlm_session_free(caller);
    }

    /* One call at a time: a call refused as busy writes none of its outputs,
     * even when they are the running call's (one pair per batch, so the
     * second call comes after the first score is written). */
    {
        const char *qtext = "Mikor kezdődhet a felmondási idő?";
        const char *texts[4] = {"A felmondási idő harminc nap.", "Az apixabán adagja.",
                                "A felmondás közlése.", "-"};
        xlm_string ps[4];
        for (int i = 0; i < 4; i++)
            ps[i] = (xlm_string){texts[i], strlen(texts[i])};
        xlm_session_options eo = XLM_SESSION_OPTIONS_INIT;
        eo.max_tokens = 40;
        xlm_session *one = NULL, *re = NULL;
        CHECK(xlm_session_create(m, &eo, &one) == XLM_OK, "40-token session");
        float ref[4] = {0}, got[4] = {0};
        uint32_t tref[4] = {0}, tgot[4] = {0};
        reenter_state r = {0};
        eo.mode = XLM_EXEC_CALLER;
        eo.parallel_for = reenter_for;
        eo.executor_context = &r;
        CHECK(xlm_session_create(m, &eo, &re) == XLM_OK, "re-entering session");
        if (one && re) {
            r = (reenter_state){re, {qtext, strlen(qtext)}, ps, 4, got, tgot, 0, XLM_OK};
            CHECK(xlm_rerank(one, r.query, ps, 4, NULL, ref, tref) == XLM_OK, "serial rerank");
            CHECK(xlm_rerank(re, r.query, ps, 4, NULL, got, tgot) == XLM_OK, "running rerank");
            CHECK(r.entered && r.inner == XLM_ERROR_INVALID_ARGUMENT,
                  "the re-entrant rerank was not refused as busy");
            CHECK(!memcmp(ref, got, sizeof ref) && !memcmp(tref, tgot, sizeof tref),
                  "a refused call changed the running call's scores");
            float again[4];
            CHECK(xlm_rerank(re, r.query, ps, 4, NULL, again, NULL) == XLM_OK &&
                      !memcmp(ref, again, sizeof ref),
                  "the session works after a refused call");
        }
        xlm_session_free(re);
        xlm_session_free(one);
    }

    /* Longest-first tokenizes the query once per call, not once per passage:
     * with a 4 MiB query and 16-token pairs on the pool, encoding the query
     * dominates, so eight passages cost well under eight times one. */
    {
        const char unit[] = "a felmondási idő harminc nap ";
        size_t qn = 4u << 20, ul = sizeof unit - 1;
        char *qtext = malloc(qn);
        if (qtext) {
            for (size_t i = 0; i < qn; i++)
                qtext[i] = unit[i % ul];
            qtext[qn - 1] = '.';
            xlm_string q = {qtext, qn}, ps[8];
            for (int i = 0; i < 8; i++)
                ps[i] = (xlm_string){"rövid", strlen("rövid")};
            xlm_rerank_options ro = XLM_RERANK_OPTIONS_INIT;
            ro.max_tokens = 16;
            ro.truncation = XLM_TRUNCATE_LONGEST_FIRST;
            float sc[8];
            double t0 = xlm_test_seconds();
            xlm_status s1 = xlm_rerank(pool, q, ps, 1, &ro, sc, NULL);
            double t1 = xlm_test_seconds();
            xlm_status s8 = xlm_rerank(pool, q, ps, 8, &ro, sc, NULL);
            double t8 = xlm_test_seconds() - t1;
            t1 -= t0;
            CHECK(!s1 && !s8, "longest-first rerank of a 4 MiB query");
            CHECK(t8 < 4 * t1,
                  "eight passages took %.2fx one (%.3f s vs %.3f s): the query is "
                  "tokenized per passage",
                  t8 / t1, t8, t1);
            printf("longest-first, 4 MiB query: 1 passage %.3f s, 8 passages %.3f s\n", t1, t8);
            free(qtext);
        }
    }

    /* validation */
    {
        xlm_string q = {"x", 1}, ps = {"y", 1};
        float sc = 1;
        xlm_rerank_options ro = XLM_RERANK_OPTIONS_INIT;
        ro.max_tokens = 5;
        CHECK(xlm_rerank(pool, q, &ps, 1, &ro, &sc, NULL) == XLM_ERROR_INVALID_ARGUMENT,
              "max_tokens 5 rejected");
        ro.max_tokens = 64;
        ro.max_query_tokens = 60;
        CHECK(xlm_rerank(pool, q, &ps, 1, &ro, &sc, NULL) == XLM_ERROR_INVALID_ARGUMENT,
              "max_query_tokens > max_tokens-5 rejected");
        ro.max_query_tokens = 0;
        ro.truncation = 7;
        CHECK(xlm_rerank(pool, q, &ps, 1, &ro, &sc, NULL) == XLM_ERROR_INVALID_ARGUMENT,
              "unknown policy rejected");
        xlm_string bad = {"\xff", 1};
        CHECK(xlm_rerank(pool, q, &bad, 1, NULL, &sc, NULL) != XLM_OK && sc == 0,
              "invalid UTF-8 rejected, score 0");
        xlm_embedding *e = (xlm_embedding *)1;
        CHECK(xlm_embed(pool, &q, 1, NULL, &e) == XLM_ERROR_INVALID_ARGUMENT && !e,
              "embed on reranker rejected");
        /* Defaults fit a small session: 64 tokens, query budget 59. */
        xlm_session_options small_opts = XLM_SESSION_OPTIONS_INIT;
        small_opts.max_tokens = 64;
        xlm_session *small = NULL;
        CHECK(xlm_session_create(m, &small_opts, &small) == XLM_OK, "64-token session");
        if (small) {
            xlm_string lq = {"Mikor kell a felmondási időt számolni?", 0},
                       lp = {"A felmondási idő a felmondás közlését követő napon kezdődik, "
                             "és legalább harminc nap.",
                             0};
            lq.length = strlen(lq.data);
            lp.length = strlen(lp.data);
            float d = 0, x = 1;
            uint32_t td = 9, tx = 9;
            CHECK(xlm_rerank(small, lq, &lp, 1, NULL, &d, &td) == XLM_OK,
                  "NULL options on a 64-token session");
            ro = (xlm_rerank_options)XLM_RERANK_OPTIONS_INIT;
            ro.max_tokens = 64;
            ro.max_query_tokens = 59;
            CHECK(xlm_rerank(small, lq, &lp, 1, &ro, &x, &tx) == XLM_OK && d == x && td == tx,
                  "defaults equal max_tokens 64, max_query_tokens 59");
            xlm_session_free(small);
        }
    }
    printf("worst |d| vs FP32 reference %.2e, vs float64 %.2e\n", worst32, worst64);
    printf("rerank digest %016llx (cases up to 2048 tokens, tier %s)\n", (unsigned long long)digest,
           xlm_session_kernels(pool));
    if (!getenv("XLM_TEST_PRINT_DIGEST"))
        CHECK(digest == XLM_RERANK_DIGEST,
              "rerank digest %016llx, want %016llx: canonical output differs on this host",
              (unsigned long long)digest, (unsigned long long)XLM_RERANK_DIGEST);
    free(ids);
    xlm_free(&A, buf);
    xlm_session_free(pool);
    xlm_session_free(serial);
    xlm_model_free(m);
    if (failures) {
        fprintf(stderr, "%d failure(s)\n", failures);
        return 1;
    }
    printf("test_rerank: ok\n");
    return 0;
}
