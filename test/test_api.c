/*
 * Public API test (M1): xlm_model_load -> xlm_session_create (serial, pool,
 * caller executor) -> xlm_embed, against golden fixtures generated from the
 * same texts (tools/golden.py). Checks tokenizer/encoder agreement (token ids
 * equal the golden ids), the M1 gates, bit-identical results across execution
 * modes, sparse-term invariants, and argument validation.
 *
 *   test_api ARTEFACTS_DIR GOLDEN_DIR(bge-m3)
 */
#define _POSIX_C_SOURCE 200809L
#include <math.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#include "xlm.h"
#include "test_exec.h"
#include "internal.h"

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

/* Must match tools/golden.py exactly. */
static const char *EN =
    "The use of apixaban is not recommended in patients receiving concomitant systemic treatment.";
static const char *HU =
    "A munkáltató felmondása esetén a felmondási idő legkorábban a betegség miatti "
    "keresőképtelenség lejártát követő napon kezdődik. Őrült ütemű fűtésszabályozás, "
    "ÁRVÍZTŰRŐ TÜKÖRFÚRÓGÉP, árvíztűrő tükörfúrógép.";
static const char *MIX =
    "Привет мир! Γειά σου κόσμε. مرحبا بالعالم. שלום עולם. नमस्ते दुनिया। こんにちは世界。"
    " 안녕하세요 세계. 你好，世界。 🇭🇺👩‍👩‍👧 ﬁnance ™ ①";

static xlm_embedding *embed(xlm_session *s, const char *text) {
    xlm_string str = {text, strlen(text)};
    xlm_embedding *e = NULL;
    xlm_status st = xlm_embed(s, &str, 1, NULL, &e);
    CHECK(st == XLM_OK, "xlm_embed");
    return e;
}

static void compare_golden(const char *golden_dir, const char *name, const char *text,
                           const xlm_model *m, const xlm_embedding *e) {
    xlm_alloc A;
    xlm_alloc_init(&A, NULL);
    char path[1024];
    snprintf(path, sizeof path, "%s/%s.safetensors", golden_dir, name);
    xlm_mapping map;
    if (xlm_map_file(path, &map)) {
        CHECK(0, "open %s", path);
        return;
    }
    xlm_arena ar;
    xlm_arena_init(&ar, &A, 1 << 16);
    xlm_safetensors st;
    CHECK(xlm_safetensors_parse(&ar, &map, &st) == XLM_OK, "parse golden");
    const xlm_tensor *gid = xlm_safetensors_find(&st, "ids"),
                     *gd = xlm_safetensors_find(&st, "dense"),
                     *gsi = xlm_safetensors_find(&st, "sparse_ids"),
                     *gsw = xlm_safetensors_find(&st, "sparse_w");

    /* token ids: the public tokenizer must reproduce the golden ids */
    xlm_tokens *tk = NULL;
    xlm_string str = {text, strlen(text)};
    CHECK(xlm_tokenize(m, str, NULL, &tk) == XLM_OK, "tokenize");
    int ids_ok = tk && tk->count == gid->shape[0];
    for (size_t i = 0; ids_ok && i < tk->count; i++)
        ids_ok = tk->tokens[i].id == (uint32_t)((const int32_t *)gid->data)[i];
    CHECK(ids_ok, "%s: token ids differ from golden", name);
    CHECK(e->tokens == gid->shape[0], "%s: token count", name);
    xlm_tokens_free(m, tk);

    /* dense */
    double dot = 0, na = 0, nb = 0;
    const float *g = gd->data;
    for (size_t i = 0; i < 1024; i++)
        dot += (double)e->dense[i] * g[i], na += (double)e->dense[i] * e->dense[i],
            nb += (double)g[i] * g[i];
    double cos = dot / sqrt(na * nb);
    CHECK(cos >= 0.99999, "%s: dense cosine %.9f", name, cos);

    /* sparse: same ids (ignoring weights <= 1e-4 on either side), weights within 1e-4 */
    size_t gn = (size_t)gsi->shape[0];
    const int32_t *gi = gsi->data;
    const float *gw = gsw->data;
    double worst = 0;
    int id_mismatch = 0;
    size_t a = 0, b = 0;
    while (a < e->sparse_count || b < gn) {
        uint32_t ia = a < e->sparse_count ? e->sparse[a].token_id : UINT32_MAX;
        uint32_t ib = b < gn ? (uint32_t)gi[b] : UINT32_MAX;
        if (ia == ib) {
            double d = fabs((double)e->sparse[a].weight - gw[b]);
            if (d > worst)
                worst = d;
            a++, b++;
        } else if (ia < ib) {
            if (e->sparse[a].weight > 1e-4)
                id_mismatch++;
            a++;
        } else {
            if (gw[b] > 1e-4)
                id_mismatch++;
            b++;
        }
    }
    CHECK(worst <= 1e-4 && !id_mismatch, "%s: sparse max|d| %.3e, id mismatches %d", name, worst,
          id_mismatch);
    /* invariants: sorted ids, positive weights, spans inside the text */
    for (size_t i = 0; i < e->sparse_count; i++) {
        CHECK(i == 0 || e->sparse[i - 1].token_id < e->sparse[i].token_id, "%s: sparse not sorted",
              name);
        CHECK(e->sparse[i].weight > 0, "%s: non-positive weight", name);
        CHECK(e->sparse[i].begin <= e->sparse[i].end && e->sparse[i].end <= strlen(text),
              "%s: span", name);
        CHECK(e->sparse[i].token_id > 3, "%s: special token in sparse output", name);
    }
    printf("%-12s %3u tokens  dense cos %.9f  sparse terms %zu (golden %zu)  max|d| %.2e\n", name,
           e->tokens, cos, e->sparse_count, gn, worst);
    xlm_arena_free(&ar);
    xlm_unmap(&map);
}

/* One call at a time per session: while the session runs a call, a call on
 * it from another thread (here started from inside its own executor) or from
 * the executor's thread fails, and the running call is unaffected. */
typedef struct {
    xlm_session *session;
    xlm_status other_thread, same_thread;
    int other_busy, same_busy; /* refused as busy, by the error message */
    int calls;
} overlap_state;

static overlap_state overlap;

static void *overlap_thread(void *arg) {
    (void)arg;
    xlm_string text = {"overlap", 7};
    xlm_embedding *e = (xlm_embedding *)1;
    overlap.other_thread = xlm_embed(overlap.session, &text, 1, NULL, &e);
    overlap.other_busy = e == NULL && strstr(xlm_last_error(), "running another call") != NULL;
    return NULL;
}

static void overlap_for(void *context, size_t n, xlm_task_fn fn, void *arg) {
    (void)context;
    if (overlap.calls++ == 0) {
        xlm_test_thread th;
        if (xlm_test_thread_start(&th, overlap_thread, NULL, 1u << 20))
            abort();
        xlm_test_thread_join(&th);
        xlm_string text = {"nested", 6};
        xlm_embedding *e = (xlm_embedding *)1;
        overlap.same_thread = xlm_embed(overlap.session, &text, 1, NULL, &e);
        overlap.same_busy = e == NULL && strstr(xlm_last_error(), "running another call") != NULL;
    }
    fn(arg, 0, n);
}

/* Digest of the real model's canonical output on the three golden texts:
 * every dense and sparse bit, the spans and token counts. The artefacts are
 * pinned (tools/models.json) and the canonical tiers are bit-identical on
 * every host and compiler, so CI's model jobs on x86-64 and arm64 must all
 * print this value (2026-12-12 axis audit). XLM_TEST_PRINT_DIGEST=1 only
 * prints it, for a deliberate change of the model or its numerics. */
#define XLM_MODEL_DIGEST UINT64_C(0x9c132606bb7a664d)

static uint64_t fnv(uint64_t h, const void *p, size_t n) {
    const unsigned char *b = p;
    for (size_t i = 0; i < n; i++)
        h = (h ^ b[i]) * UINT64_C(0x100000001b3);
    return h;
}

static uint64_t digest_embedding(uint64_t h, const xlm_embedding *e) {
    h = fnv(h, &e->tokens, sizeof e->tokens);
    h = fnv(h, e->dense, e->dense_dim * sizeof *e->dense);
    for (size_t i = 0; i < e->sparse_count; i++) {
        const xlm_sparse_term *t = &e->sparse[i];
        h = fnv(h, &t->token_id, sizeof t->token_id);
        h = fnv(h, &t->weight, sizeof t->weight);
        h = fnv(h, &t->begin, sizeof t->begin);
        h = fnv(h, &t->end, sizeof t->end);
    }
    return h;
}

static int same(const xlm_embedding *x, const xlm_embedding *y) {
    if (memcmp(x->dense, y->dense, 1024 * sizeof(float)) || x->sparse_count != y->sparse_count)
        return 0;
    return !memcmp(x->sparse, y->sparse, x->sparse_count * sizeof *x->sparse);
}

int main(int argc, char **argv) {
    if (argc < 3) {
        fprintf(stderr, "usage: test_api ARTEFACTS_DIR GOLDEN_DIR\n");
        return 2;
    }
    char dir[1024];
    snprintf(dir, sizeof dir, "%s/bge-m3", argv[1]);
    xlm_model_options mo = XLM_MODEL_OPTIONS_INIT;
    mo.flags = XLM_LOAD_SKIP_WEIGHT_HASH;
    xlm_model *m = NULL;
    if (xlm_model_load(dir, &mo, &m)) {
        fprintf(stderr, "load: %s\n", xlm_last_error());
        return 1;
    }

    xlm_session *serial = NULL, *pooled = NULL, *caller = NULL;
    xlm_session_options so = XLM_SESSION_OPTIONS_INIT;
    CHECK(xlm_session_create(m, &so, &serial) == XLM_OK, "serial session");
    so.mode = XLM_EXEC_POOL;
    so.threads = 8;
    CHECK(xlm_session_create(m, &so, &pooled) == XLM_OK, "pool session");
    so.mode = XLM_EXEC_CALLER;
    so.threads = 0;
    so.parallel_for = caller_for;
    so.executor_context = (void *)(uintptr_t)6;
    CHECK(xlm_session_create(m, &so, &caller) == XLM_OK, "caller session");
    /* The scalar reference tier, to prove the default canonical tier (NEON or
     * AVX2) bit-identical over the whole forward pass, not only per tile. */
    xlm_session *scalar = NULL;
    xlm_session_options sco = XLM_SESSION_OPTIONS_INIT;
    sco.mode = XLM_EXEC_POOL;
    sco.threads = 8;
    sco.kernels = "scalar";
    CHECK(xlm_session_create(m, &sco, &scalar) == XLM_OK, "scalar session");
    if (scalar)
        printf("tiers: default \"%s\" vs \"%s\"\n", xlm_session_kernels(pooled),
               xlm_session_kernels(scalar));

    struct {
        const char *name, *text;
    } cases[] = {{"en_short", EN}, {"hu_short", HU}, {"multilingual", MIX}};

    uint64_t model_digest = UINT64_C(0xcbf29ce484222325);
    for (size_t i = 0; i < 3; i++) {
        xlm_embedding *a = embed(pooled, cases[i].text), *b = embed(serial, cases[i].text),
                      *c = embed(caller, cases[i].text), *r = embed(scalar, cases[i].text);
        if (!a || !b || !c || !r)
            continue;
        model_digest = digest_embedding(model_digest, a);
        compare_golden(argv[2], cases[i].name, cases[i].text, m, a);
        CHECK(same(a, b) && same(a, c), "%s: serial, pool and caller results are not bit-identical",
              cases[i].name);
        CHECK(same(a, r), "%s: default tier and scalar are not bit-identical", cases[i].name);
        xlm_embeddings_free(scalar, r, 1);
        xlm_embeddings_free(pooled, a, 1);
        xlm_embeddings_free(serial, b, 1);
        xlm_embeddings_free(caller, c, 1);
    }
    CHECK(caller_calls > 0, "caller executor was never used");
    printf("model digest %016llx (bge-m3, three golden texts, tier %s)\n",
           (unsigned long long)model_digest, xlm_session_kernels(pooled));
    if (!getenv("XLM_TEST_PRINT_DIGEST"))
        CHECK(model_digest == XLM_MODEL_DIGEST,
              "model digest %016llx, want %016llx: canonical output differs on this host",
              (unsigned long long)model_digest, (unsigned long long)XLM_MODEL_DIGEST);

    /* Results do not depend on the caller's floating-point environment:
     * rounding upward with flush-to-zero on the calling thread (and so on the
     * caller executor's threads) gives the same bits, and the environment is
     * restored. Pool workers start in the default environment. */
    perturb_fpenv(); /* workers created now inherit the environment */
    xlm_session *pooled2 = NULL;
    xlm_session_options po = XLM_SESSION_OPTIONS_INIT;
    po.mode = XLM_EXEC_POOL;
    po.threads = 4;
    CHECK(xlm_session_create(m, &po, &pooled2) == XLM_OK, "pool session (perturbed creator)");
    reset_fpenv();
    for (size_t i = 0; i < 3 && pooled2; i++) {
        xlm_embedding *ref = embed(serial, cases[i].text);
        perturb_fpenv();
        xlm_embedding *a = embed(serial, cases[i].text), *b = embed(pooled2, cases[i].text),
                      *c = embed(caller, cases[i].text);
        CHECK(fpenv_perturbed() && test_worker_restored,
              "%s: caller's floating-point environment not restored", cases[i].name);
        reset_fpenv();
        if (ref && a && b && c)
            CHECK(same(ref, a) && same(ref, b) && same(ref, c),
                  "%s: results depend on the caller's floating-point environment", cases[i].name);
        xlm_embeddings_free(serial, ref, 1);
        xlm_embeddings_free(serial, a, 1);
        xlm_embeddings_free(pooled2, b, 1);
        xlm_embeddings_free(caller, c, 1);
    }
    xlm_session_free(pooled2);

    /* packed batch == one text at a time, bit for bit (including a forced small budget) */
    {
        xlm_string all[3] = {{EN, strlen(EN)}, {HU, strlen(HU)}, {MIX, strlen(MIX)}};
        xlm_embedding *batch = NULL;
        CHECK(xlm_embed(pooled, all, 3, NULL, &batch) == XLM_OK, "packed batch");
        xlm_session *tight = NULL;
        xlm_session_options to = XLM_SESSION_OPTIONS_INIT;
        to.mode = XLM_EXEC_POOL;
        to.threads = 3;
        to.max_tokens = 80; /* forces one sequence per batch for HU (72 tokens) */
        CHECK(xlm_session_create(m, &to, &tight) == XLM_OK, "tight session");
        xlm_embedding *tb = NULL;
        CHECK(xlm_embed(tight, all, 3, NULL, &tb) == XLM_OK, "tight batch");
        for (int i = 0; batch && tb && i < 3; i++) {
            xlm_embedding *one = embed(serial, all[i].data);
            CHECK(one && same(&batch[i], one) && same(&tb[i], one),
                  "text %d: packed batch differs from single", i);
            xlm_embeddings_free(serial, one, 1);
        }
        xlm_embeddings_free(pooled, batch, 3);
        xlm_embeddings_free(tight, tb, 3);
        xlm_session_free(tight);
    }

    /* batch of texts, dense only, truncation */
    xlm_string texts[3] = {{EN, strlen(EN)}, {HU, strlen(HU)}, {"", 0}};
    xlm_embed_options eo = XLM_EMBED_OPTIONS_INIT;
    eo.outputs = XLM_EMBED_DENSE;
    eo.max_tokens = 8;
    xlm_embedding *batch = NULL;
    CHECK(xlm_embed(pooled, texts, 3, &eo, &batch) == XLM_OK, "batch embed");
    if (batch) {
        CHECK(batch[0].tokens == 8 && batch[0].truncated && batch[0].sparse == NULL &&
                  batch[0].dense,
              "truncation");
        CHECK(batch[2].tokens == 2 && !batch[2].truncated, "empty text");
        xlm_embeddings_free(pooled, batch, 3);
    }

    /* argument validation */
    xlm_embedding *bad = (xlm_embedding *)1;
    eo.outputs = 0;
    CHECK(xlm_embed(serial, texts, 1, &eo, &bad) == XLM_ERROR_INVALID_ARGUMENT && bad == NULL,
          "outputs=0 rejected");
    eo.outputs = XLM_EMBED_DENSE;
    eo.max_tokens = 9000;
    CHECK(xlm_embed(serial, texts, 1, &eo, &bad) == XLM_ERROR_INVALID_ARGUMENT,
          "max_tokens > 8192 rejected");
    xlm_string invalid = {"\xff\xfe", 2};
    CHECK(xlm_embed(serial, &invalid, 1, NULL, &bad) != XLM_OK && bad == NULL,
          "invalid UTF-8 rejected");
    so.mode = XLM_EXEC_POOL;
    so.threads = 0;
    xlm_session *s2 = NULL;
    CHECK(xlm_session_create(m, &so, &s2) == XLM_ERROR_INVALID_ARGUMENT && !s2,
          "pool with 0 threads rejected");

    /* One call at a time: overlapping calls fail; the flag is released after. */
    xlm_session_options oo = XLM_SESSION_OPTIONS_INIT;
    oo.mode = XLM_EXEC_CALLER;
    oo.parallel_for = overlap_for;
    CHECK(xlm_session_create(m, &oo, &overlap.session) == XLM_OK, "overlap session");
    if (overlap.session) {
        xlm_embedding *first = embed(overlap.session, EN), *ref = embed(serial, EN);
        CHECK(overlap.calls > 0, "overlap executor was never used");
        CHECK(overlap.other_thread == XLM_ERROR_INVALID_ARGUMENT && overlap.other_busy,
              "a call from another thread during a call was not refused as busy (%d)",
              (int)overlap.other_thread);
        CHECK(overlap.same_thread == XLM_ERROR_INVALID_ARGUMENT && overlap.same_busy,
              "a nested call during a call was not refused as busy (%d)", (int)overlap.same_thread);
        CHECK(first && ref && same(first, ref), "the running call was affected");
        xlm_embedding *again = embed(overlap.session, EN);
        CHECK(again && ref && same(again, ref), "the session stayed busy after the call");
        xlm_embeddings_free(overlap.session, first, 1);
        xlm_embeddings_free(overlap.session, again, 1);
        xlm_embeddings_free(serial, ref, 1);
        xlm_session_free(overlap.session);
    }

    xlm_session_free(serial);
    xlm_session_free(pooled);
    xlm_session_free(caller);
    xlm_session_free(scalar);
    xlm_model_free(m);
    if (failures) {
        fprintf(stderr, "%d failure(s)\n", failures);
        return 1;
    }
    printf("test_api: ok\n");
    return 0;
}
