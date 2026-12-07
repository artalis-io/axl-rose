/*
 * CUDA backend qualification (M4) against the qualified CPU tier, through the
 * public API, with the tolerance gates of docs/design/architecture.md section 7:
 * dense cosine >= 0.99999; sparse: the same ids (ignoring weights <= 1e-4 on
 * either side) and weights within 1e-4; reranker logits within 1e-3.
 *
 *   test_cuda ARTEFACTS_DIR [DEVICE]
 *
 * Also: packed batch vs single text on the GPU (same gates), dense-only vs
 * dense + sparse (bit-identical), token counts and truncation flags, malformed
 * and absent devices, and GPU throughput on a bulk batch.
 */
#define _POSIX_C_SOURCE 200809L
#include <math.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <time.h>

#include <cuda_runtime_api.h>

#include "axl.h"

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

static const char *EN =
    "The use of apixaban is not recommended in patients receiving concomitant systemic treatment.";
static const char *HU =
    "A munkáltató felmondása esetén a felmondási idő legkorábban a betegség miatti "
    "keresőképtelenség lejártát követő napon kezdődik. Őrült ütemű fűtésszabályozás, "
    "ÁRVÍZTŰRŐ TÜKÖRFÚRÓGÉP, árvíztűrő tükörfúrógép.";
static const char *MIX =
    "Привет мир! Γειά σου κόσμε. مرحبا بالعالم. שלום עולם. नमस्ते दुनिया। こんにちは世界。"
    " 안녕하세요 세계. 你好，世界。 🇭🇺👩‍👩‍👧 ﬁnance ™ ①";

static double now(void) {
    struct timespec t;
    clock_gettime(CLOCK_MONOTONIC, &t);
    return (double)t.tv_sec + (double)t.tv_nsec * 1e-9;
}

/* text repeated until it has at least `bytes` bytes */
static char *repeat(const char *a, const char *b, size_t bytes) {
    size_t la = strlen(a), lb = strlen(b), n = 0;
    char *s = malloc(bytes + la + lb + 2);
    s[0] = 0;
    for (int i = 0; n < bytes; i++) {
        const char *p = i % 2 ? b : a;
        memcpy(s + n, p, strlen(p));
        n += strlen(p);
        s[n++] = ' ';
    }
    s[n] = 0;
    return s;
}

typedef struct {
    double cos_min, sparse_max;
    int id_mismatch;
} gate;

static void compare(const char *what, size_t i, const axl_embedding *g, const axl_embedding *c,
                    gate *worst) {
    CHECK(g->tokens == c->tokens && g->truncated == c->truncated,
          "%s %zu: tokens %u/%u, truncated %u/%u", what, i, g->tokens, c->tokens, g->truncated,
          c->truncated);
    if (g->dense && c->dense) {
        double dot = 0, ng = 0, nc = 0;
        for (size_t k = 0; k < 1024; k++) {
            dot += (double)g->dense[k] * c->dense[k];
            ng += (double)g->dense[k] * g->dense[k];
            nc += (double)c->dense[k] * c->dense[k];
        }
        double cs = dot / sqrt(ng * nc);
        if (cs < worst->cos_min)
            worst->cos_min = cs;
        CHECK(cs >= 0.99999, "%s %zu: dense cosine %.9f", what, i, cs);
    }
    if (g->sparse && c->sparse) {
        size_t a = 0, b = 0;
        int mism = 0;
        double mx = 0;
        while (a < g->sparse_count || b < c->sparse_count) {
            uint32_t ia = a < g->sparse_count ? g->sparse[a].token_id : UINT32_MAX;
            uint32_t ib = b < c->sparse_count ? c->sparse[b].token_id : UINT32_MAX;
            if (ia == ib) {
                double d = fabs((double)g->sparse[a].weight - c->sparse[b].weight);
                if (d > mx)
                    mx = d;
                if (g->sparse[a].begin != c->sparse[b].begin)
                    mism++;
                a++, b++;
            } else if (ia < ib) {
                if (g->sparse[a].weight > 1e-4)
                    mism++;
                a++;
            } else {
                if (c->sparse[b].weight > 1e-4)
                    mism++;
                b++;
            }
        }
        if (mx > worst->sparse_max)
            worst->sparse_max = mx;
        worst->id_mismatch += mism;
        CHECK(mx <= 1e-4 && !mism, "%s %zu: sparse max|d| %.3e, id mismatches %d", what, i, mx,
              mism);
    }
}

static void test_embed(const char *artefacts, const char *device) {
    char dir[1024];
    snprintf(dir, sizeof dir, "%s/bge-m3", artefacts);
    axl_model_options mo = AXL_MODEL_OPTIONS_INIT;
    mo.flags = AXL_LOAD_SKIP_WEIGHT_HASH;
    axl_model *m = NULL;
    if (axl_model_load(dir, &mo, &m)) {
        fprintf(stderr, "load: %s\n", axl_last_error());
        failures++;
        return;
    }
    axl_session *cpu = NULL, *gpu = NULL;
    axl_session_options so = AXL_SESSION_OPTIONS_INIT;
    so.mode = AXL_EXEC_POOL;
    so.threads = 16;
    CHECK(axl_session_create(m, &so, &cpu) == AXL_OK, "cpu session");
    so.kernels = device;
    CHECK(axl_session_create(m, &so, &gpu) == AXL_OK, "gpu session");
    if (!cpu || !gpu)
        goto out;
    printf("embed: cpu tier %s, gpu %s\n", axl_session_kernels(cpu), axl_session_kernels(gpu));

    /* errors */
    {
        axl_session *bad = (axl_session *)1;
        so.kernels = "cuda:x";
        CHECK(axl_session_create(m, &so, &bad) == AXL_ERROR_INVALID_ARGUMENT && !bad,
              "malformed device rejected");
        so.kernels = "cuda:99";
        CHECK(axl_session_create(m, &so, &bad) != AXL_OK && !bad, "absent device rejected");
        so.kernels = device;
    }

    {
        char *l520 = repeat(HU, EN, 2400), *l2k = repeat(HU, MIX, 9000);

        enum { N = 7 };

        axl_string texts[N] = {{EN, strlen(EN)}, {HU, strlen(HU)},     {MIX, strlen(MIX)},
                               {"", 0},          {l520, strlen(l520)}, {l2k, strlen(l2k)},
                               {HU, 40}};
        axl_embedding *g = NULL, *c = NULL;
        CHECK(axl_embed(cpu, texts, N, NULL, &c) == AXL_OK, "cpu embed");
        CHECK(axl_embed(gpu, texts, N, NULL, &g) == AXL_OK, "gpu embed");
        gate w = {1, 0, 0};
        for (size_t i = 0; g && c && i < N; i++)
            compare("gpu vs cpu", i, &c[i], &g[i], &w);
        if (g)
            printf("embed: %d texts, longest %u tokens: dense cos min %.9f, sparse max|d| %.2e, id "
                   "mismatches %d\n",
                   N, g[5].tokens, w.cos_min, w.sparse_max, w.id_mismatch);

        /* single texts on the GPU vs the packed batch */
        gate ws = {1, 0, 0};
        int identical = 0;
        for (size_t i = 0; g && i < N; i++) {
            axl_embedding *one = NULL;
            CHECK(axl_embed(gpu, &texts[i], 1, NULL, &one) == AXL_OK, "gpu single %zu", i);
            if (!one)
                continue;
            compare("gpu single vs batch", i, &g[i], one, &ws);
            identical += !memcmp(one->dense, g[i].dense, 1024 * sizeof(float));
            axl_embeddings_free(gpu, one, 1);
        }
        printf("embed: gpu single vs packed batch: dense cos min %.9f, sparse max|d| %.2e (%d/%d "
               "dense bit-identical)\n",
               ws.cos_min, ws.sparse_max, identical, N);

        /* dense only (CLS rows only are downloaded) == dense from dense + sparse */
        axl_embed_options eo = AXL_EMBED_OPTIONS_INIT;
        eo.outputs = AXL_EMBED_DENSE;
        axl_embedding *d = NULL;
        CHECK(axl_embed(gpu, texts, N, &eo, &d) == AXL_OK, "gpu dense only");
        for (size_t i = 0; d && g && i < N; i++)
            CHECK(!d[i].sparse && !memcmp(d[i].dense, g[i].dense, 1024 * sizeof(float)),
                  "text %zu: dense-only differs", i);
        axl_embeddings_free(gpu, d, N);
        axl_embeddings_free(gpu, g, N);
        axl_embeddings_free(cpu, c, N);
        free(l520);
        free(l2k);
    }

    /* bulk throughput: 512 texts of mixed length (AXL_TEST_BULK overrides the
       count, e.g. for compute-sanitizer racecheck on a memory-limited host) */
    {
        const char *env = getenv("AXL_TEST_BULK");
        size_t B = env ? strtoul(env, NULL, 10) : 512;
        axl_string *t = calloc(B, sizeof *t);
        const char *src[3] = {EN, HU, MIX};
        for (size_t i = 0; i < B; i++) {
            const char *s = src[i % 3];
            size_t len = strlen(s);
            size_t cut = len / 2 + (i * 7919) % (len / 2 + 1);
            while (cut < len && (s[cut] & 0xC0) == 0x80)
                cut++; /* UTF-8 boundary */
            t[i] = (axl_string){s, cut};
        }
        axl_embedding *g = NULL;
        double t0 = now();
        CHECK(axl_embed(gpu, t, B, NULL, &g) == AXL_OK, "gpu bulk");
        double t1 = now();
        size_t tokens = 0;
        for (size_t i = 0; g && i < B; i++)
            tokens += g[i].tokens;
        if (g)
            printf("embed: gpu bulk %zu texts, %zu tokens in %.3f s: %.0f tokens/s\n", B, tokens,
                   t1 - t0, (double)tokens / (t1 - t0));
        /* spot-check a few against the CPU */
        gate w = {1, 0, 0};
        for (size_t i = 0; g && i < B; i += 97) {
            axl_embedding *c = NULL;
            CHECK(axl_embed(cpu, &t[i], 1, NULL, &c) == AXL_OK, "cpu spot %zu", i);
            if (c)
                compare("bulk gpu vs cpu", i, c, &g[i], &w);
            axl_embeddings_free(cpu, c, 1);
        }
        axl_embeddings_free(gpu, g, B);
        free(t);
    }
out:
    axl_session_free(cpu);
    axl_session_free(gpu);
    axl_model_free(m);
}

static void test_rerank(const char *artefacts, const char *device) {
    char dir[1024];
    snprintf(dir, sizeof dir, "%s/bge-reranker-v2-m3", artefacts);
    axl_model_options mo = AXL_MODEL_OPTIONS_INIT;
    mo.flags = AXL_LOAD_SKIP_WEIGHT_HASH;
    axl_model *m = NULL;
    if (axl_model_load(dir, &mo, &m)) {
        fprintf(stderr, "load: %s\n", axl_last_error());
        failures++;
        return;
    }
    axl_session *cpu = NULL, *gpu = NULL;
    axl_session_options so = AXL_SESSION_OPTIONS_INIT;
    so.mode = AXL_EXEC_POOL;
    so.threads = 16;
    CHECK(axl_session_create(m, &so, &cpu) == AXL_OK, "cpu session");
    so.kernels = device;
    CHECK(axl_session_create(m, &so, &gpu) == AXL_OK, "gpu session");
    char *longp = repeat(HU, EN, 9000);

    enum { N = 6 };

    axl_string ps[N] = {{EN, strlen(EN)}, {HU, strlen(HU)},       {MIX, strlen(MIX)},
                        {"", 0},          {longp, strlen(longp)}, {HU, 60}};
    const char *queries[2] = {"Mikor kezdődik a felmondási idő betegség esetén?",
                              "apixaban concomitant treatment"};
    double worst = 0, worst_single = 0;
    for (int qi = 0; cpu && gpu && qi < 2; qi++)
        for (int pol = 0; pol < 2; pol++) {
            axl_rerank_options ro = AXL_RERANK_OPTIONS_INIT;
            ro.truncation = pol ? AXL_TRUNCATE_LONGEST_FIRST : AXL_TRUNCATE_PASSAGE;
            axl_string q = {queries[qi], strlen(queries[qi])};
            float sc[N], sg[N];
            uint32_t tc[N], tg[N];
            CHECK(axl_rerank(cpu, q, ps, N, &ro, sc, tc) == AXL_OK, "cpu rerank");
            CHECK(axl_rerank(gpu, q, ps, N, &ro, sg, tg) == AXL_OK, "gpu rerank");
            for (int i = 0; i < N; i++) {
                double e = fabs((double)sc[i] - sg[i]);
                if (e > worst)
                    worst = e;
                CHECK(e <= 1e-3 && tc[i] == tg[i],
                      "query %d policy %d passage %d: logit %.6f vs cpu %.6f", qi, pol, i, sg[i],
                      sc[i]);
                float one;
                CHECK(axl_rerank(gpu, q, &ps[i], 1, &ro, &one, NULL) == AXL_OK, "gpu single");
                e = fabs((double)one - sg[i]);
                if (e > worst_single)
                    worst_single = e;
                CHECK(e <= 1e-3, "passage %d: single %.6f vs batch %.6f", i, one, sg[i]);
            }
        }
    printf("rerank: 24 pairs, max|d logit| gpu vs cpu %.2e, gpu single vs batch %.2e\n", worst,
           worst_single);
    free(longp);
    axl_session_free(cpu);
    axl_session_free(gpu);
    axl_model_free(m);
}

/* The library restores the calling thread's current device (needs two GPUs). */
static void test_device_restore(const char *artefacts) {
    int count = 0;
    if (cudaGetDeviceCount(&count) != cudaSuccess || count < 2) {
        printf("device restore: skipped (%d device(s); needs 2)\n", count);
        return;
    }
    char dir[1024];
    snprintf(dir, sizeof dir, "%s/bge-m3", artefacts);
    axl_model_options mo = AXL_MODEL_OPTIONS_INIT;
    mo.flags = AXL_LOAD_SKIP_WEIGHT_HASH;
    axl_model *m = NULL;
    CHECK(axl_model_load(dir, &mo, &m) == AXL_OK, "load");
    if (!m)
        return;
    int cur = -1;
    CHECK(cudaSetDevice(1) == cudaSuccess, "select device 1");
    axl_session_options so = AXL_SESSION_OPTIONS_INIT;
    so.kernels = "cuda:0";
    axl_session *s = NULL;
    CHECK(axl_session_create(m, &so, &s) == AXL_OK, "cuda:0 session");
    CHECK(cudaGetDevice(&cur) == cudaSuccess && cur == 1, "create left device %d current", cur);
    axl_string t = {EN, strlen(EN)};
    axl_embedding *e = NULL;
    CHECK(s && axl_embed(s, &t, 1, NULL, &e) == AXL_OK, "embed");
    CHECK(cudaGetDevice(&cur) == cudaSuccess && cur == 1, "embed left device %d current", cur);
    if (e)
        axl_embeddings_free(s, e, 1);
    axl_session_free(s);
    CHECK(cudaGetDevice(&cur) == cudaSuccess && cur == 1, "free left device %d current", cur);
    so.kernels = "cuda:99";
    CHECK(axl_session_create(m, &so, &s) != AXL_OK, "cuda:99 rejected");
    CHECK(cudaGetDevice(&cur) == cudaSuccess && cur == 1, "failed create left device %d current",
          cur);
    axl_model_free(m);
    printf("device restore: ok\n");
}

int main(int argc, char **argv) {
    if (argc < 2) {
        fprintf(stderr, "usage: test_cuda ARTEFACTS_DIR [DEVICE]\n");
        return 2;
    }
    char device[16] = "cuda";
    if (argc > 2)
        snprintf(device, sizeof device, "cuda:%s", argv[2]);
    test_embed(argv[1], device);
    test_rerank(argv[1], device);
    test_device_restore(argv[1]);
    if (failures) {
        fprintf(stderr, "%d failure(s)\n", failures);
        return 1;
    }
    printf("test_cuda: ok\n");
    return 0;
}
