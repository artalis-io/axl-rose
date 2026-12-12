/*
 * M1 encoder qualification against golden FP32 reference fixtures.
 *
 *   test_encoder ARTEFACT_DIR(bge-m3) GOLDEN_DIR [--threads N] [--long] [--case NAME]
 *   test_encoder --kernels-only
 *
 * --kernels-only runs the model-free part (make check, every host): kernel
 * accuracy, vector math and every tier against scalar, and two canonical
 * digests. XLM_CANONICAL_DIGEST hashes the scalar reference's outputs (linear
 * tiles, expf, erff, GELU) on fixed inputs; XLM_CANONICAL_FORWARD hashes a
 * full forward pass and the heads on synthetic weights. A compiler that
 * changes canonical bits (for example by contracting into FMA) fails without
 * the model.
 *
 * Gates (docs/design.md section 7): dense cosine >= 0.99999; sparse per-token
 * and pooled weights within 1e-4 with the same non-zero ids (weights <= 1e-4
 * may differ in presence). Hidden-state differences per layer are reported.
 * Also checks that results are bit-identical for 1 and N worker threads.
 */
#define _POSIX_C_SOURCE 200809L
#include <float.h>
#include <math.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <time.h>

#include "encoder.h"
#include "kernels.h"
#include "kernels_vec.h"
#include "test_platform.h"

static int failures;
static const char *kernels;  /* --kernels NAME; NULL = best available */
static const char *dump_dir; /* --dump DIR: write NAME.hidden.f32 and NAME.sparse.f32 */
#define CHECK(c, ...)                                                                              \
    do {                                                                                           \
        if (!(c)) {                                                                                \
            fprintf(stderr, "FAIL %s:%d: ", __FILE__, __LINE__);                                   \
            fprintf(stderr, __VA_ARGS__);                                                          \
            fprintf(stderr, " [%s]\n", xlm_last_error());                                          \
            failures++;                                                                            \
        }                                                                                          \
    } while (0)

/* ---- caller-supplied executor: static split over fresh threads ----------------- */

typedef struct {
    xlm_task_fn fn;
    void *arg;
    size_t b, e;
} slice;

static void *slice_main(void *p) {
    slice *s = p;
    if (s->b < s->e)
        s->fn(s->arg, s->b, s->e);
    return NULL;
}

static void threads_for(void *context, size_t n, xlm_task_fn fn, void *arg) {
    size_t t = *(size_t *)context;
    if (t > 64)
        t = 64;
    if (t <= 1 || n < 2) {
        if (n)
            fn(arg, 0, n);
        return;
    }
    xlm_test_thread th[64];
    slice sl[64];
    for (size_t i = 0; i < t; i++) {
        sl[i] = (slice){fn, arg, n * i / t, n * (i + 1) / t};
        if (xlm_test_thread_start(&th[i], slice_main, &sl[i], 1u << 20))
            abort();
    }
    for (size_t i = 0; i < t; i++)
        xlm_test_thread_join(&th[i]);
}

/* Threads need room for the 32 KiB attention score buffer: use a larger
 * default stack via an attribute-less create on platforms where the default
 * is >= 512 KiB (macOS secondary threads: 512 KiB; Linux: 8 MiB). */

/* ---- canonical digest -------------------------------------------------------- */

/* FNV-1a over the scalar reference outputs below. Recorded on macOS arm64 and
 * checked on every host; it changes only if canonical numerics change, which
 * also invalidates every byte-identity receipt. */
#define XLM_CANONICAL_DIGEST UINT64_C(0x11f23c42ba07e424)

static uint64_t canonical = UINT64_C(0xcbf29ce484222325);

/* Per-part digests, printed to locate a mismatch: tiles, expf, erff, GELU. */
enum { PART_TILE, PART_EXP, PART_ERF, PART_GELU, PARTS };

static uint64_t part[PARTS] = {UINT64_C(0xcbf29ce484222325), UINT64_C(0xcbf29ce484222325),
                               UINT64_C(0xcbf29ce484222325), UINT64_C(0xcbf29ce484222325)};

static uint64_t fnv(uint64_t h, const void *p, size_t n) {
    const unsigned char *c = p;
    for (size_t i = 0; i < n; i++)
        h = (h ^ c[i]) * UINT64_C(0x100000001b3);
    return h;
}

/* NaN sign and payload legitimately differ between x86 and arm64: hash one
 * quiet NaN, by its bits. (The NAN macro is not one pattern: MSVC defines it as
 * INFINITY * 0.0F, whose sign differs between x64 and ARM64.) */
static void digest_float(int which, float v) {
    uint32_t bits = isnan(v) ? UINT32_C(0x7fc00000) : xlm_bits_f32(v);
    canonical = fnv(canonical, &bits, sizeof bits);
    part[which] = fnv(part[which], &bits, sizeof bits);
}

/* ---- kernel accuracy ---------------------------------------------------------
 * The reference is the double-precision libm result rounded to float, which is
 * correctly rounded in practice on every platform. Single-precision libm varies
 * by platform (MinGW's erff is 3 ulp from it) and is only printed. */

static double ulps(float a, float b) {
    if (a == b)
        return 0;
    if (isnan(a) || isnan(b))
        return INFINITY;
    float ab = fabsf(b);
    double ulp = (double)nextafterf(ab, INFINITY) - (double)ab;
    return fabs((double)a - (double)b) / ulp;
}

static void test_kernels(void) {
    double e_exp = 0, e_erf = 0, e_tanh = 0, l_exp = 0, l_erf = 0, l_tanh = 0, d;
    for (float x = -30.0f; x <= 30.0f; x += 0.00731f) {
        if ((d = ulps(xlm_expf(x), (float)exp((double)x))) > e_exp)
            e_exp = d;
        if ((d = ulps(xlm_erff(x), (float)erf((double)x))) > e_erf)
            e_erf = d;
        if ((d = ulps(xlm_tanhf(x), (float)tanh((double)x))) > e_tanh)
            e_tanh = d;
        if ((d = ulps(xlm_expf(x), expf(x))) > l_exp)
            l_exp = d;
        if ((d = ulps(xlm_erff(x), erff(x))) > l_erf)
            l_erf = d;
        if ((d = ulps(xlm_tanhf(x), tanhf(x))) > l_tanh)
            l_tanh = d;
    }
    printf("kernels: max ulp vs rounded double libm: expf %.1f, erff %.1f, tanhf %.1f\n", e_exp,
           e_erf, e_tanh);
    printf("kernels: max ulp vs float libm (information): expf %.1f, erff %.1f, tanhf %.1f\n",
           l_exp, l_erf, l_tanh);

    /* Vector expf/erff/gelu must equal the scalar functions bit for bit: sweep
     * 2^32 / 509 float bit patterns (every exponent, signs, subnormals, inf, nan). */
    size_t checked = 0, bad_exp = 0, bad_gelu = 0, bad_erf = 0;
    float in[8];
    for (uint64_t u = 0; u < (1ull << 32); u += 509 * 8) {
        for (int l = 0; l < 8; l++) {
            uint32_t b = (uint32_t)(u + (uint64_t)l * 509);
            memcpy(&in[l], &b, 4);
            digest_float(PART_EXP, xlm_expf(in[l]));
            digest_float(PART_ERF, xlm_erff(in[l]));
            digest_float(PART_GELU, xlm_gelu(in[l]));
        }
#if XLM_HAVE_VEC
        float ve[8], vg[8], vr[8];
        xlm_v8_store(ve, xlm_v8_expf(xlm_v8_load(in)));
        xlm_v8_store(vr, xlm_v8_erff(xlm_v8_load(in)));
        xlm_v8_store(vg, xlm_v8_gelu(xlm_v8_load(in)));
        for (int l = 0; l < 8; l++) {
            float se = xlm_expf(in[l]), sr = xlm_erff(in[l]), sg = xlm_gelu(in[l]);
            bad_exp += memcmp(&se, &ve[l], 4) != 0;
            bad_erf += memcmp(&sr, &vr[l], 4) != 0;
            bad_gelu += memcmp(&sg, &vg[l], 4) != 0;
        }
#endif
        checked += 8;
    }
#if XLM_HAVE_VEC
    printf(
        "kernels: vector expf/erff/gelu vs scalar over %zu bit patterns: %zu/%zu/%zu mismatches\n",
        checked, bad_exp, bad_erf, bad_gelu);
#else
    (void)checked;
    printf("kernels: no vector math in this build (scalar expf/erff/GELU and attention)\n");
#endif
    CHECK(!bad_exp && !bad_erf && !bad_gelu, "vector math differs from scalar");
    CHECK(e_exp <= 2 && e_erf <= 2 && e_tanh <= 2, "kernel accuracy");
    CHECK(xlm_erff(0) == 0 && xlm_erff(INFINITY) == 1 && xlm_erff(-INFINITY) == -1, "erf limits");
}

/* ---- every available kernel tier is bit-identical to the scalar reference ---------- */

/* The opt-in FMA tiers fuse each product into its accumulation, so they
 * differ from scalar in the last bits: each output must lie within
 * 4 * in * FLT_EPSILON of the scale sum |x||w| + |b| (a lane or tail bug is
 * off by whole terms). Returns the worst error in units of that bound. */
static double fma_error(const float *x, const float *w, const float *b, const float *y0,
                        const float *y1, size_t n, size_t in, size_t out) {
    double worst = 0;
    for (size_t r = 0; r < n; r++)
        for (size_t o = 0; o < out; o++) {
            double scale = fabs((double)b[o]);
            for (size_t i = 0; i < in; i++)
                scale += fabs((double)x[r * in + i] * (double)w[o * in + i]);
            double bound = 4.0 * (double)in * FLT_EPSILON * (scale + 1.0);
            double e = fabs((double)y1[r * out + o] - (double)y0[r * out + o]) / bound;
            if (!(e <= worst)) /* NaN counts as the worst */
                worst = isnan(e) ? INFINITY : e;
        }
    return worst;
}

/* The contraction probe (xlm_fp_contracts): this build does not contract,
 * and the same expression compiled with contraction allowed does fuse
 * wherever the target has FMA (always on arm64), so the probe can see it. */
#if (defined(__clang__) || (defined(__GNUC__) && !defined(__APPLE__))) &&                          \
    (defined(__aarch64__) || defined(_M_ARM64))
#define TEST_PROBE_FUSED 1
#endif
#if defined(TEST_PROBE_FUSED) && defined(__clang__)
static int probe_fused(void) {
#pragma clang fp contract(fast)
    volatile uint32_t ua = 0x3F800800u, uc = 0xBF801000u;
    float a = xlm_f32_bits(ua), c = xlm_f32_bits(uc);
    return a * a + c == xlm_f32_bits(0x33800000u); /* 2^-24 */
}
#elif defined(TEST_PROBE_FUSED)
__attribute__((optimize("fp-contract=fast"))) static int probe_fused(void) {
    volatile uint32_t ua = 0x3F800800u, uc = 0xBF801000u;
    float a = xlm_f32_bits(ua), c = xlm_f32_bits(uc);
    return a * a + c == xlm_f32_bits(0x33800000u); /* 2^-24 */
}
#endif

static void test_contraction_probe(void) {
    CHECK(!xlm_linear_contracted(), "the library was compiled with floating-point contraction");
#ifdef TEST_PROBE_FUSED
    CHECK(probe_fused(), "the contraction probe does not see a fused multiply-add");
    printf("kernels: contraction probe: library unfused, a fused build detected\n");
#endif
}

/* The packed-row layout (xlm_pack_rows), shared by the CPU encoder and
 * CUDA: positions restart per sequence, keys span the row's own sequence,
 * and invalid offsets fail before any row is written. */
static void test_pack_rows(void) {
    uint32_t pos[8], kb[8], ke[8];
    size_t rows = 9;
    const size_t ok[] = {0, 3, 5, 8};
    CHECK(xlm_pack_rows(ok, 3, 8, pos, kb, ke, &rows) == XLM_OK && rows == 8, "pack rows");
    const uint32_t want_pos[] = {0, 1, 2, 0, 1, 0, 1, 2}, want_kb[] = {0, 0, 0, 3, 3, 5, 5, 5},
                   want_ke[] = {3, 3, 3, 5, 5, 8, 8, 8};
    CHECK(!memcmp(pos, want_pos, sizeof pos) && !memcmp(kb, want_kb, sizeof kb) &&
              !memcmp(ke, want_ke, sizeof ke),
          "packed rows: positions or key ranges");
    const size_t not_zero[] = {1, 3}, empty[] = {0, 3, 3}, back[] = {0, 3, 2};
    memset(pos, 0xff, sizeof pos);
    CHECK(xlm_pack_rows(not_zero, 1, 8, pos, kb, ke, &rows) == XLM_ERROR_INTERNAL && !rows,
          "offsets must start at 0");
    CHECK(xlm_pack_rows(empty, 2, 8, pos, kb, ke, &rows) == XLM_ERROR_REQUEST, "empty sequence");
    CHECK(xlm_pack_rows(back, 2, 8, pos, kb, ke, &rows) == XLM_ERROR_REQUEST, "backward offset");
    CHECK(xlm_pack_rows(ok, 3, 7, pos, kb, ke, &rows) == XLM_ERROR_REQUEST, "rows over the budget");
    CHECK(pos[0] == 0xffffffffu, "a failed pack wrote rows");
}

static void test_linear_backends(void) {
    const char *names[] = {"scalar", "neon", "avx2"}, *fma_names[] = {"neon-fma", "avx2-fma"};
    double fma_worst = 0;
    int fma_tiers = 0;
    xlm_linear_tile_fn ref = xlm_linear_select("scalar", NULL);
    size_t sizes[][3] = {{1, 64, 64}, {3, 1024, 128}, {17, 1024, 192}, {33, 4096, 64}, {5, 8, 2}};
    unsigned seed = 12345;
    for (size_t s = 0; s < sizeof sizes / sizeof sizes[0]; s++) {
        size_t n = sizes[s][0], in = sizes[s][1], out = sizes[s][2];
        float *x = malloc(n * in * sizeof *x), *w = malloc(out * in * sizeof *w),
              *b = malloc(out * sizeof *b);
        float *y0 = malloc(n * out * sizeof *y0), *y1 = malloc(n * out * sizeof *y1);
        for (size_t i = 0; i < n * in; i++)
            seed = seed * 1103515245u + 12345u,
            x[i] = (float)((int)(seed >> 8) % 2001 - 1000) / 317.0f;
        for (size_t i = 0; i < out * in; i++)
            seed = seed * 1103515245u + 12345u,
            w[i] = (float)((int)(seed >> 8) % 2001 - 1000) / 911.0f;
        for (size_t i = 0; i < out; i++)
            b[i] = (float)i / 7.0f - 3.0f;
        for (int gelu = 0; gelu < 2; gelu++) {
            ref(x, in, w, b, y0, out, 0, n, 0, out, gelu);
            for (size_t i = 0; i < n * out; i++)
                digest_float(PART_TILE, y0[i]);
            for (size_t k = 1; k < 3; k++) {
                const char *chosen = NULL;
                xlm_linear_tile_fn f = xlm_linear_select(names[k], &chosen);
                if (!f)
                    continue;
                memset(y1, 0, n * out * sizeof *y1);
                f(x, in, w, b, y1, out, 0, n, 0, out, gelu);
                CHECK(!memcmp(y0, y1, n * out * sizeof *y0),
                      "%s differs from scalar (n=%zu in=%zu out=%zu gelu=%d)", chosen, n, in, out,
                      gelu);
            }
            for (size_t k = 0; k < 2; k++) {
                xlm_linear_tile_fn f = xlm_linear_select(fma_names[k], NULL);
                if (!f)
                    continue;
                fma_tiers += s == 0 && gelu == 0;
                for (size_t i = 0; i < n * out; i++)
                    y1[i] = NAN;
                f(x, in, w, b, y1, out, 0, n, 0, out, gelu);
                double e = fma_error(x, w, b, y0, y1, n, in, out);
                CHECK(e <= 1.0,
                      "%s outside its tolerance: %.3g of the bound (n=%zu in=%zu "
                      "out=%zu gelu=%d)",
                      fma_names[k], e, n, in, out, gelu);
                if (e > fma_worst)
                    fma_worst = e;
            }
        }
        free(x), free(w), free(b), free(y0), free(y1);
    }
    const char *best = NULL;
    xlm_linear_select(NULL, &best);
    printf("kernels: best tier \"%s\"; canonical tiers bit-identical to scalar on %zu shapes\n",
           best, sizeof sizes / sizeof sizes[0]);
    if (fma_tiers)
        printf("kernels: %d FMA tier(s) within tolerance of scalar (worst %.3g of the bound)\n",
               fma_tiers, fma_worst);
}

/* On a mismatch: xlm_expf bits at probe points (normal, subnormal-result and
 * overflow ranges), to compare with a host that matches. */
static void print_exp_probes(void) {
    static const float probe[] = {-103.9f, -100.5f, -95.25f, -88.0f, -87.5f, -20.0f,
                                  -1.0f,   -0.5f,   -1e-3f,  0.0f,   1e-3f,  0.5f,
                                  1.0f,    2.5f,    20.0f,   80.0f,  88.5f,  88.7f};
    for (size_t i = 0; i < sizeof probe / sizeof *probe; i++)
        printf("kernels: expf(%a) = %08x\n", (double)probe[i],
               (unsigned)xlm_bits_f32(xlm_expf(probe[i])));
}

static void test_canonical_digest(void) {
    printf("kernels: canonical digest %016llx (tiles %016llx, expf %016llx, erff %016llx, gelu "
           "%016llx)\n",
           (unsigned long long)canonical, (unsigned long long)part[PART_TILE],
           (unsigned long long)part[PART_EXP], (unsigned long long)part[PART_ERF],
           (unsigned long long)part[PART_GELU]);
    if (canonical != XLM_CANONICAL_DIGEST || getenv("XLM_TEST_EXP_PROBES"))
        print_exp_probes();
    CHECK(canonical == XLM_CANONICAL_DIGEST,
          "canonical digest %016llx, want %016llx: the scalar reference changed bits",
          (unsigned long long)canonical, (unsigned long long)XLM_CANONICAL_DIGEST);
}

/* ---- canonical forward digest ------------------------------------------------------
 * The full 24-layer forward pass and the three heads on synthetic weights, so
 * every canonical operation is covered without the model: embedding and
 * LayerNorm, Q/K/V and output projections, attention (scores, softmax expf,
 * value sum over two 64-key blocks), residual + LayerNorm, FFN with GELU,
 * dense, sparse and rerank heads. All layers share one synthetic layer (about
 * 50 MB); the embedding tables hold only the rows the ids and positions use.
 * Two packed sequences (66 and 6 tokens) also cover a sequence boundary. With
 * 24 identical layers the rows of a sequence end up strongly correlated: this
 * checks arithmetic, not language. Recorded on macOS arm64 (NEON) and equal
 * under x86-64 scalar and GCC; -ffp-contract=fast changes it. */

#define XLM_CANONICAL_FORWARD UINT64_C(0x120e5f8f4634da70)

static unsigned synth_seed = 2026;

static float *synth(size_t n, float scale, float centre) {
    float *p = malloc(n * sizeof *p);
    if (!p)
        abort();
    for (size_t i = 0; i < n; i++) {
        synth_seed = synth_seed * 1103515245u + 12345u;
        p[i] = centre + scale * (float)((int)(synth_seed >> 8) % 2001 - 1000) / 1000.0f;
    }
    return p;
}

static void test_canonical_forward(size_t threads) {
    enum { LEN0 = 66, LEN1 = 6, N = LEN0 + LEN1, IDS = 97 };

    const size_t H = XLM_HIDDEN, F = XLM_FFN;
    synth_seed = 2026;
    float *word = synth(IDS * H, 0.5f, 0), *pos = synth((LEN0 + 2) * H, 0.5f, 0),
          *type = synth(H, 0.1f, 0), *ln_w = synth(H, 0.1f, 1), *ln_b = synth(H, 0.05f, 0);
    float *wq = synth(H * H, 0.05f, 0), *wk = synth(H * H, 0.05f, 0), *wv = synth(H * H, 0.05f, 0),
          *wo = synth(H * H, 0.05f, 0), *wi = synth(F * H, 0.05f, 0),
          *wo2 = synth(H * F, 0.025f, 0), *bias = synth(F, 0.02f, 0), *lnw = synth(H, 0.1f, 1),
          *lnb = synth(H, 0.05f, 0);
    float *sparse_w = synth(H, 0.05f, 0), *sparse_b = synth(1, 0.1f, -0.58f),
          *cls_w = synth(H * H, 0.05f, 0), *cls_b = synth(H, 0.02f, 0), *out_w = synth(H, 0.1f, 0),
          *out_b = synth(1, 0.1f, 0);
    xlm_encoder_weights w;
    memset(&w, 0, sizeof w);
    w.word = word, w.pos = pos, w.type = type, w.ln_w = ln_w, w.ln_b = ln_b;
    for (int l = 0; l < XLM_LAYERS; l++)
        w.layer[l] = (xlm_layer_weights){wq,  bias, wk, bias, wv,  bias, wo,  bias,
                                         lnw, lnb,  wi, bias, wo2, bias, lnw, lnb};
    w.sparse_w = sparse_w, w.sparse_b = sparse_b;
    w.cls_w = cls_w, w.cls_b = cls_b, w.out_w = out_w, w.out_b = out_b;

    uint32_t ids[N];
    for (size_t i = 0; i < N; i++)
        ids[i] = (uint32_t)((i * 37 + 11) % IDS);
    size_t offsets[3] = {0, LEN0, N};

    xlm_alloc A;
    xlm_alloc_init(&A, NULL);
    xlm_workspace ws;
    CHECK(xlm_workspace_init(&ws, &A, N) == XLM_OK, "workspace");
    const char *tier = NULL;
    xlm_exec ex = {&threads, threads_for, xlm_linear_select(NULL, &tier)};
    double t0 = xlm_test_seconds();
    CHECK(xlm_encoder_forward_batch(&w, &ex, &ws, ids, offsets, 2, NULL, NULL) == XLM_OK,
          "synthetic forward");
    double t1 = xlm_test_seconds();

    uint64_t h = UINT64_C(0xcbf29ce484222325);
#define FOLD(v)                                                                                    \
    do {                                                                                           \
        float v_ = (v);                                                                            \
        uint32_t b_ = isnan(v_) ? UINT32_C(0x7fc00000) : xlm_bits_f32(v_);                         \
        h = fnv(h, &b_, sizeof b_);                                                                \
    } while (0)
    size_t nonfinite = 0;
    for (size_t i = 0; i < N * H; i++) {
        FOLD(ws.x[i]);
        nonfinite += !isfinite(ws.x[i]);
    }
    float dense[XLM_HIDDEN], sparse[N], logit[2], lo = 0, hi = 0;
    for (size_t i = 0; i < N * H; i++)
        lo = ws.x[i] < lo ? ws.x[i] : lo, hi = ws.x[i] > hi ? ws.x[i] : hi;
    for (int q = 0; q < 2; q++) {
        xlm_head_dense(ws.x + offsets[q] * H, dense);
        for (size_t i = 0; i < H; i++)
            FOLD(dense[i]);
        logit[q] = xlm_head_rerank(&w, ws.x + offsets[q] * H);
        FOLD(logit[q]);
    }
    xlm_head_sparse_tokens(&w, ws.x, N, sparse);
    size_t active = 0;
    for (size_t i = 0; i < N; i++) {
        FOLD(sparse[i]);
        active += sparse[i] > 0;
    }
#undef FOLD
#if XLM_HAVE_VEC
    const char *math = " with vector math";
#else
    const char *math = ", scalar math";
#endif
    printf("kernels: canonical forward digest %016llx (tier %s%s, 24 layers, %d + %d tokens, "
           "%.1f s; hidden in [%.2f, %.2f], logits %.4f %.4f, %zu/%d sparse weights > 0)\n",
           (unsigned long long)h, tier, math, LEN0, LEN1, t1 - t0, (double)lo, (double)hi,
           (double)logit[0], (double)logit[1], active, N);
    CHECK(!nonfinite, "synthetic forward: %zu non-finite hidden values", nonfinite);
    CHECK(h == XLM_CANONICAL_FORWARD,
          "canonical forward digest %016llx, want %016llx: canonical numerics changed",
          (unsigned long long)h, (unsigned long long)XLM_CANONICAL_FORWARD);
    xlm_workspace_free(&ws, &A);
    float *all[] = {word, pos,  type, ln_w, ln_b,     wq,       wk,    wv,    wo,    wi,
                    wo2,  bias, lnw,  lnb,  sparse_w, sparse_b, cls_w, cls_b, out_w, out_b};
    for (size_t i = 0; i < sizeof all / sizeof *all; i++)
        free(all[i]);
}

/* ---- golden cases --------------------------------------------------------------- */

typedef struct {
    xlm_safetensors st;
    const char *name;
    double worst_layer_max;
} golden;

static void hook(void *context, int layer, const float *hidden, size_t n) {
    golden *g = context;
    char key[32];
    snprintf(key, sizeof key, "hidden.%d", layer);
    const xlm_tensor *t = xlm_safetensors_find(&g->st, key);
    if (!t)
        return;
    const float *ref = t->data;
    double mx = 0, cmin = 1;
    for (size_t r = 0; r < n; r++) {
        double dot = 0, na = 0, nb = 0;
        for (size_t i = 0; i < XLM_HIDDEN; i++) {
            double a = hidden[r * XLM_HIDDEN + i], b = ref[r * XLM_HIDDEN + i];
            if (fabs(a - b) > mx)
                mx = fabs(a - b);
            dot += a * b, na += a * a, nb += b * b;
        }
        double c = dot / sqrt(na * nb);
        if (c < cmin)
            cmin = c;
    }
    if (mx > g->worst_layer_max)
        g->worst_layer_max = mx;
    printf("  %-12s layer %2d: max|d| %.3e  min row cos %.9f\n", g->name, layer, mx, cmin);
}

static int run_case(const xlm_encoder_weights *w, const char *golden_dir, const char *name,
                    size_t threads) {
    xlm_alloc A;
    xlm_alloc_init(&A, NULL);
    char path[1024];
    snprintf(path, sizeof path, "%s/%s.safetensors", golden_dir, name);
    xlm_mapping m;
    if (xlm_map_file(path, &m)) {
        CHECK(0, "cannot open %s", path);
        return 1;
    }
    xlm_arena ar;
    xlm_arena_init(&ar, &A, 1 << 16);
    golden g = {.name = name};
    CHECK(xlm_safetensors_parse(&ar, &m, &g.st) == XLM_OK, "parse %s", path);
    const xlm_tensor *ids_t = xlm_safetensors_find(&g.st, "ids");
    size_t n = (size_t)ids_t->shape[0];
    uint32_t *ids = malloc(n * sizeof *ids);
    memcpy(ids, ids_t->data, n * sizeof *ids);

    xlm_workspace ws;
    CHECK(xlm_workspace_init(&ws, &A, n < 2 ? 2 : n) == XLM_OK, "workspace");
    xlm_exec ex = {&threads, threads_for, xlm_linear_select(kernels, NULL)};
    double t0 = xlm_test_seconds();
    CHECK(xlm_encoder_forward(w, &ex, &ws, ids, n, hook, &g) == XLM_OK, "forward %s", name);
    double secs = xlm_test_seconds() - t0;

    /* dense */
    float dense[XLM_HIDDEN];
    xlm_head_dense(ws.x, dense);
    const float *gd = xlm_safetensors_find(&g.st, "dense")->data;
    double dot = 0, na = 0, nb = 0;
    for (size_t i = 0; i < XLM_HIDDEN; i++)
        dot += (double)dense[i] * gd[i], na += (double)dense[i] * dense[i],
            nb += (double)gd[i] * gd[i];
    double cos = dot / sqrt(na * nb);

    /* sparse per token and pooled */
    float *sw = malloc(n * sizeof *sw);
    xlm_head_sparse_tokens(w, ws.x, n, sw);
    const float *gs = xlm_safetensors_find(&g.st, "sparse_token")->data;
    double smax = 0;
    for (size_t i = 0; i < n; i++)
        if (fabs((double)sw[i] - gs[i]) > smax)
            smax = fabs((double)sw[i] - gs[i]);
    int presence_mismatch = 0;
    for (size_t i = 0; i < n; i++)
        if ((sw[i] > 0) != (gs[i] > 0) && fmax(sw[i], gs[i]) > 1e-4)
            presence_mismatch++;

    printf("%-12s %5zu tokens %2zu thr %8.2fs  dense cos %.9f  sparse max|d| %.2e  presence "
           "mismatches %d\n",
           name, n, threads, secs, cos, smax, presence_mismatch);
    CHECK(cos >= 0.99999, "%s dense cosine %.9f", name, cos);
    CHECK(smax <= 1e-4, "%s sparse max diff %.3e", name, smax);
    CHECK(presence_mismatch == 0, "%s sparse id presence", name);

    /* thread invariance: a 1-thread rerun must be bit-identical */
    if (threads > 1 && n <= 128 && !dump_dir) {
        float *first = malloc(n * XLM_HIDDEN * sizeof(float));
        memcpy(first, ws.x, n * XLM_HIDDEN * sizeof(float));
        xlm_exec serial = xlm_exec_serial;
        serial.linear = ex.linear; /* same tile tier, one thread */
        CHECK(xlm_encoder_forward(w, &serial, &ws, ids, n, NULL, NULL) == XLM_OK, "serial rerun");
        CHECK(!memcmp(first, ws.x, n * XLM_HIDDEN * sizeof(float)),
              "%s: 1-thread and %zu-thread results differ", name, threads);
        free(first);
    }
    if (dump_dir) {
        char out[1024];
        snprintf(out, sizeof out, "%s/%s.hidden.f32", dump_dir, name);
        FILE *f = fopen(out, "wb");
        if (f)
            fwrite(ws.x, sizeof(float), n * XLM_HIDDEN, f), fclose(f);
        snprintf(out, sizeof out, "%s/%s.sparse.f32", dump_dir, name);
        f = fopen(out, "wb");
        if (f)
            fwrite(sw, sizeof(float), n, f), fclose(f);
    }
    free(sw);
    free(ids);
    xlm_workspace_free(&ws, &A);
    xlm_arena_free(&ar);
    xlm_unmap(&m);
    return 0;
}

int main(int argc, char **argv) {
    if (argc == 2 && !strcmp(argv[1], "--kernels-only")) {
        test_kernels();
        test_linear_backends();
        test_contraction_probe();
        test_pack_rows();
        test_canonical_digest();
        test_canonical_forward(4);
        if (failures) {
            fprintf(stderr, "%d failure(s)\n", failures);
            return 1;
        }
        printf("test_encoder --kernels-only: ok\n");
        return 0;
    }
    if (argc < 3) {
        fprintf(
            stderr,
            "usage: test_encoder ARTEFACT_DIR GOLDEN_DIR [--threads N] [--long] [--case NAME]\n");
        return 2;
    }
    size_t threads = 8;
    int want_long = 0;
    const char *only = NULL;
    for (int i = 3; i < argc; i++) {
        if (!strcmp(argv[i], "--threads") && i + 1 < argc)
            threads = (size_t)atoi(argv[++i]);
        else if (!strcmp(argv[i], "--long"))
            want_long = 1;
        else if (!strcmp(argv[i], "--case") && i + 1 < argc)
            only = argv[++i];
        else if (!strcmp(argv[i], "--dump") && i + 1 < argc)
            dump_dir = argv[++i];
        else if (!strcmp(argv[i], "--kernels") && i + 1 < argc)
            kernels = argv[++i];
    }
    test_kernels();
    test_linear_backends();
    test_canonical_digest();
    xlm_alloc A;
    xlm_alloc_init(&A, NULL);
    char path[1024];
    snprintf(path, sizeof path, "%s/model.safetensors", argv[1]);
    xlm_mapping m;
    if (xlm_map_file(path, &m)) {
        fprintf(stderr, "%s\n", xlm_last_error());
        return 1;
    }
    xlm_arena ar;
    xlm_arena_init(&ar, &A, 1 << 20);
    xlm_safetensors st;
    xlm_encoder_weights w;
    if (xlm_safetensors_parse(&ar, &m, &st) || xlm_encoder_bind(&st, XLM_MODEL_BGE_M3, &w)) {
        fprintf(stderr, "%s\n", xlm_last_error());
        return 1;
    }
    const char *cases[] = {"empty",  "en_short",   "hu_short", "multilingual",
                           "hu_512", "mixed_2048", "long_8192"};
    for (size_t i = 0; i < sizeof cases / sizeof cases[0]; i++) {
        if (only && strcmp(only, cases[i]))
            continue;
        if (!only && !want_long &&
            (!strcmp(cases[i], "mixed_2048") || !strcmp(cases[i], "long_8192")))
            continue;
        run_case(&w, argv[2], cases[i], threads);
    }
    xlm_arena_free(&ar);
    xlm_unmap(&m);
    if (failures) {
        fprintf(stderr, "%d failure(s)\n", failures);
        return 1;
    }
    printf("test_encoder: ok\n");
    return 0;
}
