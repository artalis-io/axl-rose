/*
 * Linear layers y = x W^T + b (optionally GELU) as register-blocked tiles.
 *
 * Every backend computes each output with exactly the canonical arithmetic of
 * xlm_dot8 (src/engine/kernels.h): eight lanes, lane l accumulating
 * x[i] * w[i] for i = l (mod 8) in ascending i with a separate multiply and
 * add, combined as ((l0+l1)+(l2+l3))+((l4+l5)+(l6+l7)), then + bias. Tiles
 * only interleave independent outputs, so the canonical tiers ("scalar",
 * "neon", "avx2") are bit-identical to the scalar reference. The opt-in
 * "neon-fma" and "avx2-fma" tiers fuse multiply and add and are qualified by
 * tolerance instead. Weight rows are loaded once per tile and reused for
 * TILE_R token rows, which is where the speed comes from.
 *
 * Copyright 2026 Artalis. Licensed under the Apache License, Version 2.0.
 */
#include <stdlib.h>
#include <string.h>

#include "encoder.h"
#include "kernels.h"

/* GCC, Clang and clang-cl define __aarch64__; MSVC on ARM64 defines _M_ARM64. */
#if (defined(__aarch64__) && defined(__ARM_NEON)) || defined(_M_ARM64)
#include <arm_neon.h>
#define XLM_HAVE_NEON 1
#endif
#if (defined(__x86_64__) || defined(__i386__)) && (defined(__GNUC__) || defined(__clang__))
#include <immintrin.h>
#define XLM_HAVE_AVX2 1
#define XLM_TARGET_AVX2 __attribute__((target("avx2")))
#define XLM_TARGET_AVX2_FMA __attribute__((target("avx2,fma")))
#elif defined(_M_X64) && defined(_MSC_VER)
/* MSVC compiles AVX2 intrinsics without a target attribute or /arch flag. */
#include <immintrin.h>
#define XLM_HAVE_AVX2 1
#define XLM_TARGET_AVX2
#define XLM_TARGET_AVX2_FMA
#endif
#if XLM_HAVE_AVX2 && defined(_MSC_VER)
#include <intrin.h>
#define XLM_CPUID_MSVC 1 /* cl and clang-cl: no __builtin_cpu_supports runtime */
#endif

#if defined(__clang__)
#pragma STDC FP_CONTRACT OFF
#elif defined(_MSC_VER)
#pragma fp_contract(off)
#endif

enum { TILE_R = 4, TILE_O = 2 };

static inline float finish(float v, const float *b, size_t o, int gelu) {
    v = v + b[o];
    return gelu ? xlm_gelu(v) : v;
}

/* ---- portable reference tile ------------------------------------------------------------ */

static void tile_scalar(const float *x, size_t in, const float *w, const float *b, float *y,
                        size_t out, size_t r0, size_t r1, size_t o0, size_t o1, int gelu) {
    for (size_t r = r0; r < r1; r++)
        for (size_t o = o0; o < o1; o++)
            y[r * out + o] = finish(xlm_dot8(x + r * in, w + o * in, in), b, o, gelu);
}

/* ---- NEON: 4 rows x 2 outputs, two float32x4 accumulators (lanes 0-3, 4-7) each ---------- */

#if XLM_HAVE_NEON
static inline float combine8(float32x4_t lo, float32x4_t hi) {
    /* [l0+l1, l2+l3, l4+l5, l6+l7] then ((l0+l1)+(l2+l3)) and ((l4+l5)+(l6+l7)) */
    float32x4_t p = vpaddq_f32(lo, hi);
    float32x4_t q = vpaddq_f32(p, p);
    return vgetq_lane_f32(q, 0) + vgetq_lane_f32(q, 1);
}

static void tile_neon(const float *x, size_t in, const float *w, const float *b, float *y,
                      size_t out, size_t r0, size_t r1, size_t o0, size_t o1, int gelu) {
    size_t r = r0;
    for (; r + TILE_R <= r1; r += TILE_R) {
        size_t o = o0;
        for (; o + TILE_O <= o1; o += TILE_O) {
            const float *w0 = w + o * in, *w1 = w0 + in;
            const float *x0 = x + r * in, *x1 = x0 + in, *x2 = x1 + in, *x3 = x2 + in;
            float32x4_t a[TILE_R][TILE_O][2];
            for (int i = 0; i < TILE_R; i++)
                for (int j = 0; j < TILE_O; j++)
                    a[i][j][0] = a[i][j][1] = vdupq_n_f32(0);
            for (size_t k = 0; k < in; k += 8) {
                float32x4_t w0l = vld1q_f32(w0 + k), w0h = vld1q_f32(w0 + k + 4);
                float32x4_t w1l = vld1q_f32(w1 + k), w1h = vld1q_f32(w1 + k + 4);
#define ROW(i, xp)                                                                                 \
    {                                                                                              \
        float32x4_t xl = vld1q_f32(xp + k), xh = vld1q_f32(xp + k + 4);                            \
        a[i][0][0] = vaddq_f32(a[i][0][0], vmulq_f32(xl, w0l));                                    \
        a[i][0][1] = vaddq_f32(a[i][0][1], vmulq_f32(xh, w0h));                                    \
        a[i][1][0] = vaddq_f32(a[i][1][0], vmulq_f32(xl, w1l));                                    \
        a[i][1][1] = vaddq_f32(a[i][1][1], vmulq_f32(xh, w1h));                                    \
    }
                ROW(0, x0) ROW(1, x1) ROW(2, x2) ROW(3, x3)
#undef ROW
            }
            for (int i = 0; i < TILE_R; i++)
                for (int j = 0; j < TILE_O; j++)
                    y[(r + i) * out + o + j] =
                        finish(combine8(a[i][j][0], a[i][j][1]), b, o + j, gelu);
        }
        if (o < o1)
            tile_scalar(x, in, w, b, y, out, r, r + TILE_R, o, o1, gelu);
    }
    if (r < r1)
        tile_scalar(x, in, w, b, y, out, r, r1, o0, o1, gelu);
}

/* Non-canonical opt-in tier: fused multiply-add (one rounding per MAC). Same
 * lanes and combine order; results differ from scalar in the last bits and
 * are qualified by tolerance, not identity. */
static void tile_neon_fma(const float *x, size_t in, const float *w, const float *b, float *y,
                          size_t out, size_t r0, size_t r1, size_t o0, size_t o1, int gelu) {
    size_t r = r0;
    for (; r + TILE_R <= r1; r += TILE_R) {
        size_t o = o0;
        for (; o + TILE_O <= o1; o += TILE_O) {
            const float *w0 = w + o * in, *w1 = w0 + in;
            const float *x0 = x + r * in, *x1 = x0 + in, *x2 = x1 + in, *x3 = x2 + in;
            float32x4_t a[TILE_R][TILE_O][2];
            for (int i = 0; i < TILE_R; i++)
                for (int j = 0; j < TILE_O; j++)
                    a[i][j][0] = a[i][j][1] = vdupq_n_f32(0);
            for (size_t k = 0; k < in; k += 8) {
                float32x4_t w0l = vld1q_f32(w0 + k), w0h = vld1q_f32(w0 + k + 4);
                float32x4_t w1l = vld1q_f32(w1 + k), w1h = vld1q_f32(w1 + k + 4);
#define ROW(i, xp)                                                                                 \
    {                                                                                              \
        float32x4_t xl = vld1q_f32(xp + k), xh = vld1q_f32(xp + k + 4);                            \
        a[i][0][0] = vfmaq_f32(a[i][0][0], xl, w0l);                                               \
        a[i][0][1] = vfmaq_f32(a[i][0][1], xh, w0h);                                               \
        a[i][1][0] = vfmaq_f32(a[i][1][0], xl, w1l);                                               \
        a[i][1][1] = vfmaq_f32(a[i][1][1], xh, w1h);                                               \
    }
                ROW(0, x0) ROW(1, x1) ROW(2, x2) ROW(3, x3)
#undef ROW
            }
            for (int i = 0; i < TILE_R; i++)
                for (int j = 0; j < TILE_O; j++)
                    y[(r + i) * out + o + j] =
                        finish(combine8(a[i][j][0], a[i][j][1]), b, o + j, gelu);
        }
        if (o < o1)
            tile_scalar(x, in, w, b, y, out, r, r + TILE_R, o, o1, gelu);
    }
    if (r < r1)
        tile_scalar(x, in, w, b, y, out, r, r1, o0, o1, gelu);
}
#endif

/* ---- AVX2: 4 rows x 2 outputs, one __m256 accumulator (lanes 0-7) each ---------------------- */

#if XLM_HAVE_AVX2
XLM_TARGET_AVX2 static inline float avx2_combine(__m256 a) {
    /* hadd within 128-bit halves: [l0+l1, l2+l3, ., . | l4+l5, l6+l7, ., .], then pairwise again.
     */
    __m256 p = _mm256_hadd_ps(a, a);
    __m256 q = _mm256_hadd_ps(p, p);
    return _mm_cvtss_f32(_mm256_castps256_ps128(q)) + _mm_cvtss_f32(_mm256_extractf128_ps(q, 1));
}

XLM_TARGET_AVX2 static void tile_avx2(const float *x, size_t in, const float *w, const float *b,
                                      float *y, size_t out, size_t r0, size_t r1, size_t o0,
                                      size_t o1, int gelu) {
    size_t r = r0;
    for (; r + TILE_R <= r1; r += TILE_R) {
        size_t o = o0;
        for (; o + TILE_O <= o1; o += TILE_O) {
            const float *w0 = w + o * in, *w1 = w0 + in;
            const float *x0 = x + r * in, *x1 = x0 + in, *x2 = x1 + in, *x3 = x2 + in;
            __m256 a00 = _mm256_setzero_ps(), a01 = a00, a10 = a00, a11 = a00, a20 = a00, a21 = a00,
                   a30 = a00, a31 = a00;
            for (size_t k = 0; k < in; k += 8) {
                __m256 wa = _mm256_loadu_ps(w0 + k), wb = _mm256_loadu_ps(w1 + k), xv;
                xv = _mm256_loadu_ps(x0 + k);
                a00 = _mm256_add_ps(a00, _mm256_mul_ps(xv, wa));
                a01 = _mm256_add_ps(a01, _mm256_mul_ps(xv, wb));
                xv = _mm256_loadu_ps(x1 + k);
                a10 = _mm256_add_ps(a10, _mm256_mul_ps(xv, wa));
                a11 = _mm256_add_ps(a11, _mm256_mul_ps(xv, wb));
                xv = _mm256_loadu_ps(x2 + k);
                a20 = _mm256_add_ps(a20, _mm256_mul_ps(xv, wa));
                a21 = _mm256_add_ps(a21, _mm256_mul_ps(xv, wb));
                xv = _mm256_loadu_ps(x3 + k);
                a30 = _mm256_add_ps(a30, _mm256_mul_ps(xv, wa));
                a31 = _mm256_add_ps(a31, _mm256_mul_ps(xv, wb));
            }
            float *yr = y + r * out + o;
            yr[0] = finish(avx2_combine(a00), b, o, gelu);
            yr[1] = finish(avx2_combine(a01), b, o + 1, gelu);
            yr[out] = finish(avx2_combine(a10), b, o, gelu);
            yr[out + 1] = finish(avx2_combine(a11), b, o + 1, gelu);
            yr[2 * out] = finish(avx2_combine(a20), b, o, gelu);
            yr[2 * out + 1] = finish(avx2_combine(a21), b, o + 1, gelu);
            yr[3 * out] = finish(avx2_combine(a30), b, o, gelu);
            yr[3 * out + 1] = finish(avx2_combine(a31), b, o + 1, gelu);
        }
        if (o < o1)
            tile_scalar(x, in, w, b, y, out, r, r + TILE_R, o, o1, gelu);
    }
    if (r < r1)
        tile_scalar(x, in, w, b, y, out, r, r1, o0, o1, gelu);
}

/* Non-canonical opt-in tier (see tile_neon_fma). */
XLM_TARGET_AVX2_FMA static void tile_avx2_fma(const float *x, size_t in, const float *w,
                                              const float *b, float *y, size_t out, size_t r0,
                                              size_t r1, size_t o0, size_t o1, int gelu) {
    size_t r = r0;
    for (; r + TILE_R <= r1; r += TILE_R) {
        size_t o = o0;
        for (; o + TILE_O <= o1; o += TILE_O) {
            const float *w0 = w + o * in, *w1 = w0 + in;
            const float *x0 = x + r * in, *x1 = x0 + in, *x2 = x1 + in, *x3 = x2 + in;
            __m256 a00 = _mm256_setzero_ps(), a01 = a00, a10 = a00, a11 = a00, a20 = a00, a21 = a00,
                   a30 = a00, a31 = a00;
            for (size_t k = 0; k < in; k += 8) {
                __m256 wa = _mm256_loadu_ps(w0 + k), wb = _mm256_loadu_ps(w1 + k), xv;
                xv = _mm256_loadu_ps(x0 + k);
                a00 = _mm256_fmadd_ps(xv, wa, a00);
                a01 = _mm256_fmadd_ps(xv, wb, a01);
                xv = _mm256_loadu_ps(x1 + k);
                a10 = _mm256_fmadd_ps(xv, wa, a10);
                a11 = _mm256_fmadd_ps(xv, wb, a11);
                xv = _mm256_loadu_ps(x2 + k);
                a20 = _mm256_fmadd_ps(xv, wa, a20);
                a21 = _mm256_fmadd_ps(xv, wb, a21);
                xv = _mm256_loadu_ps(x3 + k);
                a30 = _mm256_fmadd_ps(xv, wa, a30);
                a31 = _mm256_fmadd_ps(xv, wb, a31);
            }
            float *yr = y + r * out + o;
            yr[0] = finish(avx2_combine(a00), b, o, gelu);
            yr[1] = finish(avx2_combine(a01), b, o + 1, gelu);
            yr[out] = finish(avx2_combine(a10), b, o, gelu);
            yr[out + 1] = finish(avx2_combine(a11), b, o + 1, gelu);
            yr[2 * out] = finish(avx2_combine(a20), b, o, gelu);
            yr[2 * out + 1] = finish(avx2_combine(a21), b, o + 1, gelu);
            yr[3 * out] = finish(avx2_combine(a30), b, o, gelu);
            yr[3 * out + 1] = finish(avx2_combine(a31), b, o + 1, gelu);
        }
        if (o < o1)
            tile_scalar(x, in, w, b, y, out, r, r + TILE_R, o, o1, gelu);
    }
    if (r < r1)
        tile_scalar(x, in, w, b, y, out, r, r1, o0, o1, gelu);
}
#endif

/* ---- dispatch ------------------------------------------------------------------------------ */

/* Canonical tiers first (the default picks the first available); FMA tiers
 * are opt-in by name only. */
static const struct {
    const char *name;
    xlm_linear_tile_fn fn;
    int canonical;
} backends[] = {
#if XLM_HAVE_NEON
    {"neon", tile_neon, 1},
#endif
#if XLM_HAVE_AVX2
    {"avx2", tile_avx2, 1},
#endif
    {"scalar", tile_scalar, 1},
#if XLM_HAVE_NEON
    {"neon-fma", tile_neon_fma, 0},
#endif
#if XLM_HAVE_AVX2
    {"avx2-fma", tile_avx2_fma, 0},
#endif
};

#if XLM_CPUID_MSVC
/* AVX2 (and FMA) usable: CPU support and OS-enabled YMM state (XCR0 bits 1-2). */
static int x86_avx2(int fma) {
    int r[4];
    __cpuid(r, 0);
    if (r[0] < 7)
        return 0;
    __cpuid(r, 1);
    int osxsave = (r[2] >> 27) & 1, avx = (r[2] >> 28) & 1, has_fma = (r[2] >> 12) & 1;
    if (!osxsave || !avx || (fma && !has_fma) || (_xgetbv(0) & 6) != 6)
        return 0;
    __cpuidex(r, 7, 0);
    return (r[1] >> 5) & 1;
}
#endif

static int cpu_has(const char *name) {
#if XLM_CPUID_MSVC
    if (!strcmp(name, "avx2"))
        return x86_avx2(0);
    if (!strcmp(name, "avx2-fma"))
        return x86_avx2(1);
#elif XLM_HAVE_AVX2
    if (!strcmp(name, "avx2")) {
        __builtin_cpu_init();
        return __builtin_cpu_supports("avx2");
    }
    if (!strcmp(name, "avx2-fma")) {
        __builtin_cpu_init();
        return __builtin_cpu_supports("avx2") && __builtin_cpu_supports("fma");
    }
#endif
    (void)name;
    return 1;
}

xlm_linear_tile_fn xlm_linear_select(const char *name, const char **chosen) {
    for (size_t i = 0; i < sizeof backends / sizeof backends[0]; i++) {
        if (name && *name ? strcmp(name, backends[i].name) != 0 : !backends[i].canonical)
            continue;
        if (!cpu_has(backends[i].name))
            continue;
        if (chosen)
            *chosen = backends[i].name;
        return backends[i].fn;
    }
    return NULL;
}

int xlm_linear_canonical(const char *name) {
    for (size_t i = 0; i < sizeof backends / sizeof backends[0]; i++)
        if (name && !strcmp(name, backends[i].name))
            return backends[i].canonical;
    return 0;
}

int xlm_linear_contracted(void) {
    return xlm_fp_contracts();
}
