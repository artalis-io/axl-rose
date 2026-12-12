/*
 * 8-lane vector versions of the canonical scalar math in kernels.h.
 *
 * Built on GCC/clang portable vector types: every lane performs exactly the
 * IEEE operations of the scalar function, in the same order, so results are
 * bit-identical to kernels.h on any target (NEON, SSE, AVX2) when built with
 * -ffp-contract=off. Branches become per-lane selects over branches that are
 * all computed; inputs that the scalar code returns early for are clamped
 * before integer conversion so no lane converts an out-of-range float.
 * test/test_encoder.c checks identity with the scalar functions over a dense
 * sweep of float bit patterns.
 *
 * Copyright 2026 Artalis. Licensed under the Apache License, Version 2.0.
 * Constants and structure: see kernels.h (Jev Bush 0BSD; fdlibm s_erff.c).
 */
#ifndef XLM_KERNELS_VEC_H
#define XLM_KERNELS_VEC_H

#include "kernels.h"

#if defined(__GNUC__) || defined(__clang__)
#define XLM_HAVE_VEC 1

/* The helpers below are internal static inline functions; the x86 diagnostic
 * that 32-byte vector arguments change the ABI without -mavx cannot apply to
 * them. GCC and clang both report it (clang as an error under -Werror), at
 * every inlined call site, so it stays off for the rest of the including file;
 * no vector type crosses a real ABI boundary in Xlm Rose. */
#if defined(__clang__)
#pragma clang diagnostic ignored "-Wpsabi"
#else
#pragma GCC diagnostic ignored "-Wpsabi"
#endif

typedef float xlm_v8f __attribute__((vector_size(32)));
typedef int32_t xlm_v8i __attribute__((vector_size(32)));
typedef uint32_t xlm_v8u __attribute__((vector_size(32)));

/* The helpers that take or return a vector are always inlined, so the claim
 * above holds whatever the optimizer's inlining budget. An out-of-line copy
 * would pass vectors by value, and GCC reports that without a source location,
 * past the pragma (seen with the single-file build at -O3). */
#define XLM_V8_FN static inline __attribute__((always_inline))

#define V8(x) ((xlm_v8f){(x), (x), (x), (x), (x), (x), (x), (x)})
#define V8I(x) ((xlm_v8i){(x), (x), (x), (x), (x), (x), (x), (x)})

XLM_V8_FN xlm_v8f xlm_v8_load(const float *p) {
    xlm_v8f v;
    memcpy(&v, p, sizeof v);
    return v;
}

XLM_V8_FN void xlm_v8_store(float *p, xlm_v8f v) {
    memcpy(p, &v, sizeof v);
}

/* mask ? a : b, lane-wise (mask lanes are all-ones or zero) */
XLM_V8_FN xlm_v8f xlm_v8_sel(xlm_v8i mask, xlm_v8f a, xlm_v8f b) {
    return (xlm_v8f)(((xlm_v8i)a & mask) | ((xlm_v8i)b & ~mask));
}

XLM_V8_FN xlm_v8f xlm_v8_bits(xlm_v8u u) {
    return (xlm_v8f)u;
}

XLM_V8_FN xlm_v8f xlm_v8_expf(xlm_v8f x) {
    xlm_v8i is_nan = x != x, hi = x > V8(88.72283935546875f), lo = x < V8(-103.97207641601562f);
    /* Clamp the lanes the scalar code returns early for; in-range lanes are unchanged. */
    xlm_v8f xc = xlm_v8_sel(is_nan, V8(0.0f), x);
    xc = xlm_v8_sel(hi, V8(88.0f), xc);
    xc = xlm_v8_sel(lo, V8(-103.0f), xc);
    xlm_v8f half = xlm_v8_sel(xc < V8(0.0f), V8(-0.5f), V8(0.5f));
    xlm_v8i e = __builtin_convertvector(xc * V8(1.44269504088896341f) + half, xlm_v8i);
    xlm_v8f n = __builtin_convertvector(e, xlm_v8f);
    xlm_v8f r = xc - n * V8(0.693359375f);
    r = r - n * V8(-2.12194440e-4f);
    xlm_v8f p = V8(1.9875691500e-4f);
    p = p * r + V8(1.3981999507e-3f);
    p = p * r + V8(8.3334519073e-3f);
    p = p * r + V8(4.1665795894e-2f);
    p = p * r + V8(1.6666665459e-1f);
    p = p * r + V8(5.0000001201e-1f);
    p = p * (r * r) + r + V8(1.0f);
    xlm_v8u eu = (xlm_v8u)e;
    xlm_v8f normal = p * xlm_v8_bits((eu + 127u) << 23);
    xlm_v8f big = p *
                  xlm_v8_bits((xlm_v8u){254u << 23, 254u << 23, 254u << 23, 254u << 23, 254u << 23,
                                        254u << 23, 254u << 23, 254u << 23}) *
                  V8(2.0f);
    xlm_v8f small = p * xlm_v8_bits((eu + 253u) << 23) * V8(0x1p-126f);
    xlm_v8f out = xlm_v8_sel(e > V8I(127), big, xlm_v8_sel(e < V8I(-126), small, normal));
    out = xlm_v8_sel(lo, V8(0.0f), out);
    out = xlm_v8_sel(hi, V8(INFINITY), out);
    return xlm_v8_sel(is_nan, x, out);
}

XLM_V8_FN xlm_v8f xlm_v8_fabs(xlm_v8f x) {
    return (xlm_v8f)((xlm_v8u)x & 0x7fffffffu);
}

XLM_V8_FN xlm_v8f xlm_v8_erff(xlm_v8f x) {
    const xlm_v8f one = V8(1.0f);
    xlm_v8i hx = (xlm_v8i)x, ix = hx & 0x7fffffff, pos = hx >= V8I(0);

    /* |x| < 0.84375 */
    xlm_v8f z = x * x;
    xlm_v8f r1 = V8(1.28379166e-01f) + z * (V8(-3.36030394e-01f) + z * V8(-1.86261395e-03f));
    xlm_v8f s1 =
        one + z * (V8(3.12324315e-01f) + z * (V8(2.16070414e-02f) + z * V8(-1.98859372e-03f)));
    xlm_v8f b_small = x + x * (r1 / s1);
    xlm_v8f b_tiny = x + V8(1.28379166e-01f) * x;
    xlm_v8f b_tiniest = (V8(8.0f) * x + V8(1.02703333e+00f) * x) / V8(8.0f);
    xlm_v8f b1 = xlm_v8_sel(ix < V8I(0x38800000),
                            xlm_v8_sel(ix < V8I(0x04000000), b_tiniest, b_tiny), b_small);

    /* 0.84375 <= |x| < 1.25 */
    xlm_v8f s2 = xlm_v8_fabs(x) - one;
    xlm_v8f P = V8(3.65041046e-06f) +
                s2 * (V8(4.15109307e-01f) + s2 * (V8(-2.09395722e-01f) + s2 * V8(8.67677554e-02f)));
    xlm_v8f Q =
        one + s2 * (V8(4.95560974e-01f) + s2 * (V8(3.71248513e-01f) + s2 * V8(3.92478965e-02f)));
    xlm_v8f b2 = xlm_v8_sel(pos, V8(8.42697144e-01f) + P / Q, V8(-8.42697144e-01f) - P / Q);

    /* |x| >= 4 (finite) */
    xlm_v8f b3 = xlm_v8_sel(pos, one - V8(1e-30f), V8(1e-30f) - one);

    /* 1.25 <= |x| < 4 */
    xlm_v8f ax = xlm_v8_fabs(x);
    xlm_v8f s = one / (ax * ax);
    xlm_v8f Ra = V8(-9.88156721e-03f) +
                 s * (V8(-5.43658376e-01f) + s * (V8(-1.66828310e+00f) + s * V8(-6.91554189e-01f)));
    xlm_v8f Sa =
        one + s * (V8(4.48581553e+00f) + s * (V8(4.10799170e+00f) + s * V8(5.53855181e-01f)));
    xlm_v8f Rb = V8(-9.86496918e-03f) + s * (V8(-5.48049808e-01f) + s * V8(-1.84115684e+00f));
    xlm_v8f Sb =
        one + s * (V8(4.87132740e+00f) + s * (V8(3.04982710e+00f) + s * V8(-7.61900663e-01f)));
    xlm_v8i lowr = ix < V8I(0x4036db8c);
    xlm_v8f R = xlm_v8_sel(lowr, Ra, Rb), S = xlm_v8_sel(lowr, Sa, Sb);
    xlm_v8f zz = (xlm_v8f)(hx & (xlm_v8i)V8I((int32_t)0xffffe000));
    xlm_v8f rr = xlm_v8_expf((-zz) * zz - V8(0.5625f)) * xlm_v8_expf((zz - ax) * (zz + ax) + R / S);
    xlm_v8f b4 = xlm_v8_sel(pos, one - rr / ax, rr / ax - one);

    /* inf / nan: (1 - 2*sign) + 1/x */
    xlm_v8f sgn = xlm_v8_sel(pos, V8(1.0f), V8(-1.0f));
    xlm_v8f b5 = sgn + one / x;

    xlm_v8f out =
        xlm_v8_sel(ix < V8I(0x3f580000), b1,
                   xlm_v8_sel(ix < V8I(0x3fa00000), b2, xlm_v8_sel(ix >= V8I(0x40800000), b3, b4)));
    return xlm_v8_sel(ix >= V8I(0x7f800000), b5, out);
}

XLM_V8_FN xlm_v8f xlm_v8_gelu(xlm_v8f x) {
    return V8(0.5f) * x * (V8(1.0f) + xlm_v8_erff(x * V8(0.70710678118654752f)));
}

/* Canonical combine of 8 lanes: ((l0+l1)+(l2+l3))+((l4+l5)+(l6+l7)). */
XLM_V8_FN float xlm_v8_combine(xlm_v8f a) {
    return ((a[0] + a[1]) + (a[2] + a[3])) + ((a[4] + a[5]) + (a[6] + a[7]));
}

#endif /* vector extensions */

/* scores[j] = xlm_dot8(q, k + j*stride, 64) * scale for j < n, bit-identical to
 * the scalar loop; four keys share each loaded query vector. */
static inline void xlm_scores64(const float *q, const float *k, size_t stride, size_t n,
                                float scale, float *scores) {
    size_t j = 0;
#if XLM_HAVE_VEC
    xlm_v8f qv[8];
    for (int i = 0; i < 8; i++)
        qv[i] = xlm_v8_load(q + 8 * i);
    for (; j + 4 <= n; j += 4) {
        const float *k0 = k + j * stride, *k1 = k0 + stride, *k2 = k1 + stride, *k3 = k2 + stride;
        xlm_v8f a0 = V8(0.0f), a1 = a0, a2 = a0, a3 = a0;
        for (int i = 0; i < 8; i++) {
            a0 = a0 + qv[i] * xlm_v8_load(k0 + 8 * i);
            a1 = a1 + qv[i] * xlm_v8_load(k1 + 8 * i);
            a2 = a2 + qv[i] * xlm_v8_load(k2 + 8 * i);
            a3 = a3 + qv[i] * xlm_v8_load(k3 + 8 * i);
        }
        scores[j] = xlm_v8_combine(a0) * scale;
        scores[j + 1] = xlm_v8_combine(a1) * scale;
        scores[j + 2] = xlm_v8_combine(a2) * scale;
        scores[j + 3] = xlm_v8_combine(a3) * scale;
    }
#endif
    for (; j < n; j++)
        scores[j] = xlm_dot8(q, k + j * stride, 64) * scale;
}

/* In-place GELU over n floats: vector body, scalar tail; bit-identical to xlm_gelu. */
static inline void xlm_gelu_inplace(float *y, size_t n) {
    size_t i = 0;
#if XLM_HAVE_VEC
    for (; i + 8 <= n; i += 8)
        xlm_v8_store(y + i, xlm_v8_gelu(xlm_v8_load(y + i)));
#endif
    for (; i < n; i++)
        y[i] = xlm_gelu(y[i]);
}

/* out[i] = xlm_expf(x[i] - m) for n values, bit-identical to the scalar loop. */
static inline void xlm_expf_shifted(const float *x, float m, float *out, size_t n) {
    size_t i = 0;
#if XLM_HAVE_VEC
    for (; i + 8 <= n; i += 8)
        xlm_v8_store(out + i, xlm_v8_expf(xlm_v8_load(x + i) - V8(m)));
#endif
    for (; i < n; i++)
        out[i] = xlm_expf(x[i] - m);
}

#endif
