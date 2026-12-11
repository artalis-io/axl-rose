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
#ifndef AXL_KERNELS_VEC_H
#define AXL_KERNELS_VEC_H

#include "kernels.h"

#if defined(__GNUC__) || defined(__clang__)
#define AXL_HAVE_VEC 1

/* The helpers below are internal static inline functions; the x86 diagnostic
 * that 32-byte vector arguments change the ABI without -mavx cannot apply to
 * them. GCC and clang both report it (clang as an error under -Werror), at
 * every inlined call site, so it stays off for the rest of the including file;
 * no vector type crosses a real ABI boundary in Axl Rose. */
#if defined(__clang__)
#pragma clang diagnostic ignored "-Wpsabi"
#else
#pragma GCC diagnostic ignored "-Wpsabi"
#endif

typedef float axl_v8f __attribute__((vector_size(32)));
typedef int32_t axl_v8i __attribute__((vector_size(32)));
typedef uint32_t axl_v8u __attribute__((vector_size(32)));

/* The helpers that take or return a vector are always inlined, so the claim
 * above holds whatever the optimizer's inlining budget. An out-of-line copy
 * would pass vectors by value, and GCC reports that without a source location,
 * past the pragma (seen with the single-file build at -O3). */
#define AXL_V8_FN static inline __attribute__((always_inline))

#define V8(x) ((axl_v8f){(x), (x), (x), (x), (x), (x), (x), (x)})
#define V8I(x) ((axl_v8i){(x), (x), (x), (x), (x), (x), (x), (x)})

AXL_V8_FN axl_v8f axl_v8_load(const float *p) {
    axl_v8f v;
    memcpy(&v, p, sizeof v);
    return v;
}

AXL_V8_FN void axl_v8_store(float *p, axl_v8f v) {
    memcpy(p, &v, sizeof v);
}

/* mask ? a : b, lane-wise (mask lanes are all-ones or zero) */
AXL_V8_FN axl_v8f axl_v8_sel(axl_v8i mask, axl_v8f a, axl_v8f b) {
    return (axl_v8f)(((axl_v8i)a & mask) | ((axl_v8i)b & ~mask));
}

AXL_V8_FN axl_v8f axl_v8_bits(axl_v8u u) {
    return (axl_v8f)u;
}

AXL_V8_FN axl_v8f axl_v8_expf(axl_v8f x) {
    axl_v8i is_nan = x != x, hi = x > V8(88.72283935546875f), lo = x < V8(-103.97207641601562f);
    /* Clamp the lanes the scalar code returns early for; in-range lanes are unchanged. */
    axl_v8f xc = axl_v8_sel(is_nan, V8(0.0f), x);
    xc = axl_v8_sel(hi, V8(88.0f), xc);
    xc = axl_v8_sel(lo, V8(-103.0f), xc);
    axl_v8f half = axl_v8_sel(xc < V8(0.0f), V8(-0.5f), V8(0.5f));
    axl_v8i e = __builtin_convertvector(xc * V8(1.44269504088896341f) + half, axl_v8i);
    axl_v8f n = __builtin_convertvector(e, axl_v8f);
    axl_v8f r = xc - n * V8(0.693359375f);
    r = r - n * V8(-2.12194440e-4f);
    axl_v8f p = V8(1.9875691500e-4f);
    p = p * r + V8(1.3981999507e-3f);
    p = p * r + V8(8.3334519073e-3f);
    p = p * r + V8(4.1665795894e-2f);
    p = p * r + V8(1.6666665459e-1f);
    p = p * r + V8(5.0000001201e-1f);
    p = p * (r * r) + r + V8(1.0f);
    axl_v8u eu = (axl_v8u)e;
    axl_v8f normal = p * axl_v8_bits((eu + 127u) << 23);
    axl_v8f big = p *
                  axl_v8_bits((axl_v8u){254u << 23, 254u << 23, 254u << 23, 254u << 23, 254u << 23,
                                        254u << 23, 254u << 23, 254u << 23}) *
                  V8(2.0f);
    axl_v8f small = p * axl_v8_bits((eu + 253u) << 23) * V8(0x1p-126f);
    axl_v8f out = axl_v8_sel(e > V8I(127), big, axl_v8_sel(e < V8I(-126), small, normal));
    out = axl_v8_sel(lo, V8(0.0f), out);
    out = axl_v8_sel(hi, V8(INFINITY), out);
    return axl_v8_sel(is_nan, x, out);
}

AXL_V8_FN axl_v8f axl_v8_fabs(axl_v8f x) {
    return (axl_v8f)((axl_v8u)x & 0x7fffffffu);
}

AXL_V8_FN axl_v8f axl_v8_erff(axl_v8f x) {
    const axl_v8f one = V8(1.0f);
    axl_v8i hx = (axl_v8i)x, ix = hx & 0x7fffffff, pos = hx >= V8I(0);

    /* |x| < 0.84375 */
    axl_v8f z = x * x;
    axl_v8f r1 = V8(1.28379166e-01f) + z * (V8(-3.36030394e-01f) + z * V8(-1.86261395e-03f));
    axl_v8f s1 =
        one + z * (V8(3.12324315e-01f) + z * (V8(2.16070414e-02f) + z * V8(-1.98859372e-03f)));
    axl_v8f b_small = x + x * (r1 / s1);
    axl_v8f b_tiny = x + V8(1.28379166e-01f) * x;
    axl_v8f b_tiniest = (V8(8.0f) * x + V8(1.02703333e+00f) * x) / V8(8.0f);
    axl_v8f b1 = axl_v8_sel(ix < V8I(0x38800000),
                            axl_v8_sel(ix < V8I(0x04000000), b_tiniest, b_tiny), b_small);

    /* 0.84375 <= |x| < 1.25 */
    axl_v8f s2 = axl_v8_fabs(x) - one;
    axl_v8f P = V8(3.65041046e-06f) +
                s2 * (V8(4.15109307e-01f) + s2 * (V8(-2.09395722e-01f) + s2 * V8(8.67677554e-02f)));
    axl_v8f Q =
        one + s2 * (V8(4.95560974e-01f) + s2 * (V8(3.71248513e-01f) + s2 * V8(3.92478965e-02f)));
    axl_v8f b2 = axl_v8_sel(pos, V8(8.42697144e-01f) + P / Q, V8(-8.42697144e-01f) - P / Q);

    /* |x| >= 4 (finite) */
    axl_v8f b3 = axl_v8_sel(pos, one - V8(1e-30f), V8(1e-30f) - one);

    /* 1.25 <= |x| < 4 */
    axl_v8f ax = axl_v8_fabs(x);
    axl_v8f s = one / (ax * ax);
    axl_v8f Ra = V8(-9.88156721e-03f) +
                 s * (V8(-5.43658376e-01f) + s * (V8(-1.66828310e+00f) + s * V8(-6.91554189e-01f)));
    axl_v8f Sa =
        one + s * (V8(4.48581553e+00f) + s * (V8(4.10799170e+00f) + s * V8(5.53855181e-01f)));
    axl_v8f Rb = V8(-9.86496918e-03f) + s * (V8(-5.48049808e-01f) + s * V8(-1.84115684e+00f));
    axl_v8f Sb =
        one + s * (V8(4.87132740e+00f) + s * (V8(3.04982710e+00f) + s * V8(-7.61900663e-01f)));
    axl_v8i lowr = ix < V8I(0x4036db8c);
    axl_v8f R = axl_v8_sel(lowr, Ra, Rb), S = axl_v8_sel(lowr, Sa, Sb);
    axl_v8f zz = (axl_v8f)(hx & (axl_v8i)V8I((int32_t)0xffffe000));
    axl_v8f rr = axl_v8_expf((-zz) * zz - V8(0.5625f)) * axl_v8_expf((zz - ax) * (zz + ax) + R / S);
    axl_v8f b4 = axl_v8_sel(pos, one - rr / ax, rr / ax - one);

    /* inf / nan: (1 - 2*sign) + 1/x */
    axl_v8f sgn = axl_v8_sel(pos, V8(1.0f), V8(-1.0f));
    axl_v8f b5 = sgn + one / x;

    axl_v8f out =
        axl_v8_sel(ix < V8I(0x3f580000), b1,
                   axl_v8_sel(ix < V8I(0x3fa00000), b2, axl_v8_sel(ix >= V8I(0x40800000), b3, b4)));
    return axl_v8_sel(ix >= V8I(0x7f800000), b5, out);
}

AXL_V8_FN axl_v8f axl_v8_gelu(axl_v8f x) {
    return V8(0.5f) * x * (V8(1.0f) + axl_v8_erff(x * V8(0.70710678118654752f)));
}

/* Canonical combine of 8 lanes: ((l0+l1)+(l2+l3))+((l4+l5)+(l6+l7)). */
AXL_V8_FN float axl_v8_combine(axl_v8f a) {
    return ((a[0] + a[1]) + (a[2] + a[3])) + ((a[4] + a[5]) + (a[6] + a[7]));
}

#endif /* vector extensions */

/* scores[j] = axl_dot8(q, k + j*stride, 64) * scale for j < n, bit-identical to
 * the scalar loop; four keys share each loaded query vector. */
static inline void axl_scores64(const float *q, const float *k, size_t stride, size_t n,
                                float scale, float *scores) {
    size_t j = 0;
#if AXL_HAVE_VEC
    axl_v8f qv[8];
    for (int i = 0; i < 8; i++)
        qv[i] = axl_v8_load(q + 8 * i);
    for (; j + 4 <= n; j += 4) {
        const float *k0 = k + j * stride, *k1 = k0 + stride, *k2 = k1 + stride, *k3 = k2 + stride;
        axl_v8f a0 = V8(0.0f), a1 = a0, a2 = a0, a3 = a0;
        for (int i = 0; i < 8; i++) {
            a0 = a0 + qv[i] * axl_v8_load(k0 + 8 * i);
            a1 = a1 + qv[i] * axl_v8_load(k1 + 8 * i);
            a2 = a2 + qv[i] * axl_v8_load(k2 + 8 * i);
            a3 = a3 + qv[i] * axl_v8_load(k3 + 8 * i);
        }
        scores[j] = axl_v8_combine(a0) * scale;
        scores[j + 1] = axl_v8_combine(a1) * scale;
        scores[j + 2] = axl_v8_combine(a2) * scale;
        scores[j + 3] = axl_v8_combine(a3) * scale;
    }
#endif
    for (; j < n; j++)
        scores[j] = axl_dot8(q, k + j * stride, 64) * scale;
}

/* In-place GELU over n floats: vector body, scalar tail; bit-identical to axl_gelu. */
static inline void axl_gelu_inplace(float *y, size_t n) {
    size_t i = 0;
#if AXL_HAVE_VEC
    for (; i + 8 <= n; i += 8)
        axl_v8_store(y + i, axl_v8_gelu(axl_v8_load(y + i)));
#endif
    for (; i < n; i++)
        y[i] = axl_gelu(y[i]);
}

/* out[i] = axl_expf(x[i] - m) for n values, bit-identical to the scalar loop. */
static inline void axl_expf_shifted(const float *x, float m, float *out, size_t n) {
    size_t i = 0;
#if AXL_HAVE_VEC
    for (; i + 8 <= n; i += 8)
        axl_v8_store(out + i, axl_v8_expf(axl_v8_load(x + i) - V8(m)));
#endif
    for (; i < n; i++)
        out[i] = axl_expf(x[i] - m);
}

#endif
