/*
 * Canonical scalar math for the Xlm Rose reference backend.
 *
 * Every function here defines the bits the reference produces: IEEE
 * additions, multiplications, divisions and sqrt in a fixed order, no libm
 * transcendental functions and no fused multiply-add (build with
 * -ffp-contract=off; clang also honours the pragma below). Reductions use
 * eight independent accumulator lanes (lane = index mod 8) combined as
 * ((l0+l1)+(l2+l3))+((l4+l5)+(l6+l7)), so 2x4-lane NEON and 8-lane AVX
 * kernels can reproduce them exactly.
 *
 * Copyright 2026 Artalis. Licensed under the Apache License, Version 2.0.
 *
 * xlm_expf and xlm_tanhf are adapted from Jev Bush's strict dg_expf and
 * dg_tanhf (0BSD), which follow Cephes. xlm_erff is a port of FreeBSD msun s_erff.c (fdlibm):
 *   Copyright (C) 1993 by Sun Microsystems, Inc. All rights reserved.
 *   Developed at SunPro, a Sun Microsystems, Inc. business.
 *   Permission to use, copy, modify, and distribute this software is freely
 *   granted, provided that this notice is preserved.
 *   Conversion to float by Ian Lance Taylor, Cygnus Support.
 */
#ifndef XLM_KERNELS_H
#define XLM_KERNELS_H

#include <float.h>
#include <math.h>
#include <stddef.h>
#include <stdint.h>
#include <string.h>

/* The canonical bits assume every float operation rounds to float. x87
 * (32-bit x86 without SSE2 math) evaluates in extended precision, which
 * would change them silently (2026-12-12 axis audit). */
#if defined(FLT_EVAL_METHOD) && FLT_EVAL_METHOD != 0
#error                                                                                             \
    "Xlm Rose's canonical numerics need FLT_EVAL_METHOD == 0 (on 32-bit x86: -msse2 -mfpmath=sse)."
#endif

#if defined(__clang__)
#pragma STDC FP_CONTRACT OFF
#elif defined(_MSC_VER)
#pragma fp_contract(off)
#endif

static inline float xlm_f32_bits(uint32_t u) {
    float x;
    memcpy(&x, &u, sizeof x);
    return x;
}

/* Nonzero when the translation unit is compiled with floating-point
 * contraction (a * b + c fused): canonical bits would then differ. The
 * square of 1 + 2^-12 needs rounding; fused, adding -(1 + 2^-11) gives
 * exactly its rounding error 2^-24, unfused 0 or (rounding upward) 2^-23,
 * whatever the caller's rounding mode. The inputs pass through volatile so
 * the expression is evaluated at run time, under this TU's flags. */
static inline int xlm_fp_contracts(void) {
    volatile uint32_t ua = 0x3F800800u, uc = 0xBF801000u;
    float a = xlm_f32_bits(ua), c = xlm_f32_bits(uc);
    return a * a + c == xlm_f32_bits(0x33800000u); /* 2^-24 */
}

static inline uint32_t xlm_bits_f32(float x) {
    uint32_t u;
    memcpy(&u, &x, sizeof u);
    return u;
}

/* Sum of a[i]*b[i], n a multiple of 8, canonical lane order. */
static inline float xlm_dot8(const float *a, const float *b, size_t n) {
    float l0 = 0, l1 = 0, l2 = 0, l3 = 0, l4 = 0, l5 = 0, l6 = 0, l7 = 0;
    for (size_t i = 0; i < n; i += 8) {
        l0 = l0 + a[i] * b[i];
        l1 = l1 + a[i + 1] * b[i + 1];
        l2 = l2 + a[i + 2] * b[i + 2];
        l3 = l3 + a[i + 3] * b[i + 3];
        l4 = l4 + a[i + 4] * b[i + 4];
        l5 = l5 + a[i + 5] * b[i + 5];
        l6 = l6 + a[i + 6] * b[i + 6];
        l7 = l7 + a[i + 7] * b[i + 7];
    }
    return ((l0 + l1) + (l2 + l3)) + ((l4 + l5) + (l6 + l7));
}

/* Sum of a[i], n a multiple of 8, canonical lane order. */
static inline float xlm_sum8(const float *a, size_t n) {
    float l0 = 0, l1 = 0, l2 = 0, l3 = 0, l4 = 0, l5 = 0, l6 = 0, l7 = 0;
    for (size_t i = 0; i < n; i += 8) {
        l0 = l0 + a[i];
        l1 = l1 + a[i + 1];
        l2 = l2 + a[i + 2];
        l3 = l3 + a[i + 3];
        l4 = l4 + a[i + 4];
        l5 = l5 + a[i + 5];
        l6 = l6 + a[i + 6];
        l7 = l7 + a[i + 7];
    }
    return ((l0 + l1) + (l2 + l3)) + ((l4 + l5) + (l6 + l7));
}

/* e^x: Cephes-style range reduction and minimax polynomial (from Jev Bush). */
static inline float xlm_expf(float x) {
    if (x != x)
        return x;
    if (x > 88.72283935546875f)
        return INFINITY;
    if (x < -103.97207641601562f)
        return 0;
    int e = (int)(x * 1.44269504088896341f + (x < 0 ? -0.5f : 0.5f));
    float n = (float)e;
    float r = x - n * 0.693359375f;
    r = r - n * -2.12194440e-4f;
    float p = 1.9875691500e-4f;
    p = p * r + 1.3981999507e-3f;
    p = p * r + 8.3334519073e-3f;
    p = p * r + 4.1665795894e-2f;
    p = p * r + 1.6666665459e-1f;
    p = p * r + 5.0000001201e-1f;
    p = p * (r * r) + r + 1.0f;
    if (e > 127)
        return p * xlm_f32_bits(254u << 23) * 2.0f;
    if (e < -126)
        return p * xlm_f32_bits((uint32_t)(e + 253) << 23) * 0x1p-126f;
    return p * xlm_f32_bits((uint32_t)(e + 127) << 23);
}

/* tanh(x): odd polynomial below 0.625, 1 - 2/(e^2|x| + 1) above, +-1 from 10
 * (from Jev Bush's strict dg_tanhf). */
static inline float xlm_tanhf(float x) {
    float a = x < 0 ? -x : x;
    if (a < 0x1p-12f)
        return x;
    if (a < 0.625f) {
        float z = x * x, p = -5.70498872745e-3f;
        p = p * z + 2.06390887954e-2f;
        p = p * z - 5.37397155531e-2f;
        p = p * z + 1.33314422036e-1f;
        p = p * z - 3.33332819422e-1f;
        return p * z * x + x;
    }
    if (a >= 10.0f)
        return x < 0 ? -1.0f : 1.0f;
    float t = 1.0f - 2.0f / (xlm_expf(a + a) + 1.0f);
    return x < 0 ? -t : t;
}

/* erf(x): fdlibm s_erff.c, with xlm_expf in place of expf. */
static inline float xlm_erff(float x) {
    static const float erx = 8.42697144e-01f, efx = 1.28379166e-01f, efx8 = 1.02703333e+00f,
                       pp0 = 1.28379166e-01f, pp1 = -3.36030394e-01f, pp2 = -1.86261395e-03f,
                       qq1 = 3.12324315e-01f, qq2 = 2.16070414e-02f, qq3 = -1.98859372e-03f,
                       pa0 = 3.65041046e-06f, pa1 = 4.15109307e-01f, pa2 = -2.09395722e-01f,
                       pa3 = 8.67677554e-02f, qa1 = 4.95560974e-01f, qa2 = 3.71248513e-01f,
                       qa3 = 3.92478965e-02f, ra0 = -9.88156721e-03f, ra1 = -5.43658376e-01f,
                       ra2 = -1.66828310e+00f, ra3 = -6.91554189e-01f, sa1 = 4.48581553e+00f,
                       sa2 = 4.10799170e+00f, sa3 = 5.53855181e-01f, rb0 = -9.86496918e-03f,
                       rb1 = -5.48049808e-01f, rb2 = -1.84115684e+00f, sb1 = 4.87132740e+00f,
                       sb2 = 3.04982710e+00f, sb3 = -7.61900663e-01f, tiny = 1e-30f;
    int32_t hx = (int32_t)xlm_bits_f32(x), ix = hx & 0x7fffffff;
    if (ix >= 0x7f800000) {
        int32_t i = (int32_t)(((uint32_t)hx >> 31) << 1);
        return (float)(1 - i) + 1.0f / x;
    }
    if (ix < 0x3f580000) {
        if (ix < 0x38800000) {
            if (ix < 0x04000000)
                return (8 * x + efx8 * x) / 8;
            return x + efx * x;
        }
        float z = x * x, r = pp0 + z * (pp1 + z * pp2), s = 1.0f + z * (qq1 + z * (qq2 + z * qq3));
        return x + x * (r / s);
    }
    if (ix < 0x3fa00000) {
        float s = fabsf(x) - 1.0f;
        float P = pa0 + s * (pa1 + s * (pa2 + s * pa3)), Q = 1.0f + s * (qa1 + s * (qa2 + s * qa3));
        return hx >= 0 ? erx + P / Q : -erx - P / Q;
    }
    if (ix >= 0x40800000)
        return hx >= 0 ? 1.0f - tiny : tiny - 1.0f;
    x = fabsf(x);
    float s = 1.0f / (x * x), R, S;
    if (ix < 0x4036db8c) {
        R = ra0 + s * (ra1 + s * (ra2 + s * ra3));
        S = 1.0f + s * (sa1 + s * (sa2 + s * sa3));
    } else {
        R = rb0 + s * (rb1 + s * rb2);
        S = 1.0f + s * (sb1 + s * (sb2 + s * sb3));
    }
    float z = xlm_f32_bits((uint32_t)hx & 0xffffe000u);
    float r = xlm_expf(-z * z - 0.5625f) * xlm_expf((z - x) * (z + x) + R / S);
    return hx >= 0 ? 1.0f - r / x : r / x - 1.0f;
}

/* Exact GELU, 0.5 x (1 + erf(x / sqrt 2)), as torch.nn.functional.gelu (approximate="none"). */
static inline float xlm_gelu(float x) {
    return 0.5f * x * (1.0f + xlm_erff(x * 0.70710678118654752f));
}

#endif
