/*
 * Budget and scheduling arithmetic: pair truncation, rerank defaults, packed
 * batches and thread-pool chunks. Pure functions, shared by the tokenizer and
 * the engine, and exported by the formal drivers (formal/budget, formal/pool)
 * whose Lean proofs cover exactly this code.
 * Copyright 2026 Artalis. Licensed under the Apache License, Version 2.0.
 */
#include "internal.h"

void axl_pair_truncation(size_t n1, size_t n2, size_t m, size_t *k1, size_t *k2) {
    *k1 = n1;
    *k2 = n2;
    if (n1 + n2 <= m)
        return;
    /* Hugging Face tokenizers, TruncationStrategy::LongestFirst. */
    size_t lo = n1 < n2 ? n1 : n2, hi;
    bool swap = n1 > n2;
    if (lo > m)
        hi = lo;
    else
        hi = lo > m - lo ? lo : m - lo;
    if (lo + hi > m) {
        lo = m / 2;
        hi = lo + m % 2;
    }
    size_t c1 = swap ? hi : lo, c2 = swap ? lo : hi;
    if (c1 < n1)
        *k1 = c1;
    if (c2 < n2)
        *k2 = c2;
}

void axl_rerank_defaults(size_t session_max, uint32_t *max_tokens, uint32_t *max_query_tokens) {
    if (!*max_tokens)
        *max_tokens = session_max < 1024 ? (uint32_t)session_max : 1024u;
    if (!*max_query_tokens && *max_tokens >= 6)
        *max_query_tokens = *max_tokens - 5 < 256 ? *max_tokens - 5 : 256u;
}

size_t axl_pack_batch(const size_t *counts, size_t stride, size_t n, size_t first, size_t budget) {
    size_t i = first, rows = 0;
    while (i < n) {
        size_t c = *(const size_t *)(const void *)((const char *)counts + i * stride);
        if (i > first && rows + c > budget)
            break;
        rows += c;
        i++;
    }
    return i;
}

size_t axl_pool_chunk(size_t n, size_t threads) {
    size_t parts = threads * 4;
    return n / parts ? n / parts : 1;
}

size_t axl_pool_claim_end(size_t next, size_t total, size_t chunk) {
    return next + chunk < total ? next + chunk : total;
}
