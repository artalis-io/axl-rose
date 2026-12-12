/*
 * XLM-R large encoder: weight binding and the canonical scalar forward pass.
 * Copyright 2026 Artalis. Licensed under the Apache License, Version 2.0.
 */
#include <stdio.h>
#include <string.h>

#include "encoder.h"
#include "kernels.h"
#include "kernels_vec.h"

#define H AXL_HIDDEN
#define LN_EPS 1e-5f

/* ---- binding ---------------------------------------------------------------- */

typedef struct {
    const axl_safetensors *st;
    size_t used;
    axl_status status;
} binder;

static const float *want(binder *b, const char *name, uint64_t d0, uint64_t d1) {
    if (b->status)
        return NULL;
    const axl_tensor *t = axl_safetensors_find(b->st, name);
    int ok = t && t->dtype == AXL_DTYPE_F32 &&
             (d1 ? (t->rank == 2 && t->shape[0] == d0 && t->shape[1] == d1)
                 : (t->rank == 1 && t->shape[0] == d0));
    if (!ok) {
        b->status = axl_fail(
            AXL_ERROR_MODEL, "model.safetensors: tensor %s missing or not F32 [%llu%s%llu]", name,
            (unsigned long long)d0, d1 ? "," : "", (unsigned long long)(d1 ? d1 : 0));
        return NULL;
    }
    b->used++;
    return t->data;
}

axl_status axl_encoder_bind(const axl_safetensors *st, axl_model_kind kind,
                            axl_encoder_weights *w) {
    memset(w, 0, sizeof *w);
    binder b = {st, 0, AXL_OK};
    char n[96];
    w->word = want(&b, "embeddings.word_embeddings.weight", AXL_VOCAB, H);
    w->pos = want(&b, "embeddings.position_embeddings.weight", AXL_POSITIONS, H);
    w->type = want(&b, "embeddings.token_type_embeddings.weight", 1, H);
    w->ln_w = want(&b, "embeddings.LayerNorm.weight", H, 0);
    w->ln_b = want(&b, "embeddings.LayerNorm.bias", H, 0);
    for (int i = 0; i < AXL_LAYERS; i++) {
        axl_layer_weights *L = &w->layer[i];
#define T(field, suffix, d0, d1)                                                                   \
    snprintf(n, sizeof n, "encoder.layer.%d.%s", i, suffix);                                       \
    L->field = want(&b, n, d0, d1)
        T(wq, "attention.self.query.weight", H, H);
        T(bq, "attention.self.query.bias", H, 0);
        T(wk, "attention.self.key.weight", H, H);
        T(bk, "attention.self.key.bias", H, 0);
        T(wv, "attention.self.value.weight", H, H);
        T(bv, "attention.self.value.bias", H, 0);
        T(wo, "attention.output.dense.weight", H, H);
        T(bo, "attention.output.dense.bias", H, 0);
        T(ln1_w, "attention.output.LayerNorm.weight", H, 0);
        T(ln1_b, "attention.output.LayerNorm.bias", H, 0);
        T(wi, "intermediate.dense.weight", AXL_FFN, H);
        T(bi, "intermediate.dense.bias", AXL_FFN, 0);
        T(wo2, "output.dense.weight", H, AXL_FFN);
        T(bo2, "output.dense.bias", H, 0);
        T(ln2_w, "output.LayerNorm.weight", H, 0);
        T(ln2_b, "output.LayerNorm.bias", H, 0);
#undef T
    }
    if (kind == AXL_MODEL_BGE_M3) {
        w->sparse_w = want(&b, "sparse_linear.weight", 1, H);
        w->sparse_b = want(&b, "sparse_linear.bias", 1, 0);
    } else if (kind == AXL_MODEL_BGE_RERANKER_V2_M3) {
        w->cls_w = want(&b, "classifier.dense.weight", H, H);
        w->cls_b = want(&b, "classifier.dense.bias", H, 0);
        w->out_w = want(&b, "classifier.out_proj.weight", 1, H);
        w->out_b = want(&b, "classifier.out_proj.bias", 1, 0);
    } else
        return axl_fail(AXL_ERROR_INVALID_ARGUMENT, "unknown model kind %u", (unsigned)kind);
    if (b.status)
        return b.status;
    if (b.used != st->count)
        return axl_fail(AXL_ERROR_MODEL, "model.safetensors: %zu unexpected tensors",
                        st->count - b.used);
    return AXL_OK;
}

/* ---- execution ---------------------------------------------------------------- */

static void serial_for(void *context, size_t n, axl_task_fn fn, void *arg) {
    (void)context;
    if (n)
        fn(arg, 0, n);
}

const axl_exec axl_exec_serial = {NULL, serial_for, NULL}; /* scalar reference tiles */

axl_status axl_workspace_init(axl_workspace *ws, const axl_alloc *a, size_t max_tokens) {
    memset(ws, 0, sizeof *ws);
    if (max_tokens < 2 || max_tokens > AXL_MAX_TOKENS)
        return axl_fail(AXL_ERROR_INVALID_ARGUMENT, "workspace: max_tokens must be 2..%d",
                        AXL_MAX_TOKENS);
    ws->max_tokens = max_tokens;
    float **bufs[] = {&ws->x, &ws->q, &ws->k, &ws->v, &ws->ctx, &ws->tmp};
    for (size_t i = 0; i < sizeof bufs / sizeof bufs[0]; i++)
        if (!(*bufs[i] = axl_calloc(a, max_tokens * H, sizeof(float))))
            goto oom;
    if (!(ws->ffn = axl_calloc(a, max_tokens * AXL_FFN, sizeof(float))))
        goto oom;
    if (!(ws->row_pos = axl_calloc(a, max_tokens, sizeof(uint32_t))) ||
        !(ws->row_kb = axl_calloc(a, max_tokens, sizeof(uint32_t))) ||
        !(ws->row_ke = axl_calloc(a, max_tokens, sizeof(uint32_t))))
        goto oom;
    return AXL_OK;
oom:
    axl_workspace_free(ws, a);
    return axl_fail(AXL_ERROR_OUT_OF_MEMORY, "workspace: out of memory for %zu tokens", max_tokens);
}

void axl_workspace_free(axl_workspace *ws, const axl_alloc *a) {
    axl_free(a, ws->x);
    axl_free(a, ws->q);
    axl_free(a, ws->k);
    axl_free(a, ws->v);
    axl_free(a, ws->ctx);
    axl_free(a, ws->tmp);
    axl_free(a, ws->ffn);
    axl_free(a, ws->row_pos);
    axl_free(a, ws->row_kb);
    axl_free(a, ws->row_ke);
    memset(ws, 0, sizeof *ws);
}

/* ---- kernels ------------------------------------------------------------------ */

/* y = x W^T + b for n rows, as (16-row block, 64-output block) tasks of tiles. */
typedef struct {
    const float *x, *w, *b;
    float *y;
    size_t n, in, out, gelu;
    axl_linear_tile_fn tile;
} linear_task;

enum { OUT_BLOCK = 64, ROW_BLOCK = 16, KEY_BLOCK = 64 };

static void linear_run(void *arg, size_t begin, size_t end) {
    const linear_task *t = arg;
    size_t rblocks = (t->n + ROW_BLOCK - 1) / ROW_BLOCK;
    for (size_t k = begin; k < end; k++) {
        /* Output block outer, row block inner: consecutive tasks reuse one
         * weight block (64 rows of W) from cache while the activations stream. */
        size_t r0 = (k % rblocks) * ROW_BLOCK, o0 = (k / rblocks) * OUT_BLOCK;
        size_t r1 = r0 + ROW_BLOCK < t->n ? r0 + ROW_BLOCK : t->n;
        t->tile(t->x, t->in, t->w, t->b, t->y, t->out, r0, r1, o0, o0 + OUT_BLOCK, (int)t->gelu);
    }
}

static void linear(const axl_exec *ex, const float *x, size_t n, const float *w, const float *b,
                   float *y, size_t in, size_t out, int gelu) {
    linear_task t = {x,
                     w,
                     b,
                     y,
                     n,
                     in,
                     out,
                     (size_t)gelu,
                     ex->linear ? ex->linear : axl_linear_select("scalar", NULL)};
    size_t rblocks = (n + ROW_BLOCK - 1) / ROW_BLOCK;
    ex->parallel_for(ex->context, rblocks * (out / OUT_BLOCK), linear_run, &t);
}

/* x = LayerNorm(a + x) row-wise (a == NULL: x = LayerNorm(x)). */
typedef struct {
    const float *a, *w, *b;
    float *x;
} ln_task;

static void layernorm_row(float *row, const float *w, const float *b) {
    float mean = axl_sum8(row, H) / (float)H;
    float d[H];
    for (size_t i = 0; i < H; i++)
        d[i] = row[i] - mean;
    float var = axl_dot8(d, d, H) / (float)H;
    float inv = 1.0f / sqrtf(var + LN_EPS);
    for (size_t i = 0; i < H; i++)
        row[i] = d[i] * inv * w[i] + b[i];
}

static void ln_run(void *arg, size_t begin, size_t end) {
    const ln_task *t = arg;
    for (size_t r = begin; r < end; r++) {
        float *row = t->x + r * H;
        if (t->a)
            for (size_t i = 0; i < H; i++)
                row[i] = t->a[r * H + i] + row[i];
        layernorm_row(row, t->w, t->b);
    }
}

typedef struct {
    float *y;
} ffn_task;

static void gelu_run(void *arg, size_t begin, size_t end) {
    const ffn_task *t = arg;
    axl_gelu_inplace(t->y + begin * AXL_FFN, (end - begin) * AXL_FFN);
}

typedef struct {
    const uint32_t *ids, *pos; /* pos: position of each row within its own sequence */
    const axl_encoder_weights *w;
    float *x;
} emb_task;

static void emb_run(void *arg, size_t begin, size_t end) {
    const emb_task *t = arg;
    for (size_t r = begin; r < end; r++) {
        const float *we = t->w->word + (size_t)t->ids[r] * H,
                    *pe = t->w->pos + ((size_t)t->pos[r] + 2) * H;
        float *row = t->x + r * H;
        for (size_t i = 0; i < H; i++)
            row[i] = (we[i] + t->w->type[i]) + pe[i];
        layernorm_row(row, t->w->ln_w, t->w->ln_b);
    }
}

/* Attention for (head, row) tasks over packed sequences: row r attends to the
 * keys [kb[r], ke[r]) of its own sequence. Scores for one query live in a
 * stack buffer of AXL_MAX_TOKENS floats (32 KiB), so memory is O(n) per task. */
typedef struct {
    const float *q, *k, *v;
    float *ctx;
    size_t n;                /* total rows */
    const uint32_t *kb, *ke; /* per-row key range */
} attn_task;

static void attn_run(void *arg, size_t begin, size_t end) {
    const attn_task *t = arg;
    float s[AXL_MAX_TOKENS];
    for (size_t task = begin; task < end; task++) {
        size_t h = task / t->n, i = task % t->n, off = h * AXL_HEAD_DIM;
        size_t kb = t->kb[i], len = t->ke[i] - kb;
        const float *qi = t->q + i * H + off, *kbase = t->k + kb * H + off,
                    *vbase = t->v + kb * H + off;
        float m = -INFINITY;
        axl_scores64(qi, kbase, H, len, 0.125f, s); /* bit-identical to axl_dot8 per key */
        for (size_t j = 0; j < len; j++)
            if (s[j] > m)
                m = s[j];
        /* Keys are accumulated in blocks of KEY_BLOCK (sequential inside a
         * block, blocks then added in order). Plain sequential accumulation
         * over 8k keys lost ~1e-3 relative accuracy against the reference. */
        float l = 0, acc[AXL_HEAD_DIM] = {0};
        for (size_t j0 = 0; j0 < len; j0 += KEY_BLOCK) {
            size_t j1 = j0 + KEY_BLOCK < len ? j0 + KEY_BLOCK : len;
            float bl = 0, bacc[AXL_HEAD_DIM] = {0}, pe[KEY_BLOCK];
            axl_expf_shifted(s + j0, m, pe, j1 - j0); /* vectorised, bit-identical to axl_expf */
            for (size_t j = j0; j < j1; j++) {
                float p = pe[j - j0];
                bl = bl + p;
                const float *vj = vbase + j * H;
                for (size_t d = 0; d < AXL_HEAD_DIM; d++)
                    bacc[d] = bacc[d] + p * vj[d];
            }
            l = l + bl;
            for (size_t d = 0; d < AXL_HEAD_DIM; d++)
                acc[d] = acc[d] + bacc[d];
        }
        float *out = t->ctx + i * H + off;
        for (size_t d = 0; d < AXL_HEAD_DIM; d++)
            out[d] = acc[d] / l;
    }
}

axl_status axl_pack_rows(const size_t *offsets, size_t nseq, size_t max_rows, uint32_t *pos,
                         uint32_t *kb, uint32_t *ke, size_t *rows) {
    *rows = 0;
    if (nseq < 1 || offsets[0] != 0)
        return axl_fail(AXL_ERROR_INTERNAL, "forward: bad sequence offsets");
    size_t n = offsets[nseq];
    if (n < 1 || n > max_rows)
        return axl_fail(AXL_ERROR_REQUEST, "batch of %zu tokens exceeds the workspace (%zu)", n,
                        max_rows);
    /* Validate every offset before writing any row. */
    for (size_t q = 0; q < nseq; q++)
        if (offsets[q + 1] <= offsets[q] || offsets[q + 1] > n ||
            offsets[q + 1] - offsets[q] > AXL_MAX_TOKENS)
            return axl_fail(AXL_ERROR_REQUEST, "sequence %zu has an invalid length", q);
    for (size_t q = 0; q < nseq; q++)
        for (size_t r = offsets[q]; r < offsets[q + 1]; r++) {
            pos[r] = (uint32_t)(r - offsets[q]);
            kb[r] = (uint32_t)offsets[q];
            ke[r] = (uint32_t)offsets[q + 1];
        }
    *rows = n;
    return AXL_OK;
}

axl_status axl_encoder_forward_batch(const axl_encoder_weights *w, const axl_exec *ex,
                                     axl_workspace *ws, const uint32_t *ids, const size_t *offsets,
                                     size_t nseq, axl_layer_hook hook, void *hook_context) {
    size_t n;
    axl_status st =
        axl_pack_rows(offsets, nseq, ws->max_tokens, ws->row_pos, ws->row_kb, ws->row_ke, &n);
    if (st)
        return st;
    for (size_t i = 0; i < n; i++)
        if (ids[i] >= AXL_VOCAB)
            return axl_fail(AXL_ERROR_REQUEST, "token id %u out of range", ids[i]);
    if (!ex)
        ex = &axl_exec_serial;

    emb_task et = {ids, ws->row_pos, w, ws->x};
    ex->parallel_for(ex->context, n, emb_run, &et);
    if (hook)
        hook(hook_context, 0, ws->x, n);

    for (int li = 0; li < AXL_LAYERS; li++) {
        const axl_layer_weights *L = &w->layer[li];
        linear(ex, ws->x, n, L->wq, L->bq, ws->q, H, H, 0);
        linear(ex, ws->x, n, L->wk, L->bk, ws->k, H, H, 0);
        linear(ex, ws->x, n, L->wv, L->bv, ws->v, H, H, 0);
        attn_task at = {ws->q, ws->k, ws->v, ws->ctx, n, ws->row_kb, ws->row_ke};
        ex->parallel_for(ex->context, AXL_HEADS * n, attn_run, &at);
        linear(ex, ws->ctx, n, L->wo, L->bo, ws->tmp, H, H, 0);
        ln_task l1 = {ws->tmp, L->ln1_w, L->ln1_b, ws->x};
        ex->parallel_for(ex->context, n, ln_run, &l1);
        linear(ex, ws->x, n, L->wi, L->bi, ws->ffn, H, AXL_FFN, 0);
        ffn_task ft = {ws->ffn};
        ex->parallel_for(ex->context, n, gelu_run, &ft); /* vectorised, bit-identical to axl_gelu */
        linear(ex, ws->ffn, n, L->wo2, L->bo2, ws->tmp, AXL_FFN, H, 0);
        ln_task l2 = {ws->tmp, L->ln2_w, L->ln2_b, ws->x};
        ex->parallel_for(ex->context, n, ln_run, &l2);
        if (hook)
            hook(hook_context, li + 1, ws->x, n);
    }
    return AXL_OK;
}

axl_status axl_encoder_forward(const axl_encoder_weights *w, const axl_exec *ex, axl_workspace *ws,
                               const uint32_t *ids, size_t n, axl_layer_hook hook,
                               void *hook_context) {
    size_t offsets[2] = {0, n};
    if (n < 1 || n > ws->max_tokens)
        return axl_fail(AXL_ERROR_REQUEST, "sequence of %zu tokens exceeds the workspace (%zu)", n,
                        ws->max_tokens);
    return axl_encoder_forward_batch(w, ex, ws, ids, offsets, 1, hook, hook_context);
}

/* ---- heads -------------------------------------------------------------------- */

void axl_head_dense(const float *h, float out[AXL_HIDDEN]) {
    float norm = sqrtf(axl_dot8(h, h, H));
    /* torch.nn.functional.normalize: x / max(||x||, eps), eps = 1e-12 */
    if (norm < 1e-12f)
        norm = 1e-12f;
    for (size_t i = 0; i < H; i++)
        out[i] = h[i] / norm;
}

void axl_head_sparse_tokens(const axl_encoder_weights *w, const float *h, size_t n,
                            float *weights) {
    for (size_t t = 0; t < n; t++) {
        float v = axl_dot8(h + t * H, w->sparse_w, H) + w->sparse_b[0];
        weights[t] = v > 0 ? v : 0;
    }
}

float axl_head_rerank(const axl_encoder_weights *w, const float *h) {
    float d[H];
    for (size_t o = 0; o < H; o++)
        d[o] = axl_tanhf(axl_dot8(h, w->cls_w + o * H, H) + w->cls_b[o]);
    return axl_dot8(d, w->out_w, H) + w->out_b[0];
}
