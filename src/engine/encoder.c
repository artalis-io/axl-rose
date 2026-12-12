/*
 * XLM-R large encoder: weight binding and the canonical scalar forward pass.
 * Copyright 2026 Artalis. Licensed under the Apache License, Version 2.0.
 */
#include <stdio.h>
#include <string.h>

#include "encoder.h"
#include "kernels.h"
#include "kernels_vec.h"

#define H XLM_HIDDEN
#define LN_EPS 1e-5f

/* ---- binding ---------------------------------------------------------------- */

typedef struct {
    const xlm_safetensors *st;
    size_t used;
    xlm_status status;
} binder;

static const float *want(binder *b, const char *name, uint64_t d0, uint64_t d1) {
    if (b->status)
        return NULL;
    const xlm_tensor *t = xlm_safetensors_find(b->st, name);
    int ok = t && t->dtype == XLM_DTYPE_F32 &&
             (d1 ? (t->rank == 2 && t->shape[0] == d0 && t->shape[1] == d1)
                 : (t->rank == 1 && t->shape[0] == d0));
    if (!ok) {
        b->status = xlm_fail(
            XLM_ERROR_MODEL, "model.safetensors: tensor %s missing or not F32 [%llu%s%llu]", name,
            (unsigned long long)d0, d1 ? "," : "", (unsigned long long)(d1 ? d1 : 0));
        return NULL;
    }
    b->used++;
    return t->data;
}

xlm_status xlm_encoder_bind(const xlm_safetensors *st, xlm_model_kind kind,
                            xlm_encoder_weights *w) {
    memset(w, 0, sizeof *w);
    binder b = {st, 0, XLM_OK};
    char n[96];
    w->word = want(&b, "embeddings.word_embeddings.weight", XLM_VOCAB, H);
    w->pos = want(&b, "embeddings.position_embeddings.weight", XLM_POSITIONS, H);
    w->type = want(&b, "embeddings.token_type_embeddings.weight", 1, H);
    w->ln_w = want(&b, "embeddings.LayerNorm.weight", H, 0);
    w->ln_b = want(&b, "embeddings.LayerNorm.bias", H, 0);
    for (int i = 0; i < XLM_LAYERS; i++) {
        xlm_layer_weights *L = &w->layer[i];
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
        T(wi, "intermediate.dense.weight", XLM_FFN, H);
        T(bi, "intermediate.dense.bias", XLM_FFN, 0);
        T(wo2, "output.dense.weight", H, XLM_FFN);
        T(bo2, "output.dense.bias", H, 0);
        T(ln2_w, "output.LayerNorm.weight", H, 0);
        T(ln2_b, "output.LayerNorm.bias", H, 0);
#undef T
    }
    if (kind == XLM_MODEL_BGE_M3) {
        w->sparse_w = want(&b, "sparse_linear.weight", 1, H);
        w->sparse_b = want(&b, "sparse_linear.bias", 1, 0);
    } else if (kind == XLM_MODEL_BGE_RERANKER_V2_M3) {
        w->cls_w = want(&b, "classifier.dense.weight", H, H);
        w->cls_b = want(&b, "classifier.dense.bias", H, 0);
        w->out_w = want(&b, "classifier.out_proj.weight", 1, H);
        w->out_b = want(&b, "classifier.out_proj.bias", 1, 0);
    } else
        return xlm_fail(XLM_ERROR_INVALID_ARGUMENT, "unknown model kind %u", (unsigned)kind);
    if (b.status)
        return b.status;
    if (b.used != st->count)
        return xlm_fail(XLM_ERROR_MODEL, "model.safetensors: %zu unexpected tensors",
                        st->count - b.used);
    return XLM_OK;
}

/* ---- execution ---------------------------------------------------------------- */

static void serial_for(void *context, size_t n, xlm_task_fn fn, void *arg) {
    (void)context;
    if (n)
        fn(arg, 0, n);
}

const xlm_exec xlm_exec_serial = {NULL, serial_for, NULL}; /* scalar reference tiles */

xlm_status xlm_workspace_init(xlm_workspace *ws, const xlm_alloc *a, size_t max_tokens) {
    memset(ws, 0, sizeof *ws);
    if (max_tokens < 2 || max_tokens > XLM_MAX_TOKENS)
        return xlm_fail(XLM_ERROR_INVALID_ARGUMENT, "workspace: max_tokens must be 2..%d",
                        XLM_MAX_TOKENS);
    ws->max_tokens = max_tokens;
    float **bufs[] = {&ws->x, &ws->q, &ws->k, &ws->v, &ws->ctx, &ws->tmp};
    for (size_t i = 0; i < sizeof bufs / sizeof bufs[0]; i++)
        if (!(*bufs[i] = xlm_calloc(a, max_tokens * H, sizeof(float))))
            goto oom;
    if (!(ws->ffn = xlm_calloc(a, max_tokens * XLM_FFN, sizeof(float))))
        goto oom;
    if (!(ws->row_pos = xlm_calloc(a, max_tokens, sizeof(uint32_t))) ||
        !(ws->row_kb = xlm_calloc(a, max_tokens, sizeof(uint32_t))) ||
        !(ws->row_ke = xlm_calloc(a, max_tokens, sizeof(uint32_t))))
        goto oom;
    return XLM_OK;
oom:
    xlm_workspace_free(ws, a);
    return xlm_fail(XLM_ERROR_OUT_OF_MEMORY, "workspace: out of memory for %zu tokens", max_tokens);
}

void xlm_workspace_free(xlm_workspace *ws, const xlm_alloc *a) {
    xlm_free(a, ws->x);
    xlm_free(a, ws->q);
    xlm_free(a, ws->k);
    xlm_free(a, ws->v);
    xlm_free(a, ws->ctx);
    xlm_free(a, ws->tmp);
    xlm_free(a, ws->ffn);
    xlm_free(a, ws->row_pos);
    xlm_free(a, ws->row_kb);
    xlm_free(a, ws->row_ke);
    memset(ws, 0, sizeof *ws);
}

/* ---- kernels ------------------------------------------------------------------ */

/* y = x W^T + b for n rows, as (16-row block, 64-output block) tasks of tiles. */
typedef struct {
    const float *x, *w, *b;
    float *y;
    size_t n, in, out, gelu;
    xlm_linear_tile_fn tile;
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

static void linear(const xlm_exec *ex, const float *x, size_t n, const float *w, const float *b,
                   float *y, size_t in, size_t out, int gelu) {
    linear_task t = {x,
                     w,
                     b,
                     y,
                     n,
                     in,
                     out,
                     (size_t)gelu,
                     ex->linear ? ex->linear : xlm_linear_select("scalar", NULL)};
    size_t rblocks = (n + ROW_BLOCK - 1) / ROW_BLOCK;
    ex->parallel_for(ex->context, rblocks * (out / OUT_BLOCK), linear_run, &t);
}

/* x = LayerNorm(a + x) row-wise (a == NULL: x = LayerNorm(x)). */
typedef struct {
    const float *a, *w, *b;
    float *x;
} ln_task;

static void layernorm_row(float *row, const float *w, const float *b) {
    float mean = xlm_sum8(row, H) / (float)H;
    float d[H];
    for (size_t i = 0; i < H; i++)
        d[i] = row[i] - mean;
    float var = xlm_dot8(d, d, H) / (float)H;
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
    xlm_gelu_inplace(t->y + begin * XLM_FFN, (end - begin) * XLM_FFN);
}

typedef struct {
    const uint32_t *ids, *pos; /* pos: position of each row within its own sequence */
    const xlm_encoder_weights *w;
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
 * stack buffer of XLM_MAX_TOKENS floats (32 KiB), so memory is O(n) per task. */
typedef struct {
    const float *q, *k, *v;
    float *ctx;
    size_t n;                /* total rows */
    const uint32_t *kb, *ke; /* per-row key range */
} attn_task;

static void attn_run(void *arg, size_t begin, size_t end) {
    const attn_task *t = arg;
    float s[XLM_MAX_TOKENS];
    for (size_t task = begin; task < end; task++) {
        size_t h = task / t->n, i = task % t->n, off = h * XLM_HEAD_DIM;
        size_t kb = t->kb[i], len = t->ke[i] - kb;
        const float *qi = t->q + i * H + off, *kbase = t->k + kb * H + off,
                    *vbase = t->v + kb * H + off;
        float m = -INFINITY;
        xlm_scores64(qi, kbase, H, len, 0.125f, s); /* bit-identical to xlm_dot8 per key */
        for (size_t j = 0; j < len; j++)
            if (s[j] > m)
                m = s[j];
        /* Keys are accumulated in blocks of KEY_BLOCK (sequential inside a
         * block, blocks then added in order). Plain sequential accumulation
         * over 8k keys lost ~1e-3 relative accuracy against the reference. */
        float l = 0, acc[XLM_HEAD_DIM] = {0};
        for (size_t j0 = 0; j0 < len; j0 += KEY_BLOCK) {
            size_t j1 = j0 + KEY_BLOCK < len ? j0 + KEY_BLOCK : len;
            float bl = 0, bacc[XLM_HEAD_DIM] = {0}, pe[KEY_BLOCK];
            xlm_expf_shifted(s + j0, m, pe, j1 - j0); /* vectorised, bit-identical to xlm_expf */
            for (size_t j = j0; j < j1; j++) {
                float p = pe[j - j0];
                bl = bl + p;
                const float *vj = vbase + j * H;
                for (size_t d = 0; d < XLM_HEAD_DIM; d++)
                    bacc[d] = bacc[d] + p * vj[d];
            }
            l = l + bl;
            for (size_t d = 0; d < XLM_HEAD_DIM; d++)
                acc[d] = acc[d] + bacc[d];
        }
        float *out = t->ctx + i * H + off;
        for (size_t d = 0; d < XLM_HEAD_DIM; d++)
            out[d] = acc[d] / l;
    }
}

xlm_status xlm_pack_rows(const size_t *offsets, size_t nseq, size_t max_rows, uint32_t *pos,
                         uint32_t *kb, uint32_t *ke, size_t *rows) {
    *rows = 0;
    if (nseq < 1 || offsets[0] != 0)
        return xlm_fail(XLM_ERROR_INTERNAL, "forward: bad sequence offsets");
    size_t n = offsets[nseq];
    if (n < 1 || n > max_rows)
        return xlm_fail(XLM_ERROR_REQUEST, "batch of %zu tokens exceeds the workspace (%zu)", n,
                        max_rows);
    /* Validate every offset before writing any row. */
    for (size_t q = 0; q < nseq; q++)
        if (offsets[q + 1] <= offsets[q] || offsets[q + 1] > n ||
            offsets[q + 1] - offsets[q] > XLM_MAX_TOKENS)
            return xlm_fail(XLM_ERROR_REQUEST, "sequence %zu has an invalid length", q);
    for (size_t q = 0; q < nseq; q++)
        for (size_t r = offsets[q]; r < offsets[q + 1]; r++) {
            pos[r] = (uint32_t)(r - offsets[q]);
            kb[r] = (uint32_t)offsets[q];
            ke[r] = (uint32_t)offsets[q + 1];
        }
    *rows = n;
    return XLM_OK;
}

xlm_status xlm_encoder_forward_batch(const xlm_encoder_weights *w, const xlm_exec *ex,
                                     xlm_workspace *ws, const uint32_t *ids, const size_t *offsets,
                                     size_t nseq, xlm_layer_hook hook, void *hook_context) {
    size_t n;
    xlm_status st =
        xlm_pack_rows(offsets, nseq, ws->max_tokens, ws->row_pos, ws->row_kb, ws->row_ke, &n);
    if (st)
        return st;
    for (size_t i = 0; i < n; i++)
        if (ids[i] >= XLM_VOCAB)
            return xlm_fail(XLM_ERROR_REQUEST, "token id %u out of range", ids[i]);
    if (!ex)
        ex = &xlm_exec_serial;

    emb_task et = {ids, ws->row_pos, w, ws->x};
    ex->parallel_for(ex->context, n, emb_run, &et);
    if (hook)
        hook(hook_context, 0, ws->x, n);

    for (int li = 0; li < XLM_LAYERS; li++) {
        const xlm_layer_weights *L = &w->layer[li];
        linear(ex, ws->x, n, L->wq, L->bq, ws->q, H, H, 0);
        linear(ex, ws->x, n, L->wk, L->bk, ws->k, H, H, 0);
        linear(ex, ws->x, n, L->wv, L->bv, ws->v, H, H, 0);
        attn_task at = {ws->q, ws->k, ws->v, ws->ctx, n, ws->row_kb, ws->row_ke};
        ex->parallel_for(ex->context, XLM_HEADS * n, attn_run, &at);
        linear(ex, ws->ctx, n, L->wo, L->bo, ws->tmp, H, H, 0);
        ln_task l1 = {ws->tmp, L->ln1_w, L->ln1_b, ws->x};
        ex->parallel_for(ex->context, n, ln_run, &l1);
        linear(ex, ws->x, n, L->wi, L->bi, ws->ffn, H, XLM_FFN, 0);
        ffn_task ft = {ws->ffn};
        ex->parallel_for(ex->context, n, gelu_run, &ft); /* vectorised, bit-identical to xlm_gelu */
        linear(ex, ws->ffn, n, L->wo2, L->bo2, ws->tmp, XLM_FFN, H, 0);
        ln_task l2 = {ws->tmp, L->ln2_w, L->ln2_b, ws->x};
        ex->parallel_for(ex->context, n, ln_run, &l2);
        if (hook)
            hook(hook_context, li + 1, ws->x, n);
    }
    return XLM_OK;
}

xlm_status xlm_encoder_forward(const xlm_encoder_weights *w, const xlm_exec *ex, xlm_workspace *ws,
                               const uint32_t *ids, size_t n, xlm_layer_hook hook,
                               void *hook_context) {
    size_t offsets[2] = {0, n};
    if (n < 1 || n > ws->max_tokens)
        return xlm_fail(XLM_ERROR_REQUEST, "sequence of %zu tokens exceeds the workspace (%zu)", n,
                        ws->max_tokens);
    return xlm_encoder_forward_batch(w, ex, ws, ids, offsets, 1, hook, hook_context);
}

/* ---- heads -------------------------------------------------------------------- */

void xlm_head_dense(const float *h, float out[XLM_HIDDEN]) {
    float norm = sqrtf(xlm_dot8(h, h, H));
    /* torch.nn.functional.normalize: x / max(||x||, eps), eps = 1e-12 */
    if (norm < 1e-12f)
        norm = 1e-12f;
    for (size_t i = 0; i < H; i++)
        out[i] = h[i] / norm;
}

void xlm_head_sparse_tokens(const xlm_encoder_weights *w, const float *h, size_t n,
                            float *weights) {
    for (size_t t = 0; t < n; t++) {
        float v = xlm_dot8(h + t * H, w->sparse_w, H) + w->sparse_b[0];
        weights[t] = v > 0 ? v : 0;
    }
}

float xlm_head_rerank(const xlm_encoder_weights *w, const float *h) {
    float d[H];
    for (size_t o = 0; o < H; o++)
        d[o] = xlm_tanhf(xlm_dot8(h, w->cls_w + o * H, H) + w->cls_b[o]);
    return xlm_dot8(d, w->out_w, H) + w->out_b[0];
}
