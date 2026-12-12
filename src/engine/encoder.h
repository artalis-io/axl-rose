/*
 * XLM-R large encoder (BGE-M3, bge-reranker-v2-m3): weights binding and the
 * canonical scalar forward pass.
 * Copyright 2026 Artalis. Licensed under the Apache License, Version 2.0.
 */
#ifndef XLM_ENCODER_H
#define XLM_ENCODER_H

#include "internal.h"

typedef struct {
    const float *wq, *bq, *wk, *bk, *wv, *bv; /* [H,H] row-major [out,in], [H] */
    const float *wo, *bo, *ln1_w, *ln1_b;
    const float *wi, *bi;                   /* [FFN,H], [FFN] */
    const float *wo2, *bo2, *ln2_w, *ln2_b; /* [H,FFN], [H] */
} xlm_layer_weights;

typedef struct {
    const float *word, *pos, *type, *ln_w, *ln_b;
    xlm_layer_weights layer[XLM_LAYERS];
    /* heads (NULL when absent) */
    const float *sparse_w, *sparse_b;           /* [1,H], [1] (BGE-M3) */
    const float *cls_w, *cls_b, *out_w, *out_b; /* [H,H], [H], [1,H], [1] (reranker) */
} xlm_encoder_weights;

/* Binds and validates every tensor (name, F32, exact shape). `kind` selects
 * the expected heads; any missing or extra tensor is an XLM_ERROR_MODEL. */
xlm_status xlm_encoder_bind(const xlm_safetensors *st, xlm_model_kind kind, xlm_encoder_weights *w);

/* Linear tile: y[r, o] = act(x[r] . w[o] + b[o]) for r in [r0, r1), o in [o0, o1);
 * x is [*, in], y is [*, out] row-major; in is a multiple of 8. Every backend is
 * bit-identical to xlm_dot8 (src/engine/kernels_linear.c). */
typedef void (*xlm_linear_tile_fn)(const float *x, size_t in, const float *w, const float *b,
                                   float *y, size_t out, size_t r0, size_t r1, size_t o0, size_t o1,
                                   int gelu);

/* Best available backend ("neon", "avx2", "scalar"), or the named one if
 * available; NULL if a named backend is unavailable. *chosen gets its name. */
xlm_linear_tile_fn xlm_linear_select(const char *name, const char **chosen);
/* Nonzero for a canonical tier's name ("neon", "avx2", "scalar"). */
int xlm_linear_canonical(const char *name);
/* Nonzero when the kernels were compiled with floating-point contraction
 * (for example -ffp-contract=fast, which overrides the pragmas): canonical
 * tiers would not give canonical bits (2026-12-12 axis audit). */
int xlm_linear_contracted(void);

/* Parallel execution. parallel_for must call fn(arg, b, e) for disjoint
 * [b, e) ranges covering [0, n) and return when all have finished. Results
 * never depend on how the range is split. */
typedef struct {
    void *context;
    void (*parallel_for)(void *context, size_t n, xlm_task_fn fn, void *arg);
    xlm_linear_tile_fn linear; /* NULL: scalar reference tiles */
} xlm_exec;

/* The single-threaded reference executor. */
extern const xlm_exec xlm_exec_serial;

/* Workspace for sequences of up to max_tokens tokens. */
typedef struct {
    size_t max_tokens;
    float *x, *q, *k, *v, *ctx, *tmp, *ffn; /* activations */
    uint32_t *row_pos, *row_kb, *row_ke;    /* per packed row: position, key range */
} xlm_workspace;

xlm_status xlm_workspace_init(xlm_workspace *ws, const xlm_alloc *a, size_t max_tokens);
void xlm_workspace_free(xlm_workspace *ws, const xlm_alloc *a);

/* The packed-row layout, shared by the CPU encoder and the CUDA backend:
 * checks that offsets[0] == 0, that every sequence has 1..XLM_MAX_TOKENS rows
 * and that the n = offsets[nseq] rows fit max_rows, before writing anything;
 * then gives each row r of sequence q its position r - offsets[q] and its
 * key range [offsets[q], offsets[q + 1]). Returns n through *rows. */
xlm_status xlm_pack_rows(const size_t *offsets, size_t nseq, size_t max_rows, uint32_t *pos,
                         uint32_t *kb, uint32_t *ke, size_t *rows);

/* Runs the encoder on ids[0..n) (n <= ws->max_tokens, ids include <s>/</s>),
 * leaving the final hidden states in ws->x ([n, H]). If `layer_out` is not
 * NULL it is called after the embeddings (layer 0) and after every layer. */
typedef void (*xlm_layer_hook)(void *context, int layer, const float *hidden, size_t n);
xlm_status xlm_encoder_forward(const xlm_encoder_weights *w, const xlm_exec *ex, xlm_workspace *ws,
                               const uint32_t *ids, size_t n, xlm_layer_hook hook,
                               void *hook_context);

/* Several sequences packed row-wise: sequence q occupies rows
 * [offsets[q], offsets[q+1]); offsets[nseq] <= ws->max_tokens. Each row's
 * result is bit-identical to running its sequence alone (attention never
 * crosses sequence boundaries; every other operation is per row). */
xlm_status xlm_encoder_forward_batch(const xlm_encoder_weights *w, const xlm_exec *ex,
                                     xlm_workspace *ws, const uint32_t *ids, const size_t *offsets,
                                     size_t nseq, xlm_layer_hook hook, void *hook_context);

/* Heads on final hidden states h ([n, H]). */
void xlm_head_dense(const float *h, float out[XLM_HIDDEN]); /* L2-normalised CLS */
void xlm_head_sparse_tokens(const xlm_encoder_weights *w, const float *h, size_t n,
                            float *weights); /* relu(w.h_t + b) per position */
float xlm_head_rerank(const xlm_encoder_weights *w, const float *h); /* raw logit */

/* Model internals for sessions (model.c). */
const xlm_encoder_weights *xlm_model_weights(const xlm_model *m);
const xlm_tokenizer *xlm_model_tokenizer(const xlm_model *m);
const xlm_alloc *xlm_model_alloc(const xlm_model *m);
xlm_model_kind xlm_model_kind_of(const xlm_model *m);

#endif
