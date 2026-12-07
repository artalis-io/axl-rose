/*
 * CUDA encoder backend (M4): the XLM-R forward pass on one GPU.
 * Copyright 2026 Artalis. Licensed under the Apache License, Version 2.0.
 *
 * Tolerance-qualified, not bit-identical: cuBLAS FP32 GEMMs (no TF32) and
 * FP32 kernels for embeddings, LayerNorm, exact-erf GELU and attention.
 * Heads stay on the CPU (src/engine/encoder.c), shared with the CPU tiers.
 */
#ifndef AXL_CUDA_H
#define AXL_CUDA_H

#include "encoder.h"

#ifdef __cplusplus
extern "C" {
#endif

typedef struct axl_cuda axl_cuda;

/* Uploads the encoder weights to `device` and allocates a workspace for
 * packed batches of up to max_tokens rows. */
axl_status axl_cuda_create(const axl_alloc *a, const axl_encoder_weights *w, int device,
                           size_t max_tokens, axl_cuda **out);
void axl_cuda_free(axl_cuda *c);

/* Runs the encoder on packed sequences (as axl_encoder_forward_batch) and
 * copies final hidden states into hidden ([n, H] host rows). With cls_only,
 * only each sequence's first row (offsets[q]) is copied; other rows are
 * left untouched. Clears this thread's pending CUDA launch error first.
 *
 * Create, forward and free select c->device and restore the calling thread's
 * previously current device before returning. One axl_cuda is used by one
 * thread at a time (the session's rule). */
axl_status axl_cuda_forward(axl_cuda *c, const uint32_t *ids, const size_t *offsets, size_t nseq,
                            int cls_only, float *hidden);

/* Device name for diagnostics (static storage inside c). */
const char *axl_cuda_device_name(const axl_cuda *c);

#ifdef __cplusplus
}
#endif
#endif
