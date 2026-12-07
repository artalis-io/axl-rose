/*
 * CUDA encoder backend (M4). See axl_cuda.h for the contract.
 * Copyright 2026 Artalis. Licensed under the Apache License, Version 2.0.
 *
 * Per layer: one fused QKV GEMM, attention, output GEMM, residual + LayerNorm,
 * FFN GEMM + bias + exact GELU, FFN output GEMM, residual + LayerNorm. GEMMs
 * are cuBLAS SGEMM in FP32 (default math mode, no TF32). Attention is a tiled
 * online-softmax kernel over packed sequences: a row attends only to the keys
 * of its own sequence, so packed batching never mixes sequences.
 */
#include <cublas_v2.h>
#include <cuda_runtime.h>
#include <math.h>
#include <stdio.h>
#include <string.h>

extern "C" {
#include "axl_cuda.h"
}

#define H AXL_HIDDEN
#define HD AXL_HEAD_DIM
#define FFN AXL_FFN

namespace {

constexpr int LN_THREADS = 256;       /* 4 elements per thread for H = 1024 */
constexpr int ATT_ROWS = 16;          /* query rows (one warp each) per block */
constexpr int ATT_KEYS = 64;          /* keys per shared-memory tile */
constexpr size_t QKV = 3 * (size_t)H; /* fused projection row stride */
static_assert(H == LN_THREADS * 4, "LayerNorm kernels assume H = 1024");
static_assert(HD == 64, "attention assumes 64-dimensional heads");

struct dlayer {
    float *wqkv, *bqkv, *wo, *bo, *ln1_w, *ln1_b, *wi, *bi, *wo2, *bo2, *ln2_w, *ln2_b;
};

} // namespace

struct axl_cuda {
    const axl_alloc *alloc; /* the session's; owns this struct */
    int device;
    char name[320];
    cudaStream_t stream;
    cublasHandle_t blas;
    size_t max_tokens;
    /* weights: one device allocation */
    float *weights;
    size_t weights_used;
    float *word, *pos, *type, *ln_w, *ln_b;
    dlayer layer[AXL_LAYERS];
    /* workspace */
    float *x, *qkv, *ctx, *tmp, *ffn;
    uint32_t *d_ids;
    int *d_pos, *d_kb, *d_ke;
    uint32_t *h_ids; /* pinned staging */
    int *h_pos, *h_kb, *h_ke;
};

/* ---- errors ------------------------------------------------------------------- */

static axl_status cuda_fail(cudaError_t e, const char *what) {
    return axl_fail(e == cudaErrorMemoryAllocation ? AXL_ERROR_OUT_OF_MEMORY : AXL_ERROR_INTERNAL,
                    "cuda: %s: %s", what, cudaGetErrorString(e));
}

static axl_status blas_fail(cublasStatus_t s, const char *what) {
    return axl_fail(s == CUBLAS_STATUS_ALLOC_FAILED ? AXL_ERROR_OUT_OF_MEMORY : AXL_ERROR_INTERNAL,
                    "cublas: %s: status %d", what, (int)s);
}

#define CU(call, what)                                                                             \
    do {                                                                                           \
        cudaError_t e_ = (call);                                                                   \
        if (e_ != cudaSuccess)                                                                     \
            return cuda_fail(e_, what);                                                            \
    } while (0)
#define CB(call, what)                                                                             \
    do {                                                                                           \
        cublasStatus_t s_ = (call);                                                                \
        if (s_ != CUBLAS_STATUS_SUCCESS)                                                           \
            return blas_fail(s_, what);                                                            \
    } while (0)

/* ---- kernels ------------------------------------------------------------------- */

/* Sum over the block (LN_THREADS threads); every thread gets the result. */
__device__ float block_sum(float v, float *red) {
    for (int o = 16; o > 0; o >>= 1)
        v += __shfl_xor_sync(0xffffffffu, v, o);
    __syncthreads(); /* red may still be read by a previous call */
    if ((threadIdx.x & 31) == 0)
        red[threadIdx.x >> 5] = v;
    __syncthreads();
    float s = 0;
    for (int i = 0; i < LN_THREADS / 32; i++)
        s += red[i];
    return s;
}

/* LayerNorm of one row held as v[4] (element threadIdx.x + 256 i), eps 1e-5. */
__device__ void layernorm_store(const float v[4], const float *w, const float *b, float *out,
                                float *red) {
    float mean = block_sum(v[0] + v[1] + v[2] + v[3], red) / (float)H;
    float d[4], q = 0;
    for (int i = 0; i < 4; i++) {
        d[i] = v[i] - mean;
        q += d[i] * d[i];
    }
    float inv = 1.0f / sqrtf(block_sum(q, red) / (float)H + 1e-5f);
    for (int i = 0; i < 4; i++) {
        int k = threadIdx.x + i * LN_THREADS;
        out[k] = d[i] * inv * w[k] + b[k];
    }
}

/* x[r] = LayerNorm(word[id] + type + pos[pos + 2]); one block per row. */
__global__ void embed_kernel(const uint32_t *ids, const int *pos, const float *word,
                             const float *wpos, const float *type, const float *ln_w,
                             const float *ln_b, float *x) {
    __shared__ float red[LN_THREADS / 32];
    size_t r = blockIdx.x;
    const float *we = word + (size_t)ids[r] * H, *pe = wpos + ((size_t)pos[r] + 2) * H;
    float v[4];
    for (int i = 0; i < 4; i++) {
        int k = threadIdx.x + i * LN_THREADS;
        v[i] = (we[k] + type[k]) + pe[k];
    }
    layernorm_store(v, ln_w, ln_b, x + r * H, red);
}

/* x[r] = LayerNorm((y[r] + bias) + x[r]); one block per row. */
__global__ void residual_ln_kernel(const float *y, const float *bias, const float *ln_w,
                                   const float *ln_b, float *x) {
    __shared__ float red[LN_THREADS / 32];
    size_t r = blockIdx.x;
    float v[4];
    for (int i = 0; i < 4; i++) {
        int k = threadIdx.x + i * LN_THREADS;
        v[i] = (y[r * H + k] + bias[k]) + x[r * H + k];
    }
    layernorm_store(v, ln_w, ln_b, x + r * H, red);
}

/* y[r, o] += b[o], optionally followed by exact GELU 0.5 x (1 + erf(x / sqrt 2)). */
__global__ void bias_act_kernel(float *y, const float *b, size_t total, int out, int gelu) {
    for (size_t i = blockIdx.x * (size_t)blockDim.x + threadIdx.x; i < total;
         i += (size_t)gridDim.x * blockDim.x) {
        float v = y[i] + b[i % out];
        if (gelu)
            v = 0.5f * v * (1.0f + erff(v * 0.70710678118654752f));
        y[i] = v;
    }
}

/* Attention over packed sequences. Block: ATT_ROWS consecutive query rows (one
 * warp each) of one head; grid.y = head. Row r attends to keys [kb[r], ke[r]).
 * Rows are in sequence order, so the block's rows need keys in the contiguous
 * range [kb[first], ke[last]), loaded tile by tile into shared memory; each warp
 * keeps an online softmax (running max m, sum l, accumulator over its 64 dims,
 * two per lane). */
__global__ void __launch_bounds__(ATT_ROWS * 32)
    attention_kernel(const float *qkv, float *ctx, const int *kb, const int *ke, int n) {
    __shared__ float Ks[ATT_KEYS][HD + 1];
    __shared__ float Vs[ATT_KEYS][HD];
    __shared__ float Qs[ATT_ROWS][HD];
    const int h = blockIdx.y, warp = threadIdx.x >> 5, lane = threadIdx.x & 31;
    const int r0 = blockIdx.x * ATT_ROWS, r = r0 + warp;
    const int last = (r0 + ATT_ROWS < n ? r0 + ATT_ROWS : n) - 1;
    const int tb = kb[r0], te = ke[last];
    const bool active = r < n;
    const int mb = active ? kb[r] : 0, me = active ? ke[r] : 0;
    if (active) {
        /* 0.125 = 1/sqrt(64) is a power of two: scaling q first is exact. */
        Qs[warp][lane] = qkv[(size_t)r * QKV + h * HD + lane] * 0.125f;
        Qs[warp][lane + 32] = qkv[(size_t)r * QKV + h * HD + lane + 32] * 0.125f;
    }
    float m = -INFINITY, l = 0, a0 = 0, a1 = 0;
    for (int t0 = tb; t0 < te; t0 += ATT_KEYS) {
        __syncthreads(); /* previous tile fully consumed; Qs written */
        for (int i = threadIdx.x; i < ATT_KEYS * HD; i += ATT_ROWS * 32) {
            int j = i / HD, d = i % HD, key = t0 + j;
            float kv = 0, vv = 0;
            if (key < te) {
                kv = qkv[(size_t)key * QKV + H + h * HD + d];
                vv = qkv[(size_t)key * QKV + 2 * H + h * HD + d];
            }
            Ks[j][d] = kv;
            Vs[j][d] = vv;
        }
        __syncthreads();
        if (!active)
            continue;
        const int lo = mb > t0 ? mb : t0, hi = me < t0 + ATT_KEYS ? me : t0 + ATT_KEYS;
        if (lo >= hi)
            continue; /* warp-uniform */
        float s[2];
        for (int u = 0; u < 2; u++) {
            int j = lane + 32 * u, key = t0 + j;
            if (key >= lo && key < hi) {
                float acc = 0;
#pragma unroll 16
                for (int d = 0; d < HD; d++)
                    acc += Qs[warp][d] * Ks[j][d];
                s[u] = acc;
            } else
                s[u] = -INFINITY;
        }
        float mt = fmaxf(s[0], s[1]);
        for (int o = 16; o > 0; o >>= 1)
            mt = fmaxf(mt, __shfl_xor_sync(0xffffffffu, mt, o));
        const float mn = fmaxf(m, mt); /* finite: the tile has a valid key */
        const float scale = expf(m - mn), p0 = expf(s[0] - mn), p1 = expf(s[1] - mn);
        float ps = p0 + p1;
        for (int o = 16; o > 0; o >>= 1)
            ps += __shfl_xor_sync(0xffffffffu, ps, o);
        l = l * scale + ps;
        a0 *= scale;
        a1 *= scale;
#pragma unroll 8
        for (int j = 0; j < ATT_KEYS; j++) {
            float pj = __shfl_sync(0xffffffffu, j < 32 ? p0 : p1, j & 31);
            a0 += pj * Vs[j][lane];
            a1 += pj * Vs[j][lane + 32];
        }
        m = mn;
    }
    if (active) {
        ctx[(size_t)r * H + h * HD + lane] = a0 / l;
        ctx[(size_t)r * H + h * HD + lane + 32] = a1 / l;
    }
}

/* ---- weights -------------------------------------------------------------------- */

/* Two passes over the same layout: pass 0 sizes the allocation, pass 1 copies. */
static float *place(axl_cuda *c, size_t count) {
    float *p = c->weights ? c->weights + c->weights_used : nullptr;
    c->weights_used += (count + 63) & ~(size_t)63; /* 256-byte alignment */
    return p;
}

static axl_status put(axl_cuda *c, float **dst, const float *src, size_t count) {
    *dst = place(c, count);
    if (*dst)
        CU(cudaMemcpy(*dst, src, count * sizeof(float), cudaMemcpyHostToDevice), "weight upload");
    return AXL_OK;
}

/* Concatenates parts (each `count` floats) into one device tensor. */
static axl_status put3(axl_cuda *c, float **dst, const float *a, const float *b, const float *d,
                       size_t count) {
    *dst = place(c, 3 * count);
    if (*dst) {
        const float *src[3] = {a, b, d};
        for (int i = 0; i < 3; i++)
            CU(cudaMemcpy(*dst + i * count, src[i], count * sizeof(float), cudaMemcpyHostToDevice),
               "weight upload");
    }
    return AXL_OK;
}

static axl_status upload(axl_cuda *c, const axl_encoder_weights *w) {
    axl_status st;
    c->weights_used = 0;
#define P(dst, src, count)                                                                         \
    if ((st = put(c, &(dst), (src), (count))))                                                     \
    return st
    P(c->word, w->word, (size_t)AXL_VOCAB * H);
    P(c->pos, w->pos, (size_t)AXL_POSITIONS * H);
    P(c->type, w->type, H);
    P(c->ln_w, w->ln_w, H);
    P(c->ln_b, w->ln_b, H);
    for (int i = 0; i < AXL_LAYERS; i++) {
        const axl_layer_weights *L = &w->layer[i];
        dlayer *D = &c->layer[i];
        if ((st = put3(c, &D->wqkv, L->wq, L->wk, L->wv, (size_t)H * H)))
            return st;
        if ((st = put3(c, &D->bqkv, L->bq, L->bk, L->bv, H)))
            return st;
        P(D->wo, L->wo, (size_t)H * H);
        P(D->bo, L->bo, H);
        P(D->ln1_w, L->ln1_w, H);
        P(D->ln1_b, L->ln1_b, H);
        P(D->wi, L->wi, (size_t)FFN * H);
        P(D->bi, L->bi, FFN);
        P(D->wo2, L->wo2, (size_t)H * FFN);
        P(D->bo2, L->bo2, H);
        P(D->ln2_w, L->ln2_w, H);
        P(D->ln2_b, L->ln2_b, H);
    }
#undef P
    return AXL_OK;
}

/* ---- lifecycle ---------------------------------------------------------------------- */

static axl_status init(axl_cuda *c, const axl_encoder_weights *w) {
    int count = 0;
    CU(cudaGetDeviceCount(&count), "no CUDA device");
    if (c->device < 0 || c->device >= count)
        return axl_fail(AXL_ERROR_INVALID_ARGUMENT, "cuda: device %d not present (%d devices)",
                        c->device, count);
    CU(cudaSetDevice(c->device), "set device");
    cudaDeviceProp prop;
    CU(cudaGetDeviceProperties(&prop, c->device), "device properties");
    snprintf(c->name, sizeof c->name, "%.256s (sm_%d%d)", prop.name, prop.major, prop.minor);
    CU(cudaStreamCreateWithFlags(&c->stream, cudaStreamNonBlocking), "stream");
    CB(cublasCreate(&c->blas), "create");
    CB(cublasSetStream(c->blas, c->stream), "set stream");
    CB(cublasSetMathMode(c->blas, CUBLAS_DEFAULT_MATH), "math mode"); /* FP32, no TF32 */

    axl_status st = upload(c, w); /* pass 0: size */
    if (st)
        return st;
    CU(cudaMalloc(&c->weights, c->weights_used * sizeof(float)), "weights");
    if ((st = upload(c, w)))
        return st; /* pass 1: copy */

    size_t n = c->max_tokens;
    CU(cudaMalloc(&c->x, n * H * sizeof(float)), "workspace");
    CU(cudaMalloc(&c->qkv, n * QKV * sizeof(float)), "workspace");
    CU(cudaMalloc(&c->ctx, n * H * sizeof(float)), "workspace");
    CU(cudaMalloc(&c->tmp, n * H * sizeof(float)), "workspace");
    CU(cudaMalloc(&c->ffn, n * FFN * sizeof(float)), "workspace");
    CU(cudaMalloc(&c->d_ids, n * sizeof(uint32_t)), "workspace");
    CU(cudaMalloc(&c->d_pos, n * sizeof(int)), "workspace");
    CU(cudaMalloc(&c->d_kb, n * sizeof(int)), "workspace");
    CU(cudaMalloc(&c->d_ke, n * sizeof(int)), "workspace");
    CU(cudaMallocHost(&c->h_ids, n * sizeof(uint32_t)), "pinned staging");
    CU(cudaMallocHost(&c->h_pos, n * sizeof(int)), "pinned staging");
    CU(cudaMallocHost(&c->h_kb, n * sizeof(int)), "pinned staging");
    CU(cudaMallocHost(&c->h_ke, n * sizeof(int)), "pinned staging");
    return AXL_OK;
}

/* The library never leaves the caller's thread on another device: every entry point that
 * selects c->device restores the previously current device before returning. */
static int current_device(void) {
    int d = -1;
    return cudaGetDevice(&d) == cudaSuccess ? d : -1;
}

static void restore_device(int prev) {
    if (prev >= 0)
        cudaSetDevice(prev);
}

extern "C" axl_status axl_cuda_create(const axl_alloc *a, const axl_encoder_weights *w, int device,
                                      size_t max_tokens, axl_cuda **out) {
    *out = nullptr;
    if (max_tokens < 2 || max_tokens > AXL_MAX_TOKENS)
        return axl_fail(AXL_ERROR_INVALID_ARGUMENT, "cuda: max_tokens must be 2..%d",
                        AXL_MAX_TOKENS);
    axl_cuda *c = (axl_cuda *)axl_calloc(a, 1, sizeof *c);
    if (!c)
        return axl_fail(AXL_ERROR_OUT_OF_MEMORY, "cuda: out of memory");
    c->alloc = a;
    c->device = device;
    c->max_tokens = max_tokens;
    int prev = current_device();
    axl_status st = init(c, w);
    if (st)
        axl_cuda_free(c);
    else
        *out = c;
    restore_device(prev);
    return st;
}

extern "C" void axl_cuda_free(axl_cuda *c) {
    if (!c)
        return;
    int prev = current_device();
    if (c->stream) { /* only after a valid cudaSetDevice in init */
        cudaSetDevice(c->device);
        cudaStreamSynchronize(c->stream);
    }
    void *dev[] = {c->weights, c->x,     c->qkv,   c->ctx,  c->tmp,
                   c->ffn,     c->d_ids, c->d_pos, c->d_kb, c->d_ke};
    for (void *p : dev)
        if (p)
            cudaFree(p);
    void *host[] = {c->h_ids, c->h_pos, c->h_kb, c->h_ke};
    for (void *p : host)
        if (p)
            cudaFreeHost(p);
    if (c->blas)
        cublasDestroy(c->blas);
    if (c->stream)
        cudaStreamDestroy(c->stream);
    axl_free(c->alloc, c);
    restore_device(prev);
}

extern "C" const char *axl_cuda_device_name(const axl_cuda *c) {
    return c ? c->name : NULL;
}

/* ---- forward ---------------------------------------------------------------------------- */

/* y[n, out] = x[n, in] W^T with W row-major [out, in] (column-major: y^T = W x^T). */
static axl_status gemm(axl_cuda *c, const float *x, size_t n, const float *w, float *y, size_t in,
                       size_t out) {
    const float one = 1.0f, zero = 0.0f;
    CB(cublasSgemm(c->blas, CUBLAS_OP_T, CUBLAS_OP_N, (int)out, (int)n, (int)in, &one, w, (int)in,
                   x, (int)in, &zero, y, (int)out),
       "sgemm");
    return AXL_OK;
}

static void bias_act(axl_cuda *c, float *y, const float *b, size_t n, size_t out, int gelu) {
    size_t total = n * out;
    size_t blocks = (total + 255) / 256;
    if (blocks > 4096)
        blocks = 4096;
    bias_act_kernel<<<(unsigned)blocks, 256, 0, c->stream>>>(y, b, total, (int)out, gelu);
}

/* One launch-error check per kernel, so a failure is reported where it happened. */
#define LAUNCHED(what) CU(cudaGetLastError(), what)

/* Runs on c->device with validated offsets and staged rows (axl_cuda_forward). */
static axl_status forward(axl_cuda *c, const size_t *offsets, size_t nseq, size_t n, int cls_only,
                          float *hidden) {
    CU(cudaSetDevice(c->device), "set device");
    (void)cudaGetLastError(); /* see axl_cuda_forward in axl_cuda.h */
    cudaStream_t s = c->stream;
    CU(cudaMemcpyAsync(c->d_ids, c->h_ids, n * sizeof(uint32_t), cudaMemcpyHostToDevice, s),
       "upload ids");
    CU(cudaMemcpyAsync(c->d_pos, c->h_pos, n * sizeof(int), cudaMemcpyHostToDevice, s),
       "upload positions");
    CU(cudaMemcpyAsync(c->d_kb, c->h_kb, n * sizeof(int), cudaMemcpyHostToDevice, s),
       "upload key ranges");
    CU(cudaMemcpyAsync(c->d_ke, c->h_ke, n * sizeof(int), cudaMemcpyHostToDevice, s),
       "upload key ranges");

    embed_kernel<<<(unsigned)n, LN_THREADS, 0, s>>>(c->d_ids, c->d_pos, c->word, c->pos, c->type,
                                                    c->ln_w, c->ln_b, c->x);
    LAUNCHED("embedding kernel");
    const dim3 att_grid((unsigned)((n + ATT_ROWS - 1) / ATT_ROWS), AXL_HEADS);
    axl_status st;
    for (int li = 0; li < AXL_LAYERS; li++) {
        const dlayer *L = &c->layer[li];
        if ((st = gemm(c, c->x, n, L->wqkv, c->qkv, H, QKV)))
            return st;
        bias_act(c, c->qkv, L->bqkv, n, QKV, 0);
        LAUNCHED("bias kernel");
        attention_kernel<<<att_grid, ATT_ROWS * 32, 0, s>>>(c->qkv, c->ctx, c->d_kb, c->d_ke,
                                                            (int)n);
        LAUNCHED("attention kernel");
        if ((st = gemm(c, c->ctx, n, L->wo, c->tmp, H, H)))
            return st;
        residual_ln_kernel<<<(unsigned)n, LN_THREADS, 0, s>>>(c->tmp, L->bo, L->ln1_w, L->ln1_b,
                                                              c->x);
        LAUNCHED("LayerNorm kernel");
        if ((st = gemm(c, c->x, n, L->wi, c->ffn, H, FFN)))
            return st;
        bias_act(c, c->ffn, L->bi, n, FFN, 1);
        LAUNCHED("GELU kernel");
        if ((st = gemm(c, c->ffn, n, L->wo2, c->tmp, FFN, H)))
            return st;
        residual_ln_kernel<<<(unsigned)n, LN_THREADS, 0, s>>>(c->tmp, L->bo2, L->ln2_w, L->ln2_b,
                                                              c->x);
        LAUNCHED("LayerNorm kernel");
    }
    if (cls_only) {
        for (size_t q = 0; q < nseq; q++)
            CU(cudaMemcpyAsync(hidden + offsets[q] * H, c->x + offsets[q] * H, H * sizeof(float),
                               cudaMemcpyDeviceToHost, s),
               "download");
    } else
        CU(cudaMemcpyAsync(hidden, c->x, n * H * sizeof(float), cudaMemcpyDeviceToHost, s),
           "download");
    CU(cudaStreamSynchronize(s), "forward");
    return AXL_OK;
}

extern "C" axl_status axl_cuda_forward(axl_cuda *c, const uint32_t *ids, const size_t *offsets,
                                       size_t nseq, int cls_only, float *hidden) {
    if (nseq < 1 || offsets[0] != 0)
        return axl_fail(AXL_ERROR_INTERNAL, "forward: bad sequence offsets");
    size_t n = offsets[nseq];
    if (n < 1 || n > c->max_tokens)
        return axl_fail(AXL_ERROR_REQUEST, "batch of %zu tokens exceeds the workspace (%zu)", n,
                        c->max_tokens);
    /* Validate every offset before writing any staging row. */
    for (size_t q = 0; q < nseq; q++)
        if (offsets[q + 1] <= offsets[q] || offsets[q + 1] > n ||
            offsets[q + 1] - offsets[q] > AXL_MAX_TOKENS)
            return axl_fail(AXL_ERROR_REQUEST, "sequence %zu has an invalid length", q);
    for (size_t q = 0; q < nseq; q++) {
        for (size_t r = offsets[q]; r < offsets[q + 1]; r++) {
            c->h_pos[r] = (int)(r - offsets[q]);
            c->h_kb[r] = (int)offsets[q];
            c->h_ke[r] = (int)offsets[q + 1];
        }
    }
    for (size_t i = 0; i < n; i++) {
        if (ids[i] >= AXL_VOCAB)
            return axl_fail(AXL_ERROR_REQUEST, "token id %u out of range", ids[i]);
        c->h_ids[i] = ids[i];
    }
    int prev = current_device();
    axl_status st = forward(c, offsets, nseq, n, cls_only, hidden);
    if (st && c->stream)
        cudaStreamSynchronize(c->stream); /* no copy may still read the staging buffers */
    restore_device(prev);
    return st;
}
