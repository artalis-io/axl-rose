/*
 * Sessions: execution strategy (serial, internal pool, caller executor),
 * workspace, and the BGE-M3 embedding entry point.
 * Copyright 2026 Artalis. Licensed under the Apache License, Version 2.0.
 */
#include <stdlib.h>
#include <string.h>

#include "encoder.h"
#include "internal.h"
#ifdef XLM_HAVE_CUDA
#include "xlm_cuda.h"
#endif

/* ---- sessions --------------------------------------------------------------------- */

/* One call at a time per session (xlm.h): a busy flag taken with an atomic
 * exchange, so an overlapping call on the same session, from another thread
 * or from inside the caller's executor, fails instead of sharing the
 * workspace. */
#if defined(_MSC_VER) && !defined(__clang__)
#include <intrin.h>
typedef long session_busy;

static bool busy_enter(session_busy *b) {
    return _InterlockedExchange(b, 1) == 0;
}

static void busy_leave(session_busy *b) {
    _InterlockedExchange(b, 0);
}
#else
typedef int session_busy;

static bool busy_enter(session_busy *b) {
    return __atomic_exchange_n(b, 1, __ATOMIC_ACQUIRE) == 0;
}

static void busy_leave(session_busy *b) {
    __atomic_store_n(b, 0, __ATOMIC_RELEASE);
}
#endif

struct xlm_session {
    const xlm_model *model;
    const xlm_alloc *alloc;
    xlm_exec exec;
    /* XLM_EXEC_CALLER: the caller's executor, reached through caller_for. */
    void *caller_context;
    xlm_parallel_for_fn caller_parallel_for;
    xlm_pool *pool;
    xlm_workspace ws;
    size_t max_tokens;
    float *token_weights; /* max_tokens */
    const char *kernels;  /* selected CPU tier, or "cuda" */
    session_busy busy;    /* nonzero while xlm_embed or xlm_rerank runs */
#ifdef XLM_HAVE_CUDA
    xlm_cuda *cuda; /* GPU backend; heads still run on the CPU */
    float *hidden;  /* max_tokens * H host rows downloaded from the GPU */
#endif
};

/* Caller-executor tasks run on threads the library does not own: each one
 * runs in the default floating-point environment and restores the thread's. */
typedef struct {
    xlm_task_fn fn;
    void *arg;
} guarded_task;

static void run_guarded(void *arg, size_t begin, size_t end) {
    const guarded_task *g = arg;
    xlm_fpenv env;
    xlm_fpenv_enter(&env);
    g->fn(g->arg, begin, end);
    xlm_fpenv_leave(&env);
}

static void caller_for(void *context, size_t n, xlm_task_fn fn, void *arg) {
    const xlm_session *s = context;
    guarded_task g = {fn, arg};
    s->caller_parallel_for(s->caller_context, n, run_guarded, &g);
}

const char *xlm_session_kernels(const xlm_session *s) {
    return s ? s->kernels : NULL;
}

/* "cuda" or "cuda:N" selects the GPU backend; *device gets N (default 0).
 * Returns 0 for any other name, -1 for a malformed device suffix. */
static int parse_cuda(const char *name, int *device) {
    *device = 0;
    if (!name || strncmp(name, "cuda", 4) || (name[4] && name[4] != ':'))
        return 0;
    if (!name[4])
        return 1;
    const char *d = name + 5;
    if (!*d || strlen(d) > 3)
        return -1;
    int v = 0;
    for (; *d; d++) {
        if (*d < '0' || *d > '9')
            return -1;
        v = v * 10 + (*d - '0');
    }
    *device = v;
    return 1;
}

xlm_status xlm_session_create(const xlm_model *model, const xlm_session_options *opt,
                              xlm_session **out) {
    xlm_clear_error();
    if (!out)
        return xlm_fail(XLM_ERROR_INVALID_ARGUMENT, "xlm_session_create: out is NULL");
    *out = NULL;
    if (!model)
        return xlm_fail(XLM_ERROR_INVALID_ARGUMENT, "xlm_session_create: model is NULL");
    xlm_session_options o = XLM_SESSION_OPTIONS_INIT;
    if (opt) {
        if (opt->struct_size < sizeof o || opt->api_version != XLM_API_VERSION)
            return xlm_fail(XLM_ERROR_INVALID_ARGUMENT,
                            "xlm_session_options: struct_size or api_version mismatch");
        o = *opt;
    }
    size_t max_tokens = o.max_tokens ? o.max_tokens : XLM_MAX_TOKENS;
    if (max_tokens < 2 || max_tokens > XLM_MAX_TOKENS)
        return xlm_fail(XLM_ERROR_INVALID_ARGUMENT,
                        "xlm_session_options.max_tokens must be 0 or 2..%d", XLM_MAX_TOKENS);
    const xlm_alloc *a = xlm_model_alloc(model);
    xlm_session *s = xlm_calloc(a, 1, sizeof *s);
    if (!s)
        return xlm_fail(XLM_ERROR_OUT_OF_MEMORY, "xlm_session_create: out of memory");
    s->model = model;
    s->alloc = a;
    s->max_tokens = max_tokens;
    xlm_status st = XLM_OK;
    int device = 0, cuda = parse_cuda(o.kernels, &device);
    if (cuda < 0)
        st = xlm_fail(XLM_ERROR_INVALID_ARGUMENT, "xlm_session_options.kernels: malformed \"%s\"",
                      o.kernels);
    /* The mode is validated in every case; a CUDA session runs no executor
     * (the encoder runs on the GPU, the heads on the calling thread), so it
     * starts no pool. */
    if (!st)
        switch (o.mode) {
        case XLM_EXEC_SERIAL:
            s->exec = xlm_exec_serial;
            break;
        case XLM_EXEC_POOL:
            if (o.threads < 1 || o.threads > 256) {
                st = xlm_fail(XLM_ERROR_INVALID_ARGUMENT,
                              "xlm_session_options.threads must be 1..256 for a pool");
                break;
            }
            if (!cuda)
                st = xlm_pool_create(a, o.threads - 1, &s->pool);
            if (!st && !cuda)
                s->exec = (xlm_exec){s->pool, xlm_pool_for, NULL};
            break;
        case XLM_EXEC_CALLER:
            if (!o.parallel_for) {
                st = xlm_fail(XLM_ERROR_INVALID_ARGUMENT,
                              "xlm_session_options.parallel_for is required");
                break;
            }
            s->caller_context = o.executor_context;
            s->caller_parallel_for = o.parallel_for;
            s->exec = (xlm_exec){s, caller_for, NULL};
            break;
        default:
            st =
                xlm_fail(XLM_ERROR_INVALID_ARGUMENT, "unknown execution mode %u", (unsigned)o.mode);
        }
    if (!st && cuda) {
#ifdef XLM_HAVE_CUDA
        s->kernels = "cuda";
        st = xlm_cuda_create(s->alloc, xlm_model_weights(model), device, max_tokens, &s->cuda);
        if (!st && !(s->hidden = xlm_calloc(a, max_tokens * XLM_HIDDEN, sizeof(float))))
            st = xlm_fail(XLM_ERROR_OUT_OF_MEMORY, "xlm_session_create: out of memory");
#else
        st = xlm_fail(XLM_ERROR_INVALID_ARGUMENT,
                      "xlm_session_options.kernels: this build has no CUDA backend");
#endif
    } else if (!st) {
        const char *chosen = NULL;
        s->exec.linear = xlm_linear_select(o.kernels, &chosen);
        if (!s->exec.linear)
            st = xlm_fail(XLM_ERROR_INVALID_ARGUMENT,
                          "xlm_session_options.kernels: \"%s\" is not available here", o.kernels);
        else if (xlm_linear_canonical(chosen) && xlm_linear_contracted())
            st = xlm_fail(XLM_ERROR_INTERNAL,
                          "xlm_session_create: the library was compiled with floating-point "
                          "contraction (such as -ffp-contract=fast), so the canonical tier \"%s\" "
                          "would not give canonical results; rebuild without it",
                          chosen);
        else
            s->kernels = chosen;
        if (!st)
            st = xlm_workspace_init(&s->ws, a, max_tokens);
    }
    if (!st && !(s->token_weights = xlm_calloc(a, max_tokens, sizeof(float))))
        st = xlm_fail(XLM_ERROR_OUT_OF_MEMORY, "xlm_session_create: out of memory");
    if (st) {
        xlm_session_free(s);
        return st;
    }
    *out = s;
    return XLM_OK;
}

void xlm_session_free(xlm_session *s) {
    if (!s)
        return;
#ifdef XLM_HAVE_CUDA
    xlm_cuda_free(s->cuda);
    xlm_free(s->alloc, s->hidden);
#endif
    xlm_pool_destroy(s->pool, s->alloc);
    xlm_workspace_free(&s->ws, s->alloc);
    xlm_free(s->alloc, s->token_weights);
    xlm_free(s->alloc, s);
}

/* Runs the encoder on packed sequences; *hidden receives the final hidden
 * states ([n, H]; with cls_only, only each sequence's first row is valid). */
static xlm_status forward(xlm_session *s, const uint32_t *ids, const size_t *offsets, size_t nseq,
                          int cls_only, const float **hidden) {
#ifdef XLM_HAVE_CUDA
    if (s->cuda) {
        *hidden = s->hidden;
        return xlm_cuda_forward(s->cuda, ids, offsets, nseq, cls_only, s->hidden);
    }
#endif
    (void)cls_only;
    *hidden = s->ws.x;
    return xlm_encoder_forward_batch(xlm_model_weights(s->model), &s->exec, &s->ws, ids, offsets,
                                     nseq, NULL, NULL);
}

/* ---- embeddings --------------------------------------------------------------------- */

typedef struct {
    uint32_t id, pos;
    float w;
} occ;

static int occ_cmp(const void *a, const void *b) {
    const occ *x = a, *y = b;
    if (x->id != y->id)
        return x->id < y->id ? -1 : 1;
    return (x->pos > y->pos) - (x->pos < y->pos);
}

void xlm_embeddings_free(xlm_session *s, xlm_embedding *e, size_t n) {
    if (!s || !e)
        return;
    for (size_t i = 0; i < n; i++) {
        xlm_free(s->alloc, (void *)e[i].dense);
        xlm_free(s->alloc, (void *)e[i].sparse);
    }
    xlm_free(s->alloc, e);
}

/* Heads for one sequence whose final hidden states start at h. */
static xlm_status embed_heads(xlm_session *s, const xlm_token_list *tl, const float *h,
                              uint32_t outputs, xlm_embedding *e) {
    size_t n = tl->count;
    const xlm_encoder_weights *w = xlm_model_weights(s->model);
    e->tokens = (uint32_t)n;
    e->truncated = tl->truncated;
    if (outputs & XLM_EMBED_DENSE) {
        float *d = xlm_malloc(s->alloc, XLM_HIDDEN * sizeof(float));
        if (!d)
            return xlm_fail(XLM_ERROR_OUT_OF_MEMORY, "xlm_embed: out of memory");
        xlm_head_dense(h, d);
        e->dense = d;
        e->dense_dim = XLM_HIDDEN;
    }
    if (outputs & XLM_EMBED_SPARSE) {
        xlm_head_sparse_tokens(w, h, n, s->token_weights);
        occ *o = xlm_calloc(s->alloc, n, sizeof *o);
        if (!o)
            return xlm_fail(XLM_ERROR_OUT_OF_MEMORY, "xlm_embed: out of memory");
        size_t m = 0;
        for (size_t i = 0; i < n; i++) {
            uint32_t id = tl->tokens[i].id;
            if (id == XLM_TOKEN_BOS || id == XLM_TOKEN_PAD || id == XLM_TOKEN_EOS ||
                id == XLM_TOKEN_UNK)
                continue;
            if (!(s->token_weights[i] > 0))
                continue;
            o[m++] = (occ){id, (uint32_t)i, s->token_weights[i]};
        }
        qsort(o, m, sizeof *o, occ_cmp);
        xlm_sparse_term *terms = xlm_calloc(s->alloc, m ? m : 1, sizeof *terms);
        if (!terms) {
            xlm_free(s->alloc, o);
            return xlm_fail(XLM_ERROR_OUT_OF_MEMORY, "xlm_embed: out of memory");
        }
        size_t k = 0;
        for (size_t i = 0; i < m; i++) {
            if (k && terms[k - 1].token_id == o[i].id) {
                if (o[i].w > terms[k - 1].weight)
                    terms[k - 1].weight = o[i].w;
                continue;
            }
            const xlm_token *t =
                &tl->tokens[o[i].pos]; /* first occurrence: sorted by position within id */
            terms[k++] = (xlm_sparse_term){o[i].id, o[i].w, t->begin, t->end};
        }
        xlm_free(s->alloc, o);
        e->sparse = terms;
        e->sparse_count = k;
    }
    return XLM_OK;
}

/* Tokenizes all texts, then runs them in packed batches of up to the session's
 * token budget. Results are bit-identical to embedding each text alone. */
static xlm_status embed_all(xlm_session *s, const xlm_string *texts, size_t n, uint32_t outputs,
                            uint32_t max_tokens, xlm_embedding *e) {
    const xlm_tokenizer *tok = xlm_model_tokenizer(s->model);
    xlm_token_list *tl = xlm_calloc(s->alloc, n, sizeof *tl);
    uint32_t *ids = xlm_calloc(s->alloc, s->max_tokens, sizeof *ids);
    size_t *offsets = xlm_calloc(s->alloc, s->max_tokens + 1, sizeof *offsets);
    xlm_status st = XLM_OK;
    if (!tl || !ids || !offsets) {
        st = xlm_fail(XLM_ERROR_OUT_OF_MEMORY, "xlm_embed: out of memory");
        goto done;
    }
    for (size_t i = 0; i < n && !st; i++)
        st = xlm_tokenizer_encode(tok, s->alloc, texts[i].data, texts[i].length, true, max_tokens,
                                  false, &tl[i]);
    for (size_t i = 0; i < n && !st;) {
        size_t first = i, rows = 0, nseq = 0;
        size_t last = xlm_pack_batch(&tl[0].count, sizeof *tl, n, first, s->max_tokens);
        offsets[0] = 0;
        for (; i < last; i++) {
            for (size_t k = 0; k < tl[i].count; k++)
                ids[rows + k] = tl[i].tokens[k].id;
            rows += tl[i].count;
            offsets[++nseq] = rows;
        }
        const float *hidden = NULL;
        /* dense needs only <s>; sparse needs every row */
        st = forward(s, ids, offsets, nseq, !(outputs & XLM_EMBED_SPARSE), &hidden);
        for (size_t q = 0; q < nseq && !st; q++)
            st = embed_heads(s, &tl[first + q], hidden + offsets[q] * XLM_HIDDEN, outputs,
                             &e[first + q]);
    }
done:
    if (tl)
        for (size_t i = 0; i < n; i++)
            xlm_free(s->alloc, tl[i].tokens);
    xlm_free(s->alloc, tl);
    xlm_free(s->alloc, ids);
    xlm_free(s->alloc, offsets);
    return st;
}

xlm_status xlm_embed(xlm_session *s, const xlm_string *texts, size_t n,
                     const xlm_embed_options *opt, xlm_embedding **out) {
    xlm_clear_error();
    if (!out)
        return xlm_fail(XLM_ERROR_INVALID_ARGUMENT, "xlm_embed: out is NULL");
    *out = NULL;
    if (!s || (!texts && n))
        return xlm_fail(XLM_ERROR_INVALID_ARGUMENT, "xlm_embed: NULL argument");
    if (xlm_model_kind_of(s->model) != XLM_MODEL_BGE_M3)
        return xlm_fail(XLM_ERROR_INVALID_ARGUMENT, "xlm_embed requires a BGE-M3 model");
    xlm_embed_options o = XLM_EMBED_OPTIONS_INIT;
    if (opt) {
        if (opt->struct_size < sizeof o)
            return xlm_fail(XLM_ERROR_INVALID_ARGUMENT, "xlm_embed_options.struct_size");
        o = *opt;
    }
    if (!(o.outputs & (XLM_EMBED_DENSE | XLM_EMBED_SPARSE)) || (o.outputs & ~3u))
        return xlm_fail(XLM_ERROR_INVALID_ARGUMENT,
                        "xlm_embed_options.outputs must select dense and/or sparse");
    uint32_t max = o.max_tokens ? o.max_tokens : (uint32_t)s->max_tokens;
    if (max < 2 || max > s->max_tokens)
        return xlm_fail(XLM_ERROR_INVALID_ARGUMENT, "xlm_embed_options.max_tokens must be 2..%zu",
                        s->max_tokens);
    for (size_t i = 0; i < n; i++)
        if (!texts[i].data && texts[i].length)
            return xlm_fail(XLM_ERROR_INVALID_ARGUMENT, "xlm_embed: text %zu is NULL", i);
    if (!busy_enter(&s->busy))
        return xlm_fail(XLM_ERROR_INVALID_ARGUMENT,
                        "xlm_embed: the session is running another call");
    xlm_embedding *e = xlm_calloc(s->alloc, n ? n : 1, sizeof *e);
    if (!e) {
        busy_leave(&s->busy);
        return xlm_fail(XLM_ERROR_OUT_OF_MEMORY, "xlm_embed: out of memory");
    }
    xlm_fpenv env;
    xlm_fpenv_enter(&env);
    xlm_status st = n ? embed_all(s, texts, n, o.outputs, max, e) : XLM_OK;
    xlm_fpenv_leave(&env);
    busy_leave(&s->busy);
    if (st) {
        xlm_embeddings_free(s, e, n);
        return st;
    }
    *out = e;
    return XLM_OK;
}

/* ---- reranking ------------------------------------------------------------------------ */

/* Token ids of one pair under the chosen policy. q: the query's tokens
 * without specials, encoded once per call: cut to max_query_tokens (passage
 * policy), or to max_tokens - 4 and counted to the end (longest-first). */
static xlm_status pair_ids(xlm_session *s, xlm_string query, const xlm_token_list *q,
                           xlm_string passage, const xlm_rerank_options *o, uint32_t **ids_out,
                           size_t *n_out, uint32_t *trunc_out) {
    const xlm_tokenizer *tok = xlm_model_tokenizer(s->model);
    xlm_token_list tl = {0};
    uint32_t *ids = NULL;
    size_t n = 0;
    xlm_status st;
    if (o->truncation == XLM_TRUNCATE_LONGEST_FIRST) {
        xlm_token_list p = {0};
        st = xlm_tokenizer_encode(tok, s->alloc, passage.data, passage.length, false,
                                  o->max_tokens - 4, true, &p);
        if (!st)
            st = xlm_tokenizer_pair(s->alloc, q, query.length, &p, passage.length, o->max_tokens,
                                    &tl);
        xlm_free(s->alloc, p.tokens);
        if (st)
            return st;
        n = tl.count;
        *trunc_out = tl.truncated;
        if (!(ids = xlm_calloc(s->alloc, n, sizeof *ids)))
            goto oom;
        for (size_t i = 0; i < n; i++)
            ids[i] = tl.tokens[i].id;
    } else {
        /* The query was tokenized to at most max_query_tokens; the passage
         * takes the rest, and tokenization stops once it is full. */
        size_t qn = q->count, room = o->max_tokens - 4 - qn;
        st = xlm_tokenizer_encode(tok, s->alloc, passage.data, passage.length, false,
                                  (uint32_t)room, false, &tl);
        if (st)
            return st;
        size_t pn = tl.count;
        *trunc_out = q->truncated || tl.truncated;
        n = qn + pn + 4;
        if (!(ids = xlm_calloc(s->alloc, n, sizeof *ids)))
            goto oom;
        size_t k = 0;
        ids[k++] = XLM_TOKEN_BOS;
        for (size_t i = 0; i < qn; i++)
            ids[k++] = q->tokens[i].id;
        ids[k++] = XLM_TOKEN_EOS;
        ids[k++] = XLM_TOKEN_EOS;
        for (size_t i = 0; i < pn; i++)
            ids[k++] = tl.tokens[i].id;
        ids[k++] = XLM_TOKEN_EOS;
    }
    xlm_free(s->alloc, tl.tokens);
    if (n > s->max_tokens) {
        xlm_free(s->alloc, ids);
        return xlm_fail(XLM_ERROR_REQUEST,
                        "xlm_rerank: pair of %zu tokens exceeds the session maximum %zu", n,
                        s->max_tokens);
    }
    *ids_out = ids;
    *n_out = n;
    return XLM_OK;
oom:
    xlm_free(s->alloc, tl.tokens);
    return xlm_fail(XLM_ERROR_OUT_OF_MEMORY, "xlm_rerank: out of memory");
}

/* Scores all pairs in packed batches of up to the session's token budget;
 * bit-identical to scoring each pair alone. */
static xlm_status rerank_all(xlm_session *s, xlm_string query, const xlm_token_list *q,
                             const xlm_string *passages, size_t n, const xlm_rerank_options *o,
                             float *scores, uint32_t *truncated) {
    uint32_t **ids = xlm_calloc(s->alloc, n, sizeof *ids);
    size_t *len = xlm_calloc(s->alloc, n, sizeof *len),
           *offsets = xlm_calloc(s->alloc, s->max_tokens + 1, sizeof *offsets);
    uint32_t *packed = xlm_calloc(s->alloc, s->max_tokens, sizeof *packed);
    xlm_status st = XLM_OK;
    if (!ids || !len || !offsets || !packed) {
        st = xlm_fail(XLM_ERROR_OUT_OF_MEMORY, "xlm_rerank: out of memory");
        goto done;
    }
    for (size_t i = 0; i < n && !st; i++) {
        uint32_t tr = 0;
        if (!passages[i].data && passages[i].length)
            st = xlm_fail(XLM_ERROR_INVALID_ARGUMENT, "xlm_rerank: passage %zu is NULL", i);
        else
            st = pair_ids(s, query, q, passages[i], o, &ids[i], &len[i], &tr);
        if (!st && truncated)
            truncated[i] = tr;
    }
    for (size_t i = 0; i < n && !st;) {
        size_t first = i, rows = 0, nseq = 0;
        size_t last = xlm_pack_batch(len, sizeof *len, n, first, s->max_tokens);
        offsets[0] = 0;
        for (; i < last; i++) {
            memcpy(packed + rows, ids[i], len[i] * sizeof *packed);
            rows += len[i];
            offsets[++nseq] = rows;
        }
        const float *hidden = NULL;
        st = forward(s, packed, offsets, nseq, 1, &hidden);
        for (size_t k = 0; k < nseq && !st; k++)
            scores[first + k] =
                xlm_head_rerank(xlm_model_weights(s->model), hidden + offsets[k] * XLM_HIDDEN);
    }
done:
    if (ids)
        for (size_t i = 0; i < n; i++)
            xlm_free(s->alloc, ids[i]);
    xlm_free(s->alloc, ids);
    xlm_free(s->alloc, len);
    xlm_free(s->alloc, offsets);
    xlm_free(s->alloc, packed);
    return st;
}

xlm_status xlm_rerank(xlm_session *s, xlm_string query, const xlm_string *passages, size_t n,
                      const xlm_rerank_options *opt, float *scores, uint32_t *truncated) {
    xlm_clear_error();
    if (!s || (!passages && n) || (!scores && n) || (!query.data && query.length))
        return xlm_fail(XLM_ERROR_INVALID_ARGUMENT, "xlm_rerank: NULL argument");
    if (xlm_model_kind_of(s->model) != XLM_MODEL_BGE_RERANKER_V2_M3)
        return xlm_fail(XLM_ERROR_INVALID_ARGUMENT,
                        "xlm_rerank requires a bge-reranker-v2-m3 model");
    xlm_rerank_options o = XLM_RERANK_OPTIONS_INIT;
    if (opt) {
        if (opt->struct_size < sizeof o)
            return xlm_fail(XLM_ERROR_INVALID_ARGUMENT, "xlm_rerank_options.struct_size");
        o = *opt;
    }
    /* Defaults fit the session: 1024 or the session maximum if smaller, and a
     * query budget of 256 or what the pair budget leaves. */
    xlm_rerank_defaults(s->max_tokens, &o.max_tokens, &o.max_query_tokens);
    if (o.truncation != XLM_TRUNCATE_PASSAGE && o.truncation != XLM_TRUNCATE_LONGEST_FIRST)
        return xlm_fail(XLM_ERROR_INVALID_ARGUMENT, "xlm_rerank_options.truncation is unknown");
    if (o.max_tokens < 6 || o.max_tokens > s->max_tokens)
        return xlm_fail(XLM_ERROR_INVALID_ARGUMENT, "xlm_rerank_options.max_tokens must be 6..%zu",
                        s->max_tokens);
    if (o.truncation == XLM_TRUNCATE_PASSAGE && o.max_query_tokens > o.max_tokens - 5)
        return xlm_fail(XLM_ERROR_INVALID_ARGUMENT,
                        "xlm_rerank_options.max_query_tokens must be at most max_tokens - 5");
    /* A call refused as busy writes nothing: the outputs may be the running
     * call's. */
    if (!busy_enter(&s->busy))
        return xlm_fail(XLM_ERROR_INVALID_ARGUMENT,
                        "xlm_rerank: the session is running another call");
    for (size_t i = 0; i < n; i++) {
        scores[i] = 0;
        if (truncated)
            truncated[i] = 0;
    }
    /* The query is tokenized once: to max_query_tokens for the passage
     * policy; for longest-first, to the content budget and counted to the
     * end, since the rule compares full lengths. */
    xlm_token_list q = {0};
    xlm_status st;
    xlm_fpenv env;
    xlm_fpenv_enter(&env);
    if (o.truncation == XLM_TRUNCATE_PASSAGE)
        st = xlm_tokenizer_encode(xlm_model_tokenizer(s->model), s->alloc, query.data, query.length,
                                  false, o.max_query_tokens, false, &q);
    else
        st = xlm_tokenizer_encode(xlm_model_tokenizer(s->model), s->alloc, query.data, query.length,
                                  false, o.max_tokens - 4, true, &q);
    if (n && !st)
        st = rerank_all(s, query, &q, passages, n, &o, scores, truncated);
    xlm_fpenv_leave(&env);
    xlm_free(s->alloc, q.tokens);
    busy_leave(&s->busy);
    if (st)
        for (size_t i = 0; i < n; i++) {
            scores[i] = 0;
            if (truncated)
                truncated[i] = 0;
        }
    return st;
}
