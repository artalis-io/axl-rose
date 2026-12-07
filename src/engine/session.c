/*
 * Sessions: execution strategy (serial, internal pool, caller executor),
 * workspace, and the BGE-M3 embedding entry point.
 * Copyright 2026 Artalis. Licensed under the Apache License, Version 2.0.
 */
#if !defined(_WIN32)
#define _POSIX_C_SOURCE 200809L
#endif
#include <stdlib.h>
#include <string.h>

#include "encoder.h"
#include "internal.h"
#ifdef AXL_HAVE_CUDA
#include "axl_cuda.h"
#endif

/* The internal pool uses POSIX threads. Without them (Windows, for now) the
 * library still builds: AXL_EXEC_SERIAL and AXL_EXEC_CALLER work, and
 * AXL_EXEC_POOL fails at session creation. */
#if defined(_WIN32)
#define AXL_HAVE_POOL 0
#else
#define AXL_HAVE_POOL 1
#include <pthread.h>
#endif

#if AXL_HAVE_POOL

/* ---- bounded thread pool --------------------------------------------------------
 * Workers and the calling thread claim chunks of the current job under a
 * mutex. A generation counter wakes idle workers for each job; the caller
 * returns once every index has been processed. */

typedef struct {
    pthread_t *threads;
    size_t count, started;
    pthread_mutex_t mu;
    pthread_cond_t work_cv, done_cv;
    axl_task_fn fn;
    void *arg;
    size_t total, next, chunk, done;
    unsigned long generation;
    int stop;
} pool;

static void pool_work(pool *p) {
    for (;;) {
        pthread_mutex_lock(&p->mu);
        if (p->next >= p->total) {
            pthread_mutex_unlock(&p->mu);
            return;
        }
        size_t b = p->next, e = b + p->chunk < p->total ? b + p->chunk : p->total;
        p->next = e;
        axl_task_fn fn = p->fn;
        void *arg = p->arg;
        pthread_mutex_unlock(&p->mu);
        fn(arg, b, e);
        pthread_mutex_lock(&p->mu);
        p->done += e - b;
        if (p->done == p->total)
            pthread_cond_broadcast(&p->done_cv);
        pthread_mutex_unlock(&p->mu);
    }
}

static void *pool_main(void *arg) {
    pool *p = arg;
    unsigned long seen = 0;
    fesetenv(FE_DFL_ENV); /* library-owned thread: canonical numerics */
    pthread_mutex_lock(&p->mu);
    for (;;) {
        while (!p->stop && p->generation == seen)
            pthread_cond_wait(&p->work_cv, &p->mu);
        if (p->stop)
            break;
        seen = p->generation;
        pthread_mutex_unlock(&p->mu);
        pool_work(p);
        pthread_mutex_lock(&p->mu);
    }
    pthread_mutex_unlock(&p->mu);
    return NULL;
}

static void pool_for(void *context, size_t n, axl_task_fn fn, void *arg) {
    pool *p = context;
    if (!n)
        return;
    pthread_mutex_lock(&p->mu);
    p->fn = fn;
    p->arg = arg;
    p->total = n;
    p->next = 0;
    p->done = 0;
    size_t parts = (p->count + 1) * 4;
    p->chunk = n / parts ? n / parts : 1;
    p->generation++;
    pthread_cond_broadcast(&p->work_cv);
    pthread_mutex_unlock(&p->mu);
    pool_work(p);
    pthread_mutex_lock(&p->mu);
    while (p->done < p->total)
        pthread_cond_wait(&p->done_cv, &p->mu);
    pthread_mutex_unlock(&p->mu);
}

static void pool_destroy(pool *p, const axl_alloc *a) {
    if (!p)
        return;
    pthread_mutex_lock(&p->mu);
    p->stop = 1;
    pthread_cond_broadcast(&p->work_cv);
    pthread_mutex_unlock(&p->mu);
    for (size_t i = 0; i < p->started; i++)
        pthread_join(p->threads[i], NULL);
    pthread_cond_destroy(&p->work_cv);
    pthread_cond_destroy(&p->done_cv);
    pthread_mutex_destroy(&p->mu);
    axl_free(a, p->threads);
    axl_free(a, p);
}

/* `workers` additional threads; the calling thread also works. */
static axl_status pool_create(const axl_alloc *a, size_t workers, pool **out) {
    *out = NULL;
    pool *p = axl_calloc(a, 1, sizeof *p);
    if (!p)
        return axl_fail(AXL_ERROR_OUT_OF_MEMORY, "session: out of memory");
    p->count = workers;
    if (pthread_mutex_init(&p->mu, NULL) || pthread_cond_init(&p->work_cv, NULL) ||
        pthread_cond_init(&p->done_cv, NULL)) {
        axl_free(a, p);
        return axl_fail(AXL_ERROR_INTERNAL, "session: cannot initialise pool synchronisation");
    }
    p->threads = axl_calloc(a, workers ? workers : 1, sizeof *p->threads);
    if (!p->threads) {
        pool_destroy(p, a);
        return axl_fail(AXL_ERROR_OUT_OF_MEMORY, "session: out of memory");
    }
    pthread_attr_t attr;
    pthread_attr_init(&attr);
    pthread_attr_setstacksize(&attr,
                              1u << 20); /* attention keeps a 32 KiB score row on the stack */
    for (size_t i = 0; i < workers; i++) {
        if (pthread_create(&p->threads[i], &attr, pool_main, p)) {
            pthread_attr_destroy(&attr);
            pool_destroy(p, a);
            return axl_fail(AXL_ERROR_INTERNAL, "session: cannot start worker thread %zu", i);
        }
        p->started++;
    }
    pthread_attr_destroy(&attr);
    *out = p;
    return AXL_OK;
}
#else
typedef struct pool pool;

static void pool_for(void *context, size_t n, axl_task_fn fn, void *arg) {
    (void)context, (void)n, (void)fn, (void)arg;
}

static void pool_destroy(pool *p, const axl_alloc *a) {
    (void)p, (void)a;
}

static axl_status pool_create(const axl_alloc *a, size_t workers, pool **out) {
    (void)a, (void)workers;
    *out = NULL;
    return axl_fail(AXL_ERROR_INVALID_ARGUMENT, "AXL_EXEC_POOL is not available on this platform "
                                                "yet; use AXL_EXEC_SERIAL or AXL_EXEC_CALLER");
}
#endif

/* ---- sessions --------------------------------------------------------------------- */

struct axl_session {
    const axl_model *model;
    const axl_alloc *alloc;
    axl_exec exec;
    /* AXL_EXEC_CALLER: the caller's executor, reached through caller_for. */
    void *caller_context;
    axl_parallel_for_fn caller_parallel_for;
    pool *pool;
    axl_workspace ws;
    size_t max_tokens;
    float *token_weights; /* max_tokens */
    const char *kernels;  /* selected CPU tier, or "cuda" */
#ifdef AXL_HAVE_CUDA
    axl_cuda *cuda; /* GPU backend; heads still run on the CPU */
    float *hidden;  /* max_tokens * H host rows downloaded from the GPU */
#endif
};

/* Caller-executor tasks run on threads the library does not own: each one
 * runs in the default floating-point environment and restores the thread's. */
typedef struct {
    axl_task_fn fn;
    void *arg;
} guarded_task;

static void run_guarded(void *arg, size_t begin, size_t end) {
    const guarded_task *g = arg;
    axl_fpenv env;
    axl_fpenv_enter(&env);
    g->fn(g->arg, begin, end);
    axl_fpenv_leave(&env);
}

static void caller_for(void *context, size_t n, axl_task_fn fn, void *arg) {
    const axl_session *s = context;
    guarded_task g = {fn, arg};
    s->caller_parallel_for(s->caller_context, n, run_guarded, &g);
}

const char *axl_session_kernels(const axl_session *s) {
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

axl_status axl_session_create(const axl_model *model, const axl_session_options *opt,
                              axl_session **out) {
    axl_clear_error();
    if (!out)
        return axl_fail(AXL_ERROR_INVALID_ARGUMENT, "axl_session_create: out is NULL");
    *out = NULL;
    if (!model)
        return axl_fail(AXL_ERROR_INVALID_ARGUMENT, "axl_session_create: model is NULL");
    axl_session_options o = AXL_SESSION_OPTIONS_INIT;
    if (opt) {
        if (opt->struct_size < sizeof o || opt->api_version != AXL_API_VERSION)
            return axl_fail(AXL_ERROR_INVALID_ARGUMENT,
                            "axl_session_options: struct_size or api_version mismatch");
        o = *opt;
    }
    size_t max_tokens = o.max_tokens ? o.max_tokens : AXL_MAX_TOKENS;
    if (max_tokens < 2 || max_tokens > AXL_MAX_TOKENS)
        return axl_fail(AXL_ERROR_INVALID_ARGUMENT,
                        "axl_session_options.max_tokens must be 0 or 2..%d", AXL_MAX_TOKENS);
    const axl_alloc *a = axl_model_alloc(model);
    axl_session *s = axl_calloc(a, 1, sizeof *s);
    if (!s)
        return axl_fail(AXL_ERROR_OUT_OF_MEMORY, "axl_session_create: out of memory");
    s->model = model;
    s->alloc = a;
    s->max_tokens = max_tokens;
    axl_status st = AXL_OK;
    switch (o.mode) {
    case AXL_EXEC_SERIAL:
        s->exec = axl_exec_serial;
        break;
    case AXL_EXEC_POOL:
        if (o.threads < 1 || o.threads > 256) {
            st = axl_fail(AXL_ERROR_INVALID_ARGUMENT,
                          "axl_session_options.threads must be 1..256 for a pool");
            break;
        }
        st = pool_create(a, o.threads - 1, &s->pool);
        if (!st)
            s->exec = (axl_exec){s->pool, pool_for, o.threads, NULL};
        break;
    case AXL_EXEC_CALLER:
        if (!o.parallel_for) {
            st = axl_fail(AXL_ERROR_INVALID_ARGUMENT,
                          "axl_session_options.parallel_for is required");
            break;
        }
        s->caller_context = o.executor_context;
        s->caller_parallel_for = o.parallel_for;
        s->exec = (axl_exec){s, caller_for, 1, NULL};
        break;
    default:
        st = axl_fail(AXL_ERROR_INVALID_ARGUMENT, "unknown execution mode %u", (unsigned)o.mode);
    }
    int device = 0, cuda = st ? 0 : parse_cuda(o.kernels, &device);
    if (cuda < 0)
        st = axl_fail(AXL_ERROR_INVALID_ARGUMENT, "axl_session_options.kernels: malformed \"%s\"",
                      o.kernels);
    if (!st && cuda) {
#ifdef AXL_HAVE_CUDA
        s->exec.linear = axl_linear_select(NULL, NULL); /* CPU-side heads */
        s->kernels = "cuda";
        st = axl_cuda_create(s->alloc, axl_model_weights(model), device, max_tokens, &s->cuda);
        if (!st && !(s->hidden = axl_calloc(a, max_tokens * AXL_HIDDEN, sizeof(float))))
            st = axl_fail(AXL_ERROR_OUT_OF_MEMORY, "axl_session_create: out of memory");
#else
        st = axl_fail(AXL_ERROR_INVALID_ARGUMENT,
                      "axl_session_options.kernels: this build has no CUDA backend");
#endif
    } else if (!st) {
        const char *chosen = NULL;
        s->exec.linear = axl_linear_select(o.kernels, &chosen);
        if (!s->exec.linear)
            st = axl_fail(AXL_ERROR_INVALID_ARGUMENT,
                          "axl_session_options.kernels: \"%s\" is not available here", o.kernels);
        else
            s->kernels = chosen;
        if (!st)
            st = axl_workspace_init(&s->ws, a, max_tokens, 1);
    }
    if (!st && !(s->token_weights = axl_calloc(a, max_tokens, sizeof(float))))
        st = axl_fail(AXL_ERROR_OUT_OF_MEMORY, "axl_session_create: out of memory");
    if (st) {
        axl_session_free(s);
        return st;
    }
    *out = s;
    return AXL_OK;
}

void axl_session_free(axl_session *s) {
    if (!s)
        return;
#ifdef AXL_HAVE_CUDA
    axl_cuda_free(s->cuda);
    axl_free(s->alloc, s->hidden);
#endif
    pool_destroy(s->pool, s->alloc);
    axl_workspace_free(&s->ws, s->alloc);
    axl_free(s->alloc, s->token_weights);
    axl_free(s->alloc, s);
}

/* Runs the encoder on packed sequences; *hidden receives the final hidden
 * states ([n, H]; with cls_only, only each sequence's first row is valid). */
static axl_status forward(axl_session *s, const uint32_t *ids, const size_t *offsets, size_t nseq,
                          int cls_only, const float **hidden) {
#ifdef AXL_HAVE_CUDA
    if (s->cuda) {
        *hidden = s->hidden;
        return axl_cuda_forward(s->cuda, ids, offsets, nseq, cls_only, s->hidden);
    }
#endif
    (void)cls_only;
    *hidden = s->ws.x;
    return axl_encoder_forward_batch(axl_model_weights(s->model), &s->exec, &s->ws, ids, offsets,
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

void axl_embeddings_free(axl_session *s, axl_embedding *e, size_t n) {
    if (!s || !e)
        return;
    for (size_t i = 0; i < n; i++) {
        axl_free(s->alloc, (void *)e[i].dense);
        axl_free(s->alloc, (void *)e[i].sparse);
    }
    axl_free(s->alloc, e);
}

/* Heads for one sequence whose final hidden states start at h. */
static axl_status embed_heads(axl_session *s, const axl_token_list *tl, const float *h,
                              uint32_t outputs, axl_embedding *e) {
    size_t n = tl->count;
    const axl_encoder_weights *w = axl_model_weights(s->model);
    e->tokens = (uint32_t)n;
    e->truncated = tl->truncated;
    if (outputs & AXL_EMBED_DENSE) {
        float *d = axl_malloc(s->alloc, AXL_HIDDEN * sizeof(float));
        if (!d)
            return axl_fail(AXL_ERROR_OUT_OF_MEMORY, "axl_embed: out of memory");
        axl_head_dense(h, d);
        e->dense = d;
        e->dense_dim = AXL_HIDDEN;
    }
    if (outputs & AXL_EMBED_SPARSE) {
        axl_head_sparse_tokens(w, h, n, s->token_weights);
        occ *o = axl_calloc(s->alloc, n, sizeof *o);
        if (!o)
            return axl_fail(AXL_ERROR_OUT_OF_MEMORY, "axl_embed: out of memory");
        size_t m = 0;
        for (size_t i = 0; i < n; i++) {
            uint32_t id = tl->tokens[i].id;
            if (id == AXL_TOKEN_BOS || id == AXL_TOKEN_PAD || id == AXL_TOKEN_EOS ||
                id == AXL_TOKEN_UNK)
                continue;
            if (!(s->token_weights[i] > 0))
                continue;
            o[m++] = (occ){id, (uint32_t)i, s->token_weights[i]};
        }
        qsort(o, m, sizeof *o, occ_cmp);
        axl_sparse_term *terms = axl_calloc(s->alloc, m ? m : 1, sizeof *terms);
        if (!terms) {
            axl_free(s->alloc, o);
            return axl_fail(AXL_ERROR_OUT_OF_MEMORY, "axl_embed: out of memory");
        }
        size_t k = 0;
        for (size_t i = 0; i < m; i++) {
            if (k && terms[k - 1].token_id == o[i].id) {
                if (o[i].w > terms[k - 1].weight)
                    terms[k - 1].weight = o[i].w;
                continue;
            }
            const axl_token *t =
                &tl->tokens[o[i].pos]; /* first occurrence: sorted by position within id */
            terms[k++] = (axl_sparse_term){o[i].id, o[i].w, t->begin, t->end};
        }
        axl_free(s->alloc, o);
        e->sparse = terms;
        e->sparse_count = k;
    }
    return AXL_OK;
}

/* Tokenizes all texts, then runs them in packed batches of up to the session's
 * token budget. Results are bit-identical to embedding each text alone. */
static axl_status embed_all(axl_session *s, const axl_string *texts, size_t n, uint32_t outputs,
                            uint32_t max_tokens, axl_embedding *e) {
    const axl_tokenizer *tok = axl_model_tokenizer(s->model);
    axl_token_list *tl = axl_calloc(s->alloc, n, sizeof *tl);
    uint32_t *ids = axl_calloc(s->alloc, s->max_tokens, sizeof *ids);
    size_t *offsets = axl_calloc(s->alloc, s->max_tokens + 1, sizeof *offsets);
    axl_status st = AXL_OK;
    if (!tl || !ids || !offsets) {
        st = axl_fail(AXL_ERROR_OUT_OF_MEMORY, "axl_embed: out of memory");
        goto done;
    }
    for (size_t i = 0; i < n && !st; i++)
        st = axl_tokenizer_encode(tok, s->alloc, texts[i].data, texts[i].length, true, max_tokens,
                                  false, &tl[i]);
    for (size_t i = 0; i < n && !st;) {
        size_t first = i, rows = 0, nseq = 0;
        offsets[0] = 0;
        while (i < n && (nseq == 0 || rows + tl[i].count <= s->max_tokens)) {
            for (size_t k = 0; k < tl[i].count; k++)
                ids[rows + k] = tl[i].tokens[k].id;
            rows += tl[i].count;
            offsets[++nseq] = rows;
            i++;
        }
        const float *hidden = NULL;
        /* dense needs only <s>; sparse needs every row */
        st = forward(s, ids, offsets, nseq, !(outputs & AXL_EMBED_SPARSE), &hidden);
        for (size_t q = 0; q < nseq && !st; q++)
            st = embed_heads(s, &tl[first + q], hidden + offsets[q] * AXL_HIDDEN, outputs,
                             &e[first + q]);
    }
done:
    if (tl)
        for (size_t i = 0; i < n; i++)
            axl_free(s->alloc, tl[i].tokens);
    axl_free(s->alloc, tl);
    axl_free(s->alloc, ids);
    axl_free(s->alloc, offsets);
    return st;
}

axl_status axl_embed(axl_session *s, const axl_string *texts, size_t n,
                     const axl_embed_options *opt, axl_embedding **out) {
    axl_clear_error();
    if (!out)
        return axl_fail(AXL_ERROR_INVALID_ARGUMENT, "axl_embed: out is NULL");
    *out = NULL;
    if (!s || (!texts && n))
        return axl_fail(AXL_ERROR_INVALID_ARGUMENT, "axl_embed: NULL argument");
    if (axl_model_kind_of(s->model) != AXL_MODEL_BGE_M3)
        return axl_fail(AXL_ERROR_INVALID_ARGUMENT, "axl_embed requires a BGE-M3 model");
    axl_embed_options o = AXL_EMBED_OPTIONS_INIT;
    if (opt) {
        if (opt->struct_size < sizeof o)
            return axl_fail(AXL_ERROR_INVALID_ARGUMENT, "axl_embed_options.struct_size");
        o = *opt;
    }
    if (!(o.outputs & (AXL_EMBED_DENSE | AXL_EMBED_SPARSE)) || (o.outputs & ~3u))
        return axl_fail(AXL_ERROR_INVALID_ARGUMENT,
                        "axl_embed_options.outputs must select dense and/or sparse");
    uint32_t max = o.max_tokens ? o.max_tokens : (uint32_t)s->max_tokens;
    if (max < 2 || max > s->max_tokens)
        return axl_fail(AXL_ERROR_INVALID_ARGUMENT, "axl_embed_options.max_tokens must be 2..%zu",
                        s->max_tokens);
    for (size_t i = 0; i < n; i++)
        if (!texts[i].data && texts[i].length)
            return axl_fail(AXL_ERROR_INVALID_ARGUMENT, "axl_embed: text %zu is NULL", i);
    axl_embedding *e = axl_calloc(s->alloc, n ? n : 1, sizeof *e);
    if (!e)
        return axl_fail(AXL_ERROR_OUT_OF_MEMORY, "axl_embed: out of memory");
    axl_fpenv env;
    axl_fpenv_enter(&env);
    axl_status st = n ? embed_all(s, texts, n, o.outputs, max, e) : AXL_OK;
    axl_fpenv_leave(&env);
    if (st) {
        axl_embeddings_free(s, e, n);
        return st;
    }
    *out = e;
    return AXL_OK;
}

/* ---- reranking ------------------------------------------------------------------------ */

/* Token ids of one pair under the chosen policy. query: raw text (longest-first
 * re-encodes the pair); q: the query's tokens without specials, cut to max_query_tokens
 * (passage policy). */
static axl_status pair_ids(axl_session *s, axl_string query, const axl_token_list *q,
                           axl_string passage, const axl_rerank_options *o, uint32_t **ids_out,
                           size_t *n_out, uint32_t *trunc_out) {
    const axl_tokenizer *tok = axl_model_tokenizer(s->model);
    axl_token_list tl = {0};
    uint32_t *ids = NULL;
    size_t n = 0;
    axl_status st;
    if (o->truncation == AXL_TRUNCATE_LONGEST_FIRST) {
        st = axl_tokenizer_encode_pair(tok, s->alloc, query.data, query.length, passage.data,
                                       passage.length, o->max_tokens, &tl);
        if (st)
            return st;
        n = tl.count;
        *trunc_out = tl.truncated;
        if (!(ids = axl_calloc(s->alloc, n, sizeof *ids)))
            goto oom;
        for (size_t i = 0; i < n; i++)
            ids[i] = tl.tokens[i].id;
    } else {
        /* The query was tokenized to at most max_query_tokens; the passage
         * takes the rest, and tokenization stops once it is full. */
        size_t qn = q->count, room = o->max_tokens - 4 - qn;
        st = axl_tokenizer_encode(tok, s->alloc, passage.data, passage.length, false,
                                  (uint32_t)room, false, &tl);
        if (st)
            return st;
        size_t pn = tl.count;
        *trunc_out = q->truncated || tl.truncated;
        n = qn + pn + 4;
        if (!(ids = axl_calloc(s->alloc, n, sizeof *ids)))
            goto oom;
        size_t k = 0;
        ids[k++] = AXL_TOKEN_BOS;
        for (size_t i = 0; i < qn; i++)
            ids[k++] = q->tokens[i].id;
        ids[k++] = AXL_TOKEN_EOS;
        ids[k++] = AXL_TOKEN_EOS;
        for (size_t i = 0; i < pn; i++)
            ids[k++] = tl.tokens[i].id;
        ids[k++] = AXL_TOKEN_EOS;
    }
    axl_free(s->alloc, tl.tokens);
    if (n > s->max_tokens) {
        axl_free(s->alloc, ids);
        return axl_fail(AXL_ERROR_REQUEST,
                        "axl_rerank: pair of %zu tokens exceeds the session maximum %zu", n,
                        s->max_tokens);
    }
    *ids_out = ids;
    *n_out = n;
    return AXL_OK;
oom:
    axl_free(s->alloc, tl.tokens);
    return axl_fail(AXL_ERROR_OUT_OF_MEMORY, "axl_rerank: out of memory");
}

/* Scores all pairs in packed batches of up to the session's token budget;
 * bit-identical to scoring each pair alone. */
static axl_status rerank_all(axl_session *s, axl_string query, const axl_token_list *q,
                             const axl_string *passages, size_t n, const axl_rerank_options *o,
                             float *scores, uint32_t *truncated) {
    uint32_t **ids = axl_calloc(s->alloc, n, sizeof *ids);
    size_t *len = axl_calloc(s->alloc, n, sizeof *len),
           *offsets = axl_calloc(s->alloc, s->max_tokens + 1, sizeof *offsets);
    uint32_t *packed = axl_calloc(s->alloc, s->max_tokens, sizeof *packed);
    axl_status st = AXL_OK;
    if (!ids || !len || !offsets || !packed) {
        st = axl_fail(AXL_ERROR_OUT_OF_MEMORY, "axl_rerank: out of memory");
        goto done;
    }
    for (size_t i = 0; i < n && !st; i++) {
        uint32_t tr = 0;
        if (!passages[i].data && passages[i].length)
            st = axl_fail(AXL_ERROR_INVALID_ARGUMENT, "axl_rerank: passage %zu is NULL", i);
        else
            st = pair_ids(s, query, q, passages[i], o, &ids[i], &len[i], &tr);
        if (!st && truncated)
            truncated[i] = tr;
    }
    for (size_t i = 0; i < n && !st;) {
        size_t first = i, rows = 0, nseq = 0;
        offsets[0] = 0;
        while (i < n && (nseq == 0 || rows + len[i] <= s->max_tokens)) {
            memcpy(packed + rows, ids[i], len[i] * sizeof *packed);
            rows += len[i];
            offsets[++nseq] = rows;
            i++;
        }
        const float *hidden = NULL;
        st = forward(s, packed, offsets, nseq, 1, &hidden);
        for (size_t k = 0; k < nseq && !st; k++)
            scores[first + k] =
                axl_head_rerank(axl_model_weights(s->model), hidden + offsets[k] * AXL_HIDDEN);
    }
done:
    if (ids)
        for (size_t i = 0; i < n; i++)
            axl_free(s->alloc, ids[i]);
    axl_free(s->alloc, ids);
    axl_free(s->alloc, len);
    axl_free(s->alloc, offsets);
    axl_free(s->alloc, packed);
    return st;
}

axl_status axl_rerank(axl_session *s, axl_string query, const axl_string *passages, size_t n,
                      const axl_rerank_options *opt, float *scores, uint32_t *truncated) {
    axl_clear_error();
    if (!s || (!passages && n) || (!scores && n) || (!query.data && query.length))
        return axl_fail(AXL_ERROR_INVALID_ARGUMENT, "axl_rerank: NULL argument");
    if (axl_model_kind_of(s->model) != AXL_MODEL_BGE_RERANKER_V2_M3)
        return axl_fail(AXL_ERROR_INVALID_ARGUMENT,
                        "axl_rerank requires a bge-reranker-v2-m3 model");
    axl_rerank_options o = AXL_RERANK_OPTIONS_INIT;
    if (opt) {
        if (opt->struct_size < sizeof o)
            return axl_fail(AXL_ERROR_INVALID_ARGUMENT, "axl_rerank_options.struct_size");
        o = *opt;
    }
    /* Defaults fit the session: 1024 or the session maximum if smaller, and a
     * query budget of 256 or what the pair budget leaves. */
    if (!o.max_tokens)
        o.max_tokens = s->max_tokens < 1024 ? (uint32_t)s->max_tokens : 1024u;
    if (!o.max_query_tokens && o.max_tokens >= 6)
        o.max_query_tokens = o.max_tokens - 5 < 256 ? o.max_tokens - 5 : 256u;
    if (o.truncation != AXL_TRUNCATE_PASSAGE && o.truncation != AXL_TRUNCATE_LONGEST_FIRST)
        return axl_fail(AXL_ERROR_INVALID_ARGUMENT, "axl_rerank_options.truncation is unknown");
    if (o.max_tokens < 6 || o.max_tokens > s->max_tokens)
        return axl_fail(AXL_ERROR_INVALID_ARGUMENT, "axl_rerank_options.max_tokens must be 6..%zu",
                        s->max_tokens);
    if (o.truncation == AXL_TRUNCATE_PASSAGE && o.max_query_tokens > o.max_tokens - 5)
        return axl_fail(AXL_ERROR_INVALID_ARGUMENT,
                        "axl_rerank_options.max_query_tokens must be at most max_tokens - 5");
    for (size_t i = 0; i < n; i++) {
        scores[i] = 0;
        if (truncated)
            truncated[i] = 0;
    }
    /* The passage policy tokenizes the query once; longest-first re-encodes each pair. */
    axl_token_list q = {0};
    axl_status st = AXL_OK;
    axl_fpenv env;
    axl_fpenv_enter(&env);
    if (o.truncation == AXL_TRUNCATE_PASSAGE)
        st = axl_tokenizer_encode(axl_model_tokenizer(s->model), s->alloc, query.data, query.length,
                                  false, o.max_query_tokens, false, &q);
    if (n && !st)
        st = rerank_all(s, query, &q, passages, n, &o, scores, truncated);
    axl_fpenv_leave(&env);
    axl_free(s->alloc, q.tokens);
    if (st)
        for (size_t i = 0; i < n; i++) {
            scores[i] = 0;
            if (truncated)
                truncated[i] = 0;
        }
    return st;
}
