/*
 * Axl Rose: XLM-R retrieval inference (BGE-M3 embeddings and sparse weights,
 * bge-reranker-v2-m3 scores) in C11.
 *
 * Copyright 2026 Artalis. Licensed under the Apache License, Version 2.0.
 *
 * Contract:
 * - Ownership: a model must outlive every session created from it, and a
 *   session every result it returned (axl_embeddings_free and
 *   axl_session_free use the model's allocator).
 * - Threads: a model is immutable after load and may be shared. A session is
 *   used by one thread at a time. Errors are per thread (axl_last_error).
 * - Floating point: results do not depend on the caller's floating-point
 *   environment. Library work runs in the C default one (round-to-nearest, no
 *   flush-to-zero or denormals-are-zero), on the calling thread, pool workers
 *   and caller-executor tasks alike, and each thread's own environment is
 *   restored before control returns to the caller.
 * - Stack: the calling thread and every executor thread need 256 KiB.
 */
#ifndef AXL_ROSE_H
#define AXL_ROSE_H

#include <stddef.h>
#include <stdint.h>

/* The library is built with hidden visibility; AXL_API marks the exported
 * interface. Windows DLL consumers define AXL_SHARED. */
#if defined(_WIN32) && defined(AXL_SHARED)
#if defined(AXL_BUILD_SHARED)
#define AXL_API __declspec(dllexport)
#else
#define AXL_API __declspec(dllimport)
#endif
#elif defined(__GNUC__) && !defined(_WIN32)
#define AXL_API __attribute__((visibility("default")))
#else
#define AXL_API
#endif

#ifdef __cplusplus
extern "C" {
#endif

#define AXL_API_VERSION 1u

typedef struct axl_model axl_model;

/* Public discriminants have a fixed representation; their values are ABI. */
typedef uint32_t axl_status;

enum {
    AXL_OK = 0,
    AXL_ERROR_INVALID_ARGUMENT = 1,
    AXL_ERROR_IO = 2,
    AXL_ERROR_MODEL = 3,
    AXL_ERROR_REQUEST = 4,
    AXL_ERROR_OUT_OF_MEMORY = 5,
    AXL_ERROR_INTERNAL = 6
};

typedef uint32_t axl_log_level;

enum { AXL_LOG_ERROR = 0, AXL_LOG_WARNING = 1, AXL_LOG_INFO = 2 };

typedef void *(*axl_allocate_fn)(void *context, size_t size);
typedef void *(*axl_reallocate_fn)(void *context, void *allocation, size_t size);
typedef void (*axl_release_fn)(void *context, void *allocation);
/* The message is borrowed and valid only for the duration of the callback. */
typedef void (*axl_log_fn)(void *context, axl_log_level level, const char *message);

/* malloc/realloc/free semantics with alignment suitable for every C type. All
 * three must be set, or all NULL for the C library allocator. Callbacks may be
 * called concurrently and must stay valid until the model is released. */
typedef struct {
    size_t struct_size;
    void *context;
    axl_allocate_fn allocate;
    axl_reallocate_fn reallocate;
    axl_release_fn release;
} axl_allocator;

/* Load flags. */
enum {
    /* Skip SHA-256 verification of model.safetensors against the manifest.
     * Structure, names, shapes and dtypes are always validated, and the
     * tokenizer and manifest hashes are always checked. */
    AXL_LOAD_SKIP_WEIGHT_HASH = 1u << 0
};

typedef struct {
    size_t struct_size;
    uint32_t api_version;
    uint32_t flags;
    axl_allocator allocator;
    void *log_context;
    axl_log_fn log;
} axl_model_options;

#define AXL_MODEL_OPTIONS_INIT                                                                     \
    {sizeof(axl_model_options),                                                                    \
     AXL_API_VERSION,                                                                              \
     0u,                                                                                           \
     {sizeof(axl_allocator), NULL, NULL, NULL, NULL},                                              \
     NULL,                                                                                         \
     NULL}

/* Counted UTF-8; need not be NUL-terminated. */
typedef struct {
    const char *data;
    size_t length;
} axl_string;

typedef uint32_t axl_model_kind;

enum { AXL_MODEL_BGE_M3 = 1, AXL_MODEL_BGE_RERANKER_V2_M3 = 2 };

typedef struct {
    size_t struct_size;
    uint32_t api_version;
    axl_model_kind kind;
    /* Borrowed static or model-lifetime strings. */
    const char *model_name;
    const char *weights_sha256;
    const char *tokenizer_sha256;
    uint32_t vocab_size;
    uint32_t hidden_size;
    uint32_t layers;
    uint32_t heads;
    uint32_t intermediate_size;
    uint32_t max_positions; /* usable tokens per sequence, including <s> and </s> */
} axl_model_info;

/* Tokenization. Input text is always literal: strings such as "<s>" or
 * "<mask>" inside the text never become control tokens. Control tokens are
 * inserted only by the engine (add_special). */
typedef struct {
    size_t struct_size;
    uint32_t add_special; /* nonzero: <s> ... </s> */
    uint32_t max_tokens;  /* 0 = model maximum; includes special tokens */
} axl_tokenize_options;

#define AXL_TOKENIZE_OPTIONS_INIT {sizeof(axl_tokenize_options), 1u, 0u}

typedef struct {
    uint32_t id;
    /* Byte span in the caller's original text; special tokens have begin == end. */
    uint32_t begin;
    uint32_t end;
} axl_token;

typedef struct {
    const axl_token *tokens;
    size_t count;
    uint32_t truncated; /* nonzero when tokens were dropped to respect max_tokens */
    size_t untruncated_count;
} axl_tokens;

/* ---- sessions and execution (M1) -------------------------------------------
 * A session owns a workspace and an execution strategy, and runs one call at
 * a time: axl_embed or axl_rerank on a session that is running a call (from
 * another thread, or from inside its executor) fails with
 * AXL_ERROR_INVALID_ARGUMENT, writes none of its outputs and leaves the
 * running call unaffected. Freeing
 * a session while it runs a call is undefined. A model may be shared by
 * sessions on different threads. Results
 * never depend on the execution mode or the number of threads. */

typedef struct axl_session axl_session;

/* Executes fn(arg, b, e) over disjoint ranges covering [0, n) and returns
 * when every range has finished. */
typedef void (*axl_task_fn)(void *arg, size_t begin, size_t end);
typedef void (*axl_parallel_for_fn)(void *context, size_t n, axl_task_fn fn, void *arg);

typedef uint32_t axl_exec_mode;

enum {
    AXL_EXEC_SERIAL = 0, /* single-threaded reference */
    AXL_EXEC_POOL = 1,   /* internal bounded thread pool owned by the session */
    AXL_EXEC_CALLER = 2  /* caller-supplied executor (e.g. Hull) */
};

typedef struct {
    size_t struct_size;
    uint32_t api_version;
    axl_exec_mode mode;
    uint32_t threads;    /* AXL_EXEC_POOL: threads (1..256), the calling thread included */
    uint32_t max_tokens; /* longest sequence the session accepts (2..8192); 0 = 8192 */
    /* AXL_EXEC_CALLER. Threads that run fn need at least 256 KiB of stack. Each
     * task sets the default floating-point environment and restores the
     * thread's own afterwards. */
    void *executor_context;
    axl_parallel_for_fn parallel_for;
    /* CPU kernel tier: NULL selects the best canonical tier ("neon" on arm64,
     * "avx2" on x86-64 CPUs that have it, else "scalar"); canonical tiers are
     * bit-identical to "scalar", the reference. "neon-fma" and "avx2-fma" are
     * opt-in, faster, and differ in the last bits (tolerance-qualified).
     * A canonical tier fails with AXL_ERROR_INTERNAL if the library was
     * compiled with floating-point contraction (-ffp-contract=fast).
     * "cuda" or "cuda:N" runs the encoder on GPU N (builds with CUDA=1 only):
     * tolerance-qualified, and results may depend on batch composition. The
     * calling thread's current CUDA device is restored after every call;
     * a pending, unchecked CUDA launch error on that thread is cleared.
     * With "cuda" the mode is validated but no executor runs: the encoder
     * runs on the GPU and the heads on the calling thread. */
    const char *kernels;
} axl_session_options;

#define AXL_SESSION_OPTIONS_INIT                                                                   \
    {sizeof(axl_session_options), AXL_API_VERSION, AXL_EXEC_SERIAL, 0u, 0u, NULL, NULL, NULL}

AXL_API axl_status axl_session_create(const axl_model *model, const axl_session_options *options,
                                      axl_session **out);
AXL_API void axl_session_free(axl_session *session);
/* Name of the CPU kernel tier the session uses (static string). */
AXL_API const char *axl_session_kernels(const axl_session *session);

/* ---- BGE-M3 embeddings (M1) ------------------------------------------------- */

enum { AXL_EMBED_DENSE = 1u << 0, AXL_EMBED_SPARSE = 1u << 1 };

typedef struct {
    size_t struct_size;
    uint32_t outputs;    /* AXL_EMBED_DENSE | AXL_EMBED_SPARSE */
    uint32_t max_tokens; /* per text, including <s> and </s>; 0 = session maximum */
} axl_embed_options;

#define AXL_EMBED_OPTIONS_INIT {sizeof(axl_embed_options), AXL_EMBED_DENSE | AXL_EMBED_SPARSE, 0u}

/* One sparse lexical weight: the maximum over the text's occurrences of the
 * token; begin/end is the byte span of the first occurrence in the input. */
typedef struct {
    uint32_t token_id;
    float weight;
    uint32_t begin;
    uint32_t end;
} axl_sparse_term;

typedef struct {
    const float *dense; /* 1024 floats, L2-normalised; NULL unless requested */
    size_t dense_dim;
    const axl_sparse_term
        *sparse; /* sorted by token_id; special tokens and weights <= 0 excluded */
    size_t sparse_count;
    uint32_t tokens;    /* tokens encoded, including <s> and </s> */
    uint32_t truncated; /* nonzero when the text exceeded max_tokens */
} axl_embedding;

/* Requires a BGE-M3 model. *out is an array of n embeddings, released with
 * axl_embeddings_free(session, *out, n). */
AXL_API axl_status axl_embed(axl_session *session, const axl_string *texts, size_t n,
                             const axl_embed_options *options, axl_embedding **out);
AXL_API void axl_embeddings_free(axl_session *session, axl_embedding *embeddings, size_t n);

/* ---- bge-reranker-v2-m3 relevance scores (M2) --------------------------------
 * Each (query, passage) pair is encoded as <s> query </s></s> passage </s>.
 *
 * AXL_TRUNCATE_PASSAGE (default): the query is cut to max_query_tokens and the
 *   passage takes the rest of max_tokens. Truncation never shortens the query
 *   to make room for a long passage.
 * AXL_TRUNCATE_LONGEST_FIRST: Hugging Face's longest_first pair truncation to
 *   max_tokens (max_query_tokens ignored). Provided for exact comparison with
 *   HF/FlagEmbedding pipelines.
 *
 * Score relevance on passages, not whole long documents: pool passage scores
 * per document in the application. */

typedef uint32_t axl_truncation;

enum { AXL_TRUNCATE_PASSAGE = 0, AXL_TRUNCATE_LONGEST_FIRST = 1 };

typedef struct {
    size_t struct_size;
    uint32_t max_tokens;       /* per pair including the four specials (6..session maximum);
                                  0 = 1024, or the session maximum if smaller */
    uint32_t max_query_tokens; /* AXL_TRUNCATE_PASSAGE only; at most max_tokens - 5;
                                  0 = 256, or max_tokens - 5 if smaller */
    axl_truncation truncation;
} axl_rerank_options;

#define AXL_RERANK_OPTIONS_INIT {sizeof(axl_rerank_options), 0u, 0u, AXL_TRUNCATE_PASSAGE}

/* Requires a bge-reranker-v2-m3 model. Writes n raw logits to scores (higher
 * is more relevant; apply a sigmoid for a 0..1 value). If truncated is not
 * NULL it receives n flags marking pairs that were truncated. */
AXL_API axl_status axl_rerank(axl_session *session, axl_string query, const axl_string *passages,
                              size_t n, const axl_rerank_options *options, float *scores,
                              uint32_t *truncated);

AXL_API const char *axl_version(void);
AXL_API uint32_t axl_api_version(void);
AXL_API const char *axl_status_string(axl_status status);
/* The calling thread's most recent failure. Valid until the next call on this thread. */
AXL_API const char *axl_last_error(void);

/* Loads a validated artefact directory: axl-manifest.json, model.safetensors,
 * tokenizer.json. On failure *out is NULL. The path is UTF-8 (on Windows
 * too). model.safetensors is memory-mapped: it must not be modified or
 * truncated while the model is loaded (on POSIX systems a truncated mapping
 * raises SIGBUS). */
AXL_API axl_status axl_model_load(const char *directory, const axl_model_options *options,
                                  axl_model **out);
AXL_API void axl_model_free(axl_model *model);
AXL_API axl_status axl_model_get_info(const axl_model *model, axl_model_info *info);

/* Largest accepted text, in bytes, for one tokenize, embed or rerank input
 * (each query and passage separately). Longer texts fail with
 * AXL_ERROR_REQUEST. Tokenization streams over the text: its memory does not
 * grow with the text (a few MiB at most, for adversarial input).
 * axl_embed, and axl_rerank with AXL_TRUNCATE_PASSAGE, stop reading once the
 * token budget is full. axl_tokenize reads to the end to report
 * untruncated_count, and AXL_TRUNCATE_LONGEST_FIRST to compare both texts'
 * full lengths, so their time is proportional to the text (axl_rerank reads
 * the query once per call, and each passage once). */
#define AXL_MAX_TEXT_BYTES (16u << 20)

/* Thread-safe for a shared model. *out is owned by the caller: axl_tokens_free. */
AXL_API axl_status axl_tokenize(const axl_model *model, axl_string text,
                                const axl_tokenize_options *options, axl_tokens **out);
/* `model` must be the model that produced `tokens` (its allocator releases them). */
AXL_API void axl_tokens_free(const axl_model *model, axl_tokens *tokens);

#ifdef __cplusplus
}
#endif
#endif
