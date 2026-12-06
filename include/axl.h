/*
 * Axl Rose: XLM-R retrieval inference (BGE-M3 embeddings and sparse weights,
 * bge-reranker-v2-m3 scores) in C11.
 *
 * Copyright 2026 Artalis. Licensed under the Apache License, Version 2.0.
 *
 * Milestone M0 surface: model loading (validated safetensors + tokenizer) and
 * tokenization. Encoder entry points (axl_embed, axl_rerank) arrive in M1/M2.
 */
#ifndef AXL_ROSE_H
#define AXL_ROSE_H

#include <stddef.h>
#include <stdint.h>

#if defined(_WIN32) && defined(AXL_SHARED)
#if defined(AXL_BUILD_SHARED)
#define AXL_API __declspec(dllexport)
#else
#define AXL_API __declspec(dllimport)
#endif
#elif defined(__GNUC__) && defined(AXL_SHARED)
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
    {                                                                                              \
        sizeof(axl_model_options), AXL_API_VERSION, 0u,                                            \
            {sizeof(axl_allocator), NULL, NULL, NULL, NULL}, NULL, NULL                            \
    }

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

AXL_API const char *axl_version(void);
AXL_API uint32_t axl_api_version(void);
AXL_API const char *axl_status_string(axl_status status);
/* The calling thread's most recent failure. Valid until the next call on this thread. */
AXL_API const char *axl_last_error(void);

/* Loads a validated artefact directory: axl-manifest.json, model.safetensors,
 * tokenizer.json. On failure *out is NULL. */
AXL_API axl_status axl_model_load(const char *directory, const axl_model_options *options,
                                  axl_model **out);
AXL_API void axl_model_free(axl_model *model);
AXL_API axl_status axl_model_get_info(const axl_model *model, axl_model_info *info);

/* Thread-safe for a shared model. *out is owned by the caller: axl_tokens_free. */
AXL_API axl_status axl_tokenize(const axl_model *model, axl_string text,
                                const axl_tokenize_options *options, axl_tokens **out);
AXL_API void axl_tokens_free(const axl_model *model, axl_tokens *tokens);

#ifdef __cplusplus
}
#endif
#endif
