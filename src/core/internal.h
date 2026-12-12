/*
 * Internal interfaces shared by the Xlm Rose modules. Not installed.
 * Copyright 2026 Artalis. Licensed under the Apache License, Version 2.0.
 */
#ifndef XLM_INTERNAL_H
#define XLM_INTERNAL_H

#include <fenv.h>
#include <stdarg.h>
#include <stdbool.h>
#include <stddef.h>
#include <stdint.h>

#include "xlm.h"

#if defined(__GNUC__) || defined(__clang__)
#if defined(__MINGW32__)
/* MinGW: check the C99 dialect (%zu); foundation.c selects MinGW's C99 stdio. */
#define XLM_PRINTF(a, b) __attribute__((format(gnu_printf, a, b)))
#else
#define XLM_PRINTF(a, b) __attribute__((format(printf, a, b)))
#endif
#define XLM_UNUSED __attribute__((unused))
#else
#define XLM_PRINTF(a, b)
#define XLM_UNUSED
#endif

/* ---- errors (foundation.c) ---------------------------------------------- */

/* Records a thread-local message for xlm_last_error() and returns status. */
xlm_status xlm_fail(xlm_status status, const char *fmt, ...) XLM_PRINTF(2, 3);
void xlm_clear_error(void);

/* ---- allocation (foundation.c) ------------------------------------------ */

typedef struct {
    void *context;
    xlm_allocate_fn allocate;
    xlm_reallocate_fn reallocate;
    xlm_release_fn release;
} xlm_alloc;

/* Copies a validated public allocator; all-NULL selects the C library. */
xlm_status xlm_alloc_init(xlm_alloc *out, const xlm_allocator *in);
void *xlm_malloc(const xlm_alloc *a, size_t size);
void *xlm_calloc(const xlm_alloc *a, size_t count, size_t size); /* overflow-checked */
void *xlm_realloc(const xlm_alloc *a, void *p, size_t size);
void xlm_free(const xlm_alloc *a, void *p);
/* count * size with overflow detection. */
bool xlm_mul_overflow(size_t count, size_t size, size_t *out);

/* Bump arena for parse trees and immutable tables. Freed as a whole. */
typedef struct xlm_arena_chunk xlm_arena_chunk;

typedef struct {
    const xlm_alloc *alloc;
    xlm_arena_chunk *head;
    size_t chunk_size;
    size_t total;
} xlm_arena;

void xlm_arena_init(xlm_arena *arena, const xlm_alloc *alloc, size_t chunk_size);
void *xlm_arena_alloc(xlm_arena *arena, size_t size, size_t align); /* NULL on OOM */
void xlm_arena_free(xlm_arena *arena);

/* ---- floating-point environment (foundation.c) --------------------------
 * Library numerics (tokenizer scores, encoder, heads) run in the C default
 * environment: round-to-nearest, no flush-to-zero or denormals-are-zero,
 * whatever the calling thread's. Canonical bits depend on it. Entry points
 * save the caller's environment and restore it before returning; pool
 * workers start in the default one; caller-executor tasks are wrapped. */
typedef struct {
    fenv_t saved;
    uint64_t control; /* MXCSR (x86) or FPCR (arm64), restored explicitly */
} xlm_fpenv;

void xlm_fpenv_enter(xlm_fpenv *e);
void xlm_fpenv_leave(const xlm_fpenv *e);
/* Puts the calling thread in that environment. fesetenv(FE_DFL_ENV) alone is
 * not enough: with MinGW-w64 on UCRT it changes nothing. Likewise leave
 * restores the control register itself: MinGW-w64's fenv_t on ARM64 does not
 * carry FPCR.FZ. */
void xlm_fpenv_default(void);

/* ---- parser bounds checks (bounds.c) ---------------------------------------
 * Pure functions, exported and proved by formal/safetensors and formal/json. */

#define XLM_ST_MAX_HEADER (4u << 20) /* real headers are ~40 KB; JSON costs ~20x in memory */
/* a * b fits in uint64_t. */
bool xlm_u64_mul_ok(uint64_t a, uint64_t b);
/* The safetensors header [8, 8 + header_length) lies in a file of file_size bytes. */
bool xlm_st_header_ok(uint64_t file_size, uint64_t header_length);
/* data_offsets [begin, end) lies in a data section of data_size bytes and holds
 * exactly elems elements of elem_size bytes. */
bool xlm_st_range_ok(uint64_t begin, uint64_t end, uint64_t data_size, uint64_t elems,
                     uint64_t elem_size);
/* The next range of a tiling starts at *cursor; on success *cursor moves past it. */
bool xlm_st_tile(uint64_t *cursor, uint64_t begin, uint64_t size);
/* The element count of a shape: the product of dims[0, rank), each step
 * guarded by xlm_u64_mul_ok. False, leaving *elems alone, if it would wrap. */
bool xlm_st_shape(uint32_t rank, const uint64_t *dims, uint64_t *elems);

/* A tensor's bytes as an offset range into the data section. */
typedef struct {
    uint64_t begin, size;
    size_t tensor; /* index of the tensor, for messages */
} xlm_st_range;

/* Walks ranges sorted by begin with xlm_st_tile from *cursor. Returns n if
 * every range starts where the previous one ended, else the index of the
 * first that does not; *cursor is where the walk stopped. */
size_t xlm_st_tiles(const xlm_st_range *ranges, size_t n, uint64_t *cursor);
/* Index of the closing quote of a JSON string body s[0, n) (escapes skipped), or n. */
size_t xlm_json_string_end(const unsigned char *s, size_t n);
/* Length (1..4) of the well-formed UTF-8 sequence at p within avail bytes, or 0. */
size_t xlm_utf8_valid(const unsigned char *p, size_t avail);
/* Writes the UTF-8 encoding of cp (<= 0x10FFFF) to o and returns its length. */
size_t xlm_utf8_put(unsigned char *o, uint32_t cp);

/* One step of decoding a JSON string body at p, with avail >= 1 bytes and
 * *p != '"': one character, one escape, or one surrogate pair of escapes.
 * Returns XLM_JSON_STR_OK with *consumed in 1..avail bytes read and
 * *produced <= *consumed (at most 4) bytes written to out, or an error. */
enum {
    XLM_JSON_STR_OK,
    XLM_JSON_STR_CONTROL,          /* control character */
    XLM_JSON_STR_TRUNCATED_ESCAPE, /* backslash at the end */
    XLM_JSON_STR_BAD_U,            /* \u without four hex digits */
    XLM_JSON_STR_LOW_SURROGATE,    /* unpaired low surrogate */
    XLM_JSON_STR_HIGH_SURROGATE,   /* high surrogate without a low one */
    XLM_JSON_STR_BAD_ESCAPE,       /* unknown escape */
    XLM_JSON_STR_BAD_UTF8          /* ill-formed UTF-8 */
};

int xlm_json_string_step(const unsigned char *p, size_t avail, unsigned char out[4],
                         size_t *consumed, size_t *produced);

/* The JSON number grammar (RFC 8259) as a transition function over states
 * XLM_JSON_NUM_START..XLM_JSON_NUM_EXP; XLM_JSON_NUM_STOP when c cannot
 * extend the number. xlm_json_number_scan runs it over at most avail bytes:
 * *len is the longest prefix it accepts, and the status says whether that
 * prefix is a number (XLM_JSON_NUM_OK) or which part is missing. */
enum {
    XLM_JSON_NUM_START,
    XLM_JSON_NUM_MINUS, /* '-' */
    XLM_JSON_NUM_ZERO,  /* integer part "0" */
    XLM_JSON_NUM_INT,   /* integer part [1-9][0-9]* */
    XLM_JSON_NUM_DOT,   /* '.' without a digit after it */
    XLM_JSON_NUM_FRAC,  /* fraction digits */
    XLM_JSON_NUM_E,     /* 'e' or 'E' */
    XLM_JSON_NUM_ESIGN, /* exponent sign */
    XLM_JSON_NUM_EXP,   /* exponent digits */
    XLM_JSON_NUM_STOP
};

enum {
    XLM_JSON_NUM_OK,
    XLM_JSON_NUM_BAD_NUMBER,   /* no integer part */
    XLM_JSON_NUM_BAD_FRACTION, /* '.' without digits */
    XLM_JSON_NUM_BAD_EXPONENT  /* exponent without digits */
};

int xlm_json_number_next(int state, unsigned char c);
int xlm_json_number_status(int state);
int xlm_json_number_scan(const unsigned char *p, size_t avail, size_t *len);

/* ---- internal thread pool (src/engine/pool.c) -------------------------------
 * POSIX threads or Win32. `workers` threads besides the caller, which also
 * works. xlm_pool_for(pool, n, fn, arg) runs fn over [0, n) in chunks and
 * returns when every index has run exactly once (formal/pool). One job at a
 * time. Workers start in the default floating-point environment. */
typedef struct xlm_pool xlm_pool;
xlm_status xlm_pool_create(const xlm_alloc *a, size_t workers, xlm_pool **out);
void xlm_pool_for(void *pool, size_t n, xlm_task_fn fn, void *arg);
void xlm_pool_destroy(xlm_pool *pool, const xlm_alloc *a); /* NULL is a no-op */

/* ---- budgets and scheduling (plan.c) -------------------------------------
 * Pure arithmetic; formal/budget and formal/pool prove its properties. */

/* Longest-first pair truncation (Hugging Face tokenizers): content lengths
 * n1, n2 cut to fit m; *k1 <= n1, *k2 <= n2. */
void xlm_pair_truncation(size_t n1, size_t n2, size_t m, size_t *k1, size_t *k2);
/* Fills zero rerank limits: 1024 or the session maximum if smaller; a query
 * budget of 256 or max_tokens - 5 if smaller. */
void xlm_rerank_defaults(size_t session_max, uint32_t *max_tokens, uint32_t *max_query_tokens);
/* The packed batch starting at `first`: sequences are taken while their rows
 * fit `budget`, and always at least one. counts[i] is read at byte offset
 * i * stride. Returns the index after the batch. */
size_t xlm_pack_batch(const size_t *counts, size_t stride, size_t n, size_t first, size_t budget);
/* Thread-pool chunks: about four per thread, at least one index. */
size_t xlm_pool_chunk(size_t n, size_t threads);
size_t xlm_pool_claim_end(size_t next, size_t total, size_t chunk);

/* ---- files (foundation.c) ------------------------------------------------ */

typedef struct {
    const uint8_t *data;
    size_t size;
    void *handle; /* platform state */
} xlm_mapping;

/* Read-only memory map of a whole regular file. */
xlm_status xlm_map_file(const char *path, xlm_mapping *out);
void xlm_unmap(xlm_mapping *mapping);
/* Reads a whole regular file of at most max_size bytes (allocated with a). */
xlm_status xlm_read_file(const xlm_alloc *a, const char *path, size_t max_size, uint8_t **out,
                         size_t *size);
/* dir + "/" + name into a fresh allocation. */
char *xlm_path_join(const xlm_alloc *a, const char *dir, const char *name);

/* ---- SHA-256 (foundation.c) ---------------------------------------------- */

void xlm_sha256(const void *data, size_t size, uint8_t digest[32]);
void xlm_hex(const uint8_t *bytes, size_t n, char *out /* 2n+1 */);

/* ---- logging (foundation.c) ---------------------------------------------- */

typedef struct {
    void *context;
    xlm_log_fn fn;
} xlm_logger;

void xlm_log(const xlm_logger *logger, xlm_log_level level, const char *fmt, ...) XLM_PRINTF(3, 4);

/* ---- JSON (json.c) --------------------------------------------------------
 * Bounded, strict RFC 8259 parser into an arena: UTF-8 validated, duplicate
 * object keys rejected, nesting depth limited, numbers parsed independently
 * of the process locale. Strings are decoded (escapes, surrogate pairs) and
 * counted; they may contain NUL. */

typedef enum {
    XLM_JSON_NULL,
    XLM_JSON_FALSE,
    XLM_JSON_TRUE,
    XLM_JSON_NUMBER,
    XLM_JSON_STRING,
    XLM_JSON_ARRAY,
    XLM_JSON_OBJECT
} xlm_json_kind;

typedef struct xlm_json xlm_json;

typedef struct {
    const char *key;
    size_t key_length;
    xlm_json *value;
} xlm_json_member;

struct xlm_json {
    xlm_json_kind kind;

    union {
        double number;

        struct {
            const char *data;
            size_t length;
        } string;

        struct {
            xlm_json **items;
            size_t count;
        } array;

        struct {
            xlm_json_member *members;
            size_t count;
        } object;
    } u;
};

#define XLM_JSON_MAX_DEPTH 64

/* On failure returns XLM_ERROR_MODEL (via xlm_fail) naming `what` and the byte offset. */
xlm_status xlm_json_parse(xlm_arena *arena, const char *text, size_t length, const char *what,
                          xlm_json **out);
/* Member lookup by key; NULL if absent or obj is not an object. */
const xlm_json *xlm_json_get(const xlm_json *obj, const char *key);
bool xlm_json_is_string(const xlm_json *v, const char *literal);
/* Exactly-representable non-negative integer, else false. */
bool xlm_json_u64(const xlm_json *v, uint64_t *out);

/* ---- Unicode grapheme segmentation (grapheme.c) ---------------------------
 * Extended grapheme clusters exactly as unicode-segmentation 1.13.3 (Unicode
 * 17.0.0), the crate HF tokenizers 0.23.3 uses. Input must be valid UTF-8.
 * Returns the byte offset of the next boundary after `pos` (pos < length). */
size_t xlm_grapheme_next(const uint8_t *text, size_t length, size_t pos);

/* ---- tokenizer (tokenizer.c) ---------------------------------------------- */

typedef struct xlm_tokenizer xlm_tokenizer;

/* Builds the tokenizer from a parsed tokenizer.json of the XLM-R/BGE-M3 family
 * (Precompiled + Replace normalizer, Metaspace, Unigram, Roberta template).
 * Anything else is rejected. Tables are allocated from `arena`. */
xlm_status xlm_tokenizer_build(xlm_arena *arena, const xlm_json *root, xlm_tokenizer **out);
uint32_t xlm_tokenizer_vocab_size(const xlm_tokenizer *t);
/* A piece's score; an id past the vocabulary gives the unknown score. */
double xlm_tokenizer_score(const xlm_tokenizer *t, uint32_t id);

typedef struct {
    xlm_token *tokens; /* allocated with alloc; owned by caller */
    size_t count;
    size_t untruncated_count;
    uint32_t truncated;
} xlm_token_list;

/* Single sequence. max_tokens (0 = unlimited) includes specials when
 * add_special; with specials it must be 0 or >= 2. Text must be valid UTF-8
 * (XLM_ERROR_INVALID_ARGUMENT otherwise). Offsets are byte spans of `text`.
 * Memory does not grow with the text's length. Without count_all, encoding
 * stops one token past max_tokens: `truncated` is exact and
 * untruncated_count is then only a lower bound. With count_all the whole
 * text is segmented and untruncated_count is exact. */
xlm_status xlm_tokenizer_encode(const xlm_tokenizer *t, const xlm_alloc *alloc, const char *text,
                                size_t length, bool add_special, uint32_t max_tokens,
                                bool count_all, xlm_token_list *out);

/* Pair <s> A </s></s> B </s>. max_tokens (0 = unlimited) includes the four
 * specials; over the limit, contents are cut with HF's longest_first rule.
 * Both texts are segmented to the end (the rule compares full lengths). */
xlm_status xlm_tokenizer_encode_pair(const xlm_tokenizer *t, const xlm_alloc *alloc, const char *a,
                                     size_t a_length, const char *b, size_t b_length,
                                     uint32_t max_tokens, xlm_token_list *out);

/* The pair step of xlm_tokenizer_encode_pair, for texts already encoded
 * without specials and with count_all: each list holds its first
 * max_tokens - 4 tokens (all, if fewer or unlimited) and its exact
 * untruncated_count. A caller pairing one text with many encodes it once.
 * a_length and b_length place the closing </s> offsets. */
xlm_status xlm_tokenizer_pair(const xlm_alloc *alloc, const xlm_token_list *a, size_t a_length,
                              const xlm_token_list *b, size_t b_length, uint32_t max_tokens,
                              xlm_token_list *out);

/* Special token ids of the XLM-R vocabulary. */
/* XLM-R large geometry, shared by both models: the single definition used by
 * the manifest check, the tokenizer, the encoder and the CUDA backend. */
enum {
    XLM_HIDDEN = 1024,
    XLM_HEADS = 16,
    XLM_HEAD_DIM = 64,
    XLM_FFN = 4096,
    XLM_LAYERS = 24,
    XLM_VOCAB = 250002,
    XLM_POSITIONS = 8194, /* embedding rows; usable tokens = 8192 (positions start at 2) */
    XLM_MAX_TOKENS = 8192
};

enum { XLM_TOKEN_BOS = 0, XLM_TOKEN_PAD = 1, XLM_TOKEN_EOS = 2, XLM_TOKEN_UNK = 3 };

/* ---- safetensors (safetensors.c) ----------------------------------------- */

/* I32 is accepted for test fixtures; model weights are bound as F32 only. */
typedef enum {
    XLM_DTYPE_F32 = 1,
    XLM_DTYPE_F16 = 2,
    XLM_DTYPE_BF16 = 3,
    XLM_DTYPE_I32 = 4
} xlm_dtype;

typedef struct {
    const char *name;
    xlm_dtype dtype;
    uint32_t rank;
    uint64_t shape[4];
    const void *data; /* inside the mapping, 4-byte aligned for F32 */
    uint64_t size;    /* bytes */
} xlm_tensor;

typedef struct {
    xlm_tensor *tensors;
    size_t count;
    const xlm_json *metadata; /* __metadata__ object or NULL */
} xlm_safetensors;

/* Parses and validates the header of a mapped file: bounded header, strict
 * JSON, known dtypes, shapes consistent with byte ranges, ranges in bounds,
 * sorted, non-overlapping and covering the data section exactly. */
xlm_status xlm_safetensors_parse(xlm_arena *arena, const xlm_mapping *file, xlm_safetensors *out);
const xlm_tensor *xlm_safetensors_find(const xlm_safetensors *st, const char *name);

#endif
