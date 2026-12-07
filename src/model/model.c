/*
 * Public M0 API: artefact loading (manifest, SHA-256 checks, strict tensor
 * table) and tokenization.
 * Copyright 2026 Artalis. Licensed under the Apache License, Version 2.0.
 */
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#include "encoder.h"
#include "internal.h"

#define AXL_VERSION_STRING "0.1.0-m0"
#define FORMAT "axl-rose-artefact/1"
#define LAYERS 24u
#define HIDDEN 1024u
#define HEADS 16u
#define FFN 4096u
#define VOCAB 250002u
#define POSITIONS 8194u
#define MAX_TOKENS (POSITIONS - 2u) /* RoBERTa positions start at padding_idx + 1 = 2 */
#define MAX_MANIFEST (1u << 20)
#define MAX_TOKENIZER_JSON (64u << 20)

struct axl_model {
    axl_alloc alloc;
    axl_logger log;
    axl_arena arena;
    axl_mapping weights;
    axl_safetensors tensors;
    axl_model_kind kind;
    const char *name;
    char weights_sha256[65];
    char tokenizer_sha256[65];
    axl_tokenizer *tokenizer;
    axl_encoder_weights weights_bound; /* views into `weights` */
};

const axl_encoder_weights *axl_model_weights(const axl_model *m) {
    return &m->weights_bound;
}

const axl_tokenizer *axl_model_tokenizer(const axl_model *m) {
    return m->tokenizer;
}

const axl_alloc *axl_model_alloc(const axl_model *m) {
    return &m->alloc;
}

axl_model_kind axl_model_kind_of(const axl_model *m) {
    return m->kind;
}

const char *axl_version(void) {
    return AXL_VERSION_STRING;
}

uint32_t axl_api_version(void) {
    return AXL_API_VERSION;
}

/* ---- expected tensor table -------------------------------------------------- */

typedef struct {
    char name[64];
    uint32_t rank;
    uint64_t shape[2];
} expected_tensor;

static size_t add(expected_tensor *t, size_t n, const char *name, uint64_t d0, uint64_t d1) {
    snprintf(t[n].name, sizeof t[n].name, "%s", name);
    t[n].rank = d1 ? 2 : 1;
    t[n].shape[0] = d0;
    t[n].shape[1] = d1;
    return n + 1;
}

/* Canonical names written by tools/convert.py. Returns the count. */
static size_t expected_table(axl_model_kind kind, expected_tensor *t) {
    size_t n = 0;
    n = add(t, n, "embeddings.word_embeddings.weight", VOCAB, HIDDEN);
    n = add(t, n, "embeddings.position_embeddings.weight", POSITIONS, HIDDEN);
    n = add(t, n, "embeddings.token_type_embeddings.weight", 1, HIDDEN);
    n = add(t, n, "embeddings.LayerNorm.weight", HIDDEN, 0);
    n = add(t, n, "embeddings.LayerNorm.bias", HIDDEN, 0);
    static const char *const qkv[3] = {"query", "key", "value"};
    for (unsigned i = 0; i < LAYERS; i++) {
        char b[64];
        for (int m = 0; m < 3; m++) {
            snprintf(b, sizeof b, "encoder.layer.%u.attention.self.%s.weight", i, qkv[m]);
            n = add(t, n, b, HIDDEN, HIDDEN);
            snprintf(b, sizeof b, "encoder.layer.%u.attention.self.%s.bias", i, qkv[m]);
            n = add(t, n, b, HIDDEN, 0);
        }
        snprintf(b, sizeof b, "encoder.layer.%u.attention.output.dense.weight", i);
        n = add(t, n, b, HIDDEN, HIDDEN);
        snprintf(b, sizeof b, "encoder.layer.%u.attention.output.dense.bias", i);
        n = add(t, n, b, HIDDEN, 0);
        snprintf(b, sizeof b, "encoder.layer.%u.attention.output.LayerNorm.weight", i);
        n = add(t, n, b, HIDDEN, 0);
        snprintf(b, sizeof b, "encoder.layer.%u.attention.output.LayerNorm.bias", i);
        n = add(t, n, b, HIDDEN, 0);
        snprintf(b, sizeof b, "encoder.layer.%u.intermediate.dense.weight", i);
        n = add(t, n, b, FFN, HIDDEN);
        snprintf(b, sizeof b, "encoder.layer.%u.intermediate.dense.bias", i);
        n = add(t, n, b, FFN, 0);
        snprintf(b, sizeof b, "encoder.layer.%u.output.dense.weight", i);
        n = add(t, n, b, HIDDEN, FFN);
        snprintf(b, sizeof b, "encoder.layer.%u.output.dense.bias", i);
        n = add(t, n, b, HIDDEN, 0);
        snprintf(b, sizeof b, "encoder.layer.%u.output.LayerNorm.weight", i);
        n = add(t, n, b, HIDDEN, 0);
        snprintf(b, sizeof b, "encoder.layer.%u.output.LayerNorm.bias", i);
        n = add(t, n, b, HIDDEN, 0);
    }
    if (kind == AXL_MODEL_BGE_M3) {
        n = add(t, n, "sparse_linear.weight", 1, HIDDEN);
        n = add(t, n, "sparse_linear.bias", 1, 0);
    } else {
        n = add(t, n, "classifier.dense.weight", HIDDEN, HIDDEN);
        n = add(t, n, "classifier.dense.bias", HIDDEN, 0);
        n = add(t, n, "classifier.out_proj.weight", 1, HIDDEN);
        n = add(t, n, "classifier.out_proj.bias", 1, 0);
    }
    return n;
}

#define MAX_EXPECTED (5 + 16 * LAYERS + 4)

static axl_status check_tensors(const axl_model *m) {
    expected_tensor *exp = axl_malloc(&m->alloc, MAX_EXPECTED * sizeof *exp);
    if (!exp)
        return axl_fail(AXL_ERROR_OUT_OF_MEMORY, "out of memory");
    size_t n = expected_table(m->kind, exp);
    axl_status s = AXL_OK;
    if (m->tensors.count != n) {
        s = axl_fail(AXL_ERROR_MODEL, "model.safetensors: %zu tensors, expected %zu",
                     m->tensors.count, n);
        goto done;
    }
    for (size_t i = 0; i < n; i++) {
        const axl_tensor *x = axl_safetensors_find(&m->tensors, exp[i].name);
        if (!x) {
            s = axl_fail(AXL_ERROR_MODEL, "model.safetensors: missing tensor %s", exp[i].name);
            goto done;
        }
        if (x->dtype != AXL_DTYPE_F32 || x->rank != exp[i].rank || x->shape[0] != exp[i].shape[0] ||
            (exp[i].rank == 2 && x->shape[1] != exp[i].shape[1])) {
            s = axl_fail(AXL_ERROR_MODEL, "model.safetensors: %s has unexpected dtype or shape",
                         exp[i].name);
            goto done;
        }
    }
done:
    axl_free(&m->alloc, exp);
    return s;
}

/* ---- manifest ------------------------------------------------------------- */

static bool is_hex64(const axl_json *v) {
    if (!v || v->kind != AXL_JSON_STRING || v->u.string.length != 64)
        return false;
    for (size_t i = 0; i < 64; i++) {
        char c = v->u.string.data[i];
        if (!((c >= '0' && c <= '9') || (c >= 'a' && c <= 'f')))
            return false;
    }
    return true;
}

static bool geometry_ok(const axl_json *g) {
    static const struct {
        const char *k;
        uint64_t v;
    } want[] = {{"layers", LAYERS},    {"hidden", HIDDEN}, {"heads", HEADS},
                {"intermediate", FFN}, {"vocab", VOCAB},   {"positions", POSITIONS}};

    if (!g || g->kind != AXL_JSON_OBJECT || g->u.object.count != 6)
        return false;
    for (size_t i = 0; i < sizeof want / sizeof want[0]; i++) {
        uint64_t x;
        if (!axl_json_u64(axl_json_get(g, want[i].k), &x) || x != want[i].v)
            return false;
    }
    return true;
}

static void hash_hex(const void *data, size_t n, char out[65]) {
    uint8_t d[32];
    axl_sha256(data, n, d);
    axl_hex(d, 32, out);
}

void axl_model_free(axl_model *m) {
    if (!m)
        return;
    axl_alloc a = m->alloc;
    axl_unmap(&m->weights);
    axl_arena_free(&m->arena);
    axl_free(&a, m);
}

axl_status axl_model_load(const char *dir, const axl_model_options *opt, axl_model **out) {
    if (!out)
        return axl_fail(AXL_ERROR_INVALID_ARGUMENT, "axl_model_load: out is NULL");
    *out = NULL;
    if (!dir)
        return axl_fail(AXL_ERROR_INVALID_ARGUMENT, "axl_model_load: directory is NULL");
    axl_model_options o = AXL_MODEL_OPTIONS_INIT;
    if (opt) {
        if (opt->struct_size < sizeof *opt)
            return axl_fail(AXL_ERROR_INVALID_ARGUMENT,
                            "axl_model_options.struct_size is too small");
        if (opt->api_version != AXL_API_VERSION)
            return axl_fail(AXL_ERROR_INVALID_ARGUMENT,
                            "axl_model_options.api_version %u is not supported", opt->api_version);
        if (opt->flags & ~(uint32_t)AXL_LOAD_SKIP_WEIGHT_HASH)
            return axl_fail(AXL_ERROR_INVALID_ARGUMENT, "axl_model_options.flags has unknown bits");
        o = *opt;
    }
    axl_alloc alloc;
    axl_status s = axl_alloc_init(&alloc, &o.allocator);
    if (s)
        return s;
    axl_model *m = axl_calloc(&alloc, 1, sizeof *m);
    if (!m)
        return axl_fail(AXL_ERROR_OUT_OF_MEMORY, "out of memory");
    m->alloc = alloc;
    m->log = (axl_logger){o.log_context, o.log};
    axl_arena_init(&m->arena, &m->alloc, 1u << 20);

    axl_arena tmp;
    axl_arena_init(&tmp, &m->alloc, 1u << 24);
    char *path = NULL;
    uint8_t *buf = NULL;
    size_t size = 0;

    /* Manifest. */
    path = axl_path_join(&m->alloc, dir, "axl-manifest.json");
    if (!path)
        goto oom;
    s = axl_read_file(&m->alloc, path, MAX_MANIFEST, &buf, &size);
    if (s)
        goto fail;
    axl_json *man;
    s = axl_json_parse(&tmp, (const char *)buf, size, "axl-manifest.json", &man);
    if (s)
        goto fail;
    if (!axl_json_is_string(axl_json_get(man, "format"), FORMAT)) {
        s = axl_fail(AXL_ERROR_MODEL, "axl-manifest.json: unsupported format");
        goto fail;
    }
    const axl_json *model_name = axl_json_get(man, "model");
    if (axl_json_is_string(model_name, "bge-m3"))
        m->kind = AXL_MODEL_BGE_M3, m->name = "bge-m3";
    else if (axl_json_is_string(model_name, "bge-reranker-v2-m3"))
        m->kind = AXL_MODEL_BGE_RERANKER_V2_M3, m->name = "bge-reranker-v2-m3";
    else {
        s = axl_fail(AXL_ERROR_MODEL, "axl-manifest.json: unsupported model");
        goto fail;
    }
    const axl_json *files = axl_json_get(man, "files"),
                   *want_tok = axl_json_get(files, "tokenizer.json"),
                   *want_w = axl_json_get(files, "model.safetensors");
    uint64_t ntensors;
    if (!is_hex64(want_tok) || !is_hex64(want_w) ||
        !axl_json_is_string(axl_json_get(man, "dtype"), "F32") ||
        !geometry_ok(axl_json_get(man, "geometry")) ||
        !axl_json_u64(axl_json_get(man, "tensors"), &ntensors)) {
        s = axl_fail(AXL_ERROR_MODEL,
                     "axl-manifest.json: missing or invalid files, dtype, geometry or tensors");
        goto fail;
    }
    memcpy(m->tokenizer_sha256, want_tok->u.string.data, 64);
    memcpy(m->weights_sha256, want_w->u.string.data, 64);

    /* Tokenizer: hash always verified. */
    axl_free(&m->alloc, path);
    path = axl_path_join(&m->alloc, dir, "tokenizer.json");
    if (!path)
        goto oom;
    uint8_t *tbuf = NULL;
    size_t tsize = 0;
    s = axl_read_file(&m->alloc, path, MAX_TOKENIZER_JSON, &tbuf, &tsize);
    if (s)
        goto fail;
    char hx[65];
    hash_hex(tbuf, tsize, hx);
    if (memcmp(hx, m->tokenizer_sha256, 64)) {
        axl_free(&m->alloc, tbuf);
        s = axl_fail(AXL_ERROR_MODEL, "tokenizer.json: SHA-256 %s does not match the manifest", hx);
        goto fail;
    }
    axl_json *tj;
    s = axl_json_parse(&tmp, (const char *)tbuf, tsize, "tokenizer.json", &tj);
    if (!s)
        s = axl_tokenizer_build(&m->arena, tj, &m->tokenizer);
    axl_free(&m->alloc, tbuf);
    if (s)
        goto fail;

    /* Weights: structure always, hash unless skipped. */
    axl_free(&m->alloc, path);
    path = axl_path_join(&m->alloc, dir, "model.safetensors");
    if (!path)
        goto oom;
    s = axl_map_file(path, &m->weights);
    if (s)
        goto fail;
    if (!(o.flags & AXL_LOAD_SKIP_WEIGHT_HASH)) {
        hash_hex(m->weights.data, m->weights.size, hx);
        if (memcmp(hx, m->weights_sha256, 64)) {
            s = axl_fail(AXL_ERROR_MODEL,
                         "model.safetensors: SHA-256 %s does not match the manifest", hx);
            goto fail;
        }
    }
    /* The header tree is needed only to validate and bind: parse it into the
     * temporary arena, so it does not live as long as the model. */
    s = axl_safetensors_parse(&tmp, &m->weights, &m->tensors);
    if (s)
        goto fail;
    if (!axl_json_is_string(axl_json_get(m->tensors.metadata, "format"), FORMAT) ||
        !axl_json_is_string(axl_json_get(m->tensors.metadata, "model"), m->name)) {
        s = axl_fail(AXL_ERROR_MODEL, "model.safetensors: metadata does not match the manifest");
        goto fail;
    }
    if (ntensors != m->tensors.count) {
        s = axl_fail(AXL_ERROR_MODEL,
                     "model.safetensors: tensor count does not match the manifest");
        goto fail;
    }
    s = check_tensors(m);
    if (s)
        goto fail;
    s = axl_encoder_bind(&m->tensors, m->kind, &m->weights_bound);
    if (s)
        goto fail;
    m->tensors = (axl_safetensors){0}; /* points into tmp, released below */

    axl_free(&m->alloc, path);
    axl_free(&m->alloc, buf);
    axl_arena_free(&tmp);
    axl_log(&m->log, AXL_LOG_INFO, "loaded %s from %s", m->name, dir);
    *out = m;
    return AXL_OK;
oom:
    s = axl_fail(AXL_ERROR_OUT_OF_MEMORY, "out of memory");
fail:
    axl_free(&m->alloc, path);
    axl_free(&m->alloc, buf);
    axl_arena_free(&tmp);
    axl_model_free(m);
    return s;
}

axl_status axl_model_get_info(const axl_model *m, axl_model_info *info) {
    if (!m || !info)
        return axl_fail(AXL_ERROR_INVALID_ARGUMENT, "axl_model_get_info: NULL argument");
    if (info->struct_size < sizeof *info)
        return axl_fail(AXL_ERROR_INVALID_ARGUMENT, "axl_model_info.struct_size is too small");
    size_t ss = info->struct_size;
    memset(info, 0, sizeof *info);
    info->struct_size = ss;
    info->api_version = AXL_API_VERSION;
    info->kind = m->kind;
    info->model_name = m->name;
    info->weights_sha256 = m->weights_sha256;
    info->tokenizer_sha256 = m->tokenizer_sha256;
    info->vocab_size = axl_tokenizer_vocab_size(m->tokenizer);
    info->hidden_size = HIDDEN;
    info->layers = LAYERS;
    info->heads = HEADS;
    info->intermediate_size = FFN;
    info->max_positions = MAX_TOKENS;
    return AXL_OK;
}

axl_status axl_tokenize(const axl_model *m, axl_string text, const axl_tokenize_options *opt,
                        axl_tokens **out) {
    if (!out)
        return axl_fail(AXL_ERROR_INVALID_ARGUMENT, "axl_tokenize: out is NULL");
    *out = NULL;
    if (!m)
        return axl_fail(AXL_ERROR_INVALID_ARGUMENT, "axl_tokenize: model is NULL");
    axl_tokenize_options o = AXL_TOKENIZE_OPTIONS_INIT;
    if (opt) {
        if (opt->struct_size < sizeof *opt)
            return axl_fail(AXL_ERROR_INVALID_ARGUMENT,
                            "axl_tokenize_options.struct_size is too small");
        o = *opt;
    }
    if (text.length && !text.data)
        return axl_fail(AXL_ERROR_INVALID_ARGUMENT, "axl_tokenize: text.data is NULL");
    uint32_t max = o.max_tokens ? o.max_tokens : MAX_TOKENS;
    if (max > MAX_TOKENS)
        return axl_fail(AXL_ERROR_INVALID_ARGUMENT, "axl_tokenize: max_tokens %u exceeds %u", max,
                        MAX_TOKENS);
    axl_token_list list;
    axl_status s = axl_tokenizer_encode(m->tokenizer, &m->alloc, text.data, text.length,
                                        o.add_special != 0, max, &list);
    if (s)
        return s;
    axl_tokens *t = axl_malloc(&m->alloc, sizeof *t);
    if (!t) {
        axl_free(&m->alloc, list.tokens);
        return axl_fail(AXL_ERROR_OUT_OF_MEMORY, "axl_tokenize: out of memory");
    }
    t->tokens = list.tokens;
    t->count = list.count;
    t->truncated = list.truncated;
    t->untruncated_count = list.untruncated_count;
    *out = t;
    return AXL_OK;
}

void axl_tokens_free(const axl_model *m, axl_tokens *t) {
    if (!m || !t)
        return;
    axl_free(&m->alloc, (void *)t->tokens);
    axl_free(&m->alloc, t);
}
