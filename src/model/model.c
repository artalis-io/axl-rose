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

#ifndef AXL_VERSION_STRING /* the Makefile passes the VERSION file */
#define AXL_VERSION_STRING "0.1.0-dev"
#endif
#define FORMAT "axl-rose-artefact/1"
#define MAX_MANIFEST (1u << 20)
/* The supported models' tokenizer.json is 17.1 MB; parsing costs about 20x
 * its size in memory, so the cap bounds a hostile file's (2026-12-12 audit). */
#define MAX_TOKENIZER_JSON (24u << 20)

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
    } want[] = {{"layers", AXL_LAYERS},    {"hidden", AXL_HIDDEN}, {"heads", AXL_HEADS},
                {"intermediate", AXL_FFN}, {"vocab", AXL_VOCAB},   {"positions", AXL_POSITIONS}};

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

static axl_status model_load(const char *dir, const axl_model_options *opt, axl_model **out) {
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
    /* The tensor layout has one definition: axl_encoder_bind checks the exact
     * set of names, dtypes and shapes. */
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

/* The scores in tokenizer.json are parsed with strtod, which follows the
 * rounding mode: loading runs in the default environment, as encoding does. */
axl_status axl_model_load(const char *dir, const axl_model_options *opt, axl_model **out) {
    axl_fpenv env;
    axl_fpenv_enter(&env);
    axl_status s = model_load(dir, opt, out);
    axl_fpenv_leave(&env);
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
    info->hidden_size = AXL_HIDDEN;
    info->layers = AXL_LAYERS;
    info->heads = AXL_HEADS;
    info->intermediate_size = AXL_FFN;
    info->max_positions = AXL_MAX_TOKENS;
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
    uint32_t max = o.max_tokens ? o.max_tokens : AXL_MAX_TOKENS;
    if (max > AXL_MAX_TOKENS)
        return axl_fail(AXL_ERROR_INVALID_ARGUMENT, "axl_tokenize: max_tokens %u exceeds %u", max,
                        AXL_MAX_TOKENS);
    axl_token_list list;
    axl_fpenv env; /* Viterbi compares double scores */
    axl_fpenv_enter(&env);
    axl_status s = axl_tokenizer_encode(m->tokenizer, &m->alloc, text.data, text.length,
                                        o.add_special != 0, max, true, &list);
    axl_fpenv_leave(&env);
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
