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

#ifndef XLM_VERSION_STRING /* the Makefile passes the VERSION file */
#define XLM_VERSION_STRING "0.1.0-dev"
#endif
#define FORMAT "xlm-rose-artefact/1"
#define MAX_MANIFEST (1u << 20)
/* The supported models' tokenizer.json is 17.1 MB; parsing costs about 20x
 * its size in memory, so the cap bounds a hostile file's (2026-12-12 audit). */
#define MAX_TOKENIZER_JSON (24u << 20)

struct xlm_model {
    xlm_alloc alloc;
    xlm_logger log;
    xlm_arena arena;
    xlm_mapping weights;
    xlm_safetensors tensors;
    xlm_model_kind kind;
    const char *name;
    char weights_sha256[65];
    char tokenizer_sha256[65];
    xlm_tokenizer *tokenizer;
    xlm_encoder_weights weights_bound; /* views into `weights` */
};

const xlm_encoder_weights *xlm_model_weights(const xlm_model *m) {
    return &m->weights_bound;
}

const xlm_tokenizer *xlm_model_tokenizer(const xlm_model *m) {
    return m->tokenizer;
}

const xlm_alloc *xlm_model_alloc(const xlm_model *m) {
    return &m->alloc;
}

xlm_model_kind xlm_model_kind_of(const xlm_model *m) {
    return m->kind;
}

const char *xlm_version(void) {
    return XLM_VERSION_STRING;
}

uint32_t xlm_api_version(void) {
    return XLM_API_VERSION;
}

/* ---- manifest ------------------------------------------------------------- */

static bool is_hex64(const xlm_json *v) {
    if (!v || v->kind != XLM_JSON_STRING || v->u.string.length != 64)
        return false;
    for (size_t i = 0; i < 64; i++) {
        char c = v->u.string.data[i];
        if (!((c >= '0' && c <= '9') || (c >= 'a' && c <= 'f')))
            return false;
    }
    return true;
}

static bool geometry_ok(const xlm_json *g) {
    static const struct {
        const char *k;
        uint64_t v;
    } want[] = {{"layers", XLM_LAYERS},    {"hidden", XLM_HIDDEN}, {"heads", XLM_HEADS},
                {"intermediate", XLM_FFN}, {"vocab", XLM_VOCAB},   {"positions", XLM_POSITIONS}};

    if (!g || g->kind != XLM_JSON_OBJECT || g->u.object.count != 6)
        return false;
    for (size_t i = 0; i < sizeof want / sizeof want[0]; i++) {
        uint64_t x;
        if (!xlm_json_u64(xlm_json_get(g, want[i].k), &x) || x != want[i].v)
            return false;
    }
    return true;
}

static void hash_hex(const void *data, size_t n, char out[65]) {
    uint8_t d[32];
    xlm_sha256(data, n, d);
    xlm_hex(d, 32, out);
}

void xlm_model_free(xlm_model *m) {
    if (!m)
        return;
    xlm_alloc a = m->alloc;
    xlm_unmap(&m->weights);
    xlm_arena_free(&m->arena);
    xlm_free(&a, m);
}

static xlm_status model_load(const char *dir, const xlm_model_options *opt, xlm_model **out) {
    if (!out)
        return xlm_fail(XLM_ERROR_INVALID_ARGUMENT, "xlm_model_load: out is NULL");
    *out = NULL;
    if (!dir)
        return xlm_fail(XLM_ERROR_INVALID_ARGUMENT, "xlm_model_load: directory is NULL");
    xlm_model_options o = XLM_MODEL_OPTIONS_INIT;
    if (opt) {
        if (opt->struct_size < sizeof *opt)
            return xlm_fail(XLM_ERROR_INVALID_ARGUMENT,
                            "xlm_model_options.struct_size is too small");
        if (opt->api_version != XLM_API_VERSION)
            return xlm_fail(XLM_ERROR_INVALID_ARGUMENT,
                            "xlm_model_options.api_version %u is not supported", opt->api_version);
        if (opt->flags & ~(uint32_t)XLM_LOAD_SKIP_WEIGHT_HASH)
            return xlm_fail(XLM_ERROR_INVALID_ARGUMENT, "xlm_model_options.flags has unknown bits");
        o = *opt;
    }
    xlm_alloc alloc;
    xlm_status s = xlm_alloc_init(&alloc, &o.allocator);
    if (s)
        return s;
    xlm_model *m = xlm_calloc(&alloc, 1, sizeof *m);
    if (!m)
        return xlm_fail(XLM_ERROR_OUT_OF_MEMORY, "out of memory");
    m->alloc = alloc;
    m->log = (xlm_logger){o.log_context, o.log};
    xlm_arena_init(&m->arena, &m->alloc, 1u << 20);

    xlm_arena tmp;
    xlm_arena_init(&tmp, &m->alloc, 1u << 24);
    char *path = NULL;
    uint8_t *buf = NULL;
    size_t size = 0;

    /* Manifest. */
    path = xlm_path_join(&m->alloc, dir, "xlm-manifest.json");
    if (!path)
        goto oom;
    s = xlm_read_file(&m->alloc, path, MAX_MANIFEST, &buf, &size);
    if (s)
        goto fail;
    xlm_json *man;
    s = xlm_json_parse(&tmp, (const char *)buf, size, "xlm-manifest.json", &man);
    if (s)
        goto fail;
    if (!xlm_json_is_string(xlm_json_get(man, "format"), FORMAT)) {
        s = xlm_fail(XLM_ERROR_MODEL, "xlm-manifest.json: unsupported format");
        goto fail;
    }
    const xlm_json *model_name = xlm_json_get(man, "model");
    if (xlm_json_is_string(model_name, "bge-m3"))
        m->kind = XLM_MODEL_BGE_M3, m->name = "bge-m3";
    else if (xlm_json_is_string(model_name, "bge-reranker-v2-m3"))
        m->kind = XLM_MODEL_BGE_RERANKER_V2_M3, m->name = "bge-reranker-v2-m3";
    else {
        s = xlm_fail(XLM_ERROR_MODEL, "xlm-manifest.json: unsupported model");
        goto fail;
    }
    const xlm_json *files = xlm_json_get(man, "files"),
                   *want_tok = xlm_json_get(files, "tokenizer.json"),
                   *want_w = xlm_json_get(files, "model.safetensors");
    uint64_t ntensors;
    if (!is_hex64(want_tok) || !is_hex64(want_w) ||
        !xlm_json_is_string(xlm_json_get(man, "dtype"), "F32") ||
        !geometry_ok(xlm_json_get(man, "geometry")) ||
        !xlm_json_u64(xlm_json_get(man, "tensors"), &ntensors)) {
        s = xlm_fail(XLM_ERROR_MODEL,
                     "xlm-manifest.json: missing or invalid files, dtype, geometry or tensors");
        goto fail;
    }
    memcpy(m->tokenizer_sha256, want_tok->u.string.data, 64);
    memcpy(m->weights_sha256, want_w->u.string.data, 64);

    /* Tokenizer: hash always verified. */
    xlm_free(&m->alloc, path);
    path = xlm_path_join(&m->alloc, dir, "tokenizer.json");
    if (!path)
        goto oom;
    uint8_t *tbuf = NULL;
    size_t tsize = 0;
    s = xlm_read_file(&m->alloc, path, MAX_TOKENIZER_JSON, &tbuf, &tsize);
    if (s)
        goto fail;
    char hx[65];
    hash_hex(tbuf, tsize, hx);
    if (memcmp(hx, m->tokenizer_sha256, 64)) {
        xlm_free(&m->alloc, tbuf);
        s = xlm_fail(XLM_ERROR_MODEL, "tokenizer.json: SHA-256 %s does not match the manifest", hx);
        goto fail;
    }
    xlm_json *tj;
    s = xlm_json_parse(&tmp, (const char *)tbuf, tsize, "tokenizer.json", &tj);
    if (!s)
        s = xlm_tokenizer_build(&m->arena, tj, &m->tokenizer);
    xlm_free(&m->alloc, tbuf);
    if (s)
        goto fail;

    /* Weights: structure always, hash unless skipped. */
    xlm_free(&m->alloc, path);
    path = xlm_path_join(&m->alloc, dir, "model.safetensors");
    if (!path)
        goto oom;
    s = xlm_map_file(path, &m->weights);
    if (s)
        goto fail;
    if (!(o.flags & XLM_LOAD_SKIP_WEIGHT_HASH)) {
        hash_hex(m->weights.data, m->weights.size, hx);
        if (memcmp(hx, m->weights_sha256, 64)) {
            s = xlm_fail(XLM_ERROR_MODEL,
                         "model.safetensors: SHA-256 %s does not match the manifest", hx);
            goto fail;
        }
    }
    /* The header tree is needed only to validate and bind: parse it into the
     * temporary arena, so it does not live as long as the model. */
    s = xlm_safetensors_parse(&tmp, &m->weights, &m->tensors);
    if (s)
        goto fail;
    if (!xlm_json_is_string(xlm_json_get(m->tensors.metadata, "format"), FORMAT) ||
        !xlm_json_is_string(xlm_json_get(m->tensors.metadata, "model"), m->name)) {
        s = xlm_fail(XLM_ERROR_MODEL, "model.safetensors: metadata does not match the manifest");
        goto fail;
    }
    if (ntensors != m->tensors.count) {
        s = xlm_fail(XLM_ERROR_MODEL,
                     "model.safetensors: tensor count does not match the manifest");
        goto fail;
    }
    /* The tensor layout has one definition: xlm_encoder_bind checks the exact
     * set of names, dtypes and shapes. */
    s = xlm_encoder_bind(&m->tensors, m->kind, &m->weights_bound);
    if (s)
        goto fail;
    m->tensors = (xlm_safetensors){0}; /* points into tmp, released below */

    xlm_free(&m->alloc, path);
    xlm_free(&m->alloc, buf);
    xlm_arena_free(&tmp);
    xlm_log(&m->log, XLM_LOG_INFO, "loaded %s from %s", m->name, dir);
    *out = m;
    return XLM_OK;
oom:
    s = xlm_fail(XLM_ERROR_OUT_OF_MEMORY, "out of memory");
fail:
    xlm_free(&m->alloc, path);
    xlm_free(&m->alloc, buf);
    xlm_arena_free(&tmp);
    xlm_model_free(m);
    return s;
}

/* The scores in tokenizer.json are parsed with strtod, which follows the
 * rounding mode: loading runs in the default environment, as encoding does. */
xlm_status xlm_model_load(const char *dir, const xlm_model_options *opt, xlm_model **out) {
    xlm_fpenv env;
    xlm_fpenv_enter(&env);
    xlm_status s = model_load(dir, opt, out);
    xlm_fpenv_leave(&env);
    return s;
}

xlm_status xlm_model_get_info(const xlm_model *m, xlm_model_info *info) {
    if (!m || !info)
        return xlm_fail(XLM_ERROR_INVALID_ARGUMENT, "xlm_model_get_info: NULL argument");
    if (info->struct_size < sizeof *info)
        return xlm_fail(XLM_ERROR_INVALID_ARGUMENT, "xlm_model_info.struct_size is too small");
    size_t ss = info->struct_size;
    memset(info, 0, sizeof *info);
    info->struct_size = ss;
    info->api_version = XLM_API_VERSION;
    info->kind = m->kind;
    info->model_name = m->name;
    info->weights_sha256 = m->weights_sha256;
    info->tokenizer_sha256 = m->tokenizer_sha256;
    info->vocab_size = xlm_tokenizer_vocab_size(m->tokenizer);
    info->hidden_size = XLM_HIDDEN;
    info->layers = XLM_LAYERS;
    info->heads = XLM_HEADS;
    info->intermediate_size = XLM_FFN;
    info->max_positions = XLM_MAX_TOKENS;
    return XLM_OK;
}

xlm_status xlm_tokenize(const xlm_model *m, xlm_string text, const xlm_tokenize_options *opt,
                        xlm_tokens **out) {
    if (!out)
        return xlm_fail(XLM_ERROR_INVALID_ARGUMENT, "xlm_tokenize: out is NULL");
    *out = NULL;
    if (!m)
        return xlm_fail(XLM_ERROR_INVALID_ARGUMENT, "xlm_tokenize: model is NULL");
    xlm_tokenize_options o = XLM_TOKENIZE_OPTIONS_INIT;
    if (opt) {
        if (opt->struct_size < sizeof *opt)
            return xlm_fail(XLM_ERROR_INVALID_ARGUMENT,
                            "xlm_tokenize_options.struct_size is too small");
        o = *opt;
    }
    if (text.length && !text.data)
        return xlm_fail(XLM_ERROR_INVALID_ARGUMENT, "xlm_tokenize: text.data is NULL");
    uint32_t max = o.max_tokens ? o.max_tokens : XLM_MAX_TOKENS;
    if (max > XLM_MAX_TOKENS)
        return xlm_fail(XLM_ERROR_INVALID_ARGUMENT, "xlm_tokenize: max_tokens %u exceeds %u", max,
                        XLM_MAX_TOKENS);
    xlm_token_list list;
    xlm_fpenv env; /* Viterbi compares double scores */
    xlm_fpenv_enter(&env);
    xlm_status s = xlm_tokenizer_encode(m->tokenizer, &m->alloc, text.data, text.length,
                                        o.add_special != 0, max, true, &list);
    xlm_fpenv_leave(&env);
    if (s)
        return s;
    xlm_tokens *t = xlm_malloc(&m->alloc, sizeof *t);
    if (!t) {
        xlm_free(&m->alloc, list.tokens);
        return xlm_fail(XLM_ERROR_OUT_OF_MEMORY, "xlm_tokenize: out of memory");
    }
    t->tokens = list.tokens;
    t->count = list.count;
    t->truncated = list.truncated;
    t->untruncated_count = list.untruncated_count;
    *out = t;
    return XLM_OK;
}

void xlm_tokens_free(const xlm_model *m, xlm_tokens *t) {
    if (!m || !t)
        return;
    xlm_free(&m->alloc, (void *)t->tokens);
    xlm_free(&m->alloc, t);
}
