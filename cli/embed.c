/*
 * xlm-embed: embed a JSONL file of {"id", "text"} records with BGE-M3.
 *
 *   xlm-embed MODEL_DIR IN.jsonl OUT_PREFIX [--threads N] [--max-tokens N]
 *             [--kernels NAME] [--skip-weight-hash]
 *
 * Texts are embedded in batches of 64 (packed into one forward pass up to the
 * session's 8192-token budget). Writes OUT_PREFIX.dense.f32 (n x 1024 little-endian float32, input
 * order) and OUT_PREFIX.sparse.jsonl ({"id", "tokens", "truncated", "sparse": {id: w}}). Text is
 * embedded as given; callers apply their own canonicalisation (Hull strips trailing whitespace).
 * Copyright 2026 Artalis. Licensed under the Apache License, Version 2.0.
 */
#define _POSIX_C_SOURCE 200809L
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <time.h>

#include "xlm.h"
#include "cli_util.h"
#include "internal.h"

int main(int argc, char **argv) {
    if (argc < 4) {
        fprintf(stderr, "usage: xlm-embed MODEL_DIR IN.jsonl OUT_PREFIX [--threads N] "
                        "[--max-tokens N] [--kernels NAME] [--skip-weight-hash]\n");
        return 2;
    }
    unsigned threads = 8, max_tokens = 0;
    const char *kernels = NULL;
    xlm_model_options mo = XLM_MODEL_OPTIONS_INIT;
    for (int i = 4; i < argc; i++) {
        if (!strcmp(argv[i], "--skip-weight-hash"))
            mo.flags |= XLM_LOAD_SKIP_WEIGHT_HASH;
        else if (i + 1 < argc && !strcmp(argv[i], "--threads"))
            threads = (unsigned)atoi(argv[++i]);
        else if (i + 1 < argc && !strcmp(argv[i], "--max-tokens"))
            max_tokens = (unsigned)atoi(argv[++i]);
        else if (i + 1 < argc && !strcmp(argv[i], "--kernels"))
            kernels = argv[++i];
    }
    xlm_model *m = NULL;
    if (xlm_model_load(argv[1], &mo, &m)) {
        fprintf(stderr, "load: %s\n", xlm_last_error());
        return 1;
    }
    xlm_session_options so = XLM_SESSION_OPTIONS_INIT;
    so.mode = threads > 1 ? XLM_EXEC_POOL : XLM_EXEC_SERIAL;
    so.threads = threads;
    so.kernels = kernels;
    xlm_session *s = NULL;
    if (xlm_session_create(m, &so, &s)) {
        fprintf(stderr, "session: %s\n", xlm_last_error());
        return 1;
    }
    xlm_alloc A;
    xlm_alloc_init(&A, NULL);
    xlm_mapping in;
    if (xlm_map_file(argv[2], &in)) {
        fprintf(stderr, "%s\n", xlm_last_error());
        return 1;
    }
    char path[4096];
    snprintf(path, sizeof path, "%s.dense.f32", argv[3]);
    FILE *fd = fopen(path, "wb");
    snprintf(path, sizeof path, "%s.sparse.jsonl", argv[3]);
    FILE *fs = fopen(path, "wb"); /* binary: LF line ends on every platform */
    if (!fd || !fs) {
        fprintf(stderr, "cannot write %s.*\n", argv[3]);
        return 1;
    }
    xlm_embed_options eo = XLM_EMBED_OPTIONS_INIT;
    eo.max_tokens = max_tokens;
    const char *p = (const char *)in.data, *end = p + in.size;
    size_t count = 0, tokens = 0;
    struct timespec t0, t1;
    timespec_get(&t0, TIME_UTC); /* C11: every platform, MSVC included */

    enum { BATCH = 64 };

    xlm_arena ar;
    xlm_string texts[BATCH];
    const xlm_json *ids[BATCH];
    size_t line = 0;
    while (p < end) {
        size_t k = 0, first = line + 1;
        xlm_arena_init(&ar, &A, 1 << 20);
        const char *rec;
        size_t len;
        int got;
        while (k < BATCH && (got = next_line(&p, end, CLI_MAX_LINE(1), &line, &rec, &len))) {
            if (got < 0) {
                fprintf(stderr, "line %zu: longer than %zu bytes\n", line, CLI_MAX_LINE(1));
                return 1;
            }
            xlm_json *r;
            if (xlm_json_parse(&ar, rec, len, "input", &r)) {
                fprintf(stderr, "line %zu: %s\n", line, xlm_last_error());
                return 1;
            }
            const xlm_json *id = xlm_json_get(r, "id"), *text = xlm_json_get(r, "text");
            if (!id || id->kind != XLM_JSON_STRING || !text || text->kind != XLM_JSON_STRING) {
                fprintf(stderr, "line %zu: need string id and text\n", line);
                return 1;
            }
            ids[k] = id;
            texts[k++] = (xlm_string){text->u.string.data, text->u.string.length};
        }
        xlm_embedding *e = NULL;
        if (k && xlm_embed(s, texts, k, &eo, &e)) {
            fprintf(stderr, "batch from line %zu: %s\n", first, xlm_last_error());
            return 1;
        }
        for (size_t i = 0; i < k; i++) {
            fwrite(e[i].dense, sizeof(float), 1024, fd);
            fputs("{\"id\":", fs);
            json_escape(fs, ids[i]->u.string.data, ids[i]->u.string.length);
            fprintf(fs, ",\"tokens\":%u,\"truncated\":%u,\"sparse\":{", e[i].tokens,
                    e[i].truncated);
            for (size_t j = 0; j < e[i].sparse_count; j++)
                fprintf(fs, "%s\"%u\":%.9g", j ? "," : "", e[i].sparse[j].token_id,
                        (double)e[i].sparse[j].weight);
            fputs("}}\n", fs);
            tokens += e[i].tokens;
        }
        if (k)
            xlm_embeddings_free(s, e, k);
        xlm_arena_free(&ar);
        count += k;
        timespec_get(&t1, TIME_UTC);
        double sec = (double)(t1.tv_sec - t0.tv_sec) + (double)(t1.tv_nsec - t0.tv_nsec) * 1e-9;
        fprintf(stderr, "%zu texts, %zu tokens, %.0f tokens/s\n", count, tokens,
                (double)tokens / sec);
    }
    timespec_get(&t1, TIME_UTC);
    double sec = (double)(t1.tv_sec - t0.tv_sec) + (double)(t1.tv_nsec - t0.tv_nsec) * 1e-9;
    fprintf(stderr, "done: %zu texts, %zu tokens in %.1f s (%.0f tokens/s)\n", count, tokens, sec,
            (double)tokens / sec);
    int bad = close_output(fd, "dense output");
    bad |= close_output(fs, "sparse output");
    xlm_unmap(&in);
    xlm_session_free(s);
    xlm_model_free(m);
    return bad;
}
