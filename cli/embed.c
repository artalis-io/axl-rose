/*
 * axl-embed: embed a JSONL file of {"id", "text"} records with BGE-M3.
 *
 *   axl-embed MODEL_DIR IN.jsonl OUT_PREFIX [--threads N] [--max-tokens N]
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

#include "axl.h"
#include "internal.h"

static void json_escape(FILE *f, const char *s, size_t n) {
    fputc('"', f);
    for (size_t i = 0; i < n; i++) {
        unsigned char c = (unsigned char)s[i];
        if (c == '"' || c == '\\')
            fprintf(f, "\\%c", c);
        else if (c < 0x20)
            fprintf(f, "\\u%04x", c);
        else
            fputc(c, f);
    }
    fputc('"', f);
}

int main(int argc, char **argv) {
    if (argc < 4) {
        fprintf(stderr, "usage: axl-embed MODEL_DIR IN.jsonl OUT_PREFIX [--threads N] "
                        "[--max-tokens N] [--kernels NAME]\n");
        return 2;
    }
    unsigned threads = 8, max_tokens = 0;
    for (int i = 4; i + 1 < argc; i += 2) {
        if (!strcmp(argv[i], "--threads"))
            threads = (unsigned)atoi(argv[i + 1]);
        else if (!strcmp(argv[i], "--max-tokens"))
            max_tokens = (unsigned)atoi(argv[i + 1]);
    }
    axl_model_options mo = AXL_MODEL_OPTIONS_INIT;
    axl_model *m = NULL;
    if (axl_model_load(argv[1], &mo, &m)) {
        fprintf(stderr, "load: %s\n", axl_last_error());
        return 1;
    }
    axl_session_options so = AXL_SESSION_OPTIONS_INIT;
    so.mode = threads > 1 ? AXL_EXEC_POOL : AXL_EXEC_SERIAL;
    so.threads = threads;
    for (int i = 4; i + 1 < argc; i += 2)
        if (!strcmp(argv[i], "--kernels"))
            so.kernels = argv[i + 1];
    axl_session *s = NULL;
    if (axl_session_create(m, &so, &s)) {
        fprintf(stderr, "session: %s\n", axl_last_error());
        return 1;
    }
    axl_alloc A;
    axl_alloc_init(&A, NULL);
    axl_mapping in;
    if (axl_map_file(argv[2], &in)) {
        fprintf(stderr, "%s\n", axl_last_error());
        return 1;
    }
    char path[4096];
    snprintf(path, sizeof path, "%s.dense.f32", argv[3]);
    FILE *fd = fopen(path, "wb");
    snprintf(path, sizeof path, "%s.sparse.jsonl", argv[3]);
    FILE *fs = fopen(path, "w");
    if (!fd || !fs) {
        fprintf(stderr, "cannot write %s.*\n", argv[3]);
        return 1;
    }
    axl_embed_options eo = AXL_EMBED_OPTIONS_INIT;
    eo.max_tokens = max_tokens;
    const char *p = (const char *)in.data, *end = p + in.size;
    size_t count = 0, tokens = 0;
    struct timespec t0, t1;
    clock_gettime(CLOCK_MONOTONIC, &t0);

    enum { BATCH = 64 };

    axl_arena ar;
    axl_string texts[BATCH];
    const axl_json *ids[BATCH];
    while (p < end) {
        size_t k = 0;
        axl_arena_init(&ar, &A, 1 << 20);
        while (p < end && k < BATCH) {
            const char *nl = memchr(p, '\n', (size_t)(end - p));
            size_t len = nl ? (size_t)(nl - p) : (size_t)(end - p);
            if (len) {
                axl_json *r;
                if (axl_json_parse(&ar, p, len, "input", &r)) {
                    fprintf(stderr, "line %zu: %s\n", count + k + 1, axl_last_error());
                    return 1;
                }
                const axl_json *id = axl_json_get(r, "id"), *text = axl_json_get(r, "text");
                if (!id || id->kind != AXL_JSON_STRING || !text || text->kind != AXL_JSON_STRING) {
                    fprintf(stderr, "line %zu: need string id and text\n", count + k + 1);
                    return 1;
                }
                ids[k] = id;
                texts[k++] = (axl_string){text->u.string.data, text->u.string.length};
            }
            p += len + 1;
        }
        axl_embedding *e = NULL;
        if (k && axl_embed(s, texts, k, &eo, &e)) {
            fprintf(stderr, "batch at line %zu: %s\n", count + 1, axl_last_error());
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
            axl_embeddings_free(s, e, k);
        axl_arena_free(&ar);
        count += k;
        clock_gettime(CLOCK_MONOTONIC, &t1);
        double sec = (double)(t1.tv_sec - t0.tv_sec) + (double)(t1.tv_nsec - t0.tv_nsec) * 1e-9;
        fprintf(stderr, "%zu texts, %zu tokens, %.0f tokens/s\n", count, tokens,
                (double)tokens / sec);
    }
    clock_gettime(CLOCK_MONOTONIC, &t1);
    double sec = (double)(t1.tv_sec - t0.tv_sec) + (double)(t1.tv_nsec - t0.tv_nsec) * 1e-9;
    fprintf(stderr, "done: %zu texts, %zu tokens in %.1f s (%.0f tokens/s)\n", count, tokens, sec,
            (double)tokens / sec);
    fclose(fd);
    fclose(fs);
    axl_unmap(&in);
    axl_session_free(s);
    axl_model_free(m);
    return 0;
}
