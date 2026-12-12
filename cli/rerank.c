/*
 * xlm-rerank: score (query, passage) pairs with bge-reranker-v2-m3.
 *
 *   xlm-rerank MODEL_DIR IN.jsonl OUT.jsonl [--threads N] [--max-tokens N]
 *              [--max-query-tokens N] [--longest-first] [--kernels NAME]
 *              [--skip-weight-hash]
 *
 * IN: {"id", "query", "passage"} per line; consecutive pairs with the same
 * query are scored in one xlm_rerank call. [--kernels NAME] selects the tier. OUT: {"id", "score",
 * "truncated"}. Copyright 2026 Artalis. Licensed under the Apache License, Version 2.0.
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
        fprintf(stderr,
                "usage: xlm-rerank MODEL_DIR IN.jsonl OUT.jsonl [--threads N] [--max-tokens N] "
                "[--max-query-tokens N] [--longest-first] [--kernels NAME] "
                "[--skip-weight-hash]\n");
        return 2;
    }
    unsigned threads = 8;
    const char *kernels = NULL;
    xlm_rerank_options ro = XLM_RERANK_OPTIONS_INIT;
    xlm_model_options mo = XLM_MODEL_OPTIONS_INIT;
    for (int i = 4; i < argc; i++) {
        if (!strcmp(argv[i], "--skip-weight-hash"))
            mo.flags |= XLM_LOAD_SKIP_WEIGHT_HASH;
        else if (!strcmp(argv[i], "--longest-first"))
            ro.truncation = XLM_TRUNCATE_LONGEST_FIRST;
        else if (i + 1 < argc && !strcmp(argv[i], "--threads"))
            threads = (unsigned)atoi(argv[++i]);
        else if (i + 1 < argc && !strcmp(argv[i], "--max-tokens"))
            ro.max_tokens = (uint32_t)atoi(argv[++i]);
        else if (i + 1 < argc && !strcmp(argv[i], "--max-query-tokens"))
            ro.max_query_tokens = (uint32_t)atoi(argv[++i]);
        else if (i + 1 < argc && !strcmp(argv[i], "--kernels"))
            kernels = argv[++i];
    }
    xlm_model *m = NULL;
    xlm_session *s = NULL;
    xlm_session_options so = XLM_SESSION_OPTIONS_INIT;
    so.mode = threads > 1 ? XLM_EXEC_POOL : XLM_EXEC_SERIAL;
    so.threads = threads;
    so.kernels = kernels;
    if (xlm_model_load(argv[1], &mo, &m) || xlm_session_create(m, &so, &s)) {
        fprintf(stderr, "%s\n", xlm_last_error());
        return 1;
    }
    xlm_alloc A;
    xlm_alloc_init(&A, NULL);
    xlm_mapping in;
    FILE *out = fopen(argv[3], "wb"); /* binary: LF line ends on every platform */
    if (xlm_map_file(argv[2], &in) || !out) {
        fprintf(stderr, "cannot open input or output\n");
        return 1;
    }
    const char *p = (const char *)in.data, *end = p + in.size;
    size_t count = 0;
    struct timespec t0, t1;
    timespec_get(&t0, TIME_UTC); /* C11: every platform, MSVC included */

    /* Consecutive pairs sharing a query are scored in one call (packed batches). */
    enum { GROUP = 128 };

    const xlm_json *ids[GROUP];
    xlm_string ps[GROUP];
    float scores[GROUP];
    uint32_t tr[GROUP];
    size_t line = 0;
    while (p < end) {
        xlm_arena ar;
        xlm_arena_init(&ar, &A, 1 << 20);
        size_t k = 0, first = line + 1;
        xlm_string q = {NULL, 0};
        while (k < GROUP) {
            const char *rec, *next = p;
            size_t len, at = line;
            int got = next_line(&next, end, CLI_MAX_LINE(2), &at, &rec, &len);
            if (!got)
                break;
            if (got < 0) {
                fprintf(stderr, "line %zu: longer than %zu bytes\n", at, CLI_MAX_LINE(2));
                return 1;
            }
            xlm_json *r;
            const xlm_json *id, *qq, *pp;
            if (xlm_json_parse(&ar, rec, len, "input", &r)) {
                fprintf(stderr, "line %zu: %s\n", at, xlm_last_error());
                return 1;
            }
            if (!(id = xlm_json_get(r, "id")) || id->kind != XLM_JSON_STRING ||
                !(qq = xlm_json_get(r, "query")) || qq->kind != XLM_JSON_STRING ||
                !(pp = xlm_json_get(r, "passage")) || pp->kind != XLM_JSON_STRING) {
                fprintf(stderr, "line %zu: need string id, query and passage\n", at);
                return 1;
            }
            if (k &&
                (qq->u.string.length != q.length || memcmp(qq->u.string.data, q.data, q.length)))
                break; /* a new query: this line starts the next group */
            q = (xlm_string){qq->u.string.data, qq->u.string.length};
            ids[k] = id;
            ps[k++] = (xlm_string){pp->u.string.data, pp->u.string.length};
            p = next;
            line = at;
        }
        if (k && xlm_rerank(s, q, ps, k, &ro, scores, tr)) {
            fprintf(stderr, "pairs from line %zu: %s\n", first, xlm_last_error());
            return 1;
        }
        for (size_t i = 0; i < k; i++) {
            fputs("{\"id\":", out);
            json_escape(out, ids[i]->u.string.data, ids[i]->u.string.length);
            fprintf(out, ",\"score\":%.9g,\"truncated\":%u}\n", (double)scores[i], tr[i]);
        }
        xlm_arena_free(&ar);
        count += k;
        timespec_get(&t1, TIME_UTC);
        fprintf(stderr, "%zu pairs, %.1f s\n", count,
                (double)(t1.tv_sec - t0.tv_sec) + (double)(t1.tv_nsec - t0.tv_nsec) * 1e-9);
    }
    timespec_get(&t1, TIME_UTC);
    fprintf(stderr, "done: %zu pairs in %.1f s\n", count,
            (double)(t1.tv_sec - t0.tv_sec) + (double)(t1.tv_nsec - t0.tv_nsec) * 1e-9);
    int bad = close_output(out, "output");
    xlm_unmap(&in);
    xlm_session_free(s);
    xlm_model_free(m);
    return bad;
}
