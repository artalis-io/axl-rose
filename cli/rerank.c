/*
 * axl-rerank: score (query, passage) pairs with bge-reranker-v2-m3.
 *
 *   axl-rerank MODEL_DIR IN.jsonl OUT.jsonl [--threads N] [--max-tokens N]
 *              [--max-query-tokens N] [--longest-first] [--kernels NAME]
 *              [--skip-weight-hash]
 *
 * IN: {"id", "query", "passage"} per line; consecutive pairs with the same
 * query are scored in one axl_rerank call. [--kernels NAME] selects the tier. OUT: {"id", "score",
 * "truncated"}. Copyright 2026 Artalis. Licensed under the Apache License, Version 2.0.
 */
#define _POSIX_C_SOURCE 200809L
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <time.h>

#include "axl.h"
#include "cli_util.h"
#include "internal.h"

int main(int argc, char **argv) {
    if (argc < 4) {
        fprintf(stderr,
                "usage: axl-rerank MODEL_DIR IN.jsonl OUT.jsonl [--threads N] [--max-tokens N] "
                "[--max-query-tokens N] [--longest-first] [--kernels NAME] "
                "[--skip-weight-hash]\n");
        return 2;
    }
    unsigned threads = 8;
    const char *kernels = NULL;
    axl_rerank_options ro = AXL_RERANK_OPTIONS_INIT;
    axl_model_options mo = AXL_MODEL_OPTIONS_INIT;
    for (int i = 4; i < argc; i++) {
        if (!strcmp(argv[i], "--skip-weight-hash"))
            mo.flags |= AXL_LOAD_SKIP_WEIGHT_HASH;
        else if (!strcmp(argv[i], "--longest-first"))
            ro.truncation = AXL_TRUNCATE_LONGEST_FIRST;
        else if (i + 1 < argc && !strcmp(argv[i], "--threads"))
            threads = (unsigned)atoi(argv[++i]);
        else if (i + 1 < argc && !strcmp(argv[i], "--max-tokens"))
            ro.max_tokens = (uint32_t)atoi(argv[++i]);
        else if (i + 1 < argc && !strcmp(argv[i], "--max-query-tokens"))
            ro.max_query_tokens = (uint32_t)atoi(argv[++i]);
        else if (i + 1 < argc && !strcmp(argv[i], "--kernels"))
            kernels = argv[++i];
    }
    axl_model *m = NULL;
    axl_session *s = NULL;
    axl_session_options so = AXL_SESSION_OPTIONS_INIT;
    so.mode = threads > 1 ? AXL_EXEC_POOL : AXL_EXEC_SERIAL;
    so.threads = threads;
    so.kernels = kernels;
    if (axl_model_load(argv[1], &mo, &m) || axl_session_create(m, &so, &s)) {
        fprintf(stderr, "%s\n", axl_last_error());
        return 1;
    }
    axl_alloc A;
    axl_alloc_init(&A, NULL);
    axl_mapping in;
    FILE *out = fopen(argv[3], "wb"); /* binary: LF line ends on every platform */
    if (axl_map_file(argv[2], &in) || !out) {
        fprintf(stderr, "cannot open input or output\n");
        return 1;
    }
    const char *p = (const char *)in.data, *end = p + in.size;
    size_t count = 0;
    struct timespec t0, t1;
    timespec_get(&t0, TIME_UTC); /* C11: every platform, MSVC included */

    /* Consecutive pairs sharing a query are scored in one call (packed batches). */
    enum { GROUP = 128 };

    const axl_json *ids[GROUP];
    axl_string ps[GROUP];
    float scores[GROUP];
    uint32_t tr[GROUP];
    size_t line = 0;
    while (p < end) {
        axl_arena ar;
        axl_arena_init(&ar, &A, 1 << 20);
        size_t k = 0, first = line + 1;
        axl_string q = {NULL, 0};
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
            axl_json *r;
            const axl_json *id, *qq, *pp;
            if (axl_json_parse(&ar, rec, len, "input", &r)) {
                fprintf(stderr, "line %zu: %s\n", at, axl_last_error());
                return 1;
            }
            if (!(id = axl_json_get(r, "id")) || id->kind != AXL_JSON_STRING ||
                !(qq = axl_json_get(r, "query")) || qq->kind != AXL_JSON_STRING ||
                !(pp = axl_json_get(r, "passage")) || pp->kind != AXL_JSON_STRING) {
                fprintf(stderr, "line %zu: need string id, query and passage\n", at);
                return 1;
            }
            if (k &&
                (qq->u.string.length != q.length || memcmp(qq->u.string.data, q.data, q.length)))
                break; /* a new query: this line starts the next group */
            q = (axl_string){qq->u.string.data, qq->u.string.length};
            ids[k] = id;
            ps[k++] = (axl_string){pp->u.string.data, pp->u.string.length};
            p = next;
            line = at;
        }
        if (k && axl_rerank(s, q, ps, k, &ro, scores, tr)) {
            fprintf(stderr, "pairs from line %zu: %s\n", first, axl_last_error());
            return 1;
        }
        for (size_t i = 0; i < k; i++) {
            fputs("{\"id\":", out);
            json_escape(out, ids[i]->u.string.data, ids[i]->u.string.length);
            fprintf(out, ",\"score\":%.9g,\"truncated\":%u}\n", (double)scores[i], tr[i]);
        }
        axl_arena_free(&ar);
        count += k;
        timespec_get(&t1, TIME_UTC);
        fprintf(stderr, "%zu pairs, %.1f s\n", count,
                (double)(t1.tv_sec - t0.tv_sec) + (double)(t1.tv_nsec - t0.tv_nsec) * 1e-9);
    }
    timespec_get(&t1, TIME_UTC);
    fprintf(stderr, "done: %zu pairs in %.1f s\n", count,
            (double)(t1.tv_sec - t0.tv_sec) + (double)(t1.tv_nsec - t0.tv_nsec) * 1e-9);
    int bad = close_output(out, "output");
    axl_unmap(&in);
    axl_session_free(s);
    axl_model_free(m);
    return bad;
}
