/*
 * Minimal reranking: score passages against a query with bge-reranker-v2-m3
 * and print them best first.
 *
 *   ./example_rerank /path/to/artefacts/bge-reranker-v2-m3 "query" "passage 1" "passage 2" ...
 */
#include <math.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#include "axl.h"

int main(int argc, char **argv) {
    if (argc < 4) {
        fprintf(stderr, "usage: %s MODEL_DIR QUERY PASSAGE...\n", argv[0]);
        return 2;
    }
    size_t n = (size_t)argc - 3;
    axl_string query = {argv[2], strlen(argv[2])};
    axl_string *passages = calloc(n, sizeof *passages);
    float *scores = calloc(n, sizeof *scores);
    uint32_t *truncated = calloc(n, sizeof *truncated);
    size_t *order = calloc(n, sizeof *order);
    for (size_t i = 0; i < n; i++)
        passages[i] = (axl_string){argv[3 + i], strlen(argv[3 + i])}, order[i] = i;

    axl_model *model = NULL;
    axl_session *session = NULL;
    axl_model_options mo = AXL_MODEL_OPTIONS_INIT;
    axl_session_options so = AXL_SESSION_OPTIONS_INIT;
    so.mode = AXL_EXEC_POOL;
    so.threads = 4;
    axl_rerank_options ro =
        AXL_RERANK_OPTIONS_INIT; /* passage policy: query kept, passage truncated */
    axl_status st = axl_model_load(argv[1], &mo, &model);
    if (st == AXL_OK)
        st = axl_session_create(model, &so, &session);
    if (st == AXL_OK)
        st = axl_rerank(session, query, passages, n, &ro, scores, truncated);
    if (st != AXL_OK) {
        fprintf(stderr, "error: %s: %s\n", axl_status_string(st), axl_last_error());
        return 1;
    }
    for (size_t i = 1; i < n; i++) /* insertion sort, best first */
        for (size_t j = i; j > 0 && scores[order[j]] > scores[order[j - 1]]; j--) {
            size_t t = order[j];
            order[j] = order[j - 1];
            order[j - 1] = t;
        }
    for (size_t k = 0; k < n; k++) {
        size_t i = order[k];
        printf("%+8.3f  p=%.3f%s  %s\n", scores[i], 1.0 / (1.0 + exp(-scores[i])),
               truncated[i] ? " (truncated)" : "", argv[3 + i]);
    }
    axl_session_free(session);
    axl_model_free(model);
    free(passages), free(scores), free(truncated), free(order);
    return 0;
}
