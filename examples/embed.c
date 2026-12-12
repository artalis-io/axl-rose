/*
 * Minimal Xlm Rose consumer: load BGE-M3, embed two texts, print their dense
 * cosine similarity and the strongest sparse lexical terms.
 *
 *   cc -O2 -std=c11 -Iinclude examples/embed.c build/libxlm.a -lm -lpthread -o example_embed
 *   ./example_embed /path/to/artefacts/bge-m3 "első szöveg" "second text"
 */
#include <stdio.h>
#include <string.h>

#include "xlm.h"

int main(int argc, char **argv) {
    if (argc != 4) {
        fprintf(stderr, "usage: %s MODEL_DIR TEXT_A TEXT_B\n", argv[0]);
        return 2;
    }
    xlm_model *model = NULL;
    xlm_session *session = NULL;
    xlm_embedding *e = NULL;
    xlm_model_options mo = XLM_MODEL_OPTIONS_INIT; /* verifies every SHA-256 in xlm-manifest.json */
    xlm_session_options so = XLM_SESSION_OPTIONS_INIT;
    so.mode = XLM_EXEC_POOL; /* internal bounded pool; XLM_EXEC_CALLER plugs in a host executor */
    so.threads = 4;
    xlm_string texts[2] = {{argv[2], strlen(argv[2])}, {argv[3], strlen(argv[3])}};

    xlm_status st = xlm_model_load(argv[1], &mo, &model);
    if (st == XLM_OK)
        st = xlm_session_create(model, &so, &session);
    if (st == XLM_OK)
        st = xlm_embed(session, texts, 2, NULL, &e);
    if (st != XLM_OK) {
        fprintf(stderr, "error: %s: %s\n", xlm_status_string(st), xlm_last_error());
        xlm_session_free(session);
        xlm_model_free(model);
        return 1;
    }
    double dot = 0;
    for (size_t i = 0; i < e[0].dense_dim; i++)
        dot += (double)e[0].dense[i] * e[1].dense[i];
    printf("dense cosine: %.4f\n", dot);
    for (int t = 0; t < 2; t++) {
        printf("text %d: %u tokens, %zu sparse terms; strongest:", t, e[t].tokens,
               e[t].sparse_count);
        const xlm_sparse_term *best = NULL;
        for (size_t i = 0; i < e[t].sparse_count; i++)
            if (!best || e[t].sparse[i].weight > best->weight)
                best = &e[t].sparse[i];
        if (best)
            printf(" \"%.*s\" (%.3f)", (int)(best->end - best->begin), texts[t].data + best->begin,
                   best->weight);
        printf("\n");
    }
    xlm_embeddings_free(session, e, 2);
    xlm_session_free(session);
    xlm_model_free(model);
    return 0;
}
