/* Tokenizer on arbitrary bytes: invalid UTF-8 is rejected, everything else
 * tokenizes with in-bounds spans and valid ids, with and without truncation. */
#include "fuzz_driver.h"
#include "internal.h"

static axl_alloc A;
static axl_arena AR;
static axl_tokenizer *T;

static int load(const char *path) {
    axl_alloc_init(&A, NULL);
    axl_arena_init(&AR, &A, 1 << 20);
    uint8_t *buf;
    size_t n;
    axl_json *root;
    if (axl_read_file(&A, path, 64u << 20, &buf, &n) ||
        axl_json_parse(&AR, (const char *)buf, n, path, &root) ||
        axl_tokenizer_build(&AR, root, &T)) {
        fprintf(stderr, "fuzz_tokenizer: %s\n", axl_last_error());
        return -1;
    }
    axl_free(&A, buf);
    return 0;
}

int axl_fuzz_setup(int argc, char **argv) {
    if (argc < 2) {
        fprintf(stderr, "usage: fuzz_tokenizer TOKENIZER_JSON [CORPUS_DIR...]\n");
        return -1;
    }
    if (load(argv[1]))
        return -1;
#ifndef AXL_LIBFUZZER
    if (argc == 2) { /* no corpus: built-in seeds */
        static const char *seeds[] = {"árvíztűrő tükörfúrógép", "a̋ó <s></s><mask>",
                                      "\xf0\x9f\x87\xad\xf0\x9f\x87\xba", "  x\t\ty \r\n ",
                                      "\xe0\xa4\x95\xe0\xa5\x8d\xe0\xa4\xb7"};
        for (size_t i = 0; i < sizeof seeds / sizeof seeds[0]; i++)
            fuzz_mutate_run((const uint8_t *)seeds[i], strlen(seeds[i]), 4000);
        printf("fuzz_tokenizer: built-in seeds, 4000 mutations each\n");
    }
#endif
    return 2;
}

int LLVMFuzzerTestOneInput(const uint8_t *data, size_t size) {
#ifdef AXL_LIBFUZZER
    if (!T && load(getenv("AXL_TOKENIZER_JSON") ? getenv("AXL_TOKENIZER_JSON") : "tokenizer.json"))
        abort();
#endif
    static const uint32_t limits[] = {0, 2, 3, 16};
    for (size_t k = 0; k < 4; k++) {
        axl_token_list tl = {0};
        if (axl_tokenizer_encode(T, &A, (const char *)data, size, true, limits[k], true, &tl) !=
            AXL_OK)
            continue;
        for (size_t i = 0; i < tl.count; i++)
            if (tl.tokens[i].id >= axl_tokenizer_vocab_size(T) ||
                tl.tokens[i].begin > tl.tokens[i].end || tl.tokens[i].end > size)
                abort();
        if (limits[k] && tl.count > limits[k])
            abort();
        /* Stopping one token past the budget must not change the result. */
        axl_token_list early = {0};
        if (axl_tokenizer_encode(T, &A, (const char *)data, size, true, limits[k], false, &early) !=
                AXL_OK ||
            early.count != tl.count || early.truncated != tl.truncated ||
            early.untruncated_count > tl.untruncated_count ||
            memcmp(early.tokens, tl.tokens, tl.count * sizeof *tl.tokens))
            abort();
        axl_free(&A, early.tokens);
        axl_free(&A, tl.tokens);
    }
    return 0;
}
