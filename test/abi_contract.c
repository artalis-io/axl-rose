/* Xlm Rose: ABI contract probe (make abi-check).
 *
 * Prints the layout of every public struct and the value of every public
 * constant as JSON. tools/check_abi.py compares it with test/fixtures/abi-1.json:
 * any difference is an ABI change and needs a new fixture and API version.
 * The fixture is for 64-bit targets (LP64 and LLP64 agree on these types). */
#include <xlm.h>

#include <stddef.h>
#include <stdio.h>

static int first = 1;

static void put(const char *key, unsigned long long value) {
    printf("%s\n  \"%s\": %llu", first ? "{" : ",", key, value);
    first = 0;
}

#define SIZE(t) put("sizeof " #t, sizeof(t))
#define OFF(t, m) put("offsetof " #t "." #m, offsetof(t, m))
#define VALUE(c) put(#c, (unsigned long long)(c))

int main(void) {
    size_t pointer = sizeof(void *),
           size = sizeof(size_t); /* not a constant condition (MSVC C4127) */
    if (pointer != 8 || size != 8) {
        fprintf(stderr, "abi_contract: the fixture covers 64-bit targets only\n");
        return 2;
    }
    SIZE(xlm_status);
    SIZE(xlm_log_level);
    SIZE(xlm_model_kind);
    SIZE(xlm_exec_mode);
    SIZE(xlm_truncation);

    SIZE(xlm_allocator);
    OFF(xlm_allocator, struct_size);
    OFF(xlm_allocator, context);
    OFF(xlm_allocator, allocate);
    OFF(xlm_allocator, reallocate);
    OFF(xlm_allocator, release);

    SIZE(xlm_model_options);
    OFF(xlm_model_options, struct_size);
    OFF(xlm_model_options, api_version);
    OFF(xlm_model_options, flags);
    OFF(xlm_model_options, allocator);
    OFF(xlm_model_options, log_context);
    OFF(xlm_model_options, log);

    SIZE(xlm_string);
    OFF(xlm_string, data);
    OFF(xlm_string, length);

    SIZE(xlm_model_info);
    OFF(xlm_model_info, struct_size);
    OFF(xlm_model_info, api_version);
    OFF(xlm_model_info, kind);
    OFF(xlm_model_info, model_name);
    OFF(xlm_model_info, weights_sha256);
    OFF(xlm_model_info, tokenizer_sha256);
    OFF(xlm_model_info, vocab_size);
    OFF(xlm_model_info, hidden_size);
    OFF(xlm_model_info, layers);
    OFF(xlm_model_info, heads);
    OFF(xlm_model_info, intermediate_size);
    OFF(xlm_model_info, max_positions);

    SIZE(xlm_tokenize_options);
    OFF(xlm_tokenize_options, struct_size);
    OFF(xlm_tokenize_options, add_special);
    OFF(xlm_tokenize_options, max_tokens);

    SIZE(xlm_token);
    OFF(xlm_token, id);
    OFF(xlm_token, begin);
    OFF(xlm_token, end);

    SIZE(xlm_tokens);
    OFF(xlm_tokens, tokens);
    OFF(xlm_tokens, count);
    OFF(xlm_tokens, truncated);
    OFF(xlm_tokens, untruncated_count);

    SIZE(xlm_session_options);
    OFF(xlm_session_options, struct_size);
    OFF(xlm_session_options, api_version);
    OFF(xlm_session_options, mode);
    OFF(xlm_session_options, threads);
    OFF(xlm_session_options, max_tokens);
    OFF(xlm_session_options, executor_context);
    OFF(xlm_session_options, parallel_for);
    OFF(xlm_session_options, kernels);

    SIZE(xlm_embed_options);
    OFF(xlm_embed_options, struct_size);
    OFF(xlm_embed_options, outputs);
    OFF(xlm_embed_options, max_tokens);

    SIZE(xlm_sparse_term);
    OFF(xlm_sparse_term, token_id);
    OFF(xlm_sparse_term, weight);
    OFF(xlm_sparse_term, begin);
    OFF(xlm_sparse_term, end);

    SIZE(xlm_embedding);
    OFF(xlm_embedding, dense);
    OFF(xlm_embedding, dense_dim);
    OFF(xlm_embedding, sparse);
    OFF(xlm_embedding, sparse_count);
    OFF(xlm_embedding, tokens);
    OFF(xlm_embedding, truncated);

    SIZE(xlm_rerank_options);
    OFF(xlm_rerank_options, struct_size);
    OFF(xlm_rerank_options, max_tokens);
    OFF(xlm_rerank_options, max_query_tokens);
    OFF(xlm_rerank_options, truncation);

    VALUE(XLM_API_VERSION);
    VALUE(XLM_MAX_TEXT_BYTES);
    VALUE(XLM_OK);
    VALUE(XLM_ERROR_INVALID_ARGUMENT);
    VALUE(XLM_ERROR_IO);
    VALUE(XLM_ERROR_MODEL);
    VALUE(XLM_ERROR_REQUEST);
    VALUE(XLM_ERROR_OUT_OF_MEMORY);
    VALUE(XLM_ERROR_INTERNAL);
    VALUE(XLM_LOG_ERROR);
    VALUE(XLM_LOG_WARNING);
    VALUE(XLM_LOG_INFO);
    VALUE(XLM_LOAD_SKIP_WEIGHT_HASH);
    VALUE(XLM_MODEL_BGE_M3);
    VALUE(XLM_MODEL_BGE_RERANKER_V2_M3);
    VALUE(XLM_EXEC_SERIAL);
    VALUE(XLM_EXEC_POOL);
    VALUE(XLM_EXEC_CALLER);
    VALUE(XLM_EMBED_DENSE);
    VALUE(XLM_EMBED_SPARSE);
    VALUE(XLM_TRUNCATE_PASSAGE);
    VALUE(XLM_TRUNCATE_LONGEST_FIRST);
    printf("\n}\n");
    return 0;
}
