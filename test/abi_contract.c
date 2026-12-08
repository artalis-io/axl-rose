/* Axl Rose: ABI contract probe (make abi-check).
 *
 * Prints the layout of every public struct and the value of every public
 * constant as JSON. tools/check_abi.py compares it with test/fixtures/abi-1.json:
 * any difference is an ABI change and needs a new fixture and API version.
 * The fixture is for 64-bit targets (LP64 and LLP64 agree on these types). */
#include <axl.h>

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
    SIZE(axl_status);
    SIZE(axl_log_level);
    SIZE(axl_model_kind);
    SIZE(axl_exec_mode);
    SIZE(axl_truncation);

    SIZE(axl_allocator);
    OFF(axl_allocator, struct_size);
    OFF(axl_allocator, context);
    OFF(axl_allocator, allocate);
    OFF(axl_allocator, reallocate);
    OFF(axl_allocator, release);

    SIZE(axl_model_options);
    OFF(axl_model_options, struct_size);
    OFF(axl_model_options, api_version);
    OFF(axl_model_options, flags);
    OFF(axl_model_options, allocator);
    OFF(axl_model_options, log_context);
    OFF(axl_model_options, log);

    SIZE(axl_string);
    OFF(axl_string, data);
    OFF(axl_string, length);

    SIZE(axl_model_info);
    OFF(axl_model_info, struct_size);
    OFF(axl_model_info, api_version);
    OFF(axl_model_info, kind);
    OFF(axl_model_info, model_name);
    OFF(axl_model_info, weights_sha256);
    OFF(axl_model_info, tokenizer_sha256);
    OFF(axl_model_info, vocab_size);
    OFF(axl_model_info, hidden_size);
    OFF(axl_model_info, layers);
    OFF(axl_model_info, heads);
    OFF(axl_model_info, intermediate_size);
    OFF(axl_model_info, max_positions);

    SIZE(axl_tokenize_options);
    OFF(axl_tokenize_options, struct_size);
    OFF(axl_tokenize_options, add_special);
    OFF(axl_tokenize_options, max_tokens);

    SIZE(axl_token);
    OFF(axl_token, id);
    OFF(axl_token, begin);
    OFF(axl_token, end);

    SIZE(axl_tokens);
    OFF(axl_tokens, tokens);
    OFF(axl_tokens, count);
    OFF(axl_tokens, truncated);
    OFF(axl_tokens, untruncated_count);

    SIZE(axl_session_options);
    OFF(axl_session_options, struct_size);
    OFF(axl_session_options, api_version);
    OFF(axl_session_options, mode);
    OFF(axl_session_options, threads);
    OFF(axl_session_options, max_tokens);
    OFF(axl_session_options, executor_context);
    OFF(axl_session_options, parallel_for);
    OFF(axl_session_options, kernels);

    SIZE(axl_embed_options);
    OFF(axl_embed_options, struct_size);
    OFF(axl_embed_options, outputs);
    OFF(axl_embed_options, max_tokens);

    SIZE(axl_sparse_term);
    OFF(axl_sparse_term, token_id);
    OFF(axl_sparse_term, weight);
    OFF(axl_sparse_term, begin);
    OFF(axl_sparse_term, end);

    SIZE(axl_embedding);
    OFF(axl_embedding, dense);
    OFF(axl_embedding, dense_dim);
    OFF(axl_embedding, sparse);
    OFF(axl_embedding, sparse_count);
    OFF(axl_embedding, tokens);
    OFF(axl_embedding, truncated);

    SIZE(axl_rerank_options);
    OFF(axl_rerank_options, struct_size);
    OFF(axl_rerank_options, max_tokens);
    OFF(axl_rerank_options, max_query_tokens);
    OFF(axl_rerank_options, truncation);

    VALUE(AXL_API_VERSION);
    VALUE(AXL_MAX_TEXT_BYTES);
    VALUE(AXL_OK);
    VALUE(AXL_ERROR_INVALID_ARGUMENT);
    VALUE(AXL_ERROR_IO);
    VALUE(AXL_ERROR_MODEL);
    VALUE(AXL_ERROR_REQUEST);
    VALUE(AXL_ERROR_OUT_OF_MEMORY);
    VALUE(AXL_ERROR_INTERNAL);
    VALUE(AXL_LOG_ERROR);
    VALUE(AXL_LOG_WARNING);
    VALUE(AXL_LOG_INFO);
    VALUE(AXL_LOAD_SKIP_WEIGHT_HASH);
    VALUE(AXL_MODEL_BGE_M3);
    VALUE(AXL_MODEL_BGE_RERANKER_V2_M3);
    VALUE(AXL_EXEC_SERIAL);
    VALUE(AXL_EXEC_POOL);
    VALUE(AXL_EXEC_CALLER);
    VALUE(AXL_EMBED_DENSE);
    VALUE(AXL_EMBED_SPARSE);
    VALUE(AXL_TRUNCATE_PASSAGE);
    VALUE(AXL_TRUNCATE_LONGEST_FIRST);
    printf("\n}\n");
    return 0;
}
