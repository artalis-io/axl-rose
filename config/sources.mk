# Canonical source membership. The root Makefile and tools/amalgamate.py
# consume these lists; do not keep a second inventory elsewhere.

XLM_CORE_SRC   = src/core/foundation.c src/core/json.c src/core/plan.c src/core/bounds.c
XLM_MODEL_SRC  = src/model/safetensors.c src/model/grapheme.c src/model/tokenizer.c src/model/model.c
XLM_ENGINE_SRC = src/engine/kernels_linear.c src/engine/encoder.c src/engine/pool.c src/engine/session.c

XLM_LIB_SRC = $(XLM_CORE_SRC) $(XLM_MODEL_SRC) $(XLM_ENGINE_SRC)

# CUDA backend (built with CUDA=1).
XLM_CUDA_SRC     = src/cuda/encoder.cu
XLM_CUDA_HEADERS = src/cuda/xlm_cuda.h

# Private headers (searched in this order).
XLM_PRIVATE_INCLUDE = -Isrc/core -Isrc/model -Isrc/engine
XLM_PRIVATE_HEADERS = src/core/internal.h src/model/grapheme_tables.h src/engine/encoder.h src/engine/kernels.h

XLM_TESTS = test_foundation test_pool test_grapheme test_tokenizer test_tokenizer_stream test_encoder test_api test_rerank
XLM_CUDA_TESTS = test_cuda
XLM_FUZZ  = fuzz_json fuzz_safetensors fuzz_tokenizer
