# Canonical source membership. The root Makefile (and a future amalgamation)
# consume these lists; do not keep a second inventory elsewhere.

AXL_CORE_SRC   = src/core/foundation.c src/core/json.c src/core/plan.c src/core/bounds.c
AXL_MODEL_SRC  = src/model/safetensors.c src/model/grapheme.c src/model/tokenizer.c src/model/model.c
AXL_ENGINE_SRC = src/engine/kernels_linear.c src/engine/encoder.c src/engine/pool.c src/engine/session.c

AXL_LIB_SRC = $(AXL_CORE_SRC) $(AXL_MODEL_SRC) $(AXL_ENGINE_SRC)

# CUDA backend (built with CUDA=1).
AXL_CUDA_SRC     = src/cuda/encoder.cu
AXL_CUDA_HEADERS = src/cuda/axl_cuda.h

# Private headers (searched in this order).
AXL_PRIVATE_INCLUDE = -Isrc/core -Isrc/model -Isrc/engine
AXL_PRIVATE_HEADERS = src/core/internal.h src/model/grapheme_tables.h src/engine/encoder.h src/engine/kernels.h

AXL_TESTS = test_foundation test_pool test_grapheme test_tokenizer test_tokenizer_stream test_encoder test_api test_rerank
AXL_CUDA_TESTS = test_cuda
AXL_FUZZ  = fuzz_json fuzz_safetensors fuzz_tokenizer
