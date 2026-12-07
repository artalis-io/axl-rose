# Axl Rose: XLM-R retrieval inference (BGE-M3, bge-reranker-v2-m3) in C11.
# Scalar reference backend (milestone M1). See README.md and docs/README.md.

include mk/toolchain.mk
include config/sources.mk

AXL_VERSION := $(shell cat VERSION)
CPPFLAGS += -Iinclude $(AXL_PRIVATE_INCLUDE) -DAXL_VERSION_STRING=\"$(AXL_VERSION)\"
BUILD = build
LIB_OBJ = $(addprefix $(BUILD)/,$(notdir $(AXL_LIB_SRC:.c=.o)))
HEADERS = include/axl.h $(AXL_PRIVATE_HEADERS)

vpath %.c src/core src/model src/engine

# CUDA backend: make CUDA=1 [CUDA_ARCH=121] [CUDA_ROOT=/usr/local/cuda]. Adds
# src/cuda to libaxl.a; consumers then link -lcudart -lcublas -lstdc++.
ifeq ($(CUDA),1)
CUDA_ROOT ?= /usr/local/cuda
CUDA_ARCH ?= 121
NVCC = $(CUDA_ROOT)/bin/nvcc
CUDAFLAGS = -O3 -std=c++17 -gencode arch=compute_$(CUDA_ARCH),code=sm_$(CUDA_ARCH) -Xcompiler -Wall,-Wextra
CPPFLAGS += -DAXL_HAVE_CUDA -Isrc/cuda -I$(CUDA_ROOT)/include
LIB_OBJ += $(BUILD)/cuda_encoder.o
HEADERS += $(AXL_CUDA_HEADERS)
LDLIBS += -L$(CUDA_ROOT)/lib64 -lcublas -lcudart -lstdc++
$(BUILD)/cuda_encoder.o: src/cuda/encoder.cu $(HEADERS) | $(BUILD)
	$(NVCC) $(CPPFLAGS) $(CUDAFLAGS) -c $< -o $@
endif

all: $(BUILD)/libaxl.a $(BUILD)/axl-embed $(BUILD)/axl-rerank $(BUILD)/example_embed $(BUILD)/example_rerank

$(BUILD)/%.o: %.c $(HEADERS) | $(BUILD)
	$(CC) $(CPPFLAGS) $(WARN) $(FPFLAGS) $(CFLAGS) -c $< -o $@

$(BUILD)/libaxl.a: $(LIB_OBJ)
	$(AR) rcs $@ $^

# Command-line client and public-API example
$(BUILD)/axl-embed: cli/embed.c cli/cli_util.h $(BUILD)/libaxl.a
	$(CC) $(CPPFLAGS) $(WARN) $(CFLAGS) $< $(BUILD)/libaxl.a $(LDLIBS) -o $@

$(BUILD)/axl-rerank: cli/rerank.c cli/cli_util.h $(BUILD)/libaxl.a
	$(CC) $(CPPFLAGS) $(WARN) $(CFLAGS) $< $(BUILD)/libaxl.a $(LDLIBS) -o $@

$(BUILD)/example_%: examples/%.c $(BUILD)/libaxl.a
	$(CC) -Iinclude $(WARN) $(CFLAGS) $< $(BUILD)/libaxl.a $(LDLIBS) -o $@

# Tests
$(BUILD)/test_%: test/test_%.c $(BUILD)/libaxl.a
	$(CC) $(CPPFLAGS) $(WARN) $(FPFLAGS) $(CFLAGS) $< $(BUILD)/libaxl.a $(LDLIBS) -o $@

# Fuzz targets: standalone drivers by default; FUZZ=libfuzzer builds libFuzzer entry points.
ifeq ($(FUZZ),libfuzzer)
FUZZ_FLAGS = -DAXL_LIBFUZZER -fsanitize=fuzzer,address,undefined
endif
$(BUILD)/fuzz_%: fuzz/fuzz_%.c $(BUILD)/libaxl.a
	$(CC) $(CPPFLAGS) $(WARN) $(CFLAGS) $(FUZZ_FLAGS) $< $(BUILD)/libaxl.a $(LDLIBS) -o $@

$(BUILD):
	mkdir -p $@

# AXL_ARTEFACTS: directory with bge-m3/ and bge-reranker-v2-m3/ (tools/convert.py).
# AXL_GOLDEN: golden fixture root with bge-m3/ (tools/golden.py) and bge-reranker-v2-m3/
# (tools/golden_rerank.py). Model-backed tests skip without them.
check: $(addprefix $(BUILD)/,$(AXL_TESTS) $(AXL_FUZZ))
	$(BUILD)/test_foundation $(AXL_ARTEFACTS)
	$(BUILD)/test_grapheme test/data/GraphemeBreakTest.txt
	$(BUILD)/test_tokenizer $(AXL_ARTEFACTS)
	$(BUILD)/fuzz_json fuzz/corpus/json
	$(BUILD)/fuzz_safetensors fuzz/corpus/safetensors
	@if [ -n "$(AXL_ARTEFACTS)" ]; then $(BUILD)/fuzz_tokenizer $(AXL_ARTEFACTS)/bge-m3/tokenizer.json; fi
	@if [ -n "$(AXL_ARTEFACTS)" ] && [ -n "$(AXL_GOLDEN)" ]; then \
	    $(BUILD)/test_encoder $(AXL_ARTEFACTS)/bge-m3 $(AXL_GOLDEN)/bge-m3 && \
	    $(BUILD)/test_api $(AXL_ARTEFACTS) $(AXL_GOLDEN)/bge-m3 && \
	    $(BUILD)/test_rerank $(AXL_ARTEFACTS) $(AXL_GOLDEN)/bge-reranker-v2-m3; \
	else echo "test_encoder/test_api: skipped (set AXL_ARTEFACTS and AXL_GOLDEN)"; fi

# CUDA backend against the CPU tier (tolerance gates); needs CUDA=1 and a GPU.
check-cuda: $(BUILD)/test_cuda
	$(BUILD)/test_cuda $(AXL_ARTEFACTS) $(AXL_CUDA_DEVICE)

# Long sequences (2048 and 8192 tokens; several minutes on CPU).
check-long: $(BUILD)/test_encoder
	$(BUILD)/test_encoder $(AXL_ARTEFACTS)/bge-m3 $(AXL_GOLDEN)/bge-m3 --long

# AddressSanitizer does not run with Apple's toolchain here; use a Linux host (README).
sanitize:
	$(MAKE) BUILD=build-asan CFLAGS="-O1 -g -fsanitize=address,undefined -fno-omit-frame-pointer -fno-sanitize-recover=all" check

# ThreadSanitizer (Linux clang or GCC); the pool and caller-executor paths are
# model-backed, so set AXL_ARTEFACTS and AXL_GOLDEN for meaningful coverage.
thread-sanitize:
	$(MAKE) BUILD=build-tsan CFLAGS="-O1 -g -fsanitize=thread -fno-omit-frame-pointer" check

# libFuzzer smoke runs (Linux clang): FUZZ_SECONDS per target, seeded from fuzz/corpus.
FUZZ_SECONDS ?= 30
FUZZ_TARGETS = json safetensors
fuzz-smoke:
	$(MAKE) BUILD=build-fuzz CC=clang FUZZ=libfuzzer CFLAGS="-O1 -g -fsanitize=fuzzer-no-link,address,undefined" $(addprefix build-fuzz/fuzz_,$(FUZZ_TARGETS))
	@for t in $(FUZZ_TARGETS); do \
	    mkdir -p build-fuzz/corpus-$$t && \
	    build-fuzz/fuzz_$$t -max_total_time=$(FUZZ_SECONDS) build-fuzz/corpus-$$t fuzz/corpus/$$t || exit 1; \
	done
	@if [ -n "$(AXL_ARTEFACTS)" ]; then mkdir -p build-fuzz/corpus-tokenizer && \
	    AXL_TOKENIZER_JSON=$(AXL_ARTEFACTS)/bge-m3/tokenizer.json \
	    build-fuzz/fuzz_tokenizer -max_total_time=$(FUZZ_SECONDS) build-fuzz/corpus-tokenizer; \
	else echo "fuzz_tokenizer: skipped (set AXL_ARTEFACTS)"; fi

# clang-format 18 (CLANG_FORMAT=...) and source boundary checks (tools/lint.py).
PYTHON ?= python3
format:
	tools/format.sh

lint:
	tools/format.sh --check
	$(PYTHON) tools/lint.py

clean:
	rm -rf build build-asan build-tsan build-fuzz build-mingw

.PHONY: all check check-cuda check-long sanitize thread-sanitize fuzz-smoke format lint clean
