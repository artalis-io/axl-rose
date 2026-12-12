# Xlm Rose: XLM-R retrieval inference (BGE-M3, bge-reranker-v2-m3) in C11.
# See README.md, docs/README.md and docs/release.md.
.DELETE_ON_ERROR:

include mk/toolchain.mk
include config/sources.mk

XLM_VERSION := $(shell cat VERSION)
CPPFLAGS += -Iinclude $(XLM_PRIVATE_INCLUDE) -DXLM_VERSION_STRING=\"$(XLM_VERSION)\" $(HARDEN_CPPFLAGS)
BUILD = build
LIB_OBJ = $(addprefix $(BUILD)/,$(notdir $(XLM_LIB_SRC:.c=.o)))
# The static library: libxlm.a, or xlm.lib with MSVC and clang-cl.
STATIC = $(BUILD)/$(if $(XLM_MSVC),xlm.lib,libxlm.a)
HEADERS = include/xlm.h $(XLM_PRIVATE_HEADERS)

vpath %.c src/core src/model src/engine

# Single-file build (docs/release.md): make amalgamate writes
# $(BUILD)/amalgamation/xlm.c and xlm.h. AMALGAMATION=1 builds the library from
# that one file instead, the way a project that vendors it would: no private
# include paths, no floating-point flags (the file sets its own policy) and,
# with GCC-style compilers, GNU C, where GCC contracts by default.
AMALGAMATION_DIR = $(BUILD)/amalgamation
$(AMALGAMATION_DIR)/xlm.c: tools/amalgamate.py config/sources.mk VERSION include/xlm.h LICENSE NOTICE THIRD_PARTY.md $(XLM_LIB_SRC) $(XLM_PRIVATE_HEADERS) src/engine/kernels_vec.h | $(BUILD)
	$(PYTHON) tools/amalgamate.py --output $(AMALGAMATION_DIR)
$(AMALGAMATION_DIR)/xlm.h: $(AMALGAMATION_DIR)/xlm.c
amalgamate: $(AMALGAMATION_DIR)/xlm.c
ifeq ($(AMALGAMATION),1)
ifeq ($(CUDA),1)
$(error AMALGAMATION=1: the amalgamation is the CPU library; build CUDA=1 from the sources)
endif
AMALGAMATION_CFLAGS ?= $(if $(XLM_MSVC),,-std=gnu11)
LIB_OBJ = $(BUILD)/xlm_amalgamation.o
$(BUILD)/xlm_amalgamation.o: $(AMALGAMATION_DIR)/xlm.c
	$(CC) -I$(AMALGAMATION_DIR) $(HARDEN_CPPFLAGS) $(WARN) $(LIB_CFLAGS) $(HARDEN_CFLAGS) $(CFLAGS) $(AMALGAMATION_CFLAGS) -c $< $(call obj_out,$@)
endif

# CUDA backend: make CUDA=1 [CUDA_ARCH=121] [CUDA_ROOT=/usr/local/cuda]. Adds
# src/cuda to the static library; consumers then link -lcudart -lcublas -lstdc++
# (cudart.lib cublas.lib with MSVC).
ifeq ($(CUDA),1)
CUDA_ARCH ?= 121
CUDAFLAGS = -O3 -std=c++17 -gencode arch=compute_$(CUDA_ARCH),code=sm_$(CUDA_ARCH)
ifeq ($(XLM_MSVC),)
CUDA_ROOT ?= /usr/local/cuda
NVCC = $(CUDA_ROOT)/bin/nvcc
CUDAFLAGS += -Xcompiler -Wall,-Wextra,-fPIC,-fvisibility=hidden
CPPFLAGS += -DXLM_HAVE_CUDA -Isrc/cuda -I$(CUDA_ROOT)/include
LDLIBS += -L$(CUDA_ROOT)/lib64 -lcublas -lcudart -lstdc++
else
# Windows: the toolkit installer sets CUDA_PATH (it contains spaces, hence the
# quotes); nvcc compiles host code with cl from tools/msvc-env.sh.
CUDA_ROOT ?= $(subst \,/,$(CUDA_PATH))
NVCC = "$(CUDA_ROOT)/bin/nvcc.exe"
CPPFLAGS += -DXLM_HAVE_CUDA -Isrc/cuda -I"$(CUDA_ROOT)/include"
LDFLAGS += /LIBPATH:"$(CUDA_ROOT)/lib/x64" cublas.lib cudart.lib
endif
LIB_OBJ += $(BUILD)/cuda_encoder.o
HEADERS += $(XLM_CUDA_HEADERS)
$(BUILD)/cuda_encoder.o: src/cuda/encoder.cu $(HEADERS) | $(BUILD)
	$(NVCC) $(CPPFLAGS) $(CUDAFLAGS) $(CUDA_HOST_FLAGS) -c $< -o $@
endif

# Shared library: ABI major 1 (XLM_API_VERSION); exports exactly config/xlm.exports.
ifeq ($(XLM_OS),darwin)
SHARED = $(BUILD)/libxlm.dylib
SHARED_REAL = $(BUILD)/libxlm.$(XLM_VERSION).dylib
SHARED_ABI = $(BUILD)/libxlm.1.dylib
SHARED_FLAGS = -dynamiclib -Wl,-install_name,@rpath/libxlm.1.dylib -Wl,-exported_symbols_list,$(BUILD)/xlm.exports.darwin
SHARED_EXPORTS = $(BUILD)/xlm.exports.darwin
else ifeq ($(XLM_OS),linux)
SHARED = $(BUILD)/libxlm.so
SHARED_REAL = $(BUILD)/libxlm.so.$(XLM_VERSION)
SHARED_ABI = $(BUILD)/libxlm.so.1
SHARED_FLAGS = -shared -Wl,-soname,libxlm.so.1 -Wl,--version-script,$(BUILD)/xlm.map -Wl,-z,defs
SHARED_EXPORTS = $(BUILD)/xlm.map
else ifeq ($(XLM_OS),windows)
# DLL plus import library; the export list is config/xlm.exports as a .def file.
# MinGW-w64: libxlm-1.dll and libxlm.dll.a. MSVC and clang-cl: xlm-1.dll and xlm-1.lib.
ifeq ($(XLM_MSVC),)
SHARED = $(BUILD)/libxlm-1.dll
IMPLIB = $(BUILD)/libxlm.dll.a
SHARED_FLAGS = -shared -Wl,--out-implib,$(IMPLIB) $(BUILD)/xlm.def
else
SHARED = $(BUILD)/xlm-1.dll
IMPLIB = $(BUILD)/xlm-1.lib
SHARED_FLAGS = /LD
SHARED_LINK = /DEF:$(BUILD)/xlm.def /IMPLIB:$(IMPLIB)
endif
SHARED_REAL = $(SHARED)
SHARED_ABI = $(SHARED)
SHARED_EXPORTS = $(BUILD)/xlm.def
endif

all: $(STATIC) $(sort $(SHARED) $(SHARED_ABI)) $(BUILD)/xlm-embed $(BUILD)/xlm-rerank $(BUILD)/example_embed $(BUILD)/example_rerank

$(BUILD)/%.o: %.c $(HEADERS) | $(BUILD)
	$(CC) $(CPPFLAGS) $(WARN) $(FPFLAGS) $(LIB_CFLAGS) $(HARDEN_CFLAGS) $(CFLAGS) -c $< $(call obj_out,$@)

$(STATIC): $(LIB_OBJ)
	$(call archive,$@,$^)

EXPORTS = $(shell sed -e '/^[[:punct:]]/d' config/xlm.exports)
$(BUILD)/xlm.map: config/xlm.exports | $(BUILD)
	{ echo 'XLM_1 {'; echo '  global:'; for s in $(EXPORTS); do echo "    $$s;"; done; echo '  local: *;'; echo '};'; } > $@
$(BUILD)/xlm.exports.darwin: config/xlm.exports | $(BUILD)
	for s in $(EXPORTS); do echo "_$$s"; done > $@
$(BUILD)/xlm.def: config/xlm.exports | $(BUILD)
	{ echo 'LIBRARY $(notdir $(SHARED))'; echo 'EXPORTS'; for s in $(EXPORTS); do echo "    $$s"; done; } > $@

ifneq ($(SHARED),)
ifeq ($(XLM_MSVC),)
$(SHARED_REAL): $(LIB_OBJ) $(SHARED_EXPORTS)
	$(CC) $(SHARED_FLAGS) $(LDFLAGS) $(LIB_OBJ) $(LDLIBS) -o $@
else
$(SHARED_REAL): $(LIB_OBJ) $(SHARED_EXPORTS)
	$(CC) /nologo $(SHARED_FLAGS) $(LIB_OBJ) /Fe$@ /link $(LDFLAGS) $(SHARED_LINK)
endif
ifneq ($(SHARED_REAL),$(SHARED))
$(SHARED_ABI) $(SHARED): $(SHARED_REAL)
	ln -sf $(notdir $<) $@
endif
endif

# Programs: hardened (PIE on Linux) and linked statically against the library.
PROGRAM = $(CC) $(CPPFLAGS) $(WARN) $(PROGRAM_CFLAGS) $(HARDEN_CFLAGS) $(CFLAGS)
LINK = $(call link_tail,$(STATIC))

# Command-line client and public-API example
$(BUILD)/xlm-embed: cli/embed.c cli/cli_util.h $(STATIC)
	$(call exe_prep,$@) $(PROGRAM) $< $(call exe_out,$@) $(LINK)

$(BUILD)/xlm-rerank: cli/rerank.c cli/cli_util.h $(STATIC)
	$(call exe_prep,$@) $(PROGRAM) $< $(call exe_out,$@) $(LINK)

$(BUILD)/example_%: examples/%.c $(STATIC)
	$(call exe_prep,$@) $(CC) -Iinclude $(HARDEN_CPPFLAGS) $(WARN) $(PROGRAM_CFLAGS) $(HARDEN_CFLAGS) $(CFLAGS) $< $(call exe_out,$@) $(LINK)

# Tests
$(BUILD)/test_%: test/test_%.c $(wildcard test/*.h) $(STATIC)
	$(call exe_prep,$@) $(PROGRAM) $(FPFLAGS) $< $(call exe_out,$@) $(LINK)

# Streaming tokenizer test: tokenizer.c rebuilt without settling or checkpoints
# (the reference) and with tiny limits; see test/test_tokenizer_stream.c.
tokenizer_variant = $(CC) $(CPPFLAGS) $(WARN) $(FPFLAGS) $(LIB_CFLAGS) $(HARDEN_CFLAGS) $(CFLAGS) \
    -Dxlm_tokenizer_build=$(1)_tokenizer_build -Dxlm_tokenizer_vocab_size=$(1)_tokenizer_vocab_size \
    -Dxlm_tokenizer_encode=$(1)_tokenizer_encode -Dxlm_tokenizer_encode_pair=$(1)_tokenizer_encode_pair \
    -Dxlm_tokenizer_score=$(1)_tokenizer_score -Dxlm_tokenizer_pair=$(1)_tokenizer_pair \
    -c src/model/tokenizer.c $(call obj_out,$@)
$(BUILD)/tokenizer_ref.o: src/model/tokenizer.c $(HEADERS) | $(BUILD)
	$(call tokenizer_variant,ref) -DXLM_TOKENIZER_SETTLE='((size_t)-1 / 4)' \
	    -DXLM_TOKENIZER_WORD_LIMIT='((size_t)-1 / 4)'
$(BUILD)/tokenizer_small.o: src/model/tokenizer.c $(HEADERS) | $(BUILD)
	$(call tokenizer_variant,small) -DXLM_TOKENIZER_SETTLE=16 -DXLM_TOKENIZER_WORD_LIMIT=512 \
	    -DXLM_TOKENIZER_SEGMENT=100 -DXLM_TOKENIZER_CHECK \
	    -Dxlm_tokenizer_check_failures=small_tokenizer_check_failures \
	    -Dxlm_tokenizer_check_settles=small_tokenizer_check_settles \
	    -Dxlm_tokenizer_check_replays=small_tokenizer_check_replays
$(BUILD)/test_tokenizer_stream: test/test_tokenizer_stream.c $(BUILD)/tokenizer_ref.o $(BUILD)/tokenizer_small.o $(STATIC)
	$(call exe_prep,$@) $(PROGRAM) $(FPFLAGS) $< $(BUILD)/tokenizer_ref.o $(BUILD)/tokenizer_small.o $(call exe_out,$@) $(LINK)

# Fuzz targets: standalone drivers by default; FUZZ=libfuzzer builds libFuzzer entry points.
ifeq ($(FUZZ),libfuzzer)
FUZZ_FLAGS = -DXLM_LIBFUZZER -fsanitize=fuzzer,address,undefined
endif
$(BUILD)/fuzz_%: fuzz/fuzz_%.c $(wildcard fuzz/*.h test/*.h) $(STATIC)
	$(call exe_prep,$@) $(PROGRAM) $(FUZZ_FLAGS) $< $(call exe_out,$@) $(LINK)

$(BUILD):
	mkdir -p $@

# XLM_ARTEFACTS: directory with bge-m3/ and bge-reranker-v2-m3/ (tools/convert.py).
# XLM_GOLDEN: golden fixture root with bge-m3/ (tools/golden.py) and bge-reranker-v2-m3/
# (tools/golden_rerank.py). Model-backed tests skip without them.
check: $(addprefix $(BUILD)/,$(XLM_TESTS) $(XLM_FUZZ)) $(BUILD)/xlm-embed $(BUILD)/xlm-rerank
	$(BUILD)/test_foundation $(XLM_ARTEFACTS)
	$(BUILD)/test_pool
	$(BUILD)/test_encoder --kernels-only
	$(BUILD)/test_grapheme test/data/GraphemeBreakTest.txt
	$(BUILD)/test_tokenizer $(XLM_ARTEFACTS)
	$(BUILD)/test_tokenizer_stream $(XLM_ARTEFACTS)
	$(BUILD)/fuzz_json fuzz/corpus/json
	$(BUILD)/fuzz_safetensors fuzz/corpus/safetensors
	@if [ -n "$(XLM_ARTEFACTS)" ]; then $(BUILD)/fuzz_tokenizer $(XLM_ARTEFACTS)/bge-m3/tokenizer.json; fi
	@if [ -n "$(XLM_ARTEFACTS)" ]; then $(PYTHON) tools/test_cli.py $(BUILD)/xlm-embed$(EXE) $(BUILD)/xlm-rerank$(EXE) $(XLM_ARTEFACTS); fi
	@if [ -n "$(XLM_ARTEFACTS)" ] && [ -n "$(XLM_GOLDEN)" ]; then \
	    $(BUILD)/test_encoder $(XLM_ARTEFACTS)/bge-m3 $(XLM_GOLDEN)/bge-m3 && \
	    $(BUILD)/test_api $(XLM_ARTEFACTS) $(XLM_GOLDEN)/bge-m3 && \
	    $(BUILD)/test_rerank $(XLM_ARTEFACTS) $(XLM_GOLDEN)/bge-reranker-v2-m3; \
	else echo "test_encoder/test_api: skipped (set XLM_ARTEFACTS and XLM_GOLDEN)"; fi

# CUDA backend against the CPU tier (tolerance gates), then its failure
# behaviour (test_cuda_fault; XLM_TEST_GPU_OOM=1 adds device out-of-memory
# on a dedicated discrete GPU). Needs CUDA=1 and a GPU.
check-cuda: $(BUILD)/test_cuda $(BUILD)/test_cuda_fault
	$(BUILD)/test_cuda $(XLM_ARTEFACTS) $(XLM_CUDA_DEVICE)
	$(BUILD)/test_cuda_fault $(XLM_ARTEFACTS) $(XLM_CUDA_DEVICE)

# Long sequences (2048 and 8192 tokens; several minutes on CPU).
check-long: $(BUILD)/test_encoder
	$(BUILD)/test_encoder $(XLM_ARTEFACTS)/bge-m3 $(XLM_GOLDEN)/bge-m3 --long

# AddressSanitizer does not run with Apple's toolchain here; use a Linux host (README).
sanitize:
	$(MAKE) BUILD=build-asan HARDEN=0 CFLAGS="-O1 -g -fsanitize=address,undefined -fno-omit-frame-pointer -fno-sanitize-recover=all" check

# ThreadSanitizer (Linux clang or GCC); the pool and caller-executor paths are
# model-backed, so set XLM_ARTEFACTS and XLM_GOLDEN for meaningful coverage.
thread-sanitize:
	$(MAKE) BUILD=build-tsan HARDEN=0 CFLAGS="-O1 -g -fsanitize=thread -fno-omit-frame-pointer" check

# libFuzzer smoke runs (Linux clang): FUZZ_SECONDS per target, seeded from fuzz/corpus.
FUZZ_SECONDS ?= 30
FUZZ_TARGETS = json safetensors
fuzz-smoke:
	$(MAKE) BUILD=build-fuzz HARDEN=0 CC=clang FUZZ=libfuzzer CFLAGS="-O1 -g -fsanitize=fuzzer-no-link,address,undefined" $(addprefix build-fuzz/fuzz_,$(FUZZ_TARGETS))
	@for t in $(FUZZ_TARGETS); do \
	    mkdir -p build-fuzz/corpus-$$t && \
	    build-fuzz/fuzz_$$t -max_total_time=$(FUZZ_SECONDS) build-fuzz/corpus-$$t fuzz/corpus/$$t || exit 1; \
	done
	@if [ -n "$(XLM_ARTEFACTS)" ]; then mkdir -p build-fuzz/corpus-tokenizer && \
	    XLM_TOKENIZER_JSON=$(XLM_ARTEFACTS)/bge-m3/tokenizer.json \
	    build-fuzz/fuzz_tokenizer -max_total_time=$(FUZZ_SECONDS) build-fuzz/corpus-tokenizer; \
	else echo "fuzz_tokenizer: skipped (set XLM_ARTEFACTS)"; fi

# Formal checks (formal/README.md): Lean proofs over tables exported from the C
# code, and TLC model checking. Tools: XLM_LEAN, XLM_TLA_JAR, XLM_JAVA, pinned in
# formal/tools.json (tools/formal.py --fetch DIR prints the settings).
$(BUILD)/formal_%: formal/%/driver.c $(STATIC)
	$(call exe_prep,$@) $(PROGRAM) $< $(call exe_out,$@) $(LINK)

FORMAL_DRIVERS = $(patsubst formal/%/driver.c,$(BUILD)/formal_%,$(wildcard formal/*/driver.c))
# FORMAL_ARGS selects areas, e.g. "--area tokenizer" or "--skip tokenizer".
formal-check: $(FORMAL_DRIVERS)
	rm -rf $(BUILD)/formal-report
	$(PYTHON) tools/formal.py --build $(BUILD) --output $(BUILD)/formal-report $(FORMAL_ARGS)

# clang-format 18.1.8 (CLANG_FORMAT=...) and source boundary checks (tools/lint.py).
PYTHON ?= python3
format:
	tools/format.sh

lint:
	tools/format.sh --check
	$(PYTHON) tools/lint.py --self-test
	$(PYTHON) tools/lint.py

# The built library's boundaries (Linux, GNU binutils): no writable data but
# the thread-local error text; FMA instructions only in the opt-in tiers.
objects-check: all
	$(PYTHON) tools/check_objects.py --self-test
	$(PYTHON) tools/check_objects.py $(STATIC)

# ---- release engineering (docs/release.md) ---------------------------------
PREFIX ?= /usr/local
LIBDIR ?= $(PREFIX)/lib
INCLUDEDIR ?= $(PREFIX)/include
BINDIR ?= $(PREFIX)/bin
PKGCONFIGDIR ?= $(LIBDIR)/pkgconfig
# pkg-config paths relative to ${prefix} when they lie under it (relocatable).
pc_path = $(if $(filter $(PREFIX)/%,$(1)),$${prefix}$(patsubst $(PREFIX)%,%,$(1)),$(1))

$(BUILD)/xlm.pc: config/xlm.pc.in VERSION | $(BUILD)
	sed -e 's|@PREFIX@|$(PREFIX)|' -e 's|@LIBDIR@|$(call pc_path,$(LIBDIR))|' \
	    -e 's|@INCLUDEDIR@|$(call pc_path,$(INCLUDEDIR))|' -e 's|@VERSION@|$(XLM_VERSION)|' \
	    -e 's|@LIBS_PRIVATE@|$(strip $(LDLIBS))|' $< > $@

# Programs and DLLs carry .exe/.dll on Windows; the import library goes to LIBDIR.
EXE = $(if $(filter windows,$(XLM_OS)),.exe)
install: all $(BUILD)/xlm.pc
	mkdir -p $(DESTDIR)$(INCLUDEDIR) $(DESTDIR)$(LIBDIR) $(DESTDIR)$(BINDIR) $(DESTDIR)$(PKGCONFIGDIR)
	cp include/xlm.h $(DESTDIR)$(INCLUDEDIR)/
	cp $(STATIC) $(DESTDIR)$(LIBDIR)/
ifeq ($(XLM_OS),windows)
	cp $(SHARED) $(DESTDIR)$(BINDIR)/
	cp $(IMPLIB) $(DESTDIR)$(LIBDIR)/
else ifneq ($(SHARED),)
	cp $(SHARED_REAL) $(DESTDIR)$(LIBDIR)/
	ln -sf $(notdir $(SHARED_REAL)) $(DESTDIR)$(LIBDIR)/$(notdir $(SHARED_ABI))
	ln -sf $(notdir $(SHARED_REAL)) $(DESTDIR)$(LIBDIR)/$(notdir $(SHARED))
endif
	cp $(BUILD)/xlm-embed$(EXE) $(BUILD)/xlm-rerank$(EXE) $(DESTDIR)$(BINDIR)/
	cp $(BUILD)/xlm.pc $(DESTDIR)$(PKGCONFIGDIR)/

uninstall:
	rm -f $(DESTDIR)$(INCLUDEDIR)/xlm.h $(DESTDIR)$(LIBDIR)/$(notdir $(STATIC)) $(DESTDIR)$(PKGCONFIGDIR)/xlm.pc
	rm -f $(DESTDIR)$(BINDIR)/xlm-embed$(EXE) $(DESTDIR)$(BINDIR)/xlm-rerank$(EXE)
ifeq ($(XLM_OS),windows)
	rm -f $(DESTDIR)$(BINDIR)/$(notdir $(SHARED)) $(DESTDIR)$(LIBDIR)/$(notdir $(IMPLIB))
else ifneq ($(SHARED),)
	rm -f $(addprefix $(DESTDIR)$(LIBDIR)/,$(notdir $(SHARED_REAL) $(SHARED_ABI) $(SHARED)))
endif

# Installed-consumer check: stage an install, then build test/installed_consumer.c
# as C11 and C++ against the staged header only, linked statically and against
# the shared library (on Windows through the import library, with XLM_SHARED
# so the header declares the functions dllimport), and run each.
# Absolute for rpath; relative with MSVC, whose native tools cannot open MSYS paths.
STAGE = $(if $(XLM_MSVC),$(BUILD)/stage,$(CURDIR)/$(BUILD)/stage)
SLIB = $(STAGE)/usr/local/lib
SINC = -I$(STAGE)/usr/local/include -DXLM_EXPECT_VERSION=\"$(XLM_VERSION)\"
consumer_link = $(if $(XLM_MSVC),$(1) /link $(LDFLAGS),-x none $(1) $(LDLIBS))
# pkg-config or pkgconf; on Windows runners several may be on PATH.
PKG_CONFIG ?= pkg-config
install-check:
	$(MAKE) install DESTDIR=$(STAGE) PREFIX=/usr/local
	$(call exe_prep,$(BUILD)/installed-static) $(CONSUMER_C) $(SINC) test/installed_consumer.c $(call exe_out,$(BUILD)/installed-static) \
	    $(call consumer_link,$(SLIB)/$(notdir $(STATIC)))
	$(BUILD)/installed-static
	$(call exe_prep,$(BUILD)/installed-cxx) $(CONSUMER_CXX) $(SINC) $(call cxx_source,test/installed_consumer.c) $(call exe_out,$(BUILD)/installed-cxx) \
	    $(call consumer_link,$(SLIB)/$(notdir $(STATIC)))
	$(BUILD)/installed-cxx
ifeq ($(XLM_OS),windows)
	$(call exe_prep,$(BUILD)/installed-shared) $(CONSUMER_C) -DXLM_SHARED $(SINC) test/installed_consumer.c $(call exe_out,$(BUILD)/installed-shared) \
	    $(call consumer_link,$(SLIB)/$(notdir $(IMPLIB)))
	PATH="$(STAGE)/usr/local/bin:$$PATH" $(BUILD)/installed-shared
else ifneq ($(SHARED),)
	$(CONSUMER_C) $(SINC) test/installed_consumer.c -L$(SLIB) -Wl,-rpath,$(SLIB) -lxlm \
	    -o $(BUILD)/installed-shared
	$(BUILD)/installed-shared
endif
ifeq ($(XLM_MSVC),)
	@if command -v $(PKG_CONFIG) >/dev/null 2>&1; then \
	    flags=$$(PKG_CONFIG_PATH=$(SLIB)/pkgconfig $(PKG_CONFIG) --define-variable=prefix=$(STAGE)/usr/local --cflags --libs xlm) && \
	    echo "pkg-config: $$flags" && \
	    $(CONSUMER_C) -DXLM_EXPECT_VERSION=\"$(XLM_VERSION)\" test/installed_consumer.c $$flags \
	        $(if $(filter windows,$(XLM_OS)),-static,-Wl,-rpath,$(SLIB)) -o $(BUILD)/installed-pkgconfig && \
	    $(BUILD)/installed-pkgconfig; \
	else echo "pkg-config: skipped (not installed)"; fi
else
	@echo "pkg-config: skipped (MSVC)"
endif

# ABI contract: public layouts and values against test/fixtures/abi-1.json, and
# exported symbols against config/xlm.exports.
$(BUILD)/abi_contract: test/abi_contract.c include/xlm.h | $(BUILD)
	$(call exe_prep,$@) $(CONSUMER_C) -Iinclude $< $(call exe_out,$@) $(if $(XLM_MSVC),/link $(LDFLAGS))

abi-check: $(BUILD)/abi_contract $(STATIC) $(SHARED)
	$(BUILD)/abi_contract > $(BUILD)/abi-current.json
	$(PYTHON) tools/check_abi.py test/fixtures/abi-1.json $(BUILD)/abi-current.json include/xlm.h
	$(PYTHON) tools/check_exports.py --os $(XLM_OS) include/xlm.h config/xlm.exports $(STATIC) $(SHARED_REAL)

# The single-file build checked like the library: the same tests, ABI and
# export checks, against a library compiled from $(AMALGAMATION_DIR)/xlm.c alone.
amalgamation-check:
	$(MAKE) BUILD=build-amalgamation AMALGAMATION=1 all check abi-check

# ELF hardening of the shipped binaries (Linux).
harden-check: all
	$(PYTHON) tools/check_hardening.py $(BUILD)/xlm-embed $(BUILD)/xlm-rerank $(SHARED_REAL)

# Source package from the committed tree (HEAD), checked against the package
# policy; distcheck builds and tests the extracted package.
DIST = xlm-rose-$(XLM_VERSION)
dist: | $(BUILD)
	git archive --format=tar --prefix=$(DIST)/ HEAD | gzip -n -9 > $(BUILD)/$(DIST).tar.gz
	$(PYTHON) tools/package_policy.py $(BUILD)/$(DIST).tar.gz $(DIST)
	cd $(BUILD) && { command -v sha256sum >/dev/null && sha256sum $(DIST).tar.gz || shasum -a 256 $(DIST).tar.gz; } > $(DIST).tar.gz.sha256
	@cat $(BUILD)/$(DIST).tar.gz.sha256

distcheck: dist
	rm -rf $(BUILD)/distcheck && mkdir -p $(BUILD)/distcheck
	tar -xzf $(BUILD)/$(DIST).tar.gz -C $(BUILD)/distcheck
	$(MAKE) -C $(BUILD)/distcheck/$(DIST) all check install-check abi-check

# Everything a release needs, short of model-backed and GPU qualification.
release-check:
	@test -z "$$(git status --porcelain)" || { echo "release-check: working tree not clean"; exit 1; }
	$(MAKE) lint all check abi-check install-check distcheck amalgamation-check
	@if [ "$(XLM_OS)" = linux ]; then $(MAKE) harden-check; fi

clean:
	rm -rf build build-asan build-tsan build-fuzz build-mingw build-amalgamation

.PHONY: all check check-cuda check-long sanitize thread-sanitize fuzz-smoke format lint objects-check clean \
	install uninstall install-check abi-check harden-check dist distcheck release-check formal-check \
	amalgamate amalgamation-check
