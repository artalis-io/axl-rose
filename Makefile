# Axl Rose build. Scalar reference build only at M0.
CC ?= cc
CFLAGS ?= -O2 -g
WARN = -std=c11 -Wall -Wextra -pedantic -Werror -Wshadow -Wstrict-prototypes -Wmissing-prototypes
# Evaluate floating-point expressions as written (no implicit FMA contraction).
FPFLAGS = -ffp-contract=off
CPPFLAGS += -Iinclude -Isrc
LIB_SRC = src/foundation.c src/json.c src/safetensors.c src/grapheme.c \
          src/tokenizer.c src/model.c
TEST_SRC = test/test_foundation.c

BUILD = build
LIB_OBJ = $(LIB_SRC:src/%.c=$(BUILD)/%.o)

all: $(BUILD)/libaxl.a

$(BUILD)/%.o: src/%.c src/internal.h include/axl.h | $(BUILD)
	$(CC) $(CPPFLAGS) $(WARN) $(FPFLAGS) $(CFLAGS) -c $< -o $@

$(BUILD)/libaxl.a: $(LIB_OBJ)
	ar rcs $@ $^

$(BUILD)/test_foundation: test/test_foundation.c $(BUILD)/libaxl.a
	$(CC) $(CPPFLAGS) $(WARN) $(CFLAGS) $< $(BUILD)/libaxl.a -lm -o $@

$(BUILD)/grapheme.o: src/grapheme_tables.h

$(BUILD)/test_grapheme: test/test_grapheme.c $(BUILD)/libaxl.a
	$(CC) $(CPPFLAGS) $(WARN) $(CFLAGS) $< $(BUILD)/libaxl.a -o $@

$(BUILD)/test_tokenizer: test/test_tokenizer.c $(BUILD)/libaxl.a
	$(CC) $(CPPFLAGS) $(WARN) $(CFLAGS) $< $(BUILD)/libaxl.a -lm -o $@

$(BUILD):
	mkdir -p $@

# AXL_ARTEFACTS: directory containing bge-m3/ and bge-reranker-v2-m3/ (optional for unit tests)
check: $(BUILD)/test_foundation $(BUILD)/test_grapheme $(BUILD)/test_tokenizer
	$(BUILD)/test_foundation $(AXL_ARTEFACTS)
	$(BUILD)/test_grapheme test/data/GraphemeBreakTest.txt
	$(BUILD)/test_tokenizer $(AXL_ARTEFACTS)

sanitize:
	$(MAKE) BUILD=build-asan CFLAGS="-O1 -g -fsanitize=address,undefined -fno-omit-frame-pointer" \
	    LDFLAGS="-fsanitize=address,undefined" check

clean:
	rm -rf build build-asan

.PHONY: all check sanitize clean
