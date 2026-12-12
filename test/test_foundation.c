/*
 * Unit tests: SHA-256, JSON, safetensors validation. With an artefact
 * directory argument, also validates the converted model files.
 */
#define _POSIX_C_SOURCE 200809L
#include <locale.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#include "internal.h"
#include "test_platform.h"

static int failures;
#define CHECK(c)                                                                                   \
    do {                                                                                           \
        if (!(c)) {                                                                                \
            fprintf(stderr, "%s:%d: CHECK(%s) failed (%s)\n", __FILE__, __LINE__, #c,              \
                    axl_last_error());                                                             \
            failures++;                                                                            \
        }                                                                                          \
    } while (0)

static axl_alloc A;

static void test_sha256(void) {
    struct {
        const char *in, *hex;
    } v[] = {
        {"", "e3b0c44298fc1c149afbf4c8996fb92427ae41e4649b934ca495991b7852b855"},
        {"abc", "ba7816bf8f01cfea414140de5dae2223b00361a396177a9cb410ff61f20015ad"},
        {"abcdbcdecdefdefgefghfghighijhijkijkljklmklmnlmnomnopnopq",
         "248d6a61d20638b8e5c026930c3e6039a33ce45964ff2167f6ecedd419db06c1"},
    };

    for (size_t i = 0; i < sizeof v / sizeof v[0]; i++) {
        uint8_t d[32];
        char hx[65];
        axl_sha256(v[i].in, strlen(v[i].in), d);
        axl_hex(d, 32, hx);
        CHECK(!strcmp(hx, v[i].hex));
    }
    /* one million 'a' (multi-block, length encoding) */
    char *m = malloc(1000000);
    memset(m, 'a', 1000000);
    uint8_t d[32];
    char hx[65];
    axl_sha256(m, 1000000, d);
    axl_hex(d, 32, hx);
    CHECK(!strcmp(hx, "cdc76e5c9914fb9281a1c7e284d73e67f1809a48a497200e046d39ccc7112cd0"));
    free(m);
}

static int parses(const char *s) {
    axl_arena ar;
    axl_arena_init(&ar, &A, 4096);
    axl_json *j;
    axl_status st = axl_json_parse(&ar, s, strlen(s), "test", &j);
    axl_arena_free(&ar);
    return st == AXL_OK;
}

static void test_json(void) {
    CHECK(parses("{\"a\":[1,2.5,-3e2,true,false,null,\"x\\u00e9\\ud83d\\ude00\"]}"));
    CHECK(parses("  [ ]  "));
    CHECK(!parses("{\"a\":1,\"a\":2}")); /* duplicate key */
    CHECK(!parses("[1,]"));              /* trailing comma */
    CHECK(!parses("[01]"));              /* leading zero */
    CHECK(!parses("\"\\ud800\""));       /* unpaired surrogate */
    CHECK(!parses("\"\xc3\x28\""));      /* invalid UTF-8 */
    CHECK(!parses("\"a\nb\""));          /* raw control char */
    CHECK(!parses("[1] x"));             /* trailing data */
    CHECK(!parses("[1e999]"));           /* out of range */
    /* A string body ending in a backslash: the closing-quote scan stops at the
     * end of the input (it once stepped one byte past it) and the string is
     * unterminated; an escaped quote does not close the string. */
    CHECK(axl_json_string_end((const unsigned char *)"ab\\", 3) == 3);
    CHECK(axl_json_string_end((const unsigned char *)"a\\\"b\"", 5) == 4);
    CHECK(axl_json_string_end((const unsigned char *)"\\", 1) == 1);
    {
        char *t = malloc(4); /* exactly "ab\ with no terminator, for ASan */
        if (t) {
            memcpy(t, "\"ab\\", 4);
            axl_arena ar;
            axl_arena_init(&ar, &A, 4096);
            axl_json *j;
            CHECK(axl_json_parse(&ar, t, 4, "tail", &j) == AXL_ERROR_MODEL);
            axl_arena_free(&ar);
            free(t);
        }
    }
    char deep[200];
    memset(deep, '[', 100);
    memset(deep + 100, ']', 100);
    {
        axl_arena ar;
        axl_arena_init(&ar, &A, 4096);
        axl_json *j;
        CHECK(axl_json_parse(&ar, deep, sizeof deep, "deep", &j) != AXL_OK); /* depth > 64 */
        axl_arena_free(&ar);
    }
    /* locale independence: a decimal-comma locale must not change parsing */
    if (setlocale(LC_NUMERIC, "hu_HU.UTF-8") || setlocale(LC_NUMERIC, "de_DE.UTF-8")) {
        axl_arena ar;
        axl_arena_init(&ar, &A, 4096);
        axl_json *j;
        CHECK(axl_json_parse(&ar, "-3.4635426998138428", 19, "num", &j) == AXL_OK &&
              j->u.number == -3.4635426998138428);
        axl_arena_free(&ar);
        setlocale(LC_NUMERIC, "C");
    }
}

/* Writes a synthetic safetensors file and returns the parse status. A file
 * that cannot be written counts in st_io_errors, which must stay 0: otherwise
 * every "must be rejected" case would pass without parsing anything. */
static int st_io_errors;

static axl_status st_case(const char *header, size_t data_bytes) {
    char path[AXL_TEST_PATH_MAX];
    int fd = axl_test_temp(path, sizeof path);
    if (fd < 0)
        return st_io_errors++, AXL_ERROR_IO;
    size_t hl = strlen(header), pad = (8 - (8 + hl) % 8) % 8;
    uint8_t len[8];
    for (int i = 0; i < 8; i++)
        len[i] = (uint8_t)((hl + pad) >> (8 * i));
    int ok = axl_test_write(fd, len, 8) == 8 && axl_test_write(fd, header, hl) == (int)hl;
    for (size_t i = 0; ok && i < pad; i++)
        ok = axl_test_write(fd, " ", 1) == 1;
    for (size_t i = 0; ok && i < data_bytes; i++)
        ok = axl_test_write(fd, "\0", 1) == 1;
    axl_test_close(fd);
    if (!ok) {
        axl_test_remove(path);
        return st_io_errors++, AXL_ERROR_IO;
    }
    axl_mapping m;
    axl_status s = axl_map_file(path, &m);
    if (!s) {
        axl_arena ar;
        axl_arena_init(&ar, &A, 4096);
        axl_safetensors st;
        s = axl_safetensors_parse(&ar, &m, &st);
        axl_arena_free(&ar);
        axl_unmap(&m);
    }
    axl_test_remove(path);
    return s;
}

static void test_safetensors_synthetic(void) {
    CHECK(st_case("{\"a\":{\"dtype\":\"F32\",\"shape\":[2,2],\"data_offsets\":[0,16]},"
                  "\"__metadata__\":{\"k\":\"v\"}}",
                  16) == AXL_OK);
    CHECK(st_case("{\"a\":{\"dtype\":\"F32\",\"shape\":[2,2],\"data_offsets\":[0,12]}}", 12) !=
          AXL_OK);
    CHECK(st_case("{\"a\":{\"dtype\":\"F32\",\"shape\":[2],\"data_offsets\":[0,8]}}", 16) !=
          AXL_OK); /* trailing */
    CHECK(st_case("{\"a\":{\"dtype\":\"F32\",\"shape\":[1],\"data_offsets\":[0,4]},"
                  "\"b\":{\"dtype\":\"F32\",\"shape\":[1],\"data_offsets\":[8,12]}}",
                  12) != AXL_OK); /* gap */
    CHECK(st_case("{\"a\":{\"dtype\":\"F32\",\"shape\":[2],\"data_offsets\":[0,8]},"
                  "\"b\":{\"dtype\":\"F32\",\"shape\":[1],\"data_offsets\":[4,8]}}",
                  8) != AXL_OK); /* overlap */
    CHECK(st_case("{\"a\":{\"dtype\":\"I64\",\"shape\":[1],\"data_offsets\":[0,8]}}", 8) != AXL_OK);
    CHECK(st_case("{\"a\":{\"dtype\":\"F32\",\"shape\":[1],\"data_offsets\":[0,4],\"x\":1}}", 4) !=
          AXL_OK);
    CHECK(st_case("{\"a\":{\"dtype\":\"F32\",\"shape\":[1],\"data_offsets\":[0,40]}}", 4) !=
          AXL_OK); /* OOB */
    /* A zero-size tensor sharing its begin with the next tensor: accepted in
     * either member order (the order once decided the tiling check). */
    CHECK(st_case("{\"z\":{\"dtype\":\"F32\",\"shape\":[0],\"data_offsets\":[0,0]},"
                  "\"b\":{\"dtype\":\"F32\",\"shape\":[1],\"data_offsets\":[0,4]}}",
                  4) == AXL_OK);
    CHECK(st_case("{\"b\":{\"dtype\":\"F32\",\"shape\":[1],\"data_offsets\":[0,4]},"
                  "\"z\":{\"dtype\":\"F32\",\"shape\":[0],\"data_offsets\":[0,0]}}",
                  4) == AXL_OK);
    /* Headers over 4 MiB are rejected before parsing. */
    size_t big = (4u << 20) + 8;
    char *h = malloc(big + 3);
    if (h) {
        memset(h, ' ', big + 2);
        h[0] = '{';
        h[big + 1] = '}';
        h[big + 2] = 0;
        CHECK(st_case(h, 0) == AXL_ERROR_MODEL);
        free(h);
    }
    CHECK(st_io_errors == 0); /* every case was written and parsed */
}

/* Paths are UTF-8 on every platform (axl.h): a file whose name is not
 * ASCII maps (on Windows, CreateFileA read the name in the ANSI code page). */
static void test_utf8_path(void) {
    char path[1024];
    const char name[] = "axl-test-\xc3\xa9\xe6\x97\xa5\xf0\x9f\x99\x82.bin"; /* é日🙂 */
    if (axl_test_utf8_file(path, sizeof path, name, "axl", 3)) {
        fprintf(stderr, "test_utf8_path: cannot create the file\n");
        failures++;
        return;
    }
    axl_mapping m;
    axl_status s = axl_map_file(path, &m);
    CHECK(s == AXL_OK);
    if (!s) {
        CHECK(m.size == 3 && !memcmp(m.data, "axl", 3));
        axl_unmap(&m);
    }
    axl_test_remove_utf8(path);
}

static void test_artefact(const char *dir, const char *model, size_t tensors) {
    char *path = axl_path_join(&A, dir, model),
         *file = axl_path_join(&A, path, "model.safetensors");
    axl_mapping m;
    axl_status s = axl_map_file(file, &m);
    CHECK(s == AXL_OK);
    if (!s) {
        axl_arena ar;
        axl_arena_init(&ar, &A, 1 << 20);
        axl_safetensors st;
        CHECK(axl_safetensors_parse(&ar, &m, &st) == AXL_OK);
        CHECK(st.count == tensors);
        const axl_tensor *w = axl_safetensors_find(&st, "embeddings.word_embeddings.weight");
        CHECK(w && w->dtype == AXL_DTYPE_F32 && w->rank == 2 && w->shape[0] == 250002 &&
              w->shape[1] == 1024);
        CHECK(axl_safetensors_find(&st, "encoder.layer.23.output.LayerNorm.bias") != NULL);
        CHECK(axl_json_is_string(axl_json_get(st.metadata, "format"), "axl-rose-artefact/1"));
        printf("%s: %zu tensors ok\n", model, st.count);
        axl_arena_free(&ar);
        axl_unmap(&m);
    }
    axl_free(&A, file);
    axl_free(&A, path);
}

int main(int argc, char **argv) {
    axl_alloc_init(&A, NULL);
    test_sha256();
    test_json();
    test_safetensors_synthetic();
    test_utf8_path();
    if (argc > 1) {
        test_artefact(argv[1], "bge-m3", 391);
        test_artefact(argv[1], "bge-reranker-v2-m3", 393);
    }
    if (failures) {
        fprintf(stderr, "%d failure(s)\n", failures);
        return 1;
    }
    printf("test_foundation: ok\n");
    return 0;
}
