/* Strict JSON parser: never crashes, leaks or reads out of bounds. */
#include "fuzz_driver.h"
#include "internal.h"

int xlm_fuzz_setup(int argc, char **argv) {
    (void)argc, (void)argv;
    return 1;
}

int LLVMFuzzerTestOneInput(const uint8_t *data, size_t size) {
    xlm_alloc a;
    xlm_alloc_init(&a, NULL);
    xlm_arena ar;
    xlm_arena_init(&ar, &a, 4096);
    xlm_json *j;
    xlm_json_parse(&ar, (const char *)data, size, "fuzz", &j);
    xlm_arena_free(&ar);
    return 0;
}
