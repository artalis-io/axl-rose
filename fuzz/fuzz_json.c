/* Strict JSON parser: never crashes, leaks or reads out of bounds. */
#include "fuzz_driver.h"
#include "internal.h"

int axl_fuzz_setup(int argc, char **argv) {
    (void)argc, (void)argv;
    return 1;
}

int LLVMFuzzerTestOneInput(const uint8_t *data, size_t size) {
    axl_alloc a;
    axl_alloc_init(&a, NULL);
    axl_arena ar;
    axl_arena_init(&ar, &a, 4096);
    axl_json *j;
    axl_json_parse(&ar, (const char *)data, size, "fuzz", &j);
    axl_arena_free(&ar);
    return 0;
}
