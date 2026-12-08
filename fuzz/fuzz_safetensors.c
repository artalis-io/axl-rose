/* safetensors header validation on arbitrary files (written to a temp file and mapped). */
#include "fuzz_driver.h" /* first: defines _POSIX_C_SOURCE before any system header */

#include "internal.h"
#include "../test/test_platform.h"

int axl_fuzz_setup(int argc, char **argv) {
    (void)argc, (void)argv;
    return 1;
}

int LLVMFuzzerTestOneInput(const uint8_t *data, size_t size) {
    char path[AXL_TEST_PATH_MAX];
    int fd = axl_test_temp(path, sizeof path);
    if (fd < 0)
        return 0;
    if (axl_test_write(fd, data, size) != (int)size) {
        axl_test_close(fd);
        axl_test_remove(path);
        return 0;
    }
    axl_test_close(fd);
    axl_mapping m;
    if (axl_map_file(path, &m) == AXL_OK) {
        axl_alloc a;
        axl_alloc_init(&a, NULL);
        axl_arena ar;
        axl_arena_init(&ar, &a, 4096);
        axl_safetensors st;
        if (axl_safetensors_parse(&ar, &m, &st) == AXL_OK)
            for (size_t i = 0; i < st.count; i++) { /* touch every validated range */
                volatile uint8_t x = 0;
                if (st.tensors[i].size)
                    x ^= ((const uint8_t *)st.tensors[i].data)[st.tensors[i].size - 1];
                (void)x;
            }
        axl_arena_free(&ar);
        axl_unmap(&m);
    }
    axl_test_remove(path);
    return 0;
}
