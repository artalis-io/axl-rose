/* safetensors header validation on arbitrary files (written to a temp file and mapped). */
#include "fuzz_driver.h" /* first: defines _POSIX_C_SOURCE before any system header */

#include "internal.h"
#include "../test/test_platform.h"

int xlm_fuzz_setup(int argc, char **argv) {
    (void)argc, (void)argv;
    return 1;
}

int LLVMFuzzerTestOneInput(const uint8_t *data, size_t size) {
    char path[XLM_TEST_PATH_MAX];
    int fd = xlm_test_temp(path, sizeof path);
    if (fd < 0)
        return 0;
    if (xlm_test_write(fd, data, size) != (int)size) {
        xlm_test_close(fd);
        xlm_test_remove(path);
        return 0;
    }
    xlm_test_close(fd);
    xlm_mapping m;
    if (xlm_map_file(path, &m) == XLM_OK) {
        xlm_alloc a;
        xlm_alloc_init(&a, NULL);
        xlm_arena ar;
        xlm_arena_init(&ar, &a, 4096);
        xlm_safetensors st;
        if (xlm_safetensors_parse(&ar, &m, &st) == XLM_OK)
            for (size_t i = 0; i < st.count; i++) { /* touch every validated range */
                volatile uint8_t x = 0;
                if (st.tensors[i].size)
                    x ^= ((const uint8_t *)st.tensors[i].data)[st.tensors[i].size - 1];
                (void)x;
            }
        xlm_arena_free(&ar);
        xlm_unmap(&m);
    }
    xlm_test_remove(path);
    return 0;
}
