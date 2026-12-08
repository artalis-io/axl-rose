/* Exports the safetensors bounds checks of src/core/bounds.c (as
 * axl_safetensors_parse calls them) over finite domains as JSON for
 * formal/safetensors/Safetensors.lean (tools/formal.py regenerates
 * SafetensorsData.lean). Each table has a small exhaustive part and an edge
 * part at the uint64 limits, where wraparound would show. */
#include <inttypes.h>
#include <stdio.h>

#include "internal.h"

static int first_table = 1, sep;

static void table(const char *name) {
    printf("%s\"%s\":[", first_table ? "" : "],", name);
    first_table = 0;
    sep = 0;
}

static void row(int n, const uint64_t *v) {
    printf("%s[", sep++ ? "," : "");
    for (int i = 0; i < n; i++)
        printf("%s%" PRIu64, i ? "," : "", v[i]);
    printf("]");
}

#define M UINT64_MAX
#define H ((uint64_t)AXL_ST_MAX_HEADER)

/* Values at the edges of uint64 multiplication and of the header limit. */
static const uint64_t edges[] = {0,
                                 1,
                                 2,
                                 3,
                                 4,
                                 8,
                                 (1ull << 32) - 1,
                                 1ull << 32,
                                 (1ull << 32) + 1,
                                 1ull << 62,
                                 (1ull << 62) + 2,
                                 1ull << 63,
                                 M / 4,
                                 M / 3,
                                 M / 3 + 1,
                                 M / 2,
                                 M / 2 + 1,
                                 M - 1,
                                 M};
#define NEDGES (sizeof edges / sizeof *edges)

int main(void) {
    printf("{");
    /* Header length: file sizes and lengths 0..20. */
    table("headerRows");
    for (uint64_t size = 0; size <= 20; size++)
        for (uint64_t h = 0; h <= 20; h++)
            row(3, (uint64_t[]){size, h, axl_st_header_ok(size, h)});
    /* At the 4 MiB limit and the uint64 limit. */
    table("headerEdgeRows");
    static const uint64_t sizes[] = {7, 8, 10, H + 7, H + 8, H + 9, M - 1, M};
    static const uint64_t lengths[] = {0, 1, 2, H - 1, H, H + 1, M - 9, M - 8, M - 7, M};
    for (size_t i = 0; i < sizeof sizes / sizeof *sizes; i++)
        for (size_t j = 0; j < sizeof lengths / sizeof *lengths; j++)
            row(3, (uint64_t[]){sizes[i], lengths[j], axl_st_header_ok(sizes[i], lengths[j])});
    /* Multiplication guard: 0..15 squared, and every pair of edge values. */
    table("mulRows");
    for (uint64_t a = 0; a <= 15; a++)
        for (uint64_t b = 0; b <= 15; b++)
            row(3, (uint64_t[]){a, b, axl_u64_mul_ok(a, b)});
    table("mulEdgeRows");
    for (size_t i = 0; i < NEDGES; i++)
        for (size_t j = 0; j < NEDGES; j++)
            row(3, (uint64_t[]){edges[i], edges[j], axl_u64_mul_ok(edges[i], edges[j])});
    /* Tensor ranges: begin, end and data size 0..4, 0..2 elements of 2 or 4
     * bytes. Row: begin, end, data size, elements, element size, accepted. */
    table("rangeRows");
    for (uint64_t b = 0; b <= 4; b++)
        for (uint64_t e = 0; e <= 4; e++)
            for (uint64_t ds = 0; ds <= 4; ds++)
                for (uint64_t n = 0; n <= 2; n++)
                    for (uint64_t es = 2; es <= 4; es += 2)
                        row(6, (uint64_t[]){b, e, ds, n, es, axl_st_range_ok(b, e, ds, n, es)});
    /* Element counts whose byte size wraps around uint64 (2^62 + 2 elements
     * of 4 bytes is 8 bytes modulo 2^64), and ranges at the uint64 limit. */
    table("rangeEdgeRows");
    static const uint64_t spans[][3] = {{0, 0, 0}, {0, 8, 8}, {0, 8, 16}, {M - 8, M, M}, {0, M, M}};
    static const uint64_t counts[] = {
        0, 2, 1ull << 62, (1ull << 62) + 2, 1ull << 63, (1ull << 63) + 4, M / 4, M};
    for (size_t i = 0; i < sizeof spans / sizeof *spans; i++)
        for (size_t j = 0; j < sizeof counts / sizeof *counts; j++)
            for (uint64_t es = 2; es <= 4; es += 2)
                row(6, (uint64_t[]){
                           spans[i][0], spans[i][1], spans[i][2], counts[j], es,
                           axl_st_range_ok(spans[i][0], spans[i][1], spans[i][2], counts[j], es)});
    /* Tiling step: cursor, begin and size 0..5. Row: cursor, begin, size,
     * accepted, cursor after. */
    table("tileRows");
    for (uint64_t c = 0; c <= 5; c++)
        for (uint64_t b = 0; b <= 5; b++)
            for (uint64_t s = 0; s <= 5; s++) {
                uint64_t cur = c;
                uint64_t ok = axl_st_tile(&cur, b, s);
                row(5, (uint64_t[]){c, b, s, ok, cur});
            }
    printf("]}\n");
    return 0;
}
