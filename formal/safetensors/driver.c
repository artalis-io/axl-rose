/* Exports the safetensors bounds checks and loops of src/core/bounds.c (as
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
    /* Shape product: rank 0..4 over dimensions 0..3 (padded with 0 to four
     * dimensions; C reads only dims[0, rank)). Row: rank, d0..d3, accepted,
     * element count (0 when rejected). */
    table("shapeRows");
    for (uint32_t rank = 0; rank <= 4; rank++) {
        uint64_t total = 1;
        for (uint32_t i = 0; i < rank; i++)
            total *= 4;
        for (uint64_t k = 0; k < total; k++) {
            uint64_t d[4] = {0, 0, 0, 0}, x = k, elems = 0;
            for (uint32_t i = rank; i-- > 0; x /= 4)
                d[i] = x % 4;
            uint64_t ok = axl_st_shape(rank, d, &elems);
            row(7, (uint64_t[]){rank, d[0], d[1], d[2], d[3], ok, elems});
        }
    }
    /* At the uint64 limit: rank 2 over every pair of edge values, and rank 4
     * over dimensions whose products cross 2^64. */
    table("shapeEdgeRows");
    for (size_t i = 0; i < NEDGES; i++)
        for (size_t j = 0; j < NEDGES; j++) {
            uint64_t d[4] = {edges[i], edges[j], 0, 0}, elems = 0;
            uint64_t ok = axl_st_shape(2, d, &elems);
            row(7, (uint64_t[]){2, d[0], d[1], 0, 0, ok, elems});
        }
    static const uint64_t big[] = {1, 1ull << 16, (1ull << 16) + 1, M};
    for (uint64_t k = 0; k < 256; k++) {
        uint64_t d[4] = {big[k >> 6], big[(k >> 4) & 3], big[(k >> 2) & 3], big[k & 3]}, elems = 0;
        uint64_t ok = axl_st_shape(4, d, &elems);
        row(7, (uint64_t[]){4, d[0], d[1], d[2], d[3], ok, elems});
    }
    /* Tiling walk from cursor 0: 0..3 ranges with begins and sizes 0..2
     * (padded with 0 to three ranges). Row: n, b0, s0, b1, s1, b2, s2, index
     * where the walk stopped, cursor there. */
    table("tilesRows");
    for (size_t n = 0; n <= 3; n++) {
        uint64_t total = 1;
        for (size_t i = 0; i < 2 * n; i++)
            total *= 3;
        for (uint64_t k = 0; k < total; k++) {
            uint64_t v[6] = {0, 0, 0, 0, 0, 0}, x = k, cursor = 0;
            for (size_t i = 2 * n; i-- > 0; x /= 3)
                v[i] = x % 3;
            axl_st_range r[3];
            for (size_t i = 0; i < 3; i++)
                r[i] = (axl_st_range){v[2 * i], v[2 * i + 1], i};
            uint64_t stop = axl_st_tiles(r, n, &cursor);
            row(9, (uint64_t[]){n, v[0], v[1], v[2], v[3], v[4], v[5], stop, cursor});
        }
    }
    /* Two ranges at the uint64 limit, where the cursor would wrap. */
    table("tilesEdgeRows");
    static const uint64_t lim[] = {0, 1, M - 1, M};
    for (uint64_t k = 0; k < 256; k++) {
        uint64_t v[4] = {lim[k >> 6], lim[(k >> 4) & 3], lim[(k >> 2) & 3], lim[k & 3]}, cursor = 0;
        axl_st_range r[2] = {{v[0], v[1], 0}, {v[2], v[3], 1}};
        uint64_t stop = axl_st_tiles(r, 2, &cursor);
        row(9, (uint64_t[]){2, v[0], v[1], v[2], v[3], 0, 0, stop, cursor});
    }
    printf("]}\n");
    return 0;
}
