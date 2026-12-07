/* Exports src/core/plan.c budget arithmetic over finite domains as JSON for
 * formal/budget/Budget.lean (tools/formal.py regenerates BudgetData.lean). */
#include <stdio.h>

#include "internal.h"

static int first_row;

static void row_begin(const char *name) {
    printf("%s\"%s\":[", first_row ? "" : ",", name);
    first_row = 0;
}

int main(void) {
    first_row = 1;
    printf("{");
    /* Longest-first pair truncation: lengths 0..9, content budget 0..11. */
    row_begin("truncation");
    int sep = 0;
    for (size_t n1 = 0; n1 <= 9; n1++)
        for (size_t n2 = 0; n2 <= 9; n2++)
            for (size_t m = 0; m <= 11; m++) {
                size_t k1, k2;
                axl_pair_truncation(n1, n2, m, &k1, &k2);
                printf("%s[%zu,%zu,%zu,%zu,%zu]", sep++ ? "," : "", n1, n2, m, k1, k2);
            }
    printf("]");
    /* Rerank defaults: session maxima around both caps, given or zero limits. */
    row_begin("defaults");
    sep = 0;
    static const size_t sessions[] = {2,   3,   5,   6,    7,    8,    64,   250,  260,
                                      261, 262, 300, 1000, 1023, 1024, 1025, 2048, 8192};
    static const unsigned given[][2] = {{0, 0}, {0, 7}, {64, 0}, {64, 59}, {6, 0}, {1024, 0}};
    for (size_t i = 0; i < sizeof sessions / sizeof *sessions; i++)
        for (size_t g = 0; g < sizeof given / sizeof *given; g++) {
            uint32_t mt = given[g][0], mq = given[g][1];
            axl_rerank_defaults(sessions[i], &mt, &mq);
            printf("%s[%zu,%u,%u,%u,%u]", sep++ ? "," : "", sessions[i], given[g][0], given[g][1],
                   mt, mq);
        }
    printf("]");
    /* Packed batches: every sequence of up to three counts in 1..3, budget 1..5,
     * every start. Row: budget, first, length, counts (padded with 0), result. */
    row_begin("packing");
    sep = 0;
    for (size_t len = 0; len <= 3; len++) {
        size_t total = 1;
        for (size_t k = 0; k < len; k++)
            total *= 3;
        for (size_t code = 0; code < total; code++) {
            size_t c[3] = {0, 0, 0}, x = code;
            for (size_t k = 0; k < len; k++, x /= 3)
                c[k] = 1 + x % 3;
            for (size_t budget = 1; budget <= 5; budget++)
                for (size_t first = 0; first <= len; first++)
                    printf("%s[%zu,%zu,%zu,%zu,%zu,%zu,%zu]", sep++ ? "," : "", budget, first, len,
                           c[0], c[1], c[2], axl_pack_batch(c, sizeof *c, len, first, budget));
        }
    }
    printf("]}\n");
    return 0;
}
