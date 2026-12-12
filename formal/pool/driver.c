/* Exports the thread-pool chunk arithmetic of src/core/plan.c (as pool_for and
 * pool_work use it) over a finite domain, for formal/pool/Pool.lean. Row: n,
 * threads, chunk, claims, covered, longest claim, shortest claim, contiguous. */
#include <stdio.h>

#include "internal.h"

int main(void) {
    printf("{\"chunks\":[");
    int sep = 0;
    for (size_t threads = 1; threads <= 9; threads++)
        for (size_t n = 1; n <= 160; n++) {
            size_t chunk = xlm_pool_chunk(n, threads), next = 0, claims = 0, covered = 0;
            size_t longest = 0, shortest = (size_t)-1, contiguous = 1;
            while (next < n) {
                size_t e = xlm_pool_claim_end(next, n, chunk);
                if (e <= next)
                    contiguous = 0, e = n;
                size_t len = e - next;
                covered += len;
                claims++;
                if (len > longest)
                    longest = len;
                if (len < shortest)
                    shortest = len;
                next = e;
            }
            printf("%s[%zu,%zu,%zu,%zu,%zu,%zu,%zu,%zu]", sep++ ? "," : "", n, threads, chunk,
                   claims, covered, longest, shortest, (size_t)(contiguous && next == n));
        }
    printf("]}\n");
    return 0;
}
