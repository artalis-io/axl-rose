/* Exports the JSON parser's bounds checks of src/core/bounds.c (as
 * src/core/json.c calls them) and axl_mul_overflow (src/core/foundation.c)
 * as JSON for formal/json/Json.lean (tools/formal.py regenerates
 * JsonData.lean). The UTF-8 tables summarise exhaustive scans: every byte
 * string of 1 to 4 bytes is decoded, so the summary rows are exact. The
 * number grammar's transition function is exported for every state and byte. */
#include <inttypes.h>
#include <stdio.h>
#include <string.h>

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

int main(void) {
    printf("{");
    /* Closing-quote scan: every string of length 0..6 over '"', '\\' and 'a'.
     * Row: length, six bytes (0 past the end), result. */
    table("stringEndRows");
    static const unsigned char alphabet[] = {'"', '\\', 'a'};
    for (size_t len = 0; len <= 6; len++) {
        size_t total = 1;
        for (size_t k = 0; k < len; k++)
            total *= 3;
        for (size_t code = 0; code < total; code++) {
            unsigned char s[6] = {0};
            size_t x = code;
            for (size_t k = 0; k < len; k++, x /= 3)
                s[k] = alphabet[x % 3];
            /* An exact-size copy, so a scan past the end would read outside it. */
            unsigned char exact[6];
            memcpy(exact, s, len);
            row(8, (uint64_t[]){len, s[0], s[1], s[2], s[3], s[4], s[5],
                                axl_json_string_end(exact, len)});
        }
    }
    /* UTF-8 validation, per lead byte: sequence length n (0 rejected, 1 ASCII)
     * and the accepted range [lo, hi] of the second byte, found by scanning
     * every second byte with valid continuation bytes after it. */
    table("utf8LeadRows");
    unsigned n_of[256], lo_of[256], hi_of[256];
    for (unsigned b0 = 0; b0 < 256; b0++) {
        unsigned n = 0, lo = 0, hi = 0;
        for (unsigned b1 = 0; b1 < 256; b1++) {
            unsigned char p[4] = {(unsigned char)b0, (unsigned char)b1, 0x80, 0x80};
            size_t r = axl_utf8_valid(p, 4);
            if (r >= 2) {
                if (!n)
                    lo = b1;
                n = (unsigned)r;
                hi = b1;
            } else if (r == 1)
                n = 1;
        }
        n_of[b0] = n, lo_of[b0] = lo, hi_of[b0] = hi;
        row(4, (uint64_t[]){b0, n, lo, hi});
    }
    /* Exhaustive agreement with those rows: for every 4-byte input, the
     * result is n exactly when the second byte is in [lo, hi] and the bytes
     * after it are continuation bytes; and for 1..3 available bytes (every
     * prefix, with continuation or zero bytes after it) the result is that
     * prediction if n fits, else 0. Row: available bytes, mismatches, largest
     * result. */
    table("utf8ScanRows");
    for (unsigned avail = 1; avail <= 4; avail++) {
        uint64_t mismatches = 0, largest = 0;
        uint64_t space = 1ull << (8 * avail);
        for (uint64_t code = 0; code < space; code++)
            for (unsigned tail = 0; tail < (avail < 4 ? 2u : 1u); tail++) {
                unsigned char p[4];
                for (unsigned k = 0; k < 4; k++)
                    p[k] = k < avail ? (unsigned char)(code >> (8 * k)) : (tail ? 0x80 : 0x00);
                unsigned b0 = p[0], n = n_of[b0], want = 0;
                if (n == 1)
                    want = 1;
                else if (n >= 2 && n <= avail && p[1] >= lo_of[b0] && p[1] <= hi_of[b0]) {
                    want = n;
                    for (unsigned k = 2; k < n; k++)
                        if ((p[k] & 0xC0) != 0x80)
                            want = 0;
                }
                size_t got = axl_utf8_valid(p, avail);
                mismatches += got != want;
                if (got > largest)
                    largest = got;
            }
        row(3, (uint64_t[]){avail, mismatches, largest});
    }
    /* UTF-8 encoding, run-length summary over every code point 0..0x10FFFF:
     * [first, last + 1, length written, encoding decodes back to that length]. */
    table("utf8PutRows");
    uint64_t start = 0, run_len = 0, run_ok = 0;
    for (uint64_t cp = 0; cp <= 0x110000; cp++) {
        uint64_t len = 0, ok = 0;
        if (cp < 0x110000) {
            unsigned char o[4];
            len = axl_utf8_put(o, (uint32_t)cp);
            ok = axl_utf8_valid(o, len) == len;
        }
        if (cp == 0 || cp == 0x110000 || len != run_len || ok != run_ok) {
            if (cp)
                row(4, (uint64_t[]){start, cp, run_len, run_ok});
            start = cp, run_len = len, run_ok = ok;
        }
    }
    /* One decoding step of parse_string_raw (axl_json_string_step), over five
     * input families; the 12-byte buffer is padded with '0' (a hex digit) and
     * 0x80 continuation bytes, so a missing avail check would show as a step
     * that consumes more than avail. Row: avail, bytes 0..7 and 8..11 as
     * little-endian numbers, status, consumed, produced (0, 0 on error). */
    table("stringStepRows");
    {
        static const unsigned char cont[3] = {0x80, '"', '\\'};
        static const unsigned char leads[6] = {0x41, 0xC3, 0xE2, 0xED, 0xF0, 0xF4};
        static const unsigned char hexes[5] = {'0', 'D', 'C', 'F', 'g'};
        static const char *highs[2] = {"D800", "DBFF"};
        static const char *mids[3] = {"\\u", "\\\"", "\"u"};
        static const char *lows[8] = {"DC00", "DFFF", "DBFF",  "0041",
                                      "D800", "g000", "DC0\"", "E000"};
#define STEP_ROW(avail, bytes)                                                                     \
    do {                                                                                           \
        unsigned char out_[4] = {0};                                                               \
        size_t used_ = 0, made_ = 0;                                                               \
        int st_ = axl_json_string_step(bytes, avail, out_, &used_, &made_);                        \
        uint64_t r_[6] = {avail, 0, 0, (uint64_t)st_, st_ ? 0 : used_, st_ ? 0 : made_};           \
        for (int k_ = 11; k_ >= 0; k_--)                                                           \
            r_[k_ < 8 ? 1 : 2] = r_[k_ < 8 ? 1 : 2] << 8 | (bytes)[k_];                            \
        row(6, r_);                                                                                \
    } while (0)
        unsigned char b[12];
        /* A: every first byte but the quote, then continuation bytes. */
        for (unsigned b0 = 0; b0 < 256; b0++) {
            if (b0 == '"')
                continue;
            memset(b, '0', 12), b[0] = (unsigned char)b0, b[1] = b[2] = b[3] = 0x80;
            STEP_ROW(4, b);
        }
        /* B: multibyte leads, 1..4 bytes available, continuations or ASCII after. */
        for (int l = 0; l < 6; l++)
            for (size_t avail = 1; avail <= 4; avail++)
                for (int code = 0; code < 27; code++) {
                    memset(b, '0', 12), b[0] = leads[l];
                    b[1] = cont[code % 3], b[2] = cont[code / 3 % 3], b[3] = cont[code / 9];
                    STEP_ROW(avail, b);
                }
        /* C: a backslash alone, and a backslash before every byte. */
        memset(b, '0', 12), b[0] = '\\', b[1] = 'n';
        STEP_ROW(1, b);
        for (unsigned b1 = 0; b1 < 256; b1++) {
            memset(b, '0', 12), b[0] = '\\', b[1] = (unsigned char)b1;
            STEP_ROW(2, b);
        }
        /* D: \uXXXX over hex and non-hex digits; truncated after 2..5 bytes. */
        for (int code = 0; code < 5 * 5 * 5 * 5; code++) {
            memset(b, '0', 12), b[0] = '\\', b[1] = 'u';
            for (int k = 0, x = code; k < 4; k++, x /= 5)
                b[2 + k] = hexes[x % 5];
            STEP_ROW(6, b);
        }
        for (size_t avail = 2; avail <= 5; avail++) {
            memset(b, '0', 12), b[0] = '\\', b[1] = 'u';
            STEP_ROW(avail, b);
        }
        /* E: a high surrogate, then a second escape or not, whole or truncated. */
        for (int h = 0; h < 2; h++)
            for (size_t avail = 11; avail <= 12; avail++)
                for (int m = 0; m < 3; m++)
                    for (int l = 0; l < 8; l++) {
                        b[0] = '\\', b[1] = 'u';
                        memcpy(b + 2, highs[h], 4);
                        memcpy(b + 6, mids[m], 2);
                        memcpy(b + 8, lows[l], 4);
                        STEP_ROW(avail, b);
                    }
#undef STEP_ROW
    }
    /* The number grammar's transition function (axl_json_number_next),
     * exhaustively: one row per state, the next state for every byte. */
    table("numNextRows");
    for (int st = AXL_JSON_NUM_START; st < AXL_JSON_NUM_STOP; st++) {
        uint64_t v[256];
        for (unsigned c = 0; c < 256; c++)
            v[c] = (uint64_t)axl_json_number_next(st, (unsigned char)c);
        row(256, v);
    }
    /* Status of the scan ending in each state (axl_json_number_status). */
    table("numStatusRows");
    for (int st = AXL_JSON_NUM_START; st <= AXL_JSON_NUM_STOP; st++)
        row(2, (uint64_t[]){(uint64_t)st, (uint64_t)axl_json_number_status(st)});
    /* The scan loop (axl_json_number_scan) over every input of 0..4 bytes
     * from "-07.e+x"; the 8-byte buffer is padded with '1', a digit, so a
     * scan past avail would show as a longer number. Row: avail, bytes 0..7
     * as a little-endian number, status, length. */
    table("numScanRows");
    {
        static const unsigned char digits7[7] = {'-', '0', '7', '.', 'e', '+', 'x'};
        for (size_t avail = 0; avail <= 4; avail++) {
            size_t total = 1;
            for (size_t k = 0; k < avail; k++)
                total *= 7;
            for (size_t code = 0; code < total; code++) {
                unsigned char b[8];
                memset(b, '1', sizeof b);
                size_t x = code, len = 0;
                for (size_t k = 0; k < avail; k++, x /= 7)
                    b[k] = digits7[x % 7];
                int st = axl_json_number_scan(b, avail, &len);
                uint64_t packed = 0;
                for (int k = 7; k >= 0; k--)
                    packed = packed << 8 | b[k];
                row(4, (uint64_t[]){avail, packed, (uint64_t)st, len});
            }
        }
    }
    /* axl_mul_overflow (size_t): small values and edges at SIZE_MAX. Row:
     * a, b, overflow, product when not overflowing (else 0). */
    table("mulOverflowRows");
    static const uint64_t edges[] = {0,
                                     1,
                                     2,
                                     3,
                                     15,
                                     16,
                                     4294967295u,
                                     4294967296u,
                                     SIZE_MAX / 16,
                                     SIZE_MAX / 16 + 1,
                                     SIZE_MAX / 2,
                                     SIZE_MAX / 2 + 1,
                                     SIZE_MAX - 1,
                                     SIZE_MAX};
    for (size_t i = 0; i < sizeof edges / sizeof *edges; i++)
        for (size_t j = 0; j < sizeof edges / sizeof *edges; j++) {
            size_t out = 0;
            bool over = axl_mul_overflow((size_t)edges[i], (size_t)edges[j], &out);
            row(4, (uint64_t[]){edges[i], edges[j], over, over ? 0 : out});
        }
    table("sizeBitsRows");
    row(1, (uint64_t[]){8 * sizeof(size_t)});
    printf("]}\n");
    return 0;
}
