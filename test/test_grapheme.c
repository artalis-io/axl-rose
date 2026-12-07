/*
 * Grapheme segmentation tests: the Unicode 17.0.0 GraphemeBreakTest.txt
 * conformance suite (100% required) plus targeted cases.
 *
 *   test_grapheme [path/to/GraphemeBreakTest.txt]
 *
 * Default path: test/data/GraphemeBreakTest.txt (run from the repository root).
 */
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#include "internal.h"

static int failures;

enum { MAX_CP = 64 };

static size_t encode(uint32_t c, uint8_t *out) {
    if (c < 0x80) {
        out[0] = (uint8_t)c;
        return 1;
    }
    if (c < 0x800) {
        out[0] = (uint8_t)(0xC0 | (c >> 6));
        out[1] = (uint8_t)(0x80 | (c & 0x3F));
        return 2;
    }
    if (c < 0x10000) {
        out[0] = (uint8_t)(0xE0 | (c >> 12));
        out[1] = (uint8_t)(0x80 | ((c >> 6) & 0x3F));
        out[2] = (uint8_t)(0x80 | (c & 0x3F));
        return 3;
    }
    out[0] = (uint8_t)(0xF0 | (c >> 18));
    out[1] = (uint8_t)(0x80 | ((c >> 12) & 0x3F));
    out[2] = (uint8_t)(0x80 | ((c >> 6) & 0x3F));
    out[3] = (uint8_t)(0x80 | (c & 0x3F));
    return 4;
}

/* Runs one case in GraphemeBreakTest notation ("÷ 0061 × 0308 ÷ ...").
 * Returns 1 on agreement, 0 on mismatch, -1 on a malformed line. */
static int run_case(const char *spec, const char *where) {
    uint8_t text[MAX_CP * 4];
    bool expect[MAX_CP * 4 + 1], got[MAX_CP * 4 + 1];
    size_t len = 0;
    memset(expect, 0, sizeof expect);
    memset(got, 0, sizeof got);
    const char *p = spec;
    size_t ncp = 0;
    for (;;) {
        while (*p == ' ' || *p == '\t')
            p++;
        if (strncmp(p, "\xC3\xB7", 2) == 0) { /* ÷ */
            expect[len] = true;
            p += 2;
        } else if (strncmp(p, "\xC3\x97", 2) == 0) { /* × */
            p += 2;
        } else {
            return -1;
        }
        while (*p == ' ' || *p == '\t')
            p++;
        if (*p == '\0' || *p == '#' || *p == '\n' || *p == '\r')
            break;
        char *end;
        unsigned long c = strtoul(p, &end, 16);
        if (end == p || c > 0x10FFFF || (c >= 0xD800 && c <= 0xDFFF) || ++ncp > MAX_CP)
            return -1;
        len += encode((uint32_t)c, text + len);
        p = end;
    }
    if (len == 0 || !expect[0] || !expect[len])
        return -1;
    size_t pos = 0;
    got[0] = true;
    while (pos < len) {
        size_t next = axl_grapheme_next(text, len, pos);
        if (next <= pos || next > len) {
            fprintf(stderr, "%s: no progress at %zu: %s\n", where, pos, spec);
            return 0;
        }
        got[next] = true;
        pos = next;
    }
    if (memcmp(expect, got, len + 1) != 0) {
        fprintf(stderr, "%s: mismatch: %s\n  got boundaries at bytes:", where, spec);
        for (size_t i = 0; i <= len; i++)
            if (got[i])
                fprintf(stderr, " %zu", i);
        fprintf(stderr, "\n");
        return 0;
    }
    return 1;
}

static void conformance(const char *path) {
    FILE *f = fopen(path, "rb");
    if (!f) {
        fprintf(stderr, "cannot open %s\n", path);
        failures++;
        return;
    }
    char line[4096], where[64];
    unsigned lineno = 0, total = 0, passed = 0;
    while (fgets(line, sizeof line, f)) {
        lineno++;
        if (line[0] == '#' || line[0] == '\n' || line[0] == '\r')
            continue;
        snprintf(where, sizeof where, "%s:%u", path, lineno);
        int r = run_case(line, where);
        if (r < 0) {
            fprintf(stderr, "%s: malformed line\n", where);
            failures++;
            continue;
        }
        total++;
        if (r)
            passed++;
        else
            failures++;
    }
    fclose(f);
    printf("GraphemeBreakTest: %u/%u\n", passed, total);
    if (total == 0)
        failures++;
}

static void targeted(void) {
    static const char *const cases[] = {
        /* Hungarian, precomposed: ő ű á */
        "÷ 0151 ÷ 0171 ÷ 00E1 ÷",
        /* decomposed: o+U+030B, u+U+030B, a+U+0301 */
        "÷ 006F × 030B ÷ 0075 × 030B ÷ 0061 × 0301 ÷",
        /* "árvíztűrő" mixed precomposed/decomposed */
        "÷ 0061 × 0301 ÷ 0072 ÷ 0076 ÷ 0069 × 0301 ÷ 007A ÷ 0074 ÷ 0171 ÷ 0072 ÷ 006F × 030B ÷",
        /* "Ő" decomposed followed by space */
        "÷ 004F × 030B ÷ 0020 ÷",
        /* emoji ZWJ family */
        "÷ 1F468 × 200D × 1F469 × 200D × 1F467 × 200D × 1F466 ÷",
        /* woman scientist, medium skin tone */
        "÷ 1F469 × 1F3FD × 200D × 1F52C ÷",
        /* rainbow flag: white flag VS16 ZWJ rainbow */
        "÷ 1F3F3 × FE0F × 200D × 1F308 ÷",
        /* ZWJ after a non-pictographic: no GB11 */
        "÷ 0061 × 200D ÷ 1F469 ÷",
        /* two ZWJ: Extend* excludes ZWJ */
        "÷ 1F468 × 200D × 200D ÷ 1F469 ÷",
        /* adjacent pictographs without ZWJ */
        "÷ 1F352 ÷ 1F951 ÷",
        /* flags: HU US + lone RI */
        "÷ 1F1ED × 1F1FA ÷ 1F1FA × 1F1F8 ÷ 1F1E6 ÷",
        "÷ 0061 ÷ 1F1ED × 1F1FA ÷ 1F1E6 × 1F1E7 ÷ 1F1E8 ÷ 0062 ÷",
        "÷ 1F1E6 × 1F1E7 ÷ 1F1E8 × 1F1E9 ÷ 1F1EA × 1F1EB ÷ 1F1EC ÷",
        /* Devanagari: हिन्दी, क्षि, क्‍ष (ZWJ) */
        "÷ 0939 × 093F ÷ 0928 × 094D × 0926 × 0940 ÷",
        "÷ 0915 × 094D × 0937 × 093F ÷",
        "÷ 0915 × 094D × 200D × 0937 ÷",
        "÷ 0915 × 093C × 094D × 0937 ÷",
        /* Devanagari: linker without a preceding consonant */
        "÷ 0061 × 094D ÷ 0915 ÷",
        "÷ 094D ÷ 0915 ÷",
        "÷ 0915 × 094D × 094D × 0937 × 094D × 0924 ÷",
        /* Bengali: ক্ষ, স্ত্র */
        "÷ 0995 × 09CD × 09B7 ÷",
        "÷ 09B8 × 09CD × 09A4 × 09CD × 09B0 ÷",
        /* consonant + virama across a control: no GB9c */
        "÷ 0915 × 094D ÷ 000A ÷ 0915 ÷",
        /* Hangul syllables and jamo */
        "÷ D55C ÷ AD6D ÷",
        "÷ 1112 × 1161 × 11AB ÷ 1100 × 116E × 11A8 ÷",
        "÷ AC00 × 11A8 ÷ AC01 ÷ 1161 ÷",
        "÷ 1100 × AC00 × 11A8 × 11A8 ÷",
        /* CR LF */
        "÷ 0061 ÷ 000D × 000A ÷ 0062 ÷",
        "÷ 000A ÷ 000D ÷",
        "÷ 000D ÷ 000D × 000A ÷ 000A ÷",
        /* combining marks after controls and at start of text */
        "÷ 000A ÷ 0301 ÷",
        "÷ 0009 ÷ 0301 × 0301 ÷ 0061 ÷",
        "÷ 000D × 000A ÷ 0308 ÷",
        "÷ 0301 × 0301 ÷ 0061 ÷",
        "÷ 007F ÷ 0301 ÷",
        /* Prepend and SpacingMark (GB9a, GB9b) */
        "÷ 0600 × 0661 ÷",
        "÷ 0061 × 0903 ÷",
        "÷ 0600 ÷ 000A ÷",
    };
    for (size_t i = 0; i < sizeof cases / sizeof cases[0]; i++) {
        char where[32];
        snprintf(where, sizeof where, "targeted[%zu]", i);
        if (run_case(cases[i], where) != 1)
            failures++;
    }

    /* Long Regional Indicator run: pairs from the start. */
    uint8_t text[4 * 101];
    size_t len = 0;
    for (int i = 0; i < 101; i++)
        len += encode(0x1F1E6 + (uint32_t)(i % 26), text + len);
    size_t pos = 0, n = 0;
    while (pos < len) {
        size_t next = axl_grapheme_next(text, len, pos);
        if (next != (pos + 8 < len ? pos + 8 : len))
            failures++;
        pos = next;
        n++;
    }
    if (n != 51)
        failures++;
    printf("targeted: %zu cases + RI run\n", sizeof cases / sizeof cases[0]);
}

int main(int argc, char **argv) {
    conformance(argc > 1 ? argv[1] : "test/data/GraphemeBreakTest.txt");
    targeted();
    if (failures) {
        fprintf(stderr, "test_grapheme: %d failure(s)\n", failures);
        return 1;
    }
    printf("test_grapheme: ok\n");
    return 0;
}
