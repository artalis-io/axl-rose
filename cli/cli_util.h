/*
 * Helpers shared by the command-line clients.
 * Copyright 2026 Artalis. Licensed under the Apache License, Version 2.0.
 */
#ifndef XLM_CLI_UTIL_H
#define XLM_CLI_UTIL_H

#include <stdio.h>
#include <string.h>

#include "xlm.h"

/* Writes s[0, n) as a JSON string: quotes, backslashes and control bytes
 * (including NUL) escaped; other bytes (valid UTF-8 from the input) copied. */
static inline void json_escape(FILE *f, const char *s, size_t n) {
    fputc('"', f);
    for (size_t i = 0; i < n; i++) {
        unsigned char c = (unsigned char)s[i];
        if (c == '"' || c == '\\')
            fprintf(f, "\\%c", c);
        else if (c < 0x20)
            fprintf(f, "\\u%04x", c);
        else
            fputc(c, f);
    }
    fputc('"', f);
}

/* The next line of a JSONL input: *line counts every line, blank ones
 * included, so messages name the right one. Returns 1 with the line in
 * [*text, *text + *len), 0 at the end, -1 for a line longer than max (a
 * record's JSON is parsed whole, at about 20 bytes of memory per byte, so
 * the length is checked first). Blank lines are skipped. */
static inline int next_line(const char **p, const char *end, size_t max, size_t *line,
                            const char **text, size_t *len) {
    while (*p < end) {
        const char *nl = memchr(*p, '\n', (size_t)(end - *p));
        size_t n = nl ? (size_t)(nl - *p) : (size_t)(end - *p);
        *text = *p;
        *len = n;
        *p = nl ? nl + 1 : end;
        ++*line;
        if (n > max)
            return -1;
        if (n)
            return 1;
    }
    return 0;
}

/* Longest input line accepted: each text at most XLM_MAX_TEXT_BYTES, which
 * JSON escaping (\u0001) can make six times longer, plus 64 KiB for the
 * rest of the record. */
#define CLI_MAX_LINE(texts) ((size_t)(texts) * 6u * XLM_MAX_TEXT_BYTES + (64u << 10))

/* Closes an output stream; nonzero (after a message) if any write failed. */
static inline int close_output(FILE *f, const char *what) {
    int bad = ferror(f);
    if (fclose(f) || bad) {
        fprintf(stderr, "error writing %s\n", what);
        return 1;
    }
    return 0;
}

#endif
