/*
 * Helpers shared by the command-line clients.
 * Copyright 2026 Artalis. Licensed under the Apache License, Version 2.0.
 */
#ifndef AXL_CLI_UTIL_H
#define AXL_CLI_UTIL_H

#include <stdio.h>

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
