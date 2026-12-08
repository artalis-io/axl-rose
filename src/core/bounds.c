/*
 * Bounds checks of the safetensors and JSON parsers, as pure functions.
 * formal/safetensors and formal/json export them over finite domains and
 * prove their specifications in Lean (formal/README.md); keep them free of
 * side effects so the exported tables are the code the parsers run.
 * Copyright 2026 Artalis. Licensed under the Apache License, Version 2.0.
 */
#include "internal.h"

bool axl_u64_mul_ok(uint64_t a, uint64_t b) {
    return b == 0 || a <= UINT64_MAX / b;
}

bool axl_st_header_ok(uint64_t file_size, uint64_t header_length) {
    return file_size >= 8 && header_length >= 2 && header_length <= AXL_ST_MAX_HEADER &&
           header_length <= file_size - 8;
}

bool axl_st_range_ok(uint64_t begin, uint64_t end, uint64_t data_size, uint64_t elems,
                     uint64_t elem_size) {
    return begin <= end && end <= data_size && axl_u64_mul_ok(elems, elem_size) &&
           end - begin == elems * elem_size;
}

bool axl_st_tile(uint64_t *cursor, uint64_t begin, uint64_t size) {
    if (begin != *cursor)
        return false;
    *cursor += size;
    return true;
}

size_t axl_json_string_end(const unsigned char *s, size_t n) {
    size_t i = 0;
    while (i < n && s[i] != '"') {
        if (s[i] == '\\' && n - i > 1) /* skip the escaped byte, never past n */
            i++;
        i++;
    }
    return i;
}

size_t axl_utf8_valid(const unsigned char *p, size_t avail) {
    if (avail == 0)
        return 0;
    unsigned c = p[0];
    if (c < 0x80)
        return 1;
    size_t n;
    unsigned min;
    if (c >= 0xC2 && c <= 0xDF)
        n = 2, min = 0x80;
    else if (c >= 0xE0 && c <= 0xEF)
        n = 3, min = 0x800;
    else if (c >= 0xF0 && c <= 0xF4)
        n = 4, min = 0x10000;
    else
        return 0;
    if (avail < n)
        return 0;
    unsigned cp = c & (0x7F >> n);
    for (size_t i = 1; i < n; i++) {
        if ((p[i] & 0xC0) != 0x80)
            return 0;
        cp = (cp << 6) | (p[i] & 0x3F);
    }
    if (cp < min || cp > 0x10FFFF || (cp >= 0xD800 && cp <= 0xDFFF))
        return 0;
    return n;
}

size_t axl_utf8_put(unsigned char *o, uint32_t cp) {
    if (cp < 0x80)
        return o[0] = (unsigned char)cp, 1;
    if (cp < 0x800)
        return o[0] = (unsigned char)(0xC0 | cp >> 6), o[1] = (unsigned char)(0x80 | (cp & 63)), 2;
    if (cp < 0x10000)
        return o[0] = (unsigned char)(0xE0 | cp >> 12),
               o[1] = (unsigned char)(0x80 | ((cp >> 6) & 63)),
               o[2] = (unsigned char)(0x80 | (cp & 63)), 3;
    o[0] = (unsigned char)(0xF0 | cp >> 18);
    o[1] = (unsigned char)(0x80 | ((cp >> 12) & 63));
    o[2] = (unsigned char)(0x80 | ((cp >> 6) & 63));
    o[3] = (unsigned char)(0x80 | (cp & 63));
    return 4;
}
