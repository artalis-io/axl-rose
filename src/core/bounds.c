/*
 * Bounds checks of the safetensors and JSON parsers, as pure functions.
 * formal/safetensors and formal/json export them over finite domains and
 * prove their specifications in Lean (formal/README.md); keep them free of
 * side effects so the exported tables are the code the parsers run.
 * Copyright 2026 Artalis. Licensed under the Apache License, Version 2.0.
 */
#include <string.h>

#include "internal.h"

bool xlm_u64_mul_ok(uint64_t a, uint64_t b) {
    return b == 0 || a <= UINT64_MAX / b;
}

bool xlm_st_header_ok(uint64_t file_size, uint64_t header_length) {
    return file_size >= 8 && header_length >= 2 && header_length <= XLM_ST_MAX_HEADER &&
           header_length <= file_size - 8;
}

bool xlm_st_range_ok(uint64_t begin, uint64_t end, uint64_t data_size, uint64_t elems,
                     uint64_t elem_size) {
    return begin <= end && end <= data_size && xlm_u64_mul_ok(elems, elem_size) &&
           end - begin == elems * elem_size;
}

bool xlm_st_tile(uint64_t *cursor, uint64_t begin, uint64_t size) {
    if (begin != *cursor)
        return false;
    *cursor += size;
    return true;
}

bool xlm_st_shape(uint32_t rank, const uint64_t *dims, uint64_t *elems) {
    uint64_t p = 1;
    for (uint32_t d = 0; d < rank; d++) {
        if (!xlm_u64_mul_ok(p, dims[d]))
            return false;
        p *= dims[d];
    }
    *elems = p;
    return true;
}

size_t xlm_st_tiles(const xlm_st_range *ranges, size_t n, uint64_t *cursor) {
    size_t i = 0;
    while (i < n && xlm_st_tile(cursor, ranges[i].begin, ranges[i].size))
        i++;
    return i;
}

size_t xlm_json_string_end(const unsigned char *s, size_t n) {
    size_t i = 0;
    while (i < n && s[i] != '"') {
        if (s[i] == '\\' && n - i > 1) /* skip the escaped byte, never past n */
            i++;
        i++;
    }
    return i;
}

size_t xlm_utf8_valid(const unsigned char *p, size_t avail) {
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

static int hex4(const unsigned char *p, unsigned *out) {
    unsigned v = 0;
    for (int i = 0; i < 4; i++) {
        unsigned c = p[i], d;
        if (c >= '0' && c <= '9')
            d = c - '0';
        else if (c >= 'a' && c <= 'f')
            d = c - 'a' + 10;
        else if (c >= 'A' && c <= 'F')
            d = c - 'A' + 10;
        else
            return 0;
        v = v << 4 | d;
    }
    *out = v;
    return 1;
}

int xlm_json_string_step(const unsigned char *p, size_t avail, unsigned char out[4],
                         size_t *consumed, size_t *produced) {
    unsigned c = p[0];
    if (c < 0x20)
        return XLM_JSON_STR_CONTROL;
    if (c != '\\') {
        size_t k = xlm_utf8_valid(p, avail);
        if (!k)
            return XLM_JSON_STR_BAD_UTF8;
        memcpy(out, p, k);
        *consumed = *produced = k;
        return XLM_JSON_STR_OK;
    }
    if (avail < 2)
        return XLM_JSON_STR_TRUNCATED_ESCAPE;
    static const char simple[] = "\"\\/bfnrt", value[] = "\"\\/\b\f\n\r\t";
    const char *e = p[1] ? strchr(simple, p[1]) : NULL;
    if (e) {
        out[0] = (unsigned char)value[e - simple];
        *consumed = 2, *produced = 1;
        return XLM_JSON_STR_OK;
    }
    if (p[1] != 'u')
        return XLM_JSON_STR_BAD_ESCAPE;
    unsigned cp, lo;
    if (avail < 6 || !hex4(p + 2, &cp))
        return XLM_JSON_STR_BAD_U;
    size_t used = 6;
    if (cp >= 0xDC00 && cp <= 0xDFFF)
        return XLM_JSON_STR_LOW_SURROGATE;
    if (cp >= 0xD800 && cp <= 0xDBFF) {
        if (avail < 12 || p[6] != '\\' || p[7] != 'u' || !hex4(p + 8, &lo) || lo < 0xDC00 ||
            lo > 0xDFFF)
            return XLM_JSON_STR_HIGH_SURROGATE;
        cp = 0x10000 + ((cp - 0xD800) << 10) + (lo - 0xDC00);
        used = 12;
    }
    *consumed = used;
    *produced = xlm_utf8_put(out, cp);
    return XLM_JSON_STR_OK;
}

size_t xlm_utf8_put(unsigned char *o, uint32_t cp) {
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

int xlm_json_number_next(int state, unsigned char c) {
    bool digit = c >= '0' && c <= '9', e = c == 'e' || c == 'E';
    switch (state) {
    case XLM_JSON_NUM_START:
        if (c == '-')
            return XLM_JSON_NUM_MINUS;
        return c == '0' ? XLM_JSON_NUM_ZERO : digit ? XLM_JSON_NUM_INT : XLM_JSON_NUM_STOP;
    case XLM_JSON_NUM_MINUS:
        return c == '0' ? XLM_JSON_NUM_ZERO : digit ? XLM_JSON_NUM_INT : XLM_JSON_NUM_STOP;
    case XLM_JSON_NUM_ZERO:
        return c == '.' ? XLM_JSON_NUM_DOT : e ? XLM_JSON_NUM_E : XLM_JSON_NUM_STOP;
    case XLM_JSON_NUM_INT:
        return digit      ? XLM_JSON_NUM_INT
               : c == '.' ? XLM_JSON_NUM_DOT
               : e        ? XLM_JSON_NUM_E
                          : XLM_JSON_NUM_STOP;
    case XLM_JSON_NUM_DOT:
        return digit ? XLM_JSON_NUM_FRAC : XLM_JSON_NUM_STOP;
    case XLM_JSON_NUM_FRAC:
        return digit ? XLM_JSON_NUM_FRAC : e ? XLM_JSON_NUM_E : XLM_JSON_NUM_STOP;
    case XLM_JSON_NUM_E:
        if (c == '+' || c == '-')
            return XLM_JSON_NUM_ESIGN;
        return digit ? XLM_JSON_NUM_EXP : XLM_JSON_NUM_STOP;
    case XLM_JSON_NUM_ESIGN:
    case XLM_JSON_NUM_EXP:
        return digit ? XLM_JSON_NUM_EXP : XLM_JSON_NUM_STOP;
    default:
        return XLM_JSON_NUM_STOP;
    }
}

int xlm_json_number_status(int state) {
    switch (state) {
    case XLM_JSON_NUM_ZERO:
    case XLM_JSON_NUM_INT:
    case XLM_JSON_NUM_FRAC:
    case XLM_JSON_NUM_EXP:
        return XLM_JSON_NUM_OK;
    case XLM_JSON_NUM_DOT:
        return XLM_JSON_NUM_BAD_FRACTION;
    case XLM_JSON_NUM_E:
    case XLM_JSON_NUM_ESIGN:
        return XLM_JSON_NUM_BAD_EXPONENT;
    default:
        return XLM_JSON_NUM_BAD_NUMBER;
    }
}

int xlm_json_number_scan(const unsigned char *p, size_t avail, size_t *len) {
    int state = XLM_JSON_NUM_START;
    size_t i = 0;
    for (; i < avail; i++) {
        int next = xlm_json_number_next(state, p[i]);
        if (next == XLM_JSON_NUM_STOP)
            break;
        state = next;
    }
    *len = i;
    return xlm_json_number_status(state);
}
