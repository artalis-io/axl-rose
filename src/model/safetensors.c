/*
 * Strict safetensors header validation.
 * Copyright 2026 Artalis. Licensed under the Apache License, Version 2.0.
 */
#include <stdlib.h>
#include <string.h>

#include "internal.h"

#define MAX_HEADER (4u << 20) /* real headers are ~40 KB; JSON costs ~20x in memory */

static int dtype_of(const axl_json *v, axl_dtype *d, uint64_t *elem) {
    if (axl_json_is_string(v, "F32"))
        return *d = AXL_DTYPE_F32, *elem = 4, 1;
    if (axl_json_is_string(v, "F16"))
        return *d = AXL_DTYPE_F16, *elem = 2, 1;
    if (axl_json_is_string(v, "BF16"))
        return *d = AXL_DTYPE_BF16, *elem = 2, 1;
    if (axl_json_is_string(v, "I32"))
        return *d = AXL_DTYPE_I32, *elem = 4, 1;
    return 0;
}

static int by_begin(const void *a, const void *b) {
    const axl_tensor *x = a, *y = b;
    const uint8_t *p = x->data, *q = y->data;
    if (p != q)
        return (p > q) - (p < q);
    /* Zero-size tensors share a begin with their successor: order them first,
     * so the tiling check does not depend on the header's member order. */
    return (x->size > y->size) - (x->size < y->size);
}

axl_status axl_safetensors_parse(axl_arena *arena, const axl_mapping *file, axl_safetensors *out) {
    *out = (axl_safetensors){0};
    if (file->size < 8)
        return axl_fail(AXL_ERROR_MODEL, "safetensors: file too small");
    uint64_t hlen = 0;
    for (int i = 7; i >= 0; i--)
        hlen = hlen << 8 | file->data[i];
    if (hlen < 2 || hlen > MAX_HEADER || hlen > file->size - 8)
        return axl_fail(AXL_ERROR_MODEL, "safetensors: header length %llu out of range",
                        (unsigned long long)hlen);
    axl_json *root;
    axl_status s = axl_json_parse(arena, (const char *)file->data + 8, (size_t)hlen,
                                  "safetensors header", &root);
    if (s)
        return s;
    if (root->kind != AXL_JSON_OBJECT)
        return axl_fail(AXL_ERROR_MODEL, "safetensors: header is not an object");

    const uint8_t *base = file->data + 8 + hlen;
    uint64_t data_size = file->size - 8 - hlen;
    size_t n = root->u.object.count;
    axl_tensor *t = axl_arena_alloc(arena, (n ? n : 1) * sizeof *t, _Alignof(axl_tensor));
    if (!t)
        return axl_fail(AXL_ERROR_OUT_OF_MEMORY, "safetensors: out of memory");
    size_t count = 0;
    for (size_t i = 0; i < n; i++) {
        const axl_json_member *m = &root->u.object.members[i];
        if (m->key_length == 12 && !memcmp(m->key, "__metadata__", 12)) {
            if (m->value->kind != AXL_JSON_OBJECT)
                return axl_fail(AXL_ERROR_MODEL, "safetensors: __metadata__ is not an object");
            for (size_t k = 0; k < m->value->u.object.count; k++)
                if (m->value->u.object.members[k].value->kind != AXL_JSON_STRING)
                    return axl_fail(AXL_ERROR_MODEL,
                                    "safetensors: __metadata__ values must be strings");
            out->metadata = m->value;
            continue;
        }
        if (m->key_length == 0 || memchr(m->key, 0, m->key_length))
            return axl_fail(AXL_ERROR_MODEL, "safetensors: invalid tensor name");
        const axl_json *dt = axl_json_get(m->value, "dtype"), *sh = axl_json_get(m->value, "shape"),
                       *off = axl_json_get(m->value, "data_offsets");
        if (!dt || !sh || !off || m->value->u.object.count != 3 || sh->kind != AXL_JSON_ARRAY ||
            off->kind != AXL_JSON_ARRAY || off->u.array.count != 2)
            return axl_fail(AXL_ERROR_MODEL, "safetensors: malformed entry for %.*s",
                            (int)m->key_length, m->key);
        axl_tensor *x = &t[count];
        uint64_t elem;
        if (!dtype_of(dt, &x->dtype, &elem))
            return axl_fail(AXL_ERROR_MODEL, "safetensors: unsupported dtype for %.*s",
                            (int)m->key_length, m->key);
        if (sh->u.array.count > 4)
            return axl_fail(AXL_ERROR_MODEL, "safetensors: rank > 4 for %.*s", (int)m->key_length,
                            m->key);
        x->rank = (uint32_t)sh->u.array.count;
        uint64_t elems = 1;
        for (uint32_t d = 0; d < x->rank; d++) {
            uint64_t dim;
            if (!axl_json_u64(sh->u.array.items[d], &dim) || (dim && elems > UINT64_MAX / dim))
                return axl_fail(AXL_ERROR_MODEL, "safetensors: bad shape for %.*s",
                                (int)m->key_length, m->key);
            x->shape[d] = dim;
            elems *= dim;
        }
        uint64_t b, e;
        if (!axl_json_u64(off->u.array.items[0], &b) || !axl_json_u64(off->u.array.items[1], &e) ||
            b > e || e > data_size || elems > UINT64_MAX / elem || e - b != elems * elem)
            return axl_fail(AXL_ERROR_MODEL, "safetensors: bad data_offsets for %.*s",
                            (int)m->key_length, m->key);
        if (((uintptr_t)(base + b)) % elem)
            return axl_fail(AXL_ERROR_MODEL, "safetensors: misaligned tensor %.*s",
                            (int)m->key_length, m->key);
        x->name = m->key;
        x->data = base + b;
        x->size = e - b;
        count++;
    }
    /* Ranges must tile the data section exactly: no gaps, overlaps or trailing bytes. */
    axl_tensor *sorted = axl_calloc(arena->alloc, count ? count : 1, sizeof *sorted);
    if (!sorted)
        return axl_fail(AXL_ERROR_OUT_OF_MEMORY, "safetensors: out of memory");
    memcpy(sorted, t, count * sizeof *t);
    qsort(sorted, count, sizeof *sorted, by_begin);
    const uint8_t *cursor = base;
    for (size_t i = 0; i < count; i++) {
        if ((const uint8_t *)sorted[i].data != cursor) {
            /* Format before releasing: the message reads sorted[i]. */
            axl_status st =
                axl_fail(AXL_ERROR_MODEL, "safetensors: tensor data has gaps or overlaps near %s",
                         sorted[i].name);
            axl_free(arena->alloc, sorted);
            return st;
        }
        cursor += sorted[i].size;
    }
    axl_free(arena->alloc, sorted);
    if ((uint64_t)(cursor - base) != data_size)
        return axl_fail(AXL_ERROR_MODEL, "safetensors: %llu trailing bytes after tensor data",
                        (unsigned long long)(data_size - (uint64_t)(cursor - base)));
    out->tensors = t;
    out->count = count;
    return AXL_OK;
}

const axl_tensor *axl_safetensors_find(const axl_safetensors *st, const char *name) {
    size_t n = strlen(name);
    for (size_t i = 0; i < st->count; i++)
        if (!strncmp(st->tensors[i].name, name, n) && st->tensors[i].name[n] == 0)
            return &st->tensors[i];
    return NULL;
}
