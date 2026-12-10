/*
 * Strict safetensors header validation.
 * Copyright 2026 Artalis. Licensed under the Apache License, Version 2.0.
 */
#include <stdlib.h>
#include <string.h>

#include "internal.h"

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
    const axl_st_range *x = a, *y = b;
    if (x->begin != y->begin)
        return (x->begin > y->begin) - (x->begin < y->begin);
    /* Zero-size tensors share a begin with their successor: order them first,
     * so the tiling check does not depend on the header's member order. */
    return (x->size > y->size) - (x->size < y->size);
}

/* One tensor entry m of the header, against the data section [base, base +
 * data_size): its dtype, shape and data_offsets. On success fills *x and *r,
 * the entry's byte range, as tensor index. */
static axl_status tensor_entry(const axl_json_member *m, const uint8_t *base, uint64_t data_size,
                               size_t index, axl_tensor *x, axl_st_range *r) {
    const axl_json *dt = axl_json_get(m->value, "dtype"), *sh = axl_json_get(m->value, "shape"),
                   *off = axl_json_get(m->value, "data_offsets");
    if (!dt || !sh || !off || m->value->u.object.count != 3 || sh->kind != AXL_JSON_ARRAY ||
        off->kind != AXL_JSON_ARRAY || off->u.array.count != 2)
        return axl_fail(AXL_ERROR_MODEL, "safetensors: malformed entry for %.*s",
                        (int)m->key_length, m->key);
    uint64_t elem;
    if (!dtype_of(dt, &x->dtype, &elem))
        return axl_fail(AXL_ERROR_MODEL, "safetensors: unsupported dtype for %.*s",
                        (int)m->key_length, m->key);
    if (sh->u.array.count > 4)
        return axl_fail(AXL_ERROR_MODEL, "safetensors: rank > 4 for %.*s", (int)m->key_length,
                        m->key);
    x->rank = (uint32_t)sh->u.array.count;
    uint64_t elems;
    for (uint32_t d = 0; d < x->rank; d++)
        if (!axl_json_u64(sh->u.array.items[d], &x->shape[d]))
            return axl_fail(AXL_ERROR_MODEL, "safetensors: bad shape for %.*s", (int)m->key_length,
                            m->key);
    if (!axl_st_shape(x->rank, x->shape, &elems))
        return axl_fail(AXL_ERROR_MODEL, "safetensors: bad shape for %.*s", (int)m->key_length,
                        m->key);
    uint64_t b, e;
    if (!axl_json_u64(off->u.array.items[0], &b) || !axl_json_u64(off->u.array.items[1], &e) ||
        !axl_st_range_ok(b, e, data_size, elems, elem))
        return axl_fail(AXL_ERROR_MODEL, "safetensors: bad data_offsets for %.*s",
                        (int)m->key_length, m->key);
    if (((uintptr_t)(base + b)) % elem)
        return axl_fail(AXL_ERROR_MODEL, "safetensors: misaligned tensor %.*s", (int)m->key_length,
                        m->key);
    x->name = m->key;
    x->data = base + b;
    x->size = e - b;
    *r = (axl_st_range){b, e - b, index};
    return AXL_OK;
}

axl_status axl_safetensors_parse(axl_arena *arena, const axl_mapping *file, axl_safetensors *out) {
    *out = (axl_safetensors){0};
    if (file->size < 8)
        return axl_fail(AXL_ERROR_MODEL, "safetensors: file too small");
    uint64_t hlen = 0;
    for (int i = 7; i >= 0; i--)
        hlen = hlen << 8 | file->data[i];
    if (!axl_st_header_ok(file->size, hlen))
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
    /* Offset ranges, from the arena (released with it on every path). */
    axl_st_range *ranges =
        axl_arena_alloc(arena, (n ? n : 1) * sizeof *ranges, _Alignof(axl_st_range));
    if (!ranges)
        return axl_fail(AXL_ERROR_OUT_OF_MEMORY, "safetensors: out of memory");
    /* *out is written only on success: a failure leaves it empty. */
    const axl_json *metadata = NULL;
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
            metadata = m->value;
            continue;
        }
        if (m->key_length == 0 || memchr(m->key, 0, m->key_length))
            return axl_fail(AXL_ERROR_MODEL, "safetensors: invalid tensor name");
        s = tensor_entry(m, base, data_size, count, &t[count], &ranges[count]);
        if (s)
            return s;
        count++;
    }
    /* Ranges must tile the data section exactly: no gaps, overlaps or trailing bytes. */
    qsort(ranges, count, sizeof *ranges, by_begin);
    uint64_t cursor = 0;
    size_t bad = axl_st_tiles(ranges, count, &cursor);
    if (bad < count)
        return axl_fail(AXL_ERROR_MODEL, "safetensors: tensor data has gaps or overlaps near %s",
                        t[ranges[bad].tensor].name);
    if (cursor != data_size)
        return axl_fail(AXL_ERROR_MODEL, "safetensors: %llu trailing bytes after tensor data",
                        (unsigned long long)(data_size - cursor));
    out->tensors = t;
    out->count = count;
    out->metadata = metadata;
    return AXL_OK;
}

const axl_tensor *axl_safetensors_find(const axl_safetensors *st, const char *name) {
    size_t n = strlen(name);
    for (size_t i = 0; i < st->count; i++)
        if (!strncmp(st->tensors[i].name, name, n) && st->tensors[i].name[n] == 0)
            return &st->tensors[i];
    return NULL;
}
