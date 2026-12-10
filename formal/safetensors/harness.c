/*
 * CBMC harnesses for safetensors.c's straight-line code.
 *
 * The parser's loops are exported to Lean (formal/safetensors): the shape
 * product (axl_st_shape), the range check (axl_st_range_ok) and the tiling
 * walk (axl_st_tiles). What is left is code that forms pointers from those
 * results: the header length read from the file, the data section after it,
 * each tensor's data pointer, the arrays for tensors and ranges, the sort,
 * and the index into the tensors for the error message. Two checks cover it:
 *
 *   check_entry   tensor_entry on one header entry of any shape (dtype,
 *                 shape and data_offsets nodes of any kind and count), with
 *                 axl_st_shape and axl_st_range_ok stubbed to what the Lean
 *                 theorems prove (shape_elems, range_bounds) and
 *                 axl_json_u64 returning any value;
 *   check_parse   axl_safetensors_parse on a file of at most AXL_CBMC_LEN
 *                 bytes with any header length, axl_json_parse returning any
 *                 header of up to three members (tensors, __metadata__ or
 *                 bad names), tensor_entry by its contract and every
 *                 allocation free to fail. axl_st_header_ok and
 *                 axl_st_tiles are the library's (bounds.c).
 *
 * CBMC checks every pointer formed and every access, that no arithmetic
 * wraps, and the asserted contracts: an accepted tensor's bytes lie inside
 * the data section and the tensors cover it exactly; a failure leaves the
 * output empty.
 * Copyright 2026 Artalis. Licensed under the Apache License, Version 2.0.
 */
#include "safetensors.c"

#ifndef AXL_CBMC_MEMBERS
#define AXL_CBMC_MEMBERS 3
#endif
#ifndef AXL_CBMC_LEN
#define AXL_CBMC_LEN 16
#endif

size_t nondet_size(void);
uint64_t nondet_u64(void);
int nondet_int(void);
unsigned char nondet_uchar(void);
_Bool nondet_bool(void);

/* ---- foundation.c's axl_fail (compiled under another name) --------------- */

axl_status axl_fail(axl_status status, const char *fmt, ...) {
    (void)fmt;
    return status;
}

/* ---- the C library ------------------------------------------------------- */

/* qsort compares and moves only elements of the array. */
void qsort(void *base, size_t count, size_t size, int (*cmp)(const void *, const void *)) {
    unsigned char *b = base, tmp[64];
    __CPROVER_assert(size <= sizeof tmp, "qsort element fits the model");

    for (size_t i = 1; i < count; i++)
        for (size_t j = i; j > 0 && cmp(b + (j - 1) * size, b + j * size) > 0; j--) {
            memcpy(tmp, b + j * size, size);
            memcpy(b + j * size, b + (j - 1) * size, size);
            memcpy(b + (j - 1) * size, tmp, size);
        }
}

void *memchr(const void *s, int c, size_t n) {
    const unsigned char *p = s;
    for (size_t i = 0; i < n; i++)
        if (p[i] == (unsigned char)c)
            return (void *)(p + i);
    return NULL;
}

/* ---- bounds.c and json.c, as formal/safetensors proves them -------------- */

/* shape_elems: on success *elems is the product of dims[0, rank). */
bool contract_shape(uint32_t rank, const uint64_t *dims, uint64_t *elems);

bool contract_shape(uint32_t rank, const uint64_t *dims, uint64_t *elems) {
    uint64_t any = 0;
    for (uint32_t d = 0; d < rank; d++)
        any ^= dims[d];
    (void)any;
    if (nondet_bool())
        return false;
    *elems = nondet_u64();
    return true;
}

/* range_bounds: an accepted range is ordered, inside the data section and
 * holds elems * elem_size bytes without wrapping. */
bool contract_range(uint64_t begin, uint64_t end, uint64_t data_size, uint64_t elems,
                    uint64_t elem_size);

bool contract_range(uint64_t begin, uint64_t end, uint64_t data_size, uint64_t elems,
                    uint64_t elem_size) {
    if (nondet_bool())
        return false;
    __CPROVER_assume(begin <= end && end <= data_size);
    __CPROVER_assume(!__CPROVER_overflow_mult(elems, elem_size) &&
                     end - begin == elems * elem_size);
    return true;
}

/* axl_json_u64: false for anything but a number, else any value or false. */
bool contract_u64(const axl_json *v, uint64_t *out);

bool contract_u64(const axl_json *v, uint64_t *out) {
    if (!v || v->kind != AXL_JSON_NUMBER || nondet_bool())
        return false;
    *out = nondet_u64();
    return true;
}

static axl_json_kind any_kind(void) {
    int k = nondet_int();
    __CPROVER_assume(k >= AXL_JSON_NULL && k <= AXL_JSON_OBJECT);
    return (axl_json_kind)k;
}

/* ---- check_entry --------------------------------------------------------- */

static axl_json numbers[5];
static axl_json *number_items[5];

static axl_json *any_array(axl_json *a, size_t most) {
    a->kind = nondet_bool() ? AXL_JSON_ARRAY : any_kind();
    size_t n = nondet_size();
    __CPROVER_assume(n <= most);
    a->u.array.count = n;
    a->u.array.items = number_items;
    return a;
}

/* One entry: an object of up to four members named dtype, shape,
 * data_offsets or otherwise, over a data section anywhere in a block. */
void check_entry(void) {
    static const char *const names[] = {"dtype", "shape", "data_offsets", "x"};
    static const char *const dtypes[] = {"F32", "F16", "BF16", "I32", "F64"};
    static axl_json value, dt, sh, off;
    static axl_json_member members[4];
    for (size_t i = 0; i < 5; i++) {
        numbers[i].kind = nondet_bool() ? AXL_JSON_NUMBER : any_kind();
        number_items[i] = &numbers[i];
    }
    int d = nondet_int();
    __CPROVER_assume(d >= 0 && d < 5);
    dt.kind = nondet_bool() ? AXL_JSON_STRING : any_kind();
    dt.u.string.data = dtypes[d];
    dt.u.string.length = strlen(dtypes[d]);
    any_array(&sh, 5);
    any_array(&off, 3);
    axl_json *const nodes[] = {&dt, &sh, &off, &numbers[0]};
    size_t count = nondet_size();
    __CPROVER_assume(count <= 4);
    for (size_t i = 0; i < count; i++) {
        int k = nondet_int(), v = nondet_int();
        __CPROVER_assume(k >= 0 && k < 4 && v >= 0 && v < 4);
        members[i].key = names[k];
        members[i].key_length = strlen(names[k]);
        members[i].value = nodes[v];
    }
    value.kind = nondet_bool() ? AXL_JSON_OBJECT : any_kind();
    value.u.object.count = count;
    value.u.object.members = members;
    axl_json_member m = {"w", 1, &value};

    size_t block = nondet_size(), at = nondet_size();
    __CPROVER_assume(block >= 1 && block <= AXL_CBMC_LEN && at <= block);
    uint8_t *data = malloc(block);
    const uint8_t *base = data + at;
    uint64_t data_size = block - at;
    size_t index = nondet_size();
    axl_tensor x;
    axl_st_range r;
    if (tensor_entry(&m, base, data_size, index, &x, &r) == AXL_OK) {
        __CPROVER_assert(r.begin <= data_size && r.size <= data_size - r.begin,
                         "the range lies in the data section");
        __CPROVER_assert(x.data == base + r.begin && x.size == r.size, "the tensor is its range");
        __CPROVER_assert(r.tensor == index && x.name == m.key, "the range names its tensor");
        __CPROVER_assert(x.rank <= 4, "rank fits the shape");
    }
    free(data);
}

/* ---- check_parse --------------------------------------------------------- */

static axl_json root, values[AXL_CBMC_MEMBERS], inner[2 * AXL_CBMC_MEMBERS];
static axl_json_member root_members[AXL_CBMC_MEMBERS], inner_members[2 * AXL_CBMC_MEMBERS];

/* axl_json_parse: an error, or any header of up to AXL_CBMC_MEMBERS
 * members, named __metadata__ or otherwise (empty, with a NUL), each value
 * of any kind and, as an object, of up to two members of any kind. The text
 * it is handed must lie in the file. */
axl_status contract_parse(axl_arena *arena, const char *text, size_t length, const char *what,
                          axl_json **out);

axl_status contract_parse(axl_arena *arena, const char *text, size_t length, const char *what,
                          axl_json **out) {
    (void)arena, (void)what;
    __CPROVER_assert(__CPROVER_r_ok(text, length), "the header lies in the file");
    *out = NULL;
    if (nondet_bool())
        return AXL_ERROR_MODEL;
    static const char *const keys[] = {"__metadata__", "w", "", "a\0b"};
    static const size_t lengths[] = {12, 1, 0, 3};
    size_t n = nondet_size();
    __CPROVER_assume(n <= AXL_CBMC_MEMBERS);
    for (size_t i = 0; i < n; i++) {
        int k = nondet_int();
        size_t mn = nondet_size();
        __CPROVER_assume(k >= 0 && k < 4 && mn <= 2);
        root_members[i].key = keys[k];
        root_members[i].key_length = lengths[k];
        root_members[i].value = &values[i];
        for (size_t j = 0; j < mn; j++) {
            inner_members[2 * i + j].key = "k";
            inner_members[2 * i + j].key_length = 1;
            inner_members[2 * i + j].value = &inner[2 * i + j];
            inner[2 * i + j].kind = any_kind();
        }
        values[i].kind = any_kind();
        values[i].u.object.count = mn;
        values[i].u.object.members = inner_members + 2 * i;
    }
    root.kind = nondet_bool() ? AXL_JSON_OBJECT : any_kind();
    root.u.object.count = n;
    root.u.object.members = root_members;
    *out = &root;
    return AXL_OK;
}

/* tensor_entry (check_entry): an error, or a range inside the data section
 * and the tensor over it. */
axl_status contract_entry(const axl_json_member *m, const uint8_t *base, uint64_t data_size,
                          size_t index, axl_tensor *x, axl_st_range *r);

axl_status contract_entry(const axl_json_member *m, const uint8_t *base, uint64_t data_size,
                          size_t index, axl_tensor *x, axl_st_range *r) {
    __CPROVER_assert(__CPROVER_w_ok(x, sizeof *x) && __CPROVER_w_ok(r, sizeof *r),
                     "the entry's slots exist");
    if (nondet_bool())
        return AXL_ERROR_MODEL;
    uint64_t b = nondet_u64(), size = nondet_u64();
    __CPROVER_assume(b <= data_size && size <= data_size - b);
    x->name = m->key;
    x->data = base + b;
    x->size = size;
    *r = (axl_st_range){b, size, index};
    return AXL_OK;
}

/* axl_arena_alloc: the parser's first allocation is the tensors, its second
 * the ranges; each is an array of exactly the elements asked for, or NULL. */
void *contract_alloc(axl_arena *arena, size_t size, size_t align);

static void *allocated[2]; /* the arena's, released by the harness */

/* An array of exactly k elements of type T (k <= AXL_CBMC_MEMBERS, as
 * (n ? n : 1) is for the header's n members): a typed object of constant
 * size, so that CBMC keeps it as an array. */
#define TYPED(T, size)                                                                             \
    ((size) == sizeof(T)       ? malloc(sizeof(T))                                                 \
     : (size) == 2 * sizeof(T) ? malloc(2 * sizeof(T))                                             \
     : (size) == 3 * sizeof(T) ? malloc(3 * sizeof(T))                                             \
                               : (__CPROVER_assert(0, "an allocation of 1..3 elements"), NULL))

void *contract_alloc(axl_arena *arena, size_t size, size_t align) {
    static int calls;
    (void)arena, (void)align;
    __CPROVER_assert(calls < 2, "two allocations");
    if (nondet_bool())
        return NULL;
    allocated[calls] = calls == 0 ? TYPED(axl_tensor, size) : TYPED(axl_st_range, size);
    return allocated[calls++];
}

void check_parse(void) {
    size_t size = nondet_size();
    __CPROVER_assume(size <= AXL_CBMC_LEN);
    uint8_t *data = malloc(size ? size : 1);
    for (size_t i = 0; i < size; i++)
        data[i] = nondet_uchar();
    axl_mapping file = {data, size, NULL};
    static axl_arena arena;
    axl_safetensors out;
    out.tensors = (axl_tensor *)data, out.count = nondet_size(),
    out.metadata = &root; /* stale output, to be cleared */
    axl_status s = axl_safetensors_parse(&arena, &file, &out);
    if (s != AXL_OK) {
        __CPROVER_assert(!out.tensors && !out.count && !out.metadata, "a failure leaves no output");
    } else {
        __CPROVER_assert(out.count <= AXL_CBMC_MEMBERS, "tensors from the header");
        __CPROVER_assume(out.count <= AXL_CBMC_MEMBERS);
        __CPROVER_assert(!out.metadata ||
                             (out.metadata >= values && out.metadata < values + AXL_CBMC_MEMBERS &&
                              out.metadata->kind == AXL_JSON_OBJECT),
                         "metadata from the header");
        uint64_t hlen = 0;
        for (int i = 7; i >= 0; i--)
            hlen = hlen << 8 | data[i];
        const uint8_t *section = data + 8 + hlen, *end = data + size;
        uint64_t covered = 0;
        for (size_t i = 0; i < out.count; i++) {
            const uint8_t *p = out.tensors[i].data;
            __CPROVER_assert(p >= section && p <= end && out.tensors[i].size <= (size_t)(end - p),
                             "a tensor lies in the data section");
            covered += out.tensors[i].size;
        }
        __CPROVER_assert(covered == (uint64_t)(end - section),
                         "the tensors cover the data section");
    }
    for (int i = 0; i < 2; i++)
        free(allocated[i]);
    free(data);
}
