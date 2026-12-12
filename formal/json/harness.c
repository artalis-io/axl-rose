/*
 * CBMC harnesses for json.c's control flow, one function at a time.
 *
 * Each check_* entry runs one parser function on an input of at most
 * XLM_CBMC_LEN nondeterministic bytes, from a nondeterministic cursor and
 * with every allocation free to fail. CBMC checks that every pointer the
 * function forms stays within its object or one past it, that every read and
 * write is in bounds, that no arithmetic wraps, that every allocation it
 * does not hand over is released, and that loops and recursion are fully
 * unwound. Each entry then asserts the parser contract:
 *
 *   on return begin <= old p <= p <= end, and a NULL (or 0) result has set
 *   ps->status while a non-NULL one has left it XLM_OK.
 *
 * Every function of json.c's parser is checked: skip_ws, at_end, take,
 * literal, parse_string_raw, parse_number, parse_value, parse_array,
 * parse_object, duplicate_key, vec_push, vec_finish and xlm_json_parse (and
 * fail, which reads the cursor in each). A function's callees, checked on
 * their own, are replaced (goto-instrument --replace-calls) by contract_*
 * stubs that do anything their contract allows: that is how recursion is cut
 * and how the containers reach 16 bytes, where unrolling skip_ws, the vector
 * and the member strings inside every iteration would not fit. Each check
 * has its own length (formal/json/checks.json: 16 bytes for the containers,
 * values, literals and whitespace, 8 for numbers, 5 for strings and vector
 * pushes, 3 members for duplicate_key). tools/formal.py also checks that the
 * containers touch the cursor only through at_end and take.
 *
 * json.c, the arena and the allocator wrappers (foundation.c) are the
 * library's code. The three functions of bounds.c that json.c calls are
 * stubs returning anything the Lean proofs of formal/json allow (strEnd_le,
 * strEnd_quote, stringStepTable, decode_within, scan_le, number_dots). The C
 * library calls (localeconv, strtod, qsort) and xlm_fail's message
 * formatting are modelled.
 * Copyright 2026 Artalis. Licensed under the Apache License, Version 2.0.
 */
#include <math.h>
/* glibc's isfinite is __builtin_isfinite, which CBMC 6.11 does not model;
 * json.c's include of math.h is guarded, so this definition stays. */
#undef isfinite
#define isfinite(x) __CPROVER_isfinited(x)
#include "json.c"

#ifndef XLM_CBMC_LEN
#define XLM_CBMC_LEN 3
#endif

size_t nondet_size(void);
int nondet_int(void);
unsigned char nondet_uchar(void);
double nondet_double(void);
_Bool nondet_bool(void);

/* ---- bounds.c, as formal/json proves it ---------------------------------- */

/* The closing quote of the string being decoded. */
static const unsigned char *closing;

/* strEnd_le: at most n. strEnd_quote: below n, the byte there is '"'. */
size_t xlm_json_string_end(const unsigned char *s, size_t n) {
    size_t k = nondet_size();
    __CPROVER_assume(k <= n);
    if (k < n)
        __CPROVER_assume(s[k] == '"');
    closing = s + k;
    return k;
}

/* Any status. On success: 1 <= used <= avail, made <= used and made <= 4
 * (stringStepTable), and the step does not cross the closing quote
 * (decode_within: the steps' bytes sum to at most strEnd). */
int xlm_json_string_step(const unsigned char *p, size_t avail, unsigned char out[4], size_t *used,
                         size_t *made) {
    int e = nondet_int();
    __CPROVER_assume(e >= XLM_JSON_STR_OK && e <= XLM_JSON_STR_BAD_UTF8);
    if (e != XLM_JSON_STR_OK)
        return e;
    size_t u = nondet_size(), m = nondet_size();
    __CPROVER_assume(u >= 1 && u <= avail && m <= u && m <= 4);
    __CPROVER_assume(p <= closing && u <= (size_t)(closing - p));
    for (size_t i = 0; i < m; i++)
        out[i] = nondet_uchar();
    *used = u;
    *made = m;
    return e;
}

/* Any status and length with scan_le (len <= avail) and number_dots (at
 * most one '.' among the first len bytes). */
int xlm_json_number_scan(const unsigned char *p, size_t avail, size_t *len) {
    int st = nondet_int();
    __CPROVER_assume(st >= XLM_JSON_NUM_OK && st <= XLM_JSON_NUM_BAD_EXPONENT);
    size_t k = nondet_size(), dots = 0;
    __CPROVER_assume(k <= avail);
    for (size_t i = 0; i < k; i++)
        dots += p[i] == '.';
    __CPROVER_assume(dots <= 1);
    *len = k;
    return st;
}

/* ---- foundation.c's xlm_fail (compiled under another name) --------------- */

xlm_status xlm_fail(xlm_status status, const char *fmt, ...) {
    (void)fmt;
    return status;
}

/* ---- the C library ------------------------------------------------------- */

static void *cb_allocate(void *c, size_t n) {
    (void)c;
    return nondet_bool() ? NULL : malloc(n ? n : 1);
}

static void *cb_reallocate(void *c, void *p, size_t n) {
    (void)c;
    return nondet_bool() ? NULL : realloc(p, n ? n : 1);
}

static void cb_release(void *c, void *p) {
    (void)c;
    free(p);
}

/* The decimal point: none, empty, one byte, two (U+066B), eight (the limit)
 * or nine bytes: every branch of parse_number's copy and its 8-byte limit. */
static struct lconv conv;

struct lconv *localeconv(void) {
    static char *const points[] = {NULL, "", ",", "\xd9\xab", "12345678", "123456789"};
    int k = nondet_int();
    __CPROVER_assume(k >= 0 && k < 6);
    conv.decimal_point = points[k];
    return &conv;
}

/* strtod stops anywhere within its argument's object. */
double strtod(const char *s, char **end) {
    size_t k = nondet_size();
    __CPROVER_assume(k < 4096 && __CPROVER_r_ok(s, k + 1));
    *end = (char *)s + k;
    return nondet_double();
}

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

/* ---- the parser contract ------------------------------------------------ */

static xlm_alloc alloc = {NULL, cb_allocate, cb_reallocate, cb_release};
static xlm_arena arena;
static const unsigned char *text;
static size_t length;

/* A parser over a fresh input of at most XLM_CBMC_LEN bytes, its cursor
 * anywhere in [begin, end]. */
static parser start(void) {
    length = nondet_size();
    __CPROVER_assume(length <= XLM_CBMC_LEN);
    unsigned char *t = malloc(length);
    for (size_t i = 0; i < length; i++)
        t[i] = nondet_uchar();
    text = t;
    xlm_arena_init(&arena, &alloc, 256);
    size_t at = nondet_size();
    __CPROVER_assume(at <= length);
    int depth = nondet_int();
    __CPROVER_assume(depth >= 0 && depth <= XLM_JSON_MAX_DEPTH);
    parser ps = {&arena, t + at, t, t + length, "harness", depth, XLM_OK};
    return ps;
}

static void finish(const parser *ps, const unsigned char *old, int ok) {
    __CPROVER_assert(ps->begin == text && ps->end == text + length, "input unchanged");
    __CPROVER_assert(old <= ps->p && ps->p <= ps->end, "cursor moves forward within the input");
    __CPROVER_assert(ok ? ps->status == XLM_OK : ps->status != XLM_OK, "status agrees");
    xlm_arena_free(&arena);
    free((void *)text);
}

/* What parse_value may do: move the cursor anywhere forward within the
 * input, leave the depth as it was, and return a node (status untouched) or
 * NULL with an error status. */
xlm_json *contract_value(parser *ps);

xlm_json *contract_value(parser *ps) {
    size_t k = nondet_size();
    __CPROVER_assume(k <= (size_t)(ps->end - ps->p));
    ps->p += k;
    if (nondet_bool()) {
        xlm_status e = (xlm_status)nondet_int();
        __CPROVER_assume(e != XLM_OK);
        ps->status = e;
        return NULL;
    }
    /* One node stands for every value: what a caller does with the pointer
     * does not depend on which node it is. */
    static xlm_json leaf;
    return &leaf;
}

/* parse_array and parse_object, entered on '[' or '{': the same. */
xlm_json *contract_container(parser *ps);

xlm_json *contract_container(parser *ps) {
    return contract_value(ps);
}

/* What parse_string_raw may do (check_string): move the cursor forward
 * within the input and return a terminated string no longer than what it
 * consumed, or fail with an error status. One buffer stands for every
 * string, as one node does for every value. */
int contract_string(parser *ps, const char **out, size_t *out_len);

int contract_string(parser *ps, const char **out, size_t *out_len) {
    size_t k = nondet_size();
    __CPROVER_assume(k <= (size_t)(ps->end - ps->p));
    ps->p += k;
    size_t n = nondet_size();
    __CPROVER_assume(n <= k);
    static char buf[XLM_CBMC_LEN + 1];
    if (nondet_bool()) {
        xlm_status e = (xlm_status)nondet_int();
        __CPROVER_assume(e != XLM_OK);
        ps->status = e;
        return 0;
    }
    buf[n] = 0;
    *out = buf;
    *out_len = n;
    return 1;
}

/* parse_number (check_number): the same as a value. */
xlm_json *contract_number(parser *ps);

xlm_json *contract_number(parser *ps) {
    return contract_value(ps);
}

/* vec_push and vec_finish: up to XLM_CBMC_LEN pushes of pointers or
 * members, onto an empty vector or a full one of capacity 1 or 2 (so that
 * the doubling is reached without eight pushes). */
void check_vec(void) {
    parser ps = start();
    int members = nondet_bool();
    vec v = {NULL, 0, 0, members ? sizeof(xlm_json_member) : sizeof(xlm_json *)};
    size_t full = nondet_size();
    __CPROVER_assume(full <= 2);
    if (full) {
        v.items = malloc(full * v.elem);
        __CPROVER_assume(v.items != NULL);
        memset(v.items, 0, full * v.elem);
        v.count = v.cap = full;
    }
    xlm_json_member item;
    memset(&item, 0, sizeof item);
    size_t pushes = nondet_size();
    __CPROVER_assume(pushes <= XLM_CBMC_LEN);
    int ok = 1;
    for (size_t i = 0; i < pushes && ok; i++)
        ok = vec_push(&ps, &v, &item);
    if (!ok) {
        xlm_free(ps.arena->alloc, v.items);
    } else {
        void *out = vec_finish(&ps, &v);
        __CPROVER_assert(v.items == NULL, "scratch released");
        __CPROVER_assert(!v.count || out || ps.status != XLM_OK, "copied or failed");
    }
    __CPROVER_assert(ok || ps.status != XLM_OK, "a failed push sets the status");
    xlm_arena_free(&arena);
    free((void *)text);
}

void check_skip_ws(void) {
    parser ps = start();
    const unsigned char *old = ps.p;
    skip_ws(&ps);
    finish(&ps, old, 1);
}

/* take and at_end, through which parse_array and parse_object move and read
 * the cursor. */
void check_take(void) {
    parser ps = start();
    const unsigned char *old = ps.p;
    int end = at_end(&ps);
    __CPROVER_assert(end == (ps.p == ps.end), "at_end");
    int r = take(&ps, nondet_uchar());
    __CPROVER_assert(r ? !end && ps.p == old + 1 : ps.p == old, "take moves one byte or none");
    finish(&ps, old, 1);
}

void check_literal(void) {
    parser ps = start();
    const unsigned char *old = ps.p;
    int r = literal(&ps, nondet_bool() ? "true" : nondet_bool() ? "false" : "null");
    __CPROVER_assert(r || ps.p == old, "a failed literal does not move");
    finish(&ps, old, 1);
}

/* Entered after the opening quote. */
void check_string(void) {
    parser ps = start();
    const unsigned char *old = ps.p;
    const char *out = NULL;
    size_t n = 0;
    int r = parse_string_raw(&ps, &out, &n);
    if (r)
        __CPROVER_assert(out[n] == 0, "decoded string is terminated in its buffer");
    finish(&ps, old, r);
}

void check_number(void) {
    parser ps = start();
    const unsigned char *old = ps.p;
    finish(&ps, old, parse_number(&ps) != NULL);
}

/* parse_value with its containers replaced by the contract. */
void check_value(void) {
    parser ps = start();
    const unsigned char *old = ps.p;
    int depth = ps.depth;
    xlm_json *v = parse_value(&ps);
    /* A failure ("nesting too deep") may leave the depth raised: every
     * caller then abandons the parse. */
    __CPROVER_assert(!v || ps.depth == depth, "depth restored on success");
    finish(&ps, old, v != NULL);
}

/* xlm_json_parse with parse_value by the contract. */
void check_parse(void) {
    parser ps = start();
    xlm_json *out = (xlm_json *)&arena;
    xlm_status s = xlm_json_parse(&arena, (const char *)ps.begin, length, "harness", &out);
    __CPROVER_assert((s == XLM_OK) == (out != NULL), "status agrees with the result");
    xlm_arena_free(&arena);
    free((void *)text);
}

/* What skip_ws may do (check_skip_ws): move the cursor forward within the
 * input. */
void contract_ws(parser *ps);

void contract_ws(parser *ps) {
    size_t k = nondet_size();
    __CPROVER_assume(k <= (size_t)(ps->end - ps->p));
    ps->p += k;
}

/* What vec_push may do (check_vec): append one element, or fail with the
 * status set and the vector unchanged. The elements' bytes are not modelled
 * (parse_array and parse_object only hand the vector on): the scratch is a
 * one-byte block allocated on the first push, so that a caller that loses it
 * leaks. */
int contract_push(parser *ps, vec *v, const void *item);

int contract_push(parser *ps, vec *v, const void *item) {
    (void)item;
    __CPROVER_assert(v->count < SIZE_MAX, "push count fits");
    if (nondet_bool()) {
        ps->status = XLM_ERROR_OUT_OF_MEMORY;
        return 0;
    }
    if (!v->items) {
        v->items = malloc(1);
        __CPROVER_assume(v->items != NULL);
    }
    v->count++;
    return 1;
}

/* What vec_finish may do (check_vec): release the scratch and return the
 * copy, or NULL with the status set. */
void *contract_finish(parser *ps, vec *v);

void *contract_finish(parser *ps, vec *v) {
    free(v->items);
    v->items = NULL;
    if (v->count && nondet_bool()) {
        ps->status = XLM_ERROR_OUT_OF_MEMORY;
        return NULL;
    }
    static xlm_json_member copy;
    return v->count ? &copy : NULL;
}

/* What duplicate_key may do (check_duplicate): 1 with the status untouched,
 * 0, or -1 with the status set. unique records the count it last found free
 * of duplicates. */
static size_t unique;

int contract_duplicate(parser *ps, const xlm_json_member *members, size_t count);

int contract_duplicate(parser *ps, const xlm_json_member *members, size_t count) {
    (void)members;
    __CPROVER_assert(count > 1, "duplicates looked for among two or more");
    int r = nondet_int();
    __CPROVER_assume(r >= -1 && r <= 1);
    if (r < 0)
        ps->status = XLM_ERROR_OUT_OF_MEMORY;
    if (r == 0)
        unique = count;
    return r;
}

/* Entered on '[': parse_value, vec_push and vec_finish by their contracts. */
void check_array(void) {
    parser ps = start();
    __CPROVER_assume(ps.p < ps.end && *ps.p == '[');
    const unsigned char *old = ps.p;
    int depth = ps.depth;
    xlm_json *a = parse_array(&ps);
    __CPROVER_assert(ps.depth == depth, "depth unchanged");
    if (a)
        __CPROVER_assert(a->kind == XLM_JSON_ARRAY &&
                             (a->u.array.items != NULL) == (a->u.array.count != 0),
                         "an array holds its items");
    finish(&ps, old, a != NULL);
}

/* Entered on '{': parse_value, parse_string_raw, vec_push, vec_finish and
 * duplicate_key by their contracts. */
void check_object(void) {
    parser ps = start();
    __CPROVER_assume(ps.p < ps.end && *ps.p == '{');
    const unsigned char *old = ps.p;
    int depth = ps.depth;
    xlm_json *o = parse_object(&ps);
    __CPROVER_assert(ps.depth == depth, "depth unchanged");
    if (o) {
        __CPROVER_assert(o->kind == XLM_JSON_OBJECT &&
                             (o->u.object.members != NULL) == (o->u.object.count != 0),
                         "an object holds its members");
        __CPROVER_assert(o->u.object.count < 2 || unique == o->u.object.count,
                         "an object's keys were found distinct");
    }
    finish(&ps, old, o != NULL);
}

/* duplicate_key on up to XLM_CBMC_LEN members whose keys are slices of one
 * buffer: 1 exactly when two keys are equal. */
void check_duplicate(void) {
    parser ps = start();
    size_t count = nondet_size();
    __CPROVER_assume(count > 1 && count <= XLM_CBMC_LEN);
    static char keys[XLM_CBMC_LEN];
    for (size_t i = 0; i < XLM_CBMC_LEN; i++)
        keys[i] = (char)nondet_uchar();
    xlm_json_member m[XLM_CBMC_LEN];
    for (size_t i = 0; i < count; i++) {
        size_t at = nondet_size(), n = nondet_size();
        __CPROVER_assume(at <= XLM_CBMC_LEN && n <= XLM_CBMC_LEN - at);
        m[i].key = keys + at;
        m[i].key_length = n;
        m[i].value = NULL;
    }
    int same = 0;
    for (size_t i = 0; i < count; i++)
        for (size_t j = i + 1; j < count; j++)
            same |=
                m[i].key_length == m[j].key_length && !memcmp(m[i].key, m[j].key, m[i].key_length);
    int r = duplicate_key(&ps, m, count);
    __CPROVER_assert(r < 0 ? ps.status != XLM_OK : ps.status == XLM_OK && r == same,
                     "duplicate exactly when two keys are equal");
    xlm_arena_free(&arena);
    free((void *)text);
}
