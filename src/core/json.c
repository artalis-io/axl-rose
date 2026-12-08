/*
 * Strict, bounded JSON (RFC 8259) parser into an arena.
 * Copyright 2026 Artalis. Licensed under the Apache License, Version 2.0.
 */
#include <locale.h>
#include <math.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#include "internal.h"

typedef struct {
    axl_arena *arena;
    const unsigned char *p, *begin, *end;
    const char *what;
    int depth;
    axl_status status;
} parser;

static axl_json *fail(parser *ps, const char *msg) {
    if (ps->status == AXL_OK)
        ps->status = axl_fail(AXL_ERROR_MODEL, "%s: JSON %s at byte %zu", ps->what, msg,
                              (size_t)(ps->p - ps->begin));
    return NULL;
}

static axl_json *oom(parser *ps) {
    if (ps->status == AXL_OK)
        ps->status = axl_fail(AXL_ERROR_OUT_OF_MEMORY, "%s: out of memory parsing JSON", ps->what);
    return NULL;
}

static void skip_ws(parser *ps) {
    while (ps->p < ps->end && (*ps->p == ' ' || *ps->p == '\t' || *ps->p == '\n' || *ps->p == '\r'))
        ps->p++;
}

static axl_json *node(parser *ps, axl_json_kind kind) {
    axl_json *v = axl_arena_alloc(ps->arena, sizeof *v, _Alignof(axl_json));
    if (!v)
        return oom(ps);
    memset(v, 0, sizeof *v);
    v->kind = kind;
    return v;
}

/* Parses a string starting after the opening quote. Decoded output is never
 * longer than the encoded input, so one allocation of the raw span suffices:
 * each axl_json_string_step consumes at least the bytes it writes and never
 * crosses the closing quote that axl_json_string_end found (formal/json). */
static int parse_string_raw(parser *ps, const char **out, size_t *out_len) {
    static const char *const why[] = {
        "",
        "control character in string",
        "truncated escape",
        "bad \\u escape",
        "unpaired low surrogate",
        "unpaired high surrogate",
        "invalid escape",
        "invalid UTF-8 in string",
    };
    const unsigned char *s = ps->p;
    const unsigned char *q = s + axl_json_string_end(s, (size_t)(ps->end - s));
    if (q == ps->end)
        return fail(ps, "unterminated string"), 0;
    unsigned char *buf = axl_arena_alloc(ps->arena, (size_t)(q - s) + 1, 1);
    if (!buf)
        return oom(ps), 0;
    size_t n = 0;
    while (ps->p < ps->end && *ps->p != '"') {
        size_t used, made;
        int e = axl_json_string_step(ps->p, (size_t)(ps->end - ps->p), buf + n, &used, &made);
        if (e != AXL_JSON_STR_OK)
            return fail(ps, why[e]), 0;
        n += made;
        ps->p += used;
    }
    ps->p++; /* closing quote */
    buf[n] = 0;
    *out = (const char *)buf;
    *out_len = n;
    return 1;
}

static axl_json *parse_number(parser *ps) {
    const unsigned char *s = ps->p, *q = s;
    if (q < ps->end && *q == '-')
        q++;
    if (q >= ps->end)
        return fail(ps, "bad number");
    if (*q == '0')
        q++;
    else if (*q >= '1' && *q <= '9')
        while (q < ps->end && *q >= '0' && *q <= '9')
            q++;
    else
        return fail(ps, "bad number");
    if (q < ps->end && *q == '.') {
        q++;
        if (q >= ps->end || *q < '0' || *q > '9')
            return fail(ps, "bad fraction");
        while (q < ps->end && *q >= '0' && *q <= '9')
            q++;
    }
    if (q < ps->end && (*q == 'e' || *q == 'E')) {
        q++;
        if (q < ps->end && (*q == '+' || *q == '-'))
            q++;
        if (q >= ps->end || *q < '0' || *q > '9')
            return fail(ps, "bad exponent");
        while (q < ps->end && *q >= '0' && *q <= '9')
            q++;
    }
    size_t len = (size_t)(q - s);
    if (len > 400)
        return fail(ps, "number too long");
    /* strtod honours LC_NUMERIC; substitute the current decimal point so the
     * result is locale-independent (the grammar above already validated it). */
    char buf[420];
    const char *dp = localeconv()->decimal_point;
    size_t dpl = dp && *dp ? strlen(dp) : 1, n = 0;
    for (size_t i = 0; i < len; i++) {
        if (s[i] == '.') {
            if (dpl > 8)
                return fail(ps, "unsupported locale decimal point");
            memcpy(buf + n, dp && *dp ? dp : ".", dpl);
            n += dpl;
        } else
            buf[n++] = (char)s[i];
    }
    buf[n] = 0;
    char *endp;
    double v = strtod(buf, &endp);
    if (*endp != 0 || !isfinite(v))
        return fail(ps, "number out of range");
    axl_json *j = node(ps, AXL_JSON_NUMBER);
    if (!j)
        return NULL;
    j->u.number = v;
    ps->p = q;
    return j;
}

static axl_json *parse_value(parser *ps);

/* Growable pointer vector built on the general allocator, copied into the
 * arena when complete (keeps large arrays like the 250k vocabulary compact). */
typedef struct {
    void *items;
    size_t count, cap, elem;
} vec;

static int vec_push(parser *ps, vec *v, const void *item) {
    if (v->count == v->cap) {
        size_t cap = v->cap ? v->cap * 2 : 8, bytes;
        if (axl_mul_overflow(cap, v->elem, &bytes))
            return oom(ps), 0;
        void *n = axl_realloc(ps->arena->alloc, v->items, bytes);
        if (!n)
            return oom(ps), 0;
        v->items = n;
        v->cap = cap;
    }
    memcpy((char *)v->items + v->count * v->elem, item, v->elem);
    v->count++;
    return 1;
}

static void *vec_finish(parser *ps, vec *v) {
    void *out = NULL;
    if (v->count) {
        out = axl_arena_alloc(ps->arena, v->count * v->elem, 16);
        if (out)
            memcpy(out, v->items, v->count * v->elem);
        else
            oom(ps);
    }
    axl_free(ps->arena->alloc, v->items);
    v->items = NULL;
    return out;
}

static axl_json *parse_array(parser *ps) {
    ps->p++;
    axl_json *a = node(ps, AXL_JSON_ARRAY);
    if (!a)
        return NULL;
    vec v = {NULL, 0, 0, sizeof(axl_json *)};
    skip_ws(ps);
    if (ps->p < ps->end && *ps->p == ']') {
        ps->p++;
        return a;
    }
    for (;;) {
        axl_json *item = parse_value(ps);
        if (!item || !vec_push(ps, &v, &item))
            goto err;
        skip_ws(ps);
        if (ps->p >= ps->end) {
            fail(ps, "unterminated array");
            goto err;
        }
        if (*ps->p == ',') {
            ps->p++;
            continue;
        }
        if (*ps->p == ']') {
            ps->p++;
            break;
        }
        fail(ps, "expected ',' or ']'");
        goto err;
    }
    a->u.array.count = v.count;
    a->u.array.items = vec_finish(ps, &v);
    return ps->status ? NULL : a;
err:
    axl_free(ps->arena->alloc, v.items);
    return NULL;
}

static int key_cmp(const void *a, const void *b) {
    const axl_json_member *x = a, *y = b;
    size_t n = x->key_length < y->key_length ? x->key_length : y->key_length;
    int c = memcmp(x->key, y->key, n);
    return c ? c : (x->key_length > y->key_length) - (x->key_length < y->key_length);
}

static axl_json *parse_object(parser *ps) {
    ps->p++;
    axl_json *o = node(ps, AXL_JSON_OBJECT);
    if (!o)
        return NULL;
    vec v = {NULL, 0, 0, sizeof(axl_json_member)};
    skip_ws(ps);
    if (ps->p < ps->end && *ps->p == '}') {
        ps->p++;
        return o;
    }
    for (;;) {
        skip_ws(ps);
        if (ps->p >= ps->end || *ps->p != '"') {
            fail(ps, "expected object key");
            goto err;
        }
        ps->p++;
        axl_json_member m;
        if (!parse_string_raw(ps, &m.key, &m.key_length))
            goto err;
        skip_ws(ps);
        if (ps->p >= ps->end || *ps->p != ':') {
            fail(ps, "expected ':'");
            goto err;
        }
        ps->p++;
        m.value = parse_value(ps);
        if (!m.value || !vec_push(ps, &v, &m))
            goto err;
        skip_ws(ps);
        if (ps->p >= ps->end) {
            fail(ps, "unterminated object");
            goto err;
        }
        if (*ps->p == ',') {
            ps->p++;
            continue;
        }
        if (*ps->p == '}') {
            ps->p++;
            break;
        }
        fail(ps, "expected ',' or '}'");
        goto err;
    }
    /* Reject duplicate keys (sorted copy; member order is preserved in the tree). */
    if (v.count > 1) {
        axl_json_member *tmp = axl_calloc(ps->arena->alloc, v.count, sizeof *tmp);
        if (!tmp) {
            oom(ps);
            goto err;
        }
        memcpy(tmp, v.items, v.count * sizeof *tmp);
        qsort(tmp, v.count, sizeof *tmp, key_cmp);
        for (size_t i = 1; i < v.count; i++)
            if (!key_cmp(&tmp[i - 1], &tmp[i])) {
                axl_free(ps->arena->alloc, tmp);
                fail(ps, "duplicate object key");
                goto err;
            }
        axl_free(ps->arena->alloc, tmp);
    }
    o->u.object.count = v.count;
    o->u.object.members = vec_finish(ps, &v);
    return ps->status ? NULL : o;
err:
    axl_free(ps->arena->alloc, v.items);
    return NULL;
}

static int literal(parser *ps, const char *lit) {
    size_t n = strlen(lit);
    if ((size_t)(ps->end - ps->p) < n || memcmp(ps->p, lit, n))
        return 0;
    ps->p += n;
    return 1;
}

static axl_json *parse_value(parser *ps) {
    skip_ws(ps);
    if (ps->p >= ps->end)
        return fail(ps, "unexpected end");
    if (++ps->depth > AXL_JSON_MAX_DEPTH)
        return fail(ps, "nesting too deep");
    axl_json *v;
    switch (*ps->p) {
    case '{':
        v = parse_object(ps);
        break;
    case '[':
        v = parse_array(ps);
        break;
    case '"': {
        ps->p++;
        v = node(ps, AXL_JSON_STRING);
        if (v && !parse_string_raw(ps, &v->u.string.data, &v->u.string.length))
            v = NULL;
        break;
    }
    case 't':
        v = literal(ps, "true") ? node(ps, AXL_JSON_TRUE) : fail(ps, "bad literal");
        break;
    case 'f':
        v = literal(ps, "false") ? node(ps, AXL_JSON_FALSE) : fail(ps, "bad literal");
        break;
    case 'n':
        v = literal(ps, "null") ? node(ps, AXL_JSON_NULL) : fail(ps, "bad literal");
        break;
    default:
        v = parse_number(ps);
        break;
    }
    ps->depth--;
    return v;
}

axl_status axl_json_parse(axl_arena *arena, const char *text, size_t length, const char *what,
                          axl_json **out) {
    *out = NULL;
    parser ps = {arena,
                 (const unsigned char *)text,
                 (const unsigned char *)text,
                 (const unsigned char *)text + length,
                 what,
                 0,
                 AXL_OK};
    /* A UTF-8 byte order mark is not JSON; reject rather than guess. */
    axl_json *v = parse_value(&ps);
    if (v) {
        skip_ws(&ps);
        if (ps.p != ps.end)
            v = fail(&ps, "trailing data");
    }
    if (!v)
        return ps.status ? ps.status : axl_fail(AXL_ERROR_MODEL, "%s: invalid JSON", what);
    *out = v;
    return AXL_OK;
}

const axl_json *axl_json_get(const axl_json *obj, const char *key) {
    if (!obj || obj->kind != AXL_JSON_OBJECT)
        return NULL;
    size_t n = strlen(key);
    for (size_t i = 0; i < obj->u.object.count; i++) {
        const axl_json_member *m = &obj->u.object.members[i];
        if (m->key_length == n && !memcmp(m->key, key, n))
            return m->value;
    }
    return NULL;
}

bool axl_json_is_string(const axl_json *v, const char *literal_) {
    size_t n = strlen(literal_);
    return v && v->kind == AXL_JSON_STRING && v->u.string.length == n &&
           !memcmp(v->u.string.data, literal_, n);
}

bool axl_json_u64(const axl_json *v, uint64_t *out) {
    if (!v || v->kind != AXL_JSON_NUMBER)
        return false;
    double d = v->u.number;
    if (!(d >= 0) || d > 9007199254740992.0 || d != floor(d))
        return false;
    *out = (uint64_t)d;
    return true;
}
