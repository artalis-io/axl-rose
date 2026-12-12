/*
 * Errors, allocation, arenas, file mapping, SHA-256 and logging.
 * Copyright 2026 Artalis. Licensed under the Apache License, Version 2.0.
 */
#if !defined(_WIN32)
#define _POSIX_C_SOURCE 200809L
#elif defined(__MINGW32__) && !defined(__USE_MINGW_ANSI_STDIO)
#define __USE_MINGW_ANSI_STDIO 1 /* C99 vsnprintf (%zu) on msvcrt as well as UCRT */
#endif
#include <errno.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#include "internal.h"

#if defined(_WIN32)
#define WIN32_LEAN_AND_MEAN
#include <windows.h>
#else
#include <fcntl.h>
#include <sys/mman.h>
#include <sys/stat.h>
#include <unistd.h>
#endif

#if defined(_MSC_VER)
#define XLM_THREAD_LOCAL __declspec(thread)
#else
#define XLM_THREAD_LOCAL _Thread_local
#endif

/* ---- errors ---------------------------------------------------------------- */

static XLM_THREAD_LOCAL char last_error[512];

xlm_status xlm_fail(xlm_status status, const char *fmt, ...) {
    va_list ap;
    va_start(ap, fmt);
    vsnprintf(last_error, sizeof last_error, fmt, ap);
    va_end(ap);
    return status;
}

void xlm_clear_error(void) {
    last_error[0] = '\0';
}

const char *xlm_last_error(void) {
    return last_error;
}

const char *xlm_status_string(xlm_status status) {
    switch (status) {
    case XLM_OK:
        return "ok";
    case XLM_ERROR_INVALID_ARGUMENT:
        return "invalid argument";
    case XLM_ERROR_IO:
        return "i/o error";
    case XLM_ERROR_MODEL:
        return "invalid model";
    case XLM_ERROR_REQUEST:
        return "invalid request";
    case XLM_ERROR_OUT_OF_MEMORY:
        return "out of memory";
    case XLM_ERROR_INTERNAL:
        return "internal error";
    default:
        return "unknown status";
    }
}

/* ---- allocation ------------------------------------------------------------ */

static void *std_allocate(void *c, size_t n) {
    (void)c;
    return malloc(n ? n : 1);
}

static void *std_reallocate(void *c, void *p, size_t n) {
    (void)c;
    return realloc(p, n ? n : 1);
}

static void std_release(void *c, void *p) {
    (void)c;
    free(p);
}

xlm_status xlm_alloc_init(xlm_alloc *out, const xlm_allocator *in) {
    *out = (xlm_alloc){NULL, std_allocate, std_reallocate, std_release};
    if (!in)
        return XLM_OK;
    if (in->struct_size < sizeof(xlm_allocator))
        return xlm_fail(XLM_ERROR_INVALID_ARGUMENT, "xlm_allocator.struct_size is too small");
    int set = (in->allocate != NULL) + (in->reallocate != NULL) + (in->release != NULL);
    if (set == 0)
        return XLM_OK;
    if (set != 3)
        return xlm_fail(
            XLM_ERROR_INVALID_ARGUMENT,
            "xlm_allocator: allocate, reallocate and release must all be set or all NULL");
    *out = (xlm_alloc){in->context, in->allocate, in->reallocate, in->release};
    return XLM_OK;
}

bool xlm_mul_overflow(size_t count, size_t size, size_t *out) {
    if (size && count > SIZE_MAX / size)
        return true;
    *out = count * size;
    return false;
}

void *xlm_malloc(const xlm_alloc *a, size_t size) {
    return a->allocate(a->context, size);
}

void *xlm_calloc(const xlm_alloc *a, size_t count, size_t size) {
    size_t n;
    if (xlm_mul_overflow(count, size, &n))
        return NULL;
    void *p = a->allocate(a->context, n);
    if (p)
        memset(p, 0, n);
    return p;
}

void *xlm_realloc(const xlm_alloc *a, void *p, size_t size) {
    return a->reallocate(a->context, p, size);
}

void xlm_free(const xlm_alloc *a, void *p) {
    if (p)
        a->release(a->context, p);
}

/* ---- arena ----------------------------------------------------------------- */

/* MSVC reports C99 flexible array members (C4200) and the padding _Alignas
 * asks for (C4324) at /W4; both are intended here. */
#if defined(_MSC_VER) && !defined(__clang__)
#pragma warning(push)
#pragma warning(disable : 4200 4324)
#endif
struct xlm_arena_chunk {
    xlm_arena_chunk *next;
    size_t size, used;
    _Alignas(16) unsigned char data[];
};
#if defined(_MSC_VER) && !defined(__clang__)
#pragma warning(pop)
#endif

void xlm_arena_init(xlm_arena *arena, const xlm_alloc *alloc, size_t chunk_size) {
    *arena = (xlm_arena){alloc, NULL, chunk_size ? chunk_size : 1u << 20, 0};
}

void *xlm_arena_alloc(xlm_arena *arena, size_t size, size_t align) {
    if (align == 0 || (align & (align - 1)) || align > 16)
        return NULL;
    xlm_arena_chunk *c = arena->head;
    if (c) {
        size_t off = (c->used + align - 1) & ~(align - 1);
        if (off <= c->size && size <= c->size - off) {
            c->used = off + size;
            arena->total += size;
            return c->data + off;
        }
    }
    size_t cap = size > arena->chunk_size ? size : arena->chunk_size;
    if (cap > SIZE_MAX - sizeof(xlm_arena_chunk))
        return NULL;
    c = xlm_malloc(arena->alloc, sizeof(xlm_arena_chunk) + cap);
    if (!c)
        return NULL;
    c->next = arena->head;
    c->size = cap;
    c->used = size;
    arena->head = c;
    arena->total += size;
    return c->data;
}

void xlm_arena_free(xlm_arena *arena) {
    xlm_arena_chunk *c = arena->head;
    while (c) {
        xlm_arena_chunk *n = c->next;
        xlm_free(arena->alloc, c);
        c = n;
    }
    arena->head = NULL;
    arena->total = 0;
}

/* ---- files ----------------------------------------------------------------- */

char *xlm_path_join(const xlm_alloc *a, const char *dir, const char *name) {
    size_t d = strlen(dir), n = strlen(name);
    char *p = xlm_malloc(a, d + n + 2);
    if (!p)
        return NULL;
    memcpy(p, dir, d);
    size_t k = d;
    if (d && dir[d - 1] != '/'
#if defined(_WIN32)
        && dir[d - 1] != '\\'
#endif
    )
        p[k++] = '/';
    memcpy(p + k, name, n + 1);
    return p;
}

#if defined(_WIN32)
/* Paths are UTF-8 (xlm.h). One that is not valid UTF-8 is taken in the ANSI
 * code page, as before 2026-12-12, so callers passing argv keep working. */
static HANDLE open_read(const char *path) {
    wchar_t w[4096];
    int n = MultiByteToWideChar(CP_UTF8, MB_ERR_INVALID_CHARS, path, -1, w,
                                (int)(sizeof w / sizeof *w));
    if (n > 0)
        return CreateFileW(w, GENERIC_READ, FILE_SHARE_READ, NULL, OPEN_EXISTING,
                           FILE_ATTRIBUTE_NORMAL, NULL);
    if (GetLastError() == ERROR_INSUFFICIENT_BUFFER)
        return INVALID_HANDLE_VALUE;
    return CreateFileA(path, GENERIC_READ, FILE_SHARE_READ, NULL, OPEN_EXISTING,
                       FILE_ATTRIBUTE_NORMAL, NULL);
}

xlm_status xlm_map_file(const char *path, xlm_mapping *out) {
    *out = (xlm_mapping){0};
    HANDLE f = open_read(path);
    if (f == INVALID_HANDLE_VALUE)
        return xlm_fail(XLM_ERROR_IO, "cannot open %s", path);
    LARGE_INTEGER sz;
    if (!GetFileSizeEx(f, &sz) || sz.QuadPart <= 0 || (uint64_t)sz.QuadPart > SIZE_MAX) {
        CloseHandle(f);
        return xlm_fail(XLM_ERROR_IO, "cannot size %s", path);
    }
    HANDLE m = CreateFileMappingA(f, NULL, PAGE_READONLY, 0, 0, NULL);
    CloseHandle(f);
    if (!m)
        return xlm_fail(XLM_ERROR_IO, "cannot map %s", path);
    const void *p = MapViewOfFile(m, FILE_MAP_READ, 0, 0, 0);
    CloseHandle(m);
    if (!p)
        return xlm_fail(XLM_ERROR_IO, "cannot map %s", path);
    *out = (xlm_mapping){p, (size_t)sz.QuadPart, (void *)p};
    return XLM_OK;
}

void xlm_unmap(xlm_mapping *m) {
    if (m->handle)
        UnmapViewOfFile(m->handle);
    *m = (xlm_mapping){0};
}
#else
xlm_status xlm_map_file(const char *path, xlm_mapping *out) {
    *out = (xlm_mapping){0};
    int fd = open(path, O_RDONLY | O_CLOEXEC);
    if (fd < 0)
        return xlm_fail(XLM_ERROR_IO, "cannot open %s: %s", path, strerror(errno));
    struct stat st;
    if (fstat(fd, &st) != 0 || !S_ISREG(st.st_mode) || st.st_size <= 0 ||
        (uint64_t)st.st_size > SIZE_MAX) {
        close(fd);
        return xlm_fail(XLM_ERROR_IO, "%s is not a non-empty regular file", path);
    }
    void *p = mmap(NULL, (size_t)st.st_size, PROT_READ, MAP_PRIVATE, fd, 0);
    close(fd);
    if (p == MAP_FAILED)
        return xlm_fail(XLM_ERROR_IO, "cannot map %s: %s", path, strerror(errno));
    *out = (xlm_mapping){p, (size_t)st.st_size, p};
    return XLM_OK;
}

void xlm_unmap(xlm_mapping *m) {
    if (m->handle)
        munmap(m->handle, m->size);
    *m = (xlm_mapping){0};
}
#endif

xlm_status xlm_read_file(const xlm_alloc *a, const char *path, size_t max_size, uint8_t **out,
                         size_t *size) {
    *out = NULL;
    *size = 0;
    xlm_mapping m;
    xlm_status s = xlm_map_file(path, &m);
    if (s)
        return s;
    if (m.size > max_size) {
        xlm_unmap(&m);
        return xlm_fail(XLM_ERROR_MODEL, "%s exceeds the %zu-byte limit", path, max_size);
    }
    uint8_t *buf = xlm_malloc(a, m.size + 1);
    if (!buf) {
        xlm_unmap(&m);
        return xlm_fail(XLM_ERROR_OUT_OF_MEMORY, "out of memory reading %s", path);
    }
    memcpy(buf, m.data, m.size);
    buf[m.size] = 0;
    *size = m.size;
    *out = buf;
    xlm_unmap(&m);
    return XLM_OK;
}

/* ---- SHA-256 (FIPS 180-4) -------------------------------------------------- */

static const uint32_t K256[64] = {
    0x428a2f98, 0x71374491, 0xb5c0fbcf, 0xe9b5dba5, 0x3956c25b, 0x59f111f1, 0x923f82a4, 0xab1c5ed5,
    0xd807aa98, 0x12835b01, 0x243185be, 0x550c7dc3, 0x72be5d74, 0x80deb1fe, 0x9bdc06a7, 0xc19bf174,
    0xe49b69c1, 0xefbe4786, 0x0fc19dc6, 0x240ca1cc, 0x2de92c6f, 0x4a7484aa, 0x5cb0a9dc, 0x76f988da,
    0x983e5152, 0xa831c66d, 0xb00327c8, 0xbf597fc7, 0xc6e00bf3, 0xd5a79147, 0x06ca6351, 0x14292967,
    0x27b70a85, 0x2e1b2138, 0x4d2c6dfc, 0x53380d13, 0x650a7354, 0x766a0abb, 0x81c2c92e, 0x92722c85,
    0xa2bfe8a1, 0xa81a664b, 0xc24b8b70, 0xc76c51a3, 0xd192e819, 0xd6990624, 0xf40e3585, 0x106aa070,
    0x19a4c116, 0x1e376c08, 0x2748774c, 0x34b0bcb5, 0x391c0cb3, 0x4ed8aa4a, 0x5b9cca4f, 0x682e6ff3,
    0x748f82ee, 0x78a5636f, 0x84c87814, 0x8cc70208, 0x90befffa, 0xa4506ceb, 0xbef9a3f7, 0xc67178f2};

#define ROR(x, n) (((x) >> (n)) | ((x) << (32 - (n))))

static void sha256_block(uint32_t h[8], const uint8_t *p) {
    uint32_t w[64];
    for (int i = 0; i < 16; i++)
        w[i] = (uint32_t)p[4 * i] << 24 | (uint32_t)p[4 * i + 1] << 16 |
               (uint32_t)p[4 * i + 2] << 8 | p[4 * i + 3];
    for (int i = 16; i < 64; i++) {
        uint32_t s0 = ROR(w[i - 15], 7) ^ ROR(w[i - 15], 18) ^ (w[i - 15] >> 3);
        uint32_t s1 = ROR(w[i - 2], 17) ^ ROR(w[i - 2], 19) ^ (w[i - 2] >> 10);
        w[i] = w[i - 16] + s0 + w[i - 7] + s1;
    }
    uint32_t a = h[0], b = h[1], c = h[2], d = h[3], e = h[4], f = h[5], g = h[6], k = h[7];
    for (int i = 0; i < 64; i++) {
        uint32_t t1 =
            k + (ROR(e, 6) ^ ROR(e, 11) ^ ROR(e, 25)) + ((e & f) ^ (~e & g)) + K256[i] + w[i];
        uint32_t t2 = (ROR(a, 2) ^ ROR(a, 13) ^ ROR(a, 22)) + ((a & b) ^ (a & c) ^ (b & c));
        k = g;
        g = f;
        f = e;
        e = d + t1;
        d = c;
        c = b;
        b = a;
        a = t1 + t2;
    }
    h[0] += a;
    h[1] += b;
    h[2] += c;
    h[3] += d;
    h[4] += e;
    h[5] += f;
    h[6] += g;
    h[7] += k;
}

void xlm_sha256(const void *data, size_t size, uint8_t digest[32]) {
    uint32_t h[8] = {0x6a09e667, 0xbb67ae85, 0x3c6ef372, 0xa54ff53a,
                     0x510e527f, 0x9b05688c, 0x1f83d9ab, 0x5be0cd19};
    const uint8_t *p = data;
    size_t n = size;
    while (n >= 64) {
        sha256_block(h, p);
        p += 64;
        n -= 64;
    }
    uint8_t tail[128] = {0};
    memcpy(tail, p, n);
    tail[n] = 0x80;
    size_t tl = n + 1 + 8 <= 64 ? 64 : 128;
    uint64_t bits = (uint64_t)size * 8u;
    for (int i = 0; i < 8; i++)
        tail[tl - 1 - i] = (uint8_t)(bits >> (8 * i));
    sha256_block(h, tail);
    if (tl == 128)
        sha256_block(h, tail + 64);
    for (int i = 0; i < 8; i++) {
        digest[4 * i] = (uint8_t)(h[i] >> 24);
        digest[4 * i + 1] = (uint8_t)(h[i] >> 16);
        digest[4 * i + 2] = (uint8_t)(h[i] >> 8);
        digest[4 * i + 3] = (uint8_t)h[i];
    }
}

void xlm_hex(const uint8_t *bytes, size_t n, char *out) {
    static const char hx[] = "0123456789abcdef";
    for (size_t i = 0; i < n; i++) {
        out[2 * i] = hx[bytes[i] >> 4];
        out[2 * i + 1] = hx[bytes[i] & 15];
    }
    out[2 * n] = '\0';
}

/* ---- logging --------------------------------------------------------------- */

void xlm_log(const xlm_logger *logger, xlm_log_level level, const char *fmt, ...) {
    if (!logger || !logger->fn)
        return;
    char msg[512];
    va_list ap;
    va_start(ap, fmt);
    vsnprintf(msg, sizeof msg, fmt, ap);
    va_end(ap);
    logger->fn(logger->context, level, msg);
}

/* ---- floating-point environment ----------------------------------------- */

#if defined(__x86_64__) || defined(__i386__) || defined(_M_X64) || defined(_M_IX86)
#include <xmmintrin.h>
#define XLM_FP_X86 1
#elif defined(__aarch64__) && (defined(__GNUC__) || defined(__clang__))
#define XLM_FP_ARM64 1
#elif defined(_M_ARM64) && defined(_MSC_VER)
#include <intrin.h>
#define XLM_FP_ARM64_MSVC 1
#define XLM_ARM64_FPCR 0x5A20 /* ARM64_SYSREG(3, 3, 4, 4, 0) */
#endif

/* The SSE or AArch64 floating-point control register; 0 where there is none. */
static uint64_t control_get(void) {
#if defined(XLM_FP_X86)
    return _mm_getcsr();
#elif defined(XLM_FP_ARM64)
    uint64_t fpcr;
    __asm__ volatile("mrs %0, fpcr" : "=r"(fpcr));
    return fpcr;
#elif defined(XLM_FP_ARM64_MSVC)
    return (uint64_t)_ReadStatusReg(XLM_ARM64_FPCR);
#else
    return 0;
#endif
}

static void control_set(uint64_t v) {
#if defined(XLM_FP_X86)
    _mm_setcsr((unsigned)v);
#elif defined(XLM_FP_ARM64)
    __asm__ volatile("msr fpcr, %0" : : "r"(v));
#elif defined(XLM_FP_ARM64_MSVC)
    _WriteStatusReg(XLM_ARM64_FPCR, (__int64)v);
#else
    (void)v;
#endif
}

void xlm_fpenv_default(void) {
    fesetenv(FE_DFL_ENV);     /* resets everything where the C library implements it */
    fesetround(FE_TONEAREST); /* x87 and SSE where FE_DFL_ENV is a no-op (MinGW UCRT) */
#if defined(XLM_FP_X86)
    control_set(0x1F80); /* SSE: round to nearest, exceptions masked, no FTZ or DAZ */
#elif defined(XLM_FP_ARM64) || defined(XLM_FP_ARM64_MSVC)
    /* RMode (round to nearest), FZ and DN cleared, and FEAT_AFP's FIZ, AH and
     * NEP (bits 0-2; zero where the feature is absent), which C libraries
     * may keep across FE_DFL_ENV. */
    control_set(control_get() &
                ~((UINT64_C(3) << 22) | (UINT64_C(1) << 24) | (UINT64_C(1) << 25) | UINT64_C(7)));
#endif
}

void xlm_fpenv_enter(xlm_fpenv *e) {
    fegetenv(&e->saved);
    e->control = control_get();
    xlm_fpenv_default();
}

void xlm_fpenv_leave(const xlm_fpenv *e) {
    fesetenv(&e->saved);
#if defined(XLM_FP_X86) || defined(XLM_FP_ARM64) || defined(XLM_FP_ARM64_MSVC)
    control_set(e->control); /* where fenv_t does not carry FZ/DAZ (MinGW-w64 ARM64) */
#endif
}
