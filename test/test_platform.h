/* Test and fuzz-driver infrastructure on POSIX and Windows (MinGW-w64, MSVC,
 * clang-cl): temporary files, threads, a timer, file existence. The library
 * itself does not use these. Temporary files and threads are adapted from
 * Inkleberry Finn's test/filesystem.h and test/platform.h (same authors,
 * Apache-2.0). Includers on POSIX define _POSIX_C_SOURCE first. */
#ifndef XLM_TEST_PLATFORM_H
#define XLM_TEST_PLATFORM_H

#include <stddef.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <time.h>

/* Seconds from an arbitrary origin, for timing reports. */
static inline double xlm_test_seconds(void) {
    struct timespec ts;
    timespec_get(&ts, TIME_UTC);
    return (double)ts.tv_sec + (double)ts.tv_nsec * 1e-9;
}

#ifdef _WIN32
#ifndef WIN32_LEAN_AND_MEAN
#define WIN32_LEAN_AND_MEAN
#endif
#include <fcntl.h>
#include <io.h>
#include <limits.h>
#include <process.h>
#include <sys/stat.h>
#include <windows.h>

/* A thread; the record must stay alive until xlm_test_thread_join. */
typedef struct {
    HANDLE handle;
    void *(*run)(void *);
    void *arg;
} xlm_test_thread;

static inline unsigned __stdcall xlm_test_thread_entry(void *p) {
    xlm_test_thread *t = p;
    t->run(t->arg);
    return 0;
}

static inline int xlm_test_thread_start(xlm_test_thread *t, void *(*run)(void *), void *arg,
                                        size_t stack) {
    t->run = run;
    t->arg = arg;
    t->handle = (HANDLE)_beginthreadex(NULL, (unsigned)stack, xlm_test_thread_entry, t, 0, NULL);
    return t->handle ? 0 : -1;
}

static inline void xlm_test_thread_join(xlm_test_thread *t) {
    WaitForSingleObject(t->handle, INFINITE);
    CloseHandle(t->handle);
}

static inline int xlm_test_exists(const char *path) {
    struct _stat st;
    return _stat(path, &st) == 0;
}

#define XLM_TEST_PATH_MAX MAX_PATH

/* Creates an empty file in the user's temporary directory and opens it for
 * writing in binary mode; returns the descriptor, or -1. */
static inline int xlm_test_temp(char *path, size_t capacity) {
    char directory[MAX_PATH];
    if (capacity < MAX_PATH || !GetTempPathA(MAX_PATH, directory) ||
        !GetTempFileNameA(directory, "xlm", 0, path))
        return -1;
    return _open(path, _O_RDWR | _O_BINARY);
}

static inline int xlm_test_write(int fd, const void *data, size_t bytes) {
    return bytes > INT_MAX ? -1 : _write(fd, data, (unsigned)bytes);
}

static inline int xlm_test_close(int fd) {
    return _close(fd);
}

static inline int xlm_test_remove(const char *path) {
    return remove(path);
}

/* Writes a file named `name` (UTF-8) in the temporary directory and puts its
 * UTF-8 path in `path`; returns 0 on success. xlm_test_remove_utf8 deletes it. */
static inline int xlm_test_utf8_file(char *path, size_t capacity, const char *name,
                                     const void *data, size_t bytes) {
    wchar_t dir[MAX_PATH], wide[2 * MAX_PATH];
    DWORD d = GetTempPathW(MAX_PATH, dir);
    if (!d || d >= MAX_PATH ||
        !WideCharToMultiByte(CP_UTF8, 0, dir, -1, path, (int)capacity, NULL, NULL))
        return -1;
    if (strlen(path) + strlen(name) + 1 > capacity)
        return -1;
    strcat(path, name);
    if (!MultiByteToWideChar(CP_UTF8, MB_ERR_INVALID_CHARS, path, -1, wide, 2 * MAX_PATH))
        return -1;
    FILE *f = _wfopen(wide, L"wb");
    if (!f)
        return -1;
    int ok = fwrite(data, 1, bytes, f) == bytes;
    return (fclose(f) == 0 && ok) ? 0 : -1;
}

static inline int xlm_test_remove_utf8(const char *path) {
    wchar_t wide[2 * MAX_PATH];
    if (!MultiByteToWideChar(CP_UTF8, MB_ERR_INVALID_CHARS, path, -1, wide, 2 * MAX_PATH))
        return -1;
    return _wremove(wide);
}
#else
#include <pthread.h>
#include <stdlib.h>
#include <sys/stat.h>
#include <unistd.h>

typedef struct {
    pthread_t id;
} xlm_test_thread;

static inline int xlm_test_thread_start(xlm_test_thread *t, void *(*run)(void *), void *arg,
                                        size_t stack) {
    pthread_attr_t attr;
    if (pthread_attr_init(&attr))
        return -1;
    int r = (stack && pthread_attr_setstacksize(&attr, stack)) ||
            pthread_create(&t->id, &attr, run, arg);
    pthread_attr_destroy(&attr);
    return r ? -1 : 0;
}

static inline void xlm_test_thread_join(xlm_test_thread *t) {
    pthread_join(t->id, NULL);
}

static inline int xlm_test_exists(const char *path) {
    struct stat st;
    return stat(path, &st) == 0;
}

#define XLM_TEST_PATH_MAX 64

static inline int xlm_test_temp(char *path, size_t capacity) {
    const char pattern[] = "/tmp/xlm-test-XXXXXX";
    if (capacity < sizeof pattern)
        return -1;
    memcpy(path, pattern, sizeof pattern);
    return mkstemp(path);
}

static inline int xlm_test_write(int fd, const void *data, size_t bytes) {
    return (int)write(fd, data, bytes);
}

static inline int xlm_test_close(int fd) {
    return close(fd);
}

static inline int xlm_test_remove(const char *path) {
    return unlink(path);
}

static inline int xlm_test_utf8_file(char *path, size_t capacity, const char *name,
                                     const void *data, size_t bytes) {
    if (strlen(name) + 6 > capacity)
        return -1;
    snprintf(path, capacity, "/tmp/%s", name);
    FILE *f = fopen(path, "wb");
    if (!f)
        return -1;
    int ok = fwrite(data, 1, bytes, f) == bytes;
    return (fclose(f) == 0 && ok) ? 0 : -1;
}

static inline int xlm_test_remove_utf8(const char *path) {
    return unlink(path);
}
#endif

/* ---- floating-point control of the calling thread ------------------------------------
 * Flush-to-zero (and denormals-are-zero on x86): MXCSR through SSE intrinsics;
 * FPCR.FZ through inline assembly (GCC, Clang, clang-cl) or MSVC's status
 * register intrinsics. Elsewhere the helpers do nothing and report "off". */
#if defined(__x86_64__) || defined(__i386__) || defined(_M_X64) || defined(_M_IX86)
#include <xmmintrin.h>
#define XLM_TEST_HAVE_FTZ 1

static inline void xlm_test_ftz_on(void) {
    _mm_setcsr(_mm_getcsr() | 0x8040u); /* FTZ and DAZ */
}

static inline int xlm_test_ftz_any(void) {
    return (_mm_getcsr() & 0x8040u) != 0;
}

static inline int xlm_test_ftz_all(void) {
    return (_mm_getcsr() & 0x8040u) == 0x8040u;
}
#elif defined(__aarch64__) || defined(_M_ARM64)
#include <stdint.h>
#define XLM_TEST_HAVE_FTZ 1
#if defined(_MSC_VER) && !defined(__clang__)
#include <intrin.h>
#define XLM_TEST_FPCR 0x5A20 /* ARM64_SYSREG(3, 3, 4, 4, 0) */

static inline uint64_t xlm_test_fpcr(void) {
    return (uint64_t)_ReadStatusReg(XLM_TEST_FPCR);
}

static inline void xlm_test_set_fpcr(uint64_t v) {
    _WriteStatusReg(XLM_TEST_FPCR, (__int64)v);
}
#else
static inline uint64_t xlm_test_fpcr(void) {
    uint64_t v;
    __asm__ volatile("mrs %0, fpcr" : "=r"(v));
    return v;
}

static inline void xlm_test_set_fpcr(uint64_t v) {
    __asm__ volatile("msr fpcr, %0" : : "r"(v));
}
#endif
static inline void xlm_test_ftz_on(void) {
    xlm_test_set_fpcr(xlm_test_fpcr() | (UINT64_C(1) << 24));
}

static inline int xlm_test_ftz_any(void) {
    return (int)((xlm_test_fpcr() >> 24) & 1);
}

static inline int xlm_test_ftz_all(void) {
    return xlm_test_ftz_any();
}
#else
static inline void xlm_test_ftz_on(void) {
}

static inline int xlm_test_ftz_any(void) {
    return 0;
}

static inline int xlm_test_ftz_all(void) {
    return 1;
}
#endif

#endif
