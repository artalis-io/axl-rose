/* Test and fuzz-driver infrastructure on POSIX and Windows (MinGW-w64, MSVC,
 * clang-cl): temporary files, threads, a timer, file existence. The library
 * itself does not use these. Temporary files and threads are adapted from
 * Inkleberry Finn's test/filesystem.h and test/platform.h (same authors,
 * Apache-2.0). Includers on POSIX define _POSIX_C_SOURCE first. */
#ifndef AXL_TEST_PLATFORM_H
#define AXL_TEST_PLATFORM_H

#include <stddef.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <time.h>

/* Seconds from an arbitrary origin, for timing reports. */
static inline double axl_test_seconds(void) {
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

/* A thread; the record must stay alive until axl_test_thread_join. */
typedef struct {
    HANDLE handle;
    void *(*run)(void *);
    void *arg;
} axl_test_thread;

static inline unsigned __stdcall axl_test_thread_entry(void *p) {
    axl_test_thread *t = p;
    t->run(t->arg);
    return 0;
}

static inline int axl_test_thread_start(axl_test_thread *t, void *(*run)(void *), void *arg,
                                        size_t stack) {
    t->run = run;
    t->arg = arg;
    t->handle = (HANDLE)_beginthreadex(NULL, (unsigned)stack, axl_test_thread_entry, t, 0, NULL);
    return t->handle ? 0 : -1;
}

static inline void axl_test_thread_join(axl_test_thread *t) {
    WaitForSingleObject(t->handle, INFINITE);
    CloseHandle(t->handle);
}

static inline int axl_test_exists(const char *path) {
    struct _stat st;
    return _stat(path, &st) == 0;
}

#define AXL_TEST_PATH_MAX MAX_PATH

/* Creates an empty file in the user's temporary directory and opens it for
 * writing in binary mode; returns the descriptor, or -1. */
static inline int axl_test_temp(char *path, size_t capacity) {
    char directory[MAX_PATH];
    if (capacity < MAX_PATH || !GetTempPathA(MAX_PATH, directory) ||
        !GetTempFileNameA(directory, "axl", 0, path))
        return -1;
    return _open(path, _O_RDWR | _O_BINARY);
}

static inline int axl_test_write(int fd, const void *data, size_t bytes) {
    return bytes > INT_MAX ? -1 : _write(fd, data, (unsigned)bytes);
}

static inline int axl_test_close(int fd) {
    return _close(fd);
}

static inline int axl_test_remove(const char *path) {
    return remove(path);
}
#else
#include <pthread.h>
#include <stdlib.h>
#include <sys/stat.h>
#include <unistd.h>

typedef struct {
    pthread_t id;
} axl_test_thread;

static inline int axl_test_thread_start(axl_test_thread *t, void *(*run)(void *), void *arg,
                                        size_t stack) {
    pthread_attr_t attr;
    if (pthread_attr_init(&attr))
        return -1;
    int r = (stack && pthread_attr_setstacksize(&attr, stack)) ||
            pthread_create(&t->id, &attr, run, arg);
    pthread_attr_destroy(&attr);
    return r ? -1 : 0;
}

static inline void axl_test_thread_join(axl_test_thread *t) {
    pthread_join(t->id, NULL);
}

static inline int axl_test_exists(const char *path) {
    struct stat st;
    return stat(path, &st) == 0;
}

#define AXL_TEST_PATH_MAX 64

static inline int axl_test_temp(char *path, size_t capacity) {
    const char pattern[] = "/tmp/axl-test-XXXXXX";
    if (capacity < sizeof pattern)
        return -1;
    memcpy(path, pattern, sizeof pattern);
    return mkstemp(path);
}

static inline int axl_test_write(int fd, const void *data, size_t bytes) {
    return (int)write(fd, data, bytes);
}

static inline int axl_test_close(int fd) {
    return close(fd);
}

static inline int axl_test_remove(const char *path) {
    return unlink(path);
}
#endif

#endif
