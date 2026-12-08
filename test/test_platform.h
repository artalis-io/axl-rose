/* Temporary files for tests and fuzz drivers, on POSIX and Windows.
 * Adapted from Inkleberry Finn's test/filesystem.h (same authors, Apache-2.0). */
#ifndef AXL_TEST_PLATFORM_H
#define AXL_TEST_PLATFORM_H

#include <stddef.h>
#include <stdio.h>
#include <string.h>

#ifdef _WIN32
#define WIN32_LEAN_AND_MEAN
#include <fcntl.h>
#include <io.h>
#include <limits.h>
#include <windows.h>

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
#include <stdlib.h>
#include <unistd.h>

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
