/*
 * Shared driver for the fuzz targets. With -DAXL_LIBFUZZER the target is a
 * libFuzzer entry point. Otherwise main() replays every file in the corpus
 * directories given on the command line and then runs a fixed number of
 * seeded byte mutations of each seed, so `make check` exercises the target
 * deterministically without libFuzzer.
 */
#ifndef AXL_FUZZ_DRIVER_H
#define AXL_FUZZ_DRIVER_H

#if !defined(_WIN32)
#define _POSIX_C_SOURCE 200809L
#include <dirent.h>
#else
#ifndef WIN32_LEAN_AND_MEAN
#define WIN32_LEAN_AND_MEAN
#endif
#include <windows.h>
#endif
#include <stddef.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

int LLVMFuzzerTestOneInput(const uint8_t *data, size_t size);
/* Optional per-target setup from argv (e.g. a tokenizer.json path). */
int axl_fuzz_setup(int argc, char **argv);

#ifndef AXL_LIBFUZZER
static uint64_t fuzz_rng = 0x2545F4914F6CDD1Dull;

static uint64_t fuzz_next(void) {
    fuzz_rng ^= fuzz_rng << 13;
    fuzz_rng ^= fuzz_rng >> 7;
    fuzz_rng ^= fuzz_rng << 17;
    return fuzz_rng;
}

static void fuzz_mutate_run(const uint8_t *seed, size_t n, int rounds) {
    uint8_t *buf = malloc(n + 64);
    for (int r = 0; r < rounds; r++) {
        size_t len = n;
        memcpy(buf, seed, n);
        int edits = 1 + (int)(fuzz_next() % 8);
        for (int e = 0; e < edits; e++) {
            size_t pos = len ? (size_t)(fuzz_next() % len) : 0;
            switch (fuzz_next() % 4) {
            case 0:
                if (len)
                    buf[pos] = (uint8_t)fuzz_next();
                break; /* overwrite */
            case 1:
                if (len)
                    buf[pos] ^= (uint8_t)(1u << (fuzz_next() % 8));
                break; /* bit flip */
            case 2:
                if (len > 1) {
                    memmove(buf + pos, buf + pos + 1, len - pos - 1);
                    len--;
                }
                break; /* delete */
            default:
                if (len < n + 63) {
                    memmove(buf + pos + 1, buf + pos, len - pos);
                    buf[pos] = (uint8_t)fuzz_next();
                    len++;
                }
            }
        }
        if (fuzz_next() % 8 == 0 && len)
            len = (size_t)(fuzz_next() % len); /* truncate */
        LLVMFuzzerTestOneInput(buf, len);
    }
    free(buf);
}

/* Replays one seed file and its mutations; returns 1 if it was read. */
static int fuzz_seed(const char *dir, const char *name) {
    if (name[0] == '.')
        return 0;
    char path[4096];
    snprintf(path, sizeof path, "%s/%s", dir, name);
    FILE *f = fopen(path, "rb");
    if (!f)
        return 0;
    uint8_t *buf = malloc(1 << 20);
    if (!buf) {
        fclose(f);
        return 0;
    }
    size_t n = fread(buf, 1, 1 << 20, f);
    fclose(f);
    LLVMFuzzerTestOneInput(buf, n);
    fuzz_mutate_run(buf, n, 2000);
    free(buf);
    return 1;
}

int main(int argc, char **argv) {
    int first = axl_fuzz_setup(argc, argv);
    if (first < 0)
        return 1;
    size_t files = 0;
    for (int i = first; i < argc; i++) {
#if defined(_WIN32)
        char pattern[4096];
        snprintf(pattern, sizeof pattern, "%s/*", argv[i]);
        WIN32_FIND_DATAA fd;
        HANDLE h = FindFirstFileA(pattern, &fd);
        if (h == INVALID_HANDLE_VALUE)
            continue;
        do
            if (!(fd.dwFileAttributes & FILE_ATTRIBUTE_DIRECTORY))
                files += (size_t)fuzz_seed(argv[i], fd.cFileName);
        while (FindNextFileA(h, &fd));
        FindClose(h);
#else
        DIR *d = opendir(argv[i]);
        if (!d)
            continue;
        struct dirent *de;
        while ((de = readdir(d)))
            files += (size_t)fuzz_seed(argv[i], de->d_name);
        closedir(d);
#endif
    }
    printf("%s: %zu seeds replayed with 2000 mutations each\n", argv[0], files);
    return 0;
}
#endif
#endif
