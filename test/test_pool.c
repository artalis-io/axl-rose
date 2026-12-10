/*
 * Internal thread pool (src/engine/pool.c), without a model, on every
 * platform: each index of each job runs exactly once, over many jobs and
 * worker counts; worker threads run in the default floating-point
 * environment whatever their creator's; creation fails cleanly when an
 * allocation fails. The protocol itself is model-checked (formal/pool).
 */
#define _POSIX_C_SOURCE 200809L
#include <fenv.h>
#include <stdatomic.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <time.h>

#include "internal.h"
#include "test_platform.h"

static int failures;
#define CHECK(c, ...)                                                                              \
    do {                                                                                           \
        if (!(c)) {                                                                                \
            fprintf(stderr, "FAIL %s:%d: ", __FILE__, __LINE__);                                   \
            fprintf(stderr, __VA_ARGS__);                                                          \
            fprintf(stderr, "\n");                                                                 \
            failures++;                                                                            \
        }                                                                                          \
    } while (0)

static axl_alloc A;

/* Flush-to-zero (and denormals-are-zero on x86) of the calling thread. */
#define FTZ_ON() axl_test_ftz_on()
#define FTZ_ANY() axl_test_ftz_any()
#define FTZ_ALL() axl_test_ftz_all()

/* ---- coverage: every index exactly once -------------------------------------------- */

typedef struct {
    unsigned char *hits;
    atomic_size_t calls;
} cover;

static void cover_task(void *arg, size_t begin, size_t end) {
    cover *c = arg;
    atomic_fetch_add(&c->calls, 1);
    for (size_t i = begin; i < end; i++)
        c->hits[i]++; /* chunks are disjoint: no two tasks touch one index */
}

static void test_cover(void) {
    static const size_t workers[] = {0, 1, 3, 7, 15};
    static const size_t sizes[] = {0, 1, 2, 3, 7, 16, 63, 64, 65, 1000, 4097};
    unsigned char *hits = malloc(4097);
    if (!hits)
        return;
    size_t jobs = 0;
    for (size_t w = 0; w < sizeof workers / sizeof *workers; w++) {
        axl_pool *p = NULL;
        CHECK(axl_pool_create(&A, workers[w], &p) == AXL_OK && p, "create %zu workers", workers[w]);
        if (!p)
            continue;
        for (int round = 0; round < 40; round++)
            for (size_t k = 0; k < sizeof sizes / sizeof *sizes; k++) {
                size_t n = sizes[k];
                cover c = {hits, 0};
                memset(hits, 0, 4097);
                axl_pool_for(p, n, cover_task, &c);
                size_t wrong = 0;
                for (size_t i = 0; i < 4097; i++)
                    wrong += hits[i] != (i < n);
                CHECK(!wrong, "%zu workers, n=%zu: %zu indices not run exactly once", workers[w], n,
                      wrong);
                CHECK(n || atomic_load(&c.calls) == 0, "empty job ran a task");
                jobs++;
            }
        axl_pool_destroy(p, &A);
    }
    free(hits);
    printf("pool: %zu jobs over 0..15 workers, every index exactly once\n", jobs);
}

/* ---- floating-point environment of worker threads ---------------------------------- */

static _Thread_local int on_caller;

typedef struct {
    atomic_size_t worker_tasks, worker_default, caller_tasks;
} fpcheck;

static void fp_task(void *arg, size_t begin, size_t end) {
    fpcheck *f = arg;
    (void)begin, (void)end;
    if (on_caller) {
        /* Leave the chunks to the workers for a while, so they are exercised. */
        clock_t t0 = clock();
        while (!atomic_load(&f->worker_tasks) && clock() - t0 < 2 * CLOCKS_PER_SEC)
            ;
        atomic_fetch_add(&f->caller_tasks, 1);
        return;
    }
    atomic_fetch_add(&f->worker_tasks, 1);
    if (fegetround() == FE_TONEAREST && !FTZ_ANY())
        atomic_fetch_add(&f->worker_default, 1);
}

static void test_fpenv(void) {
    fenv_t saved;
    fegetenv(&saved);
    on_caller = 1;
    /* The creator runs with a non-default rounding mode; new threads may
     * inherit it (Linux), so the pool must reset it on its workers. */
    CHECK(fesetround(FE_UPWARD) == 0, "set rounding");
    FTZ_ON();
    axl_pool *p = NULL;
    CHECK(axl_pool_create(&A, 3, &p) == AXL_OK && p, "create");
    fpcheck f = {0, 0, 0};
    if (p) {
        for (int round = 0; round < 20; round++)
            axl_pool_for(p, 256, fp_task, &f);
        axl_pool_destroy(p, &A);
    }
    fesetenv(&saved);
    on_caller = 0;
    size_t wt = atomic_load(&f.worker_tasks), wd = atomic_load(&f.worker_default);
    CHECK(wt > 0, "no task ran on a worker thread");
    CHECK(wd == wt, "%zu of %zu worker tasks ran outside the default rounding mode", wt - wd, wt);
    printf("pool: %zu worker tasks, all in the default floating-point environment\n", wt);
}

/* ---- the floating-point guard itself ----------------------------------------------- */

/* axl_fpenv_enter must reach the default environment from a perturbed one and
 * axl_fpenv_leave must restore the perturbation, on every C library. */
static void test_fpenv_guard(void) {
    fenv_t saved;
    fegetenv(&saved);
    fesetround(FE_UPWARD);
    FTZ_ON();
    CHECK(fegetround() == FE_UPWARD && FTZ_ALL(), "perturbation did not apply");
    axl_fpenv e;
    axl_fpenv_enter(&e);
    CHECK(fegetround() == FE_TONEAREST, "guard: rounding mode %d, not to nearest", fegetround());
    CHECK(!FTZ_ANY(), "guard: flush-to-zero or denormals-are-zero still set");
    axl_fpenv_leave(&e);
    CHECK(fegetround() == FE_UPWARD && FTZ_ALL(), "guard did not restore the caller's environment");
    fesetenv(&saved);
    printf("fpenv: guard reaches the default environment and restores the caller's\n");
}

/* FEAT_AFP (Armv8.7): FPCR bits 0-2 are FIZ (flush subnormal inputs to zero),
 * AH (alternate handling) and NEP (output element preservation). They are
 * RES0 without the feature, so a write that does not stick means it is
 * absent and the test is skipped. Where it is present: FIZ really flushes
 * inputs outside the guard, the guard clears all three bits and keeps
 * subnormal inputs, and axl_fpenv_leave restores the caller's bits. */
static void test_fpenv_afp(void) {
#if (defined(__aarch64__) || defined(_M_ARM64))
    const uint64_t fiz = 1, afp = 7;
    uint64_t before = axl_test_fpcr();
    axl_test_set_fpcr(before | fiz);
    if (!(axl_test_fpcr() & fiz)) {
        axl_test_set_fpcr(before);
        printf("fpenv: FEAT_AFP absent (FPCR.FIZ does not stick), AFP test skipped\n");
        return;
    }
    volatile float tiny = 1e-40f, one = 1.0f; /* subnormal */
    volatile float flushed = tiny * one;
    axl_test_set_fpcr(before | afp);
    CHECK((axl_test_fpcr() & afp) == afp, "AFP: FIZ, AH and NEP did not all stick");
    axl_fpenv e;
    axl_fpenv_enter(&e);
    uint64_t inside = axl_test_fpcr();
    volatile float kept = tiny * one;
    axl_fpenv_leave(&e);
    uint64_t after = axl_test_fpcr();
    axl_test_set_fpcr(before);
    CHECK(flushed == 0.0f, "AFP: FIZ set but a subnormal input was not flushed");
    CHECK((inside & afp) == 0, "guard: FPCR bits 0-2 still %u", (unsigned)(inside & afp));
    CHECK(kept == 1e-40f, "guard: a subnormal input was flushed (%g)", (double)kept);
    CHECK((after & afp) == afp, "guard did not restore the caller's FIZ, AH and NEP");
    printf("fpenv: FEAT_AFP present; guard checked against FIZ, AH and NEP\n");
#endif
}

/* ---- allocation failure ------------------------------------------------------------ */

typedef struct {
    size_t calls, fail_at, live;
} counter;

static void *c_alloc(void *ctx, size_t n) {
    counter *c = ctx;
    if (c->calls++ == c->fail_at)
        return NULL;
    void *p = malloc(n);
    c->live += p != NULL;
    return p;
}

static void *c_realloc(void *ctx, void *p, size_t n) {
    counter *c = ctx;
    if (c->calls++ == c->fail_at)
        return NULL;
    void *q = realloc(p, n);
    c->live += p == NULL && q != NULL;
    return q;
}

static void c_free(void *ctx, void *p) {
    counter *c = ctx;
    c->live -= p != NULL;
    free(p);
}

static void test_alloc_failure(void) {
    for (size_t k = 0; k < 4; k++) {
        counter c = {0, k, 0};
        axl_model_options mo = AXL_MODEL_OPTIONS_INIT; /* for a valid allocator struct */
        axl_allocator in = mo.allocator;
        in.context = &c;
        in.allocate = c_alloc;
        in.reallocate = c_realloc;
        in.release = c_free;
        axl_alloc a;
        CHECK(axl_alloc_init(&a, &in) == AXL_OK, "allocator");
        axl_pool *p = NULL;
        axl_status st = axl_pool_create(&a, 2, &p);
        if (st == AXL_OK) {
            unsigned char hits[10] = {0};
            cover cv = {hits, 0};
            axl_pool_for(p, 10, cover_task, &cv);
            CHECK(!memchr(hits, 0, 10), "allocation %zu: job incomplete", k);
            axl_pool_destroy(p, &a);
        } else
            CHECK(st == AXL_ERROR_OUT_OF_MEMORY && !p, "allocation %zu: status %d", k, (int)st);
        CHECK(c.live == 0, "allocation %zu: %zu blocks leaked", k, c.live);
    }
    axl_pool_destroy(NULL, &A); /* no-op */
}

int main(void) {
    axl_alloc_init(&A, NULL);
    test_cover();
    test_fpenv_guard();
    test_fpenv_afp();
    test_fpenv();
    test_alloc_failure();
    if (failures) {
        fprintf(stderr, "%d failure(s)\n", failures);
        return 1;
    }
    printf("test_pool: ok\n");
    return 0;
}
