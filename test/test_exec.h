/* Test helpers shared by test_api and test_rerank: a caller executor over
 * fresh threads, and a non-default floating-point environment. */
#ifndef AXL_TEST_EXEC_H
#define AXL_TEST_EXEC_H

#include <fenv.h>
#include <pthread.h>
#include <stdint.h>

#include "axl.h"

/* Caller executor: static split of [0, n) over `context` fresh pthreads (at
 * most 16). While test_perturb_workers is set, its threads run tasks in the
 * perturbed environment below (new threads do not inherit the creator's on
 * every platform). */
typedef struct {
    axl_task_fn fn;
    void *arg;
    size_t b, e;
    int restored; /* the task left the thread's environment as it found it */
} test_slice;

static int caller_calls;
/* Written by the calling thread only: before pthread_create, after join. */
static int test_perturb_workers;
static int test_worker_restored = 1;
static void set_perturbed_fpenv(void);
static int fpenv_perturbed(void);

static void *test_slice_main(void *p) {
    test_slice *s = p;
    if (test_perturb_workers)
        set_perturbed_fpenv();
    if (s->b < s->e)
        s->fn(s->arg, s->b, s->e);
    s->restored = !test_perturb_workers || fpenv_perturbed();
    return NULL;
}

static void caller_for(void *context, size_t n, axl_task_fn fn, void *arg) {
    size_t t = (size_t)(uintptr_t)context;
    caller_calls++;
    pthread_t th[16];
    test_slice sl[16];
    pthread_attr_t attr;
    pthread_attr_init(&attr);
    pthread_attr_setstacksize(&attr, 1u << 20);
    for (size_t i = 0; i < t; i++) {
        sl[i] = (test_slice){fn, arg, n * i / t, n * (i + 1) / t, 1};
        pthread_create(&th[i], &attr, test_slice_main, &sl[i]);
    }
    for (size_t i = 0; i < t; i++) {
        pthread_join(th[i], NULL);
        if (!sl[i].restored)
            test_worker_restored = 0;
    }
    pthread_attr_destroy(&attr);
}

/* Rounding upward plus flush-to-zero (and denormals-are-zero on x86): each
 * changes canonical bits if the library ran in it. */
#if defined(__aarch64__)
static uint64_t test_fpcr(void) {
    uint64_t v;
    __asm__ volatile("mrs %0, fpcr" : "=r"(v));
    return v;
}

static void test_set_fpcr(uint64_t v) {
    __asm__ volatile("msr fpcr, %0" : : "r"(v));
}

#define TEST_FTZ_ON() test_set_fpcr(test_fpcr() | (UINT64_C(1) << 24))
#define TEST_FTZ_IS_ON() ((test_fpcr() >> 24) & 1)
#elif defined(__x86_64__) || defined(__i386__)
#include <xmmintrin.h>
#define TEST_FTZ_ON() _mm_setcsr(_mm_getcsr() | 0x8040u)
#define TEST_FTZ_IS_ON() ((_mm_getcsr() & 0x8040u) == 0x8040u)
#else
#define TEST_FTZ_ON() ((void)0)
#define TEST_FTZ_IS_ON() 1
#endif

static void set_perturbed_fpenv(void) {
    fesetround(FE_UPWARD);
    TEST_FTZ_ON();
}

/* Calling thread only: perturbs its environment and that of the executor
 * threads it starts from now on. reset_fpenv restores the saved one
 * (fesetenv(FE_DFL_ENV) is a no-op with MinGW-w64 on UCRT). */
static fenv_t test_saved_fpenv;

static void perturb_fpenv(void) {
    fegetenv(&test_saved_fpenv);
    set_perturbed_fpenv();
    test_perturb_workers = 1;
}

static int fpenv_perturbed(void) {
    return fegetround() == FE_UPWARD && TEST_FTZ_IS_ON();
}

static void reset_fpenv(void) {
    fesetenv(&test_saved_fpenv);
    test_perturb_workers = 0;
}

#endif
