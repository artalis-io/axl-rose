/* Test helpers shared by test_api and test_rerank: a caller executor over
 * fresh threads, and a non-default floating-point environment. */
#ifndef XLM_TEST_EXEC_H
#define XLM_TEST_EXEC_H

#include <fenv.h>
#include <stdint.h>

#include "xlm.h"
#include "test_platform.h"

/* Caller executor: static split of [0, n) over `context` fresh threads (at
 * most 16). While test_perturb_workers is set, its threads run tasks in the
 * perturbed environment below (new threads do not inherit the creator's on
 * every platform). */
typedef struct {
    xlm_task_fn fn;
    void *arg;
    size_t b, e;
    int restored; /* the task left the thread's environment as it found it */
} test_slice;

static int caller_calls;
/* The stack xlm.h promises is enough for executor threads: 256 KiB. */
#define TEST_EXEC_STACK (256u << 10)
/* Written by the calling thread only: before a thread starts, after join. */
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

static void caller_for(void *context, size_t n, xlm_task_fn fn, void *arg) {
    size_t t = (size_t)(uintptr_t)context;
    caller_calls++;
    xlm_test_thread th[16];
    test_slice sl[16];
    for (size_t i = 0; i < t; i++) {
        sl[i] = (test_slice){fn, arg, n * i / t, n * (i + 1) / t, 1};
        if (xlm_test_thread_start(&th[i], test_slice_main, &sl[i], TEST_EXEC_STACK))
            abort(); /* a test executor that cannot start threads cannot test anything */
    }
    for (size_t i = 0; i < t; i++) {
        xlm_test_thread_join(&th[i]);
        if (!sl[i].restored)
            test_worker_restored = 0;
    }
}

/* Rounding upward plus flush-to-zero (and denormals-are-zero on x86): each
 * changes canonical bits if the library ran in it. */
#define TEST_FTZ_ON() xlm_test_ftz_on()
#define TEST_FTZ_IS_ON() xlm_test_ftz_all()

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
