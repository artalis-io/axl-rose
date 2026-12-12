/*
 * The internal thread pool (XLM_EXEC_POOL), on POSIX threads or Win32.
 * formal/pool/Pool.tla models its protocol: one mutex, two condition
 * variables with broadcast and spurious wakeups, a generation counter and
 * chunk claiming. Both platforms run the same protocol through the thin
 * wrappers below.
 * Copyright 2026 Artalis. Licensed under the Apache License, Version 2.0.
 */
#if !defined(_WIN32)
#define _POSIX_C_SOURCE 200809L
#endif
#include "internal.h"

/* Worker stack: attention keeps a 32 KiB score row on the stack. */
#define POOL_STACK (1u << 20)

/* ---- platform: mutex, condition variable, thread -------------------------------- */

#if defined(_WIN32)
#define WIN32_LEAN_AND_MEAN
#define NOMINMAX
#include <process.h>
#include <windows.h>

typedef SRWLOCK pool_mutex;
typedef CONDITION_VARIABLE pool_cond;
typedef HANDLE pool_thread;

static bool mutex_init(pool_mutex *m) {
    InitializeSRWLock(m);
    return true;
}

static void mutex_destroy(pool_mutex *m) {
    (void)m; /* SRW locks need no cleanup */
}

static void mutex_lock(pool_mutex *m) {
    AcquireSRWLockExclusive(m);
}

static void mutex_unlock(pool_mutex *m) {
    ReleaseSRWLockExclusive(m);
}

static bool cond_init(pool_cond *c) {
    InitializeConditionVariable(c);
    return true;
}

static void cond_destroy(pool_cond *c) {
    (void)c;
}

/* May wake spuriously, like pthread_cond_wait; callers wait in a loop. */
static void cond_wait(pool_cond *c, pool_mutex *m) {
    SleepConditionVariableSRW(c, m, INFINITE, 0);
}

static void cond_broadcast(pool_cond *c) {
    WakeAllConditionVariable(c);
}

static void pool_main(void *arg);

static unsigned __stdcall thread_entry(void *arg) {
    pool_main(arg);
    return 0;
}

static bool thread_create(pool_thread *t, void *arg) {
    /* _beginthreadex (not CreateThread) initialises the C runtime's
     * per-thread state, including the floating-point environment. */
    uintptr_t h = _beginthreadex(NULL, POOL_STACK, thread_entry, arg, 0, NULL);
    *t = (HANDLE)h;
    return h != 0;
}

static void thread_join(pool_thread t) {
    WaitForSingleObject(t, INFINITE);
    CloseHandle(t);
}
#else
#include <pthread.h>

typedef pthread_mutex_t pool_mutex;
typedef pthread_cond_t pool_cond;
typedef pthread_t pool_thread;

static bool mutex_init(pool_mutex *m) {
    return pthread_mutex_init(m, NULL) == 0;
}

static void mutex_destroy(pool_mutex *m) {
    pthread_mutex_destroy(m);
}

static void mutex_lock(pool_mutex *m) {
    pthread_mutex_lock(m);
}

static void mutex_unlock(pool_mutex *m) {
    pthread_mutex_unlock(m);
}

static bool cond_init(pool_cond *c) {
    return pthread_cond_init(c, NULL) == 0;
}

static void cond_destroy(pool_cond *c) {
    pthread_cond_destroy(c);
}

static void cond_wait(pool_cond *c, pool_mutex *m) {
    pthread_cond_wait(c, m);
}

static void cond_broadcast(pool_cond *c) {
    pthread_cond_broadcast(c);
}

static void pool_main(void *arg);

static void *thread_entry(void *arg) {
    pool_main(arg);
    return NULL;
}

static bool thread_create(pool_thread *t, void *arg) {
    pthread_attr_t attr;
    if (pthread_attr_init(&attr))
        return false;
    bool ok = !pthread_attr_setstacksize(&attr, POOL_STACK) &&
              !pthread_create(t, &attr, thread_entry, arg);
    pthread_attr_destroy(&attr);
    return ok;
}

static void thread_join(pool_thread t) {
    pthread_join(t, NULL);
}
#endif

/* ---- bounded thread pool --------------------------------------------------------
 * Workers and the calling thread claim chunks of the current job under the
 * mutex. A generation counter wakes idle workers for each job; the caller
 * returns once every index has been processed. */

struct xlm_pool {
    pool_thread *threads;
    size_t count, started;
    pool_mutex mu;
    pool_cond work_cv, done_cv;
    xlm_task_fn fn;
    void *arg;
    size_t total, next, chunk, done;
    unsigned long generation;
    int stop;
};

static void pool_work(xlm_pool *p) {
    for (;;) {
        mutex_lock(&p->mu);
        if (p->next >= p->total) {
            mutex_unlock(&p->mu);
            return;
        }
        size_t b = p->next, e = xlm_pool_claim_end(b, p->total, p->chunk);
        p->next = e;
        xlm_task_fn fn = p->fn;
        void *arg = p->arg;
        mutex_unlock(&p->mu);
        fn(arg, b, e);
        mutex_lock(&p->mu);
        p->done += e - b;
        if (p->done == p->total)
            cond_broadcast(&p->done_cv);
        mutex_unlock(&p->mu);
    }
}

static void pool_main(void *arg) {
    xlm_pool *p = arg;
    unsigned long seen = 0;
    xlm_fpenv_default(); /* library-owned thread: canonical numerics */
    mutex_lock(&p->mu);
    for (;;) {
        while (!p->stop && p->generation == seen)
            cond_wait(&p->work_cv, &p->mu);
        if (p->stop)
            break;
        seen = p->generation;
        mutex_unlock(&p->mu);
        pool_work(p);
        mutex_lock(&p->mu);
    }
    mutex_unlock(&p->mu);
}

void xlm_pool_for(void *context, size_t n, xlm_task_fn fn, void *arg) {
    xlm_pool *p = context;
    if (!n)
        return;
    mutex_lock(&p->mu);
    p->fn = fn;
    p->arg = arg;
    p->total = n;
    p->next = 0;
    p->done = 0;
    p->chunk = xlm_pool_chunk(n, p->count + 1);
    p->generation++;
    cond_broadcast(&p->work_cv);
    mutex_unlock(&p->mu);
    pool_work(p);
    mutex_lock(&p->mu);
    while (p->done < p->total)
        cond_wait(&p->done_cv, &p->mu);
    mutex_unlock(&p->mu);
}

void xlm_pool_destroy(xlm_pool *p, const xlm_alloc *a) {
    if (!p)
        return;
    mutex_lock(&p->mu);
    p->stop = 1;
    cond_broadcast(&p->work_cv);
    mutex_unlock(&p->mu);
    for (size_t i = 0; i < p->started; i++)
        thread_join(p->threads[i]);
    cond_destroy(&p->work_cv);
    cond_destroy(&p->done_cv);
    mutex_destroy(&p->mu);
    xlm_free(a, p->threads);
    xlm_free(a, p);
}

xlm_status xlm_pool_create(const xlm_alloc *a, size_t workers, xlm_pool **out) {
    *out = NULL;
    xlm_pool *p = xlm_calloc(a, 1, sizeof *p);
    if (!p)
        return xlm_fail(XLM_ERROR_OUT_OF_MEMORY, "session: out of memory");
    p->count = workers;
    if (!mutex_init(&p->mu)) {
        xlm_free(a, p);
        return xlm_fail(XLM_ERROR_INTERNAL, "session: cannot initialise pool synchronisation");
    }
    if (!cond_init(&p->work_cv)) {
        mutex_destroy(&p->mu);
        xlm_free(a, p);
        return xlm_fail(XLM_ERROR_INTERNAL, "session: cannot initialise pool synchronisation");
    }
    if (!cond_init(&p->done_cv)) {
        cond_destroy(&p->work_cv);
        mutex_destroy(&p->mu);
        xlm_free(a, p);
        return xlm_fail(XLM_ERROR_INTERNAL, "session: cannot initialise pool synchronisation");
    }
    p->threads = xlm_calloc(a, workers ? workers : 1, sizeof *p->threads);
    if (!p->threads) {
        xlm_pool_destroy(p, a);
        return xlm_fail(XLM_ERROR_OUT_OF_MEMORY, "session: out of memory");
    }
    for (size_t i = 0; i < workers; i++) {
        if (!thread_create(&p->threads[i], p)) {
            xlm_pool_destroy(p, a);
            return xlm_fail(XLM_ERROR_INTERNAL, "session: cannot start worker thread %zu", i);
        }
        p->started++;
    }
    *out = p;
    return XLM_OK;
}
