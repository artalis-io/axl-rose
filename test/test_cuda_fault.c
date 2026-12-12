/*
 * CUDA backend failure behaviour (E6), through the public API:
 *
 *   test_cuda_fault ARTEFACTS_DIR [DEVICE]
 *
 * 1. Device selection: malformed and absent devices are rejected with
 *    XLM_ERROR_INVALID_ARGUMENT, no session, and the caller's current device
 *    unchanged.
 * 2. A pending launch error left by the caller (invalid launch configuration)
 *    is cleared, not reported, and the result passes the tolerance gate.
 * 3. Device out of memory (XLM_TEST_GPU_OOM=1, discrete GPUs only): device
 *    memory is filled so that session creation fails at several points
 *    (context objects, weights, workspace). Each failure is
 *    XLM_ERROR_OUT_OF_MEMORY with no session and no device memory leaked. A
 *    forward pass under memory pressure either succeeds or fails cleanly, and
 *    the same session works once memory is released.
 * 4. A sticky device fault (an illegal address from a PTX kernel the test
 *    loads; it corrupts the CUDA context): every later GPU call returns an
 *    error instead of crashing or hanging, a new GPU session is refused,
 *    freeing the session returns, and a CPU session still works.
 *
 * Step 4 runs last: after it the process has no usable CUDA context. Do not
 * run this program under compute-sanitizer (the fault is intentional).
 */
#define _POSIX_C_SOURCE 200809L
#include <math.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#include <cuda_runtime_api.h>

#include "xlm.h"
#include "test_platform.h"

static int failures;
#define CHECK(c, ...)                                                                              \
    do {                                                                                           \
        if (!(c)) {                                                                                \
            fprintf(stderr, "FAIL %s:%d: ", __FILE__, __LINE__);                                   \
            fprintf(stderr, __VA_ARGS__);                                                          \
            fprintf(stderr, " [%s]\n", xlm_last_error());                                          \
            failures++;                                                                            \
        }                                                                                          \
    } while (0)

#define MIB ((size_t)1 << 20)

static const char *TEXTS[2] = {
    "The use of apixaban is not recommended in patients receiving concomitant systemic treatment.",
    "A munkáltató felmondása esetén a felmondási idő legkorábban a betegség miatti "
    "keresőképtelenség lejártát követő napon kezdődik."};

/* st.global.u32 [p], 1: an illegal address for p = 16, and an invalid launch
 * with more than 1,024 threads per block. JIT-compiled by the driver. */
static const char PTX[] = ".version 8.0\n"
                          ".target sm_75\n"
                          ".address_size 64\n"
                          ".visible .entry xlm_fault(.param .u64 p)\n"
                          "{\n"
                          "  .reg .u64 %rd<2>;\n"
                          "  .reg .u32 %r<2>;\n"
                          "  ld.param.u64 %rd1, [p];\n"
                          "  mov.u32 %r1, 1;\n"
                          "  st.global.u32 [%rd1], %r1;\n"
                          "  ret;\n"
                          "}\n";

static cudaKernel_t fault_kernel;

static cudaError_t launch_fault(unsigned threads, unsigned long long address) {
    void *args[1] = {&address};
    dim3 grid = {1, 1, 1}, block = {threads, 1, 1};
    return cudaLaunchKernel((const void *)fault_kernel, grid, block, args, 0, 0);
}

static int current_device(void) {
    int d = -1;
    return cudaGetDevice(&d) == cudaSuccess ? d : -1;
}

static size_t device_free(void) {
    size_t f = 0, t = 0;
    return cudaMemGetInfo(&f, &t) == cudaSuccess ? f : 0;
}

static double cosine(const float *a, const float *b) {
    double d = 0, na = 0, nb = 0;
    for (size_t k = 0; k < 1024; k++) {
        d += (double)a[k] * b[k];
        na += (double)a[k] * a[k];
        nb += (double)b[k] * b[k];
    }
    return d / (sqrt(na) * sqrt(nb));
}

/* Embeds TEXTS and checks the dense rows against ref (when given) with the
 * backend gate. Returns the status; *out (when given) keeps the result. */
static xlm_status embed(xlm_session *s, const xlm_embedding *ref, const char *what,
                        xlm_embedding **out) {
    xlm_string t[2] = {{TEXTS[0], strlen(TEXTS[0])}, {TEXTS[1], strlen(TEXTS[1])}};
    xlm_embedding *e = (xlm_embedding *)1;
    xlm_status st = xlm_embed(s, t, 2, NULL, &e);
    if (st) {
        CHECK(!e, "%s: failed embed left a result", what);
        return st;
    }
    for (size_t i = 0; ref && i < 2; i++)
        CHECK(e[i].tokens == ref[i].tokens && cosine(e[i].dense, ref[i].dense) >= 0.99999,
              "%s: text %zu outside the gate (cos %.9f)", what, i,
              cosine(e[i].dense, ref[i].dense));
    if (out)
        *out = e;
    else
        xlm_embeddings_free(s, e, 2);
    return st;
}

/* ---- device memory filler ------------------------------------------------------------- */

enum { FILL_MAX = 8192 };

static void *fill_block[FILL_MAX];
static size_t fill_count;

static void fill_release(void) {
    while (fill_count)
        cudaFree(fill_block[--fill_count]);
}

/* Allocates device memory until about `leave` bytes stay free; returns the free bytes. */
static size_t fill_leave(size_t leave) {
    fill_release();
    for (size_t chunk = 256 * MIB; chunk >= 2 * MIB; chunk /= 2) {
        while (fill_count < FILL_MAX) {
            size_t f = device_free();
            if (f < leave + chunk)
                break;
            if (cudaMalloc(&fill_block[fill_count], chunk) != cudaSuccess) {
                (void)cudaGetLastError();
                break;
            }
            fill_count++;
        }
    }
    return device_free();
}

/* ---- steps ---------------------------------------------------------------------------- */

static void test_devices(xlm_model *m) {
    int count = 0;
    CHECK(cudaGetDeviceCount(&count) == cudaSuccess, "device count");
    char absent[16];
    snprintf(absent, sizeof absent, "cuda:%d", count);
    const char *bad[] = {"cuda:", "cuda:-1", "cuda:1234", "cuda:0x", "cuda: 0", absent};
    int before = current_device();
    for (size_t i = 0; i < sizeof bad / sizeof *bad; i++) {
        xlm_session_options so = XLM_SESSION_OPTIONS_INIT;
        so.kernels = bad[i];
        xlm_session *s = (xlm_session *)1;
        CHECK(xlm_session_create(m, &so, &s) == XLM_ERROR_INVALID_ARGUMENT && !s, "\"%s\" rejected",
              bad[i]);
        CHECK(current_device() == before, "\"%s\" changed the current device", bad[i]);
    }
    printf("devices: %zu malformed or absent names rejected (%d device(s))\n",
           sizeof bad / sizeof *bad, count);
}

static void test_pending_error(xlm_session *gpu, const xlm_embedding *ref) {
    cudaError_t e = launch_fault(4096, 0), pending = cudaPeekAtLastError();
    CHECK(e != cudaSuccess && pending == e, "invalid launch: %s, pending %s", cudaGetErrorString(e),
          cudaGetErrorString(pending));
    CHECK(embed(gpu, ref, "after a pending launch error", NULL) == XLM_OK,
          "embed after a pending launch error");
    CHECK(cudaPeekAtLastError() == cudaSuccess, "pending launch error not cleared");
    printf("pending launch error (%s): cleared; embed within the gate\n", cudaGetErrorName(e));
}

static void test_oom(xlm_model *m, const char *device, xlm_session *gpu, const xlm_embedding *ref) {
    const char *env = getenv("XLM_TEST_GPU_OOM");
    struct cudaDeviceProp prop;
    int d = current_device();
    if (!env || strcmp(env, "1")) {
        printf("device out of memory: skipped (set XLM_TEST_GPU_OOM=1 on a dedicated GPU)\n");
        return;
    }
    if (cudaGetDeviceProperties(&prop, d) != cudaSuccess || prop.integrated) {
        printf("device out of memory: skipped (integrated GPU shares host memory)\n");
        return;
    }
    xlm_session_options so = XLM_SESSION_OPTIONS_INIT;
    so.kernels = device;

    /* Footprint of one session (weights, workspace, cuBLAS handle). */
    size_t f0 = device_free();
    xlm_session *s = NULL;
    CHECK(xlm_session_create(m, &so, &s) == XLM_OK, "footprint session");
    size_t footprint = f0 - device_free();
    xlm_session_free(s);
    printf("device out of memory: session footprint %.0f MiB, %.0f MiB free\n",
           (double)footprint / MIB, (double)f0 / MIB);

    /* Windows (WDDM) drivers may back device allocations with host memory once
     * the GPU is full ("sysmem fallback"): then device memory never runs out
     * and the levels below exercise oversubscription, not failure. */
    int fallback = 0;
    {
        void *probe = NULL;
        fill_leave(16 * MIB);
        if (cudaMalloc(&probe, footprint) == cudaSuccess) {
            fallback = 1;
            cudaFree(probe);
        }
        (void)cudaGetLastError();
        fill_release();
    }
    if (fallback)
        printf("device out of memory: allocations beyond free device memory succeed (driver "
               "sysmem fallback); creation failures are not reachable here\n");

    /* Creation under pressure: the deeper levels fail later in xlm_cuda_create. */
    size_t leave[] = {16 * MIB, footprint / 4, footprint * 3 / 4, footprint - 256 * MIB,
                      footprint - 32 * MIB};
    int failed = 0;
    for (size_t i = 0; i < sizeof leave / sizeof *leave; i++) {
        size_t avail = fill_leave(leave[i]);
        for (int rep = 0; rep < 2; rep++) {
            size_t before = device_free();
            s = (xlm_session *)1;
            xlm_status st = xlm_session_create(m, &so, &s);
            if (st == XLM_OK) {
                CHECK(s && embed(s, ref, "created under pressure", NULL) == XLM_OK,
                      "session created with %.0f MiB free fails", (double)avail / MIB);
                xlm_session_free(s);
                printf("  %.0f MiB free: created\n", (double)avail / MIB);
                break;
            }
            failed += rep == 0;
            CHECK(st == XLM_ERROR_OUT_OF_MEMORY && !s,
                  "%.0f MiB free: status %d, want out of memory", (double)avail / MIB, (int)st);
            size_t after = device_free();
            CHECK(after + 8 * MIB >= before, "%.0f MiB free: failed create leaked %.1f MiB",
                  (double)avail / MIB, ((double)before - (double)after) / MIB);
            if (rep == 0)
                printf("  %.0f MiB free: out of memory (%s); %.1f MiB not returned\n",
                       (double)avail / MIB, xlm_last_error(),
                       ((double)before - (double)after) / MIB);
        }
    }
    CHECK(fallback || failed >= 3, "only %d of the pressure levels failed", failed);

    /* A forward pass with no device memory left: cuBLAS may need scratch. */
    size_t avail = fill_leave(0);
    xlm_status st = embed(gpu, ref, "forward under pressure", NULL);
    CHECK(st == XLM_OK || st == XLM_ERROR_OUT_OF_MEMORY || st == XLM_ERROR_INTERNAL,
          "forward under pressure: status %d", (int)st);
    printf("  forward with %.0f MiB free: %s\n", (double)avail / MIB,
           st ? xlm_last_error() : "ok, within the gate");
    fill_release();
    CHECK(embed(gpu, ref, "after memory released", NULL) == XLM_OK, "session after pressure");
    printf("device out of memory: %d creation failure(s), each out of memory; session recovers\n",
           failed);
}

static void test_sticky(xlm_model *m, const char *device, xlm_session *gpu, xlm_session *cpu,
                        const xlm_embedding *ref) {
    CHECK(launch_fault(1, 16) == cudaSuccess, "fault kernel launch");
    cudaError_t e = cudaDeviceSynchronize();
    CHECK(e == cudaErrorIllegalAddress, "fault kernel: %s", cudaGetErrorString(e));
    for (int rep = 0; rep < 2; rep++) {
        xlm_status st = embed(gpu, NULL, "after a sticky fault", NULL);
        CHECK(st == XLM_ERROR_INTERNAL, "embed %d after a sticky fault: status %d", rep, (int)st);
        if (rep == 0)
            printf("sticky fault: embed fails: %s\n", xlm_last_error());
    }
    xlm_session_options so = XLM_SESSION_OPTIONS_INIT;
    so.kernels = device;
    xlm_session *s = (xlm_session *)1;
    xlm_status st = xlm_session_create(m, &so, &s);
    CHECK(st != XLM_OK && !s, "new GPU session after a sticky fault: status %d", (int)st);
    printf("sticky fault: new GPU session refused: %s\n", xlm_last_error());
    CHECK(embed(cpu, ref, "cpu after a sticky fault", NULL) == XLM_OK, "cpu session");
    printf("sticky fault: CPU session still within the gate\n");
}

int main(int argc, char **argv) {
    if (argc < 2) {
        fprintf(stderr, "usage: test_cuda_fault ARTEFACTS_DIR [DEVICE]\n");
        return 2;
    }
    char device[16] = "cuda", dir[1024];
    if (argc > 2)
        snprintf(device, sizeof device, "cuda:%s", argv[2]);
    snprintf(dir, sizeof dir, "%s/bge-m3", argv[1]);

    cudaLibrary_t lib;
    if (cudaLibraryLoadData(&lib, PTX, NULL, NULL, 0, NULL, NULL, 0) != cudaSuccess ||
        cudaLibraryGetKernel(&fault_kernel, lib, "xlm_fault") != cudaSuccess) {
        fprintf(stderr, "test_cuda_fault: cannot load the fault kernel: %s\n",
                cudaGetErrorString(cudaGetLastError()));
        return 1;
    }

    xlm_model_options mo = XLM_MODEL_OPTIONS_INIT;
    mo.flags = XLM_LOAD_SKIP_WEIGHT_HASH;
    xlm_model *m = NULL;
    if (xlm_model_load(dir, &mo, &m)) {
        fprintf(stderr, "load: %s\n", xlm_last_error());
        return 1;
    }
    test_devices(m);

    xlm_session *cpu = NULL, *gpu = NULL;
    xlm_session_options so = XLM_SESSION_OPTIONS_INIT;
    CHECK(xlm_session_create(m, &so, &cpu) == XLM_OK, "cpu session");
    so.kernels = device;
    CHECK(xlm_session_create(m, &so, &gpu) == XLM_OK, "gpu session");
    xlm_embedding *ref = NULL;
    if (cpu && gpu && embed(cpu, NULL, "cpu reference", &ref) == XLM_OK) {
        CHECK(embed(gpu, ref, "gpu", NULL) == XLM_OK, "gpu embed");
        test_pending_error(gpu, ref);
        test_oom(m, device, gpu, ref);
        test_sticky(m, device, gpu, cpu, ref);
    }
    if (ref)
        xlm_embeddings_free(cpu, ref, 2);
    xlm_session_free(gpu);
    printf("sticky fault: GPU session freed\n");
    xlm_session_free(cpu);
    xlm_model_free(m);
    if (failures) {
        fprintf(stderr, "%d failure(s)\n", failures);
        return 1;
    }
    printf("test_cuda_fault: ok\n");
    return 0;
}
