# E5 receipt: Windows thread pool, floating-point reset, test harness (2026-12-08)

Base commit: `96db783` (baseline `e225420`). Source: the commit that adds
this receipt.

**Result:** Windows passes the full model-backed suite. On edge (native
Windows x86-64), `make check` with artefacts and goldens passes with MinGW-w64
GCC 16.2 and with clang 22.1.8. This includes:
- `test_api` and `test_rerank` with pool, serial and caller sessions;
- the floating-point environment tests.

The internal pool runs on Win32 threads. With 16 pool threads, embed and
rerank outputs are byte-identical to the M1 Max NEON output. A Windows
runner in CI runs the model-free tests.

The work found a library bug on Windows. With MinGW-w64 on UCRT,
`fesetenv(FE_DFL_ENV)` changes nothing, so the library's floating-point
isolation (E2) was ineffective there. It is fixed and tested.

## What changed

- **Pool** (`src/engine/pool.c`, new): the pool moved out of `session.c`
  unchanged in protocol, behind a thin layer:
  - pthreads on POSIX;
  - on Win32: an SRW lock, condition variables (which may wake spuriously,
    like pthreads; every wait is in a loop) and `_beginthreadex` with a
    1 MiB stack.

  `formal/pool` now pins `pool.c`. Its model covers both, because it allows
  spurious wakeups and assumes only mutual exclusion and broadcast.
  Creation now cleans up correctly when a condition variable fails to
  initialise.
- **Floating-point reset** (`axl_fpenv_default`, `foundation.c`):
  `fesetenv(FE_DFL_ENV)` followed by `fesetround(FE_TONEAREST)`, then:
  - on x86, MXCSR = `0x1F80` (round to nearest, exceptions masked, no FTZ or
    DAZ);
  - on arm64, FPCR RMode, FZ and DN cleared.

  It is used by `axl_fpenv_enter` (entry points and caller-executor tasks)
  and by pool workers.
- **Test harness**, for the four Windows defects of the hardware receipt:
  - `test/test_platform.h`, adapted from Inkleberry's `test/filesystem.h`,
    creates temporary files on Windows and POSIX. It is used by
    `test_foundation` and `fuzz_safetensors`. A temporary file that cannot
    be written now fails the test, instead of letting every "must be
    rejected" case pass unparsed.
  - `test_encoder`'s accuracy reference is the double-precision libm result
    rounded to float, the same on every platform. The bound is unchanged
    (2 ulp). Single-precision libm is printed for information (MinGW `erff`:
    3 ulp).
  - `axl-embed`, `axl-rerank` and `test_tokenizer`'s offset-diff output
    open files in binary mode, so they write LF on every platform.
  - `test_api` and `test_rerank` need no change: the pool exists.
- **`test_pool`** (new, model-free, in `make check` on every platform),
  which checks:
  - every index of 2,200 jobs over 0–15 workers runs exactly once;
  - the floating-point guard reaches the default environment from rounding
    upward plus FTZ/DAZ, and restores the caller's;
  - pool workers run in the default environment when their creator's is
    perturbed;
  - creation under allocation failure returns `AXL_ERROR_OUT_OF_MEMORY`
    without leaks.
- **Build:** clang on MinGW reports `x86_64-w64-windows-gnu`, which is now
  recognised as Windows. Before, it was treated as Linux and given Linux
  hardening flags.
- **CI:** a `windows-native` job (gcc, clang) on `windows-2022` with MSYS2
  UCRT64 runs `make check` (model-free, so `test_pool` included). Its set-up
  is adapted from Inkleberry's job. MSVC and clang-cl remain open.

## Evidence

### edge: Ryzen 9 5950X, Windows 11 build 26300, MSYS2 UCRT64

Artefacts and goldens as in the [hardware receipt](hardware-2026-12-08.md).
No `C:\tmp` workaround.

| Check | GCC 16.2.0 | clang 22.1.8 |
| --- | --- | --- |
| `make check` with artefacts and goldens | exit 0, every test `ok` | exit 0, every test `ok` |
| `test_pool` | 2,200 jobs exact; guard and workers in the default environment | same |
| `test_encoder` | avx2 selected; all gates; 1 ulp against the rounded double reference | same |
| `test_api` (pool, serial, caller; perturbed caller: rounding upward, FTZ, DAZ) | ok | ok |
| `test_rerank` (pool, serial, caller; floating-point checks) | ok; worst \|d\| 7.6e-6 vs FP32 reference | ok |
| Checked tokenizer build | 968,084 settles, 0 violations | — |

| Cross-platform comparison | Result |
| --- | --- |
| `axl-embed` with 300 queries, **pool of 16** threads (avx2) | dense and sparse **byte-identical** to the M1 Max NEON output (no line-end normalisation: the files are binary now) |
| `axl-rerank` with 40 pairs, pool of 16, longest-first, 1,024 tokens | **byte-identical** to M1 Max NEON |

**Probe of the C library (gcc and clang alike):**
- rounding set upward and FTZ+DAZ (MXCSR `dfc0`), then
  `fesetenv(FE_DFL_ENV)`: MXCSR is still `dfc0` and the rounding mode still
  upward;
- restoring an environment saved with `fegetenv` does work.

**Negative controls:**
- **Fix reverted** (`FE_DFL_ENV` alone): `test_pool` fails on Windows. The
  guard is left rounding upward with FTZ/DAZ set.
- **Worker reset removed:** on Windows, `test_pool` passes, because threads
  from `_beginthreadex` start in the default environment, as on macOS. Linux
  catches it (below).

Before the fix, the same Windows build failed 6 checks in `test_api`:
- 3 with "results depend on the caller's floating-point environment";
- 3 with "packed batch differs from single", because the test's own reset
  also used `FE_DFL_ENV` and left the thread perturbed.

### spark-7468: GB10, aarch64 Ubuntu 24.04, GCC 13.3

Load was 0.3 and 23 GiB available before the run.

| Check | Result |
| --- | --- |
| `make check` with artefacts and goldens | exit 0, every test `ok` |
| ThreadSanitizer on `test_pool` (GCC, `setarch -R`) | 0 reports |
| Negative control: no floating-point reset on pool workers | `test_pool` fails: 211 of 211 worker tasks ran outside the default rounding mode, because Linux threads inherit their creator's environment |

### M1 Max, macOS, Apple clang 17

| Check | Result |
| --- | --- |
| `make check` with artefacts and goldens | exit 0, every test `ok` |
| `test_pool` under ASan + UBSan (Homebrew clang 22) | clean |
| `make formal-check` (pool model re-pinned to `pool.c`) | pass: all five areas, TLC dispositions and mutants as in the E4 receipt |
| `make lint`, `make abi-check` | pass; exports unchanged (the pool functions are internal) |

## Not covered

- MSVC and clang-cl builds (they need Makefile support and replacements for
  the tests' pthreads), and a Windows DLL with import library (E3).
- On Windows, the worker-reset check is vacuous (threads start in the
  default environment). Linux covers it.
- GPU tests on edge's RTX 3090 Ti (E6): the CUDA build on Windows is not set
  up.
- Linux x86-64 with the model: no Linux x86-64 lab host was used. The
  model-free `test_pool` (pool, guard and worker environment) runs in CI on
  x86-64 Linux, also under ThreadSanitizer. The model-backed `test_api` and
  `test_rerank` have not run on x86-64 Linux.
