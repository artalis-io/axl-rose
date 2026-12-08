# E5 receipt, part 2: MSVC and clang-cl, Windows DLL, CUDA on Windows (2026-12-08)

Base commit: `38e0c41` (E5 part 1, [receipt](e5-windows-pool-2026-12-08.md)).
Source: the commit that adds this receipt.

**Result:**
- **MSVC (`cl`) and clang-cl:** the library, tools, examples and every test
  build at `/W4 /WX`. Both pass the model-backed `make check` on edge, and
  their embed and rerank outputs are byte-identical to the macOS arm64 NEON
  output.
- **Windows DLL with import library:** builds with all four Windows
  toolchains (MinGW-w64 gcc and clang, `cl`, clang-cl). The installed-consumer
  and ABI/export checks pass for each.
- **CUDA on Windows:** builds with `cl` and nvcc 13.3. On the RTX 3090 Ti
  (sm_86) it passes `test_cuda`, the backend tolerance gates and
  compute-sanitizer memcheck.

## What changed

- **Build** (`mk/toolchain.mk`, `Makefile`):
  - `CC=cl` or `CC=clang-cl` selects an MSVC mode in the same Make graph:
    - `/nologo /utf-8 /std:c11 /W4 /WX /MD`, `/O2 /Z7`;
    - `/GS /guard:cf` and `/DYNAMICBASE /NXCOMPAT` for hardening;
    - `lib.exe` archives; `/Fo` and `/Fe` outputs, with a per-program object
      directory;
    - libraries after `/link`.
  - Floating point:
    - `cl`: `/fp:precise`, which does not contract into FMA (that needs
      `/fp:contract`), plus `#pragma fp_contract(off)` in the kernels;
    - clang-cl: `-ffp-contract=off`.
  - `tools/msvc-env.sh` puts the MSVC toolchain into an MSYS2 shell. It is
    adapted from Keel by way of Inkleberry, under the MIT licence it carries.
  - Rules use `obj_out`, `exe_out`, `link_tail` and `archive` helpers, so the
    GCC and Clang build lines are unchanged on Linux and macOS.
- **Library sources:**
  - AVX2 tiles compile under MSVC: intrinsics need no target attribute there.
  - CPU detection uses `__cpuid`/`__cpuidex`/`_xgetbv` under `_MSC_VER`
    (clang-cl too, which lacks the `__builtin_cpu_supports` runtime).
  - The GCC vector extensions stay off under `cl`, so GELU, `expf`/`erff` and
    attention scores use the scalar code of `kernels.h`. That is the
    canonical definition, so the bits do not change.
  - MSVC's flexible-array-member warnings are silenced locally.
- **DLL:**
  - **Naming:** `libaxl-1.dll` with `libaxl.dll.a` (MinGW-w64); `axl-1.dll`
    with `axl-1.lib` (MSVC and clang-cl).
  - **Exports:** generated as a `.def` file from `config/axl.exports`.
  - **Install:** the DLL goes to `BINDIR`, the import library to `LIBDIR`.
  - **`install-check`:** builds a C consumer and a C++ consumer (`/Tp` under
    `cl`) against the static library. It also builds an `AXL_SHARED`
    consumer against the import library and runs it with the staged DLL.
  - **`abi-check`:** `tools/check_exports.py` reads the DLL's PE export table.
    In the static library it ignores only these symbols:
    - names that cannot be C identifiers: `?`-decorated, `.refptr.`, and the
      constant pools `__real@`, `__xmm@`, `__ymm@`;
    - six named COMDAT definitions that the UCRT headers and MSVC
      intrinsics inject: `snprintf`, `vsnprintf`, `fabsf`,
      `__local_stdio_printf_options`, `_Fenv1`, `__isa_available_default`.
- **Tests, CLI, fuzz drivers:**
  - `test/test_platform.h` provides threads (`_beginthreadex` or pthreads), a
    C11 `timespec_get` timer and file existence.
  - `test_exec.h`, `test_encoder` and `test_api` no longer need pthreads.
  - The CLIs use `timespec_get`.
  - The fuzz driver lists corpus directories with `FindFirstFileA` on
    Windows.
  - Three fixes for `/W4` (an unused variable, a signed comparison, a
    possibly uninitialised value) and one constant condition.
  - `test_encoder` now says when a build has no vector math, instead of
    reporting zero mismatches over comparisons it did not make.
- **CUDA:**
  - `make CC=cl CUDA=1 CUDA_ARCH=86`;
  - the toolkit comes from `CUDA_PATH`, and nvcc uses `/MD` host code;
  - links `cublas.lib cudart.lib`;
  - programs need the toolkit's `bin/x64` on `PATH` (CUDA 13 moved the DLLs
    there).
- **CI:** `windows-native` runs gcc, clang, `cl` and clang-cl. Each runs
  `make all check`, then `install-check abi-check`.

## Evidence

edge: Ryzen 9 5950X, Windows 11 build 26300, MSYS2 UCRT64.
- **Compilers:** Visual Studio 2022 Build Tools 17.14 (`cl` 19.44.35229),
  LLVM clang-cl, MinGW-w64 GCC 16.2 and clang 22.1.8.
- **GPU:** CUDA 13.3 (V13.3.73), driver 621.01; RTX 3090 Ti with 2 GiB in
  use by the desktop and idle before the runs.
- **Artefacts and goldens:** as in the
  [hardware receipt](hardware-2026-12-08.md).

### Model-backed `make check`

| Toolchain | Result |
| --- | --- |
| `cl` | exit 0. Every test `ok`. avx2 selected and bit-identical to scalar on 5 shapes. Accuracy within 1 ulp against the rounded double reference. Checked tokenizer: 968,084 settles, 0 violations. Pool: 2,200 jobs exact, workers in the default environment. `test_api` and `test_rerank` pass, floating-point checks included. |
| clang-cl | exit 0, same results; the vector-math sweep runs (0/0/0 mismatches over 8,438,056 patterns) |
| `cl`, `test_encoder --kernels avx2-fma` (opt-in tier) | gates met; hu_512 sparse 8.02e-6, the same as with GCC |

### Byte-identity with M1 Max NEON (Apple clang 17, pool of 8)

| Run on edge | `cl` | clang-cl |
| --- | --- | --- |
| `axl-embed`, 300 queries, pool of 16 (avx2) | byte-identical | byte-identical |
| `axl-embed`, 300 queries, serial, `--kernels scalar` | byte-identical | byte-identical |
| `axl-rerank`, 40 pairs, pool of 16, longest-first, 1,024 tokens | byte-identical | byte-identical |

### DLL, installed consumers, ABI

| Toolchain | Artefacts | `install-check` | `abi-check` |
| --- | --- | --- | --- |
| MinGW-w64 GCC 16.2 | `libaxl.a`, `libaxl-1.dll`, `libaxl.dll.a` | static C, C++, DLL (`AXL_SHARED`) and pkg-config consumers: OK | 99 layouts and values; DLL exports exactly the 15 functions; static library in the `axl_` namespace |
| MinGW-w64 clang 22.1.8 | same names | OK | same |
| `cl` | `axl.lib`, `axl-1.dll`, `axl-1.lib` | static C, C++ and DLL consumers: OK (pkg-config skipped) | same |
| clang-cl | same names | OK | same |

### CUDA on Windows: RTX 3090 Ti, sm_86

| Check | Result |
| --- | --- |
| `test_cuda` | Embed: 7 texts up to 2,179 tokens; dense cosine min 1.000000000; sparse max \|d\| 3.15e-6 (gate 1e-4); 0 id mismatches. Rerank: 24 pairs, logits within 4.77e-6 of the CPU (gate 1e-3). Bulk: 512 texts at 30,763 tokens/s. Device restore: skipped, 1 device. |
| `axl-embed --kernels cuda`, 300 queries vs the M1 Max NEON output (`tools/compare_embed.py`) | gates passed: dense cosine min 0.9999999977; sparse max \|d\| 1.76e-5; 0 id, token or truncation mismatches; 0/300 byte-identical, as expected for the tolerance-qualified backend |
| `axl-rerank --kernels cuda`, 40 pairs, longest-first, 1,024 tokens | max \|logit GPU − CPU\| 7.63e-6; truncation flags and ids equal |
| compute-sanitizer memcheck, leak check, on `test_cuda` | 0 errors; 0 bytes leaked |

### macOS and Linux unchanged

On the M1 Max, the following pass with the GCC-style rules:
- `make all check` with artefacts and goldens;
- `install-check`, `abi-check` and `formal-check`;
- `make lint`.

- `make check` with artefacts: every test `ok`.
- `install-check`: four consumers OK.
- `abi-check`: 99 layouts; exports exact.
- `formal-check`: all five areas pass; the source maps were re-pinned after
  reviewing that `foundation.c` changed only by an MSVC warning pragma.

## Not covered

- A CUDA build in Windows CI: the hosted runner has no toolkit.
- On the RTX 3090 Ti (E6):
  - the full-depth practitioner rerank gate;
  - throughput qualification;
  - racecheck and synccheck.
- The two-GPU device test: edge has one GPU.
- ARM64 Windows.
