# Receipt: the single-file build (2026-12-11)

Change: `tools/amalgamate.py` and `make amalgamate` write the library as one
C file, `axl.c`, with `axl.h`, `LICENSE`, `NOTICE` and `THIRD_PARTY.md`
([release.md](../release.md#single-file-build)). `make amalgamation-check`
builds the library from `axl.c` alone and runs `all`, `check` and
`abi-check` against it. It compiles the file the way a vendoring project
would: GNU C (`-std=gnu11`), no private include paths, no floating-point
flags. Source: the commit that adds this receipt.

**Result:** the library built from `axl.c` passes the same tests, and the
canonical digests are identical to the per-file build. On every compiler
tried, the file's own floating-point policy keeps contraction off. Taking
that policy out is caught by the canonical digests.

## What the file does differently from the per-file build

- One translation unit: twelve sources from `config/sources.mk`; five
  private headers inlined where first included; `#line` markers back to
  the real files. The file is about 6,700 lines.
- Feature-test macros in a prelude ahead of every system header. In one
  translation unit, `pool.c`'s `NOMINMAX` would otherwise come after
  `foundation.c` had already included `<windows.h>`.
- Contraction off in the file itself, because the per-file build's
  `-ffp-contract=off` is not there:
  - clang: `#pragma STDC FP_CONTRACT OFF`;
  - MSVC: `#pragma fp_contract(off)`;
  - GCC: `#pragma GCC optimize("fp-contract=off")`.
- The build stops under `-ffast-math`/`/fp:fast` and under
  `AXL_HAVE_CUDA` (the file is the CPU library).
- GCC for Apple targets: the `optimize` pragma gives objects that Apple's
  linker rejects (`ld: invalid r_symbolnum`). A six-line file reproduces
  this with Homebrew GCC 14.2.0 on macOS 26. There, GNU C modes stop the
  build unless `AXL_FP_CONTRACT_OFF` declares `-ffp-contract=off`. ISO C
  (`-std=c11`) builds, since GCC does not contract in ISO C modes.

## Vector helpers always inlined

With MinGW-w64 GCC at `-O3`, the single file failed to compile under
`-Werror`: "AVX vector return without AVX enabled changes the ABI" in
`axl_v8_erff`. In the larger translation unit, GCC kept an out-of-line copy
of the helper, which returns a 32-byte vector by value. GCC reports that
warning without a source location, so the `-Wpsabi` pragma in
`kernels_vec.h` does not reach it, even when placed first in the file.

`kernels_vec.h` now declares its vector helpers `always_inline`
(`AXL_V8_FN`), so none crosses a call boundary, whatever the inlining
budget. The arithmetic is unchanged.

Object code of the per-file build, before and after:

| Compiler | `encoder.o` | `kernels_linear.o` |
| --- | --- | --- |
| Apple clang 17 | identical | identical |
| MinGW-w64 GCC 16.1, `-O3` | `axl_v8_erff` inlined; `axl_gelu_inplace` (pointer arguments) is the out-of-line function instead | identical |

The canonical digests and golden tests on x86-64 GCC in CI check the
changed object.

## Runs

Each host used its local artefacts and golden fixtures. The canonical digests
are fixed values in `test_encoder`, so a pass means identical bits.

| Host | Compiler, mode | Tests | Canonical digest / forward digest | Reranker worst vs FP32 / float64 |
| --- | --- | --- | --- | --- |
| M1 Max, macOS | Apple clang 17.0.0, `-std=gnu11` | `amalgamation-check` with models: all pass; ABI 99 layouts; 15 exports | `11f23c42ba07e424` / `120e5f8f4634da70` | 7.63e-06 / 3.92e-06 |
| M1 Max, macOS | GCC 14.2.0, `-std=c11` | `all check` with models: all pass | `11f23c42ba07e424` / `120e5f8f4634da70` | 7.63e-06 / 3.92e-06 |
| spark-7468 (GB10, Linux) | GCC 13.3.0, `-std=gnu11` (pragma) | `check`: host tests, tokenizer, stream and reranker pass. BGE-M3 golden fixtures were not on the host; CI runs them | `11f23c42ba07e424` / `120e5f8f4634da70` | 7.63e-06 / 3.92e-06 |
| M1 Max, cross | MinGW-w64 GCC 16.1.0, `-std=gnu11` | compiles with `-Werror` and links against `test_pool` (no Windows run) | — | — |

On the M1 Max, the reranker output of the per-file build and of the
amalgamation is identical line for line (timings aside). The per-file
digests are the same values (E1 receipt; CI on x86-64 and arm64).

Instruction counts:
- No `fmadd` in the AArch64 objects of the amalgamation, with clang or with
  GCC.
- The MinGW object has 8 `vfmadd`, all in `tile_avx2_fma`, the opt-in FMA
  tier. The per-file `kernels_linear.o` has the same 8.

## Planted contraction

The file's contraction control was removed, and everything else stayed the
same:

| Host | Build | `fmadd` | Result |
| --- | --- | --- | --- |
| M1 Max | GCC 14.2.0, `-std=gnu11 -DAXL_FP_CONTRACT_OFF` without `-ffp-contract=off` | 145 | **fail**: canonical digest `62ed1a452638c2dd`, forward digest `244b1efbdb4a11c6` |
| spark-7468 | GCC 13.3.0, `-std=gnu11`, the `optimize` pragma deleted | 145 | **fail**: the same two digests |

The vector-versus-scalar comparison alone does not catch it (0
mismatches): both sides are contracted. The fixed digests do.

## Not covered here

- MSVC, clang-cl and MinGW runs on Windows: CI runs `amalgamation-check`
  in the `windows-native` and `windows-arm64` jobs (model-free tests).
- Linux arm64 GCC with the full golden set: CI's `models-more`
  amalgamation job.
- x86-64 Linux with models: the per-file build covers it; the amalgamation
  runs there only in the MinGW compile above.
- CUDA: not part of the amalgamation.
