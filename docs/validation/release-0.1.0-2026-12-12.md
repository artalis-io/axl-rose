# Receipt: release 0.1.0 (2026-12-12)

The release checklist in [release.md](../release.md#release-checklist) was run
on the release commit `9af0248`, which sets `VERSION` to 0.1.0. The tag
`v0.1.0` points at the commit that adds this receipt. That commit changes only
this file and the docs index, so the code is the commit that was qualified.

## Build and package (`make release-check`)

| Host | Toolchain | Result |
| --- | --- | --- |
| M1 Max, macOS | Apple clang | pass: lint, `all`, `check`, `abi-check`, `install-check`, `distcheck`, `amalgamation-check` |
| core, Linux x86-64 (Threadripper 9980X) | GCC 13.3 | pass, plus `harden-check`: full RELRO, NX stack, stack protector, FORTIFY, PIE, SONAME `libxlm.so.1` |

The package policy accepts the source package on both hosts (233 entries).
The tarball's SHA-256 differs between the two hosts because their `gzip`s
compress differently. The attached tarball is the one built on Linux from the
tag (below).

## Model-backed qualification

The artefacts are the pinned ones (`tools/models.json`), with golden fixtures
from `tools/golden.py` and `tools/golden_rerank.py`.

| Check | M1 Max (NEON) | core (AVX2) |
| --- | --- | --- |
| `make check`: digests | kernels `11f23c42ba07e424`, forward `120e5f8f4634da70`, model `9c132606bb7a664d`, rerank `971254920766a9d4` | identical |
| `make check-long`: 2,048 tokens | dense cos 1.000000000, sparse max\|d\| 1.32e-05, 0 presence mismatches | identical |
| `make check-long`: 8,192 tokens | dense cos 0.999999999, sparse max\|d\| 8.47e-05, 0 presence mismatches | identical |

**CLI outputs across the canonical tiers.** `xlm-embed` ran on 300 Hungarian
questions (`q300.jsonl`), and `xlm-rerank` on the first 400 pairs of the HU
legal practitioner set (`prac-legal-hu`), both with 8 threads:

| Output | SHA-256, M1 Max (NEON) and core (AVX2) |
| --- | --- |
| `q300.dense.f32` | `675b603b726227d457cd16a1f6829d7ced1243a8097a1bce30ae2a563c05bad7` |
| `q300.sparse.jsonl` | `4a3397889968a3cbb1145d2623c7e9fc938722252b649bc562d674e2d29550e8` |
| `pairs400.jsonl` (rerank) | `2a62ca85d3b09db4b895d78592462d0d5b0b8ff7823d3da5b7b72944f90f189c` |

All three are byte-identical across the two tiers and architectures.

## CUDA (`test_cuda`, `test_cuda_fault`)

The tests compare against the host's canonical CPU tier, with the
architecture §7 tolerance gates.

| GPU | Build | Embedding vs CPU | Rerank vs CPU | Bulk throughput | `test_cuda_fault` |
| --- | --- | --- | --- | --- | --- |
| GB10, sm_121 (spark-7468, Linux arm64) | nvcc 13.0, GCC 13.3, driver 580.178.04 | dense cos 1.000000000, sparse 3.44e-06, 0 id mismatches | 4.77e-06 | 16,150 tokens/s | pass: sticky fault |
| RTX 3090 Ti, sm_86 (edge, Windows x64) | nvcc 13.3, MSVC `cl`, driver 621.01 | dense cos 1.000000000, sparse 3.15e-06, 0 id mismatches | 4.77e-06 | 29,173 tokens/s | pass: sticky fault (out-of-memory skipped, as before) |
| RTX PRO 6000 Blackwell, sm_120 (core, Linux x86-64) | nvcc 13.5, GCC 13.3, driver 620.70.10 | dense cos 1.000000000, sparse 2.57e-06, 0 id mismatches | 3.81e-06 | 54,877 tokens/s | pass: sticky fault (out-of-memory skipped) |

The bulk figure is `test_cuda`'s 512-text batch (17,577 tokens). It is a
smoke measure, not the qualification throughput in the evidence matrix.

**Not rerun for the release:**
- The two-GPU device-restore test. Core's second card was running another
  workload, so the tests saw GPU 0 only (`CUDA_VISIBLE_DEVICES`). The test
  last passed on 2026-12-11 ([E6 part 2](e6-rtx-pro-6000-2026-12-11.md)).
- Full-depth practitioner reranks and compute-sanitizer runs. They last ran
  on the GB10 ([E6 part 3](e6-gb10-2026-12-12.md)), the RTX PRO 6000
  ([E6 part 2](e6-rtx-pro-6000-2026-12-11.md)) and the RTX 3090 Ti
  ([E6](e6-gpu-2026-12-08.md)). Since then the CUDA code has changed only by
  the shared packed-row layout (the 2026-12-12 axis audit) and the rename.

CI on the release commit covers the hosted matrix: Linux x86-64 and arm64,
macOS, Windows x64 and ARM64 with four toolchains, sanitizers, formal checks
and CUDA builds.

## Release

The tag is `v0.1.0`. The GitHub release attaches `xlm-rose-0.1.0.tar.gz`,
built with `make dist` on Linux from the tag, and its `.sha256`. The tarball
contains this receipt, so the receipt cannot state the tarball's hash; the
release page carries it.
