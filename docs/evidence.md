# Capability and evidence matrix

What each kernel tier and device has shown, and where the evidence is. This
page is kept current; the dated receipts in [validation/](validation/) are the
evidence and are never rewritten.

**States:**
- **built:** compiles and links in CI (`.github/workflows/ci.yml`).
- **tested:** the model-free tests run (CI or a host), or the model-backed
  tests run without a qualification gate.
- **qualified:** the model-backed gates passed against the references on that
  hardware. For canonical CPU tiers that means bit-identity with the scalar
  tier; for opt-in FMA tiers and CUDA it means the tolerance gates of
  architecture §7 (dense cosine ≥ 0.99999, sparse ≤ 1e-4, logits ≤ 1e-3).
- **pending:** not yet shown; the blocker is named.

## CPU tiers

Canonical tiers (`scalar`, `neon`, `avx2`) are bit-identical to
`src/engine/kernels.h`. The FMA tiers are opt-in and tolerance-qualified.
Every `make check` also runs two model-free digests (`test_encoder
--kernels-only`), and every CI host reproduces both:
- the scalar reference's outputs (linear tiles, `expf`, `erff`, GELU) on fixed
  inputs;
- a full 24-layer forward pass with the dense, sparse and rerank heads, on
  synthetic weights. This one covers LayerNorm, attention and the heads too.

The kernel digest came with [E5 part 3](validation/e5-windows-arm64-2026-12-08.md),
and the forward digest followed on the same day.

| Tier | macOS arm64 (M1 Max) | Linux arm64 (GB10, spark-7468) | Linux x86-64 (Threadripper 9980X, core) | Windows x86-64 (Ryzen 9 5950X, edge) | Windows arm64 (CI `windows-11-arm`) | CI hosted runners |
| --- | --- | --- | --- | --- | --- | --- |
| `scalar` | qualified ([M1](validation/m1-encoder-2026-12-07.md), [M3](validation/m3a-cpu-tiers-2026-12-07.md)) | qualified ([M3](validation/m3a-cpu-tiers-2026-12-07.md)) | qualified ([M3 part 2](validation/m3b-avx2-vector-2026-12-07.md)) | qualified: byte-identical to arm64 with GCC, clang, `cl`, clang-cl ([hardware](validation/hardware-2026-12-08.md), [E5](validation/e5-windows-msvc-cuda-2026-12-08.md)) | tested: canonical digest with `cl`, clang-cl, MinGW clang ([E5 part 3](validation/e5-windows-arm64-2026-12-08.md)) | tested: Linux x86-64 and arm64, macOS, Windows x64 (4 toolchains); digest on all |
| `neon` | qualified ([M3](validation/m3a-cpu-tiers-2026-12-07.md)) | qualified; rerun at `e225420` ([hardware](validation/hardware-2026-12-08.md)) | — | — | tested: bit-identical to scalar on 5 shapes, 3 toolchains; **model-backed pending:** no host | tested (Linux arm64, macOS) |
| `avx2` | — | — | qualified ([M3 part 2](validation/m3b-avx2-vector-2026-12-07.md)) | qualified: byte-identical to arm64 ([E5](validation/e5-windows-msvc-cuda-2026-12-08.md)) | — | tested (Linux x86-64, Windows) |
| `neon-fma` (opt-in) | qualified, tolerance ([M3](validation/m3a-cpu-tiers-2026-12-07.md)) | tested (throughput only, M3) | — | — | built | built |
| `avx2-fma` (opt-in) | — | — | qualified, tolerance ([M3 part 2](validation/m3b-avx2-vector-2026-12-07.md)) | qualified, tolerance ([E5](validation/e5-windows-msvc-cuda-2026-12-08.md)) | — | built |

## CUDA backend

Tolerance-qualified, never bit-identical. Heads run on the CPU.

| Device | Build | Gates (unit, 300 queries, 40 pairs) | Full-depth rerank (10,800 pairs) | Embedding throughput | Failure tests | memcheck | synccheck | racecheck |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| GB10, sm_121 (Linux arm64, spark-7468) | built in CI | qualified ([M4](validation/m4-cuda-2026-12-07.md)) | qualified, 108/108 orders | 11,600–15,800 tokens/s | qualified: device selection, pending errors and the sticky fault ([E6 part 3](validation/e6-gb10-2026-12-12.md)); out of memory is skipped on an integrated GPU | clean | clean | clean, 0 hazards, on the 620-row packed batch, the library's kernels (cuBLAS's SGEMM excluded) ([E6 part 3](validation/e6-gb10-2026-12-12.md)) |
| RTX 3090 Ti, sm_86 (Windows, edge) | built in CI (Linux container); `cl` + nvcc 13.3 on edge | qualified ([E5](validation/e5-windows-msvc-cuda-2026-12-08.md)) | qualified, 107/108 orders, the 108th a near-tie at rank 23 ([E6](validation/e6-gpu-2026-12-08.md)) | 22,200–27,000 tokens/s ([E6](validation/e6-gpu-2026-12-08.md)) | qualified, except device out of memory, which the driver's sysmem fallback makes unreachable ([E6](validation/e6-gpu-2026-12-08.md)) | clean | clean ([E6](validation/e6-gpu-2026-12-08.md)) | clean, 0 hazards, on a 619-row packed batch ([E6](validation/e6-gpu-2026-12-08.md)) |
| RTX PRO 6000 Blackwell, sm_120 (Linux x86-64, core) | built in CI; nvcc 13.5 on core | qualified, both cards ([E6 part 2](validation/e6-rtx-pro-6000-2026-12-11.md)) | qualified, 108/108 orders ([E6 part 2](validation/e6-rtx-pro-6000-2026-12-11.md)) | 44,600–48,700 tokens/s, about 35× AVX2 on 16 threads | qualified, device out of memory included: 5 creation failures, each `XLM_ERROR_OUT_OF_MEMORY`, nothing leaked | clean | clean | clean, 0 hazards, on a 620-row packed batch |
| Two GPUs (`cuda:N`, device restore) | — | — | — | — | qualified on core's 2 × RTX PRO 6000, from either device ([E6 part 2](validation/e6-rtx-pro-6000-2026-12-11.md)) | — | — | — |

## Execution strategies

Results are invariant across serial, internal pool and caller executor; the
tests compare them bit for bit.

| Platform | Serial | Pool | Caller executor | Floating-point environment independence | ThreadSanitizer |
| --- | --- | --- | --- | --- | --- |
| macOS arm64 | qualified | qualified | qualified | qualified ([E2](validation/e2-tokenizer-stream-2026-12-07.md)) | not available with this toolchain |
| Linux arm64 | qualified | qualified | qualified | qualified | clean (`test_pool`, `test_api`, `test_rerank`) |
| Linux x86-64 | qualified ([M3 part 2](validation/m3b-avx2-vector-2026-12-07.md)) | qualified (M3 part 2, before the E5 pool move) | tested (CI); model-backed `make check` on core ([E6 part 2](validation/e6-rtx-pro-6000-2026-12-11.md)) | qualified: model-backed on core ([E6 part 2](validation/e6-rtx-pro-6000-2026-12-11.md)) and in CI ([E1](validation/e1-models-ci-2026-12-10.md)) | CI (`thread-sanitize`, model-free) |
| Windows x86-64 | qualified | qualified (Win32 threads, [E5](validation/e5-windows-pool-2026-12-08.md)) | qualified | qualified: MXCSR reset ([E5](validation/e5-windows-pool-2026-12-08.md)); FTZ/DAZ checked under `cl` too since [E5 part 3](validation/e5-windows-arm64-2026-12-08.md) | not available on Windows |
| Windows arm64 | model-backed pending: no host | tested (`test_pool`, CI) | pending | tested: FPCR reset and guard (`test_pool`, CI) | — |
