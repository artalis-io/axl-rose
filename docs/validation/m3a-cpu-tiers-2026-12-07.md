# M3 receipt, part 1: canonical NEON tier, batching, opt-in FMA (2026-12-07)

**Result: passed for arm64. AVX2 is implemented but not yet qualified.**
Linear layers now run as register-blocked tiles, and `axl_embed` and
`axl_rerank` pack many texts or pairs into one forward pass. The canonical
NEON tier is bit-identical to the scalar reference. Outputs are byte-identical
across tiers, thread counts, batch packing, two CPU architectures and two
compilers. Throughput rose 3.3× on the M1 Max and 1.9× on GB10 over the
scalar tiles.

## What changed

- **Kernel tiers** (`src/engine/kernels_linear.c`). Every tier computes each
  output with axl_dot8's exact arithmetic: 8 lanes, multiply then add, the
  canonical combine, then bias. Tiles of 4 rows × 2 outputs reuse each loaded
  weight vector across four token rows.
  - `scalar`: portable C, the canonical reference.
  - `neon`: arm64, 2×4-lane accumulators, `vmulq`/`vaddq`, `vpaddq` combine.
  - `avx2`: x86-64, 8-lane accumulators, `_mm256_mul_ps`/`_mm256_add_ps`,
    `hadd` combine. Selected at runtime only if the CPU has AVX2.
  - `neon-fma`, `avx2-fma`: opt-in only, never the default. They fuse
    multiply and add, differ in the last bits, and are qualified by tolerance.
- **Selection:** `axl_session_options.kernels` takes NULL for the best
  canonical tier, or a name. `axl_session_kernels()` reports the choice.
  Selection is an explicit option, not an environment variable.
- **Packed batches** (`axl_encoder_forward_batch`). Sequences share rows; each
  row records its position and its sequence's key range, so attention never
  crosses sequences. `axl_embed` and `axl_rerank` pack inputs up to the
  session budget (8,192 tokens). The CLIs batch 64 texts, or consecutive
  pairs that share a query.
- **Task order:** output block outer, row block inner, so consecutive tasks
  reuse one weight block from cache (+3%).

## Exactness

| Check | Result |
| --- | --- |
| Tile unit test, random matrices, 5 shapes including remainders, with and without GELU | `neon` == `scalar` bit for bit |
| Golden encoder cases, every tier | all gates met; `neon` identical to `scalar`; `neon-fma` sparse ≤ 8.0e-6 |
| Thread invariance, 1 vs 8 threads with the same tier | bit-identical |
| Packed batch vs one text at a time (including a forced 80-token budget) | bit-identical (`test_api`) |
| Batched rerank vs single pairs | bit-identical (`test_rerank`) |
| Belebele HU, 488 passages + 900 queries: NEON + batching vs the M1 scalar run | **dense and sparse files byte-identical** |
| prac-legal-hu, 360 pairs: batched NEON rerank vs M2 output | **byte-identical** |
| x86-64 scalar build (Rosetta) vs arm64 NEON, golden cases | hidden states and sparse **bit-identical** |
| GB10/GCC 13 vs M1 Max/clang 17, 300 Belebele queries | dense and sparse **byte-identical** |

Rosetta on this Mac exposes neither AVX nor AVX2, so the x86 build correctly
falls back to `scalar`, which confirms runtime dispatch. **The `avx2` and
`avx2-fma` tiers still need running on a real AVX2 machine (`core`).**

## Throughput (BGE-M3 embedding, Belebele HU)

| Host | Tier, threads | Tokens/s | Note |
| --- | --- | ---: | --- |
| M1 Max (clang 17) | scalar, 8 (M1, unbatched) | 76–80 | before M3 |
| M1 Max | neon, 8, batched | 251–263 | 3.3× |
| M1 Max | neon-fma, 8, batched | 351 | opt-in; +33% over neon here |
| GB10 Cortex-X925/A725 (gcc 13) | scalar tiles, 20 | 531 | |
| GB10 | **neon, 20** | **983–987** | canonical tier is fastest here |
| GB10 | neon-fma, 20 | 866 | slower than neon with GCC 13 |

Reranking, prac-legal-hu (360 pairs of ~400–1,000 tokens), M1 Max with 8
threads: 1,224 s → 538 s.

Profile (M1 Max, batched): tiles 77%, GELU `erff` 8%, idle threads 8%,
attention 6%. Four threads scale 1.4× to eight, and the two efficiency cores
add nothing. The canonical contract's separate multiply and add cap the tile
at half the FMA peak; the tile reaches 36 GFLOP/s on one M1 Max core.

## Sanitizers

The checks ran on spark-7468 with GCC 13 (aarch64).
- **ASan + UBSan** (`-fno-sanitize-recover=all`): `test_encoder` on every tier
  (scalar, neon, neon-fma), `test_api` (packed batches, tight budget, all
  execution modes) and `test_rerank` (batched pairs) are clean.
- **ThreadSanitizer:** `test_api` is clean.

## Still open in M3 (closed by [part 2](m3b-avx2-vector-2026-12-07.md))

- AVX2/AVX2-FMA qualification and throughput on `core` (x86-64).
- Vectorised, bit-exact GELU (`erff`) and attention (`exp`, score and value
  loops).
- Full-depth (top-100) practitioner rerank rerun.
- CPU throughput targets, to set with Hull's ingestion requirements.

## Reproduce

```sh
build/test_encoder ARTEFACTS/bge-m3 GOLDEN/bge-m3 --kernels neon        # also scalar, neon-fma
build/axl-embed ARTEFACTS/bge-m3 corpus.jsonl OUT --threads 8 [--kernels NAME]
cmp OUT.dense.f32 PREVIOUS.dense.f32
make BUILD=build-x86 CC="cc -arch x86_64" build-x86/test_encoder && arch -x86_64 build-x86/test_encoder ... --dump DIR
```
