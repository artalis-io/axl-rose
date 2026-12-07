# M3 receipt, part 2: AVX2 qualification, vectorised GELU and attention, full-depth rerank (2026-12-07)

**Result: passed.**
- The AVX2 tier is bit-identical to scalar on a real x86-64 CPU and
  byte-identical to the arm64 NEON tier across machines and compilers.
- GELU (`erff`), attention `exp` and attention scores are now vectorised and
  bit-identical to the scalar reference.
- The full-depth (top-100) practitioner rerank reproduces the Phase 0
  reference's ranking.

## 1. AVX2 on x86-64 (`core`: AMD Threadripper 9980X, GCC 13.3)

| Check | Result |
| --- | --- |
| Tile unit test (5 shapes, remainders, GELU) | `avx2` == `scalar` bit for bit; best tier selected at runtime: `avx2` |
| Golden encoder cases, tiers `avx2`, `scalar` and `avx2-fma` | all gates met; `avx2` identical to `scalar`; `avx2-fma` sparse ≤ 8.0e-6 |
| 300 Belebele HU queries: `avx2` vs `scalar` on core | byte-identical |
| 300 queries: core AVX2 (x86-64, GCC 13) vs M1 Max NEON (arm64, clang 17) | **dense and sparse byte-identical** |
| ASan + UBSan (`test_encoder`, `test_api`) | clean |

## 2. Vectorised GELU and attention (`src/engine/kernels_vec.h`)

GCC/clang portable 8-lane vectors, with every lane doing exactly the scalar
IEEE operations:
- `axl_v8_expf`, `axl_v8_erff`, `axl_v8_gelu`: branches computed in full and
  selected per lane; lanes that return early in scalar are clamped before
  integer conversion.
- `axl_scores64`: attention scores, 4 keys per query load, canonical 8-lane
  combine.
- GELU now runs as a separate vectorised pass after the FFN tile; attention
  `exp` is vectorised per 64-key block.

| Check | Result |
| --- | --- |
| Vector vs scalar `expf`/`erff`/GELU, 8,438,056 float bit patterns (all exponents, ±0, subnormals, ±inf, NaN) | **0 / 0 / 0 mismatches**, on arm64 (clang 17, GCC 13) and x86-64 (GCC 13) |
| Golden cases | unchanged; all gates met |
| 300 queries, before vs after vectorisation | byte-identical |
| long_8192 hidden states vs the M1 scalar run | byte-identical |
| ASan + UBSan on arm64 and x86-64 | clean |

GCC on x86-64 warns (`-Wpsabi`) about 32-byte vector arguments without
`-mavx`. The helpers are internal and `static inline`, so the warning is
disabled for the files that include the header; GCC still prints an
informational note.

## Throughput (BGE-M3 embedding, 300 Belebele HU queries; canonical tiers unless noted)

| Host | Tier, threads | Tokens/s |
| --- | --- | ---: |
| M1 Max | scalar (M1, unbatched), 8 | 76–80 |
| M1 Max | neon + batching (part 1), 8 | 263 |
| M1 Max | neon + batching + vector GELU/attention, 8 | 283–288 |
| GB10 | neon (part 1), 20 | 983 |
| Threadripper 9980X | scalar tiles, 16 | 615 |
| Threadripper 9980X | avx2 (part 1), 16 | 1,275 |
| Threadripper 9980X | avx2-fma (opt-in), 16 | 1,336 |
| Threadripper 9980X | **avx2 + vector GELU/attention, 16** | **1,423** |

8,192-token golden case on the M1 Max, 8 threads: 260–340 s before, 224 s
after.

## 3. Full-depth practitioner rerank (top 100 per question, 10,800 pairs)

This is the rerun the M2 receipt scheduled. First stage: BGE-M3
dense + 0.3 sparse, scope-aware. Reference: the Phase 0 configuration
(transformers FP32 on MPS, `longest_first`, 1,024 tokens) on the same pairs.
Axl Rose ran on core: AVX2 tier, 32 threads, `--longest-first --max-tokens 1024`.

| Set | Pairs | Max / mean abs logit diff | Identical full order | First stage nDCG@10 | Reference rerank | **Axl Rose rerank** | Gain |
| --- | ---: | --- | :---: | ---: | ---: | ---: | ---: |
| prac-legal-hu | 3,600 | 8.0e-5 / 3.0e-6 | 36/36 | 0.5410 | 0.5992 | **0.5992** | +5.8 |
| prac-medical-hu | 3,600 | 3.0e-4 / 2.8e-6 | 36/36 | 0.6332 | 0.7395 | **0.7395** | +10.6 |
| prac-medical-hu2en | 3,600 | 5.2e-5 / 2.9e-6 | 35/36 | 0.6820 | 0.7934 | **0.7934** | +11.1 |

MRR@10 and Recall@100 are identical too. The gains equal Phase 0's figures
(+5.8, +10.6, +11.1). The one order difference (M20, rank 23) is a near-tie:
xarelto 4.2 against kerendia 5.1, with logits −3.006234 and −3.006236
(reference) against −3.006235 and −3.006232 (Axl Rose). That is float32 noise
on both sides, far below rank 10.

Run time on core, 32 threads: 591 s (legal), 1,194 s (medical) and 1,087 s
(HU→EN medical) for 3,600 pairs each. The M1 scalar reference would have
needed about 20 CPU-hours for all 10,800 pairs. A vLLM job shared core
during these runs, so these times are not a throughput measurement.

## Reproduce

```sh
build/test_encoder ARTEFACTS/bge-m3 GOLDEN/bge-m3 --kernels avx2   # on x86-64; prints the vector-math sweep
build/axl-embed ARTEFACTS/bge-m3 q300.jsonl OUT --threads 16
cmp OUT.dense.f32 OTHER_HOST.dense.f32
python tools/rerank_gate.py prepare --set SETS/prac-legal-hu --emb EMB/bge-m3/prac-legal-hu --out GATE --depth 100
build/axl-rerank ARTEFACTS/bge-reranker-v2-m3 GATE/pairs.jsonl GATE/axl.jsonl --threads 32 --longest-first --max-tokens 1024
python tools/rerank_gate.py compare --set SETS/prac-legal-hu --dir GATE --axl GATE/axl.jsonl
```
