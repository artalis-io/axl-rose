# Axl Rose

![Axl Rose logo](logo.png)

> Welcome to the jungle of documents. We've got fun and games — and ranked evidence.

Axl Rose is a C11 inference library for the **XLM-RoBERTa (XLM-R)** encoder
family. It produces **dense embeddings, sparse lexical weights and reranking
scores** for two models:

- **BGE-M3** (`BAAI/bge-m3`, MIT): dense 1024-d embeddings and sparse
  per-token weights.
- **bge-reranker-v2-m3** (`BAAI/bge-reranker-v2-m3`, Apache-2.0): cross-encoder
  relevance scores.

It runs CPU-first. The tiers are a canonical scalar reference, bit-identical
NEON and AVX2 tiers, and opt-in FMA tiers, plus an optional CUDA backend for bulk work. It has explicit ownership, recoverable errors and a
versioned C interface, and needs no Python or framework at runtime.

Axl Rose is the retrieval engine of the Artalis stack:

| Engine | Workload |
| --- | --- |
| [Inkleberry Finn](https://github.com/artalis-io/inkleberry) | Reasoning and generation |
| [Jev Bush](https://github.com/artalis-io/jev-bush) | Probabilistic decisions |
| **Axl Rose** | Retrieval intelligence |

### The name

Jev Bush is the System 1 decision engine. Inkleberry Finn runs Inkling-2-Mini,
with Small coming soon. The stack was still missing an embedding and reranking
engine. Meet Axl Rose. 🌹

The engine is built on XLM-RoBERTa, so XLM-R, which reads as "Axl Rose". The
mascot is an axolotl rock star stuck in the '80s. Like its siblings, Axl Rose
is a native C11 engine that will be verified with CRust, Lean and TLA+.

The library computes embeddings, sparse weights and scores. Storage,
quantisation policy, candidate selection, fusion and provenance belong to the
application (Hull), and the library has no storage or domain dependency. See
the [architecture](docs/design/architecture.md).

## Status

| Milestone | Scope | State |
| --- | --- | --- |
| M0 | Offline converter, validated artefact loading, exact tokenizer | **Done** ([receipt](docs/validation/m0-tokenizer-2026-12-06.md)) |
| M1 | Scalar encoder, dense and sparse heads, sessions and execution modes, `axl_embed` | **Done** ([receipt](docs/validation/m1-encoder-2026-12-07.md)) |
| M2 | Reranker head, pair truncation policy, `axl_rerank` | **Done** ([receipt](docs/validation/m2-reranker-2026-12-07.md)) |
| M3 | NEON and AVX2 tiers, batching, vectorised GELU/attention | **Done** ([part 1](docs/validation/m3a-cpu-tiers-2026-12-07.md), [part 2](docs/validation/m3b-avx2-vector-2026-12-07.md)); CPU throughput targets to be set with Hull |
| M4 | CUDA backend for bulk ingestion and reranking | **Done** ([receipt](docs/validation/m4-cuda-2026-12-07.md)); qualified on GB10 |
| M5 | Hull integration (in Hull) | Planned |

Engineering work toward the Inkleberry Finn standard (CI, audits, release
engineering, formal verification, Windows, GPU evidence) is tracked in the
[roadmap](docs/roadmap.md).

The model choice, storage format and scope rest on the Phase 0 qualification
in [`artalis-io/docintel-qualification`](https://github.com/artalis-io/docintel-qualification).

## Qualification results

**Tokenizer (M0):** exact token ids against HF `tokenizers` 0.23.3 for both
models.

| Gate | Result |
| --- | ---: |
| Real text, 122 languages (HU/EN legal, medical and news, Belebele) | 576,891 / 576,891 |
| Unicode normalisation, Hungarian accents (precomposed and decomposed), whitespace, combining marks, scripts and emoji | all exact |
| Truncation at 8,192 tokens, including the `truncated` flag | 1,472 / 1,472 |
| Seeded fuzz | 60,000 / 60,000 |
| Pair encoding with longest-first truncation | 14,383 / 14,383 |
| Independent re-check (different sample, different reference path) | 4,876 / 4,876 |
| Control ids produced from user text | 0 |

**Encoder (M1):** scalar FP32 reference against FlagEmbedding/transformers
FP32 and an independent float64 implementation.

| Check | Result |
| --- | --- |
| Dense cosine, 2–512 tokens | 1.000000000 |
| Sparse weight error, 2–512 tokens | ≤ 3.7e-6 (gate 1e-4) |
| 8,192 tokens, error against float64 | Axl Rose 4.7e-6 sparse / 5.2e-3 hidden; torch FP32 8.6e-5 / 4.8e-2 |
| Belebele HU and HU→EN retrieval through `axl-embed` | nDCG@10 identical to the reference to 4 decimals (dense, sparse, fused) |
| Serial, pool and caller-executor results | bit-identical |
| ASan, UBSan, ThreadSanitizer (Linux/GCC) | clean |

**Reranker (M2):** logits within 7.6e-6 of the FP32 reference (gate 1e-3).
On the practitioner sets (HU legal, HU medical, HU→EN medical; 1,080 pairs),
every candidate list ranks exactly as the Phase 0 reference does: identical
order on 108/108 questions, so the reranking gains reproduce.

**CPU tiers (M3):**

| Measure | Result |
| --- | --- |
| Throughput, Threadripper 9980X (16 threads) | **1,423 tokens/s**, canonical AVX2 |
| Throughput, GB10 (20 threads) | 983 tokens/s, canonical NEON |
| Throughput, M1 Max (8 threads) | ~285 tokens/s, canonical NEON (76–80 for the M1 scalar reference) |
| Reproducibility | byte-identical across scalar/NEON/AVX2 tiers, thread counts, batch packing, arm64 and x86-64, clang and GCC |
| Full-depth practitioner rerank (10,800 pairs) | Phase 0 gains reproduced exactly: +5.8, +10.6, +11.1 nDCG@10 |

**CUDA (M4):** FP32 cuBLAS GEMMs and custom kernels, tolerance-qualified
against the CPU tiers on a GB10.

| Measure | Result |
| --- | --- |
| Embedding, 788 texts / 70,477 tokens vs NEON | dense cosine ≥ 0.9999999986; sparse ≤ 5.5e-5; 0 id mismatches |
| Throughput, GB10 | **11,600–15,800 tokens/s** (NEON on the same machine: ~1,050–1,080) |
| Full-depth practitioner rerank (10,800 pairs) | logits ≤ 2.1e-4 from the reference; identical order on 108/108 questions; 7.5 min against 48 min for AVX2 on 32 threads |
| compute-sanitizer memcheck, synccheck, racecheck | clean (racecheck on the library's kernels; [E6 part 3](docs/validation/e6-gb10-2026-12-12.md)) |

**GPU evidence (E6):** the RTX PRO 6000 Blackwell (sm_120, Linux) is
qualified on both cards: all 108 rerank questions in reference order (140 s
for 10,800 pairs), 44,600–48,700 tokens/s, sanitizers clean, device out of
memory and the two-GPU device test covered ([receipt](docs/validation/e6-rtx-pro-6000-2026-12-11.md)).
The RTX 3090 Ti (sm_86, Windows) is qualified too:
- the full-depth practitioner rerank reproduces the Phase 0 gains (6 min for
  10,800 pairs);
- embedding runs at 22,200–27,000 tokens/s, 32–35× AVX2 on the same machine;
- memcheck, synccheck and racecheck are clean.

`test_cuda_fault` checks invalid devices, pending launch errors, device
memory pressure and a sticky device fault. [docs/evidence.md](docs/evidence.md)
gives the state of every tier and device.

## Build

```sh
git clone https://github.com/artalis-io/axl-rose.git
cd axl-rose
make            # build/libaxl.a, libaxl.so/.dylib, axl-embed, axl-rerank, examples
make check      # unit, grapheme, tokenizer and fuzz tests; model-backed tests need artefacts
make install    # PREFIX=/usr/local: axl.h, libraries, axl.pc, tools (docs/release.md)
```

A C11 compiler, `libm` and threads (POSIX or Win32) are enough. On Windows
(x64 or ARM64), build in an MSYS2 shell with one of:
- MinGW-w64 (UCRT64 or CLANGARM64): `make`, or `make CC=clang`;
- MSVC or clang-cl, after `source tools/msvc-env.sh`: `make CC=cl` or
  `make CC=clang-cl`.

docs/release.md lists the DLL and import library. The build uses
`-ffp-contract=off` because the scalar kernels define canonical bits.
`make check` verifies them on every host against a pinned digest. Model-backed
tests take two directories:

```sh
make check AXL_ARTEFACTS=/models/axl AXL_GOLDEN=/models/axl-golden
make check-long AXL_ARTEFACTS=/models/axl AXL_GOLDEN=/models/axl-golden   # 2,048 and 8,192 tokens
```

The CUDA backend is optional. It needs the CUDA toolkit (12.x or 13.x) and
cuBLAS, and links `-lcublas -lcudart -lstdc++` (on Windows, with `CC=cl`,
`cublas.lib cudart.lib`):

```sh
make CUDA=1 CUDA_ARCH=121                                  # GB10; 86 = RTX 30xx, 120 = RTX PRO 6000 Blackwell
make CUDA=1 check-cuda AXL_ARTEFACTS=/models/axl           # GPU vs the CPU tier, tolerance gates
build/axl-embed /models/axl/bge-m3 in.jsonl out --kernels cuda    # or cuda:N for GPU N
```

A session selects the GPU with `axl_session_options.kernels = "cuda"`. Builds
without CUDA reject that name with `AXL_ERROR_INVALID_ARGUMENT`.

Development gates (CI runs them on every push; see `.github/workflows/ci.yml`):

```sh
make lint             # clang-format 18.1.8 (CLANG_FORMAT=...) and source boundary checks
make format           # apply clang-format 18.1.8
make sanitize         # Linux: AddressSanitizer + UndefinedBehaviorSanitizer
make thread-sanitize  # Linux; on aarch64 run under setarch $(uname -m) -R
make fuzz-smoke       # Linux clang: libFuzzer, FUZZ_SECONDS per target
make abi-check        # public layouts, constants and exported symbols against the fixture
make install-check    # staged install; C and C++ consumers, static, shared and pkg-config
make harden-check     # Linux: RELRO, BIND_NOW, NX stack, stack protector, FORTIFY, PIE
make distcheck        # source package from HEAD: policy check, then build and test it
make formal-check     # TLA+ thread pool; Lean budget, parser-bounds and settling proofs (formal/README.md)
```

Release procedure, ABI rules and hardening: [docs/release.md](docs/release.md).

AddressSanitizer does not run with Apple's toolchain on the development Mac.
Contributors and coding agents follow [AGENTS.md](AGENTS.md). Open engineering
work is on the [roadmap](docs/roadmap.md).

## Model artefacts

Axl Rose reads only validated artefacts: a directory holding
`axl-manifest.json`, `model.safetensors` (FP32, canonical tensor names) and
`tokenizer.json`. The SHA-256 of every file is checked at load (weight
hashing can be skipped explicitly). The tensor table is validated exactly by
name, dtype and shape.

The published checkpoints are converted **offline** by a development tool that
is never part of the runtime:

```sh
python tools/convert.py --model bge-m3 --source <HF snapshot of BAAI/bge-m3> --out /models/axl/bge-m3
python tools/convert.py --model bge-reranker-v2-m3 --source <HF snapshot> --out /models/axl/bge-reranker-v2-m3
```

The converter reads pickles only with `torch.load(weights_only=True)`. It
widens BGE-M3's FP16 sparse head exactly to FP32, verifies every output
tensor bit for bit, and records source and output hashes in the manifest.
Weights are never committed or redistributed here.

## Embed

```c
#include <string.h>
#include "axl.h"

axl_model *model = NULL;
axl_session *session = NULL;
axl_embedding *e = NULL;
axl_model_options mo = AXL_MODEL_OPTIONS_INIT;
axl_session_options so = AXL_SESSION_OPTIONS_INIT;
so.mode = AXL_EXEC_POOL;   /* or AXL_EXEC_SERIAL, or AXL_EXEC_CALLER with your parallel_for */
so.threads = 8;

const char *q = "Mikor kezdődik a felmondási idő?";
axl_string text = {q, strlen(q)};   /* counted UTF-8 bytes */
axl_status st = axl_model_load("/models/axl/bge-m3", &mo, &model);
if (st == AXL_OK) st = axl_session_create(model, &so, &session);
if (st == AXL_OK) st = axl_embed(session, &text, 1, NULL, &e);
/* e->dense: 1024 floats, L2-normalised.
 * e->sparse: (token_id, weight, begin, end), sorted by token id;
 *            begin/end is the first occurrence's byte span in the input. */
axl_embeddings_free(session, e, 1);
axl_session_free(session);
axl_model_free(model);
```

See [`examples/embed.c`](examples/embed.c). `build/axl-embed` embeds a JSONL
file of `{"id", "text"}` records into a dense matrix and a sparse JSONL file.

## Rerank

```c
axl_rerank_options ro = AXL_RERANK_OPTIONS_INIT;   /* 1024 tokens, query cap 256, passage policy */
float scores[3];
uint32_t truncated[3];
st = axl_rerank(session, query, passages, 3, &ro, scores, truncated);   /* raw logits */
```

The session must hold a bge-reranker-v2-m3 model. Truncation policies:

| Policy | Behaviour |
| --- | --- |
| `AXL_TRUNCATE_PASSAGE` (default) | The query is capped at `max_query_tokens` and only the passage is cut. Truncation never shortens the query. |
| `AXL_TRUNCATE_LONGEST_FIRST` | HF-compatible `longest_first`, for exact comparison with HF/FlagEmbedding pipelines. |

Score long documents per passage and pool the scores in the application. See
[`examples/rerank.c`](examples/rerank.c); `build/axl-rerank` scores a JSONL
file of `{"id", "query", "passage"}` pairs.

**Contracts:**
- **Kernel tiers.** `so.kernels = NULL` picks the best canonical tier, which
  is bit-identical to scalar. `"neon-fma"`/`"avx2-fma"` are faster opt-ins
  qualified by tolerance.
- **Input text is literal.** Strings such as `<s>` or `<mask>` in user text
  never become control tokens; only the engine inserts them.
- **Results never depend on the execution mode or thread count.**
- **Lifetimes:** a model is immutable and shareable across threads. A session
  runs one call at a time; an overlapping call on it fails with
  `AXL_ERROR_INVALID_ARGUMENT`. Results own their memory.
- **Errors:** failures set every output to NULL or zero, and
  `axl_last_error()` describes the calling thread's last failure.

## Project structure

```text
axl-rose/
├── include/axl.h        Public C interface (versioned; struct_size/api_version)
├── src/
│   ├── core/            Errors, allocator, arena, mapping, SHA-256, strict JSON
│   ├── model/           Artefact loading, safetensors validation, Unicode
│   │                    graphemes, exact XLM-R tokenizer, public model API
│   └── engine/          Canonical kernels and SIMD tiles, encoder, heads, sessions/executors
├── cli/                 Thin command-line clients (axl-embed, axl-rerank)
├── examples/            Public-API consumers
├── test/                Unit, conformance, golden and API tests (+ test/data)
├── fuzz/                JSON, safetensors and tokenizer fuzz targets (+ seed corpora)
├── tools/               Offline converter, reference generators, qualification
│                        harnesses (Python; never a runtime dependency)
├── config/sources.mk    Canonical source membership
├── mk/toolchain.mk      Compiler and numerical policy
└── docs/                Architecture, structure, dated validation receipts
```

See [project structure](docs/project-structure.md) for ownership boundaries and
the [documentation index](docs/README.md) for everything else.

## Licence

[Apache-2.0](LICENSE). See [NOTICE](NOTICE) and [THIRD_PARTY.md](THIRD_PARTY.md)
for attribution: Jev Bush (0BSD), fdlibm, unicode-segmentation and Unicode
data. Model weights carry their own licences (BGE-M3: MIT;
bge-reranker-v2-m3: Apache-2.0) and are not included.
