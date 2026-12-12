# Xlm Rose

![Xlm Rose logo](logo.png)

**BGE-M3 embeddings and bge-reranker-v2-m3 scores from one small C library.
No Python, no PyTorch, no ONNX Runtime. The same bits on every machine.**

Xlm Rose runs the XLM-RoBERTa (XLM-R) encoder family natively:

- **Dense embeddings:** 1024-d, L2-normalised (BGE-M3).
- **Sparse lexical weights:** per token, with byte spans back into your text (BGE-M3).
- **Cross-encoder rerank scores** (bge-reranker-v2-m3).

All of it sits behind one versioned header, `xlm.h`. The library is about
7,000 lines of C11 and needs `libm` and threads. It ships as a static
library, a shared library, or a single `xlm.c` you drop into your tree. It
runs on Linux, macOS and Windows, x86-64 and arm64, with an optional CUDA
backend for bulk work.

```c
xlm_model_load("/models/xlm/bge-m3", &mo, &model);
xlm_session_create(model, &so, &session);
xlm_embed(session, texts, n, NULL, &embeddings);   /* dense + sparse, 100+ languages */
```

## Why Xlm Rose

**It gives the reference answers.** Every claim below has a dated receipt in
[docs/validation](docs/validation/).
- The tokenizer matches Hugging Face `tokenizers` exactly on 576,891 / 576,891
  real texts in 122 languages.
- Dense embeddings have cosine 1.000000000 against the FlagEmbedding FP32
  reference.
- Rerank logits are within 7.6e-6.
- Reranking 108 practitioner questions gives the reference order on all 108.

**It gives the same bits everywhere.** The canonical CPU path is defined by
one scalar reference (`src/engine/kernels.h`), and the NEON and AVX2 tiers
match it bit for bit. Thread count, batch packing, execution mode, CPU
architecture and compiler (GCC, clang, MSVC, clang-cl) don't change a single
bit. CI pins digests of real BGE-M3 and reranker output, and every host must
reproduce them. Your index built on a laptop matches the one rebuilt on a
server.

**It's fast where it matters.**

| Hardware | Path | Embedding throughput |
| --- | --- | ---: |
| RTX PRO 6000 Blackwell | CUDA (FP32 cuBLAS + custom kernels) | **44,600–48,700 tokens/s** |
| RTX 3090 Ti | CUDA | 22,200–27,000 tokens/s |
| DGX Spark (GB10) | CUDA | 11,600–15,800 tokens/s |
| Threadripper 9980X, 16 threads | canonical AVX2 | 1,423 tokens/s |
| DGX Spark (GB10), 20 threads | canonical NEON | 983 tokens/s |
| M1 Max, 8 threads | canonical NEON | ~285 tokens/s |

Full-depth reranking of 10,800 pairs takes 140 s on an RTX PRO 6000. It takes
48 minutes on 32 AVX2 threads. CUDA is tolerance-qualified against the CPU
tiers, never called bit-identical. The opt-in FMA tiers (`neon-fma`,
`avx2-fma`) are faster CPU options, qualified the same way.

**It's built for untrusted input.**
- Artefacts are loaded only after their SHA-256 hashes and exact tensor table
  check out.
- The JSON, safetensors and `tokenizer.json` parsers are fuzzed, bounded and
  size-capped.
- Text is literal: `<s>` or `<mask>` in user input never becomes a control
  token.
- Memory stays flat on hostile text: a 1 MiB input tokenizes in under 4 MiB
  peak, and work stops when the token budget is full.

**It's proved, not just tested.**
- TLA+ model-checks the thread pool, including liveness and shutdown.
- Lean proves the parser bounds, the truncation policy and the streaming
  tokenizer's settling rule, over tables exported from the C code itself.
- CBMC checks the JSON, safetensors and `tokenizer.json` loaders, function by
  function.
- Dozens of deliberately broken mutants must be rejected, so the proofs are
  shown to depend on the checks they claim. See [formal/](formal/README.md).

**It stays out of your way.**
- Opaque handles and `struct_size`-versioned options.
- Every failure is recoverable, with a thread-local message.
- An injected allocator, and no global state.
- No stdio, environment variables or `exit` in the library.
- Bring your own thread pool: `XLM_EXEC_CALLER` runs the work on your
  `parallel_for`.

## Quick start

```sh
git clone https://github.com/artalis-io/xlm-rose.git && cd xlm-rose
make            # build/libxlm.a, libxlm.so/.dylib, xlm-embed, xlm-rerank, examples
make check      # unit, tokenizer, fuzz and canonical-digest tests
```

Convert the published checkpoints once, offline. The converter is a
development tool and never part of the runtime:

```sh
python tools/convert.py --model bge-m3 --source <HF snapshot of BAAI/bge-m3> --out /models/xlm/bge-m3
python tools/convert.py --model bge-reranker-v2-m3 --source <HF snapshot> --out /models/xlm/bge-reranker-v2-m3
```

The converter does the following:
- reads pickles only with `torch.load(weights_only=True)`;
- widens BGE-M3's FP16 sparse head exactly to FP32;
- verifies every tensor bit for bit;
- records source and output hashes in `xlm-manifest.json`.

`tools/fetch_models.py` fetches the pinned revisions and checks every hash.
Weights are never redistributed here. Artefacts converted before the rename
from Axl Rose can be migrated in place with `tools/rename_artefacts.py`.

Then from the shell:

```sh
build/xlm-embed  /models/xlm/bge-m3 docs.jsonl out              # {"id","text"} -> dense matrix + sparse JSONL
build/xlm-rerank /models/xlm/bge-reranker-v2-m3 pairs.jsonl scores.jsonl   # {"id","query","passage"}
build/xlm-embed  /models/xlm/bge-m3 docs.jsonl out --kernels cuda          # or cuda:N
```

### Embed

```c
#include <string.h>
#include "xlm.h"

xlm_model *model = NULL;
xlm_session *session = NULL;
xlm_embedding *e = NULL;
xlm_model_options mo = XLM_MODEL_OPTIONS_INIT;
xlm_session_options so = XLM_SESSION_OPTIONS_INIT;
so.mode = XLM_EXEC_POOL;   /* or XLM_EXEC_SERIAL, or XLM_EXEC_CALLER with your parallel_for */
so.threads = 8;

const char *q = "Mikor kezdődik a felmondási idő?";
xlm_string text = {q, strlen(q)};   /* counted UTF-8 bytes */
xlm_status st = xlm_model_load("/models/xlm/bge-m3", &mo, &model);
if (st == XLM_OK) st = xlm_session_create(model, &so, &session);
if (st == XLM_OK) st = xlm_embed(session, &text, 1, NULL, &e);
/* e->dense:  1024 floats, L2-normalised.
 * e->sparse: (token_id, weight, begin, end), sorted by token id;
 *            begin/end is the first occurrence's byte span in the input. */
xlm_embeddings_free(session, e, 1);
xlm_session_free(session);
xlm_model_free(model);
```

### Rerank

```c
xlm_rerank_options ro = XLM_RERANK_OPTIONS_INIT;   /* 1024 tokens, query cap 256, passage policy */
float scores[3];
uint32_t truncated[3];
st = xlm_rerank(session, query, passages, 3, &ro, scores, truncated);   /* raw logits */
```

| Truncation policy | Behaviour |
| --- | --- |
| `XLM_TRUNCATE_PASSAGE` (default) | The query is capped at `max_query_tokens`; only the passage is cut, never the query. |
| `XLM_TRUNCATE_LONGEST_FIRST` | Hugging Face `longest_first`, for exact comparison with HF/FlagEmbedding pipelines. |

Score long documents per passage and pool the scores in your application.
Full examples: [`examples/embed.c`](examples/embed.c) and
[`examples/rerank.c`](examples/rerank.c).

### The contract in five lines

- `so.kernels = NULL` picks the fastest canonical tier, which is bit-identical
  to scalar. `"neon-fma"`, `"avx2-fma"` and `"cuda"` are opt-ins qualified by
  tolerance.
- Results never depend on execution mode, thread count or batch packing.
- A model is immutable and shared across threads. A session runs one call at
  a time; an overlapping call fails with `XLM_ERROR_INVALID_ARGUMENT` and
  leaves the running call's output alone.
- Failures set every output to NULL or zero; `xlm_last_error()` says why, per
  thread.
- The library computes embeddings, sparse weights and scores. Storage,
  quantisation, candidate selection, fusion and provenance belong to the
  application ([architecture](docs/design/architecture.md)).

## Build and integrate

A C11 compiler, `libm` and threads (POSIX or Win32) are enough.

```sh
make install                 # PREFIX=/usr/local: xlm.h, libraries, xlm.pc, CLIs
pkg-config --cflags --libs xlm
make amalgamate              # build/amalgamation/xlm.c + xlm.h: vendor one file, no build system needed
```

- **Windows (x64 and ARM64):** build in an MSYS2 shell with MinGW-w64 (`make`
  or `make CC=clang`). For MSVC or clang-cl, run `source tools/msvc-env.sh`
  first, then `make CC=cl` or `make CC=clang-cl`. CI builds all of them,
  including DLLs and import libraries.
- **CUDA (optional):** needs the CUDA toolkit 12.x or 13.x and cuBLAS. The
  architectures are 86 for RTX 30xx, 120 for RTX PRO 6000 Blackwell and 121
  for GB10.

  ```sh
  make CUDA=1 CUDA_ARCH=121
  make CUDA=1 check-cuda XLM_ARTEFACTS=/models/xlm     # GPU against the CPU tier, tolerance gates
  ```

  A session selects the GPU with `xlm_session_options.kernels = "cuda"` (or
  `"cuda:N"`). Builds without CUDA reject that name with
  `XLM_ERROR_INVALID_ARGUMENT`.
- **Numerics:** the build uses `-ffp-contract=off`, and the library refuses to
  run canonical sessions if it was compiled with contraction on. The
  single-file build carries its own pragmas, so a vendoring project's flags
  can't break the bits either.

Model-backed tests take the artefact and golden-fixture directories:

```sh
make check      XLM_ARTEFACTS=/models/xlm XLM_GOLDEN=/models/xlm-golden
make check-long XLM_ARTEFACTS=/models/xlm XLM_GOLDEN=/models/xlm-golden   # 2,048 and 8,192 tokens
```

## Verified on every push

CI runs 30 jobs on every change: Linux x86-64 and arm64 (GCC, clang), macOS,
Windows x64 and ARM64 (MinGW-w64, MSVC, clang-cl), and CUDA builds for
sm_86, sm_120 and sm_121. The checks:

| Gate | What it holds |
| --- | --- |
| `make check` with the real models | Pinned digests of BGE-M3 and reranker output on x86-64 and arm64, GCC and clang |
| `make sanitize`, `thread-sanitize` | ASan, UBSan and TSan clean, pool and caller executor included |
| `make fuzz-smoke` | libFuzzer on the JSON and safetensors parsers |
| `make lint`, `objects-check` | No stdio, `getenv`, `exit` or raw allocation in the library. No writable globals except the thread-local error text. FMA instructions only in the opt-in tiers. Lint proves it catches its planted violations. |
| `make abi-check`, `install-check` | Public layouts, constants and exports against the ABI fixture; installed C and C++ consumers, static, shared and pkg-config |
| `make harden-check`, `distcheck` | RELRO, BIND_NOW, NX, stack protector, FORTIFY, PIE; the source package builds and tests |
| `make amalgamation-check` | The single file passes the same tests with the same digests |
| `make formal-check` | TLA+, Lean and CBMC, including the mutants |

GPUs aren't in hosted CI, so dated receipts record them. The
RTX PRO 6000, RTX 3090 Ti and GB10 are each qualified on:
- the full-depth practitioner rerank;
- compute-sanitizer memcheck, synccheck and racecheck;
- failure tests: invalid devices, pending launch errors, device out of memory
  and a sticky device fault.

[docs/evidence.md](docs/evidence.md) gives the state of every tier and device.
Two independent audits (C and architecture, 2026-12-12) found issues, and all
of them are fixed with regression tests ([docs/audits](docs/audits/)).

## Qualification results

**Tokenizer:** exact token ids against HF `tokenizers` 0.23.3, for both models.

| Gate | Result |
| --- | ---: |
| Real text, 122 languages (HU/EN legal, medical and news, Belebele) | 576,891 / 576,891 |
| Unicode normalisation, accents (precomposed and decomposed), whitespace, combining marks, scripts, emoji | all exact |
| Truncation at 8,192 tokens, including the `truncated` flag | 1,472 / 1,472 |
| Seeded fuzz | 60,000 / 60,000 |
| Pair encoding with longest-first truncation | 14,383 / 14,383 |
| Independent re-check (different sample, different reference path) | 4,876 / 4,876 |
| Control ids produced from user text | 0 |

**Encoder:** the FP32 reference is checked against FlagEmbedding/transformers
FP32 and against an independent float64 implementation.

| Check | Result |
| --- | --- |
| Dense cosine, 2–512 tokens | 1.000000000 |
| Sparse weight error, 2–512 tokens | ≤ 3.7e-6 (gate 1e-4) |
| 8,192 tokens, error against float64 | Xlm Rose 4.7e-6 sparse / 5.2e-3 hidden; torch FP32 8.6e-5 / 4.8e-2 |
| Belebele HU and HU→EN retrieval | nDCG@10 identical to the reference to 4 decimals (dense, sparse, fused) |

At 8,192 tokens Xlm Rose is closer to the float64 truth than PyTorch FP32 is.

**Reranker:** logits are within 7.6e-6 of the FP32 reference (gate 1e-3). On
the practitioner sets (HU legal, HU medical, HU→EN medical), every candidate
list ranks exactly as the reference does: 108 / 108 questions. At full depth
(10,800 pairs) the reranking gains reproduce exactly: +5.8, +10.6 and +11.1
nDCG@10.

**CUDA:** tolerance-qualified against the CPU tiers.

| Device | Result |
| --- | --- |
| GB10 | 788 texts / 70,477 tokens: dense cosine ≥ 0.9999999986, sparse ≤ 5.5e-5, 0 id mismatches; full rerank 108 / 108 |
| RTX PRO 6000 Blackwell (both cards) | full rerank 108 / 108 in 140 s; two-GPU device selection and restore |
| RTX 3090 Ti (Windows) | full rerank reproduces the reference gains in 6 min; 32–35× AVX2 on the same machine |

## Status

| Milestone | Scope | State |
| --- | --- | --- |
| M0 | Offline converter, validated artefacts, exact tokenizer | **Done** ([receipt](docs/validation/m0-tokenizer-2026-12-06.md)) |
| M1 | Encoder, dense and sparse heads, sessions and executors, `xlm_embed` | **Done** ([receipt](docs/validation/m1-encoder-2026-12-07.md)) |
| M2 | Reranker head, truncation policies, `xlm_rerank` | **Done** ([receipt](docs/validation/m2-reranker-2026-12-07.md)) |
| M3 | NEON and AVX2 tiers, batching, vectorised GELU and attention | **Done** ([part 1](docs/validation/m3a-cpu-tiers-2026-12-07.md), [part 2](docs/validation/m3b-avx2-vector-2026-12-07.md)) |
| M4 | CUDA backend | **Done** ([receipt](docs/validation/m4-cuda-2026-12-07.md)); qualified on GB10, RTX PRO 6000 and RTX 3090 Ti |
| M5 | Hull integration (in Hull) | Planned |

The engineering roadmap (CI, audits, release engineering, formal verification,
Windows, GPU evidence) is complete. CRust verification is deferred as research
([roadmap](docs/roadmap.md)). The model choice, storage format and scope rest
on the Phase 0 qualification in
[`artalis-io/docintel-qualification`](https://github.com/artalis-io/docintel-qualification).
The current release is [v0.1.0](https://github.com/artalis-io/xlm-rose/releases/tag/v0.1.0) ([receipt](docs/validation/release-0.1.0-2026-12-12.md)).

## Part of the Artalis stack

| Engine | Workload |
| --- | --- |
| [Inkleberry Finn](https://github.com/artalis-io/inkleberry) | Reasoning and generation |
| [Jev Bush](https://github.com/artalis-io/jev-bush) | Probabilistic decisions |
| **Xlm Rose** | Retrieval: embeddings, sparse weights, reranking |

The name comes from XLM-R, the encoder underneath. The siblings share the
engineering approach: native C11, explicit ownership, canonical numerics,
evidence before claims.

## Project structure

```text
xlm-rose/
├── include/xlm.h        Public C interface (versioned; struct_size/api_version)
├── src/
│   ├── core/            Errors, allocator, arena, mapping, SHA-256, strict JSON
│   ├── model/           Artefact loading, safetensors validation, Unicode
│   │                    graphemes, exact XLM-R tokenizer, public model API
│   ├── engine/          Canonical kernels and SIMD tiles, encoder, heads, sessions/executors
│   └── cuda/            Optional CUDA encoder
├── cli/                 Thin command-line clients (xlm-embed, xlm-rerank)
├── examples/            Public-API consumers
├── test/, fuzz/         Unit, conformance, golden, API and fuzz tests
├── formal/              TLA+, Lean and CBMC models with their mutants
├── tools/               Converter, reference generators, qualification harnesses
│                        (Python; never a runtime dependency)
└── docs/                Architecture, release, evidence matrix, dated receipts and audits
```

See [project structure](docs/project-structure.md) for ownership boundaries,
[release.md](docs/release.md) for ABI rules and hardening, and the
[documentation index](docs/README.md) for everything else. Contributors and
coding agents follow [AGENTS.md](AGENTS.md).

## Licence

[Apache-2.0](LICENSE). See [NOTICE](NOTICE) and [THIRD_PARTY.md](THIRD_PARTY.md)
for attribution: Jev Bush (0BSD), fdlibm, unicode-segmentation and Unicode
data. Model weights carry their own licences (BGE-M3: MIT;
bge-reranker-v2-m3: Apache-2.0) and are not included.
