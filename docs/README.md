# Documentation

| Document | Role |
| --- | --- |
| [Architecture](design/architecture.md) | Scope, boundary with Hull, artefacts, tokenizer, encoder, numerics, API, milestones, decisions |
| [Project structure](project-structure.md) | Repository map and ownership boundaries |
| [Roadmap](roadmap.md) | Engineering work toward the Inkleberry Finn standard: CI, audits, release, formal verification, Windows, GPU evidence |
| [Agent guide](../AGENTS.md) | Engineering contract for contributors and coding agents |
| [M0 tokenizer receipt](validation/m0-tokenizer-2026-12-06.md) | Exact-tokenizer gate results and the literal-text deviation |
| [M1 encoder receipt](validation/m1-encoder-2026-12-07.md) | Golden, float64, retrieval and sanitizer results for the scalar encoder |
| [M2 reranker receipt](validation/m2-reranker-2026-12-07.md) | Reranker golden and practitioner-gate results, truncation policy |
| [M3 part 1 receipt](validation/m3a-cpu-tiers-2026-12-07.md) | NEON tier, packed batching, FMA opt-in; exactness and throughput |
| [M3 part 2 receipt](validation/m3b-avx2-vector-2026-12-07.md) | AVX2 qualification, vectorised GELU and attention, full-depth practitioner rerank |
| [M4 CUDA receipt](validation/m4-cuda-2026-12-07.md) | CUDA backend: tolerance gates, full-depth rerank on the GPU, sanitizers, throughput |
| [E2 tokenizer receipt](validation/e2-tokenizer-stream-2026-12-07.md) | Streaming tokenizer (bounded memory, early stop) and floating-point environment independence: M0 gate rerun, differential and hostile-input results |
| [Hardware receipt, 2026-12-08](validation/hardware-2026-12-08.md) | `8573a27` and the `e225420` baseline on spark-7468 (restored `hu_512`) and edge (x86-64, native Windows): golden gates and byte-identity with arm64; the two-GPU test still pending |
| [E4 formal receipt, 2026-12-08](validation/e4-formal-2026-12-08.md) | Parser bounds lemmas (safetensors, JSON), tokenizer settling proof and checked build, CRust run on the loader |
| [E4 receipt, part 2, 2026-12-09](validation/e4-part2-2026-12-09.md) | JSON string decoder as a loop of an exported step, proved to stay before the closing quote and within its buffer; settle's marking walk proved to find a common ancestor |
| [E4 receipt, part 3, 2026-12-09](validation/e4-part3-2026-12-09.md) | JSON number grammar exported and proved against RFC 8259; unknown-run fusion, checkpoint replay and the restart from base proved on models of the tokenizer loops |
| [E4 receipt, part 4, 2026-12-09](validation/e4-part4-2026-12-09.md) | Checkpoint replay's premises and conclusions checked at run time; json.c's control flow checked by CBMC on inputs of up to 3 bytes |
| [E4 receipt, part 5, 2026-12-09](validation/e4-part5-2026-12-09.md) | The safetensors parser's shape product and tiling walk exported from the C code and tied to the Lean specifications |
| [E4 receipt, part 6, 2026-12-09](validation/e4-part6-2026-12-09.md) | JSON containers and the safetensors parser's straight-line code under CBMC; metadata no longer left set on a failed parse |
| [E4 receipt, part 7, 2026-12-10](validation/e4-part7-2026-12-10.md) | The tokenizer.json loader under CBMC: base64, charsmap validation, vocabulary trie, vocabulary loop and build |
| [E1 receipt, 2026-12-10](validation/e1-models-ci-2026-12-10.md) | Model-backed tests in CI (x86-64 Linux, GCC) on the pinned artefacts: golden encoder, reranker worst 3.8e-06 against FP32, floating-point environment test |
| [E4 receipt, part 8, 2026-12-10](validation/e4-part8-2026-12-10.md) | check_metaspace under CBMC against an independent pattern; the other tokenizer.json layout checks swept deviation by deviation on the real files |
| [E4 receipt, part 9, 2026-12-11](validation/e4-part9-2026-12-11.md) | All four tokenizer.json layout checks verified by CBMC against independent patterns, combinations of deviations included, in CI |
| [Session guard and UTF-8 receipt, 2026-12-11](validation/session-guard-utf8-2026-12-11.md) | One call at a time per session enforced (overlapping calls refused, tested from another thread and from the executor); the tokenizer on the proved `xlm_utf8_valid` |
| [Release 0.1.0 receipt, 2026-12-12](validation/release-0.1.0-2026-12-12.md) | `release-check` on macOS and Linux; model-backed `check` and `check-long` on NEON and AVX2 with identical digests; CLI outputs byte-identical across tiers; CUDA tests on GB10, RTX 3090 Ti and RTX PRO 6000 |
| [Rename receipt, 2026-12-12](validation/rename-xlm-2026-12-12.md) | Axl Rose renamed Xlm Rose: prefix, header, libraries, CLIs, artefact format; artefacts migrated in place with new pinned hashes; canonical and model digests unchanged |
| [E6 receipt, part 3, 2026-12-12](validation/e6-gb10-2026-12-12.md) | GB10: racecheck clean over the library's kernels on the 620-row batch; sticky-fault step; E6 closed |
| [E6 receipt, part 2, 2026-12-11](validation/e6-rtx-pro-6000-2026-12-11.md) | RTX PRO 6000 Blackwell on core: tolerance gates, full-depth rerank (108/108 orders), throughput, sanitizers, device out of memory, the two-GPU test; model-backed `make check` on x86-64 Linux |
| [Single-file build receipt, 2026-12-11](validation/amalgamation-2026-12-11.md) | `make amalgamate`: the full test suite against the library built from `xlm.c` alone, with identical canonical digests; floating-point contraction shown to be caught |
| [FEAT_AFP receipt, 2026-12-10](validation/fpcr-afp-2026-12-10.md) | The floating-point guard also clears FPCR's FIZ, AH and NEP; qualified on GB10 (spark-7468), with the old guard failing where `FE_DFL_ENV` does not reset FPCR |
| [E5 Windows receipt, 2026-12-08](validation/e5-windows-pool-2026-12-08.md) | Win32 thread pool, the MinGW `FE_DFL_ENV` fix, Windows test harness; model-backed suite on edge with GCC and clang |
| [E5 receipt, part 2, 2026-12-08](validation/e5-windows-msvc-cuda-2026-12-08.md) | MSVC and clang-cl builds (byte-identical to arm64), Windows DLL and import library for four toolchains, CUDA on Windows (RTX 3090 Ti tolerance gates, memcheck) |
| [E5 receipt, part 3, 2026-12-08](validation/e5-windows-arm64-2026-12-08.md) | Windows on ARM64 (three toolchains); the canonical digest checked on every host; floating-point guard fix; CUDA builds for sm_120 and Windows in CI |
| [E6 GPU receipt, 2026-12-08](validation/e6-gpu-2026-12-08.md) | RTX 3090 Ti: full-depth practitioner rerank, throughput, compute-sanitizer; CUDA failure tests |
| [Capability and evidence matrix](evidence.md) | For each tier, device and execution strategy: built, tested, qualified or pending, with links to the receipts |
| [Release engineering](release.md) | Install layout, ABI and export rules, hardening, source package, release checklist |
| [Formal checks](../formal/README.md) | TLA+ model of the thread pool and Lean proofs of budget arithmetic, tied to the C code |
| [Audits](audits/README.md) | Dated C and architecture-axis audits with their fixes |
| [Tools](../tools/README.md) | Development tools: converter, reference generators, qualification harnesses |

Current contracts live in `docs/` and proposals in `docs/design/`. Dated
results live in `docs/validation/`; a receipt records what was measured,
against which artefacts, and how to reproduce it. Receipts are not rewritten
when later work changes a result: add a new receipt instead.
