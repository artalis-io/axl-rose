# Architecture axis audit (2026-12-07)

**Scope:** the whole repository at `c4d274f`, after the same day's C audit.
Procedure: `.claude/skills/axis-audit/SKILL.md`.

**Decision:** sound after five narrow fixes. Each axis is replaceable without
editing the others, and canonical numerics have one definition with an
independent reference. Invariance across execution strategy, packing and
tiers is now tested in `make check` rather than only recorded in receipts. The
library holds no application policy.

## Axis map (current code)

| Axis | Owner | Interface to the rest |
| --- | --- | --- |
| Artefacts | `tools/convert.py` (offline) → `src/model/model.c` (manifest, hashes, geometry) → `safetensors.c` → `axl_encoder_bind` | `axl_encoder_weights`: views into the mapping |
| Tokenization | `src/model/tokenizer.c`, `grapheme.c` | `axl_tokenizer_encode`, `axl_tokenizer_encode_pair` → `axl_token_list` |
| Numerics | `src/engine/kernels.h` (canonical scalar), `kernels_vec.h` (8-lane, bit-identical), `kernels_linear.c` (tile tiers, `axl_linear_select`), `src/cuda/encoder.cu` (tolerance tier) | `axl_linear_tile_fn` in `axl_exec.linear`; `axl_cuda_forward` |
| Execution | `session.c`: serial, internal pool, caller `parallel_for` | `axl_exec {context, parallel_for, threads, linear}` passed to `axl_encoder_forward_batch` |
| Library/application | `include/axl.h` | embeddings, sparse weights, raw logits; no storage or policy |

## Traces

**`axl_embed`**
1. `axl_tokenizer_encode` per text: normalize, metaspace, Viterbi, then
   truncate to `max_tokens`.
2. Pack texts into `ids`/`offsets` up to the session's `max_tokens`.
3. `forward()` dispatches to one of:
   - `axl_cuda_forward` (`kernels = "cuda"`);
   - `axl_encoder_forward_batch`: tiles through `exec.linear`, attention and
     GELU through `exec.parallel_for`, per-sequence key ranges.
4. Heads on the CPU: dense (CLS, L2) and sparse (ReLU, max per id, specials
   excluded).
5. Return `axl_embedding[]`.

**`axl_rerank`**
1. Query tokenized once.
2. Pair ids per policy (`passage`: query capped at `max_query_tokens`;
   `longest_first`: HF rule).
3. Pack, then `forward(cls_only = 1)`.
4. Rerank head (dense, tanh, out_proj) gives raw logits.

**Tier selection:** `axl_session_options.kernels` → `axl_linear_select`.
- With no name: the first canonical tier the CPU supports (NEON, AVX2,
  scalar).
- FMA tiers by name only.
- `"cuda[:N]"` is parsed in `session.c`.
- An unknown or unavailable tier gives `AXL_ERROR_INVALID_ARGUMENT`.

## Mechanical separation proofs

| Claim | Proof |
| --- | --- |
| No stdio, environment reads, process exit or raw allocation in `src/` | `tools/lint.py` in `make lint` and CI, with a negative test that plants each violation |
| No mutable global state | grep: no non-const file-scope statics; one `_Thread_local` (the error text) |
| Tokenizer independent of engine, threads and numerics | `tokenizer.c` and `grapheme.c` include only `internal.h`; no pthread, kernel or float-tier symbols |
| Engine independent of file formats and tokenizer | `encoder.c` and `kernels_linear.c` use no `axl_json`/`axl_token*` symbols; `axl_encoder_bind` reads the already-validated `axl_safetensors` table |
| Platform conditionals scoped | `_WIN32` only in `foundation.c` (file mapping, path separator) and `session.c` (pool); ISA conditionals only in `kernels_linear.c` |
| FMA only in opt-in tiers | arm64 disassembly: `fmla`/`fmadd` only in `_tile_neon_fma`; `tools/lint.py` rejects `fma()` calls elsewhere |

## Findings

| # | Severity | Principle | Finding | Fix |
| --- | --- | --- | --- | --- |
| 1 | Medium | One definition of the tensor layout | `model.c` had its own 95-line `expected_table`/`check_tensors` alongside `axl_encoder_bind`. Both checked names, dtypes, shapes and the exact count, so a layout change had to be made twice, and a mismatch between them would reject valid artefacts. | `check_tensors` removed. `axl_encoder_bind` is the single definition; `model.c` keeps only the manifest-vs-file tensor count. |
| 2 | Medium | One definition of the geometry | The XLM-R geometry was defined three times: macros in `model.c`, an enum in `encoder.h`, and `VOCAB_SIZE` in `tokenizer.c`. | One enum in `src/core/internal.h`, used by the manifest check, `axl_model_get_info`, the tokenizer, the encoder and CUDA. |
| 3 | Medium | Platform code must not block other modes | `session.c` had an `#error` on Windows for the POSIX pool. That made `AXL_EXEC_SERIAL` and `AXL_EXEC_CALLER`, which need no threads, unbuildable too, and the error text recommended a caller executor that could not be built. | The pool compiles only with POSIX threads. Elsewhere `AXL_EXEC_POOL` fails at session creation with `AXL_ERROR_INVALID_ARGUMENT`. `axl_fail`'s format check uses `gnu_printf` on MinGW, and `foundation.c` selects MinGW's C99 stdio. The library and both examples now cross-compile and link for Windows x86-64 with MinGW-w64 GCC 16 (`-Werror`); new CI job `windows-cross`. |
| 4 | Medium | Invariance tested, not assumed | Bit-identity between the default canonical tier and `scalar` was tested per tile (5 shapes). Over the full forward pass it was only recorded in receipts (300 queries, manual `cmp`). | `test_api` now embeds the golden texts on a `kernels = "scalar"` session and requires bit-identity with the default tier (NEON on arm64, AVX2 on x86-64 CPUs with it), in `make check`. |
| 5 | Low | Artefact and version identity | `axl_version()` returned the hard-coded `"0.1.0-m0"` while `VERSION` said `0.1.0-dev`. | The Makefile passes `VERSION` as `AXL_VERSION_STRING`. |

The project map now shows the one cross-module edge it missed: the model
loader calls the engine only to bind weights.

## Compatibility matrix

**Implemented / built / tested / qualified.**
- *Tested* means a check in `make check` or `check-cuda` compares the
  combination.
- *Qualified* means a receipt records model-backed gates on real data.

| Combination | State | Evidence |
| --- | --- | --- |
| scalar ≡ NEON, full forward, arm64 | **tested**, qualified | `test_api` (new); M3 part 1 receipt |
| scalar ≡ AVX2, full forward, x86-64 | **tested** where the CI host has AVX2; qualified | `test_api` (new); M3 part 2 receipt (core) |
| NEON (arm64, clang) ≡ AVX2 (x86-64, GCC) | qualified (manual) | M3 part 2: 300 queries byte-identical |
| serial ≡ pool ≡ caller | tested | `test_api`, `test_rerank` (serial vs pool) |
| 1 thread ≡ N threads | tested | `test_encoder` (hidden states) |
| packed batch ≡ single | tested | `test_api` (tight session), `test_rerank` (batch vs single) |
| `neon-fma` / `avx2-fma` | tested (tolerance) | `test_encoder --kernels`; M3 receipts |
| CUDA vs CPU | tested (tolerance) | `check-cuda`; M4 receipt (GB10 only) |
| CUDA single vs batch | tested (tolerance; not bit-identical by design) | `check-cuda` |
| caller executor for rerank | built, not tested | — (embed path tested; same executor code) |
| Windows | built (cross, MinGW), not run | `windows-cross` CI; pool unavailable until E5 |
| CUDA on sm_86 and sm_120 | built (CI), not run | M4 receipt: pending |

## Contract as it stands

- **Artefacts** are validated once at load: the manifest, hashes, geometry,
  the safetensors structure and the exact tensor set (`axl_encoder_bind`).
  Nothing parses pickles at runtime.
- **Tokenization** is exact against HF `tokenizers` (M0). It is independent of
  tiers, modes and threads.
- **Canonical CPU tiers** are bit-identical to `kernels.h` for every mode,
  thread count and packing. FMA tiers and CUDA are opt-in and
  tolerance-qualified.
- **The library** returns embeddings, sparse weights and raw logits. Dense
  L2 normalization is part of BGE-M3 itself and matches FlagEmbedding.
  Storage, quantization, candidate selection, fusion and provenance stay in
  the application.

## Roadmap items from this audit

- E5: a Windows pool, then run the tests on Windows (edge).
- Test the caller executor on the rerank path; cheap, add when next touching
  `test_rerank`.
- Cross-architecture identity (NEON ≡ AVX2) in CI: compare a fixed
  `axl-embed` output digest between the arm64 and x86-64 CI hosts once CI
  has cached artefacts (E1 follow-up).
