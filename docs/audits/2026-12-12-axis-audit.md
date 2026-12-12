# Architecture axis audit (2026-12-12)

**Scope:** the whole repository at `15ac967`, following
`.claude/skills/axis-audit/SKILL.md`. This repeats the
[2026-12-07 audit](2026-12-07-axis-audit.md) (`c4d274f`), after 46 commits:
- the Win32 pool (E5);
- two GPUs and the RTX PRO 6000 and GB10 runs (E6);
- the single-file build;
- the session busy flag;
- the FEAT_AFP floating-point bits;
- the formal work (E4).

It ran with the [2026-12-12 C audit](2026-12-12-c-audit.md). Nothing in the
runtime code was changed.

**Host:** M1 Max, macOS 26, Apple clang 17, plus Homebrew GCC 14.2 for the
single-file probes. Nothing ran on x86-64 for this audit, so x86-64 rests on
CI.

**Decision:** still sound.
- Every axis can be replaced without editing the others, and the separations
  hold mechanically.
- **One medium finding:** the single-file build's contraction guard is weaker
  than `release.md` says.
- **Six low findings:** whether contracts are actually tested, lint coverage,
  and dead integration code.
- **Both open items from 2026-12-07 are closed:**
  - the caller executor is now tested on the rerank path;
  - NEON ≡ AVX2 is checked in CI, through the canonical forward digest on
    synthetic weights.

## Axis map (current code)

| Axis | Owner | Interface to the rest |
| --- | --- | --- |
| Artefacts | `tools/convert.py` (offline) → `model.c` (manifest, hashes, geometry) → `safetensors.c` → `axl_encoder_bind` (the only tensor-layout definition) | `axl_encoder_weights`: views into the mapping |
| Tokenization | `tokenizer.c`, `grapheme.c` | `axl_tokenizer_encode[_pair]` → `axl_token_list` |
| Packing and budgets | `plan.c` (`axl_pack_batch`, `axl_pair_truncation`, `axl_rerank_defaults`; proved in `formal/budget`) | called by `embed_all`, `rerank_all` |
| Numerics | `kernels.h` (canonical scalar), `kernels_vec.h` (8-lane `expf`/`erff`/GELU/scores, chosen at compile time by `AXL_HAVE_VEC`), `kernels_linear.c` (tile tiers, `axl_linear_select`), `src/cuda/encoder.cu` (tolerance tier) | `axl_exec.linear`; `axl_cuda_forward` |
| Execution | `encoder.c` `axl_exec_serial`; `pool.c` `axl_pool_for` (POSIX and Win32); `session.c` `caller_for` → `run_guarded` | `axl_exec {context, parallel_for, workers, linear}` |
| Floating-point environment | `foundation.c` `axl_fpenv_enter`/`leave`/`default` (MXCSR; FPCR with FEAT_AFP's FIZ, AH and NEP) | `session.c`, `model.c`, `pool.c` |
| Library/application | `include/axl.h`: 15 exports, equal to `config/axl.exports` | dense, sparse, raw logits; storage, fusion and the sigmoid stay with the caller |

`session.c` is the composition root. It is the only engine object that
imports tokenizer symbols (`nm -u` per object).

The session's tier names only the linear tile. Attention scores, `expf` and
GELU use `kernels_vec.h` wherever the compiler has vector extensions, so a
`kernels = "scalar"` session is not a pure scalar build. What shows the two
agree is that the MSVC builds, which have no `AXL_HAVE_VEC`, reproduce
`AXL_CANONICAL_FORWARD`.

## Traces

**`axl_embed`**
1. Arguments are validated; then `busy_enter`, `axl_fpenv_enter`,
   `embed_all`.
2. `axl_tokenizer_encode` per text, streaming and capped at `max_tokens`.
3. `axl_pack_batch` packs the texts into `ids`/`offsets` within the
   session's `max_tokens`.
4. `forward()` runs one of two paths:
   - **CPU** (`axl_encoder_forward_batch`): `row_pos`/`row_kb`/`row_ke`,
     then `emb_run`. Per layer: three `linear` calls (tiles through
     `exec.linear`), `attn_run`, `linear`, `ln_run`, `linear`, `gelu_run`,
     `linear`, `ln_run`. Each step goes through `ex->parallel_for`.
   - **CUDA** (`axl_cuda_forward`).
5. `embed_heads` on the calling thread: `axl_head_dense`,
   `axl_head_sparse_tokens` (canonical `axl_dot8`), then sort and max per id.
6. `axl_fpenv_leave`, `busy_leave`.

**`axl_rerank`**
1. `axl_rerank_defaults`, then `busy_enter`, `axl_fpenv_enter`.
2. Under `PASSAGE`, the query is tokenized once.
3. `pair_ids` per passage:
   - `LONGEST_FIRST`: `axl_tokenizer_encode_pair`;
   - otherwise the passage is encoded into the room left, as
     `<s> q </s></s> p </s>`.
4. `axl_pack_batch`, `forward(cls_only = 1)`, then `axl_head_rerank` (raw
   logit).

**Tier selection.**
- `parse_cuda` routes `"cuda[:N]"` to `axl_cuda_create`. In a build without
  CUDA it returns `INVALID_ARGUMENT`.
- Any other name goes to `axl_linear_select`, which scans `neon`, `avx2`,
  `scalar`, `neon-fma`, `avx2-fma`.
- With no name, the first canonical tier the CPU supports. The FMA tiers are
  selected only by exact name.
- An unknown or unavailable name gives `INVALID_ARGUMENT`.

**Executor dispatch.**
- `SERIAL`: one call.
- `POOL`: the job is published under the mutex, the caller claims chunks too,
  then waits on `done_cv`. Workers start in `axl_fpenv_default`.
- `CALLER`: the user's `parallel_for` with `run_guarded`, which enters and
  leaves the floating-point environment for each task.

**CUDA dispatch.**
1. `axl_cuda_forward` validates the offsets, stages the row tables and saves
   the current device.
2. On the device: uploads, `embed_kernel`, then per layer fused QKV
   `cublasSgemm`, `bias_act`, `attention_kernel`, gemm, `residual_ln_kernel`,
   gemm, GELU, gemm, `residual_ln_kernel`.
3. It downloads, synchronises and restores the device. The heads run on the
   CPU.

## Mechanical separation proofs

| Claim | Proof (run for this audit) | Result |
| --- | --- | --- |
| No stdio output, environment reads or termination in `src/` | grep for `printf`, `fprintf`, `puts`, `fputs`, `fwrite`, `perror`, `stdout`, `stderr`, `getenv`, `secure_getenv`, `exit`, `abort`, `assert`, `system`, `popen` | 0 hits (`snprintf` into buffers only) |
| Raw allocation only in `foundation.c` | grep `malloc`, `calloc`, `realloc`, `free`, `strdup` | 3 hits, all in `foundation.c`. `encoder.cu` uses `cudaMalloc`/`cudaMallocHost` for device and pinned memory; its host structure uses `axl_calloc`. |
| No mutable global state | `nm -m` on every object | only the thread-local `last_error`; the same for the single-file object |
| Engine independent of tokenizer and JSON | `nm -u` per object | `kernels_linear.o` imports only `strcmp`. `encoder.o` imports `axl_safetensors_find` (binding), allocation and errors. Only `session.o` imports `axl_tokenizer_encode[_pair]`. |
| Tokenizer independent of engine, threads and floating-point tiers | `nm -u tokenizer.o grapheme.o` | no executor, pool, pthread, kernel or fpenv symbols. The Viterbi scores (double) are computed inside the callers' environment guard. |
| Platform conditionals scoped | grep `_WIN32`, `_MSC_VER`, `__MINGW*`, `__APPLE__` | `foundation.c` 9, `kernels_linear.c` 3, `pool.c` 2, `session.c` 1 (busy-flag atomics), `internal.h` 1, `kernels.h` 1 (floating-point pragma) |
| ISA conditionals scoped | grep ISA macros | `kernels_linear.c` 3, `foundation.c` 3 (FPCR, MXCSR) |
| CUDA conditionals scoped | grep `AXL_HAVE_CUDA`, `__CUDACC__` | `AXL_HAVE_CUDA` 5, all in `session.c`; `__CUDACC__` 0 |
| FMA only in opt-in tiers (arm64) | `otool -tV` on `libaxl.dylib` | 16 FMA instructions, all in `_tile_neon_fma`. The same in the single-file object built with the project's flags. |

**What `tools/lint.py` enforces is narrower than the table** (finding 3). It
scans for `exit`/`abort`/`assert`/`system`/`popen`/`getenv(`, `printf`
family to `stdout`/`stderr`, raw allocation outside `foundation.c`, `fma(`
outside `kernels_linear.c`, and include boundaries. Of nine planted
violations it caught one. It missed:
- `fputs` and `fwrite` to stdio;
- `secure_getenv`;
- `strdup`;
- a mutable file-scope static;
- `vfmaq_f32` and `_mm256_fmadd_ps` outside the tile file.

These separations hold today by the commands above. FMA inside canonical code
is caught in CI by the canonical digests, not by lint.

## Invariance matrix

*Tested* means a comparison in `make check` or `check-cuda`; *qualified*
means a receipt with model-backed gates.

| Combination | State | Evidence |
| --- | --- | --- |
| default tier ≡ scalar, full forward, embed | **tested**, qualified | `test_api` (`scalar` session); M3 receipts |
| default tier ≡ scalar, rerank | not tested directly | shared encoder; the forward digest includes the rerank head |
| NEON ≡ AVX2 ≡ scalar (MSVC, no vector extensions) | **tested in CI** (synthetic weights) | `AXL_CANONICAL_FORWARD` in `test_encoder --kernels-only` on every host, `windows-native` and `windows-arm64` job. *Closes the 2026-12-07 item.* |
| the same on the real models across hosts | qualified (manual) | M3 part 2, E5. The CI `models` jobs compare with the golden fixtures by tolerance, not with a pinned digest. |
| serial ≡ pool ≡ caller, embed | tested | `test_api` |
| serial ≡ pool ≡ caller, rerank | **tested** | `test_rerank` caller block, also under a perturbed environment. *Closes the 2026-12-07 item.* |
| 1 ≡ N threads | tested | `test_api` (pool 8, 4, 3), `test_encoder`, forward digest (4) |
| packed batch ≡ single | tested | `test_api` tight session, `test_rerank` |
| independent of the caller's floating-point environment | tested | `test_api`, `test_rerank` (`FE_UPWARD` + FTZ), `test_pool`, `test_model_fenv` |
| one call at a time | tested for embed | `test_api` overlap test (another thread, nested). Rerank shares `busy_enter` but is not tested. |
| `neon-fma` / `avx2-fma` | built, qualified (M3, E5) | **not run** in `make check` or CI (finding 2) |
| single-file build | tested | CI `models-more` (arm64 GCC, models); Windows x64 ×4 and ARM64 ×3, model-free |
| Linux, macOS, Windows x64 and ARM64 | tested (CI) | Windows x64 model-backed qualified (E5). ARM64 Windows model-backed closed as not needed (2026-12-12). |
| CUDA vs CPU, single vs batch | tested (tolerance), qualified | GB10, RTX 3090 Ti, RTX PRO 6000 ×2 (M4, E5, E6) |
| CUDA device restore, two GPUs | qualified | E6 part 2 |

## Findings

| # | Severity | Principle | Finding | Smallest fix |
| --- | --- | --- | --- | --- |
| 1 | Medium | Honest contract; canonical tiers bit-identical | **The single-file build does not stop contraction under clang's `-ffp-contract=fast`.** `release.md` says `axl.c` "turns floating-point contraction off itself". Clang lets `-ffp-contract=fast` override `#pragma STDC FP_CONTRACT OFF`, and also a file-scope `#pragma clang fp contract(off)` (checked on a probe: 7 FMAs either way). The flag defines no macro, so the prelude cannot `#error` on it. `axl.c` built with Apple clang 17 `-O3 -ffp-contract=fast` has 336 FMA instructions, in `attn_run`, `gelu_run`, `axl_gelu`, `axl_head_rerank`, `tile_neon` and `tile_scalar`. A vendoring project whose global flags include it gets non-canonical bits silently, and nothing in that project runs the digests. GCC's `optimize` pragma does override the flag (0 FMAs on the probe), except where the prelude skips it: GCC for Apple targets (`-std=c11`), which gave 457. | Say in `release.md` and the prelude that `-ffp-contract=fast` is not supported. Better: a run-time probe in the same translation unit (`x*y+z` on volatile inputs, compared with the rounded result), checked once at `axl_session_create` for canonical tiers. |
| 2 | Low | Invariance tested, not assumed | The FMA tiers are never run in `make check` or CI. `test_linear_backends` (`test_encoder.c:193`) lists `scalar`, `neon`, `avx2`, and no build target passes `--kernels`. A tail or lane bug in `tile_avx2_fma` would pass CI. | Compare `neon-fma` and `avx2-fma` with scalar by tolerance on the five shapes. |
| 3 | Low | Separations enforced mechanically | `tools/lint.py` misses most of the separations it stands for (above). | Widen the patterns (`fputs`, `fwrite`, `vfprintf`, `\w*getenv`, `strdup`, FMA intrinsics). Add an `nm`/`objdump` step to CI: writable data, and FMA by symbol. |
| 4 | Low | Contract honesty | A CUDA session ignores the execution mode. `axl_session_create` creates the pool before `parse_cuda`, so `POOL` + `"cuda"` starts `threads − 1` idle workers, and a `CALLER` executor is never called. The assignment `s->exec.linear = axl_linear_select(NULL, NULL); /* CPU-side heads */` is dead: the heads call `axl_dot8` directly. | Skip the pool for CUDA sessions, or say in `axl.h` that mode and threads do not apply; drop the dead assignment. |
| 5 | Low | Contract tested | `axl.h` requires 256 KiB of stack on executor threads, but both the pool (`POOL_STACK`) and the test executor (`test_exec.h`) use 1 MiB, so the stated minimum is never exercised. `attn_run` keeps `float s[AXL_MAX_TOKENS]` (32 KiB) on the stack. `axl_workspace.scores` (workers × `max_tokens` floats, `encoder.c:115`) is allocated and never read; `axl_exec.workers` only sizes it. | Run the test executor at 256 KiB. Remove `scores` and `workers`. |
| 6 | Low | One definition | The packed-row semantics are defined twice: offset validation, `row_pos` and the key ranges in `axl_encoder_forward_batch` and in `axl_cuda_forward`. | One `axl_pack_rows` in `plan.c` used by both, which `formal/budget` could cover. |
| 7 | Low | Canonical numerics | Nothing checks `FLT_EVAL_METHOD`. `kernels_linear.c` and `foundation.c` accept `__i386__`/`_M_IX86`, where x87 excess precision would give non-canonical bits silently. | `#if FLT_EVAL_METHOD != 0` → `#error` in `kernels.h`. |

**Test gaps (low):**
- the busy refusal on the rerank path;
- default ≡ scalar on the rerank path;
- the forward digest does not print the tier that ran;
- no pinned digest of real-model output across the CI hosts, though the
  artefacts are pinned in `tools/models.json`.

## Contract as it stands

- **Artefacts** are validated once at load. `axl_encoder_bind` is the single
  tensor layout. Nothing parses pickles at run time.
- **Tokenization** is exact against Hugging Face (M0), and independent of
  tiers, modes, threads and the caller's floating-point environment.
- **Canonical CPU tiers** are bit-identical to `kernels.h` across modes,
  threads, packing, architectures and the supported compilers, when built
  with the project's flags. The single-file build keeps this except under
  `-ffp-contract=fast` with clang, or with GCC for Apple targets (finding 1).
- **FMA tiers and CUDA** are opt-in and tolerance-qualified. CUDA results
  depend on batch composition, and the execution mode does not apply to
  CUDA (finding 4).
- **One call at a time per session** is enforced by the busy flag.
- **The library** returns embeddings, sparse weights and raw logits, and
  holds no application policy.

## Fixes (2026-12-12, same day)

Every finding and test gap was fixed after this report was written, on the
user's request:

| # | Commit | Fix | Check |
| --- | --- | --- | --- |
| 1 | `3c36501` | A run-time probe (`axl_fp_contracts` in `kernels.h`: the square of 1 + 2^-12 minus 1 + 2^-11 is exactly 2^-24 only when fused, in any rounding mode). A canonical tier then fails with `AXL_ERROR_INTERNAL`; the FMA tiers still work. `release.md`, the prelude and `axl.h` say so. | `axl.c` built with `-ffp-contract=fast` (Apple clang 17, and GCC 14 with `-std=c11`): default and `scalar` sessions refused, `neon-fma` created; without the flag all three are created. `test_encoder`: the library does not contract, and the probe sees a fused build. |
| 2 | `3c36501` | `test_encoder` compares `neon-fma` and `avx2-fma` with scalar on the five shapes, each output within 4 · in · ε of the scale sum. | Worst 5.3e-5 of the bound; a planted bug that skips one 8-term block fails it (1.7–27× the bound) |
| 3 | `deb37f1` | `lint.py` widened (stdio, environment, allocation, FMA intrinsics) plus a rule against mutable file-scope statics; `--self-test` in `make lint` plants 19 violations. `tools/check_objects.py` (`make objects-check`, Linux CI host jobs): no writable data but `last_error`, FMA only in `_fma` functions; with a self-test. | Self-tests report every planted violation; the sources pass |
| 4 | `3c36501` | A CUDA session validates the mode and starts no pool; the dead `exec.linear` assignment is gone; `axl.h` says the mode does not apply. | CI's CUDA build jobs compile it; not run on a GPU here |
| 5 | `3eaab4f`, `3c36501` | The test executor runs at the documented 256 KiB; `axl_workspace.scores` and `axl_exec.workers` removed. | `test_api`, `test_rerank` pass with 256 KiB executor threads |
| 6 | `adff928` | `axl_pack_rows` (`encoder.c`) is the single packed-row layout, used by `axl_encoder_forward_batch` and `axl_cuda_forward`. | `test_encoder --kernels-only`: positions, key ranges, and no rows written on invalid offsets; CUDA compiled by CI, not run on a GPU here |
| 7 | `3c36501` | `kernels.h` stops the build when `FLT_EVAL_METHOD != 0`. | i386 with x87 math is refused; i386 with SSE2 math and x86-64 pass |
| gaps | `3eaab4f`, `3c36501`, `5903772` | Rerank busy refusal and default ≡ scalar on rerank tested; the forward digest line names the tier and the vector math; `test_api` and `test_rerank` pin digests of the real models' output (`9c132606bb7a664d`, `971254920766a9d4`), which every CI model job must reproduce. | `make check` |

## Roadmap from this audit

All items below are done (see Fixes).

1. Finding 1: documentation now; a run-time contraction probe at session
   creation.
2. Finding 2: the FMA tiers in `test_linear_backends`, by tolerance.
3. Finding 3: wider lint patterns and a symbol/disassembly step in CI.
4. Test gaps: rerank busy refusal, rerank default ≡ scalar, the tier in the
   digest line, a pinned real-model digest in the CI `models` jobs.
5. Findings 4–7, as cleanup.
