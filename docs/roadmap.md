# Roadmap: engineering standard

The product milestones M0–M4 are done (see the README's Status table); M5 is
Hull integration, in Hull. This roadmap covers the engineering work that brings
Xlm Rose to the standard of its sibling Inkleberry Finn: automated gates,
audits, release engineering, formal verification, portability and GPU
evidence. Numerics and qualification evidence already meet that standard.

All seven items are done, and v0.1.0 was released on 2026-12-12
([receipt](validation/release-0.1.0-2026-12-12.md)).

| # | Item | State |
| --- | --- | --- |
| E1 | CI and lint | **Done** |
| E2 | Dated C and axis audits, with fixes and follow-ups | **Done** ([C](audits/2026-12-12-c-audit.md), [axis](audits/2026-12-12-axis-audit.md), 2026-12-12; all findings fixed) |
| E3 | Release engineering | **Done** ([release.md](release.md)) |
| E4 | Formal verification (TLA+, Lean, CRust) | **Done** ([formal/](../formal/README.md): thread pool, budgets, parser bounds, JSON string decoder, tokenizer settling and its marking walk; CBMC on the JSON, safetensors and tokenizer.json loaders, the layout checks included). CRust deferred as research; [coverage map](audits/2026-12-12-c-audit.md#formal-coverage) |
| E5 | Windows | **Done** (Win32 pool; MinGW-w64, MSVC and clang-cl builds and DLLs in CI on x64 and ARM64; model-backed suite and CUDA on edge; ARM64 hardware run closed as not needed) |
| E6 | GPU evidence | **Done** (RTX 3090 Ti and RTX PRO 6000 qualified, GB10 racecheck and sticky fault; two GPUs; CUDA failure tests, device out of memory included; [evidence matrix](evidence.md)) |
| E7 | Agent conventions (`AGENTS.md`, `CLAUDE.md`, audit skills) | **Done** |

## E1. CI and lint

GitHub Actions (`.github/workflows/ci.yml`), actions pinned by SHA, read-only
permissions:
- `make check` on Linux x86-64 (GCC, clang), Linux arm64 (GCC) and macOS (clang);
- ASan + UBSan with leak detection, ThreadSanitizer, libFuzzer smoke runs
  (JSON, safetensors; 30 s each);
- `make lint`: clang-format 18.1.8 (pinned; CI installs it from PyPI) and `tools/lint.py` (no termination, stdio,
  environment reads or raw allocation in `src/`; no FMA outside the opt-in
  tiers; public-header and client include boundaries; generated banner);
- CUDA compile and link for sm_121 and sm_86 in the NVIDIA container;
- Windows x86-64 cross-compile and link (MinGW-w64);
- ABI and installed-consumer checks on every host, ELF hardening and the
  source package on Linux (E3).

The workflow also runs on demand (`gh workflow run ci.yml`). Pushes did not
start runs on 2026-12-07; since 2026-12-08 they do again.

Model-backed checks run in CI since 2026-12-10: the `models` job (Linux
x86-64, GCC) downloads both models at pinned revisions (`tools/models.json`),
converts them with pinned Python packages (`tools/requirements-models.txt`),
checks every source and artefact hash, generates the golden fixtures and runs
`make check` with them; the converted files are cached
([receipt](validation/e1-models-ci-2026-12-10.md): GCC and the
floating-point environment test pass for the pinned artefacts; reranker
worst |d| 3.8e-06 against the FP32 reference). The `models-more` jobs
restore that cache and run the same suite with clang on x86-64, GCC on
arm64 Linux and under ThreadSanitizer (pool and caller executor with the
model). arm64 gives the same canonical forward digest and the same
3.81e-06 reranker delta as x86-64. GPU checks need
hardware, so receipts in `docs/validation/` record them.

## E2. Audits

Both audits ran on 2026-12-07 and their findings are fixed with regressions
(see [docs/audits](audits/README.md)). Repeat after each major change, as
Inkleberry does. Follow-ups they raised:
- **Done:** streaming tokenizer. Memory no longer grows with the text, and
  `xlm_embed` and `xlm_rerank` stop once the token budget is full. The M0 gate
  is unchanged ([receipt](validation/e2-tokenizer-stream-2026-12-07.md)).
- **Done:** floating-point environment. Library work runs in the default
  environment whatever the caller's, and the caller's is restored. This was
  a documented requirement before.
- **Done:** caller executor on the rerank path, tested in `test_rerank`.
- **Done (2026-12-11):** `test_device_restore` (`check-cuda`) on core's two
  RTX PRO 6000 cards, from either device ([E6 part 2](validation/e6-rtx-pro-6000-2026-12-11.md)).
- **Done (2026-12-08):** `test_encoder` with the restored `hu_512` fixture on
  spark-7468. Model-backed checks on x86-64 (edge, native Windows): the AVX2
  and scalar tiers match the M1 Max NEON output byte for byte. The
  floating-point environment test runs with the model on x86-64 Linux in the
  CI `models` job since 2026-12-10. On Windows
  x86-64 it passes since E5 ([E5 receipt](validation/e5-windows-pool-2026-12-08.md)),
  which also found and fixed a Windows hole in it: with MinGW-w64 on UCRT,
  `fesetenv(FE_DFL_ENV)` is a no-op.
- **Done (2026-12-10):** the C audit repeated over the changes since
  2026-12-07 ([report](audits/2026-12-10-c-audit.md)): three low findings
  (vocabulary pieces now capped at 1,024 bytes, `xlm_model_load` in the
  default floating-point environment, a documentation error), all fixed with
  regressions. Its FEAT_AFP hardening candidate was qualified on
  spark-7468 and applied separately
  ([receipt](validation/fpcr-afp-2026-12-10.md)).

## E3. Release engineering

Done; see [release.md](release.md):
- `make install` / `uninstall` (`PREFIX`, `DESTDIR`), pkg-config file
  `xlm.pc`, shared library `libxlm.so.1` / `libxlm.1.dylib` built with hidden
  visibility and an explicit export list (`config/xlm.exports`).
- `make abi-check`: public layouts and constants against
  `test/fixtures/abi-1.json`, with a coverage check so new members cannot be
  missed; exported symbols equal the `XLM_API` functions; the static archive
  stays in the `xlm_` namespace.
- `make install-check`: C11 and C++ consumers against the staged install,
  static, shared and through pkg-config.
- Hardening by default (stack protector; on Linux FORTIFY, PIE, full RELRO,
  NX stack) and `make harden-check` on the shipped binaries.
- `make dist` / `distcheck`: source package from `HEAD` with a package policy
  and checksum, rebuilt and tested from the tarball; `make release-check` and
  a release checklist.

All of it runs in CI, Windows DLLs included (E5).

**Single-file build (2026-12-11, [receipt](validation/amalgamation-2026-12-11.md)):**
`make amalgamate` writes `xlm.c` and `xlm.h` for projects that vendor the
source ([release.md](release.md#single-file-build)). `make amalgamation-check`
builds the library from that file alone, the way such a project would, and
runs the same tests and ABI checks. CI runs it with the models on arm64 GCC
and in the Windows jobs.

## E4. Formal verification

`make formal-check` follows Inkleberry's layout: one `formal/<area>/` per
component, known-buggy variants the checker must reject, `checks.json`, and a
`source-map.json` pinning the reviewed C sources. It runs in CI with TLC 1.7.4
and Lean 4.19.0, pinned by checksum. See [formal/README.md](../formal/README.md).

**Done:**
- `formal/pool`: a TLA+ model of the thread pool, covering safety and
  termination, with five buggy variants and three witnesses. Lean proofs of
  its chunk arithmetic.
- `formal/budget`: Lean proofs of longest-first truncation, rerank defaults,
  the passage policy and packed batches. The arithmetic now lives in
  `src/core/plan.c`, and the tables are exported from it.
- `formal/safetensors`, `formal/json` (2026-12-08): the parsers' bounds checks
  moved into `src/core/bounds.c`, exported and proved. C mutants must fail
  the named theorems. The work fixed a pointer bound in the JSON
  closing-quote scan: with a final backslash it formed a pointer one past
  the end of the input.
- `formal/settle` (2026-12-08): the settling rule of the streaming tokenizer,
  with its premises and conclusion checked on every settle by a checked
  build in `test_tokenizer_stream`.
- CRust (2026-12-08, [formal/crust](../formal/crust/README.md)): only the
  default release callback verifies. The allocator wrappers, arena, JSON
  vectors, safetensors parser and model lifecycle are outside CRust's
  current profile.

- `formal/json`, the string decoder (2026-12-09,
  [receipt](validation/e4-part2-2026-12-09.md)):
  - `parse_string_raw` is a loop over `xlm_json_string_step`, which is
    exported from the C code.
  - Lean proves that the loop never reads past the closing quote and never
    outgrows its buffer.
  - This replaces the hand model of the escape byte counts.
- `formal/settle`, the marking walk (2026-12-09, same receipt): settle's
  `a0` is proved to lie on every backtrace in the window, and is composed
  with `settle_sound`.

See the [E4 receipt](validation/e4-formal-2026-12-08.md).

- `formal/json`, the number grammar, and `formal/settle`, unknown runs and
  checkpoint mode (2026-12-09, [receipt](validation/e4-part3-2026-12-09.md)):
  - `parse_number` scans with an exported transition function, proved equal
    to RFC 8259's grammar; an accepted number has at most one '.', so its
    copy fits the buffer. No hand model of the grammar is left.
  - trace's fusing of unknowns, settle's dropped runs, checkpoint tracing
    with the carried run, checkpoint replay and the restart from base are
    proved on models of the C loops.

- Checkpoint replay checked at run time, and JSON control flow by CBMC
  (2026-12-09, [receipt](validation/e4-part4-2026-12-09.md)):
  - the checked build tests `checkpoint_replay`'s premises and the
    conclusions of `checkpoint_replay` and `restart_same` on every replayed
    segment (172,383 per run, 0 violations);
  - CBMC 6.11.0 checks json.c function by function on every input of up to
    3 bytes. The array and object parsers move the cursor only through the
    checked `take` and `at_end`.

- `formal/safetensors`, the parser's loops (2026-12-09,
  [receipt](validation/e4-part5-2026-12-09.md)): the shape product and the
  tiling walk are exported from `bounds.c` (`xlm_st_shape`, `xlm_st_tiles`)
  and tied to the Lean specifications; the parser's remainder is
  straight-line.

- JSON's containers and the safetensors parser's straight-line code by
  CBMC (2026-12-09, [receipt](validation/e4-part6-2026-12-09.md)):
  - `parse_array`, `parse_object` and the duplicate-key check are checked
    directly, and every JSON check runs on longer inputs: 16 bytes for the
    containers, 8 for numbers, 5 for strings;
  - `xlm_safetensors_parse` and its per-entry checks are checked on every
    file of up to 16 bytes. CBMC found that a failed parse could leave
    `out->metadata` set; it is now written only on success.

- The tokenizer.json loader by CBMC (2026-12-10,
  [receipt](validation/e4-part7-2026-12-10.md)): `formal/tokenizer` checks
  the base64 decoder, the charsmap's validation and layout, the vocabulary
  trie, the vocabulary loop and `xlm_tokenizer_build`, function by function
  on small inputs.

- The JSON layout of tokenizer.json (2026-12-10,
  [receipt](validation/e4-part8-2026-12-10.md)); superseded by part 9
  below, which verifies all four. The two kinds of evidence then differed:
  - **`check_metaspace`: CBMC-verified locally, within the checked bounds.**
    It is checked against an independent pattern on every perturbation of
    the Metaspace object: any kinds, strings up to one byte longer than
    expected, any member subset plus one unknown member. The check
    (`check_shape_metaspace`) takes about 19 min and more than 6 GB, so it
    runs locally with `tools/formal.py --slow`, not in CI. It does not
    depend on the fixtures.
  - **`check_added_tokens`, `check_normalizer`, `check_post_processor`:
    covered by exhaustive single-change tests on the two pinned fixtures,
    not verified.** CBMC exceeded the time and memory budget on them.
    `test_tokenizer`'s layout sweep applies every single deviation to the
    pinned `tokenizer.json` files (1,063 for bge-m3, 1,101 for the
    reranker) and requires each to be rejected, or accepted where the
    layout allows it; a planted bug was caught. The coverage is of those
    two files: a changed or added fixture needs the sweep rerun on it, and
    combinations of two or more deviations are not covered.

- The tokenizer.json layout checks verified (2026-12-11,
  [receipt](validation/e4-part9-2026-12-11.md)): `check_added_tokens`,
  `check_normalizer`, `check_metaspace` and `check_post_processor` are
  checked by CBMC against an independent pattern on every perturbation of
  their sections, combinations included, independently of the fixtures:
  - leaves come from one table of the literals the functions use, justified
    by leaf checks on the JSON helpers and a table check in `formal.py`;
  - the helpers, and the functions' own helpers once checked, are stubbed
    in their callers, so each check takes under four minutes, and all run in
    CI (`check_metaspace` took 19 min and was `--slow`).

**Deferred (2026-12-12):** CRust is a research project, and E4 does not wait
for it. Revisit if it comes to support allocator descriptors passed by
`const` pointer, arenas and field-projected allocators. Until then, the
ownership of the allocator wrappers, arena, JSON vectors, safetensors parser
and model lifecycle rests on tests (sanitizers, injected allocation
failures). The formal coverage as of 2026-12-12 is mapped in the
[2026-12-12 C audit](audits/2026-12-12-c-audit.md#formal-coverage).

## E5. Windows

**Done (2026-12-08, [receipt](validation/e5-windows-pool-2026-12-08.md)):**
- The internal pool runs on Win32 threads (`src/engine/pool.c`: SRW lock,
  condition variables, `_beginthreadex`). The protocol is the one
  `formal/pool` model-checks.
- The floating-point reset no longer relies on `fesetenv(FE_DFL_ENV)`, which
  is a no-op with MinGW-w64 on UCRT. It sets MXCSR (x86) and FPCR (arm64)
  explicitly.
- The test-harness defects found on edge are fixed: temporary files, the
  libm accuracy reference, and binary-mode outputs.
- The model-free `test_pool` runs on every platform.
- CI runs a `windows-native` job (MSYS2 UCRT64, gcc and clang) next to the
  cross-build.
- On edge (native Windows x86-64), the model-backed `make check` passes with
  GCC and clang. Pool outputs are byte-identical to macOS arm64.

**Done (2026-12-08, [receipt](validation/e5-windows-msvc-cuda-2026-12-08.md)):**
- MSVC (`cl` 19.44) and clang-cl builds through the same Make graph
  (`make CC=cl`, after `source tools/msvc-env.sh`, adapted from Inkleberry):
  `/W4 /WX`, `/fp:precise` (no FMA contraction), CPU detection by `cpuid`.
  Both pass the model-backed suite and reproduce the canonical bits of macOS
  arm64 byte for byte.
- Windows DLL and import library for all four toolchains (`libxlm-1.dll` +
  `libxlm.dll.a`; `xlm-1.dll` + `xlm-1.lib`), exports from
  `config/xlm.exports`; `install-check` and `abi-check` on Windows, with the
  DLL's export table read from the PE file.
- CUDA on Windows (`make CC=cl CUDA=1 CUDA_ARCH=86`): `test_cuda` and the
  tolerance gates pass on edge's RTX 3090 Ti.
- CI's `windows-native` job runs gcc, clang, cl and clang-cl.

**Done (2026-12-08, [receipt](validation/e5-windows-arm64-2026-12-08.md)):**
- Windows on ARM64 with `cl`, clang-cl and MinGW clang. NEON is selected and
  bit-identical to scalar. The DLL, consumers and ABI checks pass in CI
  (`windows-11-arm`).
- A canonical digest of the scalar reference is checked in every `make
  check`, so a compiler that changes canonical bits fails without the model.
- The floating-point guard restores MXCSR or FPCR itself, because MinGW-w64
  on ARM64 lost FTZ. The FTZ checks now run under `cl` too.
- CI builds CUDA with `cl` on Windows, and for sm_120.

**Closed (2026-12-12):** the model-backed suite on ARM64 Windows hardware is
not pursued. There is no host, and the project does not need it. ARM64
Windows builds, links and passes the model-free tests in CI, and the canonical
digest check guards its bits.

## E6. GPU evidence

**Done (2026-12-08, [receipt](validation/e6-gpu-2026-12-08.md)):**
- RTX 3090 Ti (sm_86, Windows, edge) qualified:
  - the tolerance gates (with E5);
  - the full-depth practitioner rerank, with the Phase 0 gains reproduced;
  - throughput of 22,200–27,000 tokens/s;
  - memcheck, synccheck and racecheck clean (the first completed racecheck).
- `test_cuda_fault`: invalid devices, a caller's pending launch error,
  device out of memory (opt-in, discrete GPUs) and a sticky device fault.
  The library fails cleanly in each case, and the CPU path survives a lost
  GPU context.
- [Capability and evidence matrix](evidence.md): for each tier and device,
  whether it is built, tested, qualified or pending.

**Done (2026-12-11, [receipt](validation/e6-rtx-pro-6000-2026-12-11.md)):**
- RTX PRO 6000 Blackwell (sm_120, Linux, core) qualified on both cards:
  - the tolerance gates;
  - the full-depth practitioner rerank, all 108 questions in reference order;
  - throughput of 44,600–48,700 tokens/s;
  - memcheck, synccheck and racecheck clean.
- Device out of memory reached as a status: every session creation under
  pressure fails with `XLM_ERROR_OUT_OF_MEMORY`, nothing leaks, the session
  recovers.
- The two-GPU device test passes.

**Done (2026-12-12, [receipt](validation/e6-gb10-2026-12-12.md)):** the GB10 (sm_121, spark-7468):
- racecheck clean (0 hazards) on the 620-row packed batch, over the
  library's own kernels; cuBLAS's SGEMM is excluded, because racecheck of
  it grows by 6–7 GB a minute on the GB10's unified memory;
- the sticky-fault step: the GPU session fails, a new one is refused, the
  CPU session stays within the gate.

E6 has no open items; the device out-of-memory test does not apply to the
GB10, an integrated GPU.
