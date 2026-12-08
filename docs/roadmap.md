# Roadmap: engineering standard

The product milestones M0–M4 are done (see the README's Status table); M5 is
Hull integration, in Hull. This roadmap covers the engineering work that brings
Axl Rose to the standard of its sibling Inkleberry Finn: automated gates,
audits, release engineering, formal verification, portability and GPU
evidence. Numerics and qualification evidence already meet that standard.

| # | Item | State |
| --- | --- | --- |
| E1 | CI and lint | **Done** |
| E2 | Dated C and axis audits, with fixes and follow-ups | **Done** ([C](audits/2026-12-07-c-audit.md), [axis](audits/2026-12-07-axis-audit.md)); multi-GPU test pending |
| E3 | Release engineering | **Done** ([release.md](release.md)) |
| E4 | Formal verification (TLA+, Lean, CRust) | **Started** ([formal/](../formal/README.md): thread pool, budgets, parser bounds, tokenizer settling; CRust run recorded) |
| E5 | Windows | Started (cross-build in CI) |
| E6 | GPU evidence | Planned |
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

Model-backed and GPU checks need artefacts and hardware, so CI does not run
them; receipts in `docs/validation/` record them. Open follow-up: a CI job
with cached converted artefacts, so the golden encoder and reranker tests run
on every push.

## E2. Audits

Both audits ran on 2026-12-07 and their findings are fixed with regressions
(see [docs/audits](audits/README.md)). Repeat after each major change, as
Inkleberry does. Follow-ups they raised:
- **Done:** streaming tokenizer. Memory no longer grows with the text, and
  `axl_embed` and `axl_rerank` stop once the token budget is full. The M0 gate
  is unchanged ([receipt](validation/e2-tokenizer-stream-2026-12-07.md)).
- **Done:** floating-point environment. Library work runs in the default
  environment whatever the caller's, and the caller's is restored. This was
  a documented requirement before.
- **Done:** caller executor on the rerank path, tested in `test_rerank`.
- **Open:** run `test_device_restore` (`check-cuda`) on a multi-GPU host. None
  of the reachable hosts has two GPUs
  ([hardware receipt](validation/hardware-2026-12-08.md)).
- **Done (2026-12-08):** `test_encoder` with the restored `hu_512` fixture on
  spark-7468. Model-backed checks on x86-64 (edge, native Windows): the AVX2
  and scalar tiers match the M1 Max NEON output byte for byte. Open: the
  floating-point environment test on x86-64, which needs a Linux x86-64
  host or the Windows pool.

## E3. Release engineering

Done; see [release.md](release.md):
- `make install` / `uninstall` (`PREFIX`, `DESTDIR`), pkg-config file
  `axl.pc`, shared library `libaxl.so.1` / `libaxl.1.dylib` built with hidden
  visibility and an explicit export list (`config/axl.exports`).
- `make abi-check`: public layouts and constants against
  `test/fixtures/abi-1.json`, with a coverage check so new members cannot be
  missed; exported symbols equal the `AXL_API` functions; the static archive
  stays in the `axl_` namespace.
- `make install-check`: C11 and C++ consumers against the staged install,
  static, shared and through pkg-config.
- Hardening by default (stack protector; on Linux FORTIFY, PIE, full RELRO,
  NX stack) and `make harden-check` on the shipped binaries.
- `make dist` / `distcheck`: source package from `HEAD` with a package policy
  and checksum, rebuilt and tested from the tarball; `make release-check` and
  a release checklist.

All of it runs in CI. Open: Windows DLL and import library (with E5);
an amalgamated single-file build if Hull wants to vendor the source.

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

See the [E4 receipt](validation/e4-formal-2026-12-08.md).

**Next:**
- The marking walk, unknown runs and checkpoint mode of the tokenizer: a
  model of the C loop, beyond the checked build.
- The parsers' control flow (that each pointer is formed only after its
  check), for example by moving more of the parsers into checked functions.
- CRust: revisit when it supports allocator descriptors passed by `const`
  pointer, arenas and field-projected allocators; or wrap the loader in
  shapes it admits.

## E5. Windows

The library and examples already cross-compile for Windows (MinGW-w64, CI),
and file mapping has a Windows implementation. Still to do: a Windows thread
pool (`AXL_EXEC_POOL` currently fails at session creation there), MSVC and
clang-cl builds, and running the tests on Windows. This also enables GPU tests
on edge (RTX 3090 Ti).

Native MinGW-w64 on edge (2026-12-08,
[hardware receipt](validation/hardware-2026-12-08.md)) builds cleanly. Its
canonical results are byte-identical to macOS arm64. The test harness has
four Windows defects to fix with the pool:
- `test_foundation` writes to a hard-coded `/tmp`;
- `test_api` and `test_rerank` need pool sessions;
- `test_encoder`'s accuracy reference is the host libm (MinGW `erff`, 3 ulp);
- the CLIs write CRLF.

## E6. GPU evidence

- Qualify the RTX PRO 6000 (sm_120, core) and RTX 3090 Ti (sm_86, edge).
- A complete compute-sanitizer racecheck on a reserved host, or a small
  kernel-level driver that fits a shared GB10.
- GPU failure tests: device out of memory, invalid device, stream errors.
- A capability and evidence matrix: per tier and device, whether it is built,
  runtime-tested, qualified or pending.
