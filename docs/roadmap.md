# Roadmap: engineering standard

The product milestones M0–M4 are done (see the README's Status table); M5 is
Hull integration, in Hull. This roadmap covers the engineering work that brings
Axl Rose to the standard of its sibling Inkleberry Finn: automated gates,
audits, release engineering, formal verification, portability and GPU
evidence. Numerics and qualification evidence already meet that standard.

| # | Item | State |
| --- | --- | --- |
| E1 | CI and lint | **Done** (first CI run on push) |
| E2 | Dated C and axis audits, with fixes | **Done** ([C](audits/2026-12-07-c-audit.md), [axis](audits/2026-12-07-axis-audit.md)) |
| E3 | Release engineering | Planned |
| E4 | Formal verification (TLA+, Lean, CRust) | Planned |
| E5 | Windows | Started (cross-build in CI) |
| E6 | GPU evidence | Planned |
| E7 | Agent conventions (`AGENTS.md`, `CLAUDE.md`, audit skills) | **Done** |

## E1. CI and lint

GitHub Actions (`.github/workflows/ci.yml`), actions pinned by SHA, read-only
permissions:
- `make check` on Linux x86-64 (GCC, clang), Linux arm64 (GCC) and macOS (clang);
- ASan + UBSan with leak detection, ThreadSanitizer, libFuzzer smoke runs
  (JSON, safetensors; 30 s each);
- `make lint`: clang-format 18 and `tools/lint.py` (no termination, stdio,
  environment reads or raw allocation in `src/`; no FMA outside the opt-in
  tiers; public-header and client include boundaries; generated banner);
- CUDA compile and link for sm_121 and sm_86 in the NVIDIA container;
- Windows x86-64 cross-compile and link (MinGW-w64).

Model-backed and GPU checks need artefacts and hardware, so CI does not run
them; receipts in `docs/validation/` record them. Open follow-up: a CI job
with cached converted artefacts, so the golden encoder and reranker tests run
on every push.

## E2. Audits

Both audits ran on 2026-12-07 and their findings are fixed with regressions
(see [docs/audits](audits/README.md)). Repeat after each major change, as
Inkleberry does. Open items they raised:
- Tokenizer: stop at `max_tokens` instead of normalizing and segmenting the
  whole text first. That removes the remaining memory proportional to input
  size (up to ~430x). It touches the exact-tokenizer gate, so rerun the M0
  references.
- Floating-point environment: keep it a documented requirement, or set
  round-to-nearest without FTZ/DAZ around library tasks.
- Run `test_device_restore` (`check-cuda`) on a multi-GPU host.
- Test the caller executor on the rerank path.

## E3. Release engineering

- `VERSION`-driven `make install`, pkg-config file, shared library with
  version-scripted exports.
- ABI fixture for `include/axl.h` (struct sizes, offsets, enum values,
  exported symbols) with an `abi-check` target.
- Installed-consumer checks (C and C++) against the installed tree.
- ELF hardening flags (RELRO, BIND_NOW, stack protector, FORTIFY) and a check
  that they are present.
- Source package with an allowlist and checksums; release checklist.

## E4. Formal verification

Inkleberry's layout: one `formal/<area>/` per component with TLA+ and Lean
models, known-buggy variants the checker must reject (`MC_Buggy_*.cfg`),
`checks.json` and a `source-map.json` tying model actions to C code.
Candidates:
- **TLA+:** thread pool and `AXL_EXEC_CALLER` executor protocol (completion,
  no lost or duplicated work items, shutdown); session lifecycle
  (create, concurrent calls, free).
- **Lean:** token budgets: longest-first pair truncation, the `truncated`
  flag, packed-batch offsets and attention key ranges; bounds lemmas for the
  safetensors header and JSON parser.
- **CRust:** the parsers, the arena and the allocator wrappers.

Best started after E2 and E3, on an audited and frozen API.

## E5. Windows

The library and examples already cross-compile for Windows (MinGW-w64, CI),
and file mapping has a Windows implementation. Still to do: a Windows thread
pool (`AXL_EXEC_POOL` currently fails at session creation there), MSVC and
clang-cl builds, and running the tests on Windows. This also enables GPU tests
on edge (RTX 3090 Ti).

## E6. GPU evidence

- Qualify the RTX PRO 6000 (sm_120, core) and RTX 3090 Ti (sm_86, edge).
- A complete compute-sanitizer racecheck on a reserved host, or a small
  kernel-level driver that fits a shared GB10.
- GPU failure tests: device out of memory, invalid device, stream errors.
- A capability and evidence matrix: per tier and device, whether it is built,
  runtime-tested, qualified or pending.
