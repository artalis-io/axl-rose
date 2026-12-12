---
name: c-audit
description: Audit Xlm Rose's C API, parsers (JSON, safetensors, tokenizer.json), tokenizer on hostile text, ownership, executors and thread pool, canonical numerics and qualification evidence.
user-invocable: true
---

# Xlm Rose C audit

Adapted from Inkleberry Finn's `.claude/skills/c-audit/SKILL.md` (artalis-io/inkleberry
`ba0fc7d6`), itself adapted from bitnet.c's C-audit checklist (MIT, see `LICENSE.bitnet`) and
Jev Bush's error, concurrency, invariance and run-manifest audits. Self-contained; sibling
repositories are not runtime dependencies.

`/c-audit [paths]` audits without modifying runtime code. Default scope: `src/`, `include/`,
`cli/`, `examples/`, `fuzz/`, the build contracts (`Makefile`, `config/`, `mk/`) and the
qualification tools. `--fix` additionally authorises small reviewed fixes after the findings are
recorded.

## Procedure

1. Read `docs/design/architecture.md`, `docs/project-structure.md`, `THIRD_PARTY.md` and the
   validation receipts. Record the exact revision, dirty state and scope.
2. Run the mechanical tools and triage every hit; a tool hit is a candidate, not a finding:
   `make check` (with artefacts and golden fixtures), the clang static analyzer over every
   library TU, an extra-warnings build (`-Wconversion -Wsign-conversion -Wcast-qual -Wcast-align
   -Wundef -Wnull-dereference -Wformat=2 -Wvla`), cppcheck, clang-tidy `bugprone-*`/`cert-*`.
   In zsh, pass compiler flags as separate words (zsh does not split `$FLAGS`); prove each tool
   runs with a known-bad sample.
3. Memory safety: checked size arithmetic before allocation; offsets/alignment; allocator pairing
   (`xlm_alloc` vs arenas); initialisation; output clearing on failure; partial cleanup; borrowed
   and mapped lifetimes (pointers into the mmapped safetensors, the arena, JSON trees); bounds on
   strings, tokens, positions, packed rows and scratch; stack budgets of tasks that run on
   pool or caller-executor threads.
4. Untrusted inputs: `xlm-manifest.json`, `model.safetensors` (header length, dtype/rank/shape,
   byte ranges, gaps/overlaps/trailing data, alignment, shape-product overflow), `tokenizer.json`
   (normaliser chains, charsmap trie indices and string offsets reachable by lookup, vocabulary
   size and duplicates, control pieces), and user text (invalid UTF-8 rejected; worst-case time
   and memory on long runs, long grapheme clusters, >8k tokens; uint32 offsets).
5. Concurrency: model immutability after load; per-session state; the pool (generation counter,
   lost wakeups, shutdown, partial creation); caller-executor contract; thread-local errors;
   floating-point environment (FTZ/DAZ, rounding mode) on threads the library does not own.
6. Canonical numerics: every TU with float math built with `-ffp-contract=off` (and the clang
   pragma where relevant); canonical tiers bit-identical to scalar; vector helpers
   (`kernels_vec.h`) bit-identical to `kernels.h` with out-of-range lanes clamped before integer
   conversion; FMA tiers opt-in only and tolerance-qualified. Do not change kernels, goldens or
   numerical defaults to make an audit pass.
7. Evidence: exact artefact hashes, toolchains, hosts and thread counts; distinguish new runs
   from prior receipts; never relabel an old run as new.
8. Build/package/ABI: clang and GCC on arm64 and x86-64, `-Werror` cleanliness, public symbol
   namespace (`xlm_`), sanitizers (ASan/UBSan/TSan on Linux; ASan does not run with this Mac's
   toolchain), coverage-guided fuzzing (`FUZZ=libfuzzer`, library built with
   `-fsanitize=fuzzer-no-link`).
9. Report confirmed findings by severity with exact file:line, trigger, evidence, impact and the
   smallest fix. Separate rejected candidates, known limitations and checks not executed.

## Execution limits

Shared hosts (DGX Sparks with resident vLLM, `core`) run at most one moderate job at a time
after checking memory and load. Audit does not authorise installing system packages, stopping
services or changing host settings. User-local workarounds (for example a symlink for a missing
`libstdc++.so` dev link) are acceptable and must be recorded.

## Report

Write `docs/audits/YYYY-MM-DD-c-audit.md`: source/scope; findings table; category coverage; tool
outputs and false-positive triage; executed versus prior or unexecuted tests; numerical/golden
preservation; next steps.
