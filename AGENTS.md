# Axl Rose — agent engineering guide

Axl Rose is a correctness-first C11 library for XLM-R retrieval inference:
BGE-M3 dense and sparse embeddings and bge-reranker-v2-m3 scores. It follows
the engineering approach of its siblings, Inkleberry Finn and Jev Bush:
explicit ownership, narrow typed interfaces, recoverable errors, canonical
numerics and evidence before claims. Do not import their model code or imply
their qualification applies here.

## Read first

- `README.md`, [architecture](docs/design/architecture.md) (scope, numerics,
  API, milestones, decisions) and [project structure](docs/project-structure.md).
- [Roadmap](docs/roadmap.md) for the open engineering work.
- The latest receipts in `docs/validation/` before changing anything they measured.
- `THIRD_PARTY.md` before touching vendored or generated tables.

`main` is the integration branch. Use focused feature branches and require CI
before merging.

## Architecture and naming

| Path | Responsibility |
| --- | --- |
| `include/axl.h` | The only public header: versioned (`AXL_API_VERSION`, `struct_size`), no private types |
| `src/core/` | Errors, injected allocator, arena, file mapping, SHA-256, logging, strict JSON |
| `src/model/` | Artefact validation, safetensors, graphemes, XLM-R tokenizer, model API |
| `src/engine/` | Canonical scalar kernels (`kernels.h`), SIMD tiers, encoder, heads, sessions, executors |
| `src/cuda/` | Optional CUDA encoder (`make CUDA=1`); called only from `src/engine/session.c` |
| `cli/` | Thin clients; public API plus `src/core` utilities (JSON, mapping), never engine or model internals |
| `examples/` | Public API only |
| `test/`, `fuzz/` | Behavioural, golden, conformance and malformed-input tests |
| `tools/` | Python standard-library development tools; never a runtime dependency |
| `config/sources.mk` | The single source inventory |
| `mk/toolchain.mk` | Compiler, warning and numerical policy |

Public functions and types use `axl_`, macros and constants `AXL_`. Project-owned
internal symbols use the same prefix. Library code lives in the files listed in
`config/sources.mk`; update it when membership changes.

## Library contract

- Opaque owned handles, `struct_size`-versioned options, explicit status
  returns, thread-local error text through `axl_fail`. Document borrowed spans,
  ownership and thread safety in `include/axl.h`.
- No process termination, assertions on external input, environment reads,
  stdio output or shell commands in `src/`. `make lint` enforces this.
- Allocate through the injected allocator (`axl_malloc`, `axl_calloc`,
  `axl_free`, arenas). Only `src/core/foundation.c` calls the C library
  allocator. Check every size, offset and narrowing before use; bound parser work.
- Validate artefacts (manifest hashes, tensor names, dtypes, shapes) before use.
  Mapped files stay immutable for the mapping's lifetime.
- The library computes embeddings, sparse weights and scores. Storage,
  quantisation policy, candidate selection, fusion and provenance belong to the
  application (Hull). Do not add them here.
- No new dependencies or frameworks for routine changes.

## Numerics

- `src/engine/kernels.h` defines the canonical bits. Canonical SIMD tiers
  (NEON, AVX2) must stay **bit-identical** to scalar across thread counts,
  batch packing, architectures and compilers. Build with `-ffp-contract=off`;
  fused multiply-add appears only in the opt-in FMA tiers.
- The CUDA backend is **tolerance-qualified**: architecture §7 gates (dense
  cosine ≥ 0.99999; sparse ids identical above 1e-4, weight error ≤ 1e-4;
  rerank logit error ≤ 1e-3). Never describe it as bit-identical.
- Never change goldens, gates or truncation policy to make a test pass. A
  numerical change needs a new receipt with before and after evidence.

## Validation

For host, API or build changes:

```sh
make -j8 check                     # add AXL_ARTEFACTS=... AXL_GOLDEN=... for model-backed tests
make lint                          # clang-format 18.1.8 (CLANG_FORMAT=...) and tools/lint.py
make sanitize                      # Linux: ASan + UBSan
make thread-sanitize               # Linux; use setarch -R if TSan reports an unexpected mapping
make fuzz-smoke                    # Linux clang, libFuzzer
make abi-check install-check       # public ABI fixture, exports, installed C/C++ consumers
make harden-check distcheck        # Linux: ELF hardening; source package builds and tests
make formal-check                  # TLC and Lean (formal/README.md; tools via tools/formal.py --fetch)
```

Public API changes also update `test/abi_contract.c`, `test/fixtures/abi-1.json`
and `config/axl.exports` under the rules in [docs/release.md](docs/release.md):
appending fields is compatible; any other layout, value or symbol change is a
new ABI version.

Changes to kernels, the encoder, heads, tokenizer or CUDA also need
model-backed checks: `make check` with artefacts and goldens, `make check-long`
for long-sequence changes, and `make CUDA=1 check-cuda` on a GPU for CUDA
changes. Formatting-only or refactoring changes must leave `axl-embed` and
`axl-rerank` outputs byte-identical; compare with `cmp`.

Tokenizer changes also rerun the M0 gate against the Hugging Face references
(`tools/tokenizer_gate.sh`). `test_tokenizer_stream` keeps the streaming,
settling and checkpoint paths equal to a whole-word reference build. Its
checked build (`AXL_TOKENIZER_CHECK`) verifies the premises and conclusion of
`formal/settle` on every settle.

Parser bounds checks live in `src/core/bounds.c`, and `formal/safetensors`
and `formal/json` prove them. Add a new check there, not inline, and extend
the area's driver and theorems.

A change to a file listed in a `formal/*/source-map.json` needs the model
reviewed against it, then `tools/formal.py --review`. A change to
`src/core/plan.c` also needs its tables regenerated
(`tools/formal.py --regenerate`).

Tests exercise behaviour and failure boundaries: allocation faults, malformed
inputs, ownership, executors, truncation and packed batching. Add a focused
regression for every real bug. Report executed and pending checks separately,
with host, toolchain, tier and artefacts.

## Shared hardware

GPU and long CPU runs use the lab machines (`spark-*`, `core`, `edge`). Check
load and free memory first, never stop or disturb other workloads, and use
isolated working directories. compute-sanitizer racecheck needs more memory
than a shared GB10 has free; run it only on a reserved host. If no suitable
host is free, complete the independent checks and record the rest as pending.

## Audits

Repository skills: `.claude/skills/c-audit/` (`/c-audit`) and
`.claude/skills/axis-audit/` (`/axis-audit`). Reports go to `docs/audits/`
with the date and revision. Keep findings separate from fixes; do not
auto-fix numerical policy or goldens.

## Style and repository hygiene

C11, four-space indentation, snake_case, explicit bounds and error handling,
clang-format 18 (`make format`). Do not format generated files
(`src/model/grapheme_tables.h`, regenerated by `tools/gen_grapheme_tables.py`).
Keep patches focused. Never commit model weights, artefacts, golden fixtures,
reference outputs, credentials or build products. Documentation states only
what was measured; keep open gaps visible.
