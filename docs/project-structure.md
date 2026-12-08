# Project structure and ownership

| Path | Owns | Boundary |
| --- | --- | --- |
| `include/axl.h` | Public C interface: models, tokenization, sessions and execution modes, embeddings | Versioned (`AXL_API_VERSION`, `struct_size`); no private types. |
| `src/core/` | Errors, allocator, arena, file mapping, SHA-256, logging, strict JSON, budget arithmetic (`plan.c`), parser bounds checks (`bounds.c`) | Shared mechanisms. `internal.h` is the private contract between modules, including the one definition of the XLM-R geometry. |
| `src/model/` | Artefact manifest and hash validation, safetensors validation, Unicode grapheme segmentation, XLM-R tokenizer, public model and tokenize API | Reads only validated artefacts; no execution. Weights are bound through `axl_encoder_bind`, the single definition of the tensor layout. `grapheme_tables.h` is generated (`tools/gen_grapheme_tables.py`). |
| `src/engine/` | Canonical scalar kernels, SIMD linear tiles (`kernels_linear.c`: scalar, NEON, AVX2, opt-in FMA), bit-identical vector expf/erff/GELU and attention scores (`kernels_vec.h`), encoder weight binding and packed-batch forward pass, heads, sessions and caller executor, the internal thread pool on POSIX threads or Win32 (`pool.c`) | No file formats or tokenizer policy. `kernels.h` defines the canonical bits that canonical SIMD tiers reproduce exactly. |
| `src/cuda/` | CUDA encoder backend (`make CUDA=1`): weight upload, cuBLAS FP32 GEMMs, embedding, LayerNorm, GELU and packed-sequence attention kernels | Only `src/engine/session.c` calls it (`axl_cuda.h`); heads stay on the CPU. Tolerance-qualified, not bit-identical. |
| `cli/` | Thin command-line clients (`axl-embed`, `axl-rerank`) | Public API plus `src/core` utilities (strict JSON, file mapping) through `internal.h`; no engine or model internals, no second implementation. |
| `examples/` | Public-API consumers | Compile against `include/` only. |
| `test/` | Unit, conformance (GraphemeBreakTest), tokenizer reference, golden encoder and public API tests; ABI probe and fixture; installed-consumer check | Model-backed tests need external artefacts and fixtures; they never ship weights. |
| `formal/` | TLA+ and Lean models (thread pool, budgets, parser bounds, tokenizer settling), buggy variants and C mutants, checks and source maps; the CRust run on the loader (`formal/crust`) | `make formal-check`; C drivers export tables from the library; models are pinned to reviewed source hashes. See [formal/README.md](../formal/README.md). |
| `fuzz/` | Fuzz targets for JSON, safetensors and tokenizer, plus seed corpora | Standalone deterministic drivers in `make check`; libFuzzer with `FUZZ=libfuzzer`. |
| `tools/` | Offline converter, golden and float64 reference generators, tokenizer and retrieval qualification harnesses | Python is development tooling only, never a runtime dependency. See [tools/README.md](../tools/README.md). |
| `config/sources.mk` | Canonical source membership and private include order | The single source inventory. |
| `config/axl.exports`, `config/axl.pc.in` | Exported symbols of the shared library; pkg-config template | `make abi-check` keeps the export list equal to the `AXL_API` functions. |
| `mk/toolchain.mk` | Compiler, warning, numerical (`-ffp-contract=off`), visibility and hardening policy | The root `Makefile` stays the only entry point. |
| `logo.png`, `logo-small.png` | Project logo (README) and padded 1280×640 social preview under 1 MB | Artwork only. |
| `docs/` | Architecture, roadmap, dated validation receipts and audits | Not executable proof; receipts point to reproducible commands. |
| `.github/workflows/` | CI: host checks, ABI and install checks, sanitizers, fuzz smoke, lint, hardening and source package, Windows native (MinGW-w64 gcc and clang, MSVC, clang-cl: tests, DLL, ABI) and cross-build, CUDA build | Host-only; model-backed and GPU qualification run on reserved hardware. |
| `AGENTS.md`, `CLAUDE.md`, `.claude/skills/` | Engineering contract for contributors and agents; audit skills | `make lint` enforces the mechanical rules (`tools/lint.py`). |

```mermaid
flowchart TD
  app[Application / Hull] --> api[include/axl.h]
  api --> model[src/model: artefacts, tokenizer]
  api --> engine[src/engine: sessions, encoder, heads]
  engine --> kernels[src/engine/kernels.h: canonical math]
  model --> core[src/core]
  model -- weight binding --> engine
  engine --> core
  engine -. executor callback .-> app
```

Arrows show dependency direction. The model loader calls the engine only to
bind weights (`axl_encoder_bind`); the tokenizer depends on neither the engine
nor threads. Through `AXL_EXEC_CALLER` the engine can call back into the
application's executor; it never calls storage or fusion code.

Build products (`build/`, `build-*`) and model artefacts, fixtures and
reference data are external and never committed.
