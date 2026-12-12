# Receipt: Axl Rose renamed Xlm Rose (2026-12-12)

Change: the project, its C namespace and every artefact name move from Axl
Rose to Xlm Rose. Source: the commit that adds this receipt, on top of
`f897c3a`.

**Result:** the rename changes no computed bit. Every canonical and model
digest is unchanged. The only data that changes is the artefact format
string, so converted artefacts get new pinned hashes.

## What was renamed

| Before | After |
| --- | --- |
| `axl_` / `AXL_` (functions, types, macros, internal symbols) | `xlm_` / `XLM_` |
| `include/axl.h`, `src/cuda/axl_cuda.h` | `include/xlm.h`, `src/cuda/xlm_cuda.h` |
| `libaxl.a`, `libaxl.so.1`, `libaxl.1.dylib`, `axl-1.dll`, `axl.pc` | `libxlm.a`, `libxlm.so.1`, `libxlm.1.dylib`, `xlm-1.dll`, `xlm.pc` |
| `axl-embed`, `axl-rerank` | `xlm-embed`, `xlm-rerank` |
| `axl.c` (single-file build) | `xlm.c` |
| `AXL_ARTEFACTS`, `AXL_GOLDEN`, `AXL_LEAN`, ... | `XLM_ARTEFACTS`, `XLM_GOLDEN`, `XLM_LEAN`, ... |
| Artefact format `axl-rose-artefact/1`, `axl-manifest.json` | `xlm-rose-artefact/1`, `xlm-manifest.json` |

Dated receipts and audits keep the old names; they record what was run at
the time. Nothing had been released against the old names, so the ABI stays
at version 1 ([release.md](../release.md#versions-and-abi)).

## Artefacts

The format string sits in `xlm-manifest.json` and in `model.safetensors`'s
`__metadata__`. The new string has the same length as the old one, so the
safetensors header keeps its length and padding. The migrated file is
byte-identical to what `tools/convert.py` now writes. `tools/rename_artefacts.py`
patches existing artefacts in place:
- it checks the old hash first;
- it computes the new hash before writing and checks it against
  `tools/models.json`;
- it renames the manifest.

| Model | `model.safetensors` before | after |
| --- | --- | --- |
| bge-m3 | `76435950…4a363` | `f4bb6d685b0bdc6bead3cb243bbe0c25ecba9d6251583925054622eb1a8e9b54` |
| bge-reranker-v2-m3 | `bfc704a7…ffc8b` | `7c327c9e0753e956039035ab3e04bd032b2457307ae7334d8416dcfc7de51514` |

`tokenizer.json` is the upstream file and does not change. CI's model cache is
keyed on `tools/convert.py`, so CI reconverts from the pinned sources and
checks the new hashes independently of the migration tool.

Two manifest-tamper cases in `test_tokenizer` keyed on the first hex digit
of the old bge-m3 hash (`7`); they now key on the new one (`f`). All 17 tamper
variants are still refused.

## Checks (M1 Max, Apple clang, macOS)

| Check | Result |
| --- | --- |
| `make check` with the migrated artefacts and golden fixtures | pass; kernels `11f23c42ba07e424`, forward `120e5f8f4634da70`, model `9c132606bb7a664d`, rerank `971254920766a9d4`, all unchanged |
| `make lint` (clang-format 18.1.8, lint self-test) | pass |
| `make abi-check install-check amalgamation-check` | pass; 15 `XLM_API` exports; the archive in the `xlm_` namespace |
| `tools/formal.py --review` | all six source maps re-pinned; the diffs are the rename only |
| `formal.py` budget, pool, safetensors, settle, json | pass (TLC, Lean, CBMC and their mutants; one at a time, memory-capped) |

Not run here: the tokenizer formal groups, Linux, Windows and CUDA builds; CI
runs them on the branch. The lab hosts' artefacts (spark-7468, core, edge)
were migrated with the tool and gave the pinned hashes above.
