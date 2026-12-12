# Tools

Development tools only. None of them is needed at runtime, and Xlm Rose never
imports Python. They run against the reference environment pinned in
`artalis-io/docintel-qualification` (`reference/requirements.lock`:
torch, transformers 5.26, tokenizers 0.23.3, FlagEmbedding).

| Tool | Purpose |
| --- | --- |
| `convert.py` | Offline checkpoint → artefact converter. Reads pickles with `weights_only=True`, writes canonical FP32 safetensors plus `xlm-manifest.json`, and verifies every tensor bit for bit |
| `gen_grapheme_tables.py` | Generates `src/model/grapheme_tables.h` from unicode-segmentation 1.13.3 `tables.rs`, with self-checks |
| `build_tokenizer_corpus.py` | Builds the tokenizer gate corpora (real text, targeted suites, seeded fuzz, pairs, literal-text cases) |
| `tokenizer_reference.py` | Generates HF `tokenizers` references for a corpus, recording version and `tokenizer.json` hash |
| `tokenizer_gate.sh` | Runs the complete tokenizer gate for both models |
| `fetch_models.py`, `models.json`, `requirements-models.txt` | Downloads the models at the revisions pinned in `models.json`, checks the sources, converts them and checks the artefacts byte for byte, then generates the golden fixtures; CI's models job runs it |
| `rename_artefacts.py` | Migrates artefacts converted before the 2026-12-12 rename (`axl-manifest.json`, format `axl-rose-artefact/1`) in place; the result is byte-identical to a fresh conversion and checked against `models.json` |
| `golden.py` | Generates M1 golden fixtures (ids, hidden states, dense, sparse) from the FP32 transformers reference; `--case` limits the cases |
| `reference_f64.py` | Independent float64 numpy XLM-R forward pass, the ground truth for long sequences |
| `golden_rerank.py` | Generates M2 reranker golden fixtures (pair ids for both truncation policies; FP32 and float64 logits) |
| `rerank_gate.py` | M2 practitioner gate: prepares first-stage candidate pairs and reference logits, then compares Xlm Rose's ranking |
| `test_cli.py` | `make check` with the models: the clients' input handling (line numbers past blank lines, the parser's messages, overlong lines refused before parsing); standard library only |
| `compare_embed.py` | Backend gate: compares two `xlm-embed` outputs (dense cosine, sparse ids and weights, token counts); standard library only |
| `compare_retrieval.py` | M1 retrieval gate: Xlm Rose vs Phase 0 reference vectors and nDCG on a qualification set |
| `format.sh`, `lint.py` | `make format` / `make lint`: clang-format 18.1.8 and source boundary checks; `lint.py --self-test` plants each violation and requires it reported |
| `check_objects.py` | `make objects-check` (Linux, CI): no writable data in the built library but the thread-local error text, and FMA instructions only in the opt-in tiers; with a self-test |
| `check_abi.py`, `check_exports.py` | `make abi-check`: public layouts and constants against the fixture; exported and namespaced symbols |
| `check_hardening.py` | `make harden-check`: ELF hardening of the shipped binaries (Linux) |
| `formal.py` | `make formal-check`: Lean and TLC over formal/, table regeneration, source-map review, pinned tool fetch |
| `msvc-env.sh` | `source tools/msvc-env.sh` in an MSYS2 shell: puts MSVC (`cl`, `link`, `lib`, INCLUDE/LIB) in front, for `make CC=cl` or `make CC=clang-cl` (adapted from Keel via Inkleberry, MIT) |
| `package_policy.py` | `make dist`: source package contents policy |
| `amalgamate.py` | `make amalgamate`: the library as one C file (`xlm.c`, `xlm.h`) for vendoring; sources from `config/sources.mk` |

Generated references, fixtures, corpora and model artefacts stay outside the
repository, with manifests recording their hashes.
