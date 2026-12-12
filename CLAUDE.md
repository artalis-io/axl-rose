# Xlm Rose — Claude Code

Read and follow [AGENTS.md](AGENTS.md). It is the shared engineering contract
for architecture, naming, ownership, numerics and testing.

Start by checking the working tree and current branch. Preserve existing work.
Inspect the actual headers and build rules before editing. Keep changes focused
and report the behaviour, validation and remaining limits.

## Where the project stands (2026-12-12)

- Milestones M0–M4 and engineering items E1–E7 are done; M5 (Hull
  integration) happens in Hull. CRust verification is deferred as research.
- The project was renamed from Axl Rose on 2026-12-12: prefix `xlm_`/`XLM_`,
  header `xlm.h`, `libxlm`, `xlm-embed`/`xlm-rerank`, artefact format
  `xlm-rose-artefact/1` with `xlm-manifest.json`. Dated receipts and audits keep
  the old name and are never rewritten. Old artefacts migrate in place with
  `tools/rename_artefacts.py`.
- The 2026-12-12 C and axis audits are fixed in full (`docs/audits/`).
- Pinned digests that every host must reproduce. A change to any of them is
  a numerical change and needs a receipt:
  - kernels `11f23c42ba07e424`, forward `120e5f8f4634da70` (model-free);
  - model `9c132606bb7a664d` (`test_api`), rerank `971254920766a9d4`
    (`test_rerank`).
- CUDA is qualified on the GB10, RTX PRO 6000 and RTX 3090 Ti
  ([evidence matrix](docs/evidence.md)). CI only builds it, so CUDA changes
  need `make CUDA=1 check-cuda` on a lab GPU.

## Rules

- Public namespace `xlm_` / `XLM_`; project Xlm Rose / `xlm-rose`.
- Canonical CPU tiers are bit-identical to `src/engine/kernels.h`; CUDA and the
  FMA tiers are tolerance-qualified. Never blur the two.
- Use the injected allocator, checked arithmetic and recoverable errors.
- Run the relevant checks in AGENTS.md. Distinguish host passes from
  model-backed and GPU qualification; never claim numerical equivalence from
  a successful build.
- A change to a file in a `formal/*/source-map.json` needs the model reviewed,
  then `tools/formal.py --review`. Run formal jobs one at a time on the Mac,
  memory-capped; CBMC and the tokenizer group are heavy.
- Do not disturb other workloads on shared lab machines. Pause vLLM on a Spark
  or core only with the user's go-ahead, keep the window short (build and run
  CPU tests before pausing), and restore and resume it afterwards.
- Pushes to `main`, `feat/**` and `fix/**` start CI; other branches need
  `gh workflow run ci.yml --ref BRANCH`. Merge only with the user's approval.
- No model weights, artefacts, fixtures, credentials or build outputs in Git.
- Commits and pull requests carry no AI co-author trailers or "Generated with"
  lines.
