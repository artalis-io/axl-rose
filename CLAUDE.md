# Axl Rose — Claude Code

Read and follow [AGENTS.md](AGENTS.md). It is the shared engineering contract
for architecture, naming, ownership, numerics and testing.

Start by checking the working tree and current branch. Preserve existing work.
Inspect the actual headers and build rules before editing. Keep changes focused
and report the behaviour, validation and remaining limits.

- Public namespace `axl_` / `AXL_`; project Axl Rose / `axl-rose`.
- Canonical CPU tiers are bit-identical to `src/engine/kernels.h`; CUDA is
  tolerance-qualified. Never blur the two.
- Use the injected allocator, checked arithmetic and recoverable errors.
- Run the relevant checks in AGENTS.md. Distinguish host passes from
  model-backed and GPU qualification; never claim numerical equivalence from
  a successful build.
- Do not disturb other workloads on shared lab machines.
- No model weights, artefacts, fixtures, credentials or build outputs in Git.
- Commits and pull requests carry no AI co-author trailers or "Generated with"
  lines.
