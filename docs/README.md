# Documentation

| Document | Role |
| --- | --- |
| [Architecture](design/architecture.md) | Scope, boundary with Hull, artefacts, tokenizer, encoder, numerics, API, milestones, decisions |
| [Project structure](project-structure.md) | Repository map and ownership boundaries |
| [M0 tokenizer receipt](validation/m0-tokenizer-2026-12-06.md) | Exact-tokenizer gate results and the literal-text deviation |
| [M1 encoder receipt](validation/m1-encoder-2026-12-07.md) | Golden, float64, retrieval and sanitizer results for the scalar encoder |
| [M2 reranker receipt](validation/m2-reranker-2026-12-07.md) | Reranker golden and practitioner-gate results, truncation policy |
| [Tools](../tools/README.md) | Development tools: converter, reference generators, qualification harnesses |

Current contracts live in `docs/` and proposals in `docs/design/`. Dated
results live in `docs/validation/`; a receipt records what was measured,
against which artefacts, and how to reproduce it. Receipts are not rewritten
when later work changes a result: add a new receipt instead.
