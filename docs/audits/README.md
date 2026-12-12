# Audits

Dated audit reports. Each records the revision, the method, confirmed
findings with their fixes and regressions, rejected candidates and the checks
that were not executed. Reports are not rewritten; a later audit gets a new
file.

| Report | Method | Result |
| --- | --- | --- |
| [2026-12-07 C audit](2026-12-07-c-audit.md) | `/c-audit --fix`: mechanical tools plus three independent reviews (untrusted input; ownership and concurrency; numerics and CUDA) | 1 high, 2 medium, 4 low; all fixed with regressions; 4 contract gaps documented |
| [2026-12-07 axis audit](2026-12-07-axis-audit.md) | `/axis-audit`: axis map, traces, mechanical separation proofs, invariance matrix | Sound after 5 fixes: one tensor layout, one geometry, Windows no longer blocked by the pool, full-forward tier identity in `make check`, version from `VERSION` |
| [2026-12-10 C audit](2026-12-10-c-audit.md) | `/c-audit --fix` over the changes since 2026-12-07: mechanical tools plus two independent reviews (untrusted input; API, ownership, concurrency and numerics) | 3 low (one documentation), all fixed with regressions; one hardening candidate (FEAT_AFP bits), qualified on FEAT_AFP hardware and applied separately |
| [2026-12-12 C audit](2026-12-12-c-audit.md) | `/c-audit` over the whole library (no `--fix`): mechanical tools, two independent reviews (untrusted input; API, concurrency, numerics), formal coverage map | 6 low, 2 documentation, all fixed the same day with regressions. The worst: a rerank call refused as busy zeroed a running call's scores when it shared their arrays |
| [2026-12-12 axis audit](2026-12-12-axis-audit.md) | `/axis-audit`: axis map, traces, mechanical separation proofs, invariance matrix | Sound; 1 medium (the single-file build contracted under clang's `-ffp-contract=fast`; now refused at run time), 6 low, all fixed; both 2026-12-07 items closed; real-model digests pinned |

Skills: `.claude/skills/c-audit/`, `.claude/skills/axis-audit/`.
