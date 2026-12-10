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

Skills: `.claude/skills/c-audit/`, `.claude/skills/axis-audit/`.
