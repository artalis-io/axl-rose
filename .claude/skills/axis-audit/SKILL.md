---
name: axis-audit
description: Audit Xlm Rose's architectural axes (artefacts, tokenization, numerical tiers, execution strategy, library/application boundary) for orthogonality, honest contracts and tested combinations; produce a findings report and only narrowly scoped fixes.
user-invocable: true
---

# Xlm Rose architecture axis audit

Adapted from Keel's `.claude/skills/axis-audit/SKILL.md` (artalis-io/keel `10fad338`, MIT, see
`LICENSE.keel`), following Inkleberry Finn's adaptation of the same method to its own axes
(`docs/audits/2026-12-01-axis-audit.md` there). Keel's networking checklist (event model, socket
platform, protocols) is replaced by Xlm Rose's axes; the method is unchanged: map first, trace
real paths, prove separations mechanically where possible, distinguish necessary integration from
coupling that leaks upward, and do not begin with a refactor.

**Target:** `$ARGUMENTS` (default: the whole repository). Report:
`docs/audits/YYYY-MM-DD-axis-audit.md`.

## Axes and their intended separation

| Axis | Owner | Must not |
| --- | --- | --- |
| Artefacts | `tools/convert.py` (offline) → `src/model/model.c` (manifest, hashes, tensor table) | Runtime parsing pickles; two diverging definitions of the tensor layout |
| Tokenization | `src/model/tokenizer.c`, `grapheme.c` | Leak into the engine; depend on threads or numerics |
| Numerics | `src/engine/kernels*.{h,c}` tiers under the encoder graph (`encoder.c`) | Graph code depending on a tier; a tier knowing model semantics; the canonical tier using non-canonical code |
| Execution | serial, internal pool, caller `parallel_for` (`session.c`, `encoder.h` `xlm_exec`) | Results depending on mode, thread count or batch packing; platform code blocking other modes |
| Library/application boundary | `include/xlm.h` vs Hull | Storage, quantisation policy, candidate selection, fusion, provenance, stdio, environment variables, process exit |

## Procedure

1. **Map** the axes against current code (the table drifts).
2. **Trace** with real function names: `xlm_embed` (text → tokenizer → packing →
   `xlm_encoder_forward_batch` → tiles/attention/GELU via the executor → heads → result) and
   `xlm_rerank` (query once → pair ids per policy → packing → forward → rerank head); tier
   selection; executor dispatch.
3. **Prove separations mechanically:** grep the library for stdio/`getenv`/`exit`/mutable statics;
   the engine for tokenizer/JSON includes; platform conditionals for scope.
4. **Check invariance claims are tested, not assumed:** tiers × threads × modes × packing ×
   architecture × compiler. Mark each combination implemented / built / tested / qualified.
5. Findings with severity, files/symbols, the principle, a concrete failure scenario and the
   smallest fix; a compatibility matrix; the contract as it stands; an incremental roadmap.

## Decision standard

Sound iff: each axis is replaceable without editing the others; canonical numerics have one
definition and an independent reference; results are invariant across execution strategy and
packing, and that invariance is tested; the library holds no application policy; supported
combinations are tested rather than assumed.
