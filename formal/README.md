# Formal checks

`make formal-check` model-checks protocols with TLC and proves arithmetic with
Lean. It follows Inkleberry Finn's layout: one directory per area, with:
- the models;
- known-buggy variants (`MC_Buggy_*.cfg`) that the checker must reject;
- reachability witnesses (`MC_Witness_*.cfg`);
- `checks.json`, the expected outcome of every check;
- `source-map.json`, the reviewed SHA-256 of the C files the model stands for.

| Area | Model | What is established |
| --- | --- | --- |
| [`pool`](pool) | `Pool.tla` (TLC) | The internal thread pool (`pool_for`, `pool_work`, `pool_main`, `pool_destroy`), with one mutex, two condition variables, broadcast, spurious wakeups, generations, chunk claiming and shutdown. Clean configurations: 1–3 workers, 2–3 jobs, chunks of 1 and 2, up to 3.1 million states. They satisfy: no index runs twice; when `pool_for` returns, every index has run exactly once; no task of a job is still running after its `pool_for` returned; every job returns and shutdown terminates (liveness, under per-thread strong fairness). Five buggy variants must be rejected: no done-broadcast, early return, a racy claim, `if` instead of `while` around the wait, and no stop-broadcast. Three witnesses show that a worker still inside `pool_work` can join the next job, that spurious wakeups occur, and that the caller can finish a job alone. |
| | `Pool.lean` | The chunk arithmetic (`axl_pool_chunk`, `axl_pool_claim_end`) for 1–160 indices and 1–9 threads, exported from the C functions: chunks are never empty, claims cover `[0, n)` contiguously, there are `ceil(n / chunk)` of them, and at most 8 per thread. Proved for all naturals: chunks are at least 1, and claims are non-empty and partition the job. |
| [`budget`](budget) | `Budget.lean` | Longest-first pair truncation (`axl_pair_truncation`, as Hugging Face tokenizers): exported table over lengths 0–9 and budgets 0–11. Proved for all naturals: it never lengthens a text, changes nothing within the budget, fills the budget exactly when over it, keeps the shorter text whole while it fits in half, and leaves the two cut lengths within one token of each other. Rerank defaults (`axl_rerank_defaults`): exported table, and a proof that on any session of at least 6 tokens they pass validation. Passage policy: the room is at least one token, the pair fits, and the `truncated` flag is exact. Packed batches (`axl_pack_batch`): exported table over every count sequence of length ≤ 3, and a proof that packing always progresses. |

## How the checks tie to the C code

- **Tables.** Each `*Data.lean` table is exported from the real C functions
  by the area's `driver.c`, which is linked against the library. The runner
  regenerates the table and requires it to equal the committed copy, so C
  arithmetic cannot drift away from the proofs. Lean then proves:
  - each table holds its whole domain, in order (the coverage theorems);
  - every row equals the specification;
  - with `decide`, using no axioms at all.

  As a mutation check, the runner deletes one row of the table, and Lean
  must then fail with a proof error (a crash does not count).
- **Stack.** `decide` recurses once per table row in the kernel. The runner
  gives Lean a 64 MiB thread stack (`-s`), because the default differs by
  platform: the pool table needs 6–8 MiB on macOS and overflowed Linux CI.
- **General theorems.** These are about the Lean specifications, for all
  naturals, using only `propext`, `Quot.sound` and `Classical.choice`. The
  tables tie the specifications to the C code on their domains.
- **TLA+.** `Pool.tla` is a hand model of the pool. `source-map.json` pins the
  reviewed hash of every C file a model stands for. Any change to those files
  fails `make formal-check` until someone reviews the model against the new
  code and runs `tools/formal.py --review`.

## Not covered

- **C11 memory model.** The pool model assumes the mutex orders every access
  it protects; this is not a weak-memory or compiler proof.
- **The caller executor.** Covering `[0, n)` with disjoint ranges is the
  caller's contract. The library only wraps each task to set the
  floating-point environment, which `test_api` and `test_rerank` check.
- **Session lifecycle.** It is a documented contract (one call at a time per
  session) and is not enforced at runtime.
- **The streaming tokenizer.** Settling and checkpoints are checked by
  differential tests (`test_tokenizer_stream`, the E2 receipt), not by a
  proof.
- **Parsers.** Bounds lemmas for the safetensors and JSON parsers, and CRust
  ownership checking of the parsers, arena and allocator wrappers, are still
  on the roadmap (E4).

## Running

```sh
eval "$(python3 tools/formal.py --fetch /tmp/axl-formal-tools | sed 's/^/export /')"
export AXL_JAVA=/path/to/java          # Java 11 or later; default: java on PATH
make formal-check                      # report: build/formal-report/report.json
```

`--fetch` downloads TLC 1.7.4 and Lean 4.19.0 for Linux x86-64 or macOS
arm64 and checks their SHA-256 against `formal/tools.json`; these are the
same pins as Inkleberry Finn. Other workflows:
- After changing a C function in a table, run
  `tools/formal.py --build build --regenerate`. Review the table diff before
  committing it.
- After reviewing a model against changed C code, run
  `tools/formal.py --review`.
