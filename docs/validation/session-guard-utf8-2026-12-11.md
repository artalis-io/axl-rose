# Receipt: one call at a time enforced; the tokenizer on the proved UTF-8 check (2026-12-11)

Base commit: `d0a7694`. Source: the commit that adds this receipt.

**Result:**
- **One call at a time per session is enforced.** It was a documented
  contract. Now `axl_embed` or `axl_rerank` on a session that is running a
  call fails with `AXL_ERROR_INVALID_ARGUMENT` ("the session is running
  another call"), and the running call is unaffected. This holds whether the
  second call comes from another thread or from inside the session's own
  executor. Without the guard, the running call's result changed.
- **The tokenizer validates UTF-8 with the proved `axl_utf8_valid`.**
  `tokenizer.c` had its own copy of the sequence check (`utf8_len`). It now
  calls `axl_utf8_valid` (`src/core/bounds.c`), whose Lean tables cover
  every lead byte and the scan (`formal/json`). The check applies to user
  text and to the charsmap's normalized strings.
- **No ABI change:** no new status code and no change to the exported
  symbols. `make abi-check` passes.

## The guard

Each session has a busy flag, taken with an atomic exchange when a call
starts and released when it ends:
- **GCC and clang** (clang-cl included): `__atomic_exchange_n` with acquire
  ordering, `__atomic_store_n` with release.
- **MSVC:** `_InterlockedExchange`.

The flag is taken after the arguments are validated, so a call with bad
arguments fails as before. A refused call leaves its outputs cleared: the
embeddings NULL, the scores and truncation flags zero. The status is
`AXL_ERROR_INVALID_ARGUMENT` because the call breaks the caller's contract.
This adds no status code.

Not covered: freeing a session during a call remains the caller's contract.
The flag cannot make that safe.

## Tests

`test_api` gained a session whose executor makes two overlapping calls
during its first task:
- an `axl_embed` from a new thread;
- a nested `axl_embed` on the executor's own thread.

The test requires that:
- both are refused as busy (status and message);
- the running call's embedding is bit-identical to a serial session's;
- the next call on the session succeeds.

With the guard disabled (a planted `|| 1`), the test fails on all three
checks, including "the running call was affected": the two calls shared the
workspace.

| Run | Result |
| --- | --- |
| `make check` with the pinned artefacts and golden fixtures (macOS arm64, Apple clang) | passes; canonical digest `11f23c42ba07e424`, forward `120e5f8f4634da70`; layout sweep 1,063 / 1,101 deviations, 0 unexpected |
| `make abi-check` | 15 `AXL_API` functions, exports match |
| `make lint` (clang-format 18.1.8) | passes |
| `make formal-check FORMAL_ARGS="--area tokenizer --group main"` | 7 checks hold, 10 mutants rejected (1,044 s) |

**Formal.** `formal/tokenizer`'s CBMC program now links `bounds.c`, and
`check_load` unwinds `axl_utf8_valid` instead of `utf8_len`. The
`source-map.json` files that pin `tokenizer.c` or `session.c` were
re-pinned after review. These are the budget, pool, settle and tokenizer
areas. None of their models covers the changed lines.
