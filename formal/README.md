# Formal checks

`make formal-check` model-checks protocols with TLC, proves arithmetic and
parser bounds with Lean, and checks the parsers' C code with CBMC. It follows Inkleberry Finn's layout: one directory per area, with:
- the models;
- known-buggy variants (`MC_Buggy_*.cfg`) that the checker must reject;
- reachability witnesses (`MC_Witness_*.cfg`);
- `checks.json`, the expected outcome of every check;
- `source-map.json`, the reviewed SHA-256 of the C files the model stands for.

| Area | Model | What is established |
| --- | --- | --- |
| [`pool`](pool) | `Pool.tla` (TLC) | The internal thread pool of `src/engine/pool.c` (`xlm_pool_for`, `pool_work`, `pool_main`, `xlm_pool_destroy`), the same protocol on POSIX threads and Win32, with one mutex, two condition variables, broadcast, spurious wakeups, generations, chunk claiming and shutdown. Clean configurations: 1–3 workers, 2–3 jobs, chunks of 1 and 2, up to 3.1 million states. They satisfy: no index runs twice; when `pool_for` returns, every index has run exactly once; no task of a job is still running after its `pool_for` returned; every job returns and shutdown terminates (liveness, under per-thread strong fairness). Five buggy variants must be rejected: no done-broadcast, early return, a racy claim, `if` instead of `while` around the wait, and no stop-broadcast. Three witnesses show that a worker still inside `pool_work` can join the next job, that spurious wakeups occur, and that the caller can finish a job alone. |
| | `Pool.lean` | The chunk arithmetic (`xlm_pool_chunk`, `xlm_pool_claim_end`) for 1–160 indices and 1–9 threads, exported from the C functions: chunks are never empty, claims cover `[0, n)` contiguously, there are `ceil(n / chunk)` of them, and at most 8 per thread. Proved for all naturals: chunks are at least 1, and claims are non-empty and partition the job. |
| [`safetensors`](safetensors) | `Safetensors.lean` | The loader's bounds checks in `src/core/bounds.c`, as `xlm_safetensors_parse` calls them. Tables cover `xlm_st_header_ok`, `xlm_u64_mul_ok`, `xlm_st_range_ok` and `xlm_st_tile`: exhaustive small domains plus edge values at the uint64 and 4 MiB limits. One edge row is 2^62 + 2 elements of 4 bytes, which is 8 bytes modulo 2^64. Proved for all values, with C's uint64 wraparound modelled: an accepted header lies inside the file; an accepted product does not wrap; an accepted tensor range lies inside the data section and holds exactly its shape's bytes; so every tensor lies inside the mapped file. The parser's two loops are exported as well: the shape product `xlm_st_shape` (rank 0–4 over dimensions 0–3, and edge dimensions whose products cross 2^64) and the tiling walk `xlm_st_tiles` (up to three ranges over 0–2, and two ranges at the uint64 limit). An accepted shape's element count is the true product (`shape_elems`); an accepted shape and range hold exactly the shape's bytes inside the data section (`entry_bytes`); ranges the walk passes, ending at the data size, partition the data section in order without overlap (`tiles_partition`). Eight C mutants must fail the named table theorem: no header-in-file check, no overflow guard, no end-of-data check, a tiling check that admits overlap, an unguarded shape product, a shape product that skips the last dimension, a walk that ignores gaps, and one that stops a range early. The straight-line code that uses these results is checked by CBMC (`harness.c`), with the helpers stubbed to the theorems above. `check_entry` covers one header entry of any shape (`tensor_entry`), and `check_parse` covers `xlm_safetensors_parse` on every file of up to 16 bytes, with any header of up to three members and every allocation free to fail. CBMC checks that every pointer formed (the header after the length, `base + begin`, the tensor and range arrays, the sort and the message index) stays in its object, and that nothing wraps or leaks. On success, every tensor lies in the data section and together they cover it. On failure, the output is left empty. Three C mutants must fail their CBMC check: output written before a failure, the header length unchecked, and a data range unchecked. |
| [`json`](json) | `Json.lean` | The JSON parser's bounds (`src/core/bounds.c`, `json.c`, and `xlm_mul_overflow` in `foundation.c`). The closing-quote scan (`xlm_json_string_end`) is exported for every string of length ≤ 6 over `"`, `\` and `a`; it is proved never to pass the end of its input and to stop only at a quote. UTF-8 validation is scanned exhaustively by the driver over every input of 1–4 bytes; Lean checks the summary equals Unicode's Table 3-7 and that the result never exceeds the bytes available. UTF-8 encoding is scanned over every code point, and its lengths and round trip are checked. `parse_string_raw` is a loop over `xlm_json_string_step`. The step is exported over five input families (`stringStepRows`), and every successful step reads 1..avail bytes, writes no more than it reads (at most 4), and covers whole units of the closing-quote scan. From that, `decode_within` proves the loop never reads past the closing quote and the decoded string and its NUL fit the allocation. `parse_number` scans with `xlm_json_number_scan`, a loop over `xlm_json_number_next`. The transition function is exported for every state and byte and proved equal to RFC 8259's grammar (`numNextTable`); the loop is checked against the C scan on every input of up to 4 bytes over `-07.e+x` (`numScanTable`). `number_dots` proves an accepted number holds at most one '.', so `number_copy_fits` proves its copy fits the 420-byte buffer. `xlm_mul_overflow`: exported at the `SIZE_MAX` edges and proved exact when it reports no overflow. Twelve C mutants must fail the named theorem. Four come from part 1: the original scan that stepped past the end, accepting surrogates, ignoring the bytes available, and no overflow guard. Four target the step: reading `\uXXXX` or a surrogate pair past avail, a half-consumed escape, and writing more than was read. Four target the number grammar: digits after a leading zero, a second '.', a scan past avail, and an exponent without digits. CBMC (`harness.c`) checks json.c's control flow one function at a time, from any cursor, with every allocation free to fail. It covers every input of up to 16 bytes for arrays, objects, value dispatch, the top-level parse, literals, whitespace and `take`/`at_end`; up to 8 bytes for numbers; and up to 5 for strings. The vectors get up to 5 pushes onto an empty or full vector, so the doubling is reached, and the duplicate-key check gets up to 3 members, where it must report a duplicate exactly when two keys are equal. Every pointer formed stays within its object or one past it, every access is in bounds, nothing wraps or leaks, and the cursor only moves forward within the input. The bounds.c helpers are stubs that do anything the Lean theorems above allow. A function's callees, each checked on its own, are replaced by stubs that do anything their contract allows. `parse_array` and `parse_object` touch the cursor only through `take` and `at_end`, which a source rule enforces. Nine C mutants must fail their CBMC check, and one must be refused by the source rule. The four new in this round are a vector that does not grow, an array that leaks its scratch on error, an object that skips the duplicate check for two members, and a duplicate check that misses the last pair. |
| [`settle`](settle) | `Settle.lean` | The settling rule of the streaming tokenizer on an abstract Viterbi lattice. Premises: no edge is longer than span, and positions up to the front are final. If c lies on the backtrace of every reached position in (front − span, front], then the final best path ends with c's backtrace, so emitting it early is exact. A counterexample shows a window one position narrower is unsound. The marking walk that settle uses to find c (`a0`) is modelled as `walk` and proved to return a node on every backtrace in the window (`walk_sound`). `settle_walk_sound` composes the two. Unknown runs (`XlmFuse`): trace's last-first loop with a carried run gives Unigram's fused tokens (`trace_fuse`); emitting up to a node after a piece emits the first tokens of the whole path (`fuse_cut`); a dropped run longer than max_piece, kept as origins only, merges into what follows as the whole path would (`run_emit_built`); checkpoint segments traced with the carry passed back give the whole path's tokens (`trace_segments`). Checkpoint mode (`XlmReplay`, `XlmRestart`): a segment replayed from its saved window holds the whole-word lattice on everything trace reads (`checkpoint_replay`), and the first segment, replayed from base alone, keeps every backtrace through base (`restart_same`). Twelve Lean mutants must fail their theorem: a narrower window, edges longer than span, and the front not final (`settle_sound`); a walk that stops at two marks, and one that drops the parent mark (`walk_sound`); a flush that drops the carried run, the wrong end for a merged run, a cut after an unknown, a short checkpoint window, a replay short of limit, a lower saved score and non-monotone addition. The C code is tied to the theorems by a checked build (below) and by review against `source-map.json`, not by extraction. |
| [`budget`](budget) | `Budget.lean` | Longest-first pair truncation (`xlm_pair_truncation`, as Hugging Face tokenizers): exported table over lengths 0–9 and budgets 0–11. Proved for all naturals: it never lengthens a text, changes nothing within the budget, fills the budget exactly when over it, keeps the shorter text whole while it fits in half, and leaves the two cut lengths within one token of each other. Rerank defaults (`xlm_rerank_defaults`): exported table, and a proof that on any session of at least 6 tokens they pass validation. Passage policy: the room is at least one token, the pair fits, and the `truncated` flag is exact. Packed batches (`xlm_pack_batch`): exported table over every count sequence of length ≤ 3, and a proof that packing always progresses. |
| [`tokenizer`](tokenizer) | `harness.c` (CBMC) | The `tokenizer.json` loader in `src/model/tokenizer.c`, function by function, each with its callees stubbed to their checked contracts. `b64_decode`, on every string of up to 16 bytes, accepts exactly the canonical padded encodings and decodes them to the bytes they encode; every non-empty byte string's encoding is accepted. `charsmap_validate`, on every double array of 4 units and string block of up to 3 bytes over a 4-label alphabet (`XLM_CHARSMAP_LABELS`): once it accepts, every lookup as spm_precompiled walks it stays inside both arrays and starts on a character boundary, every replacement is within the length cap (`XLM_CHARSMAP_MAX_REPLACEMENT`, 64 bytes; narrowed to 1 in the harness so the 3-byte strings reach both sides), and `charsmap_transform` gives the same answer. `charsmap_load`, on decoded blocks of up to 16 bytes: the array is the block's little-endian words, the strings the rest, and a failure leaves the tokenizer unset. `trie_build` and `trie_find`, on every set of two pieces of up to two bytes: each piece is found with its last duplicate's id, nothing else is found, and children are sorted by label. `vocab_load` on vocabularies of up to five entries of any shape, the pieces' total within its cap (`MAX_VOCAB_BYTES`, 8 MiB; narrowed to 18 in a second check, `check_vocab_bytes`); `keys_exactly` against its specification; `xlm_tokenizer_build` with every helper stubbed (no tokenizer on failure, a complete one on success, the key array freed on every path). The layout checks (`check_added_tokens`, `check_normalizer`, `check_metaspace`, `check_post_processor` and their helpers) accept exactly the expected `tokenizer.json` sections, against an independent pattern, on every perturbation of the expected tree: any node of any kind, any string or number, arrays one item longer or shorter, any subset of the members plus another (see below). Twenty CBMC mutants must be rejected, two of them the size caps (2026-12-12). No Lean model. |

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
- **C mutants.** Where an area lists `c_mutants`, the runner applies each
  one-line edit to a copy of the library sources and rebuilds the driver from
  them. It regenerates the table, and Lean must then fail with a proof error
  in the named theorem. This shows the proof depends on that C check.
  `lean_mutants` do the same with edits of the model's premises.
- **Checked build.** `test_tokenizer_stream` builds the tokenizer with
  `XLM_TOKENIZER_CHECK`. On every settle, the build counts violations of
  `Settle.lean`'s premises and of its conclusion for the position settle
  emits up to. On every replayed checkpoint segment it checks
  `checkpoint_replay`'s premises (lo ≤ f, every earlier relaxation within
  the saved window, regenerated bytes equal to the forward pass's) and the
  conclusions of `checkpoint_replay` and `restart_same` against the forward
  pass's recorded lattice. About 968,000 settles and 172,000 segments per
  run; the test requires zero violations. Two C mutants were run once (see the E4 receipt):
  - a window one position narrower: 15,387 violations, though every
    differential comparison still passed;
  - span = 4: 14.3 million violations, and 3,181 differential failures.
- **General theorems.** These are about the Lean specifications, for all
  naturals, using only `propext`, `Quot.sound` and `Classical.choice`. The
  tables tie the specifications to the C code on their domains.
- **CBMC.** Bounded model checking of the C code itself, per function, on
  inputs of a fixed size (`formal/json`: 3–16 bytes by function;
  `formal/safetensors`: files of up to 16 bytes; `formal/tokenizer`: the
  sizes in its row). It complements the Lean
  proofs, which hold for every length but cover the exported pieces only.
  CBMC 6.11.0 is pinned in `formal/tools.json`.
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
- **Session lifecycle.** One call at a time per session is enforced at run
  time (an atomic busy flag; `test_api` checks that overlapping calls from
  another thread and from inside the executor are refused), but not proved.
  Freeing a session during a call remains the caller's contract.
- **The streaming tokenizer's C loops.** The marking walk, trace's loop,
  settle's run handling and the forward pass are hand models (`walk`,
  `traceStep`, `emitRun`, `runAdd`, `Viterbi`, `Frame`/`Local`), pinned by
  `source-map.json`. The checked build tests the premises and conclusions of
  settling and checkpoint replay at run time, except `Local`, which rests on
  review of `relax`. The differential tests
  (`test_tokenizer_stream`, the E2 receipt) cover the C code end to end;
  token IDs against Hugging Face are the M0 gate.
  User-supplied special-token strings stay literal text (architecture
  decision of 2026-12-06), which `test_tokenizer` checks; settling does not
  change this.
- **Parser control flow.** The lemmas cover the bounds checks and the
  arithmetic of the buffers. The JSON string decoder's loop is proved over
  the exported step (`decode_within`). JSON's control flow is checked by
  CBMC function by function on bounded inputs, not for every length: 16 bytes
  for the containers, values, literals and whitespace; 8 for numbers; 5 for
  strings and vector pushes; 3 members for the duplicate-key check. That the
  per-function results compose rests on the contracts stated in
  `harness.c`. The containers are checked with their callees replaced by
  those contracts, so a bug that shows only when a real callee runs inside
  a container is outside the check. The safetensors parser's loops are
  exported and proved. Its straight-line code is checked by CBMC on files of
  up to 16 bytes and headers of up to three members. Both harnesses model
  `qsort` (as an insertion sort), and the JSON harness also models `strtod`
  and `localeconv`. The safetensors check runs with
  `--no-array-field-sensitivity`: without it, CBMC 6.11 reports a NULL
  member pointer that its own trace shows is set.
  The tokenizer checks user text and the charsmap's strings with the
  proved `xlm_utf8_valid`, sequence by sequence (since 2026-12-11; before,
  it had its own copy of the function).
- **The tokenizer.json loader.** CBMC checks it on small inputs only. The
  charsmap validation is checked over an alphabet narrowed from 256 labels
  to 4: with 256, every reachable state needs 256 array units, too many to
  check. The vocabulary trie is checked with two pieces. `check_metaspace` is
  checked by CBMC against an independent pattern on every perturbation of
  the tokenizer.json sections they read. The leaves come from one table of
  the literals and constants those functions use, plus one other value:
  - small leaf checks show that the JSON helpers they call
    (`xlm_json_is_string`, `xlm_json_u64` with `==`, `xlm_json_get`,
    `keys_exactly`) depend on a string, number or name only through
    equality with a literal or constant, so any other value behaves like
    the extra one;
  - `formal.py` checks that the table holds every string literal in those
    functions, so a comparison with a new literal fails the check;
  - the helpers are then stubbed to their specifications, and each layout
    function's own helpers (`added_token`, `is_replace`, `template_item`,
    `template_special`) are checked on their own, one check per argument,
    and stubbed in their callers.

  Each check takes under four minutes and 6 GB on an M1 Max. Until
  2026-12-11 only `check_metaspace` was verified (19 min, `--slow`); the
  others were covered by `test_tokenizer`'s layout sweep, which applies
  every single deviation to the pinned `tokenizer.json` files and still
  runs. Combinations of deviations are now covered, and the result does not
  depend on the fixtures.
  Where the loader indexes a JSON
  array, it reads `u.array.items` into a local first: written as one
  expression, CBMC 6.11 loses the pointer and reports a NULL dereference.
- **Ownership.** [CRust](crust/README.md) verified only `std_release`, the
  default release callback. It refused the allocator wrappers, the arena,
  the JSON vectors, the safetensors parser and the model lifecycle as
  outside its profile, so their ownership is covered by tests only:
  allocation-failure injection over every entry point and sanitizers. CRust
  is deferred as a research project (2026-12-12).
- **The manifest and the rest of `model.c`.** No model; `test_tokenizer`
  tampers with every manifest field (since 2026-12-12).
- **Grapheme segmentation** (`grapheme.c`): no model; tested against every
  case of Unicode's `GraphemeBreakTest.txt`.
- **Numerics.** By design, the canonical kernels are held by golden
  fixtures and digests (synthetic and real-model), not by proofs.

## Running

```sh
eval "$(python3 tools/formal.py --fetch /tmp/xlm-formal-tools | sed 's/^/export /')"
export XLM_JAVA=/path/to/java          # Java 11 or later; default: java on PATH
make formal-check                      # report: build/formal-report/report.json
```

The JSON driver scans every 1–4-byte input and takes about 20 s; each of its
C mutants repeats the scan. On macOS arm64 the JSON CBMC checks take about
5 min and peak near 4.5 GB (`check_duplicate`), the safetensors checks
about 1 min and the tokenizer checks about 26 min, peaking near 5.6 GB
(`check_shape_normalizer`: 3.6 min; `check_trie`: 3.8 min). Each CBMC
mutant reruns its check, so the tokenizer area takes about 49 min in all.
`make formal-check FORMAL_ARGS="--area tokenizer"` (or
`"--skip tokenizer"`; both repeat) runs a subset, and the log gives each
area's time. CBMC checks marked `slow` in `checks.json` run only with
`FORMAL_ARGS="--slow"`, and in CI on demand with `gh workflow run
formal-slow.yml`; none is marked at present. `FORMAL_ARGS="--group NAME"`
runs only the CBMC checks of one group (`"group"` in `checks.json`; `main`
by default) and their mutants. CI runs `json`, `safetensors` and
`tokenizer` as jobs of their own, the tokenizer as two (`--group main` and
`--group layout`), and every other area in a last job, in parallel.

On Linux x86-64, `--fetch` also downloads CBMC; elsewhere install CBMC
6.11.0 (for example `brew install cbmc`) and set `XLM_CBMC`.

`--fetch` downloads TLC 1.7.4 and Lean 4.19.0 for Linux x86-64 or macOS
arm64 and checks their SHA-256 against `formal/tools.json`; these are the
same pins as Inkleberry Finn. Other workflows:
- After changing a C function in a table, run
  `tools/formal.py --build build --regenerate`. Review the table diff before
  committing it.
- After reviewing a model against changed C code, run
  `tools/formal.py --review`.
