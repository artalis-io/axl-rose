# E2 receipt: streaming tokenizer and floating-point environment (2026-12-07)

**Result: passed.**
- **Tokenizer:** it now streams. Its memory no longer grows with the text, and
  `axl_embed` and `axl_rerank` stop reading once their token budget is full.
- **Exactness:** the M0 exact-tokenizer gate is unchanged, token for token
  and offset for offset. Embed and rerank outputs are byte-identical to the
  previous commit.
- **Floating-point environment:** library work now runs in the default
  floating-point environment whatever the caller's. Before, this was a
  documented requirement on the caller.

These are the follow-ups of the [C audit](../audits/2026-12-07-c-audit.md)
(finding 1 and the floating-point contract gap). Base commit: `af73ca9`.

## What changed

**Tokenizer** (`src/model/tokenizer.c`). One pass over the text:
- charsmap pieces
- Strip(right): a lookahead, not a held buffer
- Replace + Metaspace
- words
- Unigram Viterbi

Each word is segmented alone, as the Metaspace split implies. Inside a long
word:
- **Settling:** the prefix of the best path is emitted once every path that
  can still become the best one passes through a common node. A run of
  unknowns longer than the longest piece (48 bytes) must fuse into `<unk>`, so
  only its outer offsets are kept.
- **Checkpoints:** in a periodic word (`aaaa…`), the first token depends on
  the word's length, so nothing settles. A word that has not settled within
  64 KiB therefore switches to a forward pass that keeps a window of the
  lattice and a checkpoint every 64 KiB. The best path is then traced back
  segment by segment, regenerating each segment's bytes from the text, at
  the cost of one extra pass.

**Early stop.** Callers no longer pay for text past their budget:
- `axl_embed` and the passage policy of `axl_rerank` stop one token past
  their budget. The passage policy used to tokenize whole passages.
- `axl_tokenize` and longest-first pairs still read to the end, because they
  need exact counts. Their memory is bounded all the same.

**Floating-point environment:**
- `axl_embed`, `axl_rerank` and `axl_tokenize` save the caller's environment,
  run in `FE_DFL_ENV`, and restore it.
- Pool workers start in the default environment.
- Each task handed to a caller executor sets the default environment and
  restores the thread's own afterwards.
- The contract in `include/axl.h` now promises this.

## Exactness

| Check | Result |
| --- | --- |
| M0 gate, both models, 20 reference files (`tools/tokenizer_gate.sh` procedure, results written outside the reference directory) | 1,512,206 / 1,512,206 exact; truncation 26,916 / 26,916. Every metric in `results.jsonl` is equal to the M0 run (timings excepted), and every `.offset-diffs` file is byte-identical. |
| Differential against the previous tokenizer (`af73ca9`, linked side by side) | 0 mismatches in 24,300 comparisons. Inputs: mixed pools, long CJK words, unknown runs, periodic text and white space. Each runs with limits 0–8,192, with and without specials, through both counting modes and pairs. The same comparison with tiny limits, where nearly every long word is checkpointed: 0 mismatches in 84,598 comparisons. Four configurations: settle 8–64 bytes, word limit 64–512, segment 100–256. |
| `test/test_tokenizer_stream.c` (new, in `make check`) | Three builds of `tokenizer.c` must agree: the default; a reference with settling and checkpoints disabled (one Viterbi pass per whole word); and a build with tiny limits. 15,000 comparisons per run. |
| Mutation check of the new test | Three planted bugs, all caught: dropped base run (1,443 / 15,000 failures), carry across segments (1,173), unknown-run step-back (3,289). The scratch harness also caught a wrong run origin, a missing standalone run token, a disabled candidate window and an off-by-one relax limit. |
| libFuzzer, reference against tiny-limit build, ASan + UBSan (Homebrew clang 22) | 39,045 executions, inputs repeated up to 64× to form long words: no mismatch, no sanitizer report. |
| `axl-embed`, 66 texts | Byte-identical (dense and sparse) to the pre-audit baseline. |
| `axl-rerank`, 40 pairs | Longest-first at 1,024 tokens: byte-identical to the baseline. Passage policy at 256/32, 64/8 and 512: byte-identical to `af73ca9`, with 40, 40 and 5 pairs truncated. |

## Memory and time on hostile text

16 MiB of each pattern, reranker tokenizer, M1 Max. Each pattern was
tokenized twice with `max_tokens` 8,192: once counting every token, as
`axl_tokenize` does, and once stopping early, as `axl_embed` does. Peak is
transient allocator memory.

| Text (16 MiB) | Tokens | Peak | Time, count all | Time, early stop |
| --- | ---: | ---: | ---: | ---: |
| U+FDFA (×18 under NFKC) | 22,369,622 | 0.19 MiB | 9.38 s | 0.02 s |
| `a` × N (periodic: checkpoints) | 3,355,447 | 4.67 MiB | 2.18 s | 2.19 s |
| CJK, no spaces | 3,372,391 | 0.34 MiB | 0.83 s | 0.02 s |
| Hieroglyphs (not in the vocabulary) | 4 | 0.24 MiB | 0.29 s | 0.29 s |
| Letters, no spaces | 9,417,680 | 0.38 MiB | 1.61 s | 0.01 s |
| Hiragana with unknowns | 4,662,543 | 0.22 MiB | 0.80 s | 0.03 s |
| U+3000 only (Strip) | 2 | 0.01 MiB | 0.24 s | 0.24 s |
| Random words | 8,801,933 | 0.19 MiB | 1.64 s | 0.01 s |

Before this change, peak memory was proportional to the text: about 376×
the input for U+FDFA after the audit's first fix, which is roughly 6 GB at
16 MiB. A periodic word must be read to its end even when stopping early,
since its first token depends on its length. `test_tokenizer` now bounds the
peak at 8 MiB for 1 MiB of each pattern in both modes. Measured: 0.19–3.99 MiB.

## Floating-point environment

The test sets rounding upward plus flush-to-zero on the calling thread (and
denormals-are-zero on x86). The executor threads in the test adopt the same
environment.

| Check | Result |
| --- | --- |
| `test_api`: serial, pool (created on the perturbed thread) and caller sessions | Embeddings bit-identical to the default environment. The caller's and executor threads' environments are restored. |
| `test_rerank`: serial, pool and caller sessions | Scores bit-identical, environment restored. The caller executor on the rerank path is now tested. |
| Mutants | Entry guard disabled: `test_api` fails. Caller-task guard disabled: `test_api` and `test_rerank` fail. Pool-worker reset removed: `test_api` fails on Linux, where new threads inherit the creator's environment. Not caught on macOS, whose new threads start in the default environment. |

## Tests executed

M1 Max, Apple clang 17:
- Full model-backed `make check`
- `make lint`
- `test_api`, `test_rerank`, `test_tokenizer`, `test_tokenizer_stream` and
  `fuzz_tokenizer` under ASan and UBSan with Homebrew clang 22. Apple's
  toolchain does not run ASan here; Homebrew's does.

spark-7468 (GB10, aarch64 Linux, GCC 13.3), run on 2026-12-08 against
`5746815`:
- `test_tokenizer`, `test_tokenizer_stream`, `test_api` and `test_rerank`
  pass. The text-limit peaks match the Mac (periodic `a`: 3.99 MiB).
- `abi-check`, `install-check` and `harden-check` pass.
- ThreadSanitizer on `test_api` and `test_rerank` (with `setarch -R`) is
  clean. Its first run reported races in the test executor itself: its
  threads wrote a shared flag. Those were fixed in `test/test_exec.h`, and the
  Makefile now rebuilds tests when a test header changes.
- The pool-worker mutant described above.

**Not executed:**
- `test_encoder` on the Spark: its fixture set lacks `hu_512`, as before.
- **x86-64:** MXCSR handling. `core` is busy, and CI runs no model-backed
  tests.
