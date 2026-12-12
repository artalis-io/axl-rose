# Xlm Rose: design (draft 1, 2026-12-06)

Xlm Rose is a C11 inference library for the XLM-RoBERTa (XLM-R) encoder
family. It produces **dense embeddings, sparse lexical weights and reranking
scores** for two models:

- **BGE-M3**: dense 1024-dimensional embeddings plus sparse lexical weights.
- **bge-reranker-v2-m3**: cross-encoder relevance scores.

It is the third Artalis inference engine:

| Engine | Workload |
|---|---|
| Inkleberry Finn | Reasoning and generation |
| Jev Bush | Probabilistic decisions |
| Xlm Rose | Retrieval intelligence |

The scope comes from Phase 0 qualification; the evidence is in
`artalis-io/docintel-qualification`, `docs/phase0-findings.md`.

## 1. Frozen v1 scope

| Capability | v1 |
|---|---|
| Embedding model | BGE-M3 (`BAAI/bge-m3`, MIT) |
| Dense output | 1024-d, CLS pooling, L2-normalised |
| Sparse output | Mandatory: per-token-id weights (relu of a 1024→1 linear layer, max-pooled per id) |
| Reranker | `BAAI/bge-reranker-v2-m3` (Apache-2.0): one relevance logit per (query, passage) |
| CPU | Scalar reference (canonical), AVX2/FMA, NEON |
| GPU | CUDA, for bulk ingestion and reranking |
| Multi-vector (ColBERT) output | Deferred |

Non-goals:
- a generic transformer framework, any architecture other than XLM-R, or text generation;
- storage, quantisation policy, candidate selection, fusion or provenance (Hull owns these);
- SQLite or any other storage or domain dependency;
- JSON in the core API, a server, or networking.

## 2. Boundary with Hull

```
documents ─► extraction worker ─► Hull ──(texts)──► libxlm ──(dense, sparse)──► Hull: store, quantise, index
query ─────────────────────────► Hull ──(text)───► libxlm ──(dense, sparse)──► Hull: candidates, fusion
                                 Hull ──(query, passages)──► libxlm ──(scores)──► Hull: ranking, provenance
```

The library returns FP32 dense vectors and sparse `(token_id, weight)`
lists. Binarisation and INT8 quantisation are Hull's storage policy; reference
helpers may live in a separate optional header, not in the inference API.
Token offsets come back with the sparse output so Hull can map weights to
spans for highlighting. The library has no state outside its model and
session objects.

## 3. Model artefacts

- **Only safetensors is read.** BGE-M3 is published as `pytorch_model.bin`
  plus `sparse_linear.pt`, both pickles. A development-time converter,
  `tools/convert.py` (Python, never needed at runtime), writes one
  `model.safetensors` containing the encoder and the `sparse_linear` head,
  plus `xlm-manifest.json`. The manifest records the source revision, the
  source file SHA-256s, the output SHA-256 and the tensor table. The reranker
  ships as safetensors and is used as published, verified against its manifest.
- **Strict validation, as in Jev Bush:** tensor names, shapes and dtypes are
  checked against a fixed table. Unknown layouts, dtypes or variants are
  rejected. Weights are memory-mapped read-only. v1 is FP32 (2.27 GB per
  model). BF16 and INT8 weight images are later experiments, each accepted
  only through the ΔnDCG gate (≤ 1 point).
- **Tokenizer:** loaded from the model's `tokenizer.json`, with a SHA-256
  check against the manifest. The vocabulary is identical in both models;
  verify that at load time.

## 4. Tokenizer (exactness is a release gate)

`tokenizer.json` (verified 2026-12-06) defines:

1. **Normaliser:** a SentencePiece `Precompiled` charsmap, then
   `Replace(" {2,}" → " ")`. The charsmap is a darts-clone double-array trie
   over UTF-8 prefixes plus a blob of NUL-separated replacement strings, which
   together implement NFKC-style normalisation. It must be decoded and applied
   exactly as SentencePiece does: longest match, falling back to one UTF-8
   character.
2. **Pre-tokeniser:** Metaspace (`▁`, add_prefix_space). Spaces become `▁` and
   a leading `▁` is added. (The reranker's chain is Precompiled → Strip(right) →
   Replace(" {2,}" → "▁"); BGE-M3 has no Strip and replaces runs with " ".)
3. **Model:** Unigram with 250,002 pieces and their scores, unknown-token id 3,
   no byte fallback. Viterbi segmentation over a trie of pieces, with the same
   unknown-piece score rule as the HF Unigram implementation.
4. **Post-processing:** single text is `<s> A </s>`; a pair is
   `<s> A </s></s> B </s>`. Special token ids: `<s>`=0, `<pad>`=1, `</s>`=2,
   `<unk>`=3, `<mask>`=250001.

**Decision (2026-12-06): input text is always literal.** User-supplied
special-token strings such as `<s>` stay literal text; only the engine inserts
control tokens. This deliberately differs from the HF default, which matches
added tokens inside text. The 100k-passage equivalence gate compares against
HF with `split_special_tokens=True`, which treats them literally as Xlm Rose
does. A separate test qualifies the deviation: it documents and checks what
HF's default does with such strings and what Xlm Rose does.

**Reference semantics (finding, 2026-12-06):** the reference is the published
`tokenizer.json` as executed by HF `tokenizers` 0.23.3, which is what
transformers 4.x (BGE-M3 was trained with 4.33) runs. transformers 5.x does
not load that file verbatim. Its rewritten `XLMRobertaTokenizer` builds
Precompiled → WhitespaceSplit → Metaspace and drops the Replace/Strip
normalisers. On 13,046 real qualification texts, 312 (2.4%) differ, all in
exactly one way: text ending in whitespace gets a final `▁` (id 6) under
`tokenizer.json` and none under v5. Random code-point soup adds rare cases
around U+0085/U+2029. The reranker's file strips trailing whitespace, so it
agrees with v5 on real text. **Decision:** Xlm Rose follows `tokenizer.json`
exactly. Hull strips trailing whitespace from passages and queries before
embedding (canonical text for provenance), so both behaviours coincide.

**Truncation is explicit and per role:** maximum query tokens, maximum passage
tokens and a total cap (8,192 by default). The AILA finding means passages
are never truncated implicitly in a way that drops the query. Truncation is
reported in the result.

## 5. Encoder

XLM-R large geometry, verified from both `config.json` files: 24 layers,
hidden 1024, 16 heads of 64, FFN 4096, exact (erf) GELU, post-LayerNorm with
eps 1e-5, 8,194 absolute positions, one token type, vocabulary 250,002.

- **Embeddings:** word + position + token_type(0), then LayerNorm.
  RoBERTa positions are `cumsum(mask) + padding_idx`, with padding_idx = 1,
  so real tokens start at position 2.
- **Layer:** QKV projections; scaled dot-product attention with a key-padding
  mask; output projection; residual + LayerNorm; FFN with GELU; residual +
  LayerNorm.
- **Attention memory:** at 8,192 tokens a full score matrix is 256 MB per
  head in FP32. The CPU path uses a tiled online-softmax (flash-style) kernel,
  so memory stays O(tile × n). The scalar reference does exactly the same
  tiling, so SIMD backends can match it.
- **Batching:** sequences are length-bucketed and padded within a bucket.
  Padding never changes results; that is enforced by tests in the style of
  Jev Bush's batch-invariance checks.

## 6. Heads

- **Dense:** `h[CLS]` (position 0), L2-normalised. 1024 FP32 values.
- **Sparse:** `w_t = relu(W·h_t + b)` for each token. Keep the maximum per
  token id. Exclude `<s>`, `</s>`, `<pad>` and `<unk>`, and drop weights ≤ 0.
  Output is sorted by token id, with the first source offset of each id.
- **Reranker:** XLMRobertaForSequenceClassification head on `<s>`:
  `out_proj(tanh(dense(h0)))`, giving one raw logit; `tanh` is the strict
  kernel. The caller decides whether to apply a sigmoid. Pairs are
  `<s> q </s></s> p </s>`. **Truncation policy (decision, M2):**
  - `XLM_TRUNCATE_PASSAGE` (default) caps the query at `max_query_tokens`
    (256) and gives the passage the rest of `max_tokens` (1024).
  - `XLM_TRUNCATE_LONGEST_FIRST` reproduces HF for exact comparison.

  Applications score passages and pool per document, never whole truncated
  documents (the AILA finding).

## 7. Numerics and backends

| Backend | Contract |
|---|---|
| Scalar | Canonical. Fixed reduction order, no FMA contraction (`-ffp-contract=off`). |
| NEON | **Bit-identical** to scalar: same lanes, separate multiply and add, the canonical combine (M3, qualified). |
| AVX2 | **Bit-identical** to scalar (M3, qualified on a Threadripper 9980X; byte-identical to arm64 NEON). |
| NEON-FMA, AVX2-FMA | Opt-in only: fused multiply-add, last-bit differences, tolerance-qualified like Jev Bush's fast-math. |
| CUDA | **Tolerance-qualified** (M4, GB10). cuBLAS FP32 GEMMs (no TF32) and FP32 kernels; selected with `kernels = "cuda"` or `"cuda:N"`. Results may differ in the last bits with batch composition. Heads run on the CPU. Used for bulk ingestion and reranking throughput. |

Tolerance gates, against the scalar backend and against the reference
(FlagEmbedding / transformers FP32):
- dense cosine ≥ 0.99999;
- sparse: identical non-zero id set (with near-zero weights below 1e-4
  tolerated) and absolute weight error ≤ 1e-4;
- reranker logit absolute error ≤ 1e-3;
- end-to-end ΔnDCG@10 = 0 within noise on the qualification sets.

**Execution modes (decision 2026-12-06):** (a) single-threaded reference;
(b) an internal bounded thread pool for standalone consumers; (c) a
caller-supplied executor (a parallel-for callback with a context), which is
how Hull integrates so it can schedule and account for threads. No OpenMP
requirement. A model is
immutable and shareable; a session owns its workspace, and one call runs at a
time per session, as in Jev Bush. Since 2026-12-11 this is enforced: an
overlapping `xlm_embed` or `xlm_rerank` on a busy session fails with
`XLM_ERROR_INVALID_ARGUMENT` (an atomic busy flag per session).

## 8. API sketch (prefix `xlm_`, ABI conventions from Jev Bush and Inkleberry)

```c
typedef uint32_t xlm_status;            /* XLM_OK, XLM_ERROR_INVALID_ARGUMENT, _IO, _MODEL, _REQUEST, _OUT_OF_MEMORY, _INTERNAL */
typedef struct xlm_model xlm_model;     /* immutable, thread-safe; one per checkpoint */
typedef struct xlm_session xlm_session; /* workspace + thread pool; one call at a time */

typedef struct { const char *data; size_t length; } xlm_string;   /* counted UTF-8 */

xlm_status xlm_model_load(const char *dir, const xlm_model_options *opt, xlm_model **out); /* allocator, log, struct_size, api_version */
xlm_status xlm_session_create(const xlm_model *m, const xlm_session_options *opt, xlm_session **out); /* threads, max_tokens, max_batch */

/* BGE-M3 */
typedef struct { uint32_t token_id; float weight; uint32_t first_offset; } xlm_sparse_term;
typedef struct { float *dense; size_t dense_dim; xlm_sparse_term *sparse; size_t sparse_count;
                 uint32_t tokens; uint32_t truncated; } xlm_embedding;
xlm_status xlm_embed(xlm_session *s, const xlm_string *texts, size_t n, uint32_t flags /* XLM_DENSE|XLM_SPARSE */,
                     uint32_t max_tokens, xlm_embedding **out);   /* free with xlm_embeddings_free(out, n) */

/* bge-reranker-v2-m3 */
xlm_status xlm_rerank(xlm_session *s, xlm_string query, const xlm_string *passages, size_t n,
                      const xlm_rerank_limits *lim, float *scores_out);  /* raw logits; caller-owned buffer */

/* tokenizer, exposed for testing and for Hull offset mapping */
xlm_status xlm_tokenize(const xlm_model *m, xlm_string text, xlm_tokens **out);

const char *xlm_version(void); uint32_t xlm_api_version(void); xlm_status xlm_get_abi_info(xlm_abi_info *);
const char *xlm_status_string(xlm_status); const char *xlm_last_error(void); /* thread-local */
```

Every public struct carries `struct_size`, and options carry `api_version`.
Results own their memory. On failure, every output is set to NULL or zero. A
custom allocator and log callback are accepted, as in `jb_model_load_ex`.

## 9. Repository layout

See [project structure](../project-structure.md). The source groups are
`src/core` (foundation, JSON), `src/model` (artefacts, safetensors, graphemes,
tokenizer, model API) and `src/engine` (kernels, encoder, heads, sessions).
The SIMD tiers (M3) added `src/engine/kernels_linear.c` and `kernels_vec.h`,
and CUDA (M4) added `src/cuda/`; `kernels.h` stays the canonical scalar
definition.

## 10. Milestones

| M | Deliverable | Gate |
|---|---|---|
| M0 | Converter, safetensors loader, tokenizer | Token ids identical to reference on ≥ 100k HU/EN passages (qualification corpora + fuzz); malformed-input fuzzing clean |
| M1 | Scalar encoder + dense and sparse heads | Golden tolerances on fixtures; retrieval on public-v0 identical to reference within noise |
| M2 | Reranker head, pair encoding, truncation policy | Logit tolerance; practitioner-v0 reranking gains reproduced |
| M3 | NEON, AVX2/FMA, threading, batching | Backend tolerance gates; batch and padding invariance; CPU throughput targets |
| M4 | CUDA backend | Tolerance gates; bulk ingest and rerank throughput on GB10 and RTX PRO 6000 |
| M5 | Hull integration (in Hull, not here) | End-to-end qualification on the frozen acceptance set |

## 11. Decisions (owner, 2026-12-06)

1. **Literal text:** yes (section 4). Qualified separately from the
   equivalence gate.
2. **Shared kernels:** after M3. Reuse appropriately attributed Jev Bush
   kernels where they apply, without refactoring Jev Bush. Extract common
   code once both engines are independently qualified.
3. **Threading:** single-threaded reference, internal bounded pool, and a
   caller-supplied executor (section 7).
4. **Weights:** FP32 for M0–M3. FP16 and INT8 weight storage are on the v1
   production roadmap, and retrieval and reranking quality are qualified
   separately for each precision.

**M0 additions:** exact tokenizer agreement is required, beyond the 100k
passages, on Unicode normalisation, Hungarian accents (precomposed and
combining), unusual whitespace, combining character sequences, multilingual
scripts and maximum-length truncation. The pickle converter stays strictly
offline and outside the production runtime; Xlm Rose reads only validated
safetensors artefacts.
