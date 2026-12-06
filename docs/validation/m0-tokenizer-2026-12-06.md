# M0 receipt: exact XLM-R tokenizer (2026-12-06)

**Result: passed.** The C tokenizer reproduces the published `tokenizer.json`
of both models, as executed by HF `tokenizers` 0.23.3, token id for token id.
The single exception is the approved literal-text deviation, qualified
separately.

## Artefacts and references

| Item | Identity |
| --- | --- |
| bge-m3 `tokenizer.json` | SHA-256 `21106b6d7dab2952c1d496fb21d5dc9db75c28ed361a05f5020bbba27810dd08` (BAAI/bge-m3 `5617a9f6`) |
| bge-reranker-v2-m3 `tokenizer.json` | SHA-256 `69564b696052886ed0ac63fa393e928384e0f8caada38c1f4864a9bfbf379c15` (BAAI/bge-reranker-v2-m3 `953dc6f6`) |
| Reference | HF `tokenizers` 0.23.3, `encode_special_tokens=True` (= transformers `split_special_tokens=True`) |
| Pinned upstream behaviour | spm_precompiled 0.1.4 (charsmap), unicode-segmentation 1.13.3 / Unicode 17.0.0 (graphemes) |
| Code | `src/model/tokenizer.c`, `src/model/grapheme.c`, commit `f4f2e91` |

The two files differ only in the normaliser chain. bge-m3 uses
Precompiled → Replace(" {2,}" → " "). The reranker uses Precompiled →
Strip(right) → Replace(" {2,}" → "▁"). Both chains are accepted and nothing
else is.

## Gate (identical for both models)

| Corpus / suite | Exact / total |
| --- | ---: |
| Real: 28,404 docintel HU/EN legal, medical and news passages + 548,487 Belebele texts in 122 languages | 576,891 / 576,891 |
| Unicode normalisation (fullwidth, ligatures, compatibility, ™, circled, super/subscripts) | 42,135 / 42,135 |
| Hungarian (NFC and NFD; explicit U+0301, U+0308, U+030B; upper and lower case) | 22,323 / 22,323 |
| Whitespace (tabs, NBSP, U+2000–U+200B, U+3000, CR/LF/CRLF, runs, empty, whitespace-only) | 10,662 / 10,662 |
| Combining sequences (stacked, leading, after spaces and controls) | 13,163 / 13,163 |
| Scripts (Latin, Cyrillic, Greek, Arabic, Hebrew, Devanagari, Bengali, Thai, CJK, Hangul and jamo, emoji ZWJ/flags/skin tones/tags) | 14,884 / 14,884 |
| Truncation (48 texts at 8,186–8,197 content tokens; limits 2, 3, 512, 8192; counts and `truncated` flag) | 1,472 / 1,472 |
| Seeded fuzz | 60,000 / 60,000 |
| Pairs `<s> A </s></s> B </s>` with HF longest_first truncation (11,986 truncated) | 14,383 / 14,383 |

**Independent re-check**, with a different sample, my own adversarial strings
in NFC/NFD/NFKC/NFKD, random code-point soup and a separately generated
reference: 4,876 / 4,876 for both models.

## Literal-text deviation (owner decision)

The control pieces `<s>`, `<pad>`, `</s>`, `<unk>` and `<mask>` are excluded
from the Viterbi trie, so text can never produce control ids. HF keeps them
matchable even with `split_special_tokens=True`; `<s>` scores 0.0, the best
possible.

- 2,525 inputs contain a control string and are kept out of the gate.
- All 2,525 match HF with the control pieces made unmatchable.
- All 2,525 differ from plain HF split output, as intended.
- Control ids produced from text: 0.

Example: `"<s> x <mask>"`

| Tokenizer | Ids |
| --- | --- |
| HF split | `[0,6,0,1022,6,250001,2]` |
| HF default | `[0,0,1022,250001,2]` |
| Axl Rose | `[0,4426,7,2740,1022,4426,1510,92,2740,2]` |

## transformers 5.x deviates from tokenizer.json

transformers 5.26's rewritten `XLMRobertaTokenizer` does not execute
`tokenizer.json`. It builds Precompiled → WhitespaceSplit → Metaspace. On
13,046 real qualification texts, 312 (2.4%) differ, all in one way: text
ending in whitespace gets a final `▁` (id 6) under `tokenizer.json` and none
under transformers 5. Random code-point soup adds rare cases around U+0085
and U+2029.

**Decision:** Axl Rose follows `tokenizer.json`, the training-time
semantics: BGE-M3 was trained with transformers 4.33, which executes the
file. Hull strips trailing whitespace before embedding, so the two coincide.

## Offsets (secondary)

On real text 99.63% of token spans equal HF's. The rest are deliberate:
- the prepended `▁` gets an empty span;
- a collapsed whitespace run gets the whole run;
- a replaced grapheme gets the whole grapheme.

HF's spans drift after deleted control characters; ours don't.

## Robustness and performance

- **Validation:** malformed `tokenizer.json` (chains, Metaspace, template, added tokens, vocabulary, charsmap bounds, base64, UTF-8) is rejected, never crashes.
- **Allocation failure:** tested at every failure point in encode.
- **Sanitizers:** ASan, UBSan and ThreadSanitizer clean on Linux/GCC.
- **Speed (Apple M1 Max):** about 2.4M tokens/s, 2.5 ms for an 8k-token passage.
- **Load:** `axl_model_load` takes about 250 ms without the weight hash, 21.6 s with it.

## Reproduce

```sh
python tools/build_tokenizer_corpus.py ...    # corpora (seeded; manifest records hashes)
tools/tokenizer_gate.sh ARTEFACTS REFS PYTHON # references + C comparison for both models
```

References, corpora and per-suite summaries are kept outside the repository
under `axl-rose/tokenizer-refs/`, with `refs-manifest.json` and
`results.jsonl`.
