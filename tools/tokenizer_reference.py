#!/usr/bin/env python3
"""Hugging Face reference tokenizations for the Xlm Rose tokenizer gate
(development tool only).

  tokenizer_reference.py --artefact DIR --corpus FILE.jsonl --out REFS.jsonl

DIR is an Xlm Rose artefact directory; its tokenizer.json is loaded with
tokenizers.Tokenizer.from_file after its SHA-256 is checked against
DIR/xlm-manifest.json, so the reference uses the identical file.

Xlm Rose treats input text literally (design.md section 4), so the
reference is HF with encode_special_tokens = True (transformers'
split_special_tokens=True). HF still keeps the control pieces <s> <pad> </s>
<unk> <mask> in its Unigram trie, so inputs whose raw or normalized text
contains one of those strings are not part of the equivalence gate. They are
written with "literal": true and three tokenizations:

  ids              HF with the control pieces made unmatchable in the
                   Unigram vocabulary (their strings get a trailing U+2581,
                   which can never occur inside a Metaspace word). This is
                   the literal-text behaviour Xlm Rose must reproduce.
  ids_hf_split     HF, split_special_tokens=True (the gate reference)
  ids_hf_default   HF default: control strings in the text become controls

For every other input "ids" is HF split_special_tokens=True; the tool also
checks that the literal variant agrees on all of them (so the exclusion is
the only source of differences) and records the count in the summary.

Each output line: {"id", "text", "ids", "offsets" (byte spans in the UTF-8
text, from HF's char offsets), and for truncation cases "max_tokens",
"untruncated"; for pairs "pair"}.
"""

import argparse
import hashlib
import itertools
import json
import sys
from pathlib import Path

import tokenizers
from tokenizers import Tokenizer

CONTROL = ("<s>", "<pad>", "</s>", "<unk>", "<mask>")
CONTROL_IDS = (0, 1, 2, 3, 250001)


def sha256_bytes(b):
    return hashlib.sha256(b).hexdigest()


def load(artefact):
    raw = (artefact / "tokenizer.json").read_bytes()
    manifest = json.loads((artefact / "xlm-manifest.json").read_text())
    digest = sha256_bytes(raw)
    if manifest["files"]["tokenizer.json"] != digest:
        sys.exit(f"tokenizer.json SHA-256 {digest} does not match the manifest")
    split = Tokenizer.from_str(raw.decode("utf-8"))
    split.encode_special_tokens = True
    default = Tokenizer.from_str(raw.decode("utf-8"))
    j = json.loads(raw)
    for i in CONTROL_IDS:
        piece, score = j["model"]["vocab"][i]
        assert piece in CONTROL
        j["model"]["vocab"][i] = [piece + "▁", score]
    literal = Tokenizer.from_str(json.dumps(j))
    literal.encode_special_tokens = True
    return split, default, literal, digest, manifest["model"]


def byte_offsets(text, offsets):
    cum = [0] + list(itertools.accumulate(len(c.encode("utf-8")) for c in text))
    return [[cum[a], cum[b]] for a, b in offsets]


def pair_byte_offsets(a, b, enc):
    cums = [[0] + list(itertools.accumulate(len(c.encode("utf-8")) for c in t)) for t in (a, b)]
    return [[cums[seq == 1][s], cums[seq == 1][e]] for (s, e), seq in zip(enc.offsets, enc.sequence_ids)]


def encode(tok, recs, max_tokens):
    if max_tokens:
        tok.enable_truncation(max_length=max_tokens, strategy="longest_first", direction="right")
    else:
        tok.no_truncation()
    if "pair" in recs[0]:
        return tok.encode_batch([(r["text"], r["pair"]) for r in recs])
    return tok.encode_batch([r["text"] for r in recs])


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--artefact", required=True, type=Path)
    ap.add_argument("--corpus", required=True, type=Path)
    ap.add_argument("--out", required=True, type=Path)
    a = ap.parse_args()
    split, default, literal, digest, model = load(a.artefact)
    recs = [json.loads(l) for l in open(a.corpus, encoding="utf-8")]
    norm = split.normalizer.normalize_str
    summary = {"model": model, "tokenizers": tokenizers.__version__, "tokenizer_sha256": digest,
               "corpus": a.corpus.name, "corpus_sha256": sha256_bytes(a.corpus.read_bytes()),
               "records": len(recs), "gate": 0, "literal": 0, "literal_differs_from_hf_split": 0,
               "gate_literal_variant_disagreements": 0}
    groups = {}
    for i, r in enumerate(recs):
        groups.setdefault((r.get("max_tokens", 0), "pair" in r), []).append(i)
    results = [None] * len(recs)
    for (m, is_pair), idx in sorted(groups.items()):
        for k in range(0, len(idx), 4096):
            chunk = [recs[i] for i in idx[k:k + 4096]]
            e_split = encode(split, chunk, m)
            e_lit = encode(literal, chunk, m)
            e_def = encode(default, chunk, m)
            full = encode(split, chunk, 0) if m else e_split
            full_lit = encode(literal, chunk, 0) if m else e_lit
            for r, es, el, ed, ef, efl, i in zip(chunk, e_split, e_lit, e_def, full, full_lit, idx[k:k + 4096]):
                texts = [r["text"]] + ([r["pair"]] if is_pair else [])
                is_lit = any(c in t or c in norm(t) for t in texts for c in CONTROL)
                out = {"id": r["id"], "text": r["text"]}
                if is_pair:
                    out["pair"] = r["pair"]
                    out["offsets"] = pair_byte_offsets(r["text"], r["pair"], el)
                else:
                    out["offsets"] = byte_offsets(r["text"], el.offsets)
                if m:
                    out["max_tokens"] = m
                    out["untruncated"] = len(efl.ids)
                if is_lit:
                    out["literal"] = True
                    out["ids"] = el.ids
                    out["ids_hf_split"] = es.ids
                    out["ids_hf_default"] = ed.ids
                    summary["literal"] += 1
                    summary["literal_differs_from_hf_split"] += el.ids != es.ids
                else:
                    if el.ids != es.ids or len(ef.ids) != len(efl.ids):
                        summary["gate_literal_variant_disagreements"] += 1
                        print(f"warning: literal variant differs on gate input {r['id']}", file=sys.stderr)
                    out["ids"] = es.ids
                    out["offsets"] = byte_offsets(r["text"], es.offsets) if not is_pair else out["offsets"]
                    if m:
                        out["untruncated"] = len(ef.ids)
                    summary["gate"] += 1
                results[i] = out
    split.no_truncation()
    with open(a.out, "w", encoding="utf-8") as f:
        for out in results:
            f.write(json.dumps(out, ensure_ascii=False) + "\n")
    summary["refs_sha256"] = sha256_bytes(a.out.read_bytes())
    json.dump(summary, sys.stdout)
    print()


if __name__ == "__main__":
    main()
