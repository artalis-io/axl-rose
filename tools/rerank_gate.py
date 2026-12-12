#!/usr/bin/env python3
"""M2 practitioner reranking gate (development tool only).

prepare: for a Phase 0 evaluation set, take the BGE-M3 dense + 0.3 sparse first
  stage (scope-aware, as in docintel-qualification run_rerank.py), keep the top
  DEPTH passages per answerable query, write the pairs, and score them with the
  Phase 0 reference configuration: transformers AutoModelForSequenceClassification
  (bge-reranker-v2-m3, FP32), longest_first truncation to 1024 tokens.

compare: per-pair logit agreement between Xlm Rose (xlm-rerank output) and the
  reference, and nDCG@10 / MRR@10 of first stage, reference rerank and Xlm Rose
  rerank (passage scores max-pooled per relevance unit).

Usage:
  rerank_gate.py prepare --set SETDIR --emb EMBDIR --out DIR [--depth 10]
  rerank_gate.py compare --set SETDIR --dir DIR --xlm xlm.jsonl
"""

import argparse
import json
import sys
from pathlib import Path

import numpy as np

QUAL = Path.home() / "artalis.io/src/docintel-qualification/reference"
sys.path.insert(0, str(QUAL))
from run_retrieval import apply_scope, evaluate, load_set, run_from_scores, sparse_scores  # noqa: E402


def first_stage(emb, corpus, queries):
    D, Q = np.load(emb / "corpus.npy"), np.load(emb / "queries.npy")
    load = lambda f: [{int(k): v for k, v in d.items()} for d in json.loads((emb / f).read_text())]
    S = Q @ D.T + 0.3 * sparse_scores(load("queries_sparse.json"), load("corpus_sparse.json"))
    return apply_scope(S, queries, corpus)


def prepare(a):
    import torch
    from huggingface_hub import snapshot_download
    from transformers import AutoModelForSequenceClassification, AutoTokenizer

    corpus, queries, qrels = load_set(a.set)
    S = first_stage(a.emb, corpus, queries)
    top = np.argsort(-S, axis=1, kind="stable")[:, : a.depth]
    a.out.mkdir(parents=True, exist_ok=True)
    pairs, meta = [], []
    for qi, q in enumerate(queries):
        for k, j in enumerate(top[qi]):
            if not np.isfinite(S[qi, j]):
                continue
            pid = f"{qi}:{k}"
            pairs.append({"id": pid, "query": q["text"], "passage": corpus[j]["text"]})
            meta.append({"id": pid, "qid": q["id"], "cid": corpus[j]["id"], "first_stage": float(S[qi, j])})
    with open(a.out / "pairs.jsonl", "w") as f:
        for p in pairs:
            f.write(json.dumps(p, ensure_ascii=False) + "\n")
    dev = "mps" if torch.backends.mps.is_available() else "cpu"
    path = snapshot_download("BAAI/bge-reranker-v2-m3")
    tok = AutoTokenizer.from_pretrained(path)
    model = AutoModelForSequenceClassification.from_pretrained(path).to(dev).eval()
    with torch.no_grad():
        for i in range(0, len(pairs), 8):
            b = pairs[i:i + 8]
            enc = tok([p["query"] for p in b], [p["passage"] for p in b], padding=True, truncation="longest_first",
                      max_length=1024, return_tensors="pt").to(dev)
            for m, s in zip(meta[i:i + 8], model(**enc).logits.view(-1).float().cpu().tolist()):
                m["reference"] = s
    with open(a.out / "meta.jsonl", "w") as f:
        for m in meta:
            f.write(json.dumps(m, ensure_ascii=False) + "\n")
    print(f"{a.set.name}: {len(pairs)} pairs over {len(queries)} queries (depth {a.depth}), reference on {dev}")


def compare(a):
    corpus, queries, qrels = load_set(a.set)
    meta = [json.loads(l) for l in open(a.dir / "meta.jsonl")]
    xlm = {r["id"]: r for r in map(json.loads, open(a.xlm))}
    diffs = np.array([abs(xlm[m["id"]]["score"] - m["reference"]) for m in meta])
    cidx = {c["id"]: i for i, c in enumerate(corpus)}
    qidx = {q["id"]: i for i, q in enumerate(queries)}
    qids, dids = [q["id"] for q in queries], [c["id"] for c in corpus]
    docs = [c["doc"] for c in corpus] if "doc" in corpus[0] else None
    out = {"set": a.set.name, "pairs": len(meta), "logit_max_abs_diff": float(diffs.max()),
           "logit_mean_abs_diff": float(diffs.mean()),
           "truncated_pairs": int(sum(xlm[m["id"]]["truncated"] for m in meta))}
    order_same = 0
    for qid in qids:
        ms = [m for m in meta if m["qid"] == qid]
        ref = sorted(ms, key=lambda m: -m["reference"])
        ours = sorted(ms, key=lambda m: -xlm[m["id"]]["score"])
        order_same += [m["id"] for m in ref] == [m["id"] for m in ours]
    out["queries_with_identical_order"] = f"{order_same}/{len(qids)}"
    for name, key in (("first_stage", "first_stage"), ("reference_rerank", "reference"), ("xlm_rose_rerank", "xlm")):
        S = np.full((len(qids), len(dids)), -np.inf, dtype=np.float64)
        for m in meta:
            S[qidx[m["qid"]], cidx[m["cid"]]] = xlm[m["id"]]["score"] if key == "xlm" else m[key]
        sub = {q: qrels[q] for q in qids if q in qrels}
        out[name] = evaluate(run_from_scores(S, qids, dids, docs), sub)
    print(json.dumps(out, indent=1))


def main():
    ap = argparse.ArgumentParser()
    sp = ap.add_subparsers(dest="cmd", required=True)
    p = sp.add_parser("prepare")
    p.add_argument("--set", type=Path, required=True)
    p.add_argument("--emb", type=Path, required=True)
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--depth", type=int, default=10)
    c = sp.add_parser("compare")
    c.add_argument("--set", type=Path, required=True)
    c.add_argument("--dir", type=Path, required=True)
    c.add_argument("--xlm", type=Path, required=True)
    a = ap.parse_args()
    prepare(a) if a.cmd == "prepare" else compare(a)


if __name__ == "__main__":
    main()
