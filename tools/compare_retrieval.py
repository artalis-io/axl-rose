#!/usr/bin/env python3
"""M1 retrieval gate: Axl Rose embeddings vs the Phase 0 FlagEmbedding reference.

Development tool only. Compares per-vector agreement (dense cosine, sparse
weights) and end-to-end retrieval quality (nDCG@10, Recall@100, MRR@10 for
dense, sparse and dense+0.3*sparse) on a Phase 0 evaluation set, using the
qualification repository's evaluator.

Usage: compare_retrieval.py --set DIR --ref-emb DIR --axl-corpus PREFIX --axl-queries PREFIX
       [--qualification /path/to/docintel-qualification]
"""

import argparse
import json
import sys
from pathlib import Path

import numpy as np


def load_axl(prefix):
    rows = [json.loads(l) for l in open(f"{prefix}.sparse.jsonl")]
    dense = np.fromfile(f"{prefix}.dense.f32", dtype=np.float32).reshape(len(rows), 1024)
    sparse = [{int(k): v for k, v in r["sparse"].items()} for r in rows]
    return [r["id"] for r in rows], dense, sparse


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--set", type=Path, required=True)
    ap.add_argument("--ref-emb", type=Path, required=True)
    ap.add_argument("--axl-corpus", required=True)
    ap.add_argument("--axl-queries", required=True)
    ap.add_argument("--qualification", type=Path,
                    default=Path.home() / "artalis.io/src/docintel-qualification")
    a = ap.parse_args()
    sys.path.insert(0, str(a.qualification / "reference"))
    from run_retrieval import evaluate, load_set, run_from_scores, sparse_scores

    corpus, queries, qrels = load_set(a.set)
    cid, D, Ds = load_axl(a.axl_corpus)
    qid, Q, Qs = load_axl(a.axl_queries)
    assert cid == [c["id"] for c in corpus] and qid == [q["id"] for q in queries], "id order mismatch"
    RD, RQ = np.load(a.ref_emb / "corpus.npy"), np.load(a.ref_emb / "queries.npy")
    load = lambda f: [{int(k): v for k, v in d.items()} for d in json.loads((a.ref_emb / f).read_text())]
    RDs, RQs = load("corpus_sparse.json"), load("queries_sparse.json")

    def cos(x, y):
        return np.sum(x * y, 1) / np.linalg.norm(x, axis=1) / np.linalg.norm(y, axis=1)

    def sparse_diff(a_, b_):
        worst, idm = 0.0, 0
        for x, y in zip(a_, b_):
            for k in set(x) | set(y):
                u, v = x.get(k, 0.0), y.get(k, 0.0)
                if (u > 1e-4) != (v > 1e-4) and max(u, v) > 1e-4:
                    idm += 1
                worst = max(worst, abs(u - v))
        return worst, idm

    dc, qc = cos(D, RD), cos(Q, RQ)
    sdw, sdm = sparse_diff(Ds + Qs, RDs + RQs)
    out = {"set": a.set.name, "dense_cos_min": float(min(dc.min(), qc.min())),
           "dense_cos_mean": float(np.concatenate([dc, qc]).mean()), "sparse_max_abs": sdw,
           "sparse_id_mismatches": sdm, "retrieval": {}}
    qids, dids = [q["id"] for q in queries], [c["id"] for c in corpus]
    docs = [c["doc"] for c in corpus] if "doc" in corpus[0] else None
    for name, (dq, dd, sq, sd) in {"axl-rose": (Q, D, Qs, Ds), "reference": (RQ, RD, RQs, RDs)}.items():
        dense = dq @ dd.T
        sp = sparse_scores(sq, sd)
        for v, S in {"dense": dense, "sparse": sp, "dense+0.3sparse": dense + 0.3 * sp}.items():
            out["retrieval"][f"{name}/{v}"] = evaluate(run_from_scores(S, qids, dids, docs), qrels)
    print(json.dumps(out, indent=1))
    for v in ("dense", "sparse", "dense+0.3sparse"):
        x, y = out["retrieval"][f"axl-rose/{v}"], out["retrieval"][f"reference/{v}"]
        print(f"{v:16} nDCG@10 axl {x['ndcg@10']:.4f} ref {y['ndcg@10']:.4f} (d {x['ndcg@10'] - y['ndcg@10']:+.4f})  "
              f"R@100 axl {x['recall@100']:.4f} ref {y['recall@100']:.4f}", file=sys.stderr)


if __name__ == "__main__":
    main()
