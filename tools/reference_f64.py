#!/usr/bin/env python3
"""Independent float64 XLM-R forward pass (numpy), as numerical ground truth.

Development tool only. Reads the converted artefact directly (no transformers
model code) and runs the encoder in float64 with query-chunked attention, so
8192-token inputs fit in memory. Used to judge whether differences between
Axl Rose and the FP32 torch reference come from Axl Rose or from the reference.

Usage: reference_f64.py --artefact DIR --golden DIR --case NAME --out FILE.npz
Writes: hidden (final, float64 [n,1024]), sparse_token (float64 [n]), dense (float64 [1024]).
"""

import argparse
import math
from pathlib import Path

import numpy as np
from safetensors.numpy import load_file
from scipy.special import erf

H, HEADS, HD, EPS = 1024, 16, 64, 1e-5


def layernorm(x, w, b):
    mu = x.mean(-1, keepdims=True)
    var = ((x - mu) ** 2).mean(-1, keepdims=True)
    return (x - mu) / np.sqrt(var + EPS) * w + b


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--artefact", type=Path, required=True)
    ap.add_argument("--golden", type=Path, required=True)
    ap.add_argument("--case", required=True)
    ap.add_argument("--out", type=Path, required=True)
    a = ap.parse_args()
    W = {k: v.astype(np.float64) for k, v in load_file(str(a.artefact / "model.safetensors")).items()}
    ids = load_file(str(a.golden / f"{a.case}.safetensors"))["ids"].astype(np.int64)
    n = len(ids)
    x = W["embeddings.word_embeddings.weight"][ids] + W["embeddings.token_type_embeddings.weight"][0]
    x = x + W["embeddings.position_embeddings.weight"][np.arange(n) + 2]
    x = layernorm(x, W["embeddings.LayerNorm.weight"], W["embeddings.LayerNorm.bias"])
    for i in range(24):
        p = f"encoder.layer.{i}."
        lin = lambda t, name: t @ W[p + name + ".weight"].T + W[p + name + ".bias"]
        q = lin(x, "attention.self.query").reshape(n, HEADS, HD).transpose(1, 0, 2)
        k = lin(x, "attention.self.key").reshape(n, HEADS, HD).transpose(1, 0, 2)
        v = lin(x, "attention.self.value").reshape(n, HEADS, HD).transpose(1, 0, 2)
        ctx = np.empty((HEADS, n, HD))
        for q0 in range(0, n, 512):
            s = q[:, q0:q0 + 512] @ k.transpose(0, 2, 1) / math.sqrt(HD)
            s -= s.max(-1, keepdims=True)
            e = np.exp(s)
            ctx[:, q0:q0 + 512] = (e / e.sum(-1, keepdims=True)) @ v
        ctx = ctx.transpose(1, 0, 2).reshape(n, H)
        x = layernorm(lin(ctx, "attention.output.dense") + x, W[p + "attention.output.LayerNorm.weight"],
                      W[p + "attention.output.LayerNorm.bias"])
        f = lin(x, "intermediate.dense")
        f = 0.5 * f * (1.0 + erf(f / math.sqrt(2.0)))
        x = layernorm(lin(f, "output.dense") + x, W[p + "output.LayerNorm.weight"], W[p + "output.LayerNorm.bias"])
        print(f"layer {i + 1}", flush=True)
    sparse = np.maximum(x @ W["sparse_linear.weight"][0] + W["sparse_linear.bias"][0], 0)
    dense = x[0] / np.linalg.norm(x[0])
    np.savez(a.out, hidden=x, sparse_token=sparse, dense=dense, ids=ids)


if __name__ == "__main__":
    main()
