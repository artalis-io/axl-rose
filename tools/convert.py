#!/usr/bin/env python3
"""Offline converter: published checkpoints -> validated Xlm Rose artefacts.

DEVELOPMENT TOOL ONLY. It runs offline on a trusted workstation and is never
part of the production runtime; Xlm Rose itself reads only the safetensors
artefacts this tool writes, validated against xlm-manifest.json.

  convert.py --model bge-m3             --source <HF snapshot dir of BAAI/bge-m3>             --out DIR
  convert.py --model bge-reranker-v2-m3 --source <HF snapshot dir of BAAI/bge-reranker-v2-m3> --out DIR

Writes DIR/model.safetensors (FP32, canonical tensor names, sorted, header
padded to 8 bytes), DIR/tokenizer.json (byte copy), DIR/xlm-manifest.json.
The pickle (pytorch_model.bin, sparse_linear.pt) is read with
torch.load(weights_only=True), which refuses arbitrary objects.

Canonical names: the XLM-R encoder keeps the transformers names without a
"roberta." prefix (embeddings.*, encoder.layer.N.*). Heads:
  bge-m3:             sparse_linear.weight [1,1024], sparse_linear.bias [1]
  bge-reranker-v2-m3: classifier.dense.{weight,bias}, classifier.out_proj.{weight,bias}
The unused pooler is dropped. Every output tensor is compared bit-for-bit
with its source after writing.
"""

import argparse
import hashlib
import json
import platform
import shutil
import sys
from pathlib import Path

import torch
from safetensors import safe_open
from safetensors.torch import save_file

FORMAT = "xlm-rose-artefact/1"
WIDENED = {}  # tensor -> source dtype, for tensors widened exactly to FP32
LAYERS, HIDDEN, FFN, VOCAB, POSITIONS = 24, 1024, 4096, 250002, 8194


def sha256(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 24), b""):
            h.update(chunk)
    return h.hexdigest()


def expected_encoder():
    t = {
        "embeddings.word_embeddings.weight": (VOCAB, HIDDEN),
        "embeddings.position_embeddings.weight": (POSITIONS, HIDDEN),
        "embeddings.token_type_embeddings.weight": (1, HIDDEN),
        "embeddings.LayerNorm.weight": (HIDDEN,),
        "embeddings.LayerNorm.bias": (HIDDEN,),
    }
    for i in range(LAYERS):
        p = f"encoder.layer.{i}."
        for m in ("query", "key", "value"):
            t[p + f"attention.self.{m}.weight"] = (HIDDEN, HIDDEN)
            t[p + f"attention.self.{m}.bias"] = (HIDDEN,)
        t[p + "attention.output.dense.weight"] = (HIDDEN, HIDDEN)
        t[p + "attention.output.dense.bias"] = (HIDDEN,)
        t[p + "attention.output.LayerNorm.weight"] = (HIDDEN,)
        t[p + "attention.output.LayerNorm.bias"] = (HIDDEN,)
        t[p + "intermediate.dense.weight"] = (FFN, HIDDEN)
        t[p + "intermediate.dense.bias"] = (FFN,)
        t[p + "output.dense.weight"] = (HIDDEN, FFN)
        t[p + "output.dense.bias"] = (HIDDEN,)
        t[p + "output.LayerNorm.weight"] = (HIDDEN,)
        t[p + "output.LayerNorm.bias"] = (HIDDEN,)
    return t


def load_bge_m3(src):
    sd = torch.load(src / "pytorch_model.bin", map_location="cpu", weights_only=True)
    sp = torch.load(src / "sparse_linear.pt", map_location="cpu", weights_only=True)
    out = {k: v for k, v in sd.items() if not k.startswith("pooler.")}
    # sparse_linear.pt is published in FP16; widening to FP32 is exact.
    for k in ("weight", "bias"):
        if sp[k].dtype not in (torch.float16, torch.float32):
            sys.exit(f"sparse_linear.{k}: unexpected dtype {sp[k].dtype}")
        widened = sp[k].float()
        if not torch.equal(widened.to(sp[k].dtype), sp[k]):
            sys.exit(f"sparse_linear.{k}: widening is not exact")
        out[f"sparse_linear.{k}"] = widened
        WIDENED[f"sparse_linear.{k}"] = str(sp[k].dtype).replace("torch.", "")
    exp = expected_encoder() | {"sparse_linear.weight": (1, HIDDEN), "sparse_linear.bias": (1,)}
    sources = ["pytorch_model.bin", "sparse_linear.pt"]
    return out, exp, sources


def load_reranker(src):
    out = {}
    with safe_open(src / "model.safetensors", "pt") as f:
        for k in f.keys():
            name = k[len("roberta."):] if k.startswith("roberta.") else k
            if name.startswith("pooler."):
                continue
            out[name] = f.get_tensor(k)
    exp = expected_encoder() | {
        "classifier.dense.weight": (HIDDEN, HIDDEN), "classifier.dense.bias": (HIDDEN,),
        "classifier.out_proj.weight": (1, HIDDEN), "classifier.out_proj.bias": (1,),
    }
    return out, exp, ["model.safetensors"]


def sort_metadata(path, hlen):
    """Write the header's metadata keys in sorted order, so the bytes are reproducible.

    safetensors serializes __metadata__ from a hash map, whose order varies
    between runs. The sorted object has the same length, so no offset moves.
    """
    with open(path, "r+b") as f:
        f.seek(8)
        header = f.read(hlen)
        meta = json.loads(header)["__metadata__"]
        prefix = b'{"__metadata__":'
        compact = {"separators": (",", ":"), "ensure_ascii": True}
        old = prefix + json.dumps(meta, **compact).encode()
        new = prefix + json.dumps(dict(sorted(meta.items())), **compact).encode()
        if not header.startswith(old) or len(old) != len(new):
            sys.exit("unexpected safetensors header layout")
        f.seek(8)
        f.write(new)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--model", required=True, choices=["bge-m3", "bge-reranker-v2-m3"])
    ap.add_argument("--source", required=True, type=Path)
    ap.add_argument("--out", required=True, type=Path)
    ap.add_argument("--revision", default=None, help="source revision (defaults to the snapshot directory name)")
    a = ap.parse_args()

    tensors, expected, source_files = (load_bge_m3 if a.model == "bge-m3" else load_reranker)(a.source)
    missing = sorted(set(expected) - set(tensors))
    extra = sorted(set(tensors) - set(expected))
    if missing or extra:
        sys.exit(f"unexpected tensor set: missing={missing[:5]} extra={extra[:5]}")
    for k, shape in expected.items():
        v = tensors[k]
        if tuple(v.shape) != shape or v.dtype != torch.float32:
            sys.exit(f"{k}: got {tuple(v.shape)} {v.dtype}, expected {shape} float32")
        tensors[k] = v.contiguous()

    a.out.mkdir(parents=True, exist_ok=True)
    out_model = a.out / "model.safetensors"
    metadata = {"format": FORMAT, "model": a.model}
    save_file(dict(sorted(tensors.items())), str(out_model), metadata=metadata)
    with open(out_model, "rb") as f:
        hlen = int.from_bytes(f.read(8), "little")
    if (8 + hlen) % 8:
        sys.exit("header not padded to 8 bytes")
    sort_metadata(out_model, hlen)
    with safe_open(out_model, "pt") as f:
        for k in f.keys():
            if not torch.equal(f.get_tensor(k), tensors[k]):
                sys.exit(f"round-trip mismatch in {k}")
    shutil.copyfile(a.source / "tokenizer.json", a.out / "tokenizer.json")

    manifest = {
        "format": FORMAT,
        "model": a.model,
        "source": {
            "repo": f"BAAI/{a.model}",
            "revision": a.revision or a.source.name,
            "files": {name: sha256(a.source / name) for name in source_files + ["tokenizer.json", "config.json"]},
        },
        "files": {
            "model.safetensors": sha256(out_model),
            "tokenizer.json": sha256(a.out / "tokenizer.json"),
        },
        "tensors": len(tensors),
        "dtype": "F32",
        "widened_from": WIDENED,
        "geometry": {"layers": LAYERS, "hidden": HIDDEN, "heads": 16, "intermediate": FFN,
                     "vocab": VOCAB, "positions": POSITIONS},
        "converter": {"script_sha256": sha256(Path(__file__)), "torch": torch.__version__,
                      "python": platform.python_version()},
    }
    (a.out / "xlm-manifest.json").write_text(json.dumps(manifest, indent=2) + "\n")
    print(json.dumps({"out": str(a.out), "tensors": len(tensors), **manifest["files"]}, indent=1))


if __name__ == "__main__":
    main()
