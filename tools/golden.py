#!/usr/bin/env python3
"""Generate M1 golden fixtures from the FP32 reference (development tool only).

For each case, token ids are produced once with the HF tokenizer and then fed
to transformers' XLMRobertaModel (FP32, CPU, eager attention, unpadded) loaded
from the *converted* Xlm Rose artefact, so the reference and the engine read
identical weights. Saved per case (safetensors):

  ids               int32 [n]
  hidden.L          float32 [n, 1024] for L in LAYERS (0 = embeddings output)
  dense             float32 [1024]    normalised CLS (BGE-M3 dense)
  sparse_token      float32 [n]       relu(sparse_linear(h_t)) per position
  sparse_ids/_w     int32/float32     max-pooled per token id, specials and w<=0 removed

Usage: golden.py --artefact DIR(bge-m3) --out DIR [--threads 8] [--case NAME ...]
"""

import argparse
import hashlib
import json
from pathlib import Path

import torch
from safetensors.torch import load_file, save_file
from tokenizers import Tokenizer
from transformers import XLMRobertaConfig, XLMRobertaModel

SPECIAL = {0, 1, 2, 3}  # <s>, <pad>, </s>, <unk>: excluded from sparse output as in FlagEmbedding

HU = ("A munkáltató felmondása esetén a felmondási idő legkorábban a betegség miatti "
      "keresőképtelenség lejártát követő napon kezdődik. Őrült ütemű fűtésszabályozás, "
      "ÁRVÍZTŰRŐ TÜKÖRFÚRÓGÉP, árvíztűrő tükörfúrógép.")
EN = "The use of apixaban is not recommended in patients receiving concomitant systemic treatment."
MIX = ("Привет мир! Γειά σου κόσμε. مرحبا بالعالم. שלום עולם. नमस्ते दुनिया। こんにちは世界。"
       " 안녕하세요 세계. 你好，世界。 🇭🇺👩‍👩‍👧 ﬁnance ™ ①")


def load_model(artefact):
    cfg = XLMRobertaConfig(vocab_size=250002, hidden_size=1024, num_hidden_layers=24, num_attention_heads=16,
                           intermediate_size=4096, hidden_act="gelu", max_position_embeddings=8194,
                           type_vocab_size=1, layer_norm_eps=1e-5, pad_token_id=1, bos_token_id=0,
                           eos_token_id=2, attn_implementation="eager")
    model = XLMRobertaModel(cfg, add_pooling_layer=False)
    sd = load_file(str(artefact / "model.safetensors"))
    sparse = {k: sd.pop(k) for k in ("sparse_linear.weight", "sparse_linear.bias")}
    missing, unexpected = model.load_state_dict(sd, strict=False)
    missing = [m for m in missing if m != "embeddings.position_ids"]
    if missing or unexpected:
        raise SystemExit(f"state dict mismatch: missing={missing} unexpected={unexpected}")
    model.eval()
    return model, sparse


def long_text(n_chars):
    parts = [HU, EN, MIX]
    out, i = [], 0
    while sum(map(len, out)) < n_chars:
        out.append(parts[i % 3])
        i += 1
    return " ".join(out)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--artefact", type=Path, required=True)
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--threads", type=int, default=8)
    ap.add_argument("--case", nargs="+", help="generate only these cases (default: all)")
    a = ap.parse_args()
    torch.set_num_threads(a.threads)
    torch.use_deterministic_algorithms(True)
    tok = Tokenizer.from_file(str(a.artefact / "tokenizer.json"))
    model, sparse = load_model(a.artefact)

    def ids_for(text, max_tokens):
        ids = tok.encode(text, add_special_tokens=False).ids[: max_tokens - 2]
        return [0] + ids + [2]

    cases = {
        "empty": [0, 2],
        "en_short": ids_for(EN, 8192),
        "hu_short": ids_for(HU, 8192),
        "multilingual": ids_for(MIX, 8192),
        "hu_512": ids_for(long_text(4000), 512),
        "mixed_2048": ids_for(long_text(16000), 2048),
        "long_8192": ids_for(long_text(80000), 8192),
    }
    if a.case:
        unknown = sorted(set(a.case) - set(cases))
        if unknown:
            raise SystemExit(f"unknown cases: {unknown}")
        cases = {k: v for k, v in cases.items() if k in a.case}
    a.out.mkdir(parents=True, exist_ok=True)
    manifest = {"artefact_model_sha256": json.loads((a.artefact / "xlm-manifest.json").read_text())["files"],
                "torch": torch.__version__, "threads": a.threads, "cases": {}}
    for name, ids in cases.items():
        n = len(ids)
        layers = [0, 1, 12, 24] if n <= 2048 else [0, 1, 24]
        x = torch.tensor([ids])
        with torch.no_grad():
            out = model(input_ids=x, attention_mask=torch.ones_like(x), output_hidden_states=True)
        hs = out.hidden_states
        last = hs[24][0]
        dense = torch.nn.functional.normalize(last[0], dim=-1)
        w = torch.relu(last @ sparse["sparse_linear.weight"].T + sparse["sparse_linear.bias"]).squeeze(-1)
        pooled = {}
        for t, v in zip(ids, w.tolist()):
            if t not in SPECIAL and v > 0 and v > pooled.get(t, 0.0):
                pooled[t] = v
        keys = sorted(pooled)
        tensors = {"ids": torch.tensor(ids, dtype=torch.int32), "dense": dense.contiguous(),
                   "sparse_token": w.contiguous(),
                   "sparse_ids": torch.tensor(keys, dtype=torch.int32),
                   "sparse_w": torch.tensor([pooled[k] for k in keys], dtype=torch.float32)}
        for L in layers:
            tensors[f"hidden.{L}"] = hs[L][0].contiguous()
        path = a.out / f"{name}.safetensors"
        save_file(tensors, str(path), metadata={"case": name, "tokens": str(n)})
        manifest["cases"][name] = {"tokens": n, "layers": layers,
                                   "sha256": hashlib.sha256(path.read_bytes()).hexdigest()}
        print(f"{name}: {n} tokens, {len(keys)} sparse terms", flush=True)
    (a.out / "manifest.json").write_text(json.dumps(manifest, indent=2) + "\n")


if __name__ == "__main__":
    main()
