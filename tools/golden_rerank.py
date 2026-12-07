#!/usr/bin/env python3
"""Generate M2 reranker golden fixtures (development tool only).

For each (query, passage) case and truncation policy, the pair's token ids are
built from tokenizer.json (HF tokenizers 0.23.3), and the relevance logit is
computed by transformers' XLMRobertaForSequenceClassification loaded from the
*converted* Axl Rose artefact, in FP32 (reference) and float64 (truth), CPU,
eager attention, unpadded. Policies:

  passage       <s> q[:max_query] </s></s> p[:rest] </s>   (Axl Rose default)
  longest_first HF pair truncation to max_tokens            (Phase 0 configuration)

Writes OUT/cases.jsonl: {name, query, passage, policy, max_tokens, max_query_tokens,
ids, truncated, logit_f32, logit_f64}.

Usage: golden_rerank.py --artefact DIR(bge-reranker-v2-m3) --out DIR [--long]
"""

import argparse
import hashlib
import json
from pathlib import Path

import torch
from safetensors.torch import load_file
from tokenizers import Tokenizer
from transformers import XLMRobertaConfig, XLMRobertaForSequenceClassification

Q_HU = "Mikor kezdődhet a felmondási idő, ha a munkavállaló táppénzen van?"
P_HU = ("A felmondási idő legkorábban a felmondás közlését követő napon kezdődik. A munkáltató felmondása "
        "esetén a felmondási idő legkorábban a betegség miatti keresőképtelenség, legfeljebb azonban a "
        "betegszabadság lejártát követő egy év lejártát követő napon kezdődik.")
Q_EN = "Is a dose reduction of apixaban needed in severe renal impairment?"
P_EN = ("Patients with severe renal impairment (creatinine clearance 15-29 mL/min) should receive the lower dose "
        "of apixaban 2.5 mg twice daily. Apixaban is not recommended in patients with creatinine clearance "
        "< 15 mL/min, or in patients undergoing dialysis.")
P_OFF = "A HunSum korpusz magyar hírcikkeket és azok összefoglalóit tartalmazza."


def load_model(artefact):
    cfg = XLMRobertaConfig(vocab_size=250002, hidden_size=1024, num_hidden_layers=24, num_attention_heads=16,
                           intermediate_size=4096, hidden_act="gelu", max_position_embeddings=8194,
                           type_vocab_size=1, layer_norm_eps=1e-5, pad_token_id=1, bos_token_id=0,
                           eos_token_id=2, num_labels=1, attn_implementation="eager")
    model = XLMRobertaForSequenceClassification(cfg)
    sd = load_file(str(artefact / "model.safetensors"))
    sd = {(k if k.startswith("classifier.") else "roberta." + k): v for k, v in sd.items()}
    missing, unexpected = model.load_state_dict(sd, strict=False)
    missing = [m for m in missing if not m.endswith("position_ids")]
    if missing or unexpected:
        raise SystemExit(f"state dict mismatch: missing={missing} unexpected={unexpected}")
    return model.eval()


def pair_ids(tok, query, passage, policy, max_tokens, max_query):
    q = tok.encode(query, add_special_tokens=False).ids
    p = tok.encode(passage, add_special_tokens=False).ids
    if policy == "passage":
        q2 = q[:max_query]
        p2 = p[:max(0, max_tokens - 4 - len(q2))]
        return [0] + q2 + [2, 2] + p2 + [2], int(len(q2) < len(q) or len(p2) < len(p))
    tok.enable_truncation(max_tokens, strategy="longest_first")
    e = tok.encode(query, passage)
    tok.no_truncation()
    return e.ids, int(len(e.ids) < len(q) + len(p) + 4)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--artefact", type=Path, required=True)
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--long", action="store_true", help="add an 8192-token case (slow on CPU)")
    a = ap.parse_args()
    torch.set_num_threads(8)
    tok = Tokenizer.from_file(str(a.artefact / "tokenizer.json"))
    tok.encode_special_tokens = True
    m32 = load_model(a.artefact)
    m64 = load_model(a.artefact).double()

    long_passage = " ".join([P_HU, P_EN, P_OFF] * 40)
    long_query = " ".join([Q_HU] * 30)
    cases = [
        ("hu_relevant", Q_HU, P_HU, "passage", 1024, 256),
        ("hu_offtopic", Q_HU, P_OFF, "passage", 1024, 256),
        ("en_relevant", Q_EN, P_EN, "passage", 1024, 256),
        ("hu2en", Q_HU, P_EN, "passage", 1024, 256),
        ("empty_passage", Q_EN, "", "passage", 1024, 256),
        ("long_passage_passage", Q_HU, long_passage, "passage", 1024, 256),
        ("long_passage_lf", Q_HU, long_passage, "longest_first", 1024, 256),
        ("long_query_passage", long_query, P_HU, "passage", 512, 64),
        ("long_query_lf", long_query, P_HU, "longest_first", 512, 64),
        ("both_long_lf", long_query, long_passage, "longest_first", 300, 64),
    ]
    if a.long:
        cases.append(("max_8192", Q_HU, " ".join([P_HU, P_EN] * 200), "passage", 8192, 256))
    a.out.mkdir(parents=True, exist_ok=True)
    with open(a.out / "cases.jsonl", "w") as f:
        for name, q, p, policy, mt, mq in cases:
            ids, truncated = pair_ids(tok, q, p, policy, mt, mq)
            x = torch.tensor([ids])
            with torch.no_grad():
                l32 = float(m32(input_ids=x, attention_mask=torch.ones_like(x)).logits[0, 0])
                l64 = float(m64(input_ids=x, attention_mask=torch.ones_like(x)).logits[0, 0])
            rec = {"name": name, "query": q, "passage": p, "policy": policy, "max_tokens": mt,
                   "max_query_tokens": mq, "ids": ids, "truncated": truncated, "logit_f32": l32, "logit_f64": l64}
            f.write(json.dumps(rec, ensure_ascii=False) + "\n")
            print(f"{name:22} {len(ids):5} tokens  f32 {l32:+.6f}  f64 {l64:+.6f}", flush=True)
    manifest = {"artefact": json.loads((a.artefact / "axl-manifest.json").read_text())["files"],
                "torch": torch.__version__,
                "cases_sha256": hashlib.sha256((a.out / "cases.jsonl").read_bytes()).hexdigest()}
    (a.out / "manifest.json").write_text(json.dumps(manifest, indent=2) + "\n")


if __name__ == "__main__":
    main()
