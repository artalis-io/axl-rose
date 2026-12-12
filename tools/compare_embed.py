#!/usr/bin/env python3
"""Compare two xlm-embed outputs (development tool only; standard library only).

  compare_embed.py REF_PREFIX TEST_PREFIX

Reads PREFIX.dense.f32 and PREFIX.sparse.jsonl from both runs and applies the
backend tolerance gates of docs/design/architecture.md section 7: dense
cosine >= 0.99999; sparse: the same token ids (ignoring weights <= 1e-4 on
either side) and absolute weight error <= 1e-4; equal token counts and
truncation flags. Prints a JSON summary; exit status 1 if a gate fails.
"""

import json
import math
import sys
from array import array


def load(prefix):
    dense = array("f")
    with open(prefix + ".dense.f32", "rb") as f:
        dense.frombytes(f.read())
    with open(prefix + ".sparse.jsonl") as f:
        sparse = [json.loads(line) for line in f if line.strip()]
    return dense, sparse


def main():
    if len(sys.argv) != 3:
        sys.exit(__doc__)
    (rd, rs), (td, ts) = load(sys.argv[1]), load(sys.argv[2])
    n = len(rs)
    if len(ts) != n or len(rd) != len(td) or len(rd) != n * 1024:
        sys.exit("outputs have different sizes")
    cos_min, byte_identical, sparse_max, id_mismatch, meta_mismatch = 1.0, 0, 0.0, 0, 0
    for i in range(n):
        a, b = rd[i * 1024:(i + 1) * 1024], td[i * 1024:(i + 1) * 1024]
        byte_identical += a == b
        dot = sum(x * y for x, y in zip(a, b))
        na, nb = math.sqrt(sum(x * x for x in a)), math.sqrt(sum(y * y for y in b))
        cos_min = min(cos_min, dot / (na * nb))
        r, t = rs[i], ts[i]
        meta_mismatch += r["id"] != t["id"] or r["tokens"] != t["tokens"] or r["truncated"] != t["truncated"]
        ws, wt = r["sparse"], t["sparse"]
        for k in set(ws) | set(wt):
            x, y = ws.get(k, 0.0), wt.get(k, 0.0)
            if (k in ws) != (k in wt) and max(x, y) > 1e-4:
                id_mismatch += 1
            sparse_max = max(sparse_max, abs(x - y))
    out = {
        "texts": n,
        "tokens": sum(r["tokens"] for r in rs),
        "dense_cosine_min": cos_min,
        "dense_byte_identical": f"{byte_identical}/{n}",
        "sparse_max_abs_diff": sparse_max,
        "sparse_id_mismatches": id_mismatch,
        "token_or_truncation_mismatches": meta_mismatch,
    }
    ok = cos_min >= 0.99999 and sparse_max <= 1e-4 and not id_mismatch and not meta_mismatch
    out["gates"] = "passed" if ok else "FAILED"
    print(json.dumps(out, indent=1))
    sys.exit(0 if ok else 1)


if __name__ == "__main__":
    main()
