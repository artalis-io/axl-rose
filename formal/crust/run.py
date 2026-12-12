#!/usr/bin/env python3
"""Run CRust's configured contract route (crust-contracts --admit-function --contracts --lean)
over Xlm Rose loader functions. Keyed to Xlm Rose 8573a27 and CRust 99b0e1f.

usage: python3 -I run.py --crust-build DIR --xlm DIR --lean LEAN --sdk SDK --out DIR [--only ID ...]
Each attempt is (id, source relative to the Xlm Rose root, function, contract file)."""
import argparse, json, subprocess, sys, hashlib
from pathlib import Path

HERE = Path(__file__).resolve().parent
ATTEMPTS = [
    ("std_release", "src/core/foundation.c", "std_release", "contracts/std_release.json"),
    ("xlm_free", "src/core/foundation.c", "xlm_free", "contracts/xlm_free.json"),
    ("xlm_malloc", "src/core/foundation.c", "xlm_malloc", "contracts/xlm_malloc.json"),
    ("xlm_mul_overflow", "src/core/foundation.c", "xlm_mul_overflow", "contracts/xlm_mul_overflow.json"),
    ("xlm_alloc_init", "src/core/foundation.c", "xlm_alloc_init", "contracts/xlm_alloc_init.json"),
    ("xlm_arena_init", "src/core/foundation.c", "xlm_arena_init", "contracts/xlm_arena_init.json"),
    ("xlm_arena_free", "src/core/foundation.c", "xlm_arena_free", "contracts/xlm_arena_free.json"),
    ("xlm_map_file", "src/core/foundation.c", "xlm_map_file", "contracts/xlm_map_file.json"),
    ("xlm_unmap", "src/core/foundation.c", "xlm_unmap", "contracts/xlm_unmap.json"),
    ("vec_push", "src/core/json.c", "vec_push", "contracts/vec_push.json"),
    ("vec_finish", "src/core/json.c", "vec_finish", "contracts/vec_finish.json"),
    ("parse_array", "src/core/json.c", "parse_array", "contracts/parse_array.json"),
    ("parse_object", "src/core/json.c", "parse_object", "contracts/parse_object.json"),
    ("xlm_json_parse", "src/core/json.c", "xlm_json_parse", "contracts/xlm_json_parse.json"),
    ("xlm_safetensors_parse", "src/model/safetensors.c", "xlm_safetensors_parse", "contracts/xlm_safetensors_parse.json"),
    ("xlm_model_free", "src/model/model.c", "xlm_model_free", "contracts/xlm_model_free.json"),
    ("xlm_model_load", "src/model/model.c", "xlm_model_load", "contracts/xlm_model_load.json"),
]

def sha(p): return hashlib.sha256(Path(p).read_bytes()).hexdigest()

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--crust-build", type=Path, required=True)
    ap.add_argument("--xlm", type=Path, required=True)
    ap.add_argument("--lean", type=Path, required=True)
    ap.add_argument("--sdk", type=Path, required=True)
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--only", nargs="*")
    ap.add_argument("--extra", nargs=4, action="append", default=[], metavar=("ID","SOURCE","FUNCTION","CONTRACT"),
                    help="additional attempt; SOURCE is absolute or relative to --xlm")
    a = ap.parse_args()
    a.out.mkdir(parents=True, exist_ok=True)
    driver = a.crust_build / "src/contracts/crust-contracts"
    attempts = [x for x in ATTEMPTS if not a.only or x[0] in a.only] + [tuple(e) for e in a.extra]
    summary = []
    for ident, source, function, contract in attempts:
        src = Path(source) if Path(source).is_absolute() else a.xlm / source
        cmd = [str(driver), "--source", str(src), "--admit-function", function,
               "--contracts", str((HERE / contract) if not Path(contract).is_absolute() else contract),
               "--lean", str(a.lean),
               "-I", str(a.xlm / "include"), "-I", str(a.xlm / "src/core"),
               "-I", str(a.xlm / "src/model"), "-I", str(a.xlm / "src/engine"),
               "--system", str(a.sdk / "usr/include")]
        r = subprocess.run(cmd, capture_output=True, text=True, timeout=1800)
        (a.out / f"{ident}.json").write_text(r.stdout)
        (a.out / f"{ident}.err").write_text(r.stderr)
        try:
            d = json.loads(r.stdout)
        except Exception:
            d = {"status": "no_receipt"}
        row = {"id": ident, "function": function, "source": source, "source_sha256": sha(src),
               "contract": contract, "exit": r.returncode, "status": d.get("status"),
               "reason": d.get("reason") or d.get("error") or d.get("diagnostic") or r.stderr.strip()[:600],
               "trust": (d.get("lowering") or {}).get("trust"),
               "lean": {k: v.get("verdict") for k, v in ((d.get("witness") or {}).get("functions") or {}).items()}
                       if isinstance(d.get("witness"), dict) else d.get("witness"),
               "command": cmd}
        summary.append(row)
        print(json.dumps({k: row[k] for k in ("id", "exit", "status", "reason", "trust", "lean")}))
        sys.stdout.flush()
    (a.out / "summary.json").write_text(json.dumps(summary, indent=1))

main()
