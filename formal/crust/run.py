#!/usr/bin/env python3
"""Run CRust's configured contract route (crust-contracts --admit-function --contracts --lean)
over Axl Rose loader functions. Keyed to Axl Rose 8573a27 and CRust 99b0e1f.

usage: python3 -I run.py --crust-build DIR --axl DIR --lean LEAN --sdk SDK --out DIR [--only ID ...]
Each attempt is (id, source relative to the Axl Rose root, function, contract file)."""
import argparse, json, subprocess, sys, hashlib
from pathlib import Path

HERE = Path(__file__).resolve().parent
ATTEMPTS = [
    ("std_release", "src/core/foundation.c", "std_release", "contracts/std_release.json"),
    ("axl_free", "src/core/foundation.c", "axl_free", "contracts/axl_free.json"),
    ("axl_malloc", "src/core/foundation.c", "axl_malloc", "contracts/axl_malloc.json"),
    ("axl_mul_overflow", "src/core/foundation.c", "axl_mul_overflow", "contracts/axl_mul_overflow.json"),
    ("axl_alloc_init", "src/core/foundation.c", "axl_alloc_init", "contracts/axl_alloc_init.json"),
    ("axl_arena_init", "src/core/foundation.c", "axl_arena_init", "contracts/axl_arena_init.json"),
    ("axl_arena_free", "src/core/foundation.c", "axl_arena_free", "contracts/axl_arena_free.json"),
    ("axl_map_file", "src/core/foundation.c", "axl_map_file", "contracts/axl_map_file.json"),
    ("axl_unmap", "src/core/foundation.c", "axl_unmap", "contracts/axl_unmap.json"),
    ("vec_push", "src/core/json.c", "vec_push", "contracts/vec_push.json"),
    ("vec_finish", "src/core/json.c", "vec_finish", "contracts/vec_finish.json"),
    ("parse_array", "src/core/json.c", "parse_array", "contracts/parse_array.json"),
    ("parse_object", "src/core/json.c", "parse_object", "contracts/parse_object.json"),
    ("axl_json_parse", "src/core/json.c", "axl_json_parse", "contracts/axl_json_parse.json"),
    ("axl_safetensors_parse", "src/model/safetensors.c", "axl_safetensors_parse", "contracts/axl_safetensors_parse.json"),
    ("axl_model_free", "src/model/model.c", "axl_model_free", "contracts/axl_model_free.json"),
    ("axl_model_load", "src/model/model.c", "axl_model_load", "contracts/axl_model_load.json"),
]

def sha(p): return hashlib.sha256(Path(p).read_bytes()).hexdigest()

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--crust-build", type=Path, required=True)
    ap.add_argument("--axl", type=Path, required=True)
    ap.add_argument("--lean", type=Path, required=True)
    ap.add_argument("--sdk", type=Path, required=True)
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--only", nargs="*")
    ap.add_argument("--extra", nargs=4, action="append", default=[], metavar=("ID","SOURCE","FUNCTION","CONTRACT"),
                    help="additional attempt; SOURCE is absolute or relative to --axl")
    a = ap.parse_args()
    a.out.mkdir(parents=True, exist_ok=True)
    driver = a.crust_build / "src/contracts/crust-contracts"
    attempts = [x for x in ATTEMPTS if not a.only or x[0] in a.only] + [tuple(e) for e in a.extra]
    summary = []
    for ident, source, function, contract in attempts:
        src = Path(source) if Path(source).is_absolute() else a.axl / source
        cmd = [str(driver), "--source", str(src), "--admit-function", function,
               "--contracts", str((HERE / contract) if not Path(contract).is_absolute() else contract),
               "--lean", str(a.lean),
               "-I", str(a.axl / "include"), "-I", str(a.axl / "src/core"),
               "-I", str(a.axl / "src/model"), "-I", str(a.axl / "src/engine"),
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
