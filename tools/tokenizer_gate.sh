#!/bin/sh
# Tokenizer qualification gate (development tool).
#
#   tools/tokenizer_gate.sh ARTEFACTS REFS [PYTHON]
#
# REFS holds corpus/ (tools/build_tokenizer_corpus.py) and, per model, the
# Hugging Face references written by tools/tokenizer_reference.py
# (REFS/<model>/<suite>.jsonl and .summary.json). Runs build/test_tokenizer
# --refs on every file for both models, writes REFS/results.jsonl and
# REFS/refs-manifest.json (SHA-256 of every corpus and reference file plus
# the reference summaries), and exits non-zero if any id comparison fails.
set -eu
ART=$1
REFS=$2
PY=${3:-python3}
BIN=${BIN:-build/test_tokenizer}
status=0
: > "$REFS/results.jsonl"
for m in bge-m3 bge-reranker-v2-m3; do
    for f in "$REFS/$m"/*.jsonl; do
        if ! "$BIN" --refs "$ART/$m" "$f" --offset-diffs "$REFS/$m/$(basename "$f" .jsonl).offset-diffs" \
            --max-report 10 >> "$REFS/results.jsonl"; then
            status=1
        fi
    done
done
"$PY" -I - "$REFS" <<'EOF'
import hashlib, json, sys
from pathlib import Path
refs = Path(sys.argv[1])
def sha(p):
    h = hashlib.sha256()
    with open(p, "rb") as f:
        for c in iter(lambda: f.read(1 << 20), b""):
            h.update(c)
    return h.hexdigest()
man = {"corpus": json.loads((refs / "corpus/corpus-manifest.json").read_text()), "models": {}}
for m in ("bge-m3", "bge-reranker-v2-m3"):
    d = refs / m
    man["models"][m] = {p.stem: {"refs_sha256": sha(p), "summary": json.loads((d / (p.stem + ".summary.json")).read_text())}
                        for p in sorted(d.glob("*.jsonl"))}
(refs / "refs-manifest.json").write_text(json.dumps(man, indent=1) + "\n")
EOF
cat "$REFS/results.jsonl"
exit $status
