#!/usr/bin/env python3
"""Fetch, convert and check the pinned models; generate golden fixtures (development tool only).

Downloads each model in tools/models.json at its pinned revision, checks the
source files' SHA-256, converts them with tools/convert.py, checks that the
artefacts are byte for byte the recorded ones, and removes the downloads. With
--golden, also generates the golden fixtures with tools/golden.py and
tools/golden_rerank.py from the converted artefacts.

  fetch_models.py --artefacts DIR [--golden DIR] [--cases NAME ...] [--threads N]

DIR/bge-m3 and DIR/bge-reranker-v2-m3 are what XLM_ARTEFACTS expects; the
golden directory is what XLM_GOLDEN expects. Needs tools/requirements-models.txt.
"""

import argparse
import hashlib
import json
import shutil
import subprocess
import sys
from pathlib import Path

TOOLS = Path(__file__).resolve().parent


def sha256(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def check(directory, expected, what):
    for name, digest in expected.items():
        got = sha256(directory / name)
        if got != digest:
            sys.exit(f"{what} {name}: sha256 {got}, expected {digest}")
        print(f"  {what} {name}: ok", flush=True)


def run(*args):
    print("+", " ".join(str(a) for a in args), flush=True)
    subprocess.run([sys.executable, *map(str, args)], check=True)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--artefacts", type=Path, required=True)
    ap.add_argument("--golden", type=Path)
    ap.add_argument("--cases", nargs="+", help="bge-m3 golden cases (default: all of tools/golden.py's)")
    ap.add_argument("--threads", type=int, default=4)
    ap.add_argument("--downloads", type=Path, help="scratch directory for the downloads (default: under --artefacts)")
    a = ap.parse_args()

    pins = json.loads((TOOLS / "models.json").read_text())["models"]
    downloads = a.downloads or a.artefacts / ".downloads"
    for model, pin in pins.items():
        out = a.artefacts / model
        if out.is_dir() and all((out / n).is_file() for n in pin["artefact"]):
            print(f"{model}: present, checking", flush=True)
            check(out, pin["artefact"], "artefact")
            continue
        print(f"{model}: {pin['repo']} at {pin['revision']}", flush=True)
        from huggingface_hub import snapshot_download

        src = downloads / model
        snapshot_download(pin["repo"], revision=pin["revision"], allow_patterns=list(pin["source"]),
                          local_dir=src)
        check(src, pin["source"], "source")
        run(TOOLS / "convert.py", "--model", model, "--source", src, "--out", out, "--revision", pin["revision"])
        check(out, pin["artefact"], "artefact")
        shutil.rmtree(src)
    if downloads.exists():
        shutil.rmtree(downloads)

    if a.golden:
        cases = ["--case", *a.cases] if a.cases else []
        run(TOOLS / "golden.py", "--artefact", a.artefacts / "bge-m3", "--out", a.golden / "bge-m3",
            "--threads", a.threads, *cases)
        run(TOOLS / "golden_rerank.py", "--artefact", a.artefacts / "bge-reranker-v2-m3",
            "--out", a.golden / "bge-reranker-v2-m3")


if __name__ == "__main__":
    main()
