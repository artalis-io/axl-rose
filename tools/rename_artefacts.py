#!/usr/bin/env python3
"""Migrate artefacts converted before the rename (Axl Rose -> Xlm Rose).

  rename_artefacts.py ARTEFACT_DIR...

An artefact directory from the old converter holds axl-manifest.json and a
model.safetensors whose __metadata__ format is "axl-rose-artefact/1". The new
format string has the same length, so the header is patched in place and the
file stays byte-identical to what tools/convert.py now writes. The manifest
gets the new format and the new SHA-256 and is renamed to xlm-manifest.json.
The result is checked against tools/models.json. Standard library only.
"""
import hashlib
import json
import struct
import sys
from pathlib import Path

OLD, NEW = b"axl-rose-artefact/1", b"xlm-rose-artefact/1"
PINS = Path(__file__).with_name("models.json")


def sha256(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for block in iter(lambda: f.read(1 << 20), b""):
            h.update(block)
    return h.hexdigest()


def migrate(directory):
    old_manifest, new_manifest = directory / "axl-manifest.json", directory / "xlm-manifest.json"
    if new_manifest.exists() and not old_manifest.exists():
        print(f"{directory}: already migrated")
        return
    manifest = json.loads(old_manifest.read_text())
    if manifest.get("format") != OLD.decode():
        sys.exit(f"{old_manifest}: format {manifest.get('format')!r}, expected {OLD.decode()!r}")
    weights = directory / "model.safetensors"
    if sha256(weights) != manifest["files"]["model.safetensors"]:
        sys.exit(f"{weights}: does not match {old_manifest}")
    with open(weights, "rb") as f:
        (length,) = struct.unpack("<Q", f.read(8))
        header = f.read(length)
        if header.count(OLD) != 1:
            sys.exit(f"{weights}: expected one {OLD.decode()!r} in the header")
        patched = header.replace(OLD, NEW)
        h = hashlib.sha256(struct.pack("<Q", length) + patched)
        for block in iter(lambda: f.read(1 << 20), b""):
            h.update(block)
    digest = h.hexdigest()
    pinned = json.loads(PINS.read_text())["models"].get(manifest["model"], {})
    want = pinned.get("artefact", {}).get("model.safetensors")
    if want and digest != want:
        sys.exit(f"{weights}: would become sha256 {digest}, tools/models.json pins {want}")
    with open(weights, "r+b") as f:
        f.seek(8)
        f.write(patched)
    if sha256(weights) != digest:
        sys.exit(f"{weights}: sha256 after patching differs from {digest}")
    manifest["format"] = NEW.decode()
    manifest["files"]["model.safetensors"] = digest
    new_manifest.write_text(json.dumps(manifest, indent=2) + "\n")
    old_manifest.unlink()
    print(f"{directory}: migrated, model.safetensors {digest}")


def main():
    if len(sys.argv) < 2:
        sys.exit(__doc__)
    for d in sys.argv[1:]:
        migrate(Path(d))


if __name__ == "__main__":
    main()
