#!/usr/bin/env python3
"""Source package policy (make dist).

Usage: package_policy.py TARBALL PREFIX

The package holds only allowlisted top-level entries under PREFIX/, the
required release files, no model weights, artefacts, fixtures from model
runs, build outputs or local settings (fuzz seeds up to 64 KiB excepted), no file over 1 MiB, and no links or
absolute or parent paths.
"""
import sys
import tarfile

ALLOWED_TOP = {
    ".clang-format", ".gitattributes", ".gitignore", "AGENTS.md", "LICENSE", "NOTICE",
    "README.md", "THIRD_PARTY.md", "VERSION", "Makefile", "compile_flags.txt",
    "cli", "config", "docs", "examples", "formal", "fuzz", "include", "mk", "src", "test", "tools",
}
REQUIRED = {
    "LICENSE", "NOTICE", "THIRD_PARTY.md", "README.md", "VERSION", "Makefile",
    "include/axl.h", "config/sources.mk", "config/axl.exports", "config/axl.pc.in",
    "test/fixtures/abi-1.json",
}
FORBIDDEN_SUFFIXES = (
    ".safetensors", ".bin", ".pt", ".pth", ".onnx", ".gguf", ".npy", ".npz", ".pkl",
    ".o", ".a", ".so", ".dylib", ".dll", ".exe",
)
FORBIDDEN_PARTS = {"build", "build-asan", "build-tsan", "build-fuzz", "build-mingw",
                   "__pycache__", "artefacts", "golden", ".claude", ".github"}
MAX_BYTES = 1 << 20
SEED_BYTES = 64 << 10  # fuzz seeds may use model file types, but stay tiny


def main():
    if len(sys.argv) != 3:
        sys.exit(__doc__)
    path, prefix = sys.argv[1], sys.argv[2]
    errors, names = [], set()
    with tarfile.open(path, "r:gz") as tar:
        for m in tar.getmembers():
            if m.name.startswith("pax_global_header"):
                continue
            if m.name.startswith("/") or ".." in m.name.split("/"):
                errors.append(f"{m.name}: unsafe path")
                continue
            head, _, rel = m.name.partition("/")
            if head != prefix:
                errors.append(f"{m.name}: outside {prefix}/")
                continue
            if not rel:
                continue
            rel = rel.rstrip("/")
            names.add(rel)
            parts = rel.split("/")
            if parts[0] not in ALLOWED_TOP:
                errors.append(f"{rel}: top-level entry not in the allowlist")
            if m.issym() or m.islnk():
                errors.append(f"{rel}: link")
            if FORBIDDEN_PARTS & set(parts) or rel.endswith("settings.local.json"):
                errors.append(f"{rel}: forbidden path")
            seed = rel.startswith("fuzz/corpus/") and m.size <= SEED_BYTES
            if m.isfile() and rel.endswith(FORBIDDEN_SUFFIXES) and not seed:
                errors.append(f"{rel}: forbidden file type")
            if m.isfile() and m.size > MAX_BYTES:
                errors.append(f"{rel}: {m.size} bytes (limit {MAX_BYTES})")
    for r in sorted(REQUIRED - names):
        errors.append(f"{r}: required file missing")
    if errors:
        print("Package policy failed:\n" + "\n".join("  " + e for e in errors))
        sys.exit(1)
    print(f"Package policy: {path} ({len(names)} entries) OK")


if __name__ == "__main__":
    main()
