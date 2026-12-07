#!/usr/bin/env python3
"""Exported-symbol contract (make abi-check).

Usage: check_exports.py --os OS HEADER EXPORTS STATIC [SHARED]

- EXPORTS (config/axl.exports) lists exactly the AXL_API functions in HEADER;
- the shared library exports exactly EXPORTS (no internal symbol leaks);
- every external symbol the static archive defines is in the axl_ namespace.
"""
import re
import subprocess
import sys


def header_api(path):
    text = re.sub(r"/\*.*?\*/", "", open(path, encoding="utf-8").read(), flags=re.S)
    return set(re.findall(r"AXL_API\b[^;]*?\b(axl_\w+)\s*\(", text, re.S))


def listed(path):
    with open(path, encoding="utf-8") as f:
        return {l.strip() for l in f if l.strip() and not l.startswith("#")}


def nm(args, os_name):
    out = subprocess.run(["nm", *args], check=True, capture_output=True, text=True).stdout
    names = set()
    for line in out.splitlines():
        parts = line.split()
        if len(parts) < 2 or parts[-2] in ("U", "w", "v") or line.endswith(":"):
            continue
        name = parts[-1].split("@")[0]
        if os_name == "darwin" and name.startswith("_"):
            name = name[1:]
        names.add(name)
    return names


def main():
    argv = sys.argv[1:]
    if len(argv) < 5 or argv[0] != "--os":
        sys.exit(__doc__)
    os_name, header, exports, static, *shared = argv[1:]
    errors = []
    api, exp = header_api(header), listed(exports)
    for s in sorted(api - exp):
        errors.append(f"{s}: AXL_API in {header} but missing from {exports}")
    for s in sorted(exp - api):
        errors.append(f"{s}: in {exports} but not AXL_API in {header}")

    if os_name == "darwin":
        static_syms = nm(["-g", "-U", static], os_name)
    else:
        static_syms = nm(["-g", "--defined-only", static], os_name)
    for s in sorted(x for x in static_syms if not x.startswith("axl_")):
        errors.append(f"{s}: defined by {static} outside the axl_ namespace")

    if shared and shared[0]:
        if os_name == "darwin":
            dyn = nm(["-g", "-U", shared[0]], os_name)
        else:
            dyn = nm(["-D", "--defined-only", shared[0]], os_name) - {"AXL_1"}
        for s in sorted(dyn - exp):
            errors.append(f"{s}: exported by {shared[0]} but not in {exports}")
        for s in sorted(exp - dyn):
            errors.append(f"{s}: in {exports} but not exported by {shared[0]}")

    if errors:
        print("Export check failed:\n" + "\n".join("  " + e for e in errors))
        sys.exit(1)
    print(f"Exports match: {len(exp)} AXL_API functions; static archive in the axl_ namespace"
          + (f"; {shared[0]} exports exactly the list" if shared and shared[0] else ""))


if __name__ == "__main__":
    main()
