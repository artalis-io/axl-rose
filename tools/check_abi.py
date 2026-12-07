#!/usr/bin/env python3
"""Compare the public ABI probe output with the committed fixture (make abi-check).

Usage: check_abi.py FIXTURE CURRENT [HEADER]

Fails on any layout or value difference, and when the header declares a
public struct member or constant that the probe (test/abi_contract.c) does
not cover, so a new field cannot slip past the fixture.
"""
import json
import re
import sys


def covered_by_header(header):
    text = open(header, encoding="utf-8").read()
    text = re.sub(r"/\*.*?\*/", "", text, flags=re.S)
    keys = set()
    for body, name in re.findall(r"typedef struct\s*\{(.*?)\}\s*(axl_\w+)\s*;", text, re.S):
        keys.add(f"sizeof {name}")
        for decl in body.split(";"):
            decl = decl.strip()
            if not decl:
                continue
            fn = re.search(r"\(\s*\*\s*(\w+)\s*\)", decl)
            member = fn.group(1) if fn else re.findall(r"(\w+)\s*(?:\[[^]]*\])?$", decl)[0]
            keys.add(f"offsetof {name}.{member}")
    keys.update(re.findall(r"\b(AXL_[A-Z0-9_]+)\s*=", text))
    keys.update(m for m in re.findall(r"#define\s+(AXL_[A-Z0-9_]+)\s+\S", text)
                if not m.endswith("_INIT") and m not in ("AXL_API", "AXL_ROSE_H"))
    return keys


def main():
    if len(sys.argv) not in (3, 4):
        sys.exit(__doc__)
    fixture = json.load(open(sys.argv[1], encoding="utf-8"))
    current = json.load(open(sys.argv[2], encoding="utf-8"))
    errors = []
    for key in sorted(set(fixture) | set(current)):
        if fixture.get(key) != current.get(key):
            errors.append(f"{key}: fixture {fixture.get(key)}, built {current.get(key)}")
    header = sys.argv[3] if len(sys.argv) == 4 else "include/axl.h"
    for key in sorted(covered_by_header(header) - set(current)):
        errors.append(f"{key}: declared in {header} but not probed by test/abi_contract.c")
    if errors:
        print("ABI check failed (an intended change needs a new fixture and API version):")
        print("\n".join("  " + e for e in errors))
        sys.exit(1)
    print(f"ABI matches {sys.argv[1]} ({len(current)} layouts and values)")


if __name__ == "__main__":
    main()
