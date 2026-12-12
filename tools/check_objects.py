#!/usr/bin/env python3
"""Boundary checks on the built library (make objects-check; Linux, GNU binutils).

  check_objects.py LIBAXL.a [--self-test]

Mechanical versions of two separations the axis audits otherwise proved by
hand (2026-12-12):
- no mutable state: the only writable data symbol is the thread-local error
  text (last_error); everything else the library defines is code or const;
- canonical numerics: fused multiply-add instructions appear only in the
  opt-in FMA tiers (functions whose names contain "_fma").
--self-test assembles a tiny object with each violation and requires both
checks to report it. Standard library only.
"""
import re
import subprocess
import sys
import tempfile
from pathlib import Path

FMA = re.compile(r"\s(v?fn?m(add|sub)\w*|fml[as]|vfn?m(add|sub)\w*)\s", re.I)
FUNC = re.compile(r"^[0-9a-f]+ <([^>]+)>:$")


SYMBOL = re.compile(r"^[0-9a-f]+ (.{7}) (\S+)\s+[0-9a-f]+\s+(?:\.hidden\s+)?(\S+)$")


def writable(lib):
    """Data objects in writable sections (.data, .bss; not .data.rel.ro, which
    holds const tables of pointers in position-independent code)."""
    out = subprocess.run(["objdump", "-t", lib], capture_output=True, text=True,
                         check=True).stdout
    bad, member = [], lib
    for line in out.splitlines():
        if "file format" in line:
            member = line.split(":")[0]
        m = SYMBOL.match(line)
        if not m:
            continue
        flags, section, name = m.groups()
        if "O" not in flags or name == "last_error":
            continue
        if section.startswith((".data", ".bss")) and not section.startswith(".data.rel.ro"):
            bad.append(f"{member} {name} ({section})")
    return bad


def fma_outside(lib):
    out = subprocess.run(["objdump", "-d", "--no-show-raw-insn", lib], capture_output=True,
                         text=True, check=True).stdout
    bad, func, count = {}, None, 0
    for line in out.splitlines():
        m = FUNC.match(line)
        if m:
            func = m.group(1)
            continue
        if func and FMA.search(line + " "):
            count += 1
            if "_fma" not in func:
                bad[func] = bad.get(func, 0) + 1
    return bad, count


def report(lib):
    errors = [f"writable data symbol: {s}" for s in writable(lib)]
    bad, count = fma_outside(lib)
    errors += [f"FMA outside the opt-in tiers: {f} ({n})" for f, n in sorted(bad.items())]
    return errors, count


def self_test():
    src = (
        "int counter;\n"
        "static float table[4] = {1, 2, 3, 4};\n"
        "float table_get(int i) { return table[i]; }\n"
        "float fused(float a, float b, float c) { return __builtin_fmaf(a, b, c); }\n"
    )
    with tempfile.TemporaryDirectory() as d:
        c, o = Path(d) / "planted.c", Path(d) / "planted.o"
        c.write_text(src)
        subprocess.run(["cc", "-O2", "-c", "-mfma" if is_x86() else "-O2", str(c), "-o", str(o)],
                       check=True)
        errors, _ = report(str(o))
    want = ["counter", "table", "fused"]
    missed = [w for w in want if not any(w in e for e in errors)]
    for w in missed:
        print(f"check_objects self-test: {w} not reported")
    if missed:
        sys.exit(1)
    print(f"check_objects self-test: {len(want)} planted violations reported")


def is_x86():
    import platform
    return platform.machine().lower() in ("x86_64", "amd64", "i686")


def main():
    if len(sys.argv) == 2 and sys.argv[1] == "--self-test":
        return self_test()
    if len(sys.argv) != 2:
        sys.exit(__doc__)
    errors, count = report(sys.argv[1])
    for e in errors:
        print(e)
    if errors:
        sys.exit(1)
    print(f"check_objects: no writable data but last_error; {count} FMA instructions, "
          "all in the opt-in tiers")


if __name__ == "__main__":
    main()
