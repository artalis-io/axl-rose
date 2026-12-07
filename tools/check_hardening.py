#!/usr/bin/env python3
"""ELF hardening of the shipped binaries (make harden-check, Linux).

Checks the artefacts themselves, independent of compiler defaults: full RELRO
(GNU_RELRO + BIND_NOW), non-executable stack, stack protector referenced,
fortified libc calls present where the binary uses them, PIE executables, and
the versioned SONAME on the shared library. Adapted from Inkleberry Finn's
tools/check_hardening.py.
"""
import subprocess
import sys
from pathlib import Path


def run(*args):
    return subprocess.run(args, check=True, capture_output=True, text=True).stdout


def check(path):
    p = Path(path)
    problems = []
    headers = run("readelf", "-W", "-l", str(p))
    dynamic = run("readelf", "-W", "-d", str(p))
    undefined = run("nm", "-D", "-u", str(p))
    if "GNU_RELRO" not in headers:
        problems.append("no GNU_RELRO segment")
    stack = [l for l in headers.splitlines() if "GNU_STACK" in l]
    if not stack or "RWE" in stack[0]:
        problems.append("executable or missing GNU_STACK")
    if "BIND_NOW" not in dynamic and not any("FLAGS_1" in l and "NOW" in l for l in dynamic.splitlines()):
        problems.append("no BIND_NOW")
    if "__stack_chk_fail" not in undefined:
        problems.append("no stack protector (__stack_chk_fail not referenced)")
    if "_chk" not in undefined.replace("__stack_chk_fail", ""):
        problems.append("no fortified libc calls (_FORTIFY_SOURCE)")
    if "(SONAME)" in dynamic:
        if "[libaxl.so.1]" not in dynamic:
            problems.append("SONAME is not libaxl.so.1")
    else:
        elf = run("readelf", "-W", "-h", str(p))
        if not any("Type:" in l and "DYN" in l for l in elf.splitlines()):
            problems.append("executable is not PIE")
    return problems


def main():
    if len(sys.argv) < 2:
        sys.exit(__doc__)
    failed = False
    for path in sys.argv[1:]:
        problems = check(path)
        status = "ok" if not problems else "; ".join(problems)
        print(f"{path}: {status}")
        failed |= bool(problems)
    if failed:
        sys.exit(1)
    print("Hardening: full RELRO, NX stack, stack protector, FORTIFY, PIE, SONAME libaxl.so.1")


if __name__ == "__main__":
    main()
