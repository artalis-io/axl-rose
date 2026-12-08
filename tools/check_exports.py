#!/usr/bin/env python3
"""Exported-symbol contract (make abi-check).

Usage: check_exports.py --os OS HEADER EXPORTS STATIC [SHARED]

- EXPORTS (config/axl.exports) lists exactly the AXL_API functions in HEADER;
- the shared library exports exactly EXPORTS (no internal symbol leaks);
- every external symbol the static archive defines is in the axl_ namespace.

On Windows the shared library is a DLL, whose export table is read from the
PE file directly; MSVC and clang-cl objects also define COMDAT/selectany
symbols that the C runtime headers and the compiler inject (listed below).
"""
import re
import struct
import subprocess
import sys

# Injected by the Universal CRT headers (inline stdio and fabsf, fenv.h's
# default environment) and by MSVC intrinsics; selectany, folded by the linker.
# The check still fails on any other non-axl_ symbol.
WINDOWS_CRT_INLINE = {"snprintf", "vsnprintf", "fabsf", "__local_stdio_printf_options",
                      "_Fenv1", "__isa_available_default"}


def windows_injected(name):
    # '?'-decorated (MSVC string literals, CRT statics) and '.'-prefixed names
    # (MinGW .refptr. indirection stubs) are never C identifiers;
    # __real@/__xmm@/__ymm@ are floating-point constant pools.
    return (name.startswith(("?", ".", "__real@", "__xmm@", "__ymm@"))
            or name in WINDOWS_CRT_INLINE)


def pe_exports(path):
    """Names in the export table of a PE (DLL) file."""
    data = open(path, "rb").read()
    pe = struct.unpack_from("<I", data, 0x3C)[0]
    if data[pe:pe + 4] != b"PE\0\0":
        sys.exit(f"{path}: not a PE file")
    sections, opt_size = struct.unpack_from("<H", data, pe + 6)[0], struct.unpack_from("<H", data, pe + 20)[0]
    opt = pe + 24
    magic = struct.unpack_from("<H", data, opt)[0]
    dirs = opt + (112 if magic == 0x20B else 96)
    export_rva = struct.unpack_from("<I", data, dirs)[0]
    table = [struct.unpack_from("<IIII", data, opt + opt_size + 40 * i + 8) for i in range(sections)]

    def offset(rva):
        for vsize, va, raw_size, raw in table:
            if va <= rva < va + max(vsize, raw_size):
                return rva - va + raw
        sys.exit(f"{path}: RVA {rva:#x} outside every section")

    if not export_rva:
        return set()
    e = offset(export_rva)
    count, names_rva = struct.unpack_from("<I", data, e + 24)[0], struct.unpack_from("<I", data, e + 32)[0]
    names = set()
    for i in range(count):
        at = offset(struct.unpack_from("<I", data, offset(names_rva) + 4 * i)[0])
        names.add(data[at:data.index(b"\0", at)].decode())
    return names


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
        name = parts[-1] if os_name == "windows" else parts[-1].split("@")[0]  # ELF versions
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
    if os_name == "windows":
        static_syms = {x for x in static_syms if not windows_injected(x)}
    for s in sorted(x for x in static_syms if not x.startswith("axl_")):
        errors.append(f"{s}: defined by {static} outside the axl_ namespace")

    if shared and shared[0]:
        if os_name == "darwin":
            dyn = nm(["-g", "-U", shared[0]], os_name)
        elif os_name == "windows":
            dyn = pe_exports(shared[0])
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
