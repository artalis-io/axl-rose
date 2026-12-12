#!/usr/bin/env python3
"""Source boundary checks for Axl Rose (development tool; standard library only).

  lint.py [--root DIR]

Checks, on C/CUDA code with comments and string literals removed:
- library (src/): no process termination, assertions or shell commands; no
  environment reads; no stdio (errors go through axl_fail and the log
  callback); allocation only through the injected allocator (src/core/foundation.c
  owns the C library calls); no mutable file-scope state (statics must be
  const; the thread-local error text is the one exception);
- canonical numerics: no fma calls or FMA intrinsics outside the opt-in FMA
  tiers (src/engine/kernels_linear.c);
- include/axl.h: self-contained, no private headers;
- examples/: public header and the C library only;
- cli/: public header, cli_util.h and src/core utilities (internal.h); no
  engine or model internals;
- generated files carry their GENERATED banner.
Exit status 1 with one line per violation. --self-test plants each library
violation in a scratch file and requires the rule to report it (2026-12-12
axis audit: the patterns had missed most of them).
"""

import argparse
import re
import sys
from pathlib import Path

TOKEN = re.compile(r'/\*.*?\*/|//[^\n]*|"(?:\\.|[^"\\\n])*"|\'(?:\\.|[^\'\\\n])*\'|[^/"\']+|/', re.S)


def code_only(text):
    """Comments and literals become spaces (newlines kept for line numbers)."""
    out = []
    for t in TOKEN.findall(text):
        if t.startswith(("/*", "//", '"', "'")):
            out.append(re.sub(r"[^\n]", " ", t))
        else:
            out.append(t)
    return "".join(out)


def scan(path, rel, pattern, message, errors, text=None):
    code = code_only(path.read_text() if text is None else text)
    for m in re.finditer(pattern, code, re.M):
        line = code.count("\n", 0, m.start()) + 1
        errors.append(f"{rel}:{line}: {message} ({m.group(0).strip()})")


# Library rules: (pattern, message, files exempt).
LIBRARY_RULES = [
    (r"\b(exit|_Exit|quick_exit|abort|assert|system|popen|getenv|secure_getenv|_wgetenv|_dupenv_s)\s*\(",
     "library code must return errors, not terminate, run commands or read the environment", ()),
    (r"\b(v?f?printf|puts|putchar|perror|fputs|fputc|putc|fwrite|fflush|fopen|freopen)\s*\(",
     "library code must not use stdio", ()),
    (r"(?<![\w.>])(malloc|calloc|realloc|free|strdup|strndup|aligned_alloc|posix_memalign)\s*\(",
     "allocate through the injected allocator (axl_malloc/axl_free)", ("src/core/foundation.c",)),
    (r"\b(fmaf?|vfmaq?_f32|vfmsq?_f32|vfmaq?_lane_f32|_mm(256|512)?_fn?m(add|sub)_p[sd])\s*\(",
     "fused multiply-add outside the opt-in FMA tiers", ("src/engine/kernels_linear.c",)),
    # A file-scope static that is not const and not a function (the last
    # character before '=' or ';' comes without an opening parenthesis).
    (r"^static\s+(?!const\b|inline\b)(?![^;=(]*\blast_error\b)[^;=(]*[;=]",
     "no mutable file-scope state (make it const)", ()),
]

# One planted violation per rule and variant; each must be reported.
PLANTED = [
    "void f(void) { exit(1); }", "void f(void) { abort(); }", "void f(void) { assert(0); }",
    "const char *f(void) { return getenv(\"X\"); }",
    "const char *f(void) { return secure_getenv(\"X\"); }",
    "void f(void) { printf(\"x\"); }", "void f(void) { fprintf(stderr, \"x\"); }",
    "void f(void) { fputs(\"x\", stderr); }", "void f(void) { fwrite(\"x\", 1, 1, stdout); }",
    "void f(void) { vfprintf(stderr, \"x\", 0); }", "void f(void) { fflush(stdout); }",
    "void *f(void) { return malloc(1); }", "char *f(void) { return strdup(\"x\"); }",
    "float f(float a) { return fmaf(a, a, a); }",
    "void f(void) { v = vfmaq_f32(v, v, v); }", "void f(void) { v = _mm256_fmadd_ps(v, v, v); }",
    "static int counter;", "static float table[4] = {0};", "static struct s *head = NULL;",
]


def library_errors(rel, text):
    errors = []
    for pattern, message, exempt in LIBRARY_RULES:
        if rel not in exempt:
            scan(None, rel, pattern, message, errors, text)
    return errors


def self_test():
    missed = [p for p in PLANTED if not library_errors("src/planted.c", p + "\n")]
    clean = ["static const int k = 1;", "static inline int f(void) { return 0; }",
             "static int f(void);", "static int g(int a) { return a; }",
             "static AXL_THREAD_LOCAL char last_error[512];",
             "int f(void) { return snprintf(b, 1, \"x\"); }",
             "void f(fenv_t *e) { fegetenv(e); }"]
    wrong = [p for p in clean if library_errors("src/planted.c", p + "\n")]
    for p in missed:
        print(f"lint self-test: not reported: {p}")
    for p in wrong:
        print(f"lint self-test: wrongly reported: {p}")
    if missed or wrong:
        sys.exit(1)
    print(f"lint self-test: {len(PLANTED)} planted violations reported, {len(clean)} clean lines passed")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--root", type=Path, default=Path(__file__).resolve().parents[1])
    ap.add_argument("--self-test", action="store_true")
    args = ap.parse_args()
    if args.self_test:
        return self_test()
    root = args.root
    errors = []
    lib = sorted(p for p in (root / "src").rglob("*") if p.suffix in (".c", ".h", ".cu"))
    if not any(p.suffix == ".c" for p in lib):
        sys.exit("lint: no library sources found")
    for p in lib:
        rel = p.relative_to(root).as_posix()
        errors += library_errors(rel, p.read_text())

    header = root / "include/axl.h"
    for m in re.finditer(r'#\s*include\s*[<"]([^>"]+)[>"]', header.read_text()):
        if m.group(1) not in ("stddef.h", "stdint.h", "stdbool.h"):
            errors.append(f"include/axl.h: public header includes {m.group(1)}")

    std = re.compile(r"[a-z0-9_]+\.h$")
    for d, allowed in (("examples", {"axl.h"}), ("cli", {"axl.h", "internal.h", "cli_util.h"})):
        for p in sorted((root / d).glob("*.c")):
            for m in re.finditer(r'#\s*include\s*([<"])([^>"]+)[>"]', p.read_text()):
                name = m.group(2)
                if m.group(1) == "<" and std.match(name):
                    continue
                if name not in allowed:
                    errors.append(f"{d}/{p.name}: includes {name}; allowed: {', '.join(sorted(allowed))}")

    gen = root / "src/model/grapheme_tables.h"
    if "GENERATED by tools/gen_grapheme_tables.py" not in gen.read_text()[:200]:
        errors.append("src/model/grapheme_tables.h: missing GENERATED banner")

    for e in errors:
        print(e)
    if errors:
        sys.exit(1)
    print(f"lint: {len(lib)} library files, boundaries passed")


if __name__ == "__main__":
    main()
