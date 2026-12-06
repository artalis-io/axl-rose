#!/usr/bin/env python3
"""Generate src/model/grapheme_tables.h from unicode-segmentation's tables.rs.

DEVELOPMENT TOOL ONLY. Usage:

  gen_grapheme_tables.py <crate>/src/tables.rs [OUTPUT]

The crate version is read from <crate>/Cargo.toml. OUTPUT defaults to stdout.
The output is deterministic: the same tables.rs always yields the same bytes.

The generated header holds exactly the data grapheme.c consults:
  - axl_gcb_ranges: the crate's grapheme_cat_table (sorted, disjoint ranges;
    code points not covered are GC_Any, as in the crate's lookup)
  - axl_incb_extend_ranges: derived_property::InCB_Extend_table
  - axl_incb_linkers: the code points matched by is_incb_linker
Extended_Pictographic and InCB=Consonant are categories inside the grapheme
table in this crate, so they need no separate tables.

Self-checks (the script fails rather than emitting a header if any is false):
  - ranges are sorted and disjoint;
  - the crate's two-level lookup (grapheme_cat_lookup + slice binary search)
    gives the same category as a full-table binary search for every scalar
    value, so grapheme.c may search the whole table;
  - the crate's ASCII fast path agrees with the table for U+0000..U+007E;
  - every InCB=Extend and InCB=Linker code point has category Extend or ZWJ
    (grapheme.c relies on this to start segmentation at a known boundary).
"""
import bisect
import hashlib
import os
import re
import sys

CATS = [
    "Any", "CR", "Control", "Extend", "Extended_Pictographic", "InCB_Consonant", "L", "LF",
    "LV", "LVT", "Prepend", "Regional_Indicator", "SpacingMark", "T", "V", "ZWJ",
]


def fail(msg):
    sys.exit("gen_grapheme_tables: " + msg)


def block(src, name):
    m = re.search(r"const %s: &\[[^\]]*\] = &\[(.*?)\];" % re.escape(name), src, re.S)
    if not m:
        fail("table %s not found" % name)
    return m.group(1)


def main():
    if len(sys.argv) not in (2, 3):
        fail("usage: gen_grapheme_tables.py <crate>/src/tables.rs [OUTPUT]")
    path = sys.argv[1]
    with open(path, "rb") as f:
        raw = f.read()
    sha = hashlib.sha256(raw).hexdigest()
    src = raw.decode("utf-8")

    cargo = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(path))), "Cargo.toml")
    with open(cargo, encoding="utf-8") as f:
        ctoml = f.read()
    m = re.search(r'^\[package\][^\[]*?^name = "([^"]+)"', ctoml, re.S | re.M)
    if not m or m.group(1) != "unicode-segmentation":
        fail("Cargo.toml is not unicode-segmentation's")
    m = re.search(r'^\[package\][^\[]*?^version = "([^"]+)"', ctoml, re.S | re.M)
    if not m:
        fail("crate version not found")
    crate_version = m.group(1)

    m = re.search(r"pub const UNICODE_VERSION: \(u64, u64, u64\) = \((\d+), (\d+), (\d+)\);", src)
    if not m:
        fail("UNICODE_VERSION not found")
    uver = ".".join(m.groups())

    m = re.search(r"pub enum GraphemeCat \{(.*?)\}", src, re.S)
    enum = re.findall(r"GC_(\w+)", m.group(1)) if m else []
    if enum != CATS:
        fail("GraphemeCat enum differs from the expected set: %r" % enum)

    gcb = [(int(a, 16), int(b, 16), CATS.index(c)) for a, b, c in re.findall(
        r"\('\\u\{([0-9a-f]+)\}',\s*'\\u\{([0-9a-f]+)\}',\s*GC_(\w+)\)",
        block(src, "grapheme_cat_table"))]
    incb_ext = [(int(a, 16), int(b, 16)) for a, b in re.findall(
        r"\('\\u\{([0-9a-f]+)\}',\s*'\\u\{([0-9a-f]+)\}'\)", block(src, "InCB_Extend_table"))]
    m = re.search(r"pub fn is_incb_linker\(c: char\) -> bool \{\s*matches!\(c,(.*?)\)\s*\}", src, re.S)
    if not m:
        fail("is_incb_linker not found")
    linkers = sorted(int(x, 16) for x in re.findall(r"'\\u\{([0-9A-Fa-f]+)\}'", m.group(1)))
    lookup = [int(x) for x in re.findall(r"\d+", block(src, "grapheme_cat_lookup"))]
    m = re.search(r"let lookup_interval = (0x[0-9a-f]+|\d+);", src)
    interval = int(m.group(1), 0)
    m = re.search(r"grapheme_cat_lookup\.get\(idx\.\.\(idx \+ 2\)\)\.map_or\(.*?(\d+)\.\.(\d+),", src, re.S)
    tail = (int(m.group(1)), int(m.group(2)))

    for name, rs in (("grapheme_cat_table", gcb), ("InCB_Extend_table", incb_ext)):
        if not rs:
            fail(name + " is empty")
        for i, r in enumerate(rs):
            if r[0] > r[1] or r[1] > 0x10FFFF or (i and rs[i - 1][1] >= r[0]):
                fail("%s not sorted/disjoint at %d" % (name, i))
    if len(set(linkers)) != len(linkers) or not linkers:
        fail("bad linker list")

    los = [r[0] for r in gcb]

    def full(c):
        i = bisect.bisect_right(los, c) - 1
        return gcb[i][2] if i >= 0 and c <= gcb[i][1] else 0

    def crate(c):
        idx = c // interval
        if idx + 2 <= len(lookup):
            sl = gcb[lookup[idx]:lookup[idx + 1] + 1]
        else:
            sl = gcb[tail[0]:tail[1]]
        for lo, hi, cat in sl:
            if lo <= c <= hi:
                return cat
        return 0

    for c in range(0x110000):
        if 0xD800 <= c <= 0xDFFF:
            continue
        if crate(c) != full(c):
            fail("two-level lookup disagrees with full search at U+%04X" % c)
    for c in range(0x7F):
        fast = 0 if c >= 0x20 else 7 if c == 0x0A else 1 if c == 0x0D else 2
        if fast != full(c):
            fail("ASCII fast path disagrees with table at U+%04X" % c)
    ext_ok = (CATS.index("Extend"), CATS.index("ZWJ"))
    for lo, hi in incb_ext:
        for c in range(lo, hi + 1):
            if full(c) not in ext_ok:
                fail("InCB=Extend U+%04X is not GCB Extend/ZWJ" % c)
    for c in linkers:
        if full(c) != CATS.index("Extend"):
            fail("InCB=Linker U+%04X is not GCB Extend" % c)

    out = []
    w = out.append
    w("/*")
    w(" * GENERATED by tools/gen_grapheme_tables.py -- do not edit.")
    w(" * Source: unicode-segmentation %s, src/tables.rs (Unicode %s)" % (crate_version, uver))
    w(" * SHA-256 of tables.rs: %s" % sha)
    w(" * unicode-segmentation: Copyright The Rust Project Developers, MIT OR Apache-2.0.")
    w(" * Data derived from the Unicode Character Database, Unicode License v3.")
    w(" */")
    w("#ifndef AXL_GRAPHEME_TABLES_H")
    w("#define AXL_GRAPHEME_TABLES_H")
    w("")
    w("#include <stdint.h>")
    w("")
    w('#define AXL_GRAPHEME_CRATE_VERSION "%s"' % crate_version)
    w('#define AXL_GRAPHEME_UNICODE_VERSION "%s"' % uver)
    w('#define AXL_GRAPHEME_TABLES_SHA256 "%s"' % sha)
    w("")
    w("/* Order matches the crate's GraphemeCat enum. */")
    w("enum {")
    for i, c in enumerate(CATS):
        w("    AXL_GC_%s = %d," % (c, i))
    w("};")
    w("")
    w("typedef struct {")
    w("    uint32_t lo, hi;")
    w("} axl_grapheme_range;")
    w("")
    w("/* grapheme_cat_table: %d sorted disjoint ranges; uncovered code points are Any. */" % len(gcb))
    w("static const axl_grapheme_range axl_gcb_ranges[%d] = {" % len(gcb))
    for i in range(0, len(gcb), 4):
        w("    " + " ".join("{0x%05X, 0x%05X}," % (lo, hi) for lo, hi, _ in gcb[i:i + 4]))
    w("};")
    w("")
    w("static const uint8_t axl_gcb_cats[%d] = {" % len(gcb))
    for i in range(0, len(gcb), 24):
        w("    " + " ".join("%d," % r[2] for r in gcb[i:i + 24]))
    w("};")
    w("")
    w("/* derived_property::InCB_Extend_table: %d ranges. */" % len(incb_ext))
    w("static const axl_grapheme_range axl_incb_extend_ranges[%d] = {" % len(incb_ext))
    for i in range(0, len(incb_ext), 4):
        w("    " + " ".join("{0x%05X, 0x%05X}," % r for r in incb_ext[i:i + 4]))
    w("};")
    w("")
    w("/* is_incb_linker: %d code points, sorted. */" % len(linkers))
    w("static const uint32_t axl_incb_linkers[%d] = {" % len(linkers))
    for i in range(0, len(linkers), 8):
        w("    " + " ".join("0x%05X," % c for c in linkers[i:i + 8]))
    w("};")
    w("")
    w("#endif")
    text = "\n".join(out) + "\n"
    if len(sys.argv) == 3:
        with open(sys.argv[2], "w", encoding="utf-8", newline="\n") as f:
            f.write(text)
    else:
        sys.stdout.write(text)


if __name__ == "__main__":
    main()
