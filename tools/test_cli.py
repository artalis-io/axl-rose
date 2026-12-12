#!/usr/bin/env python3
"""Input handling of the command-line clients (make check, with the models).

  test_cli.py AXL_EMBED AXL_RERANK ARTEFACTS

Each case writes a JSONL input, runs the client and requires its exit status
and a fragment of its error message:
- line numbers count blank lines (2026-12-12 audit);
- the JSON parser's own message is kept;
- a line longer than any valid record is refused before it is parsed.
Standard library only.
"""
import os
import subprocess
import sys
import tempfile

MAX_TEXT = 16 << 20  # AXL_MAX_TEXT_BYTES


def run(argv, data, want_status, want_text, failures, name):
    with tempfile.TemporaryDirectory() as d:
        src = os.path.join(d, "in.jsonl")
        with open(src, "wb") as f:
            if isinstance(data, int):  # one line of `data` bytes
                f.write(b"x" * data)
            else:
                f.write(data)
        out = os.path.join(d, "out")
        p = subprocess.run(argv[:2] + [src, out + (".jsonl" if "rerank" in argv[0] else ""),
                                       "--threads", "2", "--skip-weight-hash"], capture_output=True)
        err = p.stderr.decode("utf-8", "replace")
        ok = p.returncode == want_status and want_text in err
        print(f"  {name}: {'ok' if ok else 'FAILED'}")
        if not ok:
            print(f"    status {p.returncode} (want {want_status}); stderr: {err[-400:]!r}")
            failures.append(name)


def main():
    if len(sys.argv) != 4:
        sys.exit(__doc__)
    embed, rerank, art = sys.argv[1:]
    m3 = os.path.join(art, "bge-m3")
    rr = os.path.join(art, "bge-reranker-v2-m3")
    f = []
    run([embed, m3], b'{"id":"a","text":"x"}\n\n{"id":"b","text":"y"}\n', 0, "done: 2 texts",
        f, "embed: two records around a blank line")
    run([embed, m3], b'{"id":"a","text":"x"}\n\n{bad\n', 1, "line 3: input:", f,
        "embed: a parse error after a blank line names its line")
    run([embed, m3], b'\n{"id":"a"}\n', 1, "line 2: need string id and text", f,
        "embed: a record without text")
    run([embed, m3], 6 * MAX_TEXT + (64 << 10) + 1, 1, "line 1: longer than", f,
        "embed: an overlong line is refused before parsing")
    pair = b'{"id":"a","query":"q","passage":"p"}\n'
    run([rerank, rr], pair + b"\n" + pair, 0, "done: 2 pairs", f,
        "rerank: two pairs around a blank line")
    run([rerank, rr], pair + b"\n{bad\n", 1, "line 3: input:", f,
        "rerank: the parser's message is kept, with the right line")
    run([rerank, rr], pair + b'\n{"id":1,"query":"q","passage":"p"}\n', 1,
        "line 3: need string id, query and passage", f, "rerank: a record with a numeric id")
    run([rerank, rr], 12 * MAX_TEXT + (64 << 10) + 1, 1, "line 1: longer than", f,
        "rerank: an overlong line is refused before parsing")
    if f:
        sys.exit(f"test_cli: {len(f)} failure(s)")
    print("test_cli: ok")


if __name__ == "__main__":
    main()
