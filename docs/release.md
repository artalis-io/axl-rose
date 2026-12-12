# Release engineering

Axl Rose ships as a C library (`libaxl.a`, and `libaxl.so.1`,
`libaxl.1.dylib` or a Windows DLL), one public header (`axl.h`), a pkg-config file (`axl.pc`) and
two command-line tools (`axl-embed`, `axl-rerank`). Model weights are never
part of a release: users convert them with `tools/convert.py`.

## Install

```sh
make install PREFIX=/usr/local          # DESTDIR=... for staging
make uninstall PREFIX=/usr/local
```

| Installed | Path |
| --- | --- |
| Header | `$(INCLUDEDIR)/axl.h` |
| Static library | `$(LIBDIR)/libaxl.a` |
| Shared library | `$(LIBDIR)/libaxl.so.$(VERSION)`, with links `libaxl.so.1` and `libaxl.so` (macOS: `libaxl.$(VERSION).dylib`, `libaxl.1.dylib`, `libaxl.dylib`) |
| Windows | MinGW-w64: `$(LIBDIR)/libaxl.a`, `$(BINDIR)/libaxl-1.dll` and import library `$(LIBDIR)/libaxl.dll.a`. MSVC and clang-cl: `$(LIBDIR)/axl.lib` (static), `$(BINDIR)/axl-1.dll` and import library `$(LIBDIR)/axl-1.lib`. Programs linking the DLL define `AXL_SHARED`, so `axl.h` declares the functions `dllimport`. |
| pkg-config | `$(PKGCONFIGDIR)/axl.pc` (`pkg-config --cflags --libs axl`; `--static` adds `-lm -lpthread`) |
| Tools | `$(BINDIR)/axl-embed`, `$(BINDIR)/axl-rerank` |

`LIBDIR`, `INCLUDEDIR`, `BINDIR` and `PKGCONFIGDIR` default to directories
under `PREFIX`. With `CUDA=1` both libraries include the CUDA backend, and
`axl.pc` lists cuBLAS and the CUDA runtime as private libraries.

**Windows.** The DLL's exports come from `config/axl.exports` through a `.def`
file, so they are exactly the `AXL_API` functions; `abi-check` reads the DLL's
export table. With MSVC or clang-cl, run `source tools/msvc-env.sh` in an
MSYS2 shell first, then `make CC=cl` (or `CC=clang-cl`). With `CUDA=1` the
toolkit comes from `CUDA_PATH`, nvcc uses `cl` as host compiler, and programs
need the toolkit's `bin/x64` (CUDA 13) on `PATH` for `cudart64_13.dll` and
`cublas64_13.dll`.

## Versions and ABI

- `VERSION` is the release version. The Makefile passes it to the library
  (`axl_version()`), the shared library's file name and `axl.pc`.
- `AXL_API_VERSION` (`axl.h`) is the ABI major version and the shared
  library's SONAME (`libaxl.so.1`). Options structs carry `struct_size`, so
  fields may be appended within a major version.
- The ABI contract is mechanical:
  - `test/fixtures/abi-1.json`: the size and member offsets of every public
    struct and the value of every public constant, on 64-bit targets.
    `tools/check_abi.py` also fails when the header gains a member or
    constant the probe (`test/abi_contract.c`) does not cover.
  - `config/axl.exports`: exactly the `AXL_API` functions. The shared library
    exports exactly this list (a version script on Linux, an exported-symbols
    list on macOS); everything else is built with hidden visibility. Every
    external symbol in `libaxl.a` is in the `axl_` namespace.
- An ABI change (layout, value or removed symbol) means a new fixture
  (`abi-2.json`), `AXL_API_VERSION` 2 and SONAME `libaxl.so.2`. Adding a
  function means adding it to `config/axl.exports`.

## Hardening

Default builds (`HARDEN=1`; `HARDEN=0` turns them off) use:
- `-fstack-protector-strong` (Linux and macOS);
- on Linux, also `-D_FORTIFY_SOURCE=3`, PIE executables, full RELRO
  (`-z relro -z now`) and a non-executable stack.

`make harden-check` (Linux) checks the shipped binaries themselves with
`readelf` and `nm` (`tools/check_hardening.py`). None of these flags changes
floating-point code generation: `axl-embed` and `axl-rerank` outputs are
byte-identical with and without them. Sanitizer and fuzz builds use
`HARDEN=0`.

## Single-file build

For projects that vendor the source instead of linking an installed library:

```sh
make amalgamate              # build/amalgamation/: axl.c, axl.h, LICENSE, NOTICE, THIRD_PARTY.md
make amalgamation-check      # the library built from axl.c alone, then all, check, abi-check
```

`tools/amalgamate.py` concatenates the sources listed in `config/sources.mk`
into `axl.c`, inlining the private headers. The output is deterministic.
Compile `axl.c` next to `axl.h` as C11 (or GNU C) with the C library's
threads (`-lm -lpthread` on POSIX). No include paths or definitions are
needed. `axl.c` is the CPU library: the CUDA backend needs the full build.

The file carries the library's floating-point policy:
- It turns floating-point contraction off itself: clang's and MSVC's
  pragmas, and GCC's `optimize` pragma, since GCC contracts by default in
  GNU C modes.
- A `-ffp-contract=fast` flag overrides clang's pragmas (and GCC's own
  `-ffp-contract=fast` with `-std=c11` for Apple targets, where the
  `optimize` pragma is not used), and it sets no macro the file could test.
  So the library checks at run time: a session asking for a canonical tier
  fails with `AXL_ERROR_INTERNAL` if the library was compiled with
  contraction. The FMA tiers still work. Do not pass `-ffp-contract=fast`
  (2026-12-12 axis audit).
- It stops the build under `-ffast-math` or `/fp:fast`.
- With GCC for Apple targets the `optimize` pragma gives objects Apple's
  linker rejects. There, use `-std=c11` (GCC does not contract in ISO C
  modes), or pass `-ffp-contract=off` and define `AXL_FP_CONTRACT_OFF`.

Contraction changes the canonical bits, and the canonical digests in
`test_encoder` catch it ([receipt](validation/amalgamation-2026-12-11.md)).
`make amalgamation-check` compiles the file the way a vendoring project
would: GNU C, no private include paths, no floating-point flags.

## Source package

```sh
make dist        # build/axl-rose-$(VERSION).tar.gz and .sha256, from HEAD
make distcheck   # extract it, then all, check, install-check, abi-check
```

`make dist` archives the committed tree (`git archive HEAD`), so uncommitted
changes are never packaged. `.gitattributes` keeps repository tooling
(`.github`, `.claude`, `CLAUDE.md`) and the logos out. `tools/package_policy.py`
then checks the tarball:
- only allowlisted top-level entries;
- the required release files;
- no weights, artefacts, build outputs, local settings or links;
- no file over 1 MiB.

## Release checklist

1. Clean tree on `main`; CI green on the release commit (run it with
   `gh workflow run ci.yml` if a push did not start it).
2. Set `VERSION` (drop `-dev`). Update the README Status table and the
   roadmap.
3. `make release-check` on Linux. It runs lint, `all`, `check`, `abi-check`,
   `install-check`, `distcheck`, `amalgamation-check` and `harden-check`. Then run `make
   release-check` on macOS (no `harden-check` there).
4. Model-backed qualification on the release commit, recorded in a new receipt
   in `docs/validation/`:
   - `make check` and `make check-long` with `AXL_ARTEFACTS` and `AXL_GOLDEN`;
   - `axl-embed` and `axl-rerank` outputs byte-identical across the canonical
     tiers (NEON and AVX2 hosts);
   - for CUDA builds, `make CUDA=1 check-cuda` on each supported GPU.
5. Tag `vX.Y.Z` and attach `axl-rose-X.Y.Z.tar.gz` and its `.sha256`.
6. Set `VERSION` to the next `-dev` version.
