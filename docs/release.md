# Release engineering

Xlm Rose ships as a C library (`libxlm.a`, and `libxlm.so.1`,
`libxlm.1.dylib` or a Windows DLL), one public header (`xlm.h`), a pkg-config file (`xlm.pc`) and
two command-line tools (`xlm-embed`, `xlm-rerank`). Model weights are never
part of a release: users convert them with `tools/convert.py`.

## Install

```sh
make install PREFIX=/usr/local          # DESTDIR=... for staging
make uninstall PREFIX=/usr/local
```

| Installed | Path |
| --- | --- |
| Header | `$(INCLUDEDIR)/xlm.h` |
| Static library | `$(LIBDIR)/libxlm.a` |
| Shared library | `$(LIBDIR)/libxlm.so.$(VERSION)`, with links `libxlm.so.1` and `libxlm.so` (macOS: `libxlm.$(VERSION).dylib`, `libxlm.1.dylib`, `libxlm.dylib`) |
| Windows | MinGW-w64: `$(LIBDIR)/libxlm.a`, `$(BINDIR)/libxlm-1.dll` and import library `$(LIBDIR)/libxlm.dll.a`. MSVC and clang-cl: `$(LIBDIR)/xlm.lib` (static), `$(BINDIR)/xlm-1.dll` and import library `$(LIBDIR)/xlm-1.lib`. Programs linking the DLL define `XLM_SHARED`, so `xlm.h` declares the functions `dllimport`. |
| pkg-config | `$(PKGCONFIGDIR)/xlm.pc` (`pkg-config --cflags --libs xlm`; `--static` adds `-lm -lpthread`) |
| Tools | `$(BINDIR)/xlm-embed`, `$(BINDIR)/xlm-rerank` |

`LIBDIR`, `INCLUDEDIR`, `BINDIR` and `PKGCONFIGDIR` default to directories
under `PREFIX`. With `CUDA=1` both libraries include the CUDA backend, and
`xlm.pc` lists cuBLAS and the CUDA runtime as private libraries.

**Windows.** The DLL's exports come from `config/xlm.exports` through a `.def`
file, so they are exactly the `XLM_API` functions; `abi-check` reads the DLL's
export table. With MSVC or clang-cl, run `source tools/msvc-env.sh` in an
MSYS2 shell first, then `make CC=cl` (or `CC=clang-cl`). With `CUDA=1` the
toolkit comes from `CUDA_PATH`, nvcc uses `cl` as host compiler, and programs
need the toolkit's `bin/x64` (CUDA 13) on `PATH` for `cudart64_13.dll` and
`cublas64_13.dll`.

## Versions and ABI

- `VERSION` is the release version. The Makefile passes it to the library
  (`xlm_version()`), the shared library's file name and `xlm.pc`.
- `XLM_API_VERSION` (`xlm.h`) is the ABI major version and the shared
  library's SONAME (`libxlm.so.1`). Options structs carry `struct_size`, so
  fields may be appended within a major version.
- The ABI contract is mechanical:
  - `test/fixtures/abi-1.json`: the size and member offsets of every public
    struct and the value of every public constant, on 64-bit targets.
    `tools/check_abi.py` also fails when the header gains a member or
    constant the probe (`test/abi_contract.c`) does not cover.
  - `config/xlm.exports`: exactly the `XLM_API` functions. The shared library
    exports exactly this list (a version script on Linux, an exported-symbols
    list on macOS); everything else is built with hidden visibility. Every
    external symbol in `libxlm.a` is in the `xlm_` namespace.
- An ABI change (layout, value or removed symbol) means a new fixture
  (`abi-2.json`), `XLM_API_VERSION` 2 and SONAME `libxlm.so.2`. Adding a
  function means adding it to `config/xlm.exports`.
- The project was renamed from Axl Rose (`axl_`, `libaxl`) to Xlm Rose on
  2026-12-12, before any release. Nothing had shipped against the old
  names, so the ABI stays at version 1 under the new ones.

## Hardening

Default builds (`HARDEN=1`; `HARDEN=0` turns them off) use:
- `-fstack-protector-strong` (Linux and macOS);
- on Linux, also `-D_FORTIFY_SOURCE=3`, PIE executables, full RELRO
  (`-z relro -z now`) and a non-executable stack.

`make harden-check` (Linux) checks the shipped binaries themselves with
`readelf` and `nm` (`tools/check_hardening.py`). None of these flags changes
floating-point code generation: `xlm-embed` and `xlm-rerank` outputs are
byte-identical with and without them. Sanitizer and fuzz builds use
`HARDEN=0`.

## Single-file build

For projects that vendor the source instead of linking an installed library:

```sh
make amalgamate              # build/amalgamation/: xlm.c, xlm.h, LICENSE, NOTICE, THIRD_PARTY.md
make amalgamation-check      # the library built from xlm.c alone, then all, check, abi-check
```

`tools/amalgamate.py` concatenates the sources listed in `config/sources.mk`
into `xlm.c`, inlining the private headers. The output is deterministic.
Compile `xlm.c` next to `xlm.h` as C11 (or GNU C) with the C library's
threads (`-lm -lpthread` on POSIX). No include paths or definitions are
needed. `xlm.c` is the CPU library: the CUDA backend needs the full build.

The file carries the library's floating-point policy:
- It turns floating-point contraction off itself: clang's and MSVC's
  pragmas, and GCC's `optimize` pragma, since GCC contracts by default in
  GNU C modes.
- A `-ffp-contract=fast` flag overrides clang's pragmas (and GCC's own
  `-ffp-contract=fast` with `-std=c11` for Apple targets, where the
  `optimize` pragma is not used), and it sets no macro the file could test.
  So the library checks at run time: a session asking for a canonical tier
  fails with `XLM_ERROR_INTERNAL` if the library was compiled with
  contraction. The FMA tiers still work. Do not pass `-ffp-contract=fast`
  (2026-12-12 axis audit).
- It stops the build under `-ffast-math` or `/fp:fast`.
- With GCC for Apple targets the `optimize` pragma gives objects Apple's
  linker rejects. There, use `-std=c11` (GCC does not contract in ISO C
  modes), or pass `-ffp-contract=off` and define `XLM_FP_CONTRACT_OFF`.

Contraction changes the canonical bits, and the canonical digests in
`test_encoder` catch it ([receipt](validation/amalgamation-2026-12-11.md)).
`make amalgamation-check` compiles the file the way a vendoring project
would: GNU C, no private include paths, no floating-point flags.

## Source package

```sh
make dist        # build/xlm-rose-$(VERSION).tar.gz and .sha256, from HEAD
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
   - `make check` and `make check-long` with `XLM_ARTEFACTS` and `XLM_GOLDEN`;
   - `xlm-embed` and `xlm-rerank` outputs byte-identical across the canonical
     tiers (NEON and AVX2 hosts);
   - for CUDA builds, `make CUDA=1 check-cuda` on each supported GPU.
5. Tag `vX.Y.Z` and attach `xlm-rose-X.Y.Z.tar.gz` and its `.sha256`.
6. Set `VERSION` to the next `-dev` version.
