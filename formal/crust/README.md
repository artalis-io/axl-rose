# CRust ownership checks of the loader

CRust (the `artalis-io/crust` repository) is a research verifier for ownership and resource
discipline in a restricted profile of C11. It is not part of `make
formal-check`: it needs a CRust build with a pinned LLVM. This directory
records one run and the inputs to repeat it.

- **Revisions:** Xlm Rose `8573a27`, CRust `99b0e1f` (a fresh Release build).
- **Toolchain:** Homebrew clang 22.1.8, macOS arm64 (SDK 26.2), Lean
  4.19.0 for the replay.
- **Route:** the contract pipeline (`crust-contracts --admit-function
  --contracts --lean`), with declaration-bound JSON overlays
  ([`contracts/`](contracts)).
- **Sources:** not annotated or edited.

## Result

One function is verified, everything else in the loader is refused as
outside CRust's profile, and **no loader lifecycle is verified**.

| Function | Verdict | Trusted premises | Lean replay |
| --- | --- | --- | --- |
| `std_release` (`foundation.c`, the default release callback behind `xlm_free`) | `verified_with_trust`: its one path consumes `p` exactly once | `free` consumes one live block of the default allocator family; on entry `p` is a live, unborrowed, non-null block | accepted |
| `xlm_free`, `xlm_malloc`, `xlm_mul_overflow`, `xlm_alloc_init`, `xlm_arena_init`, `xlm_arena_free`, `xlm_map_file`, `xlm_unmap` | `unsupported` (CR851) | — | — |
| `vec_push`, `vec_finish`, `parse_array`, `parse_object`, `xlm_json_parse` | `unsupported` (CR851, contract binding) | — | — |
| `xlm_safetensors_parse` | `unsupported` (CR851, contract binding) | — | — |
| `xlm_model_load`, `xlm_model_free` | `unsupported`: the translation unit is refused at admission because `XLM_API` uses `__attribute__((visibility("default")))` | — | — |

`unsupported` is CRust declining to judge, never a pass.
[`verdicts.json`](verdicts.json) has every verdict, reason and source hash.

### Boundaries

CRust's diagnostics, with the profile rules behind them (from CRust's
lowering at `99b0e1f`):

1. **Injected allocator.** CRust's allocator contracts need these shapes:
   - acquire: `void *(D *, size_t)`, with an unqualified struct descriptor `D`;
   - release: sized, `(D *, void *, size_t)`.

   Xlm Rose's `const xlm_alloc *` descriptor and unsized `xlm_free` do not
   fit. Nor do calls through function pointers (`a->release`).
2. **Arena:** `xlm_arena_alloc` is refused at the operand audit, and
   `xlm_arena_free` walks a chunk list. CRust lists arenas as a long-term
   direction, outside its Lean replay profile.
3. **File mapping:** `mmap`/`munmap` and `open`/`close` have no contract form
   (CRust lists them only as proposed trust boundaries).
4. **JSON vectors and the safetensors parser:**
   - more formals than the exclusive-receiver rule admits;
   - non-`int` status returns;
   - loops, recursion and `goto`;
   - an allocator reached through a field (`ps->arena->alloc`).
5. **`model.c`:** the visibility attribute on the public declarations.

### Negative controls (`mutants/*.diff`)

| Mutant | Verdict |
| --- | --- |
| `std_release` frees twice | `rejected`, CR001 (no live permission at the second free) |
| `std_release` never frees | `rejected`, CR004 (block live at return) |
| `std_release` frees its context instead | `unsupported` (discard of a non-ordinary parameter) |
| `xlm_safetensors_parse` leaks `sorted` on the gap/overlap error path | `unsupported`, the same refusal as the original: **not detected** |
| `parse_array` leaks `v.items` on its error path | `unsupported`, the same refusal as the original: **not detected** |

The last two show what `unsupported` costs: CRust cannot find these bugs today.
The loader's ownership remains covered only by tests:
- `test_tokenizer` fails each allocation of `xlm_model_load` in turn, at
  sampled points, and the tokenizer's allocations exhaustively;
- the JSON and safetensors fuzzers;
- ASan and LSan.

None of these is a proof.

## Reproduce

```sh
XLM=/path/to/xlm-rose CRUST=/path/to/crust LEAN=/path/to/lean-4.19.0/bin/lean \
    sh formal/crust/reproduce.sh /tmp/xlm-crust
```

The script exports both repositories at the pinned revisions, builds CRust,
and recreates the mutants from their diffs. It then runs the loader
attempts, the negative controls and the allocator-interface overlays, and
writes receipts under `WORKDIR/results`.
