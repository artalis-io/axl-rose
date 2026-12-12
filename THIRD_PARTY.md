# Source and dependency provenance

The project licence is Apache-2.0 ([LICENSE](LICENSE), [NOTICE](NOTICE)).

| Material | Source | Treatment |
| --- | --- | --- |
| `xlm_expf`, `xlm_tanhf` in `src/engine/kernels.h` | artalis-io/jev-bush strict `dg_expf`/`dg_tanhf` (Cephes-derived) | Adapted, 0BSD; attribution in file header |
| `xlm_erff` in `src/engine/kernels.h` | FreeBSD msun `s_erff.c` (fdlibm, Sun Microsystems 1993; float conversion by Ian Lance Taylor) | Ported with `xlm_expf` in place of `expf`; Sun notice preserved |
| `src/model/grapheme_tables.h` | Generated from unicode-segmentation 1.13.3 `src/tables.rs` (MIT OR Apache-2.0, The Rust Project Developers); Unicode Character Database 17.0.0 | Generated; crate version, Unicode version and `tables.rs` SHA-256 recorded in the header |
| `src/model/grapheme.c` | Transcription of unicode-segmentation 1.13.3 `GraphemeCursor` rules | MIT OR Apache-2.0 attribution in NOTICE |
| `test/data/GraphemeBreakTest.txt` | Unicode 17.0.0 UCD | Unicode License v3; header retained |
| Tokenizer behaviour (`src/model/tokenizer.c`) | Behaviour of HF tokenizers 0.23.3 and spm_precompiled 0.1.4 (Apache-2.0), reimplemented in C from their sources | No code copied; matched by differential testing |
| `.clang-format`, Makefile/API/error/testing conventions | artalis-io/jev-bush via artalis-io/inkleberry | 0BSD conventions |
| Other C sources, tests and tools | Artalis | Apache-2.0 |
| BGE-M3, bge-reranker-v2-m3 weights and tokenizers | BAAI (MIT; Apache-2.0) | External; converted offline, never redistributed here |

Jev Bush's 0BSD grant:

> Copyright (C) 2026 Artalis
>
> Permission to use, copy, modify, and/or distribute this software for any
> purpose with or without fee is hereby granted.
>
> THE SOFTWARE IS PROVIDED "AS IS" AND THE AUTHOR DISCLAIMS ALL WARRANTIES WITH
> REGARD TO THIS SOFTWARE INCLUDING ALL IMPLIED WARRANTIES OF MERCHANTABILITY
> AND FITNESS. IN NO EVENT SHALL THE AUTHOR BE LIABLE FOR ANY SPECIAL, DIRECT,
> INDIRECT, OR CONSEQUENTIAL DAMAGES OR ANY DAMAGES WHATSOEVER RESULTING FROM
> LOSS OF USE, DATA OR PROFITS, WHETHER IN AN ACTION OF CONTRACT, NEGLIGENCE OR
> OTHER TORTIOUS ACTION, ARISING OUT OF OR IN CONNECTION WITH THE USE OR
> PERFORMANCE OF THIS SOFTWARE.
