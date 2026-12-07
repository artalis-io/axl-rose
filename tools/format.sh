#!/bin/sh
# Format handwritten C, C headers and CUDA with clang-format 18 (.clang-format).
#   tools/format.sh           rewrite in place
#   tools/format.sh --check   fail on any difference (make lint, CI)
# Generated files (src/model/grapheme_tables.h) are not formatted.
set -eu
cd "$(dirname "$0")/.."
fmt=${CLANG_FORMAT:-clang-format-18}
"$fmt" --version | grep -q 'version 18\.' || { echo "clang-format 18 is required (CLANG_FORMAT=$fmt)" >&2; exit 1; }
if [ "${1:-}" = --check ]; then
    set -- --dry-run --Werror
else
    set -- -i
fi
find src include cli examples test fuzz -type f \( -name '*.c' -o -name '*.h' -o -name '*.cu' \) \
    ! -name grapheme_tables.h -print | LC_ALL=C sort | xargs "$fmt" "$@"
