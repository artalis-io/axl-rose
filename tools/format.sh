#!/bin/sh
# Format handwritten C, C headers and CUDA with clang-format 18.1.8 (.clang-format).
# The patch version is pinned: 18.1.3 (Ubuntu 24.04) formats braces inside
# macros differently. CI installs it with `pipx install clang-format==18.1.8`.
#   tools/format.sh           rewrite in place
#   tools/format.sh --check   fail on any difference (make lint, CI)
# Generated files (src/model/grapheme_tables.h) are not formatted.
set -eu
cd "$(dirname "$0")/.."
fmt=${CLANG_FORMAT:-clang-format-18}
"$fmt" --version | grep -q 'version 18\.1\.8' || { echo "clang-format 18.1.8 is required (CLANG_FORMAT=$fmt)" >&2; exit 1; }
if [ "${1:-}" = --check ]; then
    set -- --dry-run --Werror
else
    set -- -i
fi
find src include cli examples test fuzz formal -type f \( -name '*.c' -o -name '*.h' -o -name '*.cu' \) \
    ! -name grapheme_tables.h -print | LC_ALL=C sort | xargs "$fmt" "$@"
