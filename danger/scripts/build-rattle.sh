#!/bin/bash
set -uo pipefail
if [ $# -lt 2 ]; then
  echo "usage: build-rattle.sh PORT_TREE OUTPUT [rattle build options]
  PORT_TREE comes from port.py. RATTLE names the compiler and RATTLE_SOURCES its checkout.
  RELEASE=1 builds with -O3 and without debug assertions." >&2
  exit 2
fi
here=$(readlink -f "$(dirname "$0")")
danger=$(dirname "$here")
tree=$(readlink -f "$1")
output=$2
shift 2
: "${RATTLE:?RATTLE must name the Rattle compiler}"
: "${RATTLE_SOURCES:?RATTLE_SOURCES must name the Rattle checkout whose library/ the compiler was built from}"
S=$RATTLE_SOURCES

lib=core,os,access,heap,global,alloc,std
inputs=(
  "core=$S/library/core/src/lib.rt"
  "os=$S/library/os/src/lib.rt,core"
  "access=$S/library/access/src/lib.rt,core,os"
  "heap=$S/library/heap/src/lib.rt,core,access,os"
  "global=$S/library/global/src/lib.rt,core"
  "alloc=$S/library/alloc/src/lib.rt,core,global"
  "std=$S/library/std/src/lib.rt,core,access,alloc,global,heap,os"
)
cfg_if=$("$here/locked-source.sh" cfg-if) || exit 1
crc32fast=$("$here/locked-source.sh" crc32fast) || exit 1
inputs+=("cfg_if=$cfg_if/src/lib.rs,core,std" "crc32fast=$crc32fast/src/lib.rs,core,std,cfg_if")
options=(--edition cfg_if/2018 --edition crc32fast/2021 --feature crc32fast/std --feature crc32fast/default)
deps=core,std,cfg_if,crc32fast
for crate in "$tree"/rattle/crates/* "$tree"/rattle/stubs/*; do
  name=$(basename "$crate")
  inputs+=("$name=$crate/src/lib.rs,core,std")
  options+=(--edition "$name/2021")
  deps+=,$name
done
options+=(--edition gzippy/2021)
for feature in default pure-rust-inflate near-opt-bt-probebudget rpmalloc-caches arena-allocator parallel_sm pure_inflate_decode danger; do
  options+=(--feature "gzippy/$feature")
done
version=$(awk -F'"' '/^version = / { print $2; exit }' "$tree/Cargo.toml")
options+=(--env "gzippy/CARGO_PKG_VERSION=$version" --env gzippy/CARGO_PKG_NAME=gzippy --env gzippy/BUILD_FLAVOR=parallel-sm+pure)
if [ -n "${RELEASE:-}" ]; then
  options+=(-O3)
  # Rattle sets debug assertions per crate, including the standard library.
  for input in "${inputs[@]}" gzippy; do
    options+=(--no-debug-assertions "${input%%=*}")
  done
fi
"$RATTLE" build --unproved "$@" "${options[@]}" --library-crates $lib --crate-name gzippy --output "$output" \
  "${inputs[@]}" "gzippy=$tree/src/main.rs,$deps"
