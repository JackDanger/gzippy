#!/bin/bash
set -euo pipefail
if [ $# -ne 2 ]; then
  echo "usage: build-llvm.sh PORT_TREE OUTPUT
  Builds through Danger's LLVM path: rattle mir for each crate, then mir-llvm and clang -O3.
  RATTLE names the compiler, RATTLE_SOURCES its checkout, and MIR_LLVM defaults to that
  checkout's tools/mir-llvm directory. TARGET is x86_64 (default) or aarch64, and CPU the
  target CPU: x86-64-v3 for x86_64, and armv8-a for aarch64, the baseline every arm64 Linux runs." >&2
  exit 2
fi
here=$(readlink -f "$(dirname "$0")")
tree=$(readlink -f "$1")
output=$(readlink -f "$(dirname "$2")")/$(basename "$2")
: "${RATTLE:?RATTLE must name the Rattle compiler}"
: "${RATTLE_SOURCES:?RATTLE_SOURCES must name the Rattle checkout}"
ML=${MIR_LLVM:-$RATTLE_SOURCES/tools/mir-llvm}
S=$RATTLE_SOURCES
work=${WORK:-$output.llvm}
mkdir -p "$work"
lib=core,os,access,heap,global,alloc,std

target=${TARGET:-x86_64}
case $target in
  x86_64) cpu=${CPU:-x86-64-v3} ;;
  aarch64) cpu=${CPU:-armv8-a} ;;
  *) echo "build-llvm.sh: TARGET is x86_64 or aarch64, not $target" >&2; exit 2 ;;
esac
cargo build --release --locked --offline --quiet --manifest-path "$ML/Cargo.toml" --target-dir "$work/mir-llvm"
# Match Danger's source cache. An unchanged compiler can have a new core or
# std. Unrelated Bazel outputs in a developer's checkout may be stale.
key=$(
  {
    sha256sum < "$RATTLE"
    cd "$S/library"
    LC_ALL=C find . -type f \( -name '*.rt' -o -name '*.rs' \) -print0 |
      LC_ALL=C sort -z | xargs -0 sha256sum
  } | sha256sum | cut -c1-16
)
library=$work/library-$key
"$ML/library.sh" --rattle "$RATTLE" --sources "$S" --library "$library/no-bazel-library" --mode release --output "$library"
mirs=()
for crate in core os access heap global alloc std; do
  mirs+=("$library/$crate/$crate.rtm")
done
base=()
for crate in core std; do
  base+=(--interface "$library/$crate/$crate.rti" --codegen-interface "$library/$crate/$crate.rtc")
done

deps=()
compile() {
  local name=$1 root=$2 edition=$3
  shift 3
  local options=(--target "$target-linux" --library-crates "$lib" --crate-name "$name" --edition "$name/$edition" --no-debug-assertions "$name" "${base[@]}" "${deps[@]}" "$@")
  "$RATTLE" interface "${options[@]}" --output "$work/$name.rti" --codegen-output "$work/$name.rtc" "$root" || { echo "interface $name failed" >&2; exit 1; }
  "$RATTLE" mir "${options[@]}" --output "$work/$name.rtm" "$root" || { echo "mir $name failed" >&2; exit 1; }
  mirs+=("$work/$name.rtm")
  deps+=(--interface "$work/$name.rti" --codegen-interface "$work/$name.rtc")
}
compile cfg_if "$("$here/locked-source.sh" cfg-if)/src/lib.rs" 2018
compile crc32fast "$("$here/locked-source.sh" crc32fast)/src/lib.rs" 2021 --feature crc32fast/std --feature crc32fast/default
for crate in "$tree"/rattle/crates/* "$tree"/rattle/stubs/*; do
  compile "$(basename "$crate")" "$crate/src/lib.rs" 2021
done
features=()
for feature in default pure-rust-inflate near-opt-bt-probebudget rpmalloc-caches arena-allocator parallel_sm pure_inflate_decode danger; do
  features+=(--feature "gzippy/$feature")
done
version=$(awk -F'"' '/^version = / { print $2; exit }' "$tree/Cargo.toml")
compile gzippy "$tree/src/main.rs" 2021 "${features[@]}" \
  --env "gzippy/CARGO_PKG_VERSION=$version" --env gzippy/CARGO_PKG_NAME=gzippy --env gzippy/BUILD_FLAVOR=parallel-sm+pure

MIR_LLVM=$work/mir-llvm/release/mir-llvm CPU=$cpu \
  "$ML/compile.sh" --crate gzippy --target "$target" --output "$output" "${mirs[@]}"
