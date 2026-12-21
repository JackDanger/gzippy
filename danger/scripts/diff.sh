#!/bin/bash
set -uo pipefail
here=$(readlink -f "$(dirname "$0")")
repo=$(dirname "$here")
root=$(dirname "$repo")
W=${WORK:-$root/target/danger/diff}
: "${RATTLE:?RATTLE must name the Rattle compiler}"
: "${RATTLE_SOURCES:?RATTLE_SOURCES must name the Rattle checkout the compiler was built from}"
R=$RATTLE
S=$RATTLE_SOURCES
CORPUS=${CORPUS:-$root}
crates=${*:-memchr memmap2 num_cpus core_affinity filetime walkdir libc allocator_api2 rpmalloc_sys}

lib=core,os,access,heap,global,alloc,std
library=(
  "core=$S/library/core/src/lib.rt"
  "os=$S/library/os/src/lib.rt,core"
  "access=$S/library/access/src/lib.rt,core,os"
  "heap=$S/library/heap/src/lib.rt,core,access,os"
  "global=$S/library/global/src/lib.rt,core"
  "alloc=$S/library/alloc/src/lib.rt,core,global"
  "std=$S/library/std/src/lib.rt,core,access,alloc,global,heap,os"
)
source_of() { "$here/locked-source.sh" "$1"; }

mkdir -p "$W/real" "$W/ours" "$W/out"
L=$W/real
flags=(-C opt-level=2 --cap-lints allow --crate-type rlib -L "$L")
rustc "${flags[@]}" --edition 2018 --crate-name cfg_if -o "$L/libcfg_if.rlib" "$(source_of cfg-if)/src/lib.rs" || exit 1
rustc "${flags[@]}" --edition 2021 --crate-name libc --cfg 'feature="std"' --cfg 'feature="default"' -o "$L/liblibc.rlib" "$(source_of libc)/src/lib.rs" || exit 1
rustc "${flags[@]}" --edition 2018 --crate-name same_file -o "$L/libsame_file.rlib" "$(source_of same-file)/src/lib.rs" || exit 1
rustc "${flags[@]}" --edition 2015 --crate-name num_cpus --extern libc="$L/liblibc.rlib" -o "$L/libnum_cpus.rlib" "$(source_of num_cpus)/src/lib.rs" || exit 1
rustc "${flags[@]}" --edition 2015 --crate-name core_affinity --extern libc="$L/liblibc.rlib" --extern num_cpus="$L/libnum_cpus.rlib" \
  -o "$L/libcore_affinity.rlib" "$(source_of core_affinity)/src/lib.rs" || exit 1
rustc "${flags[@]}" --edition 2021 --crate-name memmap2 --extern libc="$L/liblibc.rlib" -o "$L/libmemmap2.rlib" "$(source_of memmap2)/src/lib.rs" || exit 1
rustc "${flags[@]}" --edition 2018 --crate-name filetime --extern libc="$L/liblibc.rlib" --extern cfg_if="$L/libcfg_if.rlib" \
  -o "$L/libfiletime.rlib" "$(source_of filetime)/src/lib.rs" || exit 1
rustc "${flags[@]}" --edition 2018 --crate-name walkdir --extern same_file="$L/libsame_file.rlib" -o "$L/libwalkdir.rlib" "$(source_of walkdir)/src/lib.rs" || exit 1
rustc "${flags[@]}" --edition 2021 --crate-name memchr --cfg 'feature="std"' --cfg 'feature="alloc"' --cfg 'feature="default"' \
  -o "$L/libmemchr.rlib" "$(source_of memchr)/src/lib.rs" || exit 1
rustc "${flags[@]}" --edition 2018 --crate-name allocator_api2 --cfg 'feature="std"' --cfg 'feature="alloc"' --cfg 'feature="default"' \
  -o "$L/liballocator_api2.rlib" "$(source_of allocator-api2)/src/lib.rs" || exit 1
rpmalloc=$(source_of rpmalloc-sys)
gcc -O2 -D_GNU_SOURCE=1 -c -o "$L/rpmalloc.o" "$rpmalloc/rpmalloc/rpmalloc/rpmalloc.c" || exit 1
ar rcs "$L/librpmalloc.a" "$L/rpmalloc.o" || exit 1
rustc "${flags[@]}" --edition 2018 --crate-name rpmalloc_sys --extern libc="$L/liblibc.rlib" -L native="$L" -l static=rpmalloc -l pthread \
  -o "$L/librpmalloc_sys.rlib" "$rpmalloc/src/lib.rs" || exit 1

F=$W/fixtures
if [ ! -d "$F" ]; then
  mkdir -p "$F/tree/a/b" "$F/tree/empty" "$F/tree/locked"
  : > "$F/empty"
  printf 'hello, world\n' > "$F/small"
  head -c 4096 /dev/urandom > "$F/page"
  head -c 10007 /dev/urandom > "$F/odd"
  printf 'one\n' > "$F/tree/f1"
  printf 'two\n' > "$F/tree/a/f2"
  printf 'three\n' > "$F/tree/a/b/f3"
  printf 'hidden\n' > "$F/tree/locked/hidden"
  deep=$F/tree/deep
  for level in 1 2 3 4 5 6 7 8 9 10 11 12 13; do
    deep=$deep/d$level
    mkdir -p "$deep"
    printf '%s\n' "$level" > "$deep/at$level"
  done
  ln -s a "$F/tree/link-dir"
  ln -s f1 "$F/tree/link-file"
  ln -s nowhere "$F/tree/dangling"
  ln -s tree "$F/tree-link"
  ln -s nowhere "$F/dangling-root"
  chmod 000 "$F/tree/locked"
fi

run() {
  local crate=$1 side=$2 binary=$3
  case $crate in
    memchr) "$binary" $(ls "$CORPUS"/test_data/*.txt "$CORPUS"/corpus/silesia_blocks/*.bin "$CORPUS"/test_data/deflate64/*) ;;
    memmap2) "$binary" "$F" < "$F/odd"; printf 'piped\n' | "$binary" "$F" ;;
    num_cpus | core_affinity)
      "$binary"
      taskset -c "$(awk '/^Cpus_allowed_list/ { split($2, first, /[-,]/); print first[1] }' /proc/self/status)" "$binary" ;;
    filetime) mkdir -p "$W/out/$side-times" && "$binary" "$W/out/$side-times" ;;
    libc) mkdir -p "$W/out/$side-libc" && "$binary" "$W/out/$side-libc"; echo "exit $?" ;;
    allocator_api2 | rpmalloc_sys) "$binary" ;;
    walkdir) "$binary" "$F/tree" "$F/tree/" "$F/tree-link" "$F/tree/f1" "$F/missing" "$F/dangling-root" ;;
  esac
}

failed=0
for crate in $crates; do
  real=$W/real/$crate-driver
  ours=$W/ours/$crate-driver
  rustc -C opt-level=2 --edition 2021 --crate-name driver -L "$L" -L native="$L" --extern $crate="$L/lib$crate.rlib" -o "$real" "$repo/diff/$crate.dg" \
    > "$W/out/$crate.real.log" 2>&1 || { echo "$crate: the real driver failed to build"; cat "$W/out/$crate.real.log"; failed=1; continue; }
  cp "$repo/crates/$crate/src/lib.dg" "$W/ours/$crate.rs" || exit 1
  cp "$repo/diff/$crate.dg" "$W/ours/$crate-driver.rs" || exit 1
  "$R" build --unproved "${library[@]}" --library-crates $lib --edition $crate/2021 --edition driver/2021 --crate-name driver \
    --output "$ours" "$crate=$W/ours/$crate.rs,core,std" "driver=$W/ours/$crate-driver.rs,core,std,$crate" \
    > "$W/out/$crate.ours.log" 2>&1 || { echo "$crate: Rattle failed"; grep -v '^note: this build checks no proof' "$W/out/$crate.ours.log" | head -40; failed=1; continue; }
  run $crate real "$real" > "$W/out/$crate.real" 2>&1
  run $crate ours "$ours" > "$W/out/$crate.ours" 2>&1
  diff "$W/out/$crate.real" "$W/out/$crate.ours" > "$W/out/$crate.diff"
  expected=$repo/diff/expected/$crate.diff
  if [ -f "$expected" ] && cmp -s "$expected" "$W/out/$crate.diff"; then
    echo "$crate: $(wc -l < "$W/out/$crate.real") lines, only the expected divergence (diff/expected/$crate.diff)"
  elif [ ! -s "$W/out/$crate.diff" ] && [ ! -f "$expected" ]; then
    echo "$crate: $(wc -l < "$W/out/$crate.real") lines identical"
  else
    echo "$crate: DIVERGES"
    head -20 "$W/out/$crate.diff"
    failed=1
  fi
done
exit $failed
