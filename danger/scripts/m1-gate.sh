#!/bin/bash
set -uo pipefail
root=$(readlink -f "$(dirname "$0")/../..")
REF=${REF:-$root/target/release/gzippy}
: "${OURS:?OURS must name the Danger build of gzippy}"
SRC=${SRC:-$root}
W=${WORK:-$root/target/danger/m1-gate}
THREADS=${THREADS:-1}
C=$W/cases
mkdir -p "$C" "$W/run"

if [ ! -f "$C/.made" ]; then
  silesia=$W/silesia.tar
  [ -f "$silesia" ] || xz -dc < "$SRC/benchmark_data/silesia.tar.xz" > "$silesia"
  raws=("$SRC"/test_data/*.txt "$SRC"/corpus/silesia_blocks/*.bin "$silesia")
  : > "$C/empty.raw"
  for raw in "${raws[@]}" "$C/empty.raw"; do
    name=$(basename "$raw")
    for level in 1 6 9; do gzip -$level -c < "$raw" > "$C/$name.gzip$level.gz"; done
    "$REF" -6 -p4 -c < "$raw" > "$C/$name.gzippy6p4.gz"
    "$REF" -1 -p1 -c < "$raw" > "$C/$name.gzippy1p1.gz"
  done
  small=$C/alice.txt.gzip6.gz
  cat "$small" "$C/text-1MB.txt.gzip1.gz" > "$C/two-members.gz"
  cat "$small" > "$C/trailing-garbage.gz" && printf 'garbage after the member' >> "$C/trailing-garbage.gz"
  cat "$small" > "$C/trailing-zeros.gz" && head -c 1000 /dev/zero >> "$C/trailing-zeros.gz"
  head -c $(( $(stat -c %s "$small") / 2 )) "$small" > "$C/truncated-half.gz"
  head -c $(( $(stat -c %s "$small") - 4 )) "$small" > "$C/truncated-isize.gz"
  python3 -I -c 'import sys; d=bytearray(open(sys.argv[1],"rb").read()); d[-6]^=0xff; open(sys.argv[2],"wb").write(d)' "$small" "$C/bad-crc.gz"
  python3 -I -c 'import sys; d=bytearray(open(sys.argv[1],"rb").read()); d[len(d)//2]^=0x55; open(sys.argv[2],"wb").write(d)' "$small" "$C/flipped-middle.gz"
  printf '\037\213' > "$C/magic-only.gz"
  printf '\037' > "$C/one-byte.gz"
  : > "$C/zero-bytes.gz"
  cp "$SRC/test_data/alice.txt" "$C/not-gzip.gz"
  cp "$SRC"/test_data/deflate64/* "$C/deflate64.gz"
  touch "$C/.made"
fi

ref_dir=$W/run/ref
ours_dir=$W/run/ours
mkdir -p "$ref_dir" "$ours_dir"
ln -sfn "$REF" "$ref_dir/gzippy"
ln -sfn "$OURS" "$ours_dir/gzippy"

observe() {
  local binary=$1 case=$2 out=$3
  "$binary" -d -c -p"$THREADS" < "$case" > "$out.stdout" 2> "$out.stderr"
  echo "stream exit $?" > "$out.facts"
  sha256sum < "$out.stdout" | cut -c1-64 >> "$out.facts"
  cat "$out.stderr" >> "$out.facts"
  local file=$W/run/file.gz
  cp -p "$case" "$file"
  touch -d '2001-02-03 04:05:06.789' "$file"
  "$binary" -d -p"$THREADS" -k "$file" > "$out.file-stdout" 2> "$out.file-stderr"
  echo "file exit $?" >> "$out.facts"
  cat "$out.file-stdout" "$out.file-stderr" >> "$out.facts"
  if [ -e "$W/run/file" ]; then
    echo "file output $(sha256sum < "$W/run/file" | cut -c1-64) mtime $(stat -c '%y %a' "$W/run/file")" >> "$out.facts"
    rm -f "$W/run/file"
  fi
  rm -f "$file"
}

total=0
same=0
for case in "$C"/*.gz; do
  name=$(basename "$case")
  observe "$ref_dir/gzippy" "$case" "$W/run/$name.ref"
  observe "$ours_dir/gzippy" "$case" "$W/run/$name.ours"
  total=$((total + 1))
  if cmp -s "$W/run/$name.ref.facts" "$W/run/$name.ours.facts"; then
    same=$((same + 1))
  else
    echo "DIFFERS $name"
    diff "$W/run/$name.ref.facts" "$W/run/$name.ours.facts" | head -8
  fi
done
echo "decode gate at -p$THREADS: $same of $total cases identical (stdout sha256, exit status, stderr, -k output, mtime and mode)"
[ "$same" -eq "$total" ]
