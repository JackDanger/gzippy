#!/bin/bash
set -uo pipefail
here=$(readlink -f "$(dirname "$0")")
root=$(dirname "$(dirname "$here")")
REF=${REF:-$root/target/release/gzippy}
: "${OURS:?OURS must name the Danger build of gzippy}"
SRC=${SRC:-$root}
W=${WORK:-$root/target/danger/m3-gate}
THREADS=${THREADS:-1 4 16}
LEVELS=${LEVELS:-0 1 2 3 4 5 6 7 8 9 10 11 12}
EXOTIC_MAX=${EXOTIC_MAX:-400000}
mkdir -p "$W/run"

check=$W/libdeflate-check
if [ ! -x "$check" ]; then
  libdeflate=$("$here/locked-source.sh" libdeflate-sys)/libdeflate || exit 1
  cc -O2 -I "$libdeflate" -o "$check" "$(dirname "$here")/oracle/libdeflate-check.c" \
    $(find "$libdeflate/lib" -name '*.c') || exit 1
fi
silesia=$W/silesia.tar
[ -f "$silesia" ] || xz -dc < "$SRC/benchmark_data/silesia.tar.xz" > "$silesia"
: > "$W/empty.raw"
raws=("$SRC"/test_data/*.txt "$SRC"/corpus/silesia_blocks/*.bin "$silesia" "$W/empty.raw")

flag() {
  if [ "$1" -le 9 ]; then echo "-$1"; else echo "--level $1"; fi
}

failures=0
cases=0
fail() {
  failures=$((failures + 1))
  echo "FAIL $*"
}

: > "$W/sizes"
for threads in $THREADS; do
  for level in $LEVELS; do
    for raw in "${raws[@]}"; do
      size=$(stat -c %s "$raw")
      if [ "$level" -ge 10 ] && [ "$size" -gt "$EXOTIC_MAX" ]; then continue; fi
      name="$(basename "$raw") -$level -p$threads"
      cases=$((cases + 1))
      ours=$W/run/ours.gz
      reference=$W/run/ref.gz
      $OURS $(flag "$level") -p"$threads" -c < "$raw" > "$ours" 2> "$W/run/ours.err" || { fail "$name: exit $?: $(head -c 200 "$W/run/ours.err")"; continue; }
      $REF $(flag "$level") -p"$threads" -c < "$raw" > "$reference" 2> /dev/null || { fail "$name: the reference failed"; continue; }
      gzip -t < "$ours" 2> "$W/run/gzip.err" || fail "$name: gzip -t: $(head -c 200 "$W/run/gzip.err")"
      verdict=$("$check" "$ours" "$raw") || fail "$name: libdeflate: $verdict"
      $OURS -d -c < "$ours" 2> /dev/null | cmp -s - "$raw" || fail "$name: gzippy -d does not give the input back"
      ours_size=$(stat -c %s "$ours")
      reference_size=$(stat -c %s "$reference")
      if [ $((ours_size * 1000)) -gt $((reference_size * 1001)) ]; then
        fail "$name: $ours_size bytes against the reference's $reference_size, over 0.1% larger"
      fi
      echo "$level $threads $reference_size $ours_size" >> "$W/sizes"
    done
    input=$W/run/alice.txt
    for side in ref ours; do
      binary=$REF
      [ "$side" = ours ] && binary=$OURS
      cp "$SRC/test_data/alice.txt" "$input"
      chmod 640 "$input"
      touch -d '2001-02-03 04:05:06.789' "$input"
      $binary $(flag "$level") -p"$threads" -k "$input" > "$W/run/file.$side" 2>&1
      echo "exit $? $(stat -c '%y %a' "$input.gz" 2>&1)" >> "$W/run/file.$side"
      [ "$side" = ours ] && { gzip -t "$input.gz" || fail "alice.txt -k -$level -p$threads: gzip -t"; }
      rm -f "$input" "$input.gz"
    done
    cases=$((cases + 1))
    cmp -s "$W/run/file.ref" "$W/run/file.ours" || fail "alice.txt -k -$level -p$threads: $(diff "$W/run/file.ref" "$W/run/file.ours" | tr '\n' ' ')"
  done
done
echo "level threads reference_bytes danger_bytes danger/reference"
awk '{ r[$1" "$2] += $3; o[$1" "$2] += $4 } END { for (k in r) printf "%s %d %d %.5f\n", k, r[k], o[k], r[k] ? o[k] / r[k] : 1 }' "$W/sizes" | sort -n -k1,1 -k2,2
echo "compression gate at -p ${THREADS// /, }: $cases cases, $failures failed checks (gzip -t, libdeflate and gzippy round trips, size within 0.1%, -k metadata)"
[ "$failures" -eq 0 ]
