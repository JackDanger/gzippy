#!/usr/bin/env bash
# confidence-grid.sh — confidence-audit grid driver (bench-only).
#
# Every (section, codec, level) cell runs as a round-robin-interleaved set
# of harness invocations so shared-box load drift lands on all arms
# evenly; the receipt analyzer pairs medians afterwards. Research/code
# work happens OUTSIDE the lock; ONLY the bench execution holds the fleet
# bench lock (/tmp/jz-fleet/bench.lock, mkdir-based).
#
# Protocol:
#   - Every section except the zlib container runs inside
#     examples/confidence_grid (one process per cell, fork-free).
#   - The zlib-container rows are SUBPROCESS-measured on every arm: ours
#     through the gzippy CLI (its setup route is CLI-only) and each rival
#     through scripts/audit/c_driver (one rival per binary) — same
#     fork/exec shape, comparable rows.
#   - deflate64: decode runs ours (T1 + all-threads) against zlib-contrib
#     infback9 — the ONLY audited vendor with any deflate64 decoder.
#
# Usage: scripts/audit/confidence-grid.sh <raw-bin> [levels] [iters]
set -u

REPO="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)"
HARNESS="$REPO/target/release/examples/confidence_grid"
GZIPPY_BIN="$REPO/target/release/gzippy"
DRIVER="$REPO/target/release/examples/c-driver"
RAW="${1:?usage: confidence-grid.sh <raw-bin> [levels e.g. 1,4,6,9] [iters]}"
LEVELS="${2:-1,4,6,9}"
ITERS="${3:-7}"

# ── BUILD (outside the lock) ──────────────────────────────────────────────────
source "$REPO/scripts/audit/env.sh"
(cd "$REPO" && cargo build --release --features ffi-anchor --example confidence_grid) || exit 1
(cd "$REPO" && cargo build --release --features ffi-anchor --bin gzippy) || exit 1
R="$REPO/target/release/build"
DE=$(ls -d "$R"/libdeflate-sys/*/out | while read -r d; do [ -f "$d/lib/libdeflate.a" ] && { echo "$d"; break; }; done)
ZNG=$(ls -d "$R"/libz-ng-sys/*/out | while read -r d; do [ -f "$d/lib/libz-ng.a" ] && { echo "$d"; break; }; done)
ISL=$(ls -d "$R"/isal-sys/*/out | while read -r d; do [ -f "$d/lib/libisal.a" ] && { echo "$d"; break; }; done)
ANCH=$(find "$R"/gzippy/*/out -maxdepth 1 -name libffi_anchor.a | head -1)
[ -n "$DE" ] && [ -n "$ZNG" ] && [ -n "$ISL" ] && [ -n "$ANCH" ] || { echo "rival lib paths unresolved: DE=$DE ZNG=$ZNG ISL=$ISL ANCH=$ANCH" >&2; exit 1; }
DRIVER() {
  local out="$REPO/target/release/examples/c-driver-$1"
  case "$1" in
    libdeflate) cc -O3 -DRIVAL_LIBDEFLATE -I"$DE/include"  -o "$out" "$REPO/scripts/audit/c_driver.c" "$DE/lib/libdeflate.a" ;;
    zlib)       cc -O3 -DRIVAL_ZLIB       -I"$REPO/external/zlib" -o "$out" "$REPO/scripts/audit/c_driver.c" "$ANCH" ;;
    zlibng)     cc -O3 -DRIVAL_ZLIBNG     -I"$ZNG/include"  -o "$out" "$REPO/scripts/audit/c_driver.c" "$ZNG/lib/libz-ng.a" ;;
    miniz)      cc -O3 -DRIVAL_MINIZ      -I"$REPO/external/miniz" -I"$REPO/scripts/audit" -o "$out" "$REPO/scripts/audit/c_driver.c" "$ANCH" ;;
    isal)       cc -O3 -DRIVAL_ISAL       -I"$REPO/vendor/isa-l/include" -o "$out" "$REPO/scripts/audit/c_driver.c" "$ISL/lib/libisal.a" ;;
    *) return 1 ;;
  esac
}
for d in libdeflate zlib zlibng miniz isal; do DRIVER "$d" || exit 1; done

SZIG="$(stat -c%s "$RAW")" || exit 1
FIX=/tmp/audit-fixtures
mkdir -p "$FIX"
FX="$FIX"

one_cell() {  # $1 sec $2 codec $3 lvl $4 input $5+ extra args
  local sec="$1" codec="$2" lvl="$3" input="$4"; shift 4
  "$HARNESS" "$sec" "$codec" --input "$input" --out "$SZIG" \
             --level "$lvl" --iters "$ITERS" "$@"
}

# ── BENCH LOCK ────────────────────────────────────────────────────────────────
LOCK=/tmp/jz-fleet/bench.lock
while ! mkdir "$LOCK" 2>/dev/null; do sleep 60; done
trap 'rmdir "$LOCK" 2>/dev/null' EXIT

emit() {  # $1 sec $2 codec $3 lvl $4 outfile
  "$HARNESS" "$1" "$2" --input "$RAW" --level "$3" --emit "$4" >/dev/null 2>&1
}

# fixtures: each codec's gzip stream at level 6 + 9 (producer shapes);
# deflate+zlib at level 6; deflate64 ours.
for codec in gzippy libdeflate isal zlib zlibng miniz; do
  [ -f "$FX/gz.$codec.6" ]    || emit enc-gzip "$codec" 6 "$FX/gz.$codec.6"
  [ -f "$FX/gz.$codec.9" ]    || emit enc-gzip "$codec" 9 "$FX/gz.$codec.9"
  [ -f "$FX/defl.$codec.6" ]  || emit enc-deflate "$codec" 6 "$FX/defl.$codec.6"
done
[ -f "$FX/d64.gzippy.6" ] || emit enc-deflate64 gzippy 6 "$FX/d64.gzippy.6"
# ours' zlib CLI fixtures (decode arms + roundtrip checks).
for lvl in ${LEVELS//,/ }; do
  [ -f "$FX/ours.zlib.$lvl.zz" ] || "$GZIPPY_BIN" -z -"$lvl" -c "$RAW" > "$FX/ours.zlib.$lvl.zz" 2>/dev/null
done

echo "# fixdir=$FX raw=$RAW size=$SZIG levels=$LEVELS iters=$ITERS" >&2

# ── DECODE sections (fixture × decoder: every decoder sees every producer's
#    stream; interleaved by the natural cell order) ───────────────────────────
for shape in 6 9; do
  for fx_codec in gzippy libdeflate isal zlib zlibng miniz; do
    f="$FX/gz.$fx_codec.$shape"; [ -f "$f" ] || continue
    for dec in gzippy libdeflate isal zlib zlibng miniz; do
      case "$dec:shipped" in
        "gzippy:shipped")
          one_cell dec-gzip gzippy 0 "$f" --threads 1
          one_cell dec-gzip gzippy 0 "$f" --threads 0
          ;;
        *) one_cell dec-gzip "$dec" 0 "$f" ;;
      esac
    done
  done
done
for dec in gzippy libdeflate isal zlib zlibng miniz; do
  for fx_codec in gzippy libdeflate isal zlib zlibng miniz; do
    f="$FX/defl.$fx_codec.6"; [ -f "$f" ] || continue
    case "$dec" in
      gzippy) one_cell dec-deflate gzippy 0 "$f" --threads 1 ;;
      *)      one_cell dec-deflate "$dec" 0 "$f" ;;
    esac
  done
done
# deflate64: ours (T1 + shipped) vs zlib-contrib infback9, same fixture.
one_cell dec-deflate64 gzippy 0 "$FX/d64.gzippy.6" --threads 1 2>/dev/null
one_cell dec-deflate64 gzippy 0 "$FX/d64.gzippy.6" --threads 0 2>/dev/null
one_cell dec-deflate64 zlib  0 "$FX/d64.gzippy.6"

# ── ENCODE rows (gzip + deflate in-process; zlib by subprocess arms) ─────────
for lvl in ${LEVELS//,/ }; do
  for codec in gzippy libdeflate isal zlib zlibng miniz; do
    if [ "$codec" = isal ] && [ "$lvl" -gt 3 ]; then continue; fi
    if [ "$codec" = gzippy ]; then
      one_cell enc-gzip gzippy "$lvl" "$RAW" --threads 1
      one_cell enc-deflate gzippy "$lvl" "$RAW" --threads 1
    else
      one_cell enc-gzip "$codec" "$lvl" "$RAW"
      one_cell enc-deflate "$codec" "$lvl" "$RAW"
    fi
  done
done

# ── zlib-container section: subprocess arms (equal fork cost) ────────────────
# rivals: one process per (codec, level), `$ITERS` timed iterations inside.
for rival in libdeflate isal zlib zlibng miniz; do
  for lvl in ${LEVELS//,/ }; do
    "$REPO/target/release/examples/c-driver-$rival" enc-zlib "$lvl" "$RAW" "$ITERS" "$SZIG" |
      awk -v r="$rival" -v l="$lvl" '{print r"\tenc-zlib\t"l"\t"$0}'
    "$REPO/target/release/examples/c-driver-$rival" dec-zlib "$lvl" "$FX/ours.zlib.$lvl.zz" "$ITERS" "$SZIG" |
      awk -v r="$rival" -v l="$lvl" '{print r"\tdec-zlib\t"l"\t"$0}'
  done
done
# ours: iters OUTER (fork per iter — the constant the receipt reports).
for lvl in ${LEVELS//,/ }; do
  for i in $(seq 1 "$ITERS"); do
    t0=$(date +%s%N)
    "$GZIPPY_BIN" -z -"$lvl" -c "$RAW" > /dev/null 2>&1
    t1=$(date +%s%N)
    printf 'gzippy\tenc-zlib\t%s\titer%s\t%s\t%s\t%s\n' "$lvl" "$i" "$((t1 - t0))" "$SZIG" \
      "$(stat -c%s "$FX/ours.zlib.$lvl.zz")"
    t0=$(date +%s%N)
    "$GZIPPY_BIN" -d -z -c "$FX/ours.zlib.$lvl.zz" > /dev/null 2>&1
    t1=$(date +%s%N)
    printf 'gzippy\tdec-zlib\t%s\t%s\t%s\t%s\t%s\n' "$lvl" "$i" "$((t1 - t0))" \
      "$(stat -c%s "$FX/ours.zlib.$lvl.zz")" "$SZIG"
  done
done
echo "# grid complete" >&2
