#!/usr/bin/env bash
# adversarial-grid.sh — adversarial competitor grid driver (bench-only).
# Receipt: study/adversarial-nonlzf.md. Mirrors scripts/audit/confidence-grid.sh
# discipline:
#   - correctness gate (bash /tmp/adv-checks.sh) BEFORE any timed run
#   - fleet bench lock (/tmp/jz-fleet/bench.lock, mkdir) held across the window
#   - T1 lanes pinned to CPU 2; T4 lanes pinned to CPUs 0-3 (explicit taskset)
#   - in-process arms: 1 warmup? (harness warmups internally), --iters measured
#     rows printed as 9-col TSV; CLI arms: ITERS outer-fork reps
#   - two windows: adv-drive.sh A 7   &&   adv-drive.sh B 5
# usage: adv-drive.sh <tag> <iters>
set -u
REPO="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)"
HARNESS="${ADV_CONFIDENCE_GRID_BIN:-$REPO/target/release/examples/confidence_grid}"
ADV="${ADV_ADVERSARIAL_BIN:-$REPO/target/release/examples/adversarial_grid}"
[ -x "$ADV" ] || ADV="${ADV_ADVERSARIAL_BIN:-}"
GZIPPY="${ADV_GZIPPY_BIN:-$REPO/target/release/gzippy}"
RG_VEND=/tmp/recon/rg16.0-build/src/tools/rapidgzip
RG_UP=/tmp/recon/rg16.2-build/src/tools/rapidgzip
PIGZ=/tmp/recon/pigz-2.8
GZIP=/usr/bin/gzip
BZIP2=/usr/bin/bzip2
TWOBZ="${ADV_BZIPPY2_BZDECODE_BIN:?set ADV_BZIPPY2_BZDECODE_BIN (bzippy2 repo bzookeeper decode CLI)}"
RAW="${ADV_RAW_BIN:?set ADV_RAW_BIN (the audit raw fixture; e.g. /tmp/audit-fixtures/all-6.8m.bin)}"
FX="$(dirname "$RAW")"
BZ2="$FX/bz.text4M-s1.bz2"        # == bzippy2 grid's text4M/s1 stream at -b=600k? (-6 => 900k blocks? NO: -6 default block 900k)
BZP2=/tmp/adv-check/text4M-s1.salad

TAG="${1:?usage: adv-drive.sh <tag> <iters>}"
ITERS="${2:?}"
TSV="/tmp/adv-results/adv-grid-${TAG}.tsv"
mkdir -p /tmp/adv-results
: > "$TSV"
START=$(date -u +%FT%TZ)

"$REPO"/scripts/audit/adversarial-checks.sh > "${ADV_CHECK_LOG:-/tmp/adv-checks-last.log}" 2>&1 || { echo "FATAL: checks gate failed; no timed run." >&2; exit 1; }

# Fleet lock: the path convention is now FILE+flock (the live sibling audits
# use `flock /tmp/jz-fleet/bench.lock`); take an exclusive flock there. The
# mkdir-family siblings stay blocked while the path is a file, so both
# protocol families stay serialized against this window.
LOCK=/tmp/jz-fleet/bench.lock
[ -e "$LOCK" ] || : > "$LOCK"
exec 9>> "$LOCK"
echo "adv-drive $TAG: waiting for fleet flock $(date -u +%T)" >&2
flock -x 9
echo "adv-drive $TAG: lock acquired $(date -u +%T)" >&2

in1() { taskset -c 2 "$@" >/dev/null 2>&1; }
in4() { taskset -c 0-3 "$@" >/dev/null 2>&1; }

# CLI outer-fork timed rep: rows appended; stdout discarded; nanos from date.
cli_rep() { # $1 sec $2 codec $3 lvl $4 threads $5 in_len $6 out_len $7.. cmd
  local sec=$1 codec=$2 lvl=$3 th=$4 in_len=$5 out_len=$6; shift 6
  local pin=2; [ "$th" = 4 ] && pin=0-3
  local t0=$(date +%s%N)
  taskset -c $pin "$@" >/dev/null 2>&1
  local t1=$(date +%s%N)
  printf '%s\t%s\t%s\t%s\t%s\t%d\t%d\t%s\t%s\n' "$sec" "$codec" "$lvl" "$th" "$cifix" "$i" $((t1-t0)) "$in_len" "$out_len" >> "$TSV"
}

cifix=$GZIPPY   # cli rows report the fixture path each rep sets below

# ═══ dec-gzip: 12 producer streams × adversarial arms ═══════════════════════
for prod in gzippy libdeflate isal zlib zlibng miniz; do
  for shape in 6 9; do
    f="$FX/gz.$prod.$shape"; [ -f "$f" ] || continue
    cifix="gz.$prod.$shape"
    for c in zlibrs mzoxide libdeflate127 libdeflate125; do
      in1 $ADV dec-gzip $c --input "$f" --out 6994357 --iters "$ITERS" | sed "s#$FX/##" >> "$TSV"
    done
    for i in $(seq 1 "$ITERS"); do
      cli_rep dec-gzip rapidgzip0   0 1 "$(stat -c%s "$f")" 6994357 $RG_VEND -d -c "$f"
      cli_rep dec-gzip rapidgzip0T4 0 4 "$(stat -c%s "$f")" 6994357 $RG_VEND -d -c -P4 "$f"
      cli_rep dec-gzip rapidgzip2   0 1 "$(stat -c%s "$f")" 6994357 $RG_UP   -d -c "$f"
      cli_rep dec-gzip rapidgzip2T4 0 4 "$(stat -c%s "$f")" 6994357 $RG_UP   -d -c -P4 "$f"
      cli_rep dec-gzip pigz         0 1 "$(stat -c%s "$f")" 6994357 $PIGZ -d -c -p1 "$f"
      cli_rep dec-gzip pigzT4       0 4 "$(stat -c%s "$f")" 6994357 $PIGZ -d -c -p4 "$f"
      cli_rep dec-gzip gzip         0 1 "$(stat -c%s "$f")" 6994357 $GZIP -dc "$f"
      cli_rep dec-gzip gzippyT1     0 1 "$(stat -c%s "$f")" 6994357 $GZIPPY -d -c -p1 "$f"
      cli_rep dec-gzip gzippyT4     0 4 "$(stat -c%s "$f")" 6994357 $GZIPPY -d -c -p4 "$f"
    done
    in1 $HARNESS dec-gzip gzippy --input "$f" --out 6994357 --iters "$ITERS" --threads 1 | sed "s#$FX/##" >> "$TSV"
    in4 $HARNESS dec-gzip gzippy --input "$f" --out 6994357 --iters "$ITERS" --threads 0 | sed "s#$FX/##" >> "$TSV"
  done
done

# ═══ dec-deflate: 6 producer streams ════════════════════════════════════════
for prod in gzippy libdeflate isal zlib zlibng miniz; do
  f="$FX/defl.$prod.6"; [ -f "$f" ] || continue
  cifix="defl.$prod.6"
  for c in zlibrs mzoxide libdeflate127 libdeflate125; do
    in1 $ADV dec-deflate $c --input "$f" --out 6994357 --iters "$ITERS" | sed "s#$FX/##" >> "$TSV"
  done
  in1 $HARNESS dec-deflate gzippy --input "$f" --out 6994357 --iters "$ITERS" --threads 1 | sed "s#$FX/##" >> "$TSV"
  in4 $HARNESS dec-deflate gzippy --input "$f" --out 6994357 --iters "$ITERS" --threads 0 | sed "s#$FX/##" >> "$TSV"
done

# ═══ dec-zlib: ours' CLI-only container — rivals in-process, ours CLI ═══════
for lvl in 1 4 6 9; do
  f="$FX/ours.zlib.$lvl.zz"; [ -f "$f" ] || continue
  cifix="ours.zlib.$lvl.zz"
  for c in zlibrs mzoxide libdeflate127 libdeflate125; do
    in1 $ADV dec-zlib $c --input "$f" --out 6994357 --iters "$ITERS" | sed "s#$FX/##" >> "$TSV"
  done
  for i in $(seq 1 "$ITERS"); do
    cli_rep dec-zlib gzippyT1 "$lvl" 1 "$(stat -c%s "$f")" 6994357 $GZIPPY -d -z -c -p1 "$f"
    cli_rep dec-zlib gzippyT4 "$lvl" 4 "$(stat -c%s "$f")" 6994357 $GZIPPY -d -z -c -p4 "$f"
  done
done

# ═══ enc-gzip + enc-deflate on RAW (per-label 1,4,6,9) ═══════════════════════
for lvl in 1 4 6 9; do
  cifix="all-6.8m.bin"
  for c in zlibrs mzoxide libdeflate127 libdeflate125; do
    in1 $ADV enc-gzip $c --level "$lvl" --input "$RAW" --iters "$ITERS" | sed "s#$FX/##" >> "$TSV"
    in1 $ADV enc-deflate $c --level "$lvl" --input "$RAW" --iters "$ITERS" | sed "s#$FX/##" >> "$TSV"
  done
  in1 $HARNESS enc-gzip gzippy --level "$lvl" --input "$RAW" --iters "$ITERS" --threads 1 | sed "s#$FX/##" >> "$TSV"
  in1 $HARNESS enc-deflate gzippy --level "$lvl" --input "$RAW" --iters "$ITERS" --threads 1 | sed "s#$FX/##" >> "$TSV"
  in4 $HARNESS enc-gzip gzippy --level "$lvl" --input "$RAW" --iters "$ITERS" --threads 0 | sed "s#$FX/##" >> "$TSV"
  for i in $(seq 1 "$ITERS"); do
    cli_rep enc-gzip pigz    "$lvl" 1 6994357 "$(stat -c%s /tmp/adv-check/pigz.$lvl.p1.gz)" $PIGZ -c -p1 -$lvl "$RAW"
    cli_rep enc-gzip pigzT4  "$lvl" 4 6994357 "$(stat -c%s /tmp/adv-check/pigz.$lvl.p4.gz)" $PIGZ -c -p4 -$lvl "$RAW"
    cli_rep enc-gzip gzip    "$lvl" 1 6994357 "$(stat -c%s /tmp/adv-check/gzip.$lvl.gz)"    $GZIP -c -$lvl "$RAW"
    cli_rep enc-gzip gzippyT1 "$lvl" 1 6994357 "$(stat -c%s /tmp/adv-check/gzippy.$lvl.p1.gz)" $GZIPPY -c -p1 -$lvl "$RAW"
    cli_rep enc-gzip gzippyT4 "$lvl" 4 6994357 "$(stat -c%s /tmp/adv-check/gzippy.$lvl.p4.gz)" $GZIPPY -c -p4 -$lvl "$RAW"
  done
done

# ═══ zopfli: single-shot T1 run (its default iteration count) ═══════════════
cifix="all-6.8m.bin"
cli_rep enc-gzip zopfli 1 1 6994357 "$(stat -c%s /tmp/adv-check/zopfli.gz)" /tmp/recon/zopfli-bin --gzip -i 15 -c "$RAW"
# pigz -11 rides pigz's zopfli engine; one wall sample at default threads (already above via -11 check):
for i in 1 2 3; do
  cli_rep enc-gzip pigz11 11 1 6994357 "$(stat -c%s /tmp/adv-check/pigz11.p4.gz)" $PIGZ -11 -c -p4 "$RAW"
done

# ═══ bzip2 lane: bzippy2's byte-identical stream, this-box cross-check ═══════
cifix="bz.text4M-s1.bz2"
for c in bzip2rs; do
  in1 $ADV dec-bzip2 $c --input "$BZ2" --out 4194304 --iters "$ITERS" | sed "s#$FX/##" >> "$TSV"
done
for i in $(seq 1 "$ITERS"); do
  cli_rep dec-bzip2 bzippy2 6 1 "$(stat -c%s "$BZ2")" 4194304 /home/termag/termag/projects/bzippy2-audit/target/release/examples/bzdecode "$BZ2" 1
  cli_rep dec-bzip2 bzip2C  6 1 "$(stat -c%s "$BZ2")" 4194304 $BZIP2 -dc "$BZ2"
done

echo "# window $TAG complete $(date -u +%FT%TZ) (started $START)" >> "$TSV"
echo "WINDOW $TAG DONE → $TSV"
