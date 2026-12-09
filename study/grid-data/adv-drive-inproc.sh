#!/usr/bin/env bash
# adv-drive-inproc.sh — adversarial grid IN-PROCESS window (bench-only).
# Same discipline as adversarial-grid.sh (flock fleet lock, taskset, checks
# gate) but ONLY the in-process arms: advgrid(advanced arms) + the audited
# confidence_grid gzippy rows. CLI walls live in windows A/B (adversarial-grid.sh).
# usage: adv-drive-inproc.sh <tag> <iters>
set -u
REPO=/home/termag/termag/projects/gzippy-ad-vendor
HARNESS="${ADV_CONFIDENCE_GRID_BIN:-$REPO/target/release/examples/confidence_grid}"
ADV="${ADV_ADVERSARIAL_BIN:-/tmp/gzippy-adv-wt/target/release/examples/adversarial_grid}"
RAW=/tmp/audit-fixtures/all-6.8m.bin
FX=/tmp/audit-fixtures

TAG="${1:?usage: adv-drive-inproc.sh <tag> <iters>}"
ITERS="${2:?}"
TSV="/tmp/adv-results/adv-inproc-${TAG}.tsv"
mkdir -p /tmp/adv-results
: > "$TSV"

bash /tmp/adv-checks.sh > /tmp/adv-checks-last.log 2>&1 || { echo "FATAL: checks gate failed; no timed run." >&2; exit 1; }

LOCK=/tmp/jz-fleet/bench.lock
[ -e "$LOCK" ] || : > "$LOCK"
exec 9>> "$LOCK"
echo "adv-inproc $TAG: waiting for fleet flock $(date -u +%T)" >&2
flock -x 9
echo "adv-inproc $TAG: lock acquired $(date -u +%T)" >&2

in1() { taskset -c 2 "$@"; }
in4() { taskset -c 0-3 "$@"; }

# ── dec-gzip in-process: 12 fixtures × [advgrid arms + gzippy T1/T-all] ──
for prod in gzippy libdeflate isal zlib zlibng miniz; do
  for shape in 6 9; do
    f="$FX/gz.$prod.$shape"; [ -f "$f" ] || continue
    for c in zlibrs mzoxide libdeflate127 libdeflate125; do
      in1 $ADV dec-gzip $c --input "$f" --out 6994357 --iters "$ITERS" | sed "s#$FX/##" >> "$TSV"
    done
    in1 $HARNESS dec-gzip gzippy --input "$f" --out 6994357 --iters "$ITERS" --threads 1 | sed "s#$FX/##" >> "$TSV"
    in4 $HARNESS dec-gzip gzippy --input "$f" --out 6994357 --iters "$ITERS" --threads 0 | sed "s#$FX/##" >> "$TSV"
  done
done

# ── dec-deflate in-process ──────────────────────────────────────────────────
for prod in gzippy libdeflate isal zlib zlibng miniz; do
  f="$FX/defl.$prod.6"; [ -f "$f" ] || continue
  for c in zlibrs mzoxide libdeflate127 libdeflate125; do
    in1 $ADV dec-deflate $c --input "$f" --out 6994357 --iters "$ITERS" | sed "s#$FX/##" >> "$TSV"
  done
  in1 $HARNESS dec-deflate gzippy --input "$f" --out 6994357 --iters "$ITERS" --threads 1 | sed "s#$FX/##" >> "$TSV"
  in4 $HARNESS dec-deflate gzippy --input "$f" --out 6994357 --iters "$ITERS" --threads 0 | sed "s#$FX/##" >> "$TSV"
done

# ── dec-zlib in-process (rivals only; ours is CLI-only, covered in A/B) ─────
for lvl in 1 4 6 9; do
  f="$FX/ours.zlib.$lvl.zz"; [ -f "$f" ] || continue
  for c in zlibrs mzoxide libdeflate127 libdeflate125; do
    in1 $ADV dec-zlib $c --input "$f" --out 6994357 --iters "$ITERS" | sed "s#$FX/##" >> "$TSV"
  done
done

# ── enc-gzip/enc-deflate in-process, per-label 1/4/6/9 (T1) ─────────────────
for lvl in 1 4 6 9; do
  for c in zlibrs mzoxide libdeflate127 libdeflate125; do
    in1 $ADV enc-gzip $c --level "$lvl" --input "$RAW" --iters "$ITERS" | sed "s#$FX/##" >> "$TSV"
    in1 $ADV enc-deflate $c --level "$lvl" --input "$RAW" --iters "$ITERS" | sed "s#$FX/##" >> "$TSV"
  done
  in1 $HARNESS enc-gzip gzippy --level "$lvl" --input "$RAW" --iters "$ITERS" --threads 1 | sed "s#$FX/##" >> "$TSV"
  in1 $HARNESS enc-deflate gzippy --level "$lvl" --input "$RAW" --iters "$ITERS" --threads 1 | sed "s#$FX/##" >> "$TSV"
  in4 $HARNESS enc-gzip gzippy --level "$lvl" --input "$RAW" --iters "$ITERS" --threads 0 | sed "s#$FX/##" >> "$TSV"
done

# ── bzip2 lane in-process (bzip2rs decoder) ────────────────────────────────
BZ2="$FX/bz.text4M-s1.bz2"
[ -f "$BZ2" ] && in1 $ADV dec-bzip2 bzip2rs --input "$BZ2" --out 4194304 --iters "$ITERS" | sed "s#$FX/##" >> "$TSV"

echo "# in-proc window $TAG complete $(date -u +%FT%TZ)" >> "$TSV"
echo "IN-PROC WINDOW $TAG DONE → $TSV"
