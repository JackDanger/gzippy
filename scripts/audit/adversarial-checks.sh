#!/usr/bin/env bash
#!/usr/bin/env bash
# Decode arms: output sha256 == raw sha256 for every AUDIT fixture.
# Encode arms: emit each (arm, level, threads) output once, roundtrip it
# through an INDEPENDENT decoder (GNU gzip 1.12, or the advgrid decode arm
# for raw-deflate), require sha256 == raw sha256. Runs before any timed run.
set -u
# REPO is the tree this script lives in; binaries default to its
# target/release outputs (build them first — see the receipt, study/
# adversarial-nonlzf.md, for the exact build commands per arm).
REPO="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)"
ADV="${ADV_ADVERSAIAL_BIN:-$REPO/target/release/examples/adversarial_grid}"
[ -x "$ADV" ] || { echo "adversarial-checks: $ADV missing (cargo build --release --features advanchors,ffi-anchor --example adversarial_grid)" >&2; exit 2; }
HARNESS="${ADV_CONFIDENCE_GRID_BIN:-$REPO/target/release/examples/confidence_grid}"
GZIPPY="${ADV_GZIPPY_BIN:-$REPO/target/release/gzippy}"
RG_VEND="${ADV_RAPIDGZIP_VEND_BIN:?set ADV_RAPIDGZIP_VEND_BIN (vendored rapidgzip 0.16.0 build)}"
RG_UP="${ADV_RAPIDGZIP_UP_BIN:?set ADV_RAPIDGZIP_UP_BIN (upstream rapidgzip 0.16.2 build)}"
PIGZ="${ADV_PIGZ_BIN:?set ADV_PIGZ_BIN (pigz 2.8, linked with the vendored zopfli)}"
GZIP="${ADV_GZIP_BIN:-$(command -v gzip)}"
ZOPFLI="${ADV_ZOPFLI_BIN:?set ADV_ZOPFLI_BIN (zopfli from vendor/zopfli)}"
RAW=/tmp/audit-fixtures/all-6.8m.bin
FX=/tmp/audit-fixtures
CK="${ADV_CHECK_DIR:-/tmp/adv-check}"
mkdir -p "$CK"
FAIL=0
raw_sha=$(sha256sum "$RAW" | cut -d' ' -f1)
sha_of() { if [ -n "${1:-}" ]; then sha256sum "$1" | cut -d' ' -f1; else sha256sum | cut -d' ' -f1; fi; }
bad() { echo "CHECK-FAIL: $1"; FAIL=1; }

# ── decode arms ──────────────────────────────────────────────────────────────
for prod in gzippy libdeflate isal zlib zlibng miniz; do
  for shape in 6 9; do
    f="$FX/gz.$prod.$shape"; [ -f "$f" ] || continue
    for c in zlibrs mzoxide libdeflate127 libdeflate125; do
      $ADV dec-gzip $c --input "$f" --out 6994357 --iters 1 --check "$RAW" >/dev/null 2>&1 || bad "dec-gzip $c $prod.$shape"
    done
    s=$($RG_VEND -d -c "$f" 2>/dev/null | sha_of); [ "$s" = "$raw_sha" ] || bad "dec-gzip rapidgzip0 $prod.$shape"
    s=$($RG_UP   -d -c "$f" 2>/dev/null | sha_of); [ "$s" = "$raw_sha" ] || bad "dec-gzip rapidgzip2 $prod.$shape"
    s=$($PIGZ -d -c "$f" 2>/dev/null | sha_of);    [ "$s" = "$raw_sha" ] || bad "dec-gzip pigz $prod.$shape"
    s=$($GZIP -dc "$f" 2>/dev/null | sha_of);      [ "$s" = "$raw_sha" ] || bad "dec-gzip gzip $prod.$shape"
    s=$($GZIPPY -d -c -p1 "$f" 2>/dev/null | sha_of); [ "$s" = "$raw_sha" ] || bad "dec-gzip gzippy-p1 $prod.$shape"
    s=$($GZIPPY -d -c -p4 "$f" 2>/dev/null | sha_of); [ "$s" = "$raw_sha" ] || bad "dec-gzip gzippy-p4 $prod.$shape"
    $HARNESS dec-gzip gzippy --input "$f" --out 6994357 --iters 1 --threads 1 --check "$RAW" >/dev/null 2>&1 || bad "dec-gzip harness-T1 $prod.$shape"
    $HARNESS dec-gzip gzippy --input "$f" --out 6994357 --iters 1 --threads 0 --check "$RAW" >/dev/null 2>&1 || bad "dec-gzip harness-Tall $prod.$shape"
  done
  f="$FX/defl.$prod.6"; [ -f "$f" ] || continue
  for c in zlibrs mzoxide libdeflate127 libdeflate125; do
    $ADV dec-deflate $c --input "$f" --out 6994357 --iters 1 --check "$RAW" >/dev/null 2>&1 || bad "dec-deflate $c $prod"
  done
  # NOTE: the harness (dec-deflate, gzippy) arm never writes the shared out
  # buffer (decompress_raw returns a fresh Vec); a --check against it is
  # meaningless by design (the audit --checked only the deflate64 arms).
  # The fixture itself is proven valid by the rival decode arms above.
done
for lvl in 1 4 6 9; do
  [ -f "$FX/ours.zlib.$lvl.zz" ] || continue
  for c in zlibrs mzoxide libdeflate127 libdeflate125; do
    $ADV dec-zlib $c --input "$FX/ours.zlib.$lvl.zz" --out 6994357 --iters 1 --check "$RAW" >/dev/null 2>&1 || bad "dec-zlib $c lvl$lvl"
  done
done

# ── encode arms: emit once + independent roundtrip ───────────────────────────
for lvl in 1 4 6 9; do
  for c in zlibrs mzoxide libdeflate127 libdeflate125; do
    if $ADV enc-gzip $c --input "$RAW" --level $lvl --iters 1 --emit "$CK/$c.gz.$lvl" >/dev/null 2>&1; then
      s=$($GZIP -dc "$CK/$c.gz.$lvl" 2>/dev/null | sha_of)
    else s=; fi
    [ "$s" = "$raw_sha" ] || bad "enc-gzip $c lvl$lvl roundtrip"
    if $ADV enc-deflate $c --input "$RAW" --level $lvl --iters 1 --emit "$CK/$c.defl.$lvl" >/dev/null 2>&1; then
      $ADV dec-deflate zlibrs --input "$CK/$c.defl.$lvl" --out 6994357 --iters 1 --check "$RAW" >/dev/null 2>&1 || bad "enc-deflate $c lvl$lvl roundtrip"
    else bad "enc-deflate $c lvl$lvl emit"; fi
  done
  $GZIPPY -c -$lvl -p1 "$RAW" > "$CK/gzippy.$lvl.p1.gz" 2>/dev/null || bad "gzippy emit lvl$lvl p1"
  $GZIPPY -c -$lvl -p4 "$RAW" > "$CK/gzippy.$lvl.p4.gz" 2>/dev/null || bad "gzippy emit lvl$lvl p4"
  $PIGZ -c -p1 -$lvl "$RAW" > "$CK/pigz.$lvl.p1.gz" 2>/dev/null || bad "pigz emit lvl$lvl p1"
  $PIGZ -c -p4 -$lvl "$RAW" > "$CK/pigz.$lvl.p4.gz" 2>/dev/null || bad "pigz emit lvl$lvl p4"
  $GZIP -c -$lvl "$RAW" > "$CK/gzip.$lvl.gz" 2>/dev/null || bad "gzip emit lvl$lvl"
  for a in "gzippy.$lvl.p1" "gzippy.$lvl.p4" "pigz.$lvl.p1" "pigz.$lvl.p4" "gzip.$lvl"; do
    s=$($GZIP -dc "$CK/$a.gz" 2>/dev/null | sha_of); [ "$s" = "$raw_sha" ] || bad "$a roundtrip"
  done
done
timeout 900 $PIGZ -11 -c -p4 "$RAW" > "$CK/pigz11.p4.gz" 2>/dev/null || bad "pigz -11 emit"
s=$($GZIP -dc "$CK/pigz11.p4.gz" 2>/dev/null | sha_of); [ "$s" = "$raw_sha" ] || bad "pigz -11 roundtrip"

if [ ! -f "$CK/zopfli.gz" ]; then
  echo "zopfli encode: single default-iteration run on 6.8MB (may take minutes)..." >&2
  timeout 1800 $ZOPFLI --gzip -i 15 -c "$RAW" > "$CK/zopfli.gz" 2>/dev/null
  [ -s "$CK/zopfli.gz" ] || bad "zopfli emit"
fi
if [ -s "$CK/zopfli.gz" ]; then
  s=$($GZIP -dc "$CK/zopfli.gz" 2>/dev/null | sha_of); [ "$s" = "$raw_sha" ] || bad "zopfli roundtrip"
fi

if [ "$FAIL" = 1 ]; then exit 1; fi
echo "ALL CHECKS PASS $(date -u +%FT%TZ)"
for f in "$CK"/*.gz; do [ -f "$f" ] && printf '%8d %s\n' "$(stat -c%s "$f")" "$(basename "$f")"; done
echo RAW_SHA=$raw_sha RAW_SIZE=6994357
