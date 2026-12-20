#!/bin/bash
set -uo pipefail
if [ $# -lt 1 ]; then
  echo "usage: qemu-gates.sh BINARY [QEMU_CPU]...
  Runs the decode gate (m1-gate.sh) and the compression gate (m3-gate.sh) on BINARY, a gzippy
  built for another architecture, under qemu-user, at -p1 and -p4, once per QEMU_CPU
  (default cortex-a72 and max). QEMU names the emulator (default qemu-aarch64). REF is the
  native build both gates compare against. WORK holds the runs." >&2
  exit 2
fi
here=$(readlink -f "$(dirname "$0")")
root=$(dirname "$(dirname "$here")")
binary=$(readlink -f "$1")
shift
cpus=("$@")
[ ${#cpus[@]} -gt 0 ] || cpus=(cortex-a72 max)
QEMU=${QEMU:-qemu-aarch64}
W=${WORK:-$root/target/danger/qemu-gates}
mkdir -p "$W"
status=0
for cpu in "${cpus[@]}"; do
  wrapper=$W/$cpu/gzippy
  mkdir -p "$W/$cpu"
  printf '#!/bin/sh\nexec %q -cpu %q -0 "$0" %q "$@"\n' "$(command -v "$QEMU")" "$cpu" "$binary" > "$wrapper.new"
  chmod +x "$wrapper.new"
  mv "$wrapper.new" "$wrapper"
  for threads in 1 4; do
    echo "== $cpu: decode gate at -p$threads"
    THREADS=$threads OURS=$wrapper WORK=$W/$cpu/decode-p$threads "$here/m1-gate.sh" 2>&1 | tail -n 20 || status=1
  done
  echo "== $cpu: compression gate"
  THREADS="1 4" OURS=$wrapper WORK=$W/$cpu/compress "$here/m3-gate.sh" 2>&1 | tail -n 40 || status=1
done
exit $status
