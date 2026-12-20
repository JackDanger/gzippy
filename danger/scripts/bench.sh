#!/bin/bash
set -uo pipefail
if [ $# -lt 3 ]; then
  echo "usage: bench.sh ROUNDS INPUT BINARY...
  INPUT is an uncompressed file; INPUT.gz beside it is what d1 and d4 decompress.
  Rounds interleave the binaries; round 1 checks every output against INPUT." >&2
  exit 2
fi
rounds=$1
input=$(readlink -f "$2")
shift 2
[ -f "$input.gz" ] || { echo "bench.sh: $input.gz is missing; make it with gzip -6 -k $input" >&2; exit 1; }
scratch=$(mktemp -d)
trap 'find "$scratch" -delete' EXIT
expected=$(sha256sum < "$input" | cut -c1-64)
workloads=("d1:-d -c -p1:$input.gz" "d4:-d -c -p4:$input.gz" "c1:-1 -c -p4:$input" "c6:-6 -c -p4:$input")
for round in $(seq 1 "$rounds"); do
  for workload in "${workloads[@]}"; do
    name=${workload%%:*}
    rest=${workload#*:}
    arguments=${rest%%:*}
    source=${rest#*:}
    for binary in "$@"; do
      start=$EPOCHREALTIME
      timeout 900 "$binary" $arguments < "$source" > "$scratch/out" 2> "$scratch/err"
      status=$?
      end=$EPOCHREALTIME
      check=ok
      if [ "$round" = 1 ]; then
        case $name in
          d*) [ "$(sha256sum < "$scratch/out" | cut -c1-64)" = "$expected" ] || check=MISMATCH ;;
          c*) [ "$(gzip -dc < "$scratch/out" 2>/dev/null | sha256sum | cut -c1-64)" = "$expected" ] || check=MISMATCH ;;
        esac
      fi
      echo "$round $name $binary $status $(awk "BEGIN { printf \"%.3f\", $end - $start }") $(stat -c %s "$scratch/out") $check"
    done
  done
done | tee "$scratch/all"
echo "--- medians (s)"
for key in $(awk '{ print $2 "|" $3 }' "$scratch/all" | sort -u); do
  workload=${key%%|*}
  binary=${key#*|}
  times=$(awk -v w="$workload" -v b="$binary" '$2 == w && $3 == b { print $5 }' "$scratch/all" | sort -n)
  count=$(echo "$times" | wc -l)
  echo "$workload $binary median $(echo "$times" | sed -n "$(( (count + 1) / 2 ))p") min $(echo "$times" | head -1) max $(echo "$times" | tail -1) n=$count"
done
