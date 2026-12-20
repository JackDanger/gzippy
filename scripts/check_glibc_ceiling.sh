#!/usr/bin/env bash
# Fail if an ELF binary needs a newer glibc than the one given.
#
#   scripts/check_glibc_ceiling.sh <binary> <max-version>     e.g. target/release/gzippy 2.35
#
# A binary built against a new glibc silently stops loading on older distros:
# v1.1.0's only symbol past 2.34 was __isoc23_strtol (2.38), which glibc's own
# headers substitute for strtol, and it locked out Debian 12 and Ubuntu 22.04.
set -euo pipefail

[ $# -eq 2 ] || { echo "usage: $0 <binary> <max-glibc-version>" >&2; exit 64; }
binary=$1
max=$2

symbols=$(objdump -T "$binary" | grep -E 'GLIBC_[0-9]' || true)
[ -n "$symbols" ] || { echo "error: $binary has no versioned glibc symbols; is it a dynamic Linux binary?" >&2; exit 1; }
needs=$(grep -oE 'GLIBC_[0-9.]+' <<< "$symbols" | sed 's/GLIBC_//' | sort -Vu | tail -1)

if [ "$(printf '%s\n' "$needs" "$max" | sort -V | tail -1)" != "$max" ]; then
    echo "error: $binary needs glibc $needs, newer than the $max ceiling. Symbols at $needs:" >&2
    grep -F "GLIBC_$needs)" <<< "$symbols" | awk '{print "  " $NF}' >&2
    exit 1
fi
echo "$binary needs glibc $needs (ceiling $max)"
