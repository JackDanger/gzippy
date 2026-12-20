#!/bin/bash
set -euo pipefail
if [ $# -ne 1 ]; then
  echo "usage: locked-source.sh CRATE  (prints the source directory of the version Cargo.lock pins; run cargo fetch first)" >&2
  exit 2
fi
repo=$(readlink -f "$(dirname "$0")/../..")
version=$(awk -v name="$1" '$1 == "name" && $3 == "\"" name "\"" { found = 1; next } found && $1 == "version" { gsub(/"/, "", $3); print $3; exit }' "$repo/Cargo.lock")
if [ -z "$version" ]; then
  echo "locked-source.sh: Cargo.lock has no $1" >&2
  exit 1
fi
for directory in "${CARGO_HOME:-$HOME/.cargo}"/registry/src/*/"$1-$version"; do
  if [ -d "$directory" ]; then
    echo "$directory"
    exit 0
  fi
done
echo "locked-source.sh: $1 $version is not in Cargo's registry; run cargo fetch" >&2
exit 1
