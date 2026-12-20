#!/bin/bash
set -uo pipefail
real=${MIR_LLVM_REAL:?MIR_LLVM_REAL must name the mir-llvm binary}
"$real" "$@" || exit $?
output=
previous=
for argument in "$@"; do
  [ "$previous" = --output ] && output=$argument
  previous=$argument
done
[ -n "$output" ] || exit 0
for global in rattle_input_bounds:6 rattle_input_bytes:1 rattle_input_pointers:1; do
  name=${global%%:*}
  words=${global##*:}
  if grep -q "@$name\b" "$output" && ! grep -q "^@$name = " "$output"; then
    echo "@$name = external global [$words x i64]" >> "$output"
  fi
done
