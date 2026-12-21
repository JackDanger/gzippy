#!/usr/bin/env bash
# Run the kernel on a temporary project so no machine-specific paths or
# compiled caches go into the checkout.
set -euo pipefail
here=$(cd "$(dirname "$0")" && pwd -P)
: "${ANTT_HOME:=$here/../../danger-rattle/antt}"
: "${ANTT:=$ANTT_HOME/target/release/antt}"
if [[ ! -x "$ANTT" ]]; then ANTT=$(command -v "$ANTT" || command -v antt || true); fi
if [[ ! -x "$ANTT" || ! -d "$ANTT_HOME/lib/native" ]]; then
    echo 'Set ANTT_HOME to the antt directory in a Rattle checkout and ANTT to its built antt binary.' >&2
    exit 2
fi
work=$(mktemp -d "${TMPDIR:-/tmp}/gzippy-proofs.XXXXXXXX")
trap 'find "$work" -depth -delete' EXIT
cp -R "$here/src" "$work/src"
python3 - "$ANTT_HOME" "$work" <<'PY'
import json, pathlib, sys
lib = pathlib.Path(sys.argv[1]).resolve() / "lib"
project = {"name":"gzippy_proofs", "mounts":{"std":str(lib), "native":str(lib / "native")},
           "native-extensions":["nat"]}
(pathlib.Path(sys.argv[2]) / "antt-project.json").write_text(json.dumps(project))
PY
"$ANTT" check --no-cache "$work/src"
