#!/usr/bin/env bash
# Run the kernel on a temporary project so no machine-specific paths or
# compiled caches go into the checkout.
set -euo pipefail
here=$(cd "$(dirname "$0")" && pwd -P)
: "${ANTT_HOME:=$here/../../danger/rattle/antt}"
if [[ ! -d "$ANTT_HOME/lib/native" ]]; then
    echo 'Cannot find the AnTT library. Clone https://github.com/JackDanger/danger beside gzippy or set ANTT_HOME to its rattle/antt directory.' >&2
    exit 2
fi
if [[ -n "${ANTT:-}" ]]; then
    if ! command -v "$ANTT" >/dev/null; then
        echo "Cannot run ANTT=$ANTT. Set it to an executable or unset it to build the checker." >&2
        exit 2
    fi
    checker=("$ANTT")
elif [[ -x "$ANTT_HOME/target/release/antt" ]]; then
    checker=("$ANTT_HOME/target/release/antt")
elif [[ -f "$ANTT_HOME/Cargo.toml" ]] && command -v cargo >/dev/null; then
    checker=(cargo run --locked --manifest-path "$ANTT_HOME/Cargo.toml" -p antt --bin antt --)
elif command -v antt >/dev/null; then
    checker=(antt)
else
    echo 'Install Cargo to build the checker automatically or set ANTT to a built antt executable.' >&2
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
"${checker[@]}" check --no-cache "$work/src"
