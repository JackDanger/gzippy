"""Compile the same scheduling probe against any gzippy checkout without editing it."""
import json
import pathlib
import subprocess
import sys

if len(sys.argv) != 3:
    sys.exit("usage: build-probe.py CHECKOUT OUTPUT")
root = pathlib.Path(sys.argv[1]).resolve()
output = pathlib.Path(sys.argv[2]).resolve()
probe = pathlib.Path(__file__).with_name("scheduler_probe.dg").resolve()
cargo = subprocess.run(
    ["cargo", "build", "--lib", "--release", "--locked", "--message-format=json"],
    cwd=root, check=True, stdout=subprocess.PIPE, text=True,
)
paths = set()
for line in cargo.stdout.splitlines():
    record = json.loads(line)
    if record["reason"] == "compiler-artifact":
        for path in map(pathlib.Path, record["filenames"]):
            if path.suffix == ".rlib":
                paths.add(path.parent)
                if record["target"]["name"] == "gzippy":
                    library = path
    elif record["reason"] == "build-script-executed":
        paths.update(pathlib.Path(p.removeprefix("native=")) for p in record["linked_paths"])
flags = [flag for path in sorted(paths) for flag in ["-L", str(path)]]
subprocess.run([
    "rustc", "--edition=2021", "-O", "-Cpanic=abort", "-Clto=fat", "-Ccodegen-units=1",
    "--extern", f"gzippy={library}", *flags, str(probe), "-o", str(output),
], cwd=root, check=True)
