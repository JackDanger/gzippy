"""Measure gzippy with interleaved fresh processes and validate output before timing."""
import argparse
import csv
import gzip
import hashlib
import pathlib
import random
import resource
import statistics
import subprocess
import tempfile
import time


def digest(stream):
    h = hashlib.sha256()
    for buf in iter(lambda: stream.read(1024 * 1024), b""):
        h.update(buf)
    return h.hexdigest()


def check(command, original):
    with tempfile.TemporaryFile() as output:
        subprocess.run(command, stdout=output, timeout=180, check=True)
        if original is None:  # Each scheduler probe checks its own output.
            return ""
        output.seek(0)
        if "-d" in command:
            actual = digest(output)
        else:
            with gzip.GzipFile(fileobj=output) as decoder:
                actual = digest(decoder)
        if actual != original:
            raise RuntimeError(f"incorrect output from {command}")
        output.seek(0)
        return digest(output)


def measure(command):
    before = resource.getrusage(resource.RUSAGE_CHILDREN)
    start = time.perf_counter_ns()
    process = subprocess.Popen(command, stdout=subprocess.DEVNULL)
    if process.wait() != 0:
        raise RuntimeError(f"failed run of {command}")
    wall = time.perf_counter_ns() - start
    after = resource.getrusage(resource.RUSAGE_CHILDREN)
    cpu = (after.ru_utime - before.ru_utime) + (after.ru_stime - before.ru_stime)
    return round(wall / 1e6, 4), round(cpu * 1e3, 4)


def workloads(args, root):
    n = str(args.workers)
    if args.gzip:
        cases = []
        for name, path in args.gzip:
            path = path.resolve(strict=True)
            with path.open("rb") as stream, gzip.open(path, "rb") as decoder:
                print(f"{name} gzip SHA256 {digest(stream)}", flush=True)
                expected = digest(decoder)
            cases.append((name, ["-n", "-c", "-p", n, "-d", str(path)], expected))
        return cases
    if args.source is None:
        return [("ring", ["ring", n], None), ("queue", ["queue", n], None)]
    data = args.source.resolve()
    with data.open("rb") as f:
        expected = digest(f)
        f.seek(0)
        small, medium = root / "small", root / "medium"
        small.write_bytes(f.read(1 << 20))
        f.seek(0)
        medium.write_bytes(f.read(32 << 20))
    compressed = root / "reference.gz"
    with compressed.open("wb") as out:
        subprocess.run(["gzip", "-n", "-6", "-c", str(data)], stdout=out, check=True)
    with small.open("rb") as f, medium.open("rb") as g:
        first, prefix = digest(f), digest(g)
    print(f"Input SHA256 {expected}. Reference gzip SHA256 {hashlib.sha256(compressed.read_bytes()).hexdigest()}.", flush=True)
    parallel = ["-n", "-c", "-p", n]
    return [
        ("two-blocks", [*parallel, "-1", "-b", "512", str(small)], first),
        ("many-blocks", [*parallel, "-1", "-b", "32", str(medium)], prefix),
        ("compress-1", [*parallel, "-1", str(data)], expected),
        ("compress-6", [*parallel, "-6", str(data)], expected),
        ("decompress", [*parallel, "-d", str(compressed)], expected),
        ("serial", ["-n", "-c", "-p", "1", "-1", str(data)], expected),
    ]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    inputs = parser.add_mutually_exclusive_group()
    inputs.add_argument("--source", type=pathlib.Path, help="raw corpus for gzippy, omit inputs for scheduler probes")
    inputs.add_argument("--gzip", action="append", nargs=2, metavar=("NAME", "FILE"),
                        help="decode an existing gzip stream, repeat for additional encodings")
    parser.add_argument("--workers", type=int, default=8)
    parser.add_argument("--rounds", type=int, default=11)
    parser.add_argument("--cases", help="comma-separated subset of the workloads")
    parser.add_argument("--csv", type=pathlib.Path, required=True)
    parser.add_argument("executables", nargs="+", help="LABEL=EXECUTABLE")
    args = parser.parse_args()
    if args.rounds < 1 or args.workers < 1:
        parser.error("rounds and workers must be positive")
    if args.gzip:
        names = {name for name, _ in args.gzip}
        if "" in names or "serial" in names or len(names) != len(args.gzip):
            parser.error("use a unique stream name other than 'serial' for each --gzip")
        args.gzip = [(name, pathlib.Path(path)) for name, path in args.gzip]
    bins = {}
    for label, path in (spec.split("=", 1) for spec in args.executables):
        if not label or label in bins:
            parser.error("use a unique label for each executable")
        bins[label] = str(pathlib.Path(path).resolve(strict=True))
    randomizer = random.Random(71)
    with tempfile.TemporaryDirectory() as scratch, args.csv.open("x", newline="") as f:
        writer = csv.writer(f, lineterminator="\n")
        writer.writerow(("workload", "workers", "round", "position", "build", "wall_ms", "cpu_ms", "validated_sha256"))
        cases = workloads(args, pathlib.Path(scratch))
        if args.cases:
            names = set(args.cases.split(","))
            if not names.issubset(case[0] for case in cases):
                parser.error("unknown workload name")
            cases = [case for case in cases if case[0] in names]
        for name, flags, expected in cases:
            hashes = {label: check([exe, *flags], expected) for label, exe in bins.items()}
            samples = {label: [] for label in bins}
            order = list(bins)
            for rnd in range(args.rounds):
                if rnd % len(bins) == 0:
                    randomizer.shuffle(order)
                else:
                    order = order[1:] + order[:1]
                for i, label in enumerate(order):
                    wall, cpu = measure([bins[label], *flags])
                    samples[label].append(wall)
                    writer.writerow((name, 1 if name == "serial" else args.workers, rnd + 1, i + 1,
                                     label, wall, cpu, hashes[label]))
                f.flush()
            print(name, *(f"{label} {statistics.median(values):.2f} ms" for label, values in samples.items()),
                  "same bytes" if len(set(hashes.values())) == 1 and expected else "", flush=True)


if __name__ == "__main__":
    main()
