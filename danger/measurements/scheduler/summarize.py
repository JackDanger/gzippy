"""Verify the samples, then report medians and within-round differences."""
from collections import Counter, defaultdict
from csv import DictReader
from math import isfinite
from pathlib import Path
from re import fullmatch
from statistics import median


CASES = {"two-blocks", "many-blocks", "compress-1", "compress-6", "decompress"}
FULL_INPUT = {"compress-1", "compress-6", "decompress"}
PAIR_BUILDS = {"rustc", "rattle", "previous-llvm", "danger-llvm"}
MATCHED_BUILDS = {"rustc", "rustc-v3", "rattle", "danger-llvm"}
PORT_BUILDS = MATCHED_BUILDS | {"main", "before"}
ZEN_BUILDS = {"rustc", "rustc-zen", "rattle", "danger-llvm", "llvm-zen"}
DIRECT_BUILDS = MATCHED_BUILDS | {"no-asm"}
REUSE_BUILDS = MATCHED_BUILDS | {"previous-llvm", "writev"}
OFFSET_BUILDS = MATCHED_BUILDS | {"previous-llvm"}
STREAMS = {"silesia-alt", "logs", "mixed", "floats", "columnar"}


def summarize(name, rounds, baseline, candidate, expected=None, cases=CASES):
    builds = defaultdict(lambda: defaultdict(dict))
    hashes = defaultdict(set)
    order = defaultdict(set)
    positions = Counter()
    with Path(__file__).with_name(name + ".csv").open(newline="") as stream:
        for row in DictReader(stream):
            case, label = row["workload"], row["build"]
            samples = builds[case][label]
            i = int(row["round"])
            if i in samples or row.get("status", "0") != "0":
                raise ValueError(f"duplicate or unsuccessful run in {case} {label} round {i}")
            ms = float(row["wall_ms"])
            if not isfinite(ms) or ms <= 0:
                raise ValueError(f"invalid time in {case} {label} round {i}")
            samples[i] = ms
            if expected:
                position = int(row["position"])
                cpu = float(row["cpu_ms"])
                if (int(row["workers"]) != 8 or not isfinite(cpu) or cpu <= 0
                        or not 1 <= position <= len(expected) or position in order[case, i]):
                    raise ValueError(f"invalid sample in {name} {case} {label} round {i}")
                order[case, i].add(position)
                positions[case, label, position] += 1
            if name not in ("scheduler", "intel"):
                digest = row["validated_sha256"]
                if not fullmatch(r"[0-9a-f]{64}", digest):
                    raise ValueError(f"missing or invalid output digest in {name} {case}")
                hashes[case].add(digest)
    if not builds or (expected and set(builds) != cases):
        raise ValueError(f"missing workloads in {name}")
    print(f"{name} ({candidate} vs {baseline})")
    for case, results in builds.items():
        if expected and set(results) != expected:
            raise ValueError(f"unexpected builds for {case} in {name}")
        if case in hashes and len(hashes[case]) != 1:
            raise ValueError(f"unverified output or different bytes for {case}")
        if any(set(rows) != set(range(1, rounds + 1)) for rows in results.values()):
            raise ValueError(f"missing or extra rounds for {case}")
        if expected and rounds % len(expected) == 0:
            for label in expected:
                for position in range(1, len(expected) + 1):
                    if positions[case, label, position] != rounds // len(expected):
                        raise ValueError(f"unbalanced order in {name} {case} {label}")
        base, new = results[baseline], results[candidate]
        ratios = [new[i] / wall - 1 for i, wall in base.items()]
        times = ", ".join(
            f"{label} {median(samples.values()):.2f}" for label, samples in sorted(results.items())
        )
        elapsed = median(new.values()) / median(base.values())
        print(f"  {case}   {times} ms   time {elapsed-1:+.1%}   "
              f"throughput {1/elapsed:.3f}x   paired {median(ratios):+.1%}   "
              f"{sum(r < 0 for r in ratios)}/{rounds} faster")


def memory():
    cases = {"columnar", "mixed", "compress-1", "compress-6", "decompress"}
    builds = {"rustc", "writev", "previous-rattle", "danger-llvm", "rattle"}
    rows = defaultdict(dict)
    with Path(__file__).with_name("reuse-memory.csv").open(newline="") as stream:
        for row in DictReader(stream):
            key, i = (row["workload"], row["build"]), int(row["round"])
            values = int(row["minor_faults"]), float(row["kernel_s"]), int(row["max_rss_kib"])
            if i in rows[key] or not all(isfinite(x) and x >= 0 for x in values):
                raise ValueError("invalid memory measurement")
            rows[key][i] = values
    if set(rows) != {(case, build) for case in cases for build in builds}:
        raise ValueError("missing memory measurements")
    print("reuse-memory median minor faults, kernel seconds, peak RSS (KiB)")
    for key, values in sorted(rows.items()):
        if set(values) != set(range(1, 6)):
            raise ValueError("expected five rounds per build and workload")
        print(" ", *key, *map(median, zip(*values.values())))


def counters(name, builds):
    samples = defaultdict(dict)
    with Path(__file__).with_name(name + ".csv").open(newline="") as stream:
        for row in DictReader(stream):
            key = row["workload"], row["build"]
            i = int(row["round"])
            if i in samples[key]:
                raise ValueError(f"duplicate counter sample for {key} round {i}")
            values = int(row["instructions:u"]), int(row["cycles:u"])
            if min(values) <= 0:
                raise ValueError(f"invalid performance counters for {key} round {i}")
            samples[key][i] = values
    workloads = ("compress-1", "compress-6", "decompress")
    if set(samples) != {(w, b) for w in workloads for b in builds}:
        raise ValueError("incomplete set of performance counters")
    print(f"{name} AMD user instructions and cycles (billions)")
    for key, series in sorted(samples.items()):
        if set(series) != set(range(1, 6)):
            raise ValueError(f"missing or extra counter rounds for {key}")
        instructions, cycles = map(median, zip(*series.values()))
        print(f"  {key[0]} {key[1]}   {instructions / 1e9:.3f}   {cycles / 1e9:.3f}")


if __name__ == "__main__":
    for base, candidate in [("before", "danger-llvm"), ("before", "rustc"),
                            ("rustc", "danger-llvm"), ("main", "danger-llvm")]:
        summarize("combined-run", 24, base, candidate, PORT_BUILDS, FULL_INPUT)
        summarize("combined-streams", 12, base, candidate, PORT_BUILDS, STREAMS)
    for base in ("rustc-zen", "danger-llvm"):
        summarize("zen-cli", 20, base, "llvm-zen", ZEN_BUILDS, FULL_INPUT)
    summarize("native", 12, "before", "danger")
    summarize("portable", 12, "rustc", "danger-llvm")
    summarize("scheduler", 16, "before", "danger")
    summarize("chunks", 10, "default", "larger")
    summarize("intel", 11, "rustc", "danger-llvm")
    summarize("pairs", 20, "previous-llvm", "danger-llvm", PAIR_BUILDS)
    summarize("pairs", 20, "rustc", "danger-llvm", PAIR_BUILDS)
    summarize("pairs-intel", 16, "previous-llvm", "danger-llvm", PAIR_BUILDS)
    summarize("pairs-matched", 20, "rustc-v3", "danger-llvm", MATCHED_BUILDS)
    summarize("simd-enabled", 20, "rustc", "danger-llvm", MATCHED_BUILDS)
    summarize("arch-release", 20, "rustc", "danger-llvm", MATCHED_BUILDS | {"previous-rattle"})
    summarize("narrow", 20, "previous-llvm", "danger-llvm", OFFSET_BUILDS)
    summarize("narrow", 20, "rustc", "danger-llvm", OFFSET_BUILDS)
    summarize("streams", 10, "previous-llvm", "danger-llvm", OFFSET_BUILDS, STREAMS)
    summarize("direct-run", 20, "rustc", "danger-llvm", DIRECT_BUILDS)
    summarize("direct-streams", 10, "rustc", "danger-llvm", DIRECT_BUILDS, STREAMS)
    summarize("reuse-run", 24, "rustc", "danger-llvm", REUSE_BUILDS)
    summarize("reuse-streams", 12, "rustc", "danger-llvm", REUSE_BUILDS, STREAMS)
    summarize("reuse-streams", 12, "writev", "danger-llvm", REUSE_BUILDS, STREAMS)
    summarize("weights-streams", 48, "rustc", "danger-llvm", REUSE_BUILDS, {"floats"})
    memory()
    counters("pair-perf", PAIR_BUILDS)
    counters("narrow-perf", OFFSET_BUILDS)
