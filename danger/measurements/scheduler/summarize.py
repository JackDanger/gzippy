"""Verify the samples, then report medians and within-round differences."""
from collections import defaultdict
from csv import DictReader
from pathlib import Path
from statistics import median


def summarize(name, rounds, baseline, candidate):
    builds = defaultdict(lambda: defaultdict(dict))
    hashes = defaultdict(set)
    with Path(__file__).with_name(name + ".csv").open(newline="") as stream:
        for row in DictReader(stream):
            case, label = row["workload"], row["build"]
            samples = builds[case][label]
            i = int(row["round"])
            if i in samples or row.get("status", "0") != "0":
                raise ValueError(f"duplicate or unsuccessful run in {case} {label} round {i}")
            samples[i] = float(row["wall_ms"])
            if name in ("native", "portable", "chunks"):
                hashes[case].add(row["validated_sha256"])
    print(name)
    for case, results in builds.items():
        if case in hashes and (len(hashes[case]) != 1 or "" in hashes[case]):
            raise ValueError(f"unverified output or different bytes for {case}")
        if any(set(rows) != set(range(1, rounds + 1)) for rows in results.values()):
            raise ValueError(f"missing or extra rounds for {case}")
        base, new = results[baseline], results[candidate]
        ratios = [new[i] / wall - 1 for i, wall in base.items()]
        times = ", ".join(
            f"{label} {median(samples.values()):.2f}" for label, samples in sorted(results.items())
        )
        print(f"  {case}   {times} ms   paired {median(ratios):+.1%}   "
              f"{sum(r < 0 for r in ratios)}/{rounds} faster")


if __name__ == "__main__":
    summarize("native", 12, "before", "danger")
    summarize("portable", 12, "rustc", "danger-llvm")
    summarize("scheduler", 16, "before", "danger")
    summarize("chunks", 10, "default", "larger")
    summarize("intel", 11, "rustc", "danger-llvm")
