#!/usr/bin/env python3
"""analyze-receipt.py — confidence-audit grid analyzer (bench-only).

Reads raw grid TSVs (stdout of scripts/audit/confidence-grid.sh and the
harness), emits the per-section per-competitor verdict table:

  section  codec  level  median_nanos  MB/s  verdict  margin %

Rows are PAIRED the way the runs ran: arms interleaved per (level, input),
so medians of equal-length sample sets compare directly. The verdict
thresholds follow the repo's rules (CLAUDE.md):
  - a wall delta under 5% is TIE-WITHIN-NOISE (unfrozen box: ±3-24%
    same-binary swing was measured);
  - >= 5% slower is WE-ARE-SLOWER with the margin;
  - otherwise OURS-UNDER.
Numbers stay hypothesis-tier shared-box numbers; the receipt says so.

usage: analyze-receipt.py <grid.tsv>+ [--md out.md]
"""
import argparse
import collections
import statistics
import sys

TIE_BAND = 0.05  # sub-5% wall delta on an unfrozen shared box = tie


def load(paths):
    rows = []  # (section, codec, level, threads, input, iter, nanos, in_len, out_len)
    for path in paths:
        with open(path) as fh:
            for line in fh:
                parts = line.rstrip("\n").split("\t")
                if len(parts) < 7 or parts[0].startswith("#"):
                    continue
                # driver shape: rival enc-zlib lvl iter nanos in out
                if parts[0] in ("libdeflate", "isal", "zlib", "zlibng", "miniz") and \
                   parts[1] in ("enc-zlib", "dec-zlib"):
                    rows.append((parts[1], parts[0], parts[2], 0, "",
                                 int(parts[3]), float(parts[4]),
                                 int(parts[5]), int(parts[6])))
                    continue
                if len(parts) == 9:
                    # harness shape: sec codec lvl threads input iter nanos in out
                    rows.append((parts[0], parts[1], parts[2], parts[3], parts[4],
                                 int(parts[5]), float(parts[6]),
                                 int(parts[7]), int(parts[8])))
                    continue
                if len(parts) == 7:
                    # ours-CLI shape: gzippy enc-zlib lvl iter1 nanos in out
                    it = int(parts[3].replace("iter", "") or 0)
                    rows.append((parts[1], "gzippy", parts[2], 0, "",
                                 it, float(parts[4]),
                                 int(parts[5]), int(parts[6])))
    return rows


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("tsv", nargs="+")
    ap.add_argument("--md", default=None)
    args = ap.parse_args()
    rows = load(args.tsv)

    # group: (section, level, threads, input-fixture) -> codec -> [nanos]
    by_cell = collections.defaultdict(lambda: collections.defaultdict(list))
    meta = {}
    for sec, codec, lvl, threads, fixture, _it, nanos, in_len, out_len in rows:
        key = (sec, lvl, str(threads), fixture)
        by_cell[key][codec].append(nanos)
        meta[(key, codec)] = (in_len, out_len)

    out = ["| section | level | threads | fixture | codec | median_MB_per_s | verdict | margin |",
           "|---|---|---|---|---|---|---|---|"]
    slow_rows = []
    for key in sorted(by_cell):
        sec, lvl, threads, fixture = key
        codecs = by_cell[key]
        fxname = fixture.rsplit("/", 1)[-1] if fixture else "cli"
        if "gzippy" not in codecs:
            out.append(f"| {sec} | {lvl} | {threads} | {fxname} | (no gzippy arm) | — | N-A | — |")
            continue
        ours = statistics.median(codecs["gzippy"])
        in_len, out_len = meta[(key, "gzippy")]
        rate = in_len / ours * 1e6 if ours > 0 else 0.0
        for codec in sorted(codecs):
            med = statistics.median(codecs[codec])
            if codec == "gzippy":
                out.append(f"| {sec} | {lvl} | {threads} | {fxname} | gzippy | {rate:.0f} | (baseline) | — |")
                continue
            margin = (med - ours) / ours * 100.0  # >0: ours faster
            verdict = ("OURS-UNDER" if margin >= TIE_BAND * 100
                       else "TIE-WITHIN-NOISE" if margin >= -TIE_BAND * 100
                       else "WE-ARE-SLOWER")
            if verdict == "WE-ARE-SLOWER":
                slow_rows.append((sec, codec, lvl, threads, -margin))
            out.append(f"| {sec} | {lvl} | {threads} | {fxname} | {codec} | "
                       f"{in_len / med * 1e6:.0f} | {verdict} | {margin:+.1f}% |")

    if args.md:
        with open(args.md, "w") as fh:
            fh.write("\n".join(out) + "\n")
    for line in out:
        print(line)
    if slow_rows:
        print("\nSLOWER ROWS:")
        for sec, codec, lvl, threads, margin in reversed(slow_rows):
            print(f"  {sec} {codec} L{lvl} T{threads}: ours slower by {margin:.1f}%")
    return 0


if __name__ == "__main__":
    sys.exit(main())
