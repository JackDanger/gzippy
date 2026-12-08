#!/usr/bin/env python3
"""Summarize the criterion grid from `cargo bench --features ffi-anchor --bench ffi_anchor`.

Reads target/criterion/<section>_<class>_<size>/<arm>/new/estimates.json and prints a
markdown table: per cell, each arm's median (ms per 5-seed iteration) and ours/anchor.
Usage: python3 -I study/ffi_anchor_summarize.py [target/criterion]
"""
import json
import os
import sys

root = sys.argv[1] if len(sys.argv) > 1 else "target/criterion"
SECTIONS = ["hc_walk_d6", "hc_walk_d35", "hc_walk_d600", "hc_fill", "ht_walk", "emit", "crc32", "adler32"]
rows = []
for d in sorted(os.listdir(root)):
    sec = next((s for s in SECTIONS if d.startswith(s + "_")), None)
    if sec is None:
        continue
    cls, size = d[len(sec) + 1:].rsplit("_", 1)
    arms = {}
    for arm in os.listdir(os.path.join(root, d)):
        p = os.path.join(root, d, arm, "new", "estimates.json")
        if os.path.exists(p):
            with open(p) as f:
                arms[arm] = json.load(f)["median"]["point_estimate"] / 1e6
    if "ours" in arms:
        rows.append((SECTIONS.index(sec), int(size.rstrip("MiB")), cls, sec, size, arms))
rows.sort()
print("| section | class | size | ours ms | libdeflate ms | ours/libdeflate | isa-l ms | ours/isa-l |")
print("|---|---|---|---:|---:|---:|---:|---:|")
for _, _, cls, sec, size, a in rows:
    o, l, i = a.get("ours"), a.get("libdeflate"), a.get("isa-l")
    fmt = lambda x: f"{x:.2f}" if x is not None else "-"
    r = lambda x: f"{o / x:.3f}" if x else "-"
    print(f"| {sec} | {cls} | {size} | {fmt(o)} | {fmt(l)} | {r(l)} | {fmt(i)} | {r(i)} |")
