"""Check gzippy streams against Python gzip in both directions."""
import gzip
import os
import subprocess
import sys


def check(executable, data, threads):
    def run(mode, payload):
        return subprocess.run(
            [executable, mode, "-p", str(threads)], input=payload,
            stdout=subprocess.PIPE, check=True, timeout=45,
        ).stdout

    if gzip.decompress(run("-c", data)) != data:
        raise ValueError("gzippy compressed stream did not round-trip")
    if run("-dc", gzip.compress(data)) != data:
        raise ValueError("gzippy decoded the reference stream incorrectly")


if __name__ == "__main__":
    if len(sys.argv) != 2:
        sys.exit("usage: python3 danger/scripts/roundtrip.py PATH_TO_GZIPPY")
    for sample in (b"", b"x", b"abc123" * 1_500_000, os.urandom(5_000_000)):
        for workers in (1, 4):
            check(sys.argv[1], sample, workers)
        print(f"{len(sample):>9} bytes passed with 1 and 4 threads")
