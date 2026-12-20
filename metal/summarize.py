"""Verify paired FFT measurements and summarize wall time at one transform size."""
# SPDX-License-Identifier: GPL-2.0-only
import csv
import math
import statistics
import sys


def summarize(files):
    baseline, direct = [], []
    size = None
    for path in files:
        with open(path, newline="") as stream:
            count = 0
            for count, row in enumerate(csv.DictReader(stream), 1):
                n = int(row["n"])
                a, b = float(row["baseline_ms"]), float(row["direct_ms"])
                if (size not in (None, n) or n < 1024 or n % 2
                        or int(row["pair"]) != count
                        or row["first"] != ("baseline" if count % 2 else "direct")
                        or int(row["compared_bins"]) != n // 2 + 1
                        or int(row["mismatches"]) != 0
                        or not (0 < a < math.inf and 0 < b < math.inf)):
                    sys.exit(f"{path}, pair {count} failed validation")
                size = n
                baseline.append(a)
                direct.append(b)
            if count == 0:
                sys.exit(f"No data in {path}")
    pairs = len(baseline)
    wins = sum(b < a for a, b in zip(baseline, direct))
    print(f"{size:,} points, {pairs} pairs, {pairs * (size // 2 + 1):,} bins matched")
    print(f"Direct was faster in {wins}/{pairs} pairs")
    for stat in (statistics.median, statistics.mean):
        a, b = stat(baseline), stat(direct)
        print(f"{stat.__name__}  {a:.3f} ms -> {b:.3f} ms  ({b/a - 1:+.1%})")


if __name__ == "__main__":
    if len(sys.argv) < 2:
        sys.exit("Usage: python3 summarize.py pairs.csv [more.csv ...]")
    summarize(sys.argv[1:])
