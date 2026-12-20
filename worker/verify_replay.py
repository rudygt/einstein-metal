"""Compare completed private BRP replays without exporting science records."""
# SPDX-License-Identifier: GPL-2.0-only
import json
from pathlib import Path
import sys
from review import digest, differences, load


def compare_runs(left, right):
    a, b = Path(left), Path(right)
    if any(digest(a / n) != digest(b / n) for n in ("bank", "series.bin4", "zap")):
        raise ValueError("Inputs differ")
    for path in (a, b):
        if "called boinc_finish(0)" not in (path / "stderr.txt").read_text():
            raise ValueError("Missing completion marker")
    ref, rows = load(a), load(b)
    diff = differences(ref, rows)
    if any(diff["changed"][i] for i in (0, 1, 2, 3, 6)):
        raise ValueError("Candidate identity or order changed")
    if max(diff["max_printed_units"]) > 1:
        raise ValueError("Score exceeds one printed unit of variation")
    return dict(templates=len((a / "bank").read_bytes().splitlines()),
                candidates=len(rows), **diff)


if __name__ == "__main__":
    paths = sys.argv[1:]
    if len(paths) < 2 or len(paths) % 2:
        sys.exit("Pass one or more pairs of replay directories")
    print(json.dumps({f"{a} vs {b}": compare_runs(a, b)
                      for a, b in zip(paths[::2], paths[1::2])}, indent=2))
