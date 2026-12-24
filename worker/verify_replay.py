"""Compare completed private BRP replays without exporting science records."""
# SPDX-License-Identifier: GPL-2.0-only
import json
from pathlib import Path
import sys
from review import digest, differences, load


def compare_runs(left, right, max_units=1):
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
    if max(diff["max_printed_units"]) > max_units:
        raise ValueError(f"Score exceeds {max_units} printed unit(s) of variation")
    return dict(templates=len((a / "bank").read_bytes().splitlines()),
                candidates=len(rows), **diff)


if __name__ == "__main__":
    paths = sys.argv[1:]
    max_units = 1
    if paths[:1] == ["--max-units"]:
        max_units = int(paths[1])
        paths = paths[2:]
    if len(paths) < 2 or len(paths) % 2:
        sys.exit("Pass one or more pairs of replay directories")
    print(json.dumps({f"{a} vs {b}": compare_runs(a, b, max_units)
                      for a, b in zip(paths[::2], paths[1::2])}, indent=2))
