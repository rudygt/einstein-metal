"""Check the ordered scientific record from two completed BRP4A runs."""
# SPDX-License-Identifier: GPL-2.0-only
from pathlib import Path
import math
import hashlib
import sys


def load(directory):
    run = Path(directory)
    content = (run / "results.cand0").read_bytes()
    lines = content.splitlines()
    if not lines or lines[-1] != b"%DONE%":
        raise ValueError(f"{directory} has no completion marker")
    rows = []
    for line in lines[:-1]:
        if line.startswith(b"%") or not line.strip():
            continue
        fields = line.split()
        if len(fields) != 7 or not all(math.isfinite(float(x)) for x in fields):
            raise ValueError("Invalid candidate")
        rows.append(line)
    if not rows:
        raise ValueError("No candidates")
    return rows


def compare(left, right):
    for filename in ("bank", "series.bin4", "zap"):
        if (Path(left)/filename).read_bytes() != (Path(right)/filename).read_bytes():
            raise ValueError("Different input " + filename)
    a, b = load(left), load(right)
    print(f"Reference rows {len(a)}, test rows {len(b)}")
    if a != b:
        print("Differing rows", sum(x != y for x, y in zip(a, b)) + abs(len(a)-len(b)))
        for i in range(7):
            diffs = [abs(float(x.split()[i])-float(y.split()[i])) for x,y in zip(a,b)]
            print(f"column {i+1}, maximum absolute difference {max(diffs):.9g}")
        raise ValueError("Scientific results differ")
    print("All ordered candidate rows matched exactly")
    print("Candidate SHA-256", hashlib.sha256(b"\n".join(a) + b"\n").hexdigest())


if __name__ == "__main__":
    compare(*sys.argv[1:])
