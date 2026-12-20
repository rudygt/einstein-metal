"""Measure full result variation against repeated runs of the stock binary.

This local review does not implement or replace Einstein@Home's validator.
"""
# SPDX-License-Identifier: GPL-2.0-only
from decimal import Decimal
from hashlib import sha256
from itertools import combinations
from pathlib import Path
import json
import sys
from compare import load


def digest(path):
    return sha256(path.read_bytes()).hexdigest()


def differences(ref, test):
    if len(ref) != len(test):
        raise ValueError("Candidate count changed")
    changed = [0] * 7
    maximum = [Decimal(0)] * 7
    last_places = [Decimal(0)] * 7
    for a, b in zip(ref, test):
        for index, (x, y) in enumerate(zip(a.split(), b.split())):
            if x == y:
                continue
            changed[index] += 1
            u, v = Decimal(x.decode()), Decimal(y.decode())
            delta = abs(u - v)
            maximum[index] = max(maximum[index], delta)
            # Power and significance are written with six significant digits (%g).
            unit = Decimal(1).scaleb(max(u.adjusted(), v.adjusted()) - 5)
            last_places[index] = max(last_places[index], delta / unit)
    return dict(changed=changed, max_abs=list(map(str, maximum)),
                max_printed_units=list(map(float, last_places)))


def review(root):
    references = [root / "stock", root / "repeat"] + sorted(root.glob("reference-*"))
    runs = references + [root / "direct", root / "baseline"]
    for name in ("series.bin4", "zap", "bank"):
        if len({digest(run / name) for run in runs}) != 1:
            raise ValueError("Inputs differ")
    if len({digest(r/"worker") for r in references}) != 1:
        raise ValueError("Stock binary changed")
    for run in runs:
        if "called boinc_finish(0)" not in (run/"stderr.txt").read_text():
            raise ValueError(f"{run} did not complete successfully")
    data = {r.name: load(r) for r in runs}
    pairs = list(combinations(data, 2))
    comparisons = {f"{a}_vs_{b}": differences(data[a], data[b]) for a,b in pairs}
    stock_names = {r.name for r in references}
    variable = {i for a,b in pairs if {a,b} <= stock_names
                for i,count in enumerate(comparisons[f"{a}_vs_{b}"]["changed"]) if count}
    # Require identical candidate identities and ordering. Allow a single
    # last-place change only in a score that varies between stock runs.
    ok = True
    for result in comparisons.values():
        for i, count in enumerate(result['changed']):
            if count and (i not in (4, 5) or i not in variable
                          or result['max_printed_units'][i] > 1):
                ok = False
    return dict(candidates=len(data["stock"]), templates=len((runs[0]/'bank').read_bytes().splitlines()),
                stock_runs=len(references), stock_sha256=digest(runs[0]/"worker"),
                direct_sha256=digest(root/"direct/worker"),
                comparisons=comparisons, within_stock_precision=ok)


if __name__ == "__main__":
    reports = [review(Path(folder)) for folder in sys.argv[1:]]
    print(json.dumps(reports, indent=2))
    if not reports or not all(r["within_stock_precision"] for r in reports):
        sys.exit(1)
