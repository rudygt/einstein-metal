"""Recompute the before/after figures from the recorded M2 trials."""
# SPDX-License-Identifier: GPL-2.0-only
from pathlib import Path
from statistics import mean
import csv
import json

root = Path(__file__).resolve().parent
trials = [json.loads(row) for row in (root / "trials.jsonl").read_text().splitlines()]
checks = json.loads((root / "validation.json").read_text())
for row in trials:
    key = "sha256" if row["variant"] == "adaptive" else "release20"
    if row["sha256"] != checks[key]:
        raise ValueError("Binary mismatch between trials and comparisons")

with (root / "early-replays.csv").open(newline="") as f:
    early = list(csv.DictReader(f))

full = early + [row for row in trials if row["templates"] == 6662]
if any(int(row["templates"]) != 6662 or int(row["candidates"]) != 100 for row in full):
    raise ValueError("Unexpected full replay dimensions")
elapsed = {row["variant"]: float(row["elapsed_s"]) for row in full}
if len(elapsed) != len(full):
    raise ValueError("Duplicate full replay variant")
official = mean([elapsed["stock"], elapsed["repeat"]])
elapsed["official"] = official
print("6,662 templates, different load conditions across runs")
for variant in ("official", "baseline", "direct", "paced", "release20", "adaptive"):
    seconds = elapsed[variant]
    print(f"{variant:9} | {seconds:6.2f} s | {6662/seconds:.2f} templates/s | "
          f"{official/seconds:.2f}× official throughput")
print(f"Adaptive elapsed time vs official mean: {elapsed['adaptive']/official-1:+.1%}\n")

for count in sorted({row["templates"] for row in trials}, reverse=True):
    times, energy = [], []
    for version in ("release20", "adaptive"):
        runs = [r for r in trials if r["templates"] == count and r["variant"] == version]
        times.append(mean(r["elapsed_s"] for r in runs))
        energy.append(mean(r["system_J"] for r in runs))
        print(f"{count:4} templates | {version:9} | n={len(runs)} | "
              f"{times[-1]:6.2f} s | {energy[-1]:7.2f} J")
    print(f"Throughput {times[0]/times[1]-1:+.1%}, system energy {energy[1]/energy[0]-1:+.1%}")

for name, diff in checks["comparisons"].items():
    if any(diff["changed"][i] for i in (0, 1, 2, 3, 6)) or max(diff["max_printed_units"]) > 1:
        raise ValueError(f"Outside the local comparison limits for {name}")
print(len(checks["comparisons"]), "recorded comparisons within local limits")
