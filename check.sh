#!/bin/bash
# SPDX-License-Identifier: GPL-2.0-only
set -euo pipefail
cd "$(dirname "$0")"
scratch=$(mktemp -d)
trap 'rm -rf "$scratch"' EXIT
c++ -std=c++17 -O2 adaptive/test_policy.cpp -o "$scratch/test_policy"
"$scratch/test_policy"
c++ -std=c++17 -O2 fused/test_policy.cpp -o "$scratch/test_fused_policy"
"$scratch/test_fused_policy"
python3 -B worker/test_review.py
python3 -B metal/summarize.py benchmarks/m2-pairs-*.csv
python3 -B benchmarks/report.py
