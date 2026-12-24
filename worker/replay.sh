#!/bin/bash
# SPDX-License-Identifier: GPL-2.0-only
# Run only against local copies. Standalone runs never upload candidates.
set -euo pipefail
umask 077
here=$(cd "$(dirname "$0")" && pwd)
if [[ $# -ne 4 ]]; then
    echo "Usage: replay.sh official-executable time-series.bin4 template.bank zap-file" >&2
    exit 2
fi
if [[ -e init_data.xml || -e ../init_data.xml ]]; then
    echo "Use a scratch directory outside BOINC." >&2
    exit 1
fi
for run in baseline direct release20 adaptive defaultfft fused; do
    if [[ ! -x "$run/worker" ]]; then
        echo "Build $run before replaying." >&2
        exit 1
    fi
done
mkdir inputs stock repeat
cp "$1" stock/worker
cp "$1" repeat/worker
cp "$2" inputs/series.bin4
cp "$3" inputs/bank
cp "$4" inputs/zap
for run in stock repeat baseline direct release20 adaptive defaultfft fused; do
    (
        cd "$run"
        if [[ -e init_data.xml || -e status.cpt || -e results.cand0 ]]; then
            echo "Refusing to overwrite an existing run" >&2
            exit 1
        fi
        cp ../inputs/{series.bin4,bank,zap} .
        /usr/bin/time -p ./worker -i series.bin4 -t bank -l zap -o results.cand0 -c status.cpt \
           -A 0.08 -P 3.0 -f 400.0 -W -z >out 2>log
    )
done
python3 "$here/verify_replay.py" stock repeat stock baseline stock direct \
    stock release20 stock adaptive repeat adaptive release20 adaptive stock defaultfft
# The fused FFT rounds differently. Significance can move by two printed units.
python3 "$here/verify_replay.py" --max-units 2 stock fused repeat fused
