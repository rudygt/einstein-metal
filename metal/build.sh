#!/bin/sh
# SPDX-License-Identifier: GPL-2.0-only
set -eu
here=$(cd "$(dirname "$0")" && pwd)
python3 "$here/prepare.py" "$@"
clang++ -O3 -std=c++17 -DVKFFT_BACKEND=5 -DUSE_METAL -I. -isystem metal-cpp -isystem VkFFT-1.3.4/vkFFT \
  "$here/bench.cpp" -framework Foundation -framework QuartzCore -framework Metal -o bench
