"""Cross-check the actual shader's index and threshold logic on the CPU.

Supply the release source directory containing hs_common.c. No Metal required.
The host shims test shuffled lane order, not device synchronization or atomics.
"""
# SPDX-License-Identifier: GPL-2.0-only
from pathlib import Path
import re
import subprocess
import sys
import tempfile

HERE = Path(__file__).resolve().parent


def kernel():
    patch = (HERE / "harmonics.patch").read_text()
    additions = patch.split("+++ v3/metal/demod_binary_metal.metal", 1)[1]
    code = "\n".join(line[1:] for line in additions.splitlines() if line.startswith("+"))
    code = re.sub(r"\[\[.*?\]\]", "", code)
    code = re.sub(r"\b(device|kernel)\b", "", code)
    return code.replace("constant ", "const ")


if __name__ == "__main__":
    src = Path(sys.argv[1]).resolve()
    with tempfile.TemporaryDirectory() as work:
        Path(work, "shader.inc").write_text(kernel())
        subprocess.run(["c++", "-std=c++17", "-O2", "-fno-fast-math", "-ffp-contract=off",
                        "-I"+str(src), "-I"+work, "-x", "c++", str(src/"hs_common.c"),
                        str(HERE/"test_harmonics.cpp"), "-o", "test"], cwd=work, check=True)
        subprocess.run(["./test"], cwd=work, check=True)
