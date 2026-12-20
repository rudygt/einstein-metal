"""Generate two FFT implementations from a verified Einstein@Home BRP release."""
# SPDX-License-Identifier: GPL-2.0-only
from pathlib import Path
import hashlib
import re
import subprocess
import sys
import zipfile

HERE = Path(__file__).resolve().parent
SRC = Path("src/metal/demod_binary_metal.cpp")
FILES = [
    ("brp.zip", "4355f84421b8806dd10b9050a578de1fc9c226997453e44ebe7b2177326a468c",
     "https://einsteinathome.org/brp-src-release.zip"),
    ("m.zip", "0afd87ca851465191ae4e3980aa036c7e9e02fe32e7c760ac1a74244aae6023b",
     "https://developer.apple.com/metal/cpp/files/metal-cpp_macOS13.3_iOS16.4.zip"),
    ("vk.tgz", "b61055393adb3adc79009fe12401cbfbbdfba584e665e9c35fcbf4b32fb31f30",
     "https://codeload.github.com/DTolm/VkFFT/tar.gz/refs/tags/v1.3.4"),
]


def fetch():
    for name, digest, url in FILES:
        path = Path(name)
        if not path.exists():
            subprocess.run(["curl", "--proto", "=https", "-fsSL", url, "-o", name], check=True)
        checksum = hashlib.sha256()
        with path.open("rb") as f:
            for chunk in iter(lambda: f.read(1024 * 1024), b""):
                checksum.update(chunk)
        if checksum.hexdigest() != digest:
            sys.exit(f"Unexpected {name} checksum. Check upstream for a new release.")
    with zipfile.ZipFile("brp.zip") as z:
        for name in [SRC, SRC.with_suffix(".metal"), SRC.with_suffix(".h"), "src/demod_binary.h",
                     "src/erp_utilities.h", "src/structs.h", "src/diptr.h"]:
            z.extract(str(name))
    subprocess.run(["unzip", "-oq", "m.zip", "metal-cpp/*"], check=True)
    subprocess.run(["tar", "-xzf", "vk.tgz", "VkFFT-1.3.4/vkFFT"], check=True)


def extract(text, start, end):
    return text[text.index(start):text.index(end, text.index(start))]


def instrument(code):
    # Both variants use a per-call autorelease pool for transient Metal objects.
    code = re.sub(r"^  (copyCommandBuffer|blitCommandEncoder|commandBuffer|commandEncoder|encoder)->release\(\);\n",
                  "", code, flags=re.MULTILINE)
    code = re.sub(r"(  (\w+)->waitUntilCompleted\(\);)", r"\1\n  checkCompleted(\2);", code)
    return code.replace("  commandEncoder->endEncoding();",
                        "  if (res != VKFFT_SUCCESS) return res;\n  commandEncoder->endEncoding();")


def generate():
    original = SRC.read_text()
    subprocess.run(["patch", "-o", "patched.cpp", str(SRC), str(HERE / "direct-spectrum.patch")], check=True)
    modified = Path("patched.cpp").read_text()
    with Path("fft.inc").open("w") as out:
        out.write(original[:original.index('#include')])
        out.write("// Generated test excerpt with shared status checks and autorelease handling.\n")
        out.write(extract(original, "// globals", "int initialize_metal("))
        out.write(extract(original, "int set_up_fft(", "int run_fft("))
        for name, src in [("baseline", original), ("direct", modified)]:
            function = extract(src, "int run_fft(", "int tear_down_fft(")
            out.write(instrument(function).replace("int run_fft(", f"int {name}("))
        out.write(extract(original, "int tear_down_fft(", "int shutdown_metal("))


if __name__ == "__main__":
    if sys.argv[1:] != ["--prepared"]:
        if Path("src").exists():
            sys.exit("Run in a fresh scratch directory to avoid overwriting source.")
        fetch()
    generate()
