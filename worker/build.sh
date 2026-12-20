#!/bin/bash
# SPDX-License-Identifier: GPL-2.0-only
# Run in a new private scratch directory on an Apple Silicon Mac.
set -euo pipefail
umask 077
here=$(cd "$(dirname "$0")" && pwd)
if [[ -e worker || -e src || -e metal-cpp || -e VkFFT-1.3.4 ]]; then
    echo "Use a fresh scratch directory" >&2
    exit 1
fi
python3 "$here/../metal/prepare.py"
cp "$here/../metal/direct-spectrum.patch" .
mkdir worker
cd worker
fetch() {
    curl -fsSL --retry 2 --proto '=https' "$1" -o "$2"
    echo "$3  $2" | shasum -a 256 -c -
}
fetch https://ftp.gnu.org/gnu/gsl/gsl-2.7.tar.gz gsl.tgz efbbf3785da0e53038be7907500628b466152dbc3c173a87de1b5eba2e23602b
fetch https://www.fftw.org/fftw-3.3.10.tar.gz fftw.tgz 56c932549852cddcfafdab3820b0200c7742675be92179e59e6215b340e26467
fetch 'https://gitlab.aei.uni-hannover.de/api/v4/projects/einsteinathome%2Fboinc/repository/archive.tar.gz?sha=current_brp_apps' boinc.tgz d362e4efffc92a45c0fd4d3db5c7c33e832f4756585e4ee760ffa8aaebcb5d32
unzip -oq ../brp.zip 'src/*.c' 'src/*.cpp' 'src/*.h' 'src/metal/*' patches/boinc.boinc_api.h.patch -x 'src/cuda/*' 'src/opencl/*'
tar -xzf gsl.tgz
tar -xzf fftw.tgz
mkdir boinc obj
tar -xzf boinc.tgz -C boinc --strip-components=1
patch boinc/api/boinc_api.h <patches/boinc.boinc_api.h.patch
cp boinc/clientgui/mac/config.h boinc/
echo '#define SVN_VERSION "0b6f3678e58ebfa075f88803933c85c685b74a2f"' >boinc/svn_version.h
ln -s lib boinc/boinc
prefix="$PWD/local"
(cd gsl-2.7 && ./configure --disable-shared --enable-static --prefix="$prefix" && make -j2 && make install) >gsl.log 2>&1
(cd fftw-3.3.10 && ./configure --disable-shared --enable-static --enable-float --prefix="$prefix" CFLAGS="-O3 -fomit-frame-pointer -fstrict-aliasing -ffast-math" && make -j2 && make install) >fftw.log 2>&1
bash "$here/boincbuild.sh" >boinc.log 2>&1
bash "$here/compile.sh" >compile.log 2>&1
shasum -a 256 direct/worker
