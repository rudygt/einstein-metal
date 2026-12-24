#!/bin/bash
# SPDX-License-Identifier: GPL-2.0-only
set -eu
variant=${1:-direct}
case "$variant" in
    direct|baseline|batch|harmonics|check|paced|trace|trace24|trace20|joined|joined20|joined20tune|joined20groups|adaptive|release20|defaultfft|fused|fusedcheck) ;;
    *) echo "Unknown worker variant" >&2; exit 2 ;;
esac
mkdir -p "$variant"
if [[ -e "$variant/worker" ]]; then
    echo "Refusing to overwrite an existing executable" >&2
    exit 1
fi
mkdir "build-$variant"
cp -R src/. "build-$variant/"
here=$(cd "$(dirname "$0")" && pwd)
if [[ $variant != baseline ]]; then
    patch -p2 -d "build-$variant" < ../direct-spectrum.patch
fi
case "$variant" in
    trace|trace24|trace20|joined|joined20|joined20tune|joined20groups|adaptive|release20|defaultfft|fused|fusedcheck) base=paced ;;
    *) base=$variant ;;
esac
if [[ $base == batch || $base == harmonics || $base == check || $base == paced ]]; then
    patch -p1 -d "build-$variant" < "$here/../opt/batch.patch"
fi
hs_source=demod_binary_hs_cpu.c
if [[ $base == harmonics || $base == check || $base == paced ]]; then
    hs_source=
    patch -p1 -d "build-$variant" < "$here/../opt/harmonics.patch"
fi
if [[ $base == paced ]]; then
    patch -p1 -d "build-$variant" < "$here/../opt/pace.patch"
fi
is_adaptive=
is_fused=
case "$variant" in
    adaptive|defaultfft) is_adaptive=1 ;;
    fused|fusedcheck) is_adaptive=1; is_fused=1 ;;
esac
if [[ $variant == release20 || -n $is_adaptive ]]; then
    patch -p1 -d "build-$variant" < "$here/../release/worker.patch"
fi
if [[ $variant == trace* || $variant == joined* ]]; then
    patch -p1 -d "build-$variant" < "$here/../profile/timing.patch"
    cp "$here/../profile/"{timing,gpu}.hpp "build-$variant/"
fi
if [[ $variant == trace24 || $variant == trace20 || $variant == joined* ]]; then
    patch -p1 -d "build-$variant" < "$here/../profile/interval.patch"
fi
if [[ $variant == joined* ]]; then
    patch -p1 -d "build-$variant" < "$here/../profile/join.patch"
fi
if [[ $variant == joined20* || $variant == trace20 ]]; then
    patch -p1 -d "build-$variant" < "$here/../profile/shorter.patch"
fi
if [[ $variant == joined20tune || $variant == joined20groups ]]; then
    patch -p1 -d "build-$variant" < "$here/../tune/plans.patch"
fi
if [[ $variant == joined20groups ]]; then
    patch -p1 -d "build-$variant" < "$here/../tune/groups.patch"
fi
frameworks=(-framework Metal)
defines=()
if [[ -n $is_adaptive ]]; then
    patch -p1 -d "build-$variant" < "$here/../adaptive/worker.patch"
    cp "$here/../adaptive/"{adaptive,policy}.hpp "build-$variant/"
    frameworks+=(-framework IOKit)
fi
if [[ $variant == defaultfft ]]; then
    patch -p1 -d "build-$variant" < "$here/../adaptive/default-fft.patch"
fi
if [[ -n $is_fused ]]; then
    # These replace the Metal host code, shader and pacing policy from the earlier patches.
    cp "$here/../fused/"demod_binary_metal.{cpp,metal} "build-$variant/metal/"
    cp "$here/../fused/policy.hpp" "build-$variant/"
    if [[ $variant == fused ]]; then
        defines+=(-DERP_M2OPT_RELEASE104)
    else
        defines+=(-DERP_VARIANT_m2opt_check)
    fi
fi
cd "build-$variant"
printf '#define ERP_GIT_VERSION "local-metal-%s-v1-base-f08178e2b27a"\n' "$variant" >erp_git_version.h
python3 - <<'PY'
from pathlib import Path
src = Path("metal/demod_binary_metal.cpp")
shader = src.with_suffix(".metal").read_text()
Path("embedded.h").write_text('static const char sourceMSL[] = R"MSL(' + shader + ')MSL";\n')
code = src.read_text()
if '#include "embedded.h"' in code:
    raise SystemExit  # The fused source already compiles the embedded shader.
code = code.replace('#include <default.metallib.h>', '#include "embedded.h"')
a = code.index('  // load serialized Metal library')
b = code.index('  if (!library)', a)
code = code[:a] + """  // Compile the embedded kernel using the release's math options.
  NS::Error *details = nullptr;
  auto options = MTL::CompileOptions::alloc()->init();
  options->setLanguageVersion(MTL::LanguageVersion3_0);
  options->setFastMathEnabled(false);
  library = device->newLibrary(NS::String::string(sourceMSL, NS::UTF8StringEncoding), options, &details);
  options->release();
""" + code[b:]
src.write_text(code)
PY
clang++ -O3 -std=c++17 -D"ERP_VARIANT_$variant" ${defines[@]+"${defines[@]}"} -DNDEBUG -DLOGLEVEL=info -DHAVE_INLINE -DBOINCIFIED -DUSE_METAL -DVKFFT_BACKEND=5 \
  -I. -I../local/include -I../boinc -I../boinc/lib -I../boinc/api -I"$(xcrun --show-sdk-path)/usr/include/libxml2" \
  -isystem ../../metal-cpp -isystem ../../VkFFT-1.3.4/vkFFT \
  -x c++ demod_binary.c metal/demod_binary_metal.cpp $hs_source hs_common.c rngmed.c erp_boinc_ipc.cpp erp_getopt.c erp_getopt1.c erp_utilities.cpp erp_boinc_wrapper.cpp \
  -x none ../libboinc.a ../local/lib/{libgsl,libgslcblas,libfftw3f}.a -lxml2 -lz \
  -framework Foundation -framework QuartzCore "${frameworks[@]}" -o "../$variant/worker"
codesign --verify "../$variant/worker"
