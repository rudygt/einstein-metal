# Einstein@Home on Apple Silicon

Experimental Metal optimizations for **BRP4A**, the Einstein@Home binary radio pulsar search. This repository contains a patch series, a standalone FFT benchmark, offline worker builds and numerical checks. It is an independent volunteer project.

## What we measured

We ran the benchmarks on a 13-inch MacBook Pro (`Mac14,7`) with an Apple M2, a 10-core GPU and 16 GB of memory. The Mac was plugged in throughout testing.

The official worker averaged **332.19 seconds** to search 6,662 orbital templates. Our adaptive worker finished the same input in **130.79 seconds** and returned the same 100 candidate identities in the same order.

In these runs, version 1.02 processed **2.54× as many templates per second** as the official worker and took **60.6% less time**. Other CPU and GPU work competed with the official runs. We tested the later builds at different times, so the ratio may overstate the improvement attributable to the code.

| Worker | Main change | Elapsed | Templates/s | Throughput vs. official |
| --- | --- | ---: | ---: | ---: |
| Official 2.08 | Mean of two runs | 332.19 s | 20.05 | 1.00× |
| Local baseline | Released source, no optimization patches | 338.75 s | 19.67 | 0.98× |
| 0.99 | Remove the FFT output copy | 310.90 s | 21.43 | 1.07× |
| 1.00 | Batch GPU work and move harmonic summing to Metal | 246.60 s | 27.02 | 1.35× |
| 1.01 | Combine FFT and harmonic passes, use 20 ms pacing | 146.67 s | 45.42 | 2.26× |
| **1.02** | **One GPU submission per template and adaptive pacing** | **130.79 s** | **50.94** | **2.54×** |

The [early replay timings](benchmarks/early-replays.csv) include both official runs (`stock` and `repeat`) and one run per local build through 1.00. The [later trial records](benchmarks/trials.jsonl) include one full run each for 1.01 and 1.02. Run `python3 benchmarks/report.py` to recalculate the table.

### What changed from 1.01 to 1.02

On the full replay, **1.02 processed 12.1% more templates per second than 1.01**. Mean whole-system power rose from 7.33 W to 7.91 W, but the shorter run used **3.8% less energy** (1,035 J versus 1,076 J). More runs are needed to estimate typical energy savings.

On a shorter test with 384 templates, **version 1.02 delivered 5.4% higher throughput**. Including startup, it averaged 10.62 seconds per run, compared with 11.20 seconds for version 1.01. We ran each build twice, with the two adaptive runs between the two fixed-interval runs.

Version 1.02 also changes GPU submission and FFT settings, so we can’t attribute the gains to pacing alone.

### Inside the Metal pipeline

The first change removes a 48 MiB copy on every 12,582,912-point transform. The full worker goes further, keeping resampling, padding, the FFT, the power spectrum and harmonic summing in one Metal submission per template. The CPU still ranks candidates.

**Start with the [direct buffer patch](metal/direct-spectrum.patch)** if you want to review one small change. The power spectrum kernel reads VkFFT's private output buffer directly. The host already waits for the transform before dispatching that kernel.

In a separate synthetic test of the direct buffer patch, median time inside `run_fft` fell from 18.712 ms to 13.978 ms across 160 paired runs. All 1,006,633,120 power bins compared bit for bit. Another worker was using the GPU during this test. The 25.3% reduction applies to this stage alone. See [trial 1](benchmarks/m2-pairs-1.csv) and [trial 2](benchmarks/m2-pairs-2.csv).

### Scientific checks

The adaptive run returned the same 100 candidate identities in the same order as two official replays. A second input matched all 52 identities. Compared with 1.01, one power and nine significance values differed by one unit in the last displayed digit. The [comparison data](benchmarks/validation.json) include the actual counts and maximum differences.

A [fresh build and replay](benchmarks/rebuild.json) on the 128-template second input reproduced all 52 identities in order. Relative to the first official run, three significance scores changed by one last displayed unit. Repeating the official binary also changed one power and one significance score. Build hashes may vary between scratch directories.

A live pilot finished and the scheduler acknowledged receipt. We have no per-task confirmation of scientific validation for 1.02. Local checks cannot establish acceptance by the project.

## Try it

Run from the root of this checkout. Python 3.9+ and a C++17 compiler are enough to test the pacing policy, exercise the result comparisons and recalculate the tables from the published numbers.

```bash
bash check.sh
```

For GPU tests, use an Apple Silicon Mac with Metal 3, Apple's Command Line Tools and internet access. No administrator access or BOINC account is needed for the synthetic test. Build outside the checkout in a fresh directory. Downloads are checked against SHA-256 digests.

### Synthetic FFT test

```bash
set -e
repo="$PWD"
(
    cd "$(mktemp -d)"
    sh "$repo/metal/build.sh"
    ./bench 12288 4 > smoke.csv
    ./bench 12582912 80 > pairs.csv
    python3 "$repo/metal/summarize.py" pairs.csv
)
```

The benchmark alternates execution order, checks every power bin for finite, identical results and checks spectral energy against the input. It uses deterministic generated data.

### Full offline worker

The build downloads the [public BRP release](https://einsteinathome.org/brp-src-release.zip), the project's BOINC API, GSL, FFTW, Metal-cpp and VkFFT. If an archive changes, inspect the upstream revision before updating any expected hash. The build uses a local prefix and compiles the embedded Metal shader at runtime with fast math disabled. The dependencies include [Einstein’s BOINC fork](https://gitlab.aei.uni-hannover.de/einsteinathome/boinc), GSL 2.7, FFTW 3.3.10, Metal-cpp for macOS 13.3 and VkFFT 1.3.4. The upstream BOINC headers produce deprecation warnings on recent macOS SDKs.

```bash
set -e
repo="$PWD"
work=$(mktemp -d)
echo "Build directory $work"
cd "$work"
bash "$repo/worker/build.sh"  # also builds direct
cd worker
python3 "$repo/opt/test_harmonics.py" src
for version in baseline release20 adaptive; do
    bash "$repo/worker/compile.sh" "$version"
done
```

The harmonic test runs the shader's index and threshold logic on the CPU against the upstream implementation. It exercises shuffled execution order. GPU synchronization still needs device testing.

For an optional standalone replay, stay in the scratch worker directory. Supply local copies of a trusted official BRP4A 2.08 executable and matching inputs. The [replay script](worker/replay.sh) uses `-A 0.08 -P 3.0 -f 400.0 -W -z`. Use a fresh build directory per input. Keep all private data outside the repository and outside active BOINC slots.

```bash
bash "$repo/worker/replay.sh" /path/to/official-worker /path/to/series.bin4 /path/to/bank /path/to/zap
```

The script runs the official executable twice, then the four local variants. It checks matching inputs, successful completion, candidate order, identity and harmonic count. Power and significance may differ by at most one unit at six significant digits. For a strict comparison, run `python3 "$repo/worker/compare.py" stock adaptive`. Timings are in each run's `log`. Set `ERP_PACE_TRACE=1` before replay to record `adaptive/pace.csv`. An [example trace](benchmarks/pace.csv) is included.

These tools do not install a worker, change BOINC preferences or submit replays. They include no science inputs, candidate records, third-party executables or account data.

## Patch sequence

[compile.sh](worker/compile.sh) applies the selected series to a new source copy. Each row builds on the previous row.

| Variant | Change |
| --- | --- |
| `baseline` | Local build of the released code with runtime Metal shader compilation |
| `direct` | [Remove the spectrum staging copy](metal/direct-spectrum.patch) |
| `batch` | [Reuse buffers and group GPU operations](opt/batch.patch) |
| `harmonics` | [Move harmonic sums and page flags to Metal](opt/harmonics.patch) |
| `paced` | [Space template starts by at least 32 ms](opt/pace.patch) |
| `release20` | [Combine FFT and harmonic work, shorten the interval to 20 ms](release/worker.patch) |
| `adaptive` | [Combine the whole GPU pass, check the padding mean and tune VkFFT](adaptive/worker.patch), then [adapt pacing](adaptive/policy.hpp) |

The [profiling](profile) and [tuning](tune) patches are separate experimental branches off `paced`. Use `trace` to collect stage timings, `joined20` for the instrumented combined FFT and harmonic pass, or `joined20tune` for plan experiments. The adaptive build omits these profiling patches.

### Power behavior

The [pacer](adaptive/adaptive.hpp) samples whole-system power via AppleSMC PSTR, AC status and thermal state roughly every 250 ms. It starts at 20 ms per template and adjusts within 18–32 ms. Invalid readings, battery operation or high thermal pressure select the slowest interval. The 128-byte VkFFT setting applies only to the 12,582,912-point transform.

These thresholds were tuned on one machine. The sensor interface may differ across Macs. Slowing the worker does not stop computation on battery or guarantee a wattage cap. Our test machine also had a separate external power guard. The guard and deployment tooling are outside this repository.

## Source and license

Based on Einstein@Home Radio Pulsar Edition revision `f08178e2b27abb7d0ef01326b461d3e595d592d7`. The specific revision used to build the official executable is unconfirmed. See the [upstream source and licensing page](https://einsteinathome.org/source-license).

The upstream Metal implementation is credited to Oliver Behnke. Original copyright notices remain in the downloaded source. The patches and tools here are released under [GNU GPL version 2 only](LICENSE). Modifications by rudygt, December 2026. Dependencies retain their own licenses.
