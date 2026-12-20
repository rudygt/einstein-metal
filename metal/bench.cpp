// SPDX-License-Identifier: GPL-2.0-only
// Build against the FFT section of the unmodified BRP release and the candidate patch.
#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <random>
#include <string>
#include <vector>
#include <vkFFT.h>
#include "src/metal/demod_binary_metal.h"
#include "src/demod_binary.h"
#include "src/erp_utilities.h"

static void require(bool ok, const char* message) {
    if (!ok) {
        fprintf(stderr, "%s\n", message);
        exit(1);
    }
}

void logMessage(ERP_LOGLEVEL level, bool, const char *msg, ...) {
    if (level == error) fprintf(stderr, "BRP error: %s\n", msg);
}

static void checkCompleted(MTL::CommandBuffer *cb) {
    require(cb->status() == MTL::CommandBufferStatusCompleted, "Metal command failed");
}

#include "fft.inc"

static NS::String *str(const char *s) {
    return NS::String::string(s, NS::UTF8StringEncoding);
}

static void prepare() {
    device = MTL::CreateSystemDefaultDevice();
    require(device != nullptr, "No Metal device");
    queue = device->newCommandQueue();
    require(queue != nullptr, "No Metal command queue");
    std::ifstream file("src/metal/demod_binary_metal.metal");
    require(file.good(), "Missing upstream shader");
    std::string source((std::istreambuf_iterator<char>(file)), {});
    auto options = MTL::CompileOptions::alloc()->init();
    options->setLanguageVersion(MTL::LanguageVersion3_0);
    options->setFastMathEnabled(false);
    NS::Error *err = nullptr;
    library = device->newLibrary(str(source.c_str()), options, &err);
    if (!library && err) fprintf(stderr, "%s\n", err->localizedDescription()->utf8String());
    require(library != nullptr, "Failed to compile upstream shader");
    kernelPowerspectrum = library->newFunction(str("kernelPowerspectrum"));
    require(kernelPowerspectrum != nullptr, "Kernel not found");
    options->release();
    fprintf(stderr, "Device: %s\n", device->name()->utf8String());
}

int main(int argc, char **argv) {
    unsigned n = argc > 1 ? std::stoul(argv[1]) : 3 * (1u << 22);
    unsigned pairs = argc > 2 ? std::stoul(argv[2]) : 40;
    require(n >= 1024 && n <= (1u << 25) && !(n % 2) && pairs > 0 && pairs <= 10000, "Invalid size or pair count");
    auto pool = NS::AutoreleasePool::alloc()->init();
    prepare();
    // VkFFT 1.3.4 manually releases temporary strings at plan creation.
    pool->release();
    unsigned bins = n / 2 + 1;
    DIfloatPtr output{}, unused{};
    require(set_up_fft(unused, &output, n, bins) == 0, "FFT setup failed");
    resampledTimeSeriesDeviceBuffer = device->newBuffer(bufferSize, MTL::ResourceStorageModeShared);
    require(resampledTimeSeriesDeviceBuffer != nullptr, "Input allocation failed");
    float *input = static_cast<float *>(resampledTimeSeriesDeviceBuffer->contents());
    std::vector<float> reference(bins);
    std::mt19937 gen(20261220);
    const float norm = 1.0f / n;
    auto run = [&](bool patched) {
        auto callPool = NS::AutoreleasePool::alloc()->init();
        auto start = std::chrono::steady_clock::now();
        int rc = (patched ? direct : baseline)(unused, output, n, bins, norm);
        auto elapsed = std::chrono::steady_clock::now() - start;
        require(rc == 0, "FFT call failed");
        callPool->release();
        return std::chrono::duration<double, std::milli>(elapsed).count();
    };
    // A unit impulse has power 1/n in every bin except the explicitly zeroed DC.
    std::fill_n(input, n + 2, 0.0f);
    input[0] = 1;
    for (bool patched : {false, true}) {
        run(patched);
        require(output.host_ptr[0] == 0, "Nonzero DC");
        for (unsigned j = 1; j < bins; ++j)
            require(std::abs(output.host_ptr[j] - norm) <= norm * 1.e-5f, "Impulse check failed");
    }
    unsigned live = n / 3;
    for (unsigned j = 0; j < live; ++j)
        input[j] = float(int(gen() % 65536) - 32768) / 32768.0f;
    puts("n,pair,first,baseline_ms,direct_ms,compared_bins,mismatches");
    for (unsigned i = 0; i < pairs; ++i) {
        input[gen() % live] += 0.25f;
        bool directFirst = (i % 2) != 0;
        double first = run(directFirst);
        memcpy(reference.data(), output.host_ptr, bins * sizeof(float));
        double second = run(!directFirst);
        unsigned wrong = 0;
        for (unsigned j = 0; j < bins; ++j) {
            if (!std::isfinite(output.host_ptr[j]) ||
                memcmp(&reference[j], &output.host_ptr[j], sizeof(float))) ++wrong;
        }
        printf("%u,%u,%s,%.6f,%.6f,%u,%u\n", n, i+1, directFirst ? "direct" : "baseline",
               directFirst ? second : first, directFirst ? first : second, bins, wrong);
        fflush(stdout);
        require(!wrong, "Power spectra differ or contain nonfinite values");
    }
    // Independent check on the final random input. Recover the deliberately
    // discarded DC term and count interior bins twice for the real transform.
    double sum = 0, energy = 0;
    for (unsigned j = 0; j < n; ++j) {
        double x = input[j];
        sum += x;
        energy += x * x;
    }
    double spectral = sum * sum / n + output.host_ptr[bins - 1];
    for (unsigned j = 1; j + 1 < bins; ++j) spectral += 2.0 * output.host_ptr[j];
    double relative = std::abs(spectral - energy) / energy;
    fprintf(stderr, "Parseval relative error: %.6g\n", relative);
    require(relative < 1e-5, "Parseval check failed");
    tear_down_fft(output);
    resampledTimeSeriesDeviceBuffer->release();
    pipelinePowerspectrum->release();
    kernelPowerspectrum->release();
    library->release();
    queue->release();
    device->release();
}
