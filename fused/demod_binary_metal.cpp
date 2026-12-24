/***************************************************************************
 *   Copyright (C) 2023 by Oliver Behnke                                   *
 *   Apple M2 fused zero-padded 2-pass Metal optimization (2026)           *
 *                                                                         *
 *   Einstein@Home (Radio Pulsar Edition) - GPL-2.0-only                   *
 ***************************************************************************/

#include "demod_binary_metal.h"
#include "boinc_api.h"

#include <gsl/gsl_math.h>
#include <stdlib.h>
#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <vector>
#include <vkFFT.h>

#include "Foundation/NSTypes.hpp"

#ifndef NS_PRIVATE_IMPLEMENTATION
#define NS_PRIVATE_IMPLEMENTATION
#endif
#ifndef CA_PRIVATE_IMPLEMENTATION
#define CA_PRIVATE_IMPLEMENTATION
#endif
#ifndef MTL_PRIVATE_IMPLEMENTATION
#define MTL_PRIVATE_IMPLEMENTATION
#endif
#include "embedded.h"

#include <Foundation/Foundation.hpp>
#include <Metal/Metal.hpp>
#include <QuartzCore/QuartzCore.hpp>

#include "../demod_binary.h"
#include "../demod_binary_hs_cpu.h"
#include "../erp_utilities.h"
#include "../hs_common.h"

namespace {

constexpr uint32_t kFastM = 4194304u;
constexpr uint32_t kFastN = 12582912u;
constexpr uint32_t kHitCapacity = 65536u;

struct ResampParamsGPU {
  float tau;
  float Omega;
  float Psi0;
  float dt;
  float step_inv;
  float S0;
  uint32_t nsamples_unpadded;
  uint32_t pad;
};

struct SearchParams {
  uint32_t first;
  uint32_t limit;
  uint32_t end;
  uint32_t capacity;
  float thresholds[5];
};

struct Hit {
  uint32_t key;
  float value;
};
static_assert(sizeof(Hit) == 8);

MTL::Device *device = nullptr;
MTL::CommandQueue *queue = nullptr;
MTL::Library *library = nullptr;

// Shared resampling + harmonic pipelines
MTL::ComputePipelineState *psoFindLength = nullptr;
MTL::ComputePipelineState *psoResampleSumTrans = nullptr;
MTL::ComputePipelineState *psoFinishMeanReset = nullptr;
MTL::ComputePipelineState *psoB0P1 = nullptr;
MTL::ComputePipelineState *psoB0P2 = nullptr;
MTL::ComputePipelineState *psoB12P1 = nullptr;
MTL::ComputePipelineState *psoB12P2 = nullptr;
MTL::ComputePipelineState *psoTransF2 = nullptr;
MTL::ComputePipelineState *psoMergePower = nullptr;
MTL::ComputePipelineState *psoHarmonics = nullptr;

// Fallback pipelines (only initialized if nsamples != 12582912 || n_unpadded != 4194304)
MTL::ComputePipelineState *psoResampFallback = nullptr;
MTL::ComputePipelineState *psoFinishFallback = nullptr;
MTL::ComputePipelineState *psoPadFallback = nullptr;
MTL::ComputePipelineState *psoPowerFallback = nullptr;
VkFFTConfiguration configuration = {};
VkFFTApplication app = {};
VkFFTLaunchParams launchParams = {};
MTL::Buffer *vkDeviceBuffer = nullptr;

bool useFastPath = false;
uint32_t gUnpadded = 0;
uint32_t gNsamples = 0;

// GPU Buffers
MTL::Buffer *originalTimeSeriesDeviceBuffer = nullptr;
MTL::Buffer *sinLUTDeviceBuffer = nullptr;
MTL::Buffer *cosLUTDeviceBuffer = nullptr;
MTL::Buffer *timeSeriesLengthDeviceBuffer = nullptr;
MTL::Buffer *timeSeriesMeanDeviceBuffer = nullptr;
MTL::Buffer *partialSumsBuffer = nullptr;

// Fast-path private FFT buffers (T0/T0T alias into T1/T1T!)
MTL::Buffer *rawTBuffer = nullptr;
MTL::Buffer *tmpABuffer = nullptr; // 32 MiB: T0 then T1
MTL::Buffer *tmpBBuffer = nullptr; // 32 MiB: T0_T then T1_T
MTL::Buffer *p0Buffer = nullptr;   // 8 MiB
MTL::Buffer *p1Buffer = nullptr;   // 8 MiB
MTL::Buffer *p2Buffer = nullptr;   // 8 MiB

// FP64-precomputed small twiddle tables (64 KiB total)
MTL::Buffer *bufW2048 = nullptr;
MTL::Buffer *bufW21Lo = nullptr;
MTL::Buffer *bufW22Lo = nullptr;
MTL::Buffer *bufW3Hi = nullptr;
MTL::Buffer *bufW3Lo = nullptr;

// Power spectrum & compact hit list
MTL::Buffer *powerspectrumDeviceBuffer = nullptr;
MTL::Buffer *hitCountBuffer = nullptr;
MTL::Buffer *hitsBuffer = nullptr;

// Host-side sumspec planes[1..4] and dirty[0..4] (zero GPU blit/atomics!)
std::vector<float> hostPlanes;
std::vector<int32_t> hostDirty;
unsigned gFundamental = 0;
unsigned gPages = 0;

// Optional GPU timing telemetry (enabled via ERP_GPU_STATS=1)
bool gLogStats = false;
uint64_t gTplCount = 0;
double gGpuSumMs = 0.0;
double gGpuMinMs = 1e9;
double gGpuMaxMs = 0.0;
uint64_t gFallbackCount = 0;

MTL::ComputePipelineState *make_pso(const char *name) {
  auto fn = library->newFunction(NS::String::string(name, NS::UTF8StringEncoding));
  if (!fn) {
    logMessage(error, true, "Missing Metal kernel: %s\n", name);
    return nullptr;
  }
  NS::Error *details = nullptr;
  auto pso = device->newComputePipelineState(fn, &details);
  fn->release();
  if (!pso) {
    logMessage(error, true, "Couldn't create pipeline %s: %s\n", name,
               details ? details->localizedDescription()->utf8String() : "unknown");
  }
  return pso;
}

MTL::Buffer *make_twiddle(uint32_t count, double denom) {
  auto buf = device->newBuffer(count * 2 * sizeof(float), MTL::ResourceStorageModeShared);
  if (!buf) return nullptr;
  float *p = static_cast<float *>(buf->contents());
  for (uint32_t i = 0; i < count; ++i) {
    double ang = -2.0 * M_PI * double(i) / denom;
    p[2 * i] = float(std::cos(ang));
    p[2 * i + 1] = float(std::sin(ang));
  }
  return buf;
}

// Reconstruct below-threshold first-bin values for 4-harmonic screensaver on dirty pages only.
inline void screen_page(float *out, const float *p, unsigned first, unsigned end,
                        unsigned lo, unsigned hi) {
  for (unsigned j = lo; j < hi; ++j) {
    const unsigned i = std::max(first, 4u * j - 2u);
    if (i >= end || (i + 2u) / 4u != j) continue;
    out[j] = (p[i] + p[(i + 1u) / 2u]) + (p[(3u * i + 2u) / 4u] + p[j]);
  }
}

}  // namespace

int initialize_metal(int metalDeviceIdGiven, int *metalDeviceId) {
#ifndef ERP_M2OPT_RELEASE104
  if (!boinc_is_standalone()) {
    logMessage(error, true, "Offline m2opt experiment only!\n");
    return RADPUL_EVAL;
  }
#endif
  if (metalDeviceIdGiven == 0) {
    device = MTL::CreateSystemDefaultDevice();
    if (!device) {
      logMessage(error, true, "Couldn't find Metal default device!\n");
      return RADPUL_METAL_DEVICE_FIND;
    }
  } else {
    NS::Array *devices = MTL::CopyAllDevices();
    if (*metalDeviceId >= 0 && devices->count() > static_cast<NS::UInteger>(*metalDeviceId)) {
      device = static_cast<MTL::Device *>(devices->object(*metalDeviceId));
    }
  }
  if (!device) {
    logMessage(error, true, "Invalid Metal device!\n");
    return RADPUL_METAL_DEVICE_FIND;
  }

  logMessage(info, true, "Using Metal device \"%s\" (m2opt fused zero-padded 2-pass)\n",
             device->name()->utf8String());

  queue = device->newCommandQueue();
  if (!queue) {
    logMessage(error, true, "Couldn't create Metal command queue!\n");
    return RADPUL_METAL_CMDQUEUE_CREATE;
  }

  NS::Error *details = nullptr;
  auto options = MTL::CompileOptions::alloc()->init();
  options->setLanguageVersion(MTL::LanguageVersion3_0);
  options->setFastMathEnabled(false);
  library = device->newLibrary(NS::String::string(sourceMSL, NS::UTF8StringEncoding), options, &details);
  options->release();
  if (!library) {
    logMessage(error, true, "Couldn't compile Metal library: %s\n",
               details ? details->localizedDescription()->utf8String() : "unknown");
    return RADPUL_METAL_LIBRARY_CREATE;
  }

  gLogStats = (std::getenv("ERP_GPU_STATS") != nullptr);
  return 0;
}

int set_up_resampling(DIfloatPtr input_dip,
                      DIfloatPtr *output_dip,
                      const RESAMP_PARAMS *const params,
                      float *sinLUTsamples,
                      float *cosLUTsamples) {
  (void)output_dip;
  gUnpadded = params->nsamples_unpadded;
  gNsamples = params->nsamples;
  useFastPath = (gNsamples == kFastN && gUnpadded == kFastM);

  psoFindLength = make_pso("kernelFindLength");
  if (!psoFindLength) return RADPUL_METAL_PIPELINE_CREATE;

  if (useFastPath) {
    psoResampleSumTrans = make_pso("kernelResampleSumTranspose");
    psoFinishMeanReset = make_pso("kernelFinishMeanAndReset");
    if (!psoResampleSumTrans || !psoFinishMeanReset) return RADPUL_METAL_PIPELINE_CREATE;
  } else {
    psoResampFallback = make_pso("kernelResampleFallback");
    psoFinishFallback = make_pso("kernelFinishMeanFallback");
    psoPadFallback = make_pso("kernelTimeSeriesPadding");
    psoPowerFallback = make_pso("kernelPowerspectrum");
    if (!psoResampFallback || !psoFinishFallback || !psoPadFallback || !psoPowerFallback)
      return RADPUL_METAL_PIPELINE_CREATE;
  }

  originalTimeSeriesDeviceBuffer = device->newBuffer(
      input_dip.host_ptr, params->nsamples_unpadded * sizeof(float),
      MTL::ResourceStorageModeShared, nullptr);
  sinLUTDeviceBuffer = device->newBuffer(
      sinLUTsamples, ERP_SINCOS_LUT_SIZE * sizeof(float), MTL::ResourceStorageModeShared);
  cosLUTDeviceBuffer = device->newBuffer(
      cosLUTsamples, ERP_SINCOS_LUT_SIZE * sizeof(float), MTL::ResourceStorageModeShared);
  timeSeriesLengthDeviceBuffer = device->newBuffer(sizeof(uint32_t), MTL::ResourceStorageModeShared);
  timeSeriesMeanDeviceBuffer = device->newBuffer(2 * sizeof(float), MTL::ResourceStorageModeShared);
  if (!originalTimeSeriesDeviceBuffer || !sinLUTDeviceBuffer || !cosLUTDeviceBuffer ||
      !timeSeriesLengthDeviceBuffer || !timeSeriesMeanDeviceBuffer) {
    return RADPUL_METAL_MEM_ALLOC_DEVICE;
  }
  static_cast<float *>(timeSeriesMeanDeviceBuffer->contents())[0] = 0.0f;
  static_cast<float *>(timeSeriesMeanDeviceBuffer->contents())[1] = 0.0f;

  if (useFastPath) {
    partialSumsBuffer = device->newBuffer(4096u * sizeof(float), MTL::ResourceStorageModePrivate);
    if (!partialSumsBuffer) return RADPUL_METAL_MEM_ALLOC_DEVICE;
  }
  return 0;
}

int tear_down_resampling(DIfloatPtr) {
  auto rel = [](auto *&p) { if (p) { p->release(); p = nullptr; } };
  rel(originalTimeSeriesDeviceBuffer);
  rel(sinLUTDeviceBuffer);
  rel(cosLUTDeviceBuffer);
  rel(timeSeriesLengthDeviceBuffer);
  rel(timeSeriesMeanDeviceBuffer);
  rel(partialSumsBuffer);
  rel(psoFindLength);
  rel(psoResampleSumTrans);
  rel(psoFinishMeanReset);
  rel(psoResampFallback);
  rel(psoFinishFallback);
  rel(psoPadFallback);
  rel(psoPowerFallback);
  return 0;
}

int set_up_fft(DIfloatPtr, DIfloatPtr *output, uint32_t nsamples, unsigned int fft_size) {
  powerspectrumDeviceBuffer =
      device->newBuffer(uint64_t(fft_size) * sizeof(float), MTL::ResourceStorageModeShared);
  if (!powerspectrumDeviceBuffer) return RADPUL_METAL_MEM_ALLOC_DEVICE;
  output->host_ptr = static_cast<float *>(powerspectrumDeviceBuffer->contents());

  if (useFastPath) {
    psoB0P1 = make_pso("b0_p1_coal");
    psoB0P2 = make_pso("b0_p2_coal");
    psoB12P1 = make_pso("b12_p1_coal");
    psoB12P2 = make_pso("b12_p2_coal");
    psoTransF2 = make_pso("transpose_f2");
    psoMergePower = make_pso("merge_power_coal");
    if (!psoB0P1 || !psoB0P2 || !psoB12P1 || !psoB12P2 || !psoTransF2 || !psoMergePower)
      return RADPUL_METAL_PIPELINE_CREATE;

    bufW2048 = make_twiddle(2048, 2048.0);
    bufW21Lo = make_twiddle(1024, 2097152.0);
    bufW22Lo = make_twiddle(2048, 4194304.0);
    bufW3Hi = make_twiddle(2048, 6144.0);
    bufW3Lo = make_twiddle(2048, 12582912.0);

    rawTBuffer = device->newBuffer(uint64_t(2048) * 2056u * sizeof(float), MTL::ResourceStorageModePrivate);
    tmpABuffer = device->newBuffer(uint64_t(2048) * 2056u * 2 * sizeof(float), MTL::ResourceStorageModePrivate);
    tmpBBuffer = device->newBuffer(uint64_t(2048) * 2056u * 2 * sizeof(float), MTL::ResourceStorageModePrivate);
    p0Buffer = device->newBuffer(uint64_t(kFastM / 2) * sizeof(float), MTL::ResourceStorageModePrivate);
    p1Buffer = device->newBuffer(uint64_t(kFastM / 2) * sizeof(float), MTL::ResourceStorageModePrivate);
    p2Buffer = device->newBuffer(uint64_t(kFastM / 2) * sizeof(float), MTL::ResourceStorageModePrivate);
    if (!bufW2048 || !bufW21Lo || !bufW22Lo || !bufW3Hi || !bufW3Lo ||
        !rawTBuffer || !tmpABuffer || !tmpBBuffer || !p0Buffer || !p1Buffer || !p2Buffer)
      return RADPUL_METAL_MEM_ALLOC_DEVICE;
  } else {
    configuration = {};
    configuration.FFTdim = 1;
    configuration.size[0] = nsamples;
    configuration.performR2C = true;
    configuration.device = device;
    configuration.queue = queue;
    if (initializeVkFFT(&app, configuration) != VKFFT_SUCCESS) return RADPUL_EMEM;
    uint64_t vkBytes = uint64_t(sizeof(float)) * 2 * fft_size;
    vkDeviceBuffer = device->newBuffer(vkBytes, MTL::ResourceStorageModePrivate);
    if (!vkDeviceBuffer) return RADPUL_EMEM;
    launchParams = {};
    launchParams.buffer = &vkDeviceBuffer;
  }
  return 0;
}

int tear_down_fft(DIfloatPtr) {
  auto rel = [](auto *&p) { if (p) { p->release(); p = nullptr; } };
  rel(powerspectrumDeviceBuffer);
  if (useFastPath) {
    rel(psoB0P1); rel(psoB0P2); rel(psoB12P1); rel(psoB12P2); rel(psoTransF2); rel(psoMergePower);
    rel(bufW2048); rel(bufW21Lo); rel(bufW22Lo); rel(bufW3Hi); rel(bufW3Lo);
    rel(rawTBuffer); rel(tmpABuffer); rel(tmpBBuffer);
    rel(p0Buffer); rel(p1Buffer); rel(p2Buffer);
  } else {
    rel(vkDeviceBuffer);
    deleteVkFFT(&app);
  }
  return 0;
}

int set_up_harmonic_summing(float **sumspec, int32_t **dirty, unsigned *nPages,
                            unsigned fundamental, unsigned harmonic) {
  if (!fundamental || harmonic > powerspectrumDeviceBuffer->length() / sizeof(float))
    return RADPUL_EVAL;
  *nPages = (fundamental >> LOG_PS_PAGE_SIZE) + 1u;
  gFundamental = fundamental;
  gPages = *nPages;

  psoHarmonics = make_pso("kernelHarmonicsHits4");
  if (!psoHarmonics) return RADPUL_METAL_PIPELINE_CREATE;

  hitCountBuffer = device->newBuffer(sizeof(uint32_t), MTL::ResourceStorageModeShared);
  hitsBuffer = device->newBuffer(kHitCapacity * sizeof(Hit), MTL::ResourceStorageModeShared);
  if (!hitCountBuffer || !hitsBuffer) return RADPUL_METAL_MEM_ALLOC_DEVICE;

  hostPlanes.assign(4u * fundamental, 0.0f);
  hostDirty.assign(5u * *nPages, 0);
  for (unsigned k = 0; k < 5; ++k) {
    if (k) sumspec[k] = hostPlanes.data() + (k - 1u) * fundamental;
    dirty[k] = hostDirty.data() + k * *nPages;
  }
  return 0;
}

int tear_down_harmonic_summing(float **, int32_t **) {
  auto rel = [](auto *&p) { if (p) { p->release(); p = nullptr; } };
  rel(psoHarmonics);
  rel(hitCountBuffer);
  rel(hitsBuffer);
  hostPlanes.clear();
  hostDirty.clear();
  return 0;
}

int shutdown_metal() {
  if (gLogStats && gTplCount) {
    logMessage(info, true,
               "M2Opt GPU stats: templates=%llu mean=%.3f ms min=%.3f ms max=%.3f ms fallbacks=%llu\n",
               static_cast<unsigned long long>(gTplCount), gGpuSumMs / double(gTplCount),
               gGpuMinMs, gGpuMaxMs, static_cast<unsigned long long>(gFallbackCount));
  }
  logMessage(info, true, "Metal shutdown complete!\n");
  return 0;
}

int run_fft_harmonics(const RESAMP_PARAMS *params, uint32_t nsamples, unsigned fft_size,
                      float norm_factor, float **sumspec, int32_t **dirty, unsigned nPages,
                      DIfloatPtr power, unsigned first, unsigned fundamental,
                      unsigned harmonic, float *thresholds) {
  const unsigned bins = harmonic > fundamental ? harmonic : fundamental;
  if (!bins || bins > fft_size || bins > powerspectrumDeviceBuffer->length() / sizeof(float))
    return RADPUL_EVAL;
  sumspec[0] = power.host_ptr;

  ResampParamsGPU rp{params->tau, params->Omega, params->Psi0, params->dt,
                     params->step_inv, params->S0, params->nsamples_unpadded, 0u};

  auto cmd = queue->commandBuffer();
  if (!cmd) return RADPUL_METAL_CMDQUEUE_CREATE;

  if (useFastPath) {
    auto enc = cmd->computeCommandEncoder();
    if (!enc) { cmd->release(); return RADPUL_METAL_CMDQUEUE_CREATE; }

    // 1. Find modulated length (1 thread, inline LUT)
    enc->setComputePipelineState(psoFindLength);
    enc->setBuffer(sinLUTDeviceBuffer, 0, 0);
    enc->setBuffer(cosLUTDeviceBuffer, 0, 1);
    enc->setBytes(&rp, sizeof(rp), 2);
    enc->setBuffer(timeSeriesLengthDeviceBuffer, 0, 3);
    enc->dispatchThreads(MTL::Size(1, 1, 1), MTL::Size(1, 1, 1));

    // 2. Fused resample + deterministic partial sum + coalesced transpose into rawT
    enc->setComputePipelineState(psoResampleSumTrans);
    enc->setBuffer(originalTimeSeriesDeviceBuffer, 0, 0);
    enc->setBuffer(sinLUTDeviceBuffer, 0, 1);
    enc->setBuffer(cosLUTDeviceBuffer, 0, 2);
    enc->setBytes(&rp, sizeof(rp), 3);
    enc->setBuffer(timeSeriesLengthDeviceBuffer, 0, 4);
    enc->setBuffer(rawTBuffer, 0, 5);
    enc->setBuffer(partialSumsBuffer, 0, 6);
    enc->dispatchThreadgroups(MTL::Size(64, 64, 1), MTL::Size(32, 8, 1));

    // 3. Deterministic final mean + reset hitCount to 0 (no blit needed!)
    enc->setComputePipelineState(psoFinishMeanReset);
    enc->setBuffer(partialSumsBuffer, 0, 0);
    enc->setBuffer(timeSeriesLengthDeviceBuffer, 0, 1);
    enc->setBuffer(timeSeriesMeanDeviceBuffer, 0, 2);
    enc->setBuffer(hitCountBuffer, 0, 3);
    enc->dispatchThreadgroups(MTL::Size(1, 1, 1), MTL::Size(256, 1, 1));

    // 4. Branch 0: 2^22 R2C via 2048 x 1024 (aliases tmpABuffer & tmpBBuffer)
    enc->setComputePipelineState(psoB0P1);
    enc->setBuffer(rawTBuffer, 0, 0);
    enc->setBuffer(tmpABuffer, 0, 1);
    enc->setBuffer(bufW2048, 0, 2);
    enc->setBuffer(bufW21Lo, 0, 3);
    enc->setBuffer(timeSeriesMeanDeviceBuffer, 0, 4);
    enc->setBuffer(timeSeriesLengthDeviceBuffer, 0, 5);
    enc->dispatchThreadgroups(MTL::Size(1024, 1, 1), MTL::Size(256, 1, 1));

    const uint32_t s2056 = 2056u, s1032 = 1032u;
    enc->setComputePipelineState(psoTransF2);
    enc->setBuffer(tmpABuffer, 0, 0);
    enc->setBuffer(tmpBBuffer, 0, 1);
    enc->setBytes(&s2056, 4, 2);
    enc->setBytes(&s1032, 4, 3);
    enc->dispatchThreadgroups(MTL::Size(64, 32, 1), MTL::Size(32, 8, 1));

    enc->setComputePipelineState(psoB0P2);
    enc->setBuffer(tmpBBuffer, 0, 0);
    enc->setBuffer(p0Buffer, 0, 1);
    enc->setBuffer(powerspectrumDeviceBuffer, 0, 2);
    enc->setBuffer(bufW2048, 0, 3);
    enc->setBuffer(bufW22Lo, 0, 4);
    enc->setBytes(&norm_factor, 4, 5);
    enc->setBytes(&bins, 4, 6);
    enc->dispatchThreadgroups(MTL::Size(1025, 1, 1), MTL::Size(128, 1, 1));

    // 5. Branch 1/2: 2^22 C2C (2048 x 2048)
    enc->setComputePipelineState(psoB12P1);
    enc->setBuffer(rawTBuffer, 0, 0);
    enc->setBuffer(tmpABuffer, 0, 1);
    enc->setBuffer(bufW2048, 0, 2);
    enc->setBuffer(bufW22Lo, 0, 3);
    enc->setBuffer(bufW3Hi, 0, 4);
    enc->setBuffer(bufW3Lo, 0, 5);
    enc->setBuffer(timeSeriesMeanDeviceBuffer, 0, 6);
    enc->setBuffer(timeSeriesLengthDeviceBuffer, 0, 7);
    enc->dispatchThreadgroups(MTL::Size(2048, 1, 1), MTL::Size(256, 1, 1));

    enc->setComputePipelineState(psoTransF2);
    enc->setBuffer(tmpABuffer, 0, 0);
    enc->setBuffer(tmpBBuffer, 0, 1);
    enc->setBytes(&s2056, 4, 2);
    enc->setBytes(&s2056, 4, 3);
    enc->dispatchThreadgroups(MTL::Size(64, 64, 1), MTL::Size(32, 8, 1));

    enc->setComputePipelineState(psoB12P2);
    enc->setBuffer(tmpBBuffer, 0, 0);
    enc->setBuffer(p1Buffer, 0, 1);
    enc->setBuffer(p2Buffer, 0, 2);
    enc->setBuffer(bufW2048, 0, 3);
    enc->setBytes(&norm_factor, 4, 4);
    enc->dispatchThreadgroups(MTL::Size(2048, 1, 1), MTL::Size(256, 1, 1));

    // 6. Coalesced 3-way merge into powerspectrumDeviceBuffer[0..bins-1]
    enc->setComputePipelineState(psoMergePower);
    enc->setBuffer(p0Buffer, 0, 0);
    enc->setBuffer(p1Buffer, 0, 1);
    enc->setBuffer(p2Buffer, 0, 2);
    enc->setBuffer(powerspectrumDeviceBuffer, 0, 3);
    enc->setBytes(&bins, 4, 4);
    enc->dispatchThreadgroups(MTL::Size(32, 64, 1), MTL::Size(32, 8, 1));

    // 7. Compact hit-list harmonic scan (4 bins/thread)
    if (first < harmonic) {
      SearchParams sp{first, fundamental, harmonic, kHitCapacity, {}};
      std::memcpy(sp.thresholds, thresholds, sizeof(sp.thresholds));
      enc->setComputePipelineState(psoHarmonics);
      enc->setBuffer(powerspectrumDeviceBuffer, 0, 0);
      enc->setBuffer(hitCountBuffer, 0, 1);
      enc->setBuffer(hitsBuffer, 0, 2);
      enc->setBytes(&sp, sizeof(sp), 3);
      uint32_t nThreads = (harmonic - first + 3u) / 4u;
      enc->dispatchThreads(MTL::Size(nThreads, 1, 1), MTL::Size(256, 1, 1));
    }

    enc->endEncoding();
    enc->release();
  } else {
    // General fallback for non-(3*2^22) sizes
    static_cast<float *>(timeSeriesMeanDeviceBuffer->contents())[0] = 0.0f;
    auto enc = cmd->computeCommandEncoder();
    if (!enc) { cmd->release(); return RADPUL_METAL_CMDQUEUE_CREATE; }
    enc->setComputePipelineState(psoFindLength);
    enc->setBuffer(sinLUTDeviceBuffer, 0, 0);
    enc->setBuffer(cosLUTDeviceBuffer, 0, 1);
    enc->setBytes(&rp, sizeof(rp), 2);
    enc->setBuffer(timeSeriesLengthDeviceBuffer, 0, 3);
    enc->dispatchThreads(MTL::Size(1, 1, 1), MTL::Size(1, 1, 1));

    NS::UInteger tgSize = std::min<NS::UInteger>(
        psoResampFallback->maxTotalThreadsPerThreadgroup(), params->nsamples_unpadded);
    NS::UInteger simdGroups = tgSize / 32u;
    enc->setComputePipelineState(psoResampFallback);
    enc->setBuffer(originalTimeSeriesDeviceBuffer, 0, 0);
    enc->setBuffer(sinLUTDeviceBuffer, 0, 1);
    enc->setBuffer(cosLUTDeviceBuffer, 0, 2);
    enc->setBytes(&rp, sizeof(rp), 3);
    enc->setBuffer(timeSeriesLengthDeviceBuffer, 0, 4);
    enc->setBuffer(vkDeviceBuffer, 0, 5);
    enc->setBuffer(timeSeriesMeanDeviceBuffer, 0, 6);
    enc->setThreadgroupMemoryLength((simdGroups * sizeof(float) + 15u) & ~NS::UInteger(15), 0);
    enc->dispatchThreads(MTL::Size(params->nsamples_unpadded, 1, 1), MTL::Size(tgSize, 1, 1));

    enc->setComputePipelineState(psoFinishFallback);
    enc->setBuffer(timeSeriesMeanDeviceBuffer, 0, 0);
    enc->setBuffer(timeSeriesLengthDeviceBuffer, 0, 1);
    enc->setBuffer(hitCountBuffer, 0, 2);
    enc->dispatchThreads(MTL::Size(1, 1, 1), MTL::Size(1, 1, 1));

    enc->setComputePipelineState(psoPadFallback);
    enc->setBuffer(vkDeviceBuffer, 0, 0);
    enc->setBuffer(timeSeriesMeanDeviceBuffer, 0, 1);
    enc->setBuffer(timeSeriesLengthDeviceBuffer, 0, 2);
    enc->dispatchThreads(MTL::Size(nsamples, 1, 1), MTL::Size(1024, 1, 1));
    enc->endEncoding();
    enc->release();

    launchParams.commandBuffer = cmd;
    auto fftEnc = cmd->computeCommandEncoder();
    launchParams.commandEncoder = fftEnc;
    VkFFTResult res = VkFFTAppend(&app, -1, &launchParams);
    fftEnc->endEncoding();
    fftEnc->release();
    if (res != VKFFT_SUCCESS) { cmd->release(); return res; }

    auto postEnc = cmd->computeCommandEncoder();
    postEnc->setComputePipelineState(psoPowerFallback);
    postEnc->setBuffer(vkDeviceBuffer, 0, 0);
    postEnc->setBuffer(powerspectrumDeviceBuffer, 0, 1);
    postEnc->setBytes(&norm_factor, sizeof(norm_factor), 2);
    postEnc->dispatchThreads(MTL::Size(bins, 1, 1), MTL::Size(1024, 1, 1));
    if (first < harmonic) {
      SearchParams sp{first, fundamental, harmonic, kHitCapacity, {}};
      std::memcpy(sp.thresholds, thresholds, sizeof(sp.thresholds));
      postEnc->setComputePipelineState(psoHarmonics);
      postEnc->setBuffer(powerspectrumDeviceBuffer, 0, 0);
      postEnc->setBuffer(hitCountBuffer, 0, 1);
      postEnc->setBuffer(hitsBuffer, 0, 2);
      postEnc->setBytes(&sp, sizeof(sp), 3);
      uint32_t nThreads = (harmonic - first + 3u) / 4u;
      postEnc->dispatchThreads(MTL::Size(nThreads, 1, 1), MTL::Size(256, 1, 1));
    }
    postEnc->endEncoding();
    postEnc->release();
  }

  cmd->commit();
  cmd->waitUntilCompleted();
  const bool ok = (cmd->status() == MTL::CommandBufferStatusCompleted);
  const double gpuMs = ok ? (cmd->GPUEndTime() - cmd->GPUStartTime()) * 1e3 : 0.0;
  cmd->release();
  if (!ok) return RADPUL_METAL_CMDQUEUE_CREATE;

  ++gTplCount;
  gGpuSumMs += gpuMs;
  if (gpuMs < gGpuMinMs) gGpuMinMs = gpuMs;
  if (gpuMs > gGpuMaxMs) gGpuMaxMs = gpuMs;

  // Validate n_steps and bitwise GPU mean division (identical safety invariant to 1.03)
  const unsigned n = *static_cast<unsigned *>(timeSeriesLengthDeviceBuffer->contents());
  if (!n || n > params->nsamples_unpadded) return RADPUL_EVAL;
  const auto values = static_cast<const float *>(timeSeriesMeanDeviceBuffer->contents());
  const float ref = values[0] / float(n);
  if (std::memcmp(&ref, &values[1], sizeof(float))) {
    logMessage(error, true, "GPU padding mean mismatch: %a vs CPU %a\n", values[1], ref);
    return RADPUL_EVAL;
  }

  // Scatter compact GPU hit list into dirty pages + hostPlanes (or fall back to CPU on overflow)
  const uint32_t count = *static_cast<uint32_t *>(hitCountBuffer->contents());
  if (count > kHitCapacity) {
    ++gFallbackCount;
    logMessage(warn, true, "GPU hit buffer full (%u > %u), falling back to CPU scan\n",
               count, kHitCapacity);
    return harmonic_summing(sumspec, dirty, power.host_ptr, first, fundamental, harmonic, thresholds);
  }

  constexpr unsigned pageSize = 1u << LOG_PS_PAGE_SIZE;
  std::fill(hostDirty.begin(), hostDirty.end(), 0);
  const Hit *hits = static_cast<const Hit *>(hitsBuffer->contents());
  const float *p = power.host_ptr;
  for (uint32_t h = 0; h < count; ++h) {
    const uint32_t k = hits[h].key >> 28;
    const uint32_t j = hits[h].key & 0x0fffffffu;
    if (k >= 5u || j >= fundamental || !(hits[h].value > thresholds[k])) {
      logMessage(error, true, "Invalid GPU harmonic hit k=%u j=%u val=%g\n", k, j, hits[h].value);
      return RADPUL_EVAL;
    }
    const unsigned q = j >> LOG_PS_PAGE_SIZE;
    if (!dirty[k][q]) {
      dirty[k][q] = 1;
      if (k) {
        const unsigned lo = q << LOG_PS_PAGE_SIZE;
        const unsigned hi = std::min(lo + pageSize, fundamental);
        std::fill(sumspec[k] + lo, sumspec[k] + hi, 0.0f);
        if (k == 2u) {
          screen_page(sumspec[k], p, first, harmonic, std::max(first, lo), hi);
        }
      }
    }
    if (k) {
      if (hits[h].value > sumspec[k][j]) sumspec[k][j] = hits[h].value;
    }
  }

#ifdef ERP_VARIANT_m2opt_check
  // Exhaustive bit-for-bit oracle verifying compact hit list against CPU harmonic_summing!
  std::vector<float> oracle(4u * fundamental, 0.0f);
  std::vector<int32_t> flags(5u * nPages, 0);
  float *refPlanes[5] = {power.host_ptr};
  int32_t *refDirty[5];
  for (unsigned k = 0; k < 5u; ++k) {
    if (k) refPlanes[k] = oracle.data() + (k - 1u) * fundamental;
    refDirty[k] = flags.data() + k * nPages;
  }
  int chk = harmonic_summing(refPlanes, refDirty, power.host_ptr, first, fundamental, harmonic, thresholds);
  if (chk) return RADPUL_EVAL;
  for (unsigned k = 0; k < 5u; ++k) {
    if (std::memcmp(dirty[k], refDirty[k], nPages * sizeof(int32_t))) {
      logMessage(error, true, "m2opt_check: dirty page mismatch at k=%u\n", k);
      return RADPUL_EVAL;
    }
    for (unsigned j = first; j < fundamental; ++j) {
      const unsigned q = j >> LOG_PS_PAGE_SIZE;
      const float a = refPlanes[k][j];
      const float b = dirty[k][q] ? sumspec[k][j] : 0.0f;
      if (a > thresholds[k] || b > thresholds[k] || (k == 2u && dirty[k][q])) {
        if (std::memcmp(&a, &b, sizeof(float))) {
          logMessage(error, true, "m2opt_check: harmonic score mismatch k=%u j=%u cpu=%a gpu=%a\n",
                     k, j, a, b);
          return RADPUL_EVAL;
        }
      }
    }
  }
#endif

  return 0;
}
