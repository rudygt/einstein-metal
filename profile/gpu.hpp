// SPDX-License-Identifier: GPL-2.0-only
#pragma once
#include "timing.hpp"
#include <objc/message.h>
namespace bench {
static MTL::CounterSampleBuffer *timestamps;
static MTL::Timestamp cpu0, gpu0;
static double startMS;
void startCounters() {
    if (!std::getenv("ERP_COUNTERS")) return;
    if (!device->supportsCounterSampling(MTL::CounterSamplingPointAtStageBoundary)) std::abort();
    auto sets = device->counterSets();
    for (NS::UInteger i=0; i<sets->count(); ++i) {
        auto set = sets->object<MTL::CounterSet>(i);
        if (!set->name()->isEqualToString(MTL::CommonCounterSetTimestamp)) continue;
        auto d = MTL::CounterSampleBufferDescriptor::alloc()->init();
        d->setCounterSet(set);
        d->setSampleCount(16);
        d->setStorageMode(MTL::StorageModeShared);
        NS::Error *error = nullptr;
        timestamps = device->newCounterSampleBuffer(d, &error);
        d->release();
        break;
    }
    if (!timestamps) std::abort();
    device->sampleTimestamps(&cpu0, &gpu0);
    startMS = ms();
}
static MTL::ComputeCommandEncoder *encoderFor(MTL::CommandBuffer *cmd, int i) {
    if (!timestamps) return cmd->computeCommandEncoder();
    auto d = MTL::ComputePassDescriptor::alloc()->init();
    auto a = d->sampleBufferAttachments()->object(0);
    a->setSampleBuffer(timestamps);
    a->setStartOfEncoderSampleIndex(2*i);
    a->setEndOfEncoderSampleIndex(2*i+1);
    auto e = cmd->computeCommandEncoder(d);
    d->release();
    return e;
}
static void submit(MTL::CommandBuffer *cmd, int i) {
    const double t = ms();
    cmd->commit();
    cmd->waitUntilCompleted();
    r.wait[i] = ms()-t;
    r.gpu[i] = 1000.*(cmd->GPUEndTime()-cmd->GPUStartTime());
}
void collectCounters() {
    if (!timestamps) return;
    auto data = timestamps->resolveCounterRange(NS::Range::Make(0,16));
    if (!data || data->length()!=16*sizeof(MTL::CounterResultTimestamp)) std::abort();
    // The pinned metal-cpp headers only wrap mutableBytes. Read immutable NSData.
    using Bytes = const MTL::CounterResultTimestamp *(*)(const NS::Data *, SEL);
    auto values = reinterpret_cast<Bytes>(objc_msgSend)(data,sel_registerName("bytes"));
    for (int i=0;i<8;i++) {
        auto a=values[2*i].timestamp, b=values[2*i+1].timestamp;
        if (b<a || b==UINT64_MAX || a==0) std::abort();
        r.ticks[i]=b-a;
    }
}
void finishCounters() {
    if (!timestamps) return;
    MTL::Timestamp cpu1, gpu1;
    device->sampleTimestamps(&cpu1,&gpu1);
    const double endMS = ms();
    if (gpu1<=gpu0 || cpu1<=cpu0) std::abort();
    // Measure against elapsed wall time. CPU timestamps may already be in ns.
    ns_per_tick = (endMS-startMS)*1e6/double(gpu1-gpu0);
    timestamps->release();
    timestamps=nullptr;
}
}
