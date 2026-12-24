/***************************************************************************
 *   Copyright (C) 2023 by Oliver Behnke                                   *
 *   oliver.behnke[AT]aei.mpg.de                                           *
 *   Apple M2 fused zero-padded 2-pass Metal optimization (2026)           *
 *                                                                         *
 *   This file is part of Einstein@Home (Radio Pulsar Edition).            *
 *                                                                         *
 *   Einstein@Home is free software: you can redistribute it and/or modify *
 *   it under the terms of the GNU General Public License as published     *
 *   by the Free Software Foundation, version 2 of the License.            *
 ***************************************************************************/

#include <metal_atomic>
#include <metal_compute>
#include <metal_math>
#include <metal_simdgroup>

#define ERP_SINCOS_LUT_RES 64
#define ERP_TWO_PI 6.283185f

using namespace metal;

constant constexpr uint R_STRIDE  = 2056u;
constant constexpr uint T_STRIDE  = 2056u;
constant constexpr uint T0_STRIDE = 1032u;

struct ResampParamsGPU {
  float tau;
  float Omega;
  float Psi0;
  float dt;
  float step_inv;
  float S0;
  uint nsamples_unpadded;
  uint pad;
};

struct SearchParams {
  uint first;
  uint limit;
  uint end;
  uint capacity;
  float thresholds[5];
};

struct Hit {
  uint key;
  float value;
};

inline float deviceSinLUTLookup(constant float *constSinSamples,
                                constant float *constCosSamples,
                                float x)
{
  float xt;
  int i0;
  float d, d2;
  float ts, tc;

  xt = modf(x / ERP_TWO_PI, x);
  if (xt < 0.0f) {
    xt += 1.0f;
  }

  i0 = (int)(xt * ERP_SINCOS_LUT_RES + 0.5f);
  d = d2 = ERP_TWO_PI * (xt - 1.0f / ERP_SINCOS_LUT_RES * i0);
  d2 *= 0.5f * d;

  ts = constSinSamples[i0];
  tc = constCosSamples[i0];

  return ts + d * tc - d2 * ts;
}

// =========================================================================
// Stage 1: Fused length finding + inline-del_t resampling + deterministic
//          ordered sum + coalesced 32x32 transpose into rawT[2048][2056]
// =========================================================================

kernel void kernelFindLength(constant float *constSinSamples [[buffer(0)]],
                             constant float *constCosSamples [[buffer(1)]],
                             constant ResampParamsGPU &p [[buffer(2)]],
                             device uint *timeSeriesLength [[buffer(3)]])
{
  uint n_steps = p.nsamples_unpadded - 1u;
  while (n_steps) {
    float t = float(n_steps) * p.dt;
    float x = p.Omega * t + p.Psi0;
    float sinX = deviceSinLUTLookup(constSinSamples, constCosSamples, x);
    float dt_n = p.tau * sinX * p.step_inv - p.S0;
    if (float(n_steps) - dt_n < float(p.nsamples_unpadded - 1u)) break;
    n_steps--;
  }
  *timeSeriesLength = n_steps;
}

// Grid: (64, 64) threadgroups = 4096 TGs, TG: (32, 8) = 256 threads (8 SIMD groups).
// Computes n = r*2048 + c (r, c in 0..2047), gathers input[nearest_idx],
// reduces per-TG sum deterministically into partialSums[gid.y*64 + gid.x],
// and writes coalesced transposed rawT[c * 2056 + r].
kernel void kernelResampleSumTranspose(device const float *input [[buffer(0)]],
                                       constant float *constSinSamples [[buffer(1)]],
                                       constant float *constCosSamples [[buffer(2)]],
                                       constant ResampParamsGPU &p [[buffer(3)]],
                                       device const uint *lengthBuf [[buffer(4)]],
                                       device float *rawT [[buffer(5)]],
                                       device float *partialSums [[buffer(6)]],
                                       uint2 lid [[thread_position_in_threadgroup]],
                                       uint2 gid [[threadgroup_position_in_grid]],
                                       uint simd_lane [[thread_index_in_simdgroup]],
                                       uint simd_id [[simdgroup_index_in_threadgroup]])
{
  threadgroup float tile[32][33];
  threadgroup float tgSums[8];

  const uint length = *lengthBuf;
  const uint r0 = gid.y * 32u + lid.y;
  const uint c0 = gid.x * 32u + lid.x;

  float localSum = 0.0f;
  for (uint k = 0; k < 32u; k += 8u) {
    uint r = r0 + k;
    uint index = r * 2048u + c0;
    float v = 0.0f;
    if (index < length) {
      float t = float(index) * p.dt;
      float x = p.Omega * t + p.Psi0;
      float sinX = deviceSinLUTLookup(constSinSamples, constCosSamples, x);
      float del_t = p.tau * sinX * p.step_inv - p.S0;
      int nearest_idx = (int)(float(index) - del_t + 0.5f);
      v = input[nearest_idx];
      localSum += v;
    }
    tile[lid.y + k][lid.x] = v;
  }

  float s = simd_sum(localSum);
  if (simd_lane == 0u) tgSums[simd_id] = s;
  threadgroup_barrier(mem_flags::mem_threadgroup);

  if (simd_id == 0u) {
    float v = (simd_lane < 8u) ? tgSums[simd_lane] : 0.0f;
    float total = simd_sum(v);
    if (simd_lane == 0u) {
      partialSums[gid.y * 64u + gid.x] = total;
    }
  }

  const uint out_c = gid.x * 32u + lid.y;
  const uint out_r = gid.y * 32u + lid.x;
  for (uint k = 0; k < 32u; k += 8u) {
    rawT[(out_c + k) * R_STRIDE + out_r] = tile[lid.x][lid.y + k];
  }
}

// Single threadgroup of 256 threads: deterministically sums 4096 partialSums,
// computes mean = sum / length, and zeroes the compact hit counter (0 blit encoders!).
kernel void kernelFinishMeanAndReset(device const float *partialSums [[buffer(0)]],
                                     device const uint *lengthBuf [[buffer(1)]],
                                     device float *meanOut [[buffer(2)]],
                                     device uint *hitCount [[buffer(3)]],
                                     uint tid [[thread_position_in_threadgroup]],
                                     uint simd_lane [[thread_index_in_simdgroup]],
                                     uint simd_id [[simdgroup_index_in_threadgroup]])
{
  threadgroup float tgSums[8];
  float acc = 0.0f;
  const uint base = tid * 16u;
  for (uint i = 0; i < 16u; ++i) {
    acc += partialSums[base + i];
  }
  float s = simd_sum(acc);
  if (simd_lane == 0u) tgSums[simd_id] = s;
  threadgroup_barrier(mem_flags::mem_threadgroup);

  if (simd_id == 0u) {
    float v = (simd_lane < 8u) ? tgSums[simd_lane] : 0.0f;
    float sum = simd_sum(v);
    if (simd_lane == 0u) {
      uint length = *lengthBuf;
      meanOut[0] = sum;
      meanOut[1] = length ? (sum / float(length)) : 0.0f;
      *hitCount = 0u;
    }
  }
}

// =========================================================================
// Stage 2: Coalesced 2-Pass Zero-Padded 2^22 R2C + 2^22 C2C Metal FFT
//          with fused mean-subtraction & fused power-spectrum merge
// =========================================================================

inline uint digitrev2048(uint idx) {
  return ((idx & 7u) << 8) | (((idx >> 3) & 7u) << 5) | (((idx >> 6) & 7u) << 2) | ((idx >> 9) & 3u);
}

inline uint digitrev1024(uint idx) {
  return ((idx & 7u) << 7) | (((idx >> 3) & 7u) << 4) | (((idx >> 6) & 7u) << 1) | ((idx >> 9) & 1u);
}

inline float2 cmul(float2 a, float2 b) {
  return float2(fma(a.x, b.x, -a.y * b.y), fma(a.x, b.y, a.y * b.x));
}

inline void radix8(thread float2 a[8]) {
  const float SQRT1_2 = 0.70710678118654752440f;
  float2 e0 = a[0] + a[4];
  float2 e1 = a[0] - a[4];
  float2 e2 = a[2] + a[6];
  float2 d26 = a[2] - a[6];
  float2 e3 = float2(d26.y, -d26.x);

  float2 E0 = e0 + e2;
  float2 E2 = e0 - e2;
  float2 E1 = e1 + e3;
  float2 E3 = e1 - e3;

  float2 o0 = a[1] + a[5];
  float2 o1 = a[1] - a[5];
  float2 o2 = a[3] + a[7];
  float2 d37 = a[3] - a[7];
  float2 o3 = float2(d37.y, -d37.x);

  float2 O0 = o0 + o2;
  float2 O2 = o0 - o2;
  float2 O1 = o1 + o3;
  float2 O3 = o1 - o3;

  float2 t0 = O0;
  float2 t1 = float2(O1.x + O1.y, O1.y - O1.x) * SQRT1_2;
  float2 t2 = float2(O2.y, -O2.x);
  float2 t3 = float2(O3.y - O3.x, -O3.x - O3.y) * SQRT1_2;

  a[0] = E0 + t0; a[4] = E0 - t0;
  a[1] = E1 + t1; a[5] = E1 - t1;
  a[2] = E2 + t2; a[6] = E2 - t2;
  a[3] = E3 + t3; a[7] = E3 - t3;
}

inline void radix4(thread float2 b[4]) {
  float2 s0 = b[0] + b[2];
  float2 d0 = b[0] - b[2];
  float2 s1 = b[1] + b[3];
  float2 d1 = b[1] - b[3];
  float2 d1i = float2(d1.y, -d1.x);
  b[0] = s0 + s1;
  b[2] = s0 - s1;
  b[1] = d0 + d1i;
  b[3] = d0 - d1i;
}

inline void fft2048_from_smem(threadgroup float2 *smem,
                              device const float2 *w2048,
                              uint tid,
                              thread float2 out0[4],
                              thread float2 out1[4]) {
  float2 a[8];
  for (uint m = 0; m < 8; ++m) a[m] = smem[digitrev2048(tid * 8u + m)];
  threadgroup_barrier(mem_flags::mem_threadgroup);
  radix8(a);
  for (uint m = 0; m < 8; ++m) smem[tid * 8u + m] = a[m];
  threadgroup_barrier(mem_flags::mem_threadgroup);

  {
    uint group = tid >> 3;
    uint j = tid & 7u;
    uint base = group * 64u + j;
    for (uint m = 0; m < 8; ++m) a[m] = smem[base + m * 8u];
    for (uint m = 1; m < 8; ++m) a[m] = cmul(a[m], w2048[32u * m * j]);
    radix8(a);
    threadgroup_barrier(mem_flags::mem_threadgroup);
    for (uint m = 0; m < 8; ++m) smem[base + m * 8u] = a[m];
    threadgroup_barrier(mem_flags::mem_threadgroup);
  }

  {
    uint group = tid >> 6;
    uint j = tid & 63u;
    uint base = group * 512u + j;
    for (uint m = 0; m < 8; ++m) a[m] = smem[base + m * 64u];
    for (uint m = 1; m < 8; ++m) a[m] = cmul(a[m], w2048[4u * m * j]);
    radix8(a);
    threadgroup_barrier(mem_flags::mem_threadgroup);
    for (uint m = 0; m < 8; ++m) smem[base + m * 64u] = a[m];
    threadgroup_barrier(mem_flags::mem_threadgroup);
  }

  {
    uint j0 = tid;
    for (uint m = 0; m < 4; ++m) out0[m] = smem[j0 + m * 512u];
    for (uint m = 1; m < 4; ++m) out0[m] = cmul(out0[m], w2048[m * j0]);
    radix4(out0);

    uint j1 = tid + 256u;
    for (uint m = 0; m < 4; ++m) out1[m] = smem[j1 + m * 512u];
    for (uint m = 1; m < 4; ++m) out1[m] = cmul(out1[m], w2048[m * j1]);
    radix4(out1);
  }
}

inline void fft1024_from_smem(threadgroup float2 *smem,
                              device const float2 *w2048,
                              uint tid) {
  float2 a[8];
  for (uint m = 0; m < 8; ++m) a[m] = smem[digitrev1024(tid * 8u + m)];
  threadgroup_barrier(mem_flags::mem_threadgroup);
  radix8(a);
  for (uint m = 0; m < 8; ++m) smem[tid * 8u + m] = a[m];
  threadgroup_barrier(mem_flags::mem_threadgroup);

  {
    uint group = tid >> 3;
    uint j = tid & 7u;
    uint base = group * 64u + j;
    for (uint m = 0; m < 8; ++m) a[m] = smem[base + m * 8u];
    for (uint m = 1; m < 8; ++m) a[m] = cmul(a[m], w2048[32u * m * j]);
    radix8(a);
    threadgroup_barrier(mem_flags::mem_threadgroup);
    for (uint m = 0; m < 8; ++m) smem[base + m * 8u] = a[m];
    threadgroup_barrier(mem_flags::mem_threadgroup);
  }

  {
    uint group = tid >> 6;
    uint j = tid & 63u;
    uint base = group * 512u + j;
    for (uint m = 0; m < 8; ++m) a[m] = smem[base + m * 64u];
    for (uint m = 1; m < 8; ++m) a[m] = cmul(a[m], w2048[4u * m * j]);
    radix8(a);
    threadgroup_barrier(mem_flags::mem_threadgroup);
    for (uint m = 0; m < 8; ++m) smem[base + m * 64u] = a[m];
    threadgroup_barrier(mem_flags::mem_threadgroup);
  }

  for (uint u = 0; u < 4; ++u) {
    uint j = tid + u * 128u;
    float2 x0 = smem[j];
    float2 x1 = cmul(smem[j + 512u], w2048[2u * j]);
    smem[j] = x0 + x1;
    smem[j + 512u] = x0 - x1;
  }
  threadgroup_barrier(mem_flags::mem_threadgroup);
}

kernel void transpose_f2(device const float2 *src [[buffer(0)]],
                         device float2 *dst [[buffer(1)]],
                         constant uint &srcStride [[buffer(2)]],
                         constant uint &dstStride [[buffer(3)]],
                         uint2 lid [[thread_position_in_threadgroup]],
                         uint2 gid [[threadgroup_position_in_grid]]) {
  threadgroup float2 tile[32][33];
  uint r0 = gid.y * 32u + lid.y;
  uint c0 = gid.x * 32u + lid.x;
  for (uint k = 0; k < 32u; k += 8u) {
    tile[lid.y + k][lid.x] = src[(r0 + k) * srcStride + c0];
  }
  threadgroup_barrier(mem_flags::mem_threadgroup);
  uint out_r = gid.x * 32u + lid.y;
  uint out_c = gid.y * 32u + lid.x;
  for (uint k = 0; k < 32u; k += 8u) {
    dst[(out_r + k) * dstStride + out_c] = tile[lid.x][lid.y + k];
  }
}

kernel void b0_p1_coal(device const float *rawT [[buffer(0)]],
                       device float2 *T0 [[buffer(1)]],
                       device const float2 *w2048 [[buffer(2)]],
                       device const float2 *w21_lo [[buffer(3)]],
                       device const float *meanBuf [[buffer(4)]],
                       device const uint *lengthBuf [[buffer(5)]],
                       uint tid [[thread_position_in_threadgroup]],
                       uint tg_id [[threadgroup_position_in_grid]]) {
  threadgroup float2 smem[2048];
  const float mean = meanBuf[1];
  const uint length = *lengthBuf;
  const uint c = tg_id;
  const uint col0 = 2u * c;
  device const float *row0 = rawT + col0 * R_STRIDE;
  device const float *row1 = rawT + (col0 + 1u) * R_STRIDE;
  for (uint m = 0; m < 8; ++m) {
    uint r = tid + m * 256u;
    uint n0 = r * 2048u + col0;
    float v0 = (n0 < length) ? (row0[r] - mean) : 0.0f;
    float v1 = (n0 + 1u < length) ? (row1[r] - mean) : 0.0f;
    smem[r] = float2(v0, v1);
  }
  threadgroup_barrier(mem_flags::mem_threadgroup);
  float2 out0[4], out1[4];
  fft2048_from_smem(smem, w2048, tid, out0, out1);

  device float2 *dst = T0 + c * T_STRIDE;
  for (uint m = 0; m < 4; ++m) {
    uint k1 = tid + m * 512u;
    uint p = k1 * c;
    float2 tw = cmul(w2048[p >> 10], w21_lo[p & 1023u]);
    dst[k1] = cmul(out0[m], tw);
  }
  for (uint m = 0; m < 4; ++m) {
    uint k1 = tid + 256u + m * 512u;
    uint p = k1 * c;
    float2 tw = cmul(w2048[p >> 10], w21_lo[p & 1023u]);
    dst[k1] = cmul(out1[m], tw);
  }
}

kernel void b0_p2_coal(device const float2 *T0_T [[buffer(0)]],
                       device float *P0 [[buffer(1)]],
                       device float *power [[buffer(2)]],
                       device const float2 *w2048 [[buffer(3)]],
                       device const float2 *w22_lo [[buffer(4)]],
                       constant float &norm_factor [[buffer(5)]],
                       constant uint &bins [[buffer(6)]],
                       uint tid [[thread_position_in_threadgroup]],
                       uint tg_id [[threadgroup_position_in_grid]]) {
  threadgroup float2 smemA[1024];
  threadgroup float2 smemB[1024];
  const uint k1 = tg_id;

  device const float2 *srcA = T0_T + k1 * T0_STRIDE;
  for (uint m = 0; m < 8; ++m) {
    uint c = tid + m * 128u;
    smemA[c] = srcA[c];
  }
  threadgroup_barrier(mem_flags::mem_threadgroup);
  fft1024_from_smem(smemA, w2048, tid);

  if (k1 == 0u || k1 == 1024u) {
    device float *dstA = P0 + k1 * 1024u;
    for (uint u = 0; u < 4; ++u) {
      uint k2 = tid + u * 128u;
      uint q = 2048u * k2 + k1;
      if (k1 == 0u && k2 == 0u) {
        dstA[0] = 0.0f;
        float2 c0 = smemA[0];
        float nyq = c0.x - c0.y;
        if (6291456u < bins) power[6291456u] = norm_factor * (nyq * nyq);
        continue;
      }
      uint k2p = (k1 == 0u) ? (1024u - k2) : (1023u - k2);
      float2 cq = smemA[k2];
      float2 cqp = smemA[k2p];
      float2 cqp_conj = float2(cqp.x, -cqp.y);
      float2 E = 0.5f * (cq + cqp_conj);
      float2 diff = cq - cqp_conj;
      float2 O = 0.5f * float2(diff.y, -diff.x);
      float2 W = cmul(w2048[q >> 11], w22_lo[q & 2047u]);
      float2 WO = cmul(W, O);
      float2 Z1 = E + WO;
      float2 Z2 = E - WO;
      dstA[k2]  = norm_factor * fma(Z1.x, Z1.x, Z1.y * Z1.y);
      dstA[k2p] = norm_factor * fma(Z2.x, Z2.x, Z2.y * Z2.y);
    }
    if (k1 == 0u && tid == 0u) {
      float2 ch = smemA[512];
      dstA[512] = norm_factor * fma(ch.x, ch.x, ch.y * ch.y);
    }
  } else {
    const uint k1p = 2048u - k1;
    device const float2 *srcB = T0_T + k1p * T0_STRIDE;
    for (uint m = 0; m < 8; ++m) {
      uint c = tid + m * 128u;
      smemB[c] = srcB[c];
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    fft1024_from_smem(smemB, w2048, tid);

    device float *dstA = P0 + k1 * 1024u;
    device float *dstB = P0 + k1p * 1024u;
    for (uint u = 0; u < 8; ++u) {
      uint k2 = tid + u * 128u;
      uint q = 2048u * k2 + k1;
      uint k2p = 1023u - k2;
      float2 cq = smemA[k2];
      float2 cqp = smemB[k2p];
      float2 cqp_conj = float2(cqp.x, -cqp.y);
      float2 E = 0.5f * (cq + cqp_conj);
      float2 diff = cq - cqp_conj;
      float2 O = 0.5f * float2(diff.y, -diff.x);
      float2 W = cmul(w2048[q >> 11], w22_lo[q & 2047u]);
      float2 WO = cmul(W, O);
      float2 Z1 = E + WO;
      float2 Z2 = E - WO;
      dstA[k2]  = norm_factor * fma(Z1.x, Z1.x, Z1.y * Z1.y);
      dstB[k2p] = norm_factor * fma(Z2.x, Z2.x, Z2.y * Z2.y);
    }
  }
}

kernel void b12_p1_coal(device const float *rawT [[buffer(0)]],
                        device float2 *T1 [[buffer(1)]],
                        device const float2 *w2048 [[buffer(2)]],
                        device const float2 *w22_lo [[buffer(3)]],
                        device const float2 *w3_hi [[buffer(4)]],
                        device const float2 *w3_lo [[buffer(5)]],
                        device const float *meanBuf [[buffer(6)]],
                        device const uint *lengthBuf [[buffer(7)]],
                        uint tid [[thread_position_in_threadgroup]],
                        uint tg_id [[threadgroup_position_in_grid]]) {
  threadgroup float2 smem[2048];
  const float mean = meanBuf[1];
  const uint length = *lengthBuf;
  const uint c = tg_id;
  const float2 wc = w3_lo[c];
  device const float *row = rawT + c * R_STRIDE;
  for (uint m = 0; m < 8; ++m) {
    uint r = tid + m * 256u;
    uint n = r * 2048u + c;
    float v = (n < length) ? (row[r] - mean) : 0.0f;
    smem[r] = v * cmul(w3_hi[r], wc);
  }
  threadgroup_barrier(mem_flags::mem_threadgroup);
  float2 out0[4], out1[4];
  fft2048_from_smem(smem, w2048, tid, out0, out1);

  device float2 *dst = T1 + c * T_STRIDE;
  for (uint m = 0; m < 4; ++m) {
    uint k1 = tid + m * 512u;
    uint p = k1 * c;
    float2 tw = cmul(w2048[p >> 11], w22_lo[p & 2047u]);
    dst[k1] = cmul(out0[m], tw);
  }
  for (uint m = 0; m < 4; ++m) {
    uint k1 = tid + 256u + m * 512u;
    uint p = k1 * c;
    float2 tw = cmul(w2048[p >> 11], w22_lo[p & 2047u]);
    dst[k1] = cmul(out1[m], tw);
  }
}

kernel void b12_p2_coal(device const float2 *T1_T [[buffer(0)]],
                        device float *P1 [[buffer(1)]],
                        device float *P2 [[buffer(2)]],
                        device const float2 *w2048 [[buffer(3)]],
                        constant float &norm_factor [[buffer(4)]],
                        uint tid [[thread_position_in_threadgroup]],
                        uint tg_id [[threadgroup_position_in_grid]]) {
  threadgroup float2 smem[2048];
  const uint k1 = tg_id;
  device const float2 *row = T1_T + k1 * T_STRIDE;
  for (uint m = 0; m < 8; ++m) {
    uint c = tid + m * 256u;
    smem[c] = row[c];
  }
  threadgroup_barrier(mem_flags::mem_threadgroup);
  float2 out0[4], out1[4];
  fft2048_from_smem(smem, w2048, tid, out0, out1);

  device float *dst1 = P1 + k1 * 1024u;
  device float *dst2 = P2 + (2047u - k1) * 1024u;
  for (uint m = 0; m < 2; ++m) {
    uint k2_0 = tid + m * 512u;
    float2 z0 = out0[m];
    dst1[k2_0] = norm_factor * fma(z0.x, z0.x, z0.y * z0.y);
    uint k2_1 = tid + 256u + m * 512u;
    float2 z1 = out1[m];
    dst1[k2_1] = norm_factor * fma(z1.x, z1.x, z1.y * z1.y);
  }
  for (uint m = 2; m < 4; ++m) {
    uint k2_0 = tid + m * 512u;
    float2 z0 = out0[m];
    dst2[2047u - k2_0] = norm_factor * fma(z0.x, z0.x, z0.y * z0.y);
    uint k2_1 = tid + 256u + m * 512u;
    float2 z1 = out1[m];
    dst2[2047u - k2_1] = norm_factor * fma(z1.x, z1.x, z1.y * z1.y);
  }
}

kernel void merge_power_coal(device const float *P0 [[buffer(0)]],
                             device const float *P1 [[buffer(1)]],
                             device const float *P2 [[buffer(2)]],
                             device float *power [[buffer(3)]],
                             constant uint &bins [[buffer(4)]],
                             uint2 lid [[thread_position_in_threadgroup]],
                             uint2 gid [[threadgroup_position_in_grid]]) {
  uint k2_base = gid.x * 32u;
  uint k1_base = gid.y * 32u;
  if (3u * (k2_base * 2048u + k1_base) >= bins) return;

  threadgroup float t0[32][33];
  threadgroup float t1[32][33];
  threadgroup float t2[32][33];

  uint in_k1 = k1_base + lid.y;
  uint in_k2 = k2_base + lid.x;
  for (uint s = 0; s < 32u; s += 8u) {
    uint idx = (in_k1 + s) * 1024u + in_k2;
    t0[lid.y + s][lid.x] = P0[idx];
    t1[lid.y + s][lid.x] = P1[idx];
    t2[lid.y + s][lid.x] = P2[idx];
  }
  threadgroup_barrier(mem_flags::mem_threadgroup);

  uint out_k1 = k1_base + lid.x;
  for (uint s = 0; s < 32u; s += 8u) {
    uint out_k2 = k2_base + lid.y + s;
    uint q = out_k2 * 2048u + out_k1;
    uint b = 3u * q;
    float v0 = t0[lid.x][lid.y + s];
    float v1 = t1[lid.x][lid.y + s];
    float v2 = t2[lid.x][lid.y + s];
    if (b + 2u < bins) {
      power[b]      = v0;
      power[b + 1u] = v1;
      power[b + 2u] = v2;
    } else {
      if (b < bins)      power[b]      = v0;
      if (b + 1u < bins) power[b + 1u] = v1;
    }
  }
}

// =========================================================================
// Stage 3: Compact Hit-List Harmonic Summing (4 bins/thread, zero planes
//          blit, zero planes atomics; exact hs_common.c addition order!)
// =========================================================================

inline void recordHit(uint i, uint k, float sum,
                      device atomic_uint *hitCount,
                      device Hit *hits,
                      constant SearchParams &sp) {
  uint j = (i + ((1u << k) >> 1u)) >> k;
  if (j < sp.limit && sum > sp.thresholds[k]) {
    uint slot = atomic_fetch_add_explicit(hitCount, 1u, memory_order_relaxed);
    if (slot < sp.capacity) {
      hits[slot] = Hit{(k << 28u) | j, sum};
    }
  }
}

kernel void kernelHarmonicsHits4(device const float *p [[buffer(0)]],
                                 device atomic_uint *hitCount [[buffer(1)]],
                                 device Hit *hits [[buffer(2)]],
                                 constant SearchParams &sp [[buffer(3)]],
                                 uint tid [[thread_position_in_grid]]) {
  uint base = sp.first + tid * 4u;
  if (base >= sp.end) return;
  for (uint d = 0; d < 4u; ++d) {
    uint i = base + d;
    if (i >= sp.end) break;
    float sum = p[i];
    recordHit(i, 0u, sum, hitCount, hits, sp);
    sum += p[(8u * i + 8u) >> 4];
    recordHit(i, 1u, sum, hitCount, hits, sp);
    sum += p[(12u * i + 8u) >> 4] + p[(4u * i + 8u) >> 4];
    recordHit(i, 2u, sum, hitCount, hits, sp);
    sum += p[(14u * i + 8u) >> 4] + p[(10u * i + 8u) >> 4]
         + p[(6u * i + 8u) >> 4] + p[(2u * i + 8u) >> 4];
    recordHit(i, 3u, sum, hitCount, hits, sp);
    sum += p[(15u * i + 8u) >> 4] + p[(13u * i + 8u) >> 4]
         + p[(11u * i + 8u) >> 4] + p[(9u * i + 8u) >> 4]
         + p[(7u * i + 8u) >> 4] + p[(5u * i + 8u) >> 4]
         + p[(3u * i + 8u) >> 4] + p[(i + 8u) >> 4];
    recordHit(i, 4u, sum, hitCount, hits, sp);
  }
}

// =========================================================================
// Fallback kernels for any non-(3*2^22) input size (unused in BRP4A)
// =========================================================================

kernel void kernelResampleFallback(device const float *input [[buffer(0)]],
                                   constant float *constSinSamples [[buffer(1)]],
                                   constant float *constCosSamples [[buffer(2)]],
                                   constant ResampParamsGPU &p [[buffer(3)]],
                                   device const uint *lengthBuf [[buffer(4)]],
                                   device float *output [[buffer(5)]],
                                   device atomic_float *sumOut [[buffer(6)]],
                                   threadgroup float *group_sum [[threadgroup(0)]],
                                   uint tid [[thread_position_in_grid]],
                                   uint lid [[thread_position_in_threadgroup]],
                                   uint simd_lane [[thread_index_in_simdgroup]],
                                   uint simd_id [[simdgroup_index_in_threadgroup]],
                                   uint tg_size [[threads_per_threadgroup]]) {
  uint length = *lengthBuf;
  float v = 0.0f;
  if (tid < length) {
    float t = float(tid) * p.dt;
    float x = p.Omega * t + p.Psi0;
    float sinX = deviceSinLUTLookup(constSinSamples, constCosSamples, x);
    float del_t = p.tau * sinX * p.step_inv - p.S0;
    int nearest_idx = (int)(float(tid) - del_t + 0.5f);
    v = input[nearest_idx];
  }
  output[tid] = v;
  float partial = simd_sum(v);
  if (simd_lane == 0u) group_sum[simd_id] = partial;
  threadgroup_barrier(mem_flags::mem_threadgroup);
  uint simd_groups = tg_size / 32u;
  if (simd_id == 0u) {
    float val = (simd_lane < simd_groups) ? group_sum[simd_lane] : 0.0f;
    float total = simd_sum(val);
    if (simd_lane == 0u) atomic_fetch_add_explicit(sumOut, total, memory_order_relaxed);
  }
}

kernel void kernelFinishMeanFallback(device float *meanOut [[buffer(0)]],
                                     device const uint *lengthBuf [[buffer(1)]],
                                     device uint *hitCount [[buffer(2)]]) {
  uint length = *lengthBuf;
  meanOut[1] = length ? (meanOut[0] / float(length)) : 0.0f;
  *hitCount = 0u;
}

kernel void kernelTimeSeriesPadding(device float *buffer [[buffer(0)]],
                                    device const float *meanBuf [[buffer(1)]],
                                    device const uint *offsetBuf [[buffer(2)]],
                                    uint index [[thread_position_in_grid]]) {
  if (index >= *offsetBuf) {
    buffer[index] = meanBuf[1];
  }
}

kernel void kernelPowerspectrum(device const float2 *input [[buffer(0)]],
                                device float *output [[buffer(1)]],
                                constant float &norm_factor [[buffer(2)]],
                                uint index [[thread_position_in_grid]]) {
  float2 z = input[index];
  output[index] = index == 0 ? 0.0f : norm_factor * fma(z.x, z.x, z.y * z.y);
}
