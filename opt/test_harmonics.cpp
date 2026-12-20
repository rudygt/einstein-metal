// SPDX-License-Identifier: GPL-2.0-only
#include <algorithm>
#include <array>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <numeric>
#include <random>
#include <vector>
#include "hs_common.h"

using uint = unsigned;
using atomic_uint = unsigned;
static_assert(sizeof(unsigned) == sizeof(float) && sizeof(float) == 4);
constexpr int memory_order_relaxed = 0;
void atomic_fetch_max_explicit(uint *dst, uint v, int) { *dst = std::max(*dst,v); }
void atomic_store_explicit(uint *dst, uint v, int) { *dst=v; }
template<class T> T as_type(float x) { T v; memcpy(&v,&x,4); return v; }
#include "shader.inc"

int main() {
    std::mt19937 rng(43819);
    int cases = 0;
    for (uint n : {1u, 3u, 17u, 1023u, 1024u, 1025u, 2119u}) {
        for (uint end : {n, 2*n+1, 16*n-1, 16*n+8}) {
            for (uint first : {0u, 1u, 7u, 8u, 15u, 16u, 64u, 128u}) {
                if (first >= end) continue;
                uint pages = (n >> LOG_PS_PAGE_SIZE)+1;
                uint bounds[] = {first, n, pages, LOG_PS_PAGE_SIZE};
                std::vector<uint> indices(end-first);
                std::iota(indices.begin(),indices.end(),0);
                for (uint trial=0; trial<6; ++trial) {
                    std::vector<float> p(end);
                    for (auto &x : p) x = trial==0 ? 1.f : float(rng()%1000000)/8191.f;
                    p[0]=0;
                    float thr[5];
                    for (uint k=0;k<5;++k) {
                        float base[] = {1.f,0.f,1.e6f,55.f,95.f,116.f};
                        thr[k] = base[trial]*(1u<<k);
                    }
                    std::vector<float> expected(4*n);
                    std::vector<int32_t> flags(5*pages);
                    float *ref[5] = {p.data()};
                    int32_t *marks[5];
                    for (uint k=0;k<5;++k) {
                        if (k) ref[k] = expected.data()+(k-1)*n;
                        marks[k] = flags.data()+k*pages;
                    }
                    if (harmonic_summing(ref,marks,p.data(),first,n,end,thr)) return 2;
                    std::vector<uint> out(4*n), dirty(5*pages);
                    std::shuffle(indices.begin(),indices.end(),rng);
                    for (uint tid : indices)
                        kernelHarmonics(p.data(),out.data(),dirty.data(),bounds,thr,tid);
                    if (memcmp(expected.data(),out.data(),out.size()*4) ||
                        memcmp(flags.data(),dirty.data(),dirty.size()*4)) {
                        fprintf(stderr,"Mismatch n=%u end=%u first=%u trial=%u\n",n,end,first,trial);
                        return 1;
                    }
                    ++cases;
                }
            }
        }
    }
    printf("%d shuffled-order cases matched upstream harmonic sums and dirty pages.\n",cases);
}
