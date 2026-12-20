// SPDX-License-Identifier: GPL-2.0-only
#pragma once
#include <chrono>
#include <cstdlib>
#include <cstdio>
#include <vector>
#include <ctime>

namespace bench {
using Clock = std::chrono::steady_clock;
inline double ms() {
    return std::chrono::duration<double, std::milli>(Clock::now().time_since_epoch()).count();
}
inline double cpu() {
    struct timespec t;
    clock_gettime(CLOCK_PROCESS_CPUTIME_ID, &t);
    return 1000. * t.tv_sec + 1.e-6 * t.tv_nsec;
}
struct Record {
    double mark[10], gpu[3], wait[3], cpu_ms;
    unsigned long long ticks[8];
};
inline Record r;
inline std::vector<Record> rows;
inline double enter, setup, loop_end, ns_per_tick = 0;
inline void tick(int i) { r.mark[i] = ms(); }
inline void save() {
    auto fp = std::fopen("stages.csv", "w");
    if (!fp) std::abort();
    std::fprintf(fp, "index,prep,resample,spectrum,thresholds,harmonics,scan,boinc,profile,sleep,total,cpu,"
                     "gpu1,gpu2,gpu3,wait1,wait2,wait3,modulation,length,gather,mean,pad,fft,power,sum\n");
    int n = 0;
    for (auto &row: rows) {
        std::fprintf(fp, "%d", n++);
        for (int i=1;i<=9;++i) std::fprintf(fp,",%.7f",row.mark[i]-row.mark[i-1]);
        std::fprintf(fp,",%.7f,%.7f",row.mark[9]-row.mark[0],row.cpu_ms);
        for (double t: row.gpu) std::fprintf(fp,",%.7f",t);
        for (double t: row.wait) std::fprintf(fp,",%.7f",t);
        for (auto t: row.ticks) std::fprintf(fp,",%.7f",t * ns_per_tick / 1e6);
        std::fprintf(fp,"\n");
    }
    std::fclose(fp);
    fp = std::fopen("phases.csv","w");
    if (!fp) std::abort();
    std::fprintf(fp,"setup_ms,loop_ms,cleanup_ms,ns_per_tick\n%.7f,%.7f,%.7f,%.9f\n",
                 setup-enter,loop_end-setup,ms()-loop_end,ns_per_tick);
    std::fclose(fp);
}
void startCounters();
void collectCounters();
void finishCounters();
}
