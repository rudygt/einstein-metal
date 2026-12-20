// SPDX-License-Identifier: GPL-2.0-only
#pragma once
#include "policy.hpp"
#include <chrono>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <Foundation/Foundation.hpp>
#include <IOKit/IOKitLib.h>
#include <IOKit/ps/IOPowerSources.h>
#include <IOKit/ps/IOPSKeys.h>
#include <mach/mach_time.h>

namespace pacing {
// Read-only PSTR query using the same AppleSMC layout as mac/telemetry.py.
// Reject unknown layouts instead of interpreting them as watts.
class Sensor {
    struct Request {
        uint32_t key;
        uint8_t reserved[24];
        uint32_t size, type;
        uint8_t attributes, padding[3], result, status, command, align;
        uint32_t data;
        uint8_t bytes[32];
    };
    static_assert(sizeof(Request) == 80);
    io_connect_t conn = 0;
    bool query(uint8_t command, Request& reply) {
        Request req{};
        req.key = 0x50535452; // PSTR
        req.size = command == 5 ? 4 : 0;
        req.command = command;
        size_t length = sizeof(reply);
        return IOConnectCallStructMethod(conn, 2, &req, sizeof(req), &reply, &length)
            == KERN_SUCCESS && length == sizeof(reply) && !reply.result;
    }
    bool connect() {
        auto service = IOServiceGetMatchingService(0, IOServiceMatching("AppleSMC"));
        if (!service) return false;
        auto rc = IOServiceOpen(service, mach_task_self(), 0, &conn);
        IOObjectRelease(service);
        if (rc != KERN_SUCCESS) { conn = 0; return false; }
        Request info{};
        if (query(9, info) && info.size == 4 && info.type == 0x666c7420) return true;
        close();
        return false;
    }
    void close() {
        if (conn) IOServiceClose(conn);
        conn = 0;
    }
public:
    Sensor() = default;
    Sensor(const Sensor&) = delete;
    Sensor& operator=(const Sensor&) = delete;
    ~Sensor() { close(); }
    Reading read() {
        float watts = 0;
        Request out{};
        if ((conn || connect()) && query(5, out)) std::memcpy(&watts,out.bytes,sizeof watts);
        else close();
        auto info = IOPSCopyPowerSourcesInfo();
        auto supply = info ? IOPSGetProvidingPowerSourceType(info) : nullptr;
        bool ac = supply && CFEqual(supply,CFSTR(kIOPSACPowerValue));
        if (info) CFRelease(info);
        auto proc = NS::ProcessInfo::processInfo();
        return {watts, proc ? int(proc->thermalState()) : -1, ac};
    }
};

class Pacer {
    Sensor sensor;
    Controller policy;
    mach_timebase_info_data_t scale{};
    uint64_t next = 0, start = 0, deadline = 0, previous = 0;
    unsigned iteration = 0;
    FILE *trace = nullptr;
    uint64_t ticks(double ms) const {
        return uint64_t(ms * 1.0e6 * scale.denom / scale.numer);
    }
public:
    Pacer() {
        mach_timebase_info(&scale);
        start = mach_absolute_time();
        if (std::getenv("ERP_PACE_TRACE")) trace = std::fopen("pace.csv","wx");
        if (trace) std::fprintf(trace,"index,ms,watts,thermal,ac,average,interval_ms\n");
    }
    ~Pacer() { if (trace) std::fclose(trace); }
    void begin() {
        const auto now = mach_absolute_time();
        if (previous && now-previous > ticks(1000)) {
            policy = Controller{};
            next = 0;
        }
        if (now >= next) {
            const auto r = sensor.read();
            policy.update(r);
            if (trace) std::fprintf(trace,"%u,%.3f,%.4f,%d,%d,%.4f,%.2f\n",iteration,
                double(now-start)/ticks(1),r.watts,r.thermal,int(r.ac),policy.average,policy.interval);
            if (trace) std::fflush(trace);
            next = now + ticks(250);
        }
        previous = now;
        deadline = now + ticks(policy.interval);
        ++iteration;
    }
    void finish() const {
        // Use this iteration's start. Never catch up after a long checkpoint.
        if (mach_absolute_time() < deadline) mach_wait_until(deadline);
    }
};
}
