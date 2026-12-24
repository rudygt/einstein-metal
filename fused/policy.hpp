// SPDX-License-Identifier: GPL-2.0-only
#pragma once
#include <algorithm>
#include <cmath>
#include <cstdlib>

namespace pacing {
struct Reading {
    double watts;
    int thermal; // NSProcessInfo thermalState
    bool ac;
};

struct Controller {
    double interval = 20.0;
    double average = 0.0;
    double previous = 0;
    unsigned hold = 1;
    unsigned repeated = 0;
#ifdef ERP_M2OPT_RELEASE104
    static constexpr double nominal_floor = 10.0;
    Controller() : interval(12.0) {}
#else
    double nominal_floor = 18.0;

    Controller() {
        if (const char *env = std::getenv("ERP_FLOOR_MS")) {
            char *end = nullptr;
            double v = std::strtod(env, &end);
            if (end && end != env && std::isfinite(v)) {
                nominal_floor = std::clamp(v, 6.0, 32.0);
                interval = std::min(interval, std::max(nominal_floor, 12.0));
            }
        }
    }

#endif

    // Safety checks run on every poll. PSTR on this Mac is normally refreshed
    // once per second. Do not feed stale copies into the feedback loop.
    void update(Reading r) {
        if (!r.ac || r.thermal < 0 || r.thermal >= 2 ||
            !std::isfinite(r.watts) || r.watts <= 0 || r.watts >= 11.25) {
            interval = 32.0;
            average = previous = 0.0;
            hold = 2;
            repeated = 0;
            return;
        }
        const double floor = r.thermal == 1 ? 21.0 : nominal_floor;
        interval = std::max(interval, floor);
        // Re-evaluate sustained constant readings after five polls.
        if (previous == r.watts && ++repeated < 5) return;
        previous = r.watts;
        repeated = 0;
        average = average ? average + .60 * (r.watts - average) : r.watts;
        if (r.watts >= 10.1 || average > 9.55) {
            interval += r.watts >= 10.1 ? 1.0 : 0.5;
            hold = 1;
        } else if (hold) {
            --hold;
        } else if (average < 8.9 && r.watts < 9.25) {
            interval -= average < 8.1 ? 0.75 : 0.25;
        }
        interval = std::clamp(interval, floor, 32.0);
    }
};
}
