// SPDX-License-Identifier: GPL-2.0-only
// Compile with: c++ -std=c++17 test_policy.cpp
#define ERP_M2OPT_RELEASE104
#include "policy.hpp"
#include <cassert>
#include <limits>

int main() {
    using namespace pacing;
    setenv("ERP_FLOOR_MS", "6", 1);
    Controller c;
    assert(c.interval == 12 && c.nominal_floor == 10);
    for (int i = 0; i < 100; ++i) c.update({7, 0, true});
    assert(c.interval == 10);
    c.update({10.2, 0, true});
    assert(c.interval == 11);
    for (int i = 0; i < 4; ++i) c.update({10.2, 0, true});
    assert(c.interval == 11);
    c.update({10.2, 0, true});
    assert(c.interval == 12);
    c.update({8, 1, true});
    assert(c.interval == 21);
    for (auto sample: {Reading{7, 2, true}, Reading{7, -1, true}, Reading{7, 0, false},
                       Reading{11.25, 0, true}, Reading{0, 0, true},
                       Reading{std::numeric_limits<double>::quiet_NaN(), 0, true}}) {
        c.update(sample);
        assert(c.interval == 32 && c.average == 0);
        c.update({7, 0, true});
        c.update({7.1, 0, true});
        assert(c.interval == 32);
        c.update({7, 0, true});
        assert(c.interval < 32);
    }
}
