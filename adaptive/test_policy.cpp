// SPDX-License-Identifier: GPL-2.0-only
#include "policy.hpp"
#include <cassert>
#include <limits>
using namespace pacing;
int main() {
    Controller c;
    c.update({1,0,true});
    assert(c.interval==20);
    for (int i=0;i<200;i++) c.update({7,0,true});
    assert(c.interval==18);
    c.update({10.2,0,true});
    assert(c.interval==19);
    for (int i=0;i<4;i++) {
        c.update({10.2,0,true});
        assert(c.interval==19);
    }
    c.update({10.2,0,true});
    assert(c.interval==20);
    c.update({10.2,1,true});
    assert(c.interval==21);
    for (auto sample: {Reading{1,2,true}, Reading{1,3,true},Reading{1,-1,true},
                       Reading{1,0,false},Reading{11.3,0,true},Reading{0,0,true},
                       Reading{std::numeric_limits<double>::quiet_NaN(),0,true}}) {
        c.update(sample);
        assert(c.interval==32 && c.average==0);
        c.update({7,0,true});
        c.update({7.1,0,true});
        assert(c.interval==32);
        c.update({7,0,true});
        assert(c.interval<32);
    }
    for (int i=0;i<5000;i++) {
        c.update({6+(i%55)*.1,i%2,true});
        assert(c.interval>=18 && c.interval<=32);
    }
}
