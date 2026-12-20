#include "../src/chart_balance.hpp"
#include "../src/chart_policy.hpp"
#include <cassert>
#include <limits>

int main() {
    // At ka=200 and L=405 both functions are representable, their ratio overflows.
    const double r = 1.797081829365e-239, h = 8.87978872344e233;
    const double s = chart_binary_scale(r, h);
    assert(std::isfinite(s) && r*s <= h/s && 4*r*s > h/s);
    assert(chart_binary_scale(0.75, 2.) == 1.);
    assert(chart_binary_scale(0.25, 4.) == 4.);
    // At fixed L a thin layer at a larger radius allows a longer interval.
    assert(chart_interval_limit(12, 300, 143.13, .1203, 1.3116) == 9);
    assert(chart_interval_limit(12, 368, 261., .1203, 1.3116) == 12);
    assert(chart_interval_limit(8, 368, 261., .1203, 1.3116) == 8);
    assert(chart_interval_limit(12, 300, 1., 1., 1.3116) == 1);
    assert(chart_interval_limit(12, 12, 30., .5, 1.) == 12);
    assert(next_chart_interval(4, 12, 2.) == 8);
    assert(next_chart_interval(8, 12, 2.) == 12);
    assert(next_chart_interval(12, 9, 4.) == 9);
    assert(next_chart_interval(12, 12, 9.) == 6);
    assert(next_chart_interval(1, 12, 9.) == 1);
    assert(next_chart_interval(12, 12, std::numeric_limits<double>::quiet_NaN()) == 1);
    assert(chart_growth_limit(16, 300, 143.13, .1203, 1.3116) == 15);
    assert(next_growth_interval(0, 16, 1.) == 4);
    assert(next_growth_interval(4, 16, 1.) == 8);
    assert(next_growth_interval(8, 16, 20.) == 8);
    assert(next_growth_interval(8, 16, 30.) == 7);
    assert(next_growth_interval(8, 6, 2.) == 6);
    assert(!next_growth_interval(8, 16, 49.));
    assert(!next_growth_interval(4, 16, std::numeric_limits<double>::quiet_NaN()));
}
