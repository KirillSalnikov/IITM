#pragma once
#include <algorithm>
#include <cmath>

// Optional cadence for the large, unsplit CUDA sectors. The radial estimate
// limits how long we wait even when the previous Cholesky pivots were benign.
// This is a conditioning heuristic, not a bound on the scattering error.
inline int chart_interval_limit(int cap, int order, double r, double dr, double index) {
    const double ratio = (order + .5) / r;
    const double evanescent = std::sqrt(std::max(0., ratio * ratio - 1.));
    const double step = std::abs(dr) * std::max(evanescent, std::abs(index - 1.));
    if (!(step > 0.))
        return cap;
    return std::max(1, int(std::min(double(cap), 2. / step)));
}

inline int next_chart_interval(int interval, int limit, double pivot_ratio) {
    if (!std::isfinite(pivot_ratio) || pivot_ratio < 1.)
        return 1;
    if (pivot_ratio > 8.)
        return std::min(limit, std::max(1, interval / 2));
    if (pivot_ratio <= 3.5)
        return std::min(limit, interval * 2);
    return std::min(limit, interval);
}
