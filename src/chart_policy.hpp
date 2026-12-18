#pragma once
#include <algorithm>
#include <cmath>

// Optional cadence for the large, unsplit CUDA sectors. The radial estimate
// limits how long we wait even when the previous Cholesky pivots were benign.
// This is a conditioning heuristic, not a bound on the scattering error.
inline int chart_interval_limit(int cap, int order, double r, double dr, double index,
                                double log_limit = 2.) {
    const double ratio = (order + .5) / r;
    const double evanescent = std::sqrt(std::max(0., ratio * ratio - 1.));
    const double step = std::abs(dr) * std::max(evanescent, std::abs(index - 1.));
    if (!(step > 0.))
        return cap;
    return std::max(1, int(std::min(double(cap), log_limit / step)));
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

// Limit the predicted log growth of evanescent modes between two
// normalizations. This is a local WKB estimate, not an error guarantee.
inline int chart_growth_limit(int cap, int order, double r, double dr, double index) {
    return chart_interval_limit(cap, order, r, dr, index, 3.5);
}

// Extrapolate the last log pivot spread per layer. Increase the interval
// by at most a factor of two. Return zero to request a conservative restart.
inline int next_growth_interval(int elapsed, int limit, double ratio) {
    if (!std::isfinite(ratio) || ratio < 1. || ratio > 48.)
        return 0;
    if (elapsed < 1)
        return std::min(4, limit);
    const int cap = std::min(limit, 2 * elapsed);
    if (ratio == 1.)
        return cap;
    const double steps = elapsed * std::log(20.) / std::log(ratio);
    return std::max(1, int(std::min(double(cap), steps)));
}
