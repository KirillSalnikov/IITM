#pragma once
#include <cmath>
#include <stdexcept>

// Largest binary power <= sqrt(irregular / regular). The two amplitudes
// are finite and positive, but their ratio may exceed DBL_MAX.
inline double chart_binary_scale(double regular, double irregular) {
    if (!(regular > 0. && irregular >= regular && std::isfinite(irregular)))
        throw std::range_error("invalid radial amplitudes");
    int er, ei;
    const double mr = std::frexp(regular, &er), mi = std::frexp(irregular, &ei);
    const int exponent = (ei - er - int(mi < mr)) / 2;
    if (exponent >= 1024)
        throw std::range_error("radial balance exceeds FP64 range");
    return std::ldexp(1., exponent);
}
