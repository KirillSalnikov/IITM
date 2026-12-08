#pragma once
#include "material.hpp"
#include <algorithm>
#include <array>
#include <cmath>
#include <stdexcept>
struct Grid {
    std::vector<double> x, w;
};
inline Grid gauss(int count, double lo, double hi) {
    Grid g;
    g.x.resize(count);
    g.w.resize(count);
    for (int i = 0; i < (count + 1) / 2; i++) {
        double z = std::cos(M_PI * (i + .75) / (count + .5)), dp = 0;
        for (int iter = 0; iter < 30; iter++) {
            double p = 1, prev = 0;
            for (int j = 1; j <= count; j++) {
                double v = ((2 * j - 1) * z * p - (j - 1) * prev) / j;
                prev = p;
                p = v;
            }
            dp = count * (prev - z * p) / (1 - z * z);
            double delta = p / dp;
            if (std::abs(delta) < 2e-16)
                break;
            z -= delta;
            if (iter == 29)
                throw std::runtime_error("Gauss root iteration");
        }
        double d = (hi - lo) * .5;
        g.x[i] = (hi + lo) * .5 - d * z;
        g.x[count - 1 - i] = (hi + lo) * .5 + d * z;
        g.w[i] = g.w[count - 1 - i] = 2 * d / ((1 - z * z) * dp * dp);
    }
    return g;
}
struct Mode {
    int l, m, pol, offset;
    int components() const { return pol + 1; }
};
inline std::vector<Mode> modes(int L, int sector, int parity) {
    std::vector<Mode> out;
    int off = 0;
    for (int l = 1; l <= L; l++)
        for (int m = -l; m <= l; m++)
            if ((m % 6 + 6) % 6 == sector) {
                int p = (l + m + parity) % 2;
                out.push_back({l, m, p, off});
                off += 1 + p;
            }
    return out;
}
struct Angular {
    std::vector<double> d, pi, tau;
    int half;
};
inline Angular angular(const std::vector<Mode> &modes, const Grid &theta, bool half_sphere = true) {
    Angular a;
    a.half = half_sphere ? theta.x.size() / 2 : theta.x.size();
    size_t len = modes.size() * a.half;
    a.d.resize(len);
    a.pi.resize(len);
    a.tau.resize(len);
    int L = modes.empty() ? 0 : modes.back().l;
    std::vector<std::vector<int>> by_m(2 * L + 1);
    for (int j = 0; j < int(modes.size()); j++)
        by_m[modes[j].m + L].push_back(j);
#ifdef WITH_CUDA
#pragma omp parallel for schedule(dynamic, 1)
    for (int m = -L; m <= L; m++) {
        const auto &ids = by_m[L + m];
        if (ids.empty())
            continue;
        int k = std::abs(m);
        for (int t = 0; t < a.half; t++) {
            double x = theta.x[t], sin_theta = std::sqrt((1 - x) * (1 + x));
            if (sin_theta == 0.) {
                for (int id : ids) {
                    const int l = modes[id].l;
                    const size_t pos = size_t(id) * a.half + t;
                    const double parity = x < 0 && l % 2 ? -1. : 1.;
                    a.d[pos] = k ? 0. : parity;
                    if (k == 1) {
                        const double ratio = .5 * std::sqrt(double(l * (l + 1))) *
                                             (m < 0 ? -1. : 1.) * parity * x;
                        a.pi[pos] = m * ratio;
                        a.tau[pos] = x * ratio;
                    }
                }
                continue;
            }
            double prev = 0, v = (m < 0 && k % 2) ? -1. : 1.;
            for (int h = 1; h <= k; h++)
                v *= sin_theta * std::sqrt((2. * h - 1) / (2 * h));
            for (int l = k; l <= L; l++) {
                double sm = std::sqrt(double(l * l - k * k));
                if (l >= 1) {
                    int idx = ids[l - std::max(k, 1)];
                    size_t pos = size_t(idx) * a.half + t;
                    a.d[pos] = v;
                    a.pi[pos] = m * v / sin_theta;
                    a.tau[pos] = (l * x * v - sm * prev) / sin_theta;
                }
                double next =
                    ((2 * l + 1) * x * v - sm * prev) / std::sqrt(double((l + 1) * (l + 1) - k * k));
                prev = v;
                v = next;
            }
        }
    }
#else
    std::vector<double> sine(a.half), diagonal_factor(L + 1);
    std::vector<int> poles;
    for (int t = 0; t < a.half; ++t) {
        const double x = theta.x[t];
        sine[t] = std::sqrt((1 - x) * (1 + x));
        if (sine[t] == 0.) {
            poles.push_back(t);
            sine[t] = 1.; // The analytic pole limits are written below.
        }
    }
    for (int h = 1; h <= L; ++h)
        diagonal_factor[h] = std::sqrt((2. * h - 1) / (2 * h));
#pragma omp parallel for schedule(dynamic, 1)
    for (int m = -L; m <= L; ++m) {
        const auto &ids = by_m[L + m];
        if (ids.empty())
            continue;
        const int k = std::abs(m);
        std::vector<double> prev(a.half, 0.), current(a.half, (m < 0 && k % 2) ? -1. : 1.);
        for (int h = 1; h <= k; ++h) {
#pragma omp simd
            for (int t = 0; t < a.half; ++t)
                current[t] *= sine[t] * diagonal_factor[h];
        }
        // Each SIMD lane is one quadrature angle of the same degree recurrence.
        for (int l = k; l <= L; ++l) {
            const double sm = std::sqrt(double(l * l - k * k));
            const double den = std::sqrt(double((l + 1) * (l + 1) - k * k));
            if (l > 0) {
                const size_t row = size_t(ids[l - std::max(k, 1)]) * a.half;
#pragma omp simd
                for (int t = 0; t < a.half; ++t) {
                    const double v = current[t], x = theta.x[t];
                    a.d[row+t] = v;
                    a.pi[row+t] = m * v / sine[t];
                    a.tau[row+t] = (l * x * v - sm * prev[t]) / sine[t];
                    prev[t] = ((2*l+1) * x * v - sm * prev[t]) / den;
                }
                for (int t : poles) {
                    const double x = theta.x[t];
                    const double parity = x < 0 && l % 2 ? -1. : 1.;
                    const double ratio = k == 1 ? .5 * std::sqrt(double(l*(l+1))) *
                                                   (m < 0 ? -1. : 1.) * parity * x : 0.;
                    a.d[row+t] = k ? 0. : parity;
                    a.pi[row+t] = m * ratio;
                    a.tau[row+t] = x * ratio;
                }
            } else {
                // P_0^0 = 1, P_1^0 = cos(theta).
                std::copy_n(theta.x.data(), a.half, prev.data());
            }
            prev.swap(current);
        }
    }
#endif
    return a;
}
struct Wave {
    double j[2]{};
    Z h[2]{}, g[2][2]{};
};
// Form the scaled functions before converting to FP64. At small radii the
// physical Hankel function can exceed DBL_MAX although its scaled value and
// the products entering G are finite. Scaling an already overflowed double
// cannot recover these quantities.
inline Wave scaled_wave(int l, int pol, double x, long double &scale) {
    using LongZ = std::complex<long double>;
    const LongZ I(0, 1);
    const long double r = x;
    const long double j = std::sph_bessel(l, r), y = std::sph_neumann(l, r);
    long double regular[2]{};
    LongZ outgoing[2]{};
    if (pol == 0) {
        regular[0] = j;
        outgoing[0] = LongZ(j, y);
    } else {
        regular[0] = std::sph_bessel(l - 1, r) - l*j/r;
        outgoing[0] = LongZ(regular[0], std::sph_neumann(l - 1, r) - l*y/r);
        const long double a = std::sqrt(static_cast<long double>(l)*(l+1))/r;
        regular[1] = a*j;
        outgoing[1] = a*LongZ(j, y);
    }
    scale = 1;
    for (int h = 0; h <= pol; ++h)
        scale = std::max(scale, std::abs(outgoing[h]));
    if (!std::isfinite(scale))
        throw std::runtime_error("scaled radial wave exceeds long-double range");
    Wave result;
    for (int h = 0; h <= pol; ++h) {
        result.j[h] = double(regular[h]*scale);
        result.h[h] = Z(outgoing[h]/scale);
        for (int b = 0; b <= pol; ++b)
            result.g[h][b] = Z(.5L*I*(outgoing[h]*regular[b]+regular[h]*outgoing[b]));
    }
    return result;
}
inline std::vector<Wave> scaled_modal_waves(const std::vector<Mode> &ms, double r,
                                           std::vector<long double> &scales) {
    std::vector<Wave> result(ms.size());
    scales.resize(ms.size());
    int last = -1;
    Wave pair[2];
    long double scale[2];
    for (size_t i = 0; i < ms.size(); ++i) {
        if (ms[i].l != last) {
            last = ms[i].l;
            for (int pol = 0; pol < 2; ++pol)
                pair[pol] = scaled_wave(last, pol, r, scale[pol]);
        }
        result[i] = pair[ms[i].pol];
        scales[i] = scale[ms[i].pol];
    }
    return result;
}
inline Wave wave(int l, int pol, double x) {
    const Z I(0, 1);
    double j = std::sph_bessel(l, x), y = std::sph_neumann(l, x);
    Wave v;
    if (pol == 0) {
        v.j[0] = j;
        v.h[0] = Z(j, y);
    } else {
        double dj = std::sph_bessel(l - 1, x) - l * j / x, dy = std::sph_neumann(l - 1, x) - l * y / x;
        v.j[0] = dj;
        v.h[0] = Z(dj, dy);
        double a = std::sqrt(double(l * (l + 1))) / x;
        v.j[1] = a * j;
        v.h[1] = a * Z(j, y);
    }
    for (int i = 0; i <= pol; i++)
        for (int h = 0; h <= pol; h++)
            v.g[i][h] = .5 * I * (v.h[i] * v.j[h] + v.j[i] * v.h[h]);
    return v;
}
// Radial functions are independent of azimuthal order at a fixed radius.
inline std::vector<Wave> modal_waves(const std::vector<Mode> &ms, double r) {
    std::vector<Wave> result(ms.size());
    int last = -1;
    Wave pair[2];
    for (size_t i = 0; i < ms.size(); ++i) {
        const auto mode = ms[i];
        if (mode.l != last) {
            last = mode.l;
            for (int pol = 0; pol < 2; ++pol)
                pair[pol] = wave(last, pol, r);
        }
        result[i] = pair[mode.pol];
    }
    return result;
}
inline Z mie(int l, int pol, double x, double n) {
    double j = std::sph_bessel(l, x), dj = std::sph_bessel(l - 1, x) - l * j / x;
    double y = std::sph_neumann(l, x), dy = std::sph_neumann(l - 1, x) - l * y / x;
    double jn = std::sph_bessel(l, n * x), dn = std::sph_bessel(l - 1, n * x) - l * jn / (n * x);
    double f = pol == 0 ? n : 1 / n;
    return -(f * dn * j - jn * dj) / (f * dn * Z(j, y) - jn * Z(dj, dy));
}

// psi_l'(z)/psi_l(z) = (l+1)/z - j_(l+1)(z)/j_l(z).
// Evaluate the Bessel ratio as a continued fraction by modified Lentz iteration.
// This avoids exponential overflow of the individual functions inside a lossy core.
inline Z mie(int l, int pol, double x, Z n) {
    if (n.imag() == 0.) return mie(l, pol, x, n.real());
    const Z z = n*x;
    Z c = (2.*l+3.)/z, fraction = c, d = 0.;
    for (int step=1; step<=100000; ++step) {
        const Z b = (2.*(l+step)+3.)/z;
        c = b - 1./c;
        d = b - d;
        if (std::abs(c)<1e-150) c=1e-150;
        if (std::abs(d)<1e-150) d=1e-150;
        d = 1./d;
        const Z delta = c*d;
        fraction *= delta;
        if (std::abs(delta-1.)<2e-15) {
            const Z log_deriv = (l+1.)/z - 1./fraction;
            const Z boundary = (pol == 0 ? n : 1./n) * log_deriv;
            const double j=std::sph_bessel(l,x), y=std::sph_neumann(l,x);
            const double dj=std::sph_bessel(l-1,x)-l*j/x, dy=std::sph_neumann(l-1,x)-l*y/x;
            return -(boundary*j-dj)/(boundary*Z(j,y)-Z(dj,dy));
        }
    }
    throw std::runtime_error("Mie logarithmic derivative did not converge");
}
