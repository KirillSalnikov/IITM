#pragma once
#include <algorithm>
#include <cmath>
#include <cstdlib>
#include <stdexcept>
#include <vector>

// Match the trace of the unimodular transfer across a homogeneous cell,
// including all orders of h for the frozen transverse wavenumber. Use
// dimensionless quantities: c=(C0-Cm)/(chi*h*h) is a divided difference.
// Its direct evaluation loses significant digits in thin contact layers.
inline double matched_phase_weight(bool electric, double eps, double z, double h) {
    if (!(eps > 1. && std::isfinite(eps) && z >= 0. && std::isfinite(z) && h >= 0. &&
          h * std::sqrt(eps) <= 1.5707963267948966))
        throw std::invalid_argument("phase fitting requires n > 1 and n*h <= pi/2; increase Nr");
    if (h == 0.)
        return 1.;
    z = std::min(eps, z);
    const double chi = eps - 1.;
    const double x = h * std::sqrt(std::abs(1. - z)), y = h * std::sqrt(eps - z);
    const auto sinc = [](double s) { return s == 0. ? 1. : std::sin(s) / s; };
    const auto sinhc = [](double s) { return s == 0. ? 1. : std::sinh(s) / s; };
    const double c0 = z > 1. ? std::cosh(x) : std::cos(x);
    const double s0 = z > 1. ? sinhc(x) : sinc(x);
    const double d = z > 1.
                         ? ((z - 1.) * std::pow(sinhc(.5 * x), 2) + (eps - z) * std::pow(sinc(.5 * y), 2)) / (2. * chi)
                         : .5 * sinc(.5 * (y + x)) * sinc(.5 * (y - x));
    const double a = electric ? .25 * (c0 + std::cos(y)) * chi * z / eps : 0.;
    const double b = .5 * s0 * (electric ? 1. - z * chi / eps : 1.);
    const double root = std::sqrt(b * b + 4. * a * d);
    const double weight = b >= 0. ? 2. * d / (b + root) : (root - b) / (2. * a);
    if (!(weight > 0. && std::isfinite(weight)))
        throw std::invalid_argument("invalid phase weight");
    return weight;
}

// For the newest intersected face at distance d the intersection radius
// rho=sqrt(r^2-d^2) has a singular derivative at contact. Equidistribute
// (1-mix) dr + mix d(rho) without moving any geometric breakpoints.
template <class Grid>
inline Grid contact_grid(std::vector<double> cuts, int count, double apothem, double halfheight, double mix) {
    std::sort(cuts.begin(), cuts.end());
    cuts.erase(std::unique(cuts.begin(), cuts.end()), cuts.end());
    const int n = int(cuts.size()) - 1;
    if (n < 1 || count < 2 * n || !(mix > 0. && mix <= 1.))
        throw std::invalid_argument("invalid contact grid");
    struct Panel {
        double a, b, d, m;
        double rho(double r) const { return std::sqrt(std::max(0., (r - d) * (r + d))); }
        double coord(double r) const { return (1. - m) * (r - a) + m * (rho(r) - rho(a)); }
        double inverse(double s) const {
            double l = a, u = b;
            for (int j = 0; j < 54; j++) {
                double v = (l + u) * .5;
                if (coord(v) < s)
                    l = v;
                else
                    u = v;
            }
            return (l + u) * .5;
        }
    };
    std::vector<Panel> ps;
    double sum = 0.;
    for (int i = 0; i < n; ++i) {
        double a = cuts[i], b = cuts[i + 1], d = 0.;
        for (double dist : {apothem, halfheight})
            if (dist <= a)
                d = std::max(d, dist);
        ps.push_back({a, b, d, mix});
        sum += ps.back().coord(b);
    }
    int done = 0;
    double part = 0.;
    Grid grid;
    for (const auto &p : ps) {
        const double length = p.coord(p.b);
        part += length;
        int target = std::lround((count - 2 * n) * part / sum);
        int k = target - done + 2;
        done = target;
        double l = p.a;
        for (int i = 0; i < k; i++) {
            const double u = i + 1 < k ? p.inverse(length * (i + 1) / k) : p.b;
            if (!(u > l))
                throw std::runtime_error("collapsed contact layer");
            grid.x.push_back(.5 * (l + u));
            grid.w.push_back(u - l);
            l = u;
        }
    }
    return grid;
}
