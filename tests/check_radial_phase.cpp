#include "../src/radial_dispersion.hpp"
#include <cassert>

// Independent check using the exact uniform slab propagator, including
// evanescent exterior waves that still propagate inside the dielectric.
static double trace_error(bool electric, double eps, double z, double h) {
    const double chi = eps - 1., k = std::sqrt(std::abs(1. - z));
    const double c = z > 1. ? std::cosh(k*h) : std::cos(k*h);
    const double s = k == 0. ? h : (z > 1. ? std::sinh(k*h) : std::sin(k*h)) / k;
    const double t = h * radial_phase_weight(electric, eps, z, h);
    const double u = electric ? chi : 0.;
    const double v = electric ? z * chi / eps : chi;
    const double d = t * t * u * v / 4.;
    const double semi_trace = ((1.-d)*c - .5*t*s*(v + (1.-z)*u)) / (1.+d);
    return std::abs(semi_trace - std::cos(h * std::sqrt(eps-z)));
}

int main() {
    const double eps = 1.3116 * 1.3116;
    for (bool electric : {false, true}) {
        for (double z : {0., .3, .82, 1., 1.4}) {
            const double a = trace_error(electric, eps, z, .2);
            const double b = trace_error(electric, eps, z, .1);
            assert(a > 0. && b < a/50.);
        }
        assert(radial_phase_weight(electric, eps, 8., .1) == radial_phase_weight(electric, eps, eps, .1));
        assert(radial_phase_weight(electric, eps, .4, 0.) == 1.);
    }
    try {
        radial_phase_weight(false, eps, 0., 8.);
        return 1;
    } catch (const std::invalid_argument &) {
        return 0;
    }
}
