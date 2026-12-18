#include "../src/radial_dispersion.hpp"
#include "../src/radial_flow.hpp"
#include <cassert>

// Independent check using the exact uniform slab propagator, including
// evanescent exterior waves that still propagate inside the dielectric.
static double trace_error(bool electric, double eps, double z, double h, bool exact = false) {
    const double chi = eps - 1., k = std::sqrt(std::abs(1. - z));
    const double c = z > 1. ? std::cosh(k * h) : std::cos(k * h);
    const double s = k == 0. ? h : (z > 1. ? std::sinh(k * h) : std::sin(k * h)) / k;
    const double t = h * (exact ? matched_phase_weight(electric, eps, z, h) : radial_phase_weight(electric, eps, z, h));
    const double u = electric ? chi : 0.;
    const double v = electric ? z * chi / eps : chi;
    const double d = t * t * u * v / 4.;
    const double semi_trace = ((1. - d) * c - .5 * t * s * (v + (1. - z) * u)) / (1. + d);
    return std::abs(semi_trace - std::cos(h * std::sqrt(eps - z)));
}

int main() {
    for (double eps : {1.0000000001, 1.3116 * 1.3116, 2., 4., 9.}) {
        for (bool electric : {false, true})
            for (double z : {0., .5, 1., .5 * (eps + 1), eps}) {
                for (double h : {1.e-9, 1.e-3, .15, .48})
                    assert(trace_error(electric, eps, z, h, true) < 3.e-14);
                assert(std::abs(matched_phase_weight(electric, eps, z, 1.e-9) - 1.) < 2.e-14);
                assert(matched_phase_weight(electric, eps, 2 * eps, .1) ==
                       matched_phase_weight(electric, eps, eps, .1));
            }
    }
    struct Grid {
        std::vector<double> x, w;
    };
    for (double mix : {.01, .08, 1.}) {
        const auto g = contact_grid<Grid>({1., 3., 1.15, 2., 2.}, 43, 1., 2., mix);
        assert(g.x.size() == 43 && g.w.size() == 43);
        double r = 1.;
        bool edge = false, cap = false;
        for (int j = 0; j < 43; ++j) {
            assert(g.w[j] > 0.);
            assert(std::abs(g.x[j] - .5 * g.w[j] - r) < 1.e-14);
            r += g.w[j];
            if (std::abs(r - 1.15) < 1.e-14)
                edge = true;
            if (std::abs(r - 2.) < 1.e-14)
                cap = true;
        }
        assert(edge && cap && std::abs(r - 3.) < 1.e-14);
    }
    const double eps = 1.3116 * 1.3116;
    for (bool electric : {false, true}) {
        for (double z : {0., .3, .82, 1., 1.4}) {
            const double a = trace_error(electric, eps, z, .2);
            const double b = trace_error(electric, eps, z, .1);
            assert(a > 0. && b < a / 50.);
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
