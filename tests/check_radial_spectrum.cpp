#include "../src/radial_series.hpp"
#include "../src/radial_spectrum.hpp"
#include <cassert>
#include <limits>

int main() {
    // Three Gauss nodes integrate every retained moment through degree 4.
    for (auto panel : {std::pair{-1., 0.}, std::pair{-.83, -.19}}) {
        const double h = .5 * (panel.second - panel.first), m = panel.first + h;
        const double a = h * std::sqrt(.6);
        std::vector<double> x{m - a, m, m + a}, w{5 * h / 9, 8 * h / 9, 5 * h / 9};
        assert(polar_gram_bound(x, w, 2, panel.first, panel.second) < 1.000001);
        assert(polar_gram_bound(x, w, 3, panel.first, panel.second) > 1.000001);
        w[0] = -1.;
        assert(!std::isfinite(polar_gram_bound(x, w, 2, panel.first, panel.second)));
    }
    const double b0 = radial_spectral_bound(4, 2., .25, 2., 1., 1.);
    assert(std::abs(b0 - 10. / 256.) < 1.e-15);
    assert(!std::isfinite(radial_spectral_bound(4, 0., .25, 2., 1., 1.)));
    assert(!std::isfinite(polar_gram_bound({-.25}, {1.}, 4, -1., .1)));
    for (auto f : {radial_chebyshev, radial_anchored, radial_spectral}) {
        int seen = 0;
        for (double b : {0., .0001, .01, .04, .1, .2, .5, 1.}) {
            for (double tol : {1.e-8, .0005, .01}) {
                const auto p = f(b, tol);
                seen |= 1 << p.count;
                if (!p.count)
                    continue;
                assert(p.residual <= tol);
                if (f == radial_anchored)
                    assert(p.c0 == 1.);
                double peak = 0.;
                for (int j = 0; j <= 4096; ++j) {
                    const double t = b * j / 4096.;
                    const double rho = 1. - (1. + t) * (p.c0 + t * (p.c1 + t * p.c2));
                    peak = std::max(peak, std::abs(rho));
                }
                assert(peak <= p.residual + 3.e-15);
                assert(peak >= .99999 * p.residual - 3.e-15);
            }
        }
        assert(seen == 15);
        for (double b : {-1., std::numeric_limits<double>::quiet_NaN(), std::numeric_limits<double>::infinity()})
            assert(!f(b, .01).count);
        assert(!f(.001, 0.).count);
    }
}
