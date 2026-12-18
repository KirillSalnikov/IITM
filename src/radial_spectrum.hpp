#pragma once
#include <algorithm>
#include <cmath>
#include <limits>
#include <vector>

// The full-circle polar Gramian tests nonnegative even polynomials through
// degree 2L. Bound quadrature minus integration on the *retained* interval
// via the even Legendre moments. The integral over this interval is bounded
// by the full half-sphere integral. Removing azimuthal arcs is a PSD contraction.
inline double polar_gram_bound(const std::vector<double> &x, const std::vector<double> &w, int L, double lo,
                               double hi) {
    if (x.size() != w.size() || x.empty() || L < 1 || !(lo >= -1. && lo <= hi && hi <= 0.))
        return std::numeric_limits<double>::infinity();
    std::vector<double> prev(x.size(), 1.), cur(x);
    double mass = 0.;
    double pl = 1., ph = 1., cl = lo, ch = hi;
    for (size_t j = 0; j < x.size(); ++j) {
        if (!(std::abs(x[j]) <= 1. && w[j] >= 0. && std::isfinite(w[j])))
            return std::numeric_limits<double>::infinity();
        mass += w[j];
    }
    double bound = 1. + std::abs(mass - (hi - lo));
    for (int l = 2; l <= 2 * L; ++l) {
        const double a = (2. * l - 1.) / l, b = (l - 1.) / l;
        double moment = 0.;
#pragma omp simd reduction(+ : moment)
        for (size_t j = 0; j < x.size(); ++j) {
            prev[j] = a * x[j] * cur[j] - b * prev[j];
            moment += w[j] * prev[j];
        }
        const double nl = a * lo * cl - b * pl, nh = a * hi * ch - b * ph;
        if (!(l & 1)) {
            const double exact = ((hi * nh - ch) - (lo * nl - cl)) / (l + 1.);
            bound += (2 * l + 1) * std::abs(moment - exact);
        }
        pl = cl;
        ph = ch;
        cl = nl;
        ch = nh;
        prev.swap(cur);
    }
    // Small FP64 guard. The bound is for the mathematical quadrature,
    // not a certification of the rounded FP32 kernel.
    return std::isfinite(bound) ? std::max(1., bound) * (1. + 1.e-7) : std::numeric_limits<double>::infinity();
}

// In the lossless standing-wave basis let H = |Vr|, B = sign(Vr) C Vt_ee C.
// Both are PSD. On the range of H the response is governed by the symmetric
// S = sqrt(H) B sqrt(H). The Wronskian gives |C_l|=sqrt(l(l+1))/(2 r^3).
inline double radial_spectral_bound(int L, double r, double dr, double eps, double gram, double max_weight) {
    if (!(L >= 1 && r > 0. && eps > 1. && gram >= 1. && max_weight >= 1. && std::isfinite(r) && std::isfinite(dr) &&
          std::isfinite(eps) && std::isfinite(gram) && std::isfinite(max_weight)))
        return std::numeric_limits<double>::infinity();
    const double b = (eps - 1.) * dr * gram * max_weight / (2 * r);
    return b * b * (double(L) * (L + 1)) / eps;
}
