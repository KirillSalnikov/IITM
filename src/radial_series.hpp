#pragma once
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <stdexcept>

// Optional short Neumann expansion of the real shell response, not an
// expansion of the entire particle. A = Vr C Vt_ee C. In exact arithmetic
// (I+A) sum_{j=0}^{k-1} (-A)^j Vr - Vr = -(-A)^k Vr.
// Hence ||A||_1^k bounds the relative residual in the same induced norm.
// Neither a roundoff bound nor an estimate of the final Mueller error.
inline double radial_series_tolerance() {
    static const double value = [] {
        const char *s = std::getenv("IITM_RADIAL_SERIES");
        if (!s)
            return 0.;
        char *end = nullptr;
        const double x = std::strtod(s, &end);
        if (s == end || *end || !(x >= 0. && x <= .01))
            throw std::invalid_argument("IITM_RADIAL_SERIES expects a local tolerance in [0,0.01]");
        return x;
    }();
    return value;
}
inline int radial_terms(double bound, double tolerance) {
    if (!(tolerance > 0. && bound >= 0. && bound < 1.))
        return 0;
    double tail = bound;
    for (int k = 1; k <= 3; ++k, tail *= bound)
        if (tail <= tolerance)
            return k;
    return 0; // keep the ordinary LU for strongly coupled or unresolved layers
}
inline int radial_choice(int q, double bound) {
    const int count = radial_terms(bound, radial_series_tolerance());
    if (std::getenv("IITM_RADIAL_LOG"))
        std::fprintf(stderr, "radial series q=%d norm=%.9g terms=%d\n", q, bound, count);
    return count;
}

// Residual-minimizing polynomial on [0,b]. For t in this interval,
// 1-(1+t)p(t) = T_k(1-2t/b) / T_k(1+2/b). A zero count selects LU.
struct RadialPolynomial {
    int count = 0;
    double c0 = 1., c1 = 0., c2 = 0., residual = 0.;
};
inline RadialPolynomial radial_chebyshev(double b, double tol) {
    if (!(tol > 0. && tol <= .01 && std::isfinite(b) && b >= 0. && b < 2.))
        return {};
    if (b / (2 + b) <= tol)
        return {1, 2 / (2 + b), 0., 0., b / (2 + b)};
    const double d = 8 + 8 * b + b * b;
    if (b * b / d <= tol)
        return {2, 8 * (1 + b) / d, -8 / d, 0., b * b / d};
    const double e = 32 + 48 * b + 18 * b * b + b * b * b;
    if (b * b * b / e <= tol)
        return {3, (32 + 48 * b + 18 * b * b) / e, -(32 + 48 * b) / e, 32 / e, b * b * b / e};
    return {};
}
// Enforce p(0)=1 to avoid systematically changing weakly coupled modes.
// The quadratic residual equioscillates at mu*b/2 and b. The cubic
// residual interpolates zero at 0, b/2 and b.
inline RadialPolynomial radial_anchored(double b, double tol) {
    if (!(tol > 0. && tol <= .01 && std::isfinite(b) && b >= 0. && b < 2.))
        return {};
    if (b <= tol)
        return {1, 1., 0., 0., b};
    const double mu = 2. * (std::sqrt(2.) - 1.);
    const double d = 1. + mu * b;
    const double r2 = (1. - mu) * b * b / d;
    if (r2 <= tol)
        return {2, 1., -1. / d, 0., r2};
    const double e = (1. + .5 * b) * (1. + b);
    const double r3 = b * b * b / (12. * std::sqrt(3.) * e);
    if (r3 <= tol)
        return {3, 1., -(1. + 1.5 * b) / e, 1. / e, r3};
    return {};
}
// The same powers as Neumann, but now in the symmetric energy metric.
// No material matrix norm needs to be evaluated on the GPU.
inline RadialPolynomial radial_spectral(double b, double tol) {
    if (!(tol > 0. && tol <= .01))
        return {};
    switch (radial_terms(b, tol)) {
    case 1:
        return {1, 1., 0., 0., b};
    case 2:
        return {2, 1., -1., 0., b * b};
    case 3:
        return {3, 1., -1., 1., b * b * b};
    default:
        return {};
    }
}
inline RadialPolynomial radial_polynomial(int q, double bound) {
    static const char *method = std::getenv("IITM_RADIAL_METHOD");
    static const bool spectral = method && std::strcmp(method, "spectral") == 0;
    static const bool anchored = method && std::strcmp(method, "anchored") == 0;
    const auto evaluate = spectral ? radial_spectral : anchored ? radial_anchored : radial_chebyshev;
    const auto p = evaluate(bound, radial_series_tolerance());
    if (std::getenv("IITM_RADIAL_LOG"))
        std::fprintf(stderr, "radial %s q=%d norm=%.9g terms=%d residual=%.9g\n",
                     spectral   ? "spectral"
                     : anchored ? "anchored"
                                : "chebyshev",
                     q, bound, p.count, p.residual);
    return p;
}
