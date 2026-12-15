#pragma once
#include <algorithm>
#include <cmath>
#include <stdexcept>

// Dimensionless midpoint width h and transverse wavenumber squared z.
// Cancel the fourth-order error in half the trace of the local homogeneous
// cell transfer. The two sides of the material Gramian share this weight.
// Above the internal turning point freeze z, as there is no propagating
// phase to match. See experiments/radial_order/README.md for the derivation.
inline double radial_phase_weight(bool electric, double eps, double z, double h) {
    z = std::min(eps, z);
    const double chi = eps - 1.;
    const double coeff = electric ? (z * (4. * (1. - z) + 3. * chi) - eps) / (eps + chi * z) : -1.;
    const double weight = 1. + h * h * chi * coeff / 12.;
    if (!(weight > 0. && std::isfinite(weight)))
        throw std::invalid_argument("invalid dispersion weight, increase Nr");
    return weight;
}
