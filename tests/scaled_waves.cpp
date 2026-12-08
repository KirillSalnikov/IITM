#include "../src/special.hpp"
#include <iostream>
#include <limits>

int main() try {
    using LongZ = std::complex<long double>;
    for (double r : {4.2e-5, .01, 1., 20.})
        for (int l : {1, 12, 46, 53, 128, 256}) {
            long double a, b;
            const auto regular = scaled_wave(l, 0, r, a);
            const auto derivative = scaled_wave(l, 1, r, b);
            for (const auto &w : {regular, derivative}) {
                for (int h = 0; h < 2; ++h) {
                    if (!std::isfinite(w.j[h]) || !std::isfinite(w.h[h].real()) || !std::isfinite(w.h[h].imag()))
                        throw std::runtime_error("nonfinite scaled radial function");
                    for (int z = 0; z < 2; ++z)
                        if (!std::isfinite(w.g[h][z].real()) || !std::isfinite(w.g[h][z].imag()))
                            throw std::runtime_error("nonfinite Green product");
                }
            }
            // Independent analytic spherical-Bessel Wronskian, including cases
            // where the physical Hankel function cannot be stored in FP64.
            const LongZ wronskian = static_cast<long double>(regular.j[0])*LongZ(derivative.h[0])*(b/a)
                - static_cast<long double>(derivative.j[0])*LongZ(regular.h[0])*(a/b);
            if (std::abs(wronskian*(static_cast<long double>(r)*r)-LongZ(0, 1)) > 1e-10L)
                throw std::runtime_error("scaled radial Wronskian failed");
            if (l == 53 && r == 4.2e-5 && !(b > std::numeric_limits<double>::max()))
                throw std::runtime_error("regression did not reach the FP64 overflow case");
            if (r >= .01 && l <= 46) {
                for (int pol : {0, 1}) {
                    const auto old = wave(l, pol, r);
                    const auto current = pol ? derivative : regular;
                    for (int h = 0; h <= pol; ++h)
                        for (int z = 0; z <= pol; ++z)
                            if (std::abs(old.g[h][z]-current.g[h][z]) > 1e-10*(1.+std::abs(old.g[h][z])))
                                throw std::runtime_error("scaled Green product differs from unscaled reference");
                }
            }
        }
    std::cout << "Scaled radial functions through L=256 and analytic Wronskians passed.\n";
} catch (const std::exception &error) {
    std::cerr << error.what() << '\n';
    return 1;
}
