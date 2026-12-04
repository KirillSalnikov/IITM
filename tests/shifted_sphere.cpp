// Validation of interface_action on an eccentrically embedded sphere. A shift along z
// preserves m. A circular plane wave incident along z only needs the m=1 block.
#include "../src/interface_layer.hpp"
#include <iostream>

int main(int argc, char **argv) {
    if (argc != 5)
        return 1;
    const double radius = std::stod(argv[1]), displacement = 0.3 * radius;
    const int L = std::stoi(argv[2]), layers = std::stoi(argv[3]), nodes = L + 6;
    const Z index = material_index(argv[4]), epsilon = index * index;
    std::vector<Mode> modes, angular_modes;
    int k = 0;
    for (int l = 1; l <= L; ++l) {
        angular_modes.push_back({l, 1, 0, 0});
        for (int p = 0; p < 2; ++p) {
            modes.push_back({l, 1, p, k});
            k += p + 1;
        }
    }
    Matrix T(modes.size());
    for (int i = 0; i < T.n; ++i)
        T(i, i) = mie(modes[i].l, modes[i].pol, radius - displacement, index);
    auto grid = gauss(layers, radius - displacement, radius + displacement);
    for (int layer = 0; layer < layers; ++layer) {
        const double r = grid.x[layer];
        const double cut = (r * r + displacement * displacement - radius * radius) / (2 * r * displacement);
        Matrix material(k), contact(k);
        for (bool inside : {false, true}) {
            auto g = inside ? gauss(nodes, cut, 1.) : gauss(nodes, -1., cut);
            auto table = angular(angular_modes, g, false);
            std::vector<Z> radial(k), polar(k), azimuth(k), normal(k);
            for (int t = 0; t < nodes; ++t) {
                double mu = g.x[t],
                       distance = std::sqrt(r * r + displacement * displacement - 2 * r * displacement * mu);
                double nr = (r - displacement * mu) / distance,
                       nt = displacement * std::sqrt(1 - mu * mu) / distance;
                for (auto v : modes) {
                    int i = (v.l - 1) * nodes + t, o = v.offset;
                    double norm = std::sqrt((2. * v.l + 1) / (2. * v.l * (v.l + 1)));
                    double p = norm * table.pi[i], tau = norm * table.tau[i];
                    polar[o] = v.pol ? Z(tau) : Z(0, p);
                    azimuth[o] = v.pol ? Z(0, p) : Z(-tau);
                    if (v.pol)
                        radial[o + 1] = std::sqrt(v.l + .5) * table.d[i];
                }
                for (int i = 0; i < k; ++i)
                    normal[i] = nr * radial[i] + nt * polar[i];
                for (int j = 0; j < k; ++j)
                    for (int i = 0; i < k; ++i) {
                        Z b = std::conj(normal[i]) * normal[j] * g.w[t];
                        contact(i, j) += b;
                        if (inside) {
                            Z mass = (std::conj(radial[i]) * radial[j] + std::conj(polar[i]) * polar[j] +
                                      std::conj(azimuth[i]) * azimuth[j]) *
                                     g.w[t];
                            material(i, j) += (epsilon - 1.) * (mass - (1. - 1. / epsilon) * b);
                        }
                    }
            }
        }
        for (auto v : modes)
            if (v.pol)
                contact(v.offset + 1, v.offset + 1) -= 1.;
        interface_action(T, modes, modal_waves(modes, r), material, contact, grid.w[layer] * r * r, false);
    }
    std::cout.write(reinterpret_cast<const char *>(T.a.data()), T.a.size() * sizeof(Z));
    return !std::cout;
}
