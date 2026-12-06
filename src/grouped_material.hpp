#pragma once
#include <map>

// For fixed azimuthal indices, every pair of degrees has the same Fourier
// weight. Degree pairs can therefore share a matrix product over polar nodes.
struct AzimuthGroup {
    std::vector<int> modes, electric;
};

inline void pack_angular_modes(RealArray &packed, const std::vector<int> &ids, const Basis &basis,
                               const Angular &angular, bool radial, bool mirror, const double *weights,
                               int start, int count) {
    for (int j = 0; j < int(ids.size()); ++j) {
        const int id = ids[j];
        const int original = mirror ? basis.mirror[id] : basis.original[id];
        const size_t offset = size_t(original) * angular.half + start;
        double *dst = &packed(0, j);
        const double sign = mirror ? column_phase(basis, id) : 1.;
        if (radial) {
            const double *d = angular.d.data() + offset;
#pragma omp simd
            for (int k = 0; k < count; ++k)
                dst[k] = d[k] * (weights ? weights[k] : sign);
        } else {
            // Swapping the two components for electric modes gives exactly
            // the pi*tau + tau*pi cross-polarization term in material_rows().
            const bool electric = basis.ms[id].pol;
            const double *u = (electric ? angular.tau : angular.pi).data() + offset;
            const double *v = (electric ? angular.pi : angular.tau).data() + offset;
#pragma omp simd
            for (int k = 0; k < count; ++k) {
                const double factor = weights ? weights[k] : sign;
                dst[k] = u[k] * factor;
                dst[k + count] = v[k] * factor;
            }
        }
    }
}

inline void grouped_material(const Basis &basis, const Angular &angular,
                             const std::vector<double> &fourier_table, const std::vector<double> &norm,
                             const std::vector<int> &position, const Geometry &geometry,
                             double radius, double width, RealArray &vt, RealArray &vr) {
    const auto &modes = basis.ms;
    const int nt = angular.half;
    const auto support = harmonic_support(fourier_table, nt);
    std::map<int, AzimuthGroup> groups;
    for (int i = 0; i < int(modes.size()); ++i) {
        auto &group = groups[modes[i].m];
        group.modes.push_back(i);
        if (modes[i].pol)
            group.electric.push_back(i);
    }
    const double epsilon = geometry.index * geometry.index;
    const double scale = width * radius * radius * (epsilon - 1.) * 6. / M_PI;
    for (auto col = groups.begin(); col != groups.end(); ++col) {
        for (auto row = groups.begin(); row != std::next(col); ++row) {
            const int m = row->first, mp = col->first;
            const bool use_mirror = basis.eigen && m && mp;
            for (bool radial : {false, true}) {
                const auto &rows = radial ? row->second.electric : row->second.modes;
                const auto &cols = radial ? col->second.electric : col->second.modes;
                if (rows.empty() || cols.empty())
                    continue;
                RealArray block(rows.size(), cols.size());
                for (int term = 0; term <= int(use_mirror); ++term) {
                    const int harmonic = std::abs(m - (term ? -mp : mp)) / 6;
                    const int start = harmonic ? support.first : 0;
                    const int count = (harmonic ? support.second : nt) - start;
                    if (!count)
                        continue;
                    const int depth = radial ? count : 2 * count;
                    RealArray left(depth, rows.size()), right(depth, cols.size());
                    const double *weights = fourier_table.data() + size_t(harmonic) * nt + start;
                    pack_angular_modes(left, rows, basis, angular, radial, false, weights, start, count);
                    pack_angular_modes(right, cols, basis, angular, radial, term, nullptr, start, count);
                    transpose_product(left, right, block, 1., 1.);
                }
                for (int j = 0; j < int(cols.size()); ++j) {
                    const int end = row == col ? j + 1 : int(rows.size());
                    for (int i = 0; i < end; ++i) {
                        const int a = rows[i], b = cols[j];
                        double value = block(i, j) * scale * pair_norm(basis, a, b) * norm[a] * norm[b];
                        if (radial) {
                            value *= std::sqrt(double(modes[a].l * (modes[a].l + 1)) *
                                               double(modes[b].l * (modes[b].l + 1))) / epsilon;
                            vr(position[a], position[b]) = vr(position[b], position[a]) = value;
                        } else {
                            vt(a, b) = vt(b, a) = value;
                        }
                    }
                }
            }
        }
    }
}
