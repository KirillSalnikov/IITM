#pragma once
#include <map>

// For fixed azimuthal indices, every pair of degrees has the same Fourier
// weight. Degree pairs can therefore share a matrix product over polar nodes.
struct AzimuthGroup {
    std::vector<int> modes, electric;
};

inline void pack_angular_modes(RealArray &packed, const std::vector<int> &ids, const Basis &basis,
                               const Angular &angular, bool radial, const double *wu, const double *wv,
                               int start, int count) {
    for (int j = 0; j < int(ids.size()); ++j) {
        const int id = ids[j];
        const size_t offset = size_t(basis.original[id]) * angular.half + start;
        double *dst = &packed(0, j);
        if (radial) {
            const double *d = angular.d.data() + offset;
#pragma omp simd
            for (int k = 0; k < count; ++k)
                dst[k] = wu ? d[k] * wu[k] : d[k];
        } else {
            // Swapping the two components for electric modes gives exactly
            // the pi*tau + tau*pi cross-polarization term in material_rows().
            const bool electric = basis.ms[id].pol;
            const double *u = (electric ? angular.tau : angular.pi).data() + offset;
            const double *v = (electric ? angular.pi : angular.tau).data() + offset;
#pragma omp simd
            for (int k = 0; k < count; ++k) {
                dst[k] = wu ? u[k] * wu[k] : u[k];
                dst[k + count] = wv ? v[k] * wv[k] : v[k];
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
    std::vector<double> sum(nt), difference(nt);
    for (auto col = groups.begin(); col != groups.end(); ++col) {
        // Within one column group the right operand is independent of m.
        // Only the m == m' product also integrates over complete circles.
        RealArray right[2];
        for (auto row = groups.begin(); row != std::next(col); ++row) {
            const int m = row->first, mp = col->first;
            const int start = m == mp ? 0 : support.first;
            const int count = (m == mp ? nt : support.second) - start;
            if (!count)
                continue;
            const double *wu = fourier_table.data() + size_t(std::abs(m - mp) / 6) * nt + start;
            const double *wv = wu;
            if (basis.eigen && m && mp) {
                // d(-m') and tau(-m') acquire (-1)^m', pi acquires its negative.
                // With column_phase and the electric swap the reflected u and
                // radial component have sign -eigen*(-1)^m'; v has the opposite.
                // Fold both harmonics into one product, even for mixed polarizations.
                const double phase = mp % 2 ? basis.eigen : -basis.eigen;
                const double *reflected = fourier_table.data() + size_t((m + mp) / 6) * nt + start;
#pragma omp simd
                for (int k = 0; k < count; ++k) {
                    const double w = phase * reflected[k];
                    sum[k] = wu[k] + w;
                    difference[k] = wu[k] - w;
                }
                wu = sum.data();
                wv = difference.data();
            }
            for (bool radial : {false, true}) {
                const auto &rows = radial ? row->second.electric : row->second.modes;
                const auto &cols = radial ? col->second.electric : col->second.modes;
                if (rows.empty() || cols.empty())
                    continue;
                const int depth = radial ? count : 2 * count;
                RealArray block(rows.size(), cols.size()), left(depth, rows.size());
                pack_angular_modes(left, rows, basis, angular, radial, wu, wv, start, count);
                if (right[radial].rows != depth) {
                    right[radial] = RealArray(depth, cols.size());
                    pack_angular_modes(right[radial], cols, basis, angular, radial, nullptr, nullptr, start, count);
                }
                transpose_product(left, right[radial], block);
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
