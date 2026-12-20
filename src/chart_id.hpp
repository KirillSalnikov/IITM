#pragma once

// Interpolate on a polar band enclosing either the material (outer case)
// or the air patch (inner case) throughout the current radial interval.
// This is called once per radial band, never once per incident column.
struct BandBasis {
    ChartGroup block{};
    std::vector<int> piv;
    std::vector<float> h;
    void fit(const Basis &b, const std::vector<int> &order, const Grid &grid, double tol) {
        const int n = block.count, first = block.row, nodes = grid.x.size();
        const auto &v = b.ms[order[first]];
        const int k = std::abs(v.m), last = b.ms[order[first + n - 1]].l;
        const int cols = (v.pol ? 3 : 2) * nodes;
        std::vector<double> samples(size_t(n) * cols), gram(n * n);
        // The indices in this group have consecutive degrees of the same parity.
        // A common sign for a fixed m cancels out of all the dot products.
        for (int t = 0; t < nodes; ++t) {
            const double x = grid.x[t], sin = std::sqrt((1. - x) * (1. + x));
            double d = 1., prev = 0.;
            for (int j = 1; j <= k; ++j)
                d *= sin * std::sqrt((2. * j - 1.) / (2. * j));
            for (int l = k, i = 0; l <= last; ++l) {
                const double a = std::sqrt(double(l * l - k * k)) * prev;
                if (l == b.ms[order[first + i]].l) {
                    const double norm = std::sqrt(grid.w[t] * (2. * l + 1) / (l * (l + 1.)));
                    auto *u = samples.data() + size_t(i++) * cols;
                    u[t] = norm * k * d / sin;
                    u[t + nodes] = norm * (l * x * d - a) / sin;
                    if (v.pol)
                        u[t + 2 * nodes] = norm * std::sqrt(double(l) * (l + 1)) * d;
                }
                prev = d;
                d = ((2 * l + 1) * x * d - a) / std::sqrt(double((l + 1) * (l + 1) - k * k));
            }
        }
        // Pivoted Cholesky from selected Gram columns. Keep one CPU thread
        // per independent block without entering threaded BLAS inside OpenMP.
        std::vector<double> diag(n);
        auto dot = [&](int i, int j) {
            double sum = 0.;
            const double *x = samples.data() + i * cols, *y = samples.data() + j * cols;
#pragma omp simd reduction(+ : sum)
            for (int t = 0; t < cols; ++t)
                sum += x[t] * y[t];
            return sum;
        };
        for (int i = 0; i < n; ++i)
            diag[i] = dot(i, i);
        int rank = 0;
        for (; rank < n; ++rank) {
            int p = int(std::max_element(diag.begin(), diag.end()) - diag.begin());
            if (!std::isfinite(diag[p])) {
                block.rank = -1;
                return;
            }
            if (diag[p] <= tol)
                break;
            piv.push_back(p);
            double root = std::sqrt(diag[p]);
            diag[p] = -1.;
            gram[p * n + rank] = root;
            for (int i = 0; i < n; ++i)
                if (diag[i] > 0.) {
                    double value = dot(i, p);
                    for (int j = 0; j < rank; ++j)
                        value -= gram[p * n + j] * gram[i * n + j];
                    value /= root;
                    gram[i * n + rank] = value;
                    diag[i] -= value * value;
                }
        }
        block.rank = rank;
        h.assign(n * rank, 0.f);
        // H = P^T [I; L21 L11^-1]. The triangular solve stays in FP64.
        for (int i = 0; i < n; ++i) {
            if (diag[i] == -1.)
                continue;
            for (int j = rank - 1; j >= 0; --j) {
                double value = gram[i * n + j];
                for (int t = j + 1; t < rank; ++t)
                    value -= gram[i * n + t] * gram[piv[t] * n + j];
                gram[i * n + j] = value / gram[piv[j] * n + j];
                h[i + n * j] = float(gram[i * n + j]);
            }
        }
        for (int j = 0; j < rank; ++j) {
            h[piv[j] + n * j] = 1.f;
            piv[j] += first;
        }
    }
};
struct BandPlan {
    int band = -1;
    ChartInterpolation data;
    const ChartInterpolation *get(const Basis &b, const std::vector<int> &order, const Geometry &g, double r) {
        const int n = order.size();
        if (!g.interpolation || n < 128)
            return nullptr;
        // A bore also removes polar caps. Enclose the material itself,
        // never the equatorial air correction for a solid sphere.
        const bool inner = !g.bore && r <= g.side;
        if (inner && (!g.inner_id || g.halfheight < g.side || g.spectral_bound < 0. || g.spectral_bound > .03 ||
                      std::pow(g.spectral_bound, 4) > radial_series_tolerance()))
            return nullptr;
        const double extent = std::hypot(g.side, g.halfheight) - g.side;
        if (!(extent > 0.))
            return nullptr;
        int next;
        double lo, hi;
        if (g.bore) {
            // Bands 0..3 grow from the first tangent to the inner wall.
            // Bands 4..9 span the rest, with a moving lower bound on |cos(theta)|.
            const double wall = g.apothem * g.bore;
            auto edge = [](double d, double radius) {
                return std::sqrt(std::max(0., 1. - (d / radius) * (d / radius)));
            };
            if (r <= g.side) {
                const double width = edge(wall, g.side) / 4.;
                next = std::min(3, int(edge(wall, r) / width));
                lo = 0.;
                hi = (next + 1) * width;
            } else {
                const int slot = std::min(5, int(6 * (r - g.side) / extent));
                next = 4 + slot;
                const double left = g.side + slot * extent / 6.;
                const double right = g.side + (slot + 1) * extent / 6.;
                lo = edge(g.side, left);
                hi = std::min(edge(wall, right), g.halfheight / left);
            }
        } else {
            next = inner ? 10 + std::clamp(int(4 * (r - g.apothem) / (g.side - g.apothem)), 0, 3)
                         : std::min(9, int(10 * (r - g.side) / extent));
            if (next < 1)
                return nullptr;
            const double anchor =
                inner ? g.apothem + (next - 9) * .25 * (g.side - g.apothem) : g.side + next * .1 * extent;
            lo = inner ? 0. : std::sqrt(std::max(0., 1. - std::pow(g.side / anchor, 2)));
            hi = inner ? std::sqrt(1. - std::pow(g.apothem / anchor, 2)) : std::min(1., g.halfheight / anchor);
        }
        if (next != band) {
            // Within one m block each Gram integrand on the band is a
            // polynomial of degree at most 2L in cos(theta).
            const Grid grid = gauss(b.ms.back().l + 1, lo, hi);
            std::vector<BandBasis> groups;
            for (int i = 0; i < n;) {
                const auto &v = b.ms[order[i]];
                int end = i + 1;
                while (end < n && b.ms[order[end]].m == v.m && b.ms[order[end]].pol == v.pol)
                    ++end;
                groups.emplace_back();
                groups.back().block.row = i;
                groups.back().block.count = end - i;
                i = end;
            }
#pragma omp parallel for schedule(dynamic, 1)
            for (int j = 0; j < int(groups.size()); ++j)
                groups[j].fit(b, order, grid, g.interpolation);
            data = {};
            data.band = band = next;
            for (auto &group : groups) {
                auto &a = group.block;
                if (a.rank < 0)
                    throw std::runtime_error("invalid interpolation Gram block");
                a.start = data.rows.size();
                a.offset = data.h.size();
                a.electric = b.ms[order[a.row]].pol;
                if (a.electric)
                    data.q += a.rank;
                data.blocks.push_back(a);
                data.rows.insert(data.rows.end(), group.piv.begin(), group.piv.end());
                data.h.insert(data.h.end(), group.h.begin(), group.h.end());
            }
            if (std::getenv("IITM_CHART_LOG"))
                std::fprintf(stderr, "angular basis band=%d n=%d kept=%zu electric=%d\n", band, n, data.rows.size(),
                             data.q);
        }
        if (inner && data.rows.size() + data.q > size_t(n))
            return nullptr;
        return data.q && data.rows.size() * 100 < size_t(n) * (inner ? 57 : 80) ? &data : nullptr;
    }
};
