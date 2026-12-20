#pragma once
#include "chart_balance.hpp"
#include <map>
#include "chart_cuda.hpp"
#include "chart_policy.hpp"
#ifdef IITM_CPU_CHART
#include "chart_cpu.hpp"
#else
namespace chart_backend {
constexpr auto upload = cuda_chart_upload;
constexpr auto condition = cuda_chart_condition;
constexpr auto snapshot = cuda_chart_snapshot;
}
#endif
// Largest violation of energy conservation over the incident columns.
double lossless_defect(const Matrix &t) {
    const int n = t.n;
    double defect = 0.;
#pragma omp parallel for reduction(max : defect) schedule(static)
    for (int j = 0; j < n; ++j) {
        double power = 0.;
        for (int i = 0; i < n; ++i)
            power += std::norm(t(i, j));
        defect = std::isfinite(power) ? std::max(defect, std::abs(power + t(j, j).real()) / (1. + power))
                                      : std::numeric_limits<double>::infinity();
    }
    return defect;
}
// Host side of the device chart: row ordering, row scales, and the
// conversions between the chart and the T-matrix of one basis.
#include "chart_id.hpp"
struct DeviceChart {
    BandPlan plan;
    int part = 0, q = 0, marched = 0;
    bool active = false;
    std::vector<int> order;    // device row -> mode of the basis, electric modes first
    std::vector<double> scale; // power-of-two row scale of every mode
    std::vector<char> adopt;   // modes added by promote: take the first balanced scale without a shift
    std::vector<Wave> waves;   // radial functions of the last layer
    double spread = 0.;        // largest Cholesky pivot ratio seen

    double radius = 0.;
    // Row scale s of a mode: the chart stores A_p/s and B_p s for the physical
    // regular and irregular coefficients. With s = |h| (the CPU choice) an
    // evanescent row has y/s ~ 1, so the material term (dr r^2 (eps-1) ~ 10^3 at
    // ka = 200) moves its regular coefficient by thousands per layer while j s A
    // hardly enters the field: FP32 loses the chart within a few layers.
    // s = sqrt(|y|/|j|) gives j s = y/s and keeps every row's change of order dr.
    // Propagating modes keep s = 1; both choices meet at the turning point.
    double balance(const Mode &v, const Wave &w) const {
        static const bool hankel = std::getenv("IITM_CHART_SCALE") &&
                                   std::string(std::getenv("IITM_CHART_SCALE")) == "hankel";
        if (hankel)
            return std::ldexp(1., std::ilogb(std::max({1., std::abs(w.h[0]), std::abs(w.h[1])})));
        const double regular = std::max(std::abs(w.j[0]), std::abs(w.j[1]));
        const double irregular = std::max(std::abs(w.h[0].imag()), std::abs(w.h[1].imag()));
        if (!(v.l + .5 > radius && irregular > regular && regular > 0.))
            return 1.;
        return chart_binary_scale(regular, irregular);
    }
    std::vector<ChartMode> modes(const Basis &b, bool rescale, const Geometry *geometry = nullptr, double dr = 0.) {
        const int n = order.size();
        std::vector<ChartMode> out(n);
        for (int d = 0; d < n; ++d) {
            const int i = order[d];
            const auto v = b.ms[i];
            const auto &w = waves[i];
            auto &o = out[d];
            o.shift = 0;
            if (rescale) {
                const double fresh = balance(v, w);
                // An added mode's column is its own regular wave; any column scale is allowed, so it
                // takes the balanced row scale directly. Shifting its unit entry by the scale ratio
                // (up to 2^-229 for order 340 at r = 157, ka = 200) would underflow FP32 to zero.
                const bool added = i < int(adopt.size()) && adopt[i];
                o.shift = added ? 0 : std::ilogb(scale[i]) - std::ilogb(fresh);
                scale[i] = fresh;
            }
            const double s = scale[i];
            o.m = v.m;
            o.pol = v.pol;
            o.index = b.original[i] / b.polarizations;
            o.jt = float(w.j[0] * s);
            o.yt = float(w.h[0].imag() / s);
            o.jr = v.pol ? float(w.j[1] * s) : 0.f;
            o.yr = v.pol ? float(w.h[1].imag() / s) : 0.f;
            o.c = v.pol ? float(.5 * (w.j[0] * w.h[1].imag() - w.h[0].imag() * w.j[1])) : 0.f;
            o.norm = geometry ? geometry->mode_norm(v, radius, dr) : 1.;
            o.momentum = std::sqrt(double(v.l) * (v.l + 1));
            o.weight = float((1. / s) / s);
            if (!(std::isfinite(o.jt) && std::isfinite(o.yt) && std::isfinite(o.jr) &&
                  std::isfinite(o.yr) && std::isfinite(o.c)))
                throw std::runtime_error("invalid balanced radial wave at degree " + std::to_string(v.l)
                                         + ", radius " + std::to_string(radius));
        }
        if (rescale)
            adopt.clear();
        return out;
    }
    void set_order(const Basis &b) {
        const int n = b.ms.size();
        order.clear();
        for (int pol : {1, 0})
            for (int i = 0; i < n; ++i)
                if (b.ms[i].pol == pol)
                    order.push_back(i);
        q = 0;
        for (const auto &v : b.ms)
            q += v.pol;
        const char *id = std::getenv("IITM_CHART_ID");
        if (id && std::strtod(id, nullptr) > 0.) {
            auto by_m = [&](int i, int j) { return b.ms[i].m < b.ms[j].m; };
            std::stable_sort(order.begin(), order.begin() + q, by_m);
            std::stable_sort(order.begin() + q, order.end(), by_m);
            plan.band = -1;
        }
    }
    // Pairs of equal azimuthal index, for the complete-circle part of the material.
    std::vector<int> same_m_pairs(const Basis &b) const {
        const int n = order.size();
        std::map<int, std::vector<int>> by_m;
        for (int d = 0; d < n; ++d)
            by_m[b.ms[order[d]].m].push_back(d);
        std::vector<int> pairs;
        for (const auto &group : by_m)
            for (size_t x = 0; x < group.second.size(); ++x)
                for (size_t y = x; y < group.second.size(); ++y) {
                    pairs.push_back(group.second[x]);
                    pairs.push_back(group.second[y]);
                }
        return pairs;
    }
    void upload(const StandingBlock &chart, const Basis &b) {
        const int n = b.ms.size();
        set_order(b);
        scale = chart.scale;
        adopt.clear();
        std::vector<float> regular(size_t(n) * n), irregular(size_t(n) * n);
#pragma omp parallel for schedule(static)
        for (int j = 0; j < n; ++j)
            for (int d = 0; d < n; ++d) {
                regular[size_t(j) * n + d] = float(chart.regular(order[d], j));
                irregular[size_t(j) * n + d] = float(chart.irregular(order[d], j));
            }
        chart_backend::upload(part, n, q, regular, irregular, same_m_pairs(b));
        active = true;
        marched = 0;
    }
    void start_empty(const Basis &b) {
        set_order(b);
        const int n = int(order.size());
        if (!n) return;
        scale.assign(n, 1.);
        adopt.assign(n, 1);
        std::vector<float> regular(size_t(n)*n), irregular(size_t(n)*n);
        for (int d = 0; d < n; ++d)
            regular[size_t(order[d])*n + d] = 1.f;
        chart_backend::upload(part, n, q, regular, irregular, same_m_pairs(b));
        active = true;
        since = marched = interval = 0;
    }
    // Real parts of the complex solutions span the same space for a lossless T.
    // The first device layer orthonormalizes the chart.
    void start(Matrix &t, const Basis &b, double r, bool cold_resume) {
        // A failed restore of the other mirror part invalidates both clocks.
        since = interval = 0;
        waves = modal_waves(b.ms, r);
        StandingBlock chart;
        chart.initialize(t, b, waves, false, .375);
        std::vector<Z>().swap(t.a);
        if (cold_resume) {
            radius = r;
            const int n = t.n;
            std::vector<double> ratio(n);
            for (int i = 0; i < n; ++i) {
                const double fresh = balance(b.ms[i], waves[i]);
                ratio[i] = chart.scale[i] / fresh;
                chart.scale[i] = fresh;
            }
            // Balance both indices before the FP64 Gram. The column scale
            // cancels out of the final T-matrix.
#pragma omp parallel for schedule(static)
            for (int j = 0; j < n; ++j) {
                double largest = 0.;
                for (int i = 0; i < n; ++i) {
                    chart.regular(i, j) *= ratio[i];
                    chart.irregular(i, j) /= ratio[i];
                    largest = std::max({largest, std::abs(chart.regular(i, j)), std::abs(chart.irregular(i, j))});
                }
                if (largest > 0. && std::isfinite(largest)) {
                    const double f = std::ldexp(1., -std::ilogb(largest));
                    for (int i = 0; i < n; ++i) {
                        chart.regular(i, j) *= f;
                        chart.irregular(i, j) *= f;
                    }
                }
            }
            chart_backend::condition(n, chart.regular.data, chart.irregular.data);
            std::clog << "chart conditioned in FP64 for part " << part << '\n';
        }
        upload(chart, b);
    }
    // Layers since the last orthonormalization, and the current interval. The
    // interval adapts to the measured conditioning: thick layers or strongly
    // evanescent modes can make the FP32 Gram matrix indefinite within a few layers.
    int since = 0, interval = 0;
    void layer(const Basis &b, const Geometry &g, const std::vector<double> &f, const Angular &angular, double r,
               double dr, bool new_weights, int ortho_every, bool adaptive, bool check_no_pivot, bool growth,
               const std::vector<double> &weights) {
        waves = modal_waves(b.ms, r);
        radius = r;
        const int half = angular.half;
        const auto support = harmonic_support(f, half);
        const int limit = growth     ? chart_growth_limit(ortho_every, b.ms.back().l, r, dr, g.index)
                          : adaptive ? chart_interval_limit(ortho_every, b.ms.back().l, r, dr, g.index)
                                     : ortho_every;
        if (!interval)
            interval = adaptive ? std::min(4, limit) : limit;
        const bool orthonormalize = marched == 0 || since >= std::min(interval, limit);
        ChartLayer layer{b.eigen,
                         half,
                         support.first,
                         support.second,
                         dr * r * r * (g.index * g.index - 1.) * 6. / M_PI,
                         1. / (g.index * g.index),
                         new_weights,
                         orthonormalize,
                         g.spectral_bound,
                         (g.bore || r > g.side) ? g.concentration : 0.,
                         plan.get(b, order, g, r),
                         check_no_pivot};
#ifdef IITM_CPU_CHART
        const double ratio = chart_backend::layer(part, modes(b, true, &g, dr), layer, f,
                                                  b, order, angular, g, r, dr);
#else
        const bool inner = layer.interpolation && layer.interpolation->band >= 10;
        // The inner band may be enabled for only one mirror parity.
        if (g.inner_id && !g.bore && r <= g.side)
            layer.new_weights = true;
        std::vector<double> air;
        if (inner) {
            air.resize(f.size());
            for (size_t i = 0; i < f.size(); ++i)
                air[i] = -f[i];
            for (int i = 0; i < half; ++i)
                air[i] += weights[i] * (M_PI / 3.);
        }
        const double ratio = cuda_chart_layer(part, modes(b, true, &g, dr), layer, inner ? air : f);
#endif
        if (orthonormalize) {
            // The Cholesky pivot spread is a conditioning indicator, not a condition number.
            if (growth) {
                interval = next_growth_interval(since, limit, ratio);
                if (!interval)
                    throw std::runtime_error("unstable chart Gram pivots");
            } else if (adaptive) {
                if (b.polarizations == 2 && (!std::isfinite(ratio) || ratio < 1. || ratio > 32.))
                    throw std::runtime_error("unstable bullet chart Gram pivots");
                // After a packet restart the previous interval is unknown.
                // The first mandatory factorization reconditions the basis.
                // Start at most four layers apart, subject to the radial bound.
                const bool fresh = b.polarizations == 2 && interval == 1 && marched <= 1;
                interval = next_chart_interval(fresh && ratio <= 3.5 ? 2 : interval, limit, ratio);
            } else if (ratio > 64. && interval > 1)
                interval /= 2;
            else if (ratio < 8. && interval < ortho_every)
                interval = std::min(ortho_every, interval * 2);
            if (std::getenv("IITM_CHART_LOG"))
                std::clog << "chart part " << part << " layer " << marched << " pivot_ratio " << ratio
                          << " next interval " << interval << '\n';
            since = 1;
        } else
            ++since;
        spread = std::max(spread, ratio);
        ++marched;
    }
    // A layer-only snapshot includes the adaptive orthogonalization state.
    // Portable T checkpoints keep the original IITMCH1 layout.
    void write_state(std::ostream &out, bool intermediate) {
        std::vector<float> regular, irregular;
        chart_backend::snapshot(part, regular, irregular);
        out << order.size() << '\n';
        if (intermediate)
            out << marched << ' ' << since << ' ' << interval << '\n';
        out.write(reinterpret_cast<const char *>(scale.data()), scale.size() * sizeof(double));
        out.write(reinterpret_cast<const char *>(regular.data()), regular.size() * sizeof(float));
        out.write(reinterpret_cast<const char *>(irregular.data()), irregular.size() * sizeof(float));
    }
    void save(const fs::path &path, const std::string &key) {
        fs::path temp = path;
        temp += ".tmp";
        std::ofstream out(temp, std::ios::binary);
        out << key << '\n';
        write_state(out, false);
        out.close();
        if (!out)
            throw std::runtime_error("chart checkpoint write failed");
        fs::rename(temp, path);
    }
    bool read_state(std::istream &in, const Basis &b, bool intermediate) {
        const size_t n = b.ms.size();
        std::string line;
        if (!std::getline(in, line) || line != std::to_string(n))
            return false;
        int steps = 1, elapsed = 1, cadence = 1;
        if (intermediate) {
            if (!std::getline(in, line))
                return false;
            std::istringstream meta(line);
            if (!(meta >> steps >> elapsed >> cadence) || steps < 1 || elapsed < 1 ||
                cadence < 1 || elapsed > cadence)
                return false;
        }
        const auto start = in.tellg();
        in.seekg(0, std::ios::end);
        if (!in || in.tellg() - start < std::streamoff(n * sizeof(double) + 2 * n * n * sizeof(float)))
            return false;
        in.seekg(start);
        std::vector<double> saved_scale(n);
        std::vector<float> regular(n * n), irregular(n * n);
        in.read(reinterpret_cast<char *>(saved_scale.data()), n * sizeof(double));
        in.read(reinterpret_cast<char *>(regular.data()), regular.size() * sizeof(float));
        in.read(reinterpret_cast<char *>(irregular.data()), irregular.size() * sizeof(float));
        if (!in || !std::all_of(saved_scale.begin(), saved_scale.end(),
                                 [](double x) { return x > 0. && std::isfinite(x); }))
            return false;
        set_order(b);
        scale = std::move(saved_scale);
        adopt.clear();
        chart_backend::upload(part, int(n), q, regular, irregular, same_m_pairs(b));
        active = true;
        marched = steps;
        since = elapsed;
        interval = cadence;
        return true;
    }
    bool restore(const fs::path &path, const std::string &key, const Basis &b) {
        std::ifstream in(path, std::ios::binary);
        std::string header;
        return std::getline(in, header) && header == key && read_state(in, b, false) && in.peek() == EOF;
    }
    // A chart of a lower order continues at the next stage. Like the T promotion
    // of the driver, the old solutions have no component on the added modes and
    // each added mode starts as its own regular wave, so the step is exact.
    bool promote(const fs::path &path, const std::vector<std::string> &now, int layer, long long stamp,
                 const Basis &b) {
        std::ifstream in(path, std::ios::binary);
        std::string header, count;
        if (!std::getline(in, header) || !std::getline(in, count))
            return false;
        std::istringstream fields(header);
        std::vector<std::string> saved;
        for (std::string token; fields >> token;)
            saved.push_back(token);
        // IITMCH1 part tag ka index aspect L nr nt sector parity n layer stamp
        if (saved.size() != 14 || now.size() != 10 || saved[0] != "IITMCH1" || saved[1] != std::to_string(part) ||
            saved[12] != std::to_string(layer) || saved[13] != std::to_string(stamp))
            return false;
        for (int k : {0, 1, 2, 3, 5, 6, 7, 8})
            if (saved[2 + k] != now[k])
                return false;
        // The key counts the whole sector; a mirror part holds only its own modes.
        const int old_order = std::stoi(saved[6]), n_old = std::stoi(count);
        const int n = b.ms.size();
        if (old_order >= std::stoi(now[4]) || n_old >= n ||
            fs::file_size(path) != size_t(in.tellg()) + size_t(n_old) * sizeof(double) +
                                         2 * size_t(n_old) * n_old * sizeof(float))
            return false;
        return promote_rows(in, old_order, n_old, b);
    }
    bool promote_rows(std::istream &in, int old_order, int n_old, const Basis &b) {
        const int n = int(b.ms.size());
        if (n_old < 1 || n_old >= n)
            return false;
        // Degree-first ordering: the old basis is the prefix of modes with l <= old order.
        for (int i = 0; i < n; ++i)
            if ((b.ms[i].l <= old_order) != (i < n_old))
                return false;
        std::vector<double> old_scale(n_old);
        std::vector<float> old_regular(size_t(n_old) * n_old), old_irregular(size_t(n_old) * n_old);
        in.read(reinterpret_cast<char *>(old_scale.data()), n_old * sizeof(double));
        in.read(reinterpret_cast<char *>(old_regular.data()), old_regular.size() * sizeof(float));
        in.read(reinterpret_cast<char *>(old_irregular.data()), old_irregular.size() * sizeof(float));
        if (!in)
            return false;
        std::vector<int> old_row(n_old); // basis index -> row of the old device order
        // A compressed chart orders the rows by polarization and then m.
        // Removing the new degrees from that stable order recovers exactly
        // the old row permutation, including each vertical mirror part.
        set_order(b);
        int row = 0;
        for (int i : order)
            if (i < n_old) old_row[i] = row++;
        scale.assign(n, 1.);
        std::copy(old_scale.begin(), old_scale.end(), scale.begin());
        std::vector<float> regular(size_t(n) * n, 0.f), irregular(size_t(n) * n, 0.f);
        std::vector<int> new_row(n);
        for (int d = 0; d < n; ++d)
            new_row[order[d]] = d;
#pragma omp parallel for schedule(static)
        for (int j = 0; j < n_old; ++j)
            for (int i = 0; i < n_old; ++i) {
                regular[size_t(j) * n + new_row[i]] = old_regular[size_t(j) * n_old + old_row[i]];
                irregular[size_t(j) * n + new_row[i]] = old_irregular[size_t(j) * n_old + old_row[i]];
            }
        std::vector<float>().swap(old_regular);
        std::vector<float>().swap(old_irregular);
        adopt.assign(n, 0);
        for (int k = n_old; k < n; ++k) {
            regular[size_t(k) * n + new_row[k]] = 1.f;
            adopt[k] = 1;
        }
        chart_backend::upload(part, n, q, regular, irregular, same_m_pairs(b));
        active = true;
        marched = 0; // orthonormalize once with the added columns
        since = 0;
        interval = 1;
        return true;
    }
    void finish(Matrix &t, const Basis &b, bool fp64, int output_degree = 0) {
        const int n = order.size();
        std::vector<float> y;
        // The inverse is over the complete internal space. Project only
        // after solving, in the original degree-first row/column order.
        const int keep = !output_degree ? n : int(std::count_if(b.ms.begin(), b.ms.end(),
            [output_degree](const Mode &v) { return v.l <= output_degree; }));
        t.n = keep;
        t.a.assign(size_t(keep) * keep, Z());
#ifdef IITM_CPU_CHART
        chart_backend::finish(part, t, b, order, scale);
#else
        const Z I(0, 1);
        auto unpack = [&](int first, int count, auto read) {
#pragma omp parallel for schedule(static)
            for (int e = 0; e < n; ++e)
                for (int d = first; d < first + count; ++d) {
                    const int i = order[d], j = order[e];
                    if (i >= keep || j >= keep) continue;
                    const Z v = read(size_t(d - first) * n + e);
                    const Z pi = b.ms[i].pol ? I : Z(1), pj = b.ms[j].pol ? I : Z(1);
                    t(i, j) = (pi * v * std::conj(pj) / scale[i]) / scale[j];
                }
        };
        ChartSink sink;
        if (fp64)
            sink = [&](int first, int count, const Z *tile) {
                unpack(first, count, [&](size_t i) { return tile[i]; });
            };
        ChartSink32 sink32;
        if (!fp64 && output_degree)
            sink32 = [&](int first, int count, const float *tile) {
                unpack(first, count, [&](size_t i) { return Z(tile[2*i],tile[2*i+1]); });
            };
        spread = std::max(spread, cuda_chart_matrix(part, modes(b, false), y, sink, sink32));
        if (!fp64 && !sink32)
            unpack(0, n, [&](size_t i) { return Z(y[2 * i], y[2 * i + 1]); });
#endif
    }
};
