#include "dense_layer.hpp"
// Invariant imbedding of a homogeneous regular hexagonal prism, in units k=1.
// Derived from the shell recursion of TransitionMatrices.jl (see accompanying MIT notice).
#include "special.hpp"
#ifdef WITH_CUDA
#include "fast_cuda.hpp"
#endif
#include <chrono>
#include <fcntl.h>
#include <filesystem>
#include <fstream>
#include <iomanip>
#include <iostream>
#include <sstream>
#include <sys/file.h>
#include <unistd.h>
namespace fs = std::filesystem;
using Clock = std::chrono::steady_clock;
#include "hex_profile.hpp"
#include "radial_dispersion.hpp"
#include "radial_spectrum.hpp"
#include "radial_flow.hpp"
struct Geometry {
    double side, apothem, halfheight, index;
    double kappa = 0.;
    bool face_normal = false;
    int polar_nodes = 0;
    HexProfile profile;
    bool dispersion = false;
    double spectral_bound = -1.;
    double concentration = 0., interpolation = 0.;
    bool inner_id = false;
    double bore = 0.;  // aligned through-hole diameter / outer vertex diameter
    // Two aligned hexagonal pyramids cut from opposite end faces.
    // The full hexagon at each end tapers to a point at |z|=(1-mu)H/2.
    double cavity_mu = 0.;
    std::vector<std::array<double, 2>> fitted_weight;

    double tip() const { return (1. - cavity_mu) * halfheight; }
    double void_fraction(double z) const {
        return cavity_mu ? std::clamp((std::abs(z) - tip()) / (halfheight * cavity_mu), 0., 1.) : bore;
    }
    // Positive intersection of a sphere with rho=d*(z-tip)/depth.
    // d is the circumradius or apothem on the end face. Normalizing the
    // direction first also works for shallow pits and near the apex.
    double pit_z(double r, double d) const {
        if (r <= tip()) return r;
        if (r >= std::hypot(d, halfheight)) return halfheight;
        const double depth = halfheight * cavity_mu;
        const double s = std::hypot(d, depth);
        const double c = d / s, t = depth / s, a = c * tip();
        return std::min(r, c * a + t * std::sqrt(std::max(0., (r - a) * (r + a))));
    }

    double mode_norm(const Mode &v, double r, double h) const {
        const double ll = double(v.l) * (v.l + 1);
        const double norm = std::sqrt((2. * v.l + 1) / (2. * ll));
        if (!dispersion)
            return norm;
        if (!fitted_weight.empty())
            return norm * std::sqrt(fitted_weight[v.l][int(v.pol)]);
        return norm * std::sqrt(radial_phase_weight(v.pol, index * index, ll / (r * r), h));
    }
    double radius(double z) const {
        return profile.knots.empty() ? (std::abs(z)<=halfheight ? side : 0.) : profile.side(z);
    }
};
// A panel always starts from the same Gauss rule on [0,1] for its node count.
const Grid &unit_panel(int nodes) {
    struct Entry {
        int count = 0;
        Grid rule;
    };
    static thread_local std::array<Entry,64> rules;
    auto &entry = rules[nodes % rules.size()];
    if (entry.count != nodes) {
        entry.rule = gauss(nodes, 0, 1);
        entry.count = nodes;
    }
    return entry.rule;
}
// Composite quadrature. Put interfaces on panel boundaries and smooth the polar
// endpoints where the arc on a sphere first meets a vertex or face of the solid.
Grid panels(int count, std::vector<double> cuts, bool smooth, bool midpoint = false,
            const std::vector<double> &allocation = {}, int subdivision = 1) {
    std::sort(cuts.begin(), cuts.end());
    cuts.erase(std::unique(cuts.begin(), cuts.end()), cuts.end());
    int n = int(cuts.size()) - 1;
    if (n < 1 || count < 2 * n)
        throw std::runtime_error("too few quadrature nodes for panels");
    // Node counts can stay fixed while the physical panel boundaries move.
    const auto &weights = allocation.empty() ? cuts : allocation;
    if (weights.size() != cuts.size())
        throw std::runtime_error("unexpected topology of a frozen polar panel");
    int remaining = count - 2 * n, assigned = 0;
    Grid g;
    for (int j = 0; j < n; j++) {
        int cumulative = std::lround(remaining * (weights[j + 1] - weights.front()) / (weights.back() - weights.front()));
        int nodes = subdivision * (2 + cumulative - assigned);
        assigned = cumulative;
        double width = cuts[j + 1] - cuts[j];
        if (midpoint) {
            const double step = width / nodes;
            for (int t = 0; t < nodes; ++t) {
                g.x.push_back(cuts[j] + (t + .5) * step);
                g.w.push_back(step);
            }
            continue;
        }
        const auto &local = unit_panel(nodes);
        for (int t = 0; t < nodes; t++) {
            double u = local.x[t], jac = width;
            if (smooth) {
                jac *= .5 * M_PI * std::sin(M_PI * u);
                u = std::pow(std::sin(.5 * M_PI * u), 2);
            }
            double x = cuts[j] + width * u;
            g.x.push_back(x);
            g.w.push_back(jac * local.w[t]);
        }
    }
    return g;
}
// Allocate polar panels by angular width. At high degree the waves oscillate in
// theta, including near the poles where a small interval in cos(theta) can cover
// many angular wavelengths. The integration measure remains d(cos(theta)).
Grid normal_polar_panels(int count, std::vector<double> cuts) {
    for (double &mu : cuts)
        mu = std::acos(std::clamp(-mu, -1., 1.));
    auto grid = panels(count, cuts, true);
    for (size_t i = 0; i < grid.x.size(); ++i) {
        const double theta = grid.x[i];
        grid.w[i] *= std::sin(theta);
        grid.x[i] = -std::cos(theta);
    }
    return grid;
}
std::vector<double> polar_cuts(const Geometry &g, double r) {
    std::vector<double> cuts{-1., 0.};
    if (g.face_normal)
        for (double d : {g.side, g.apothem})
            cuts.push_back(-g.halfheight / std::hypot(g.halfheight, d));
    if (g.halfheight < r)
        cuts.push_back(-g.halfheight / r);
    for (double d : {g.side, g.apothem})
        if (d < r)
            cuts.push_back(-std::sqrt(std::max(0., 1 - d * d / (r * r))));
    if (g.bore)
        for (double d : {g.side * g.bore, g.apothem * g.bore})
            if (d < r)
                cuts.push_back(-std::sqrt(std::max(0., 1 - d * d / (r * r))));
    if (g.cavity_mu && r > g.tip())
        for (double d : {g.side, g.apothem})
            if (r < std::hypot(d, g.halfheight))
                cuts.push_back(-g.pit_z(r, d) / r);
    if (!g.profile.knots.empty())
        cuts = g.profile.polar_cuts(r);
    return cuts;
}

// Adapted from bigflyy/IITM 4f17c38. The maximum width avoids starving a
// narrow panel at either end. Compute each allocation once per radial panel.
struct FrozenPolar {
    std::vector<double> radii;
    std::vector<std::vector<double>> allocations;

    void prepare(const Geometry &g, std::vector<double> boundaries) {
        std::sort(boundaries.begin(), boundaries.end());
        boundaries.erase(std::unique(boundaries.begin(), boundaries.end()), boundaries.end());
        radii = std::move(boundaries);
        for (size_t j = 1; j < radii.size(); ++j) {
            std::vector<double> widest;
            constexpr int samples = 64;
            for (int k = 0; k < samples; ++k) {
                double r = radii[j-1] + (radii[j] - radii[j-1]) * (k + .5) / samples;
                auto c = polar_cuts(g, r);
                std::sort(c.begin(), c.end());
                c.erase(std::unique(c.begin(), c.end()), c.end());
                if (widest.empty())
                    widest.resize(c.size() - 1);
                if (widest.size() + 1 != c.size())
                    throw std::runtime_error("polar topology changes inside a radial panel");
                for (size_t i = 0; i < widest.size(); ++i)
                    widest[i] = std::max(widest[i], c[i+1] - c[i]);
            }
            std::vector<double> cumulative{0.};
            for (double width : widest)
                cumulative.push_back(cumulative.back() + width);
            allocations.push_back(std::move(cumulative));
        }
    }

    const std::vector<double> &at(double r) const {
        return allocations.at(std::upper_bound(radii.begin(), radii.end(), r) - radii.begin() - 1);
    }
};

Grid polar_grid(const Geometry &g, double r, int nt, const FrozenPolar &frozen, int gram_order=0, double *gram=nullptr) {
    auto cuts = polar_cuts(g, r);
    const int nodes = g.profile.asymmetric ? nt : nt/2;
    // A long C6v bullet occupies narrow polar caps on its outer shells.
    // Allocate by theta so that these caps still resolve the high degrees.
    auto half = (g.face_normal || g.profile.asymmetric) ? normal_polar_panels(nodes, cuts) :
                frozen.radii.empty() ? panels(nodes, cuts, true) : panels(nodes, cuts, true, false, frozen.at(r));
    // Keep the original panel abscissae and weights. Outside the prism all
    // material Fourier coefficients vanish, for every pair of modes.
    size_t kept = 0;
    for (size_t j = 0; j < half.x.size(); ++j) {
        const double x = half.x[j];
        const double rho = r * std::sqrt(1 - x * x);
        if (rho < g.radius(r*x) && rho >= g.apothem * g.void_fraction(r*x)) {
            half.x[kept] = x;
            half.w[kept] = half.w[j];
            ++kept;
        }
    }
    // A shell with no material can still use the ordinary zero-weight update.
    if (!kept)
        kept = 1;
    half.x.resize(kept);
    half.w.resize(kept);
    if (gram) {
        const double hole = g.apothem * g.bore / r;
        const double lo = g.cavity_mu ? -g.pit_z(r, g.apothem) / r : -std::min(std::sqrt(std::max(0., 1. - hole * hole)), g.halfheight / r);
        const double hi = -std::sqrt(std::max(0., 1. - (g.side / r) * (g.side / r)));
        *gram = polar_gram_bound(half.x, half.w, gram_order, lo, hi);
    }
    // The existing Fourier integrator doubles the first half. For a
    // bullet that half already covers [-1,1], so undo the factor of two.
    if (g.profile.asymmetric)
        for (auto &w : half.w) w *= .5;
    for (int j = int(kept) - 1; j >= 0; j--) {
        half.x.push_back(-half.x[j]);
        half.w.push_back(half.w[j]);
    }
    return half;
}
// Material Fourier coefficients depend only on m'-m. Exploit the analytic arc length.
std::vector<double> fourier(const Geometry &g, double r, const Grid &grid, int L) {
    int half = grid.x.size() / 2;
    std::vector<double> f(size_t(1 + 2 * L / 6) * half);
    for (int t = 0; t < half; t++) {
        double z = r * grid.x[t], rho = r * std::sqrt(1 - grid.x[t] * grid.x[t]), arc = 0;
        const double side = g.radius(z);
        const double flat = g.profile.knots.empty() ? g.apothem : HexProfile::c * side;
        if (rho < side)
            arc = rho <= flat ? M_PI / 6 : M_PI / 6 - std::acos(flat / rho);
        const double cavity = g.void_fraction(z);
        if (cavity && rho < cavity * side) {
            // Aligned hexagons have nested arcs [-a,a] on each sextant.
            // Integrate the two remaining strips. Avoid subtracting two
            // nearly identical sines for a thin wall.
            if (rho <= cavity * flat)
                continue;
            const double hole = M_PI / 6 - std::acos(cavity * flat / rho);
            const double width = arc - hole;
            f[t] = grid.w[t] * 2 * width;
            for (int q = 6; q <= 2 * L; q += 6)
                f[size_t(q / 6) * half + t] = grid.w[t] * 4 *
                    std::cos(.5 * q * (arc + hole)) * std::sin(.5 * q * width) / q;
            continue;
        }
        f[t] = grid.w[t] * 2 * arc;
        // A complete circle has only the azimuthally constant harmonic.
        if (arc > 0 && rho > flat)
            for (int q = 6; q <= 2 * L; q += 6)
                f[size_t(q / 6) * half + t] = grid.w[t] * 2 * std::sin(q * arc) / q;
    }
    return f;
}
// A vertical reflection maps (l,m,p) to (-1)^p (l,-m,p). In the
// self-conjugate sectors m=0,3 mod 6, work in its orthonormal eigenbasis.
struct Basis {
    std::vector<Mode> ms;
    std::vector<int> original, mirror;
    int eigen;
    int polarizations = 1;
    Matrix contact{0};  // Per-basis projected face-normal contact term.
};
Basis basis(const std::vector<Mode> &all, int eigen, int stride=1) {
    Basis out{{}, {}, {}, eigen, stride};
    int offset = 0;
    for (int i = 0; i < int(all.size()); i++) {
        Mode v = all[i];
        if (eigen && (v.m < 0 || (v.m == 0 && (v.pol ? -1 : 1) != eigen)))
            continue;
        out.original.push_back(i);
        // Within each degree, consecutive m in this sector are six apart.
        out.mirror.push_back(eigen ? i - stride * (2 * v.m / 6) : i);
        v.offset = offset;
        offset += v.components();
        out.ms.push_back(v);
    }
    return out;
}
inline double column_phase(const Basis &b, int j) { return b.eigen * (b.ms[j].pol ? -1. : 1.); }
inline double pair_norm(const Basis &b, int i, int j) {
    return b.eigen && ((b.ms[i].m == 0) != (b.ms[j].m == 0)) ? std::sqrt(2.) : 1.;
}
// A mode and its mirror have the same degree. Keep whole degrees in a
// stripe so projection and expansion never need a second full T-matrix.
template<class Transfer>
void mirror_stripes(const std::vector<Mode> &ms, Transfer transfer) {
    const int n = int(ms.size());
    Matrix stripe(n, 0);
    for (int begin = 0, end; begin < n; begin = end) {
        end = std::min(n, begin + 64);
        while (end < n && ms[end - 1].l == ms[end].l)
            ++end;
        stripe.a.resize(size_t(end - begin) * n);
        transfer(stripe, begin, end);
    }
}
void read_mirror(std::istream &in, const std::vector<Mode> &ms, Matrix &plus, const Basis &first,
                 Matrix &minus, const Basis &second) {
    plus.a.resize(size_t(plus.n) * plus.n);
    minus.a.resize(size_t(minus.n) * minus.n);
    mirror_stripes(ms, [&](Matrix &stripe, int begin, int end) {
        if (!in.read(reinterpret_cast<char *>(stripe.a.data()), stripe.a.size() * sizeof(Z)))
            throw std::runtime_error("incomplete mirror checkpoint");
        auto project = [&](Matrix &part, const Basis &b) {
            const auto &cols = b.original;
            const int lo = std::lower_bound(cols.begin(), cols.end(), begin) - cols.begin();
            const int hi = std::lower_bound(cols.begin(), cols.end(), end) - cols.begin();
#pragma omp parallel for schedule(static) if (part.n >= 1024)
            for (int j = lo; j < hi; ++j) {
                const int c = cols[j] - begin, cc = b.mirror[j] - begin;
                for (int i = 0; i < part.n; ++i) {
                    const int r = cols[i];
                    Z v = stripe(r, c);
                    if (b.ms[i].m && b.ms[j].m)
                        v += column_phase(b, j) * stripe(r, cc);
                    part(i, j) = pair_norm(b, i, j) * v;
                }
            }
        };
        project(plus, first);
        project(minus, second);
    });
}
void write_mirror(std::ostream &out, const std::vector<Mode> &ms, const Matrix &plus, const Basis &first,
                  const Matrix &minus, const Basis &second) {
    mirror_stripes(ms, [&](Matrix &stripe, int begin, int end) {
        std::fill(stripe.a.begin(), stripe.a.end(), Z());
        auto expand = [&](const Matrix &part, const Basis &b) {
            const auto &cols = b.original;
            const int lo = std::lower_bound(cols.begin(), cols.end(), begin) - cols.begin();
            const int hi = std::lower_bound(cols.begin(), cols.end(), end) - cols.begin();
            // The column pairs within one eigenbasis are disjoint. The two
            // eigenbases must accumulate in order, just as in the dense write.
#pragma omp parallel for schedule(static) if (part.n >= 1024)
            for (int j = lo; j < hi; ++j) {
                const int c = cols[j] - begin, cc = b.mirror[j] - begin;
                for (int i = 0; i < part.n; ++i) {
                    const int r = cols[i], rr = b.mirror[i];
                    const Z v = part(i, j) * ((r == rr) ? 1. : std::sqrt(.5)) * ((c == cc) ? 1. : std::sqrt(.5));
                    stripe(r, c) += v;
                    if (r != rr)
                        stripe(rr, c) += column_phase(b, i) * v;
                    if (c != cc)
                        stripe(r, cc) += column_phase(b, j) * v;
                    if (r != rr && c != cc)
                        stripe(rr, cc) += column_phase(b, i) * column_phase(b, j) * v;
                }
            }
        };
        expand(plus, first);
        expand(minus, second);
        if (!out.write(reinterpret_cast<const char *>(stripe.a.data()), stripe.a.size() * sizeof(Z)))
            throw std::runtime_error("mirror checkpoint write failed");
    });
}
std::pair<int, int> harmonic_support(const std::vector<double> &f, int nt) {
    int begin_harmonic = 0, end_harmonic = nt;
    if (f.size() > size_t(nt)) {
        // For nested arcs 0 <= b < a <= pi/6, a partial ring can lose
        // harmonic 6 only if a+b = pi/6. Then harmonic 12 is nonzero.
        auto partial = [&](int j) {
            return f[nt + j] != 0. || (f.size() > size_t(2 * nt) && f[2 * nt + j] != 0.);
        };
        while (begin_harmonic < nt && !partial(begin_harmonic))
            ++begin_harmonic;
        while (end_harmonic > begin_harmonic && !partial(end_harmonic - 1))
            --end_harmonic;
    }
    return {begin_harmonic, end_harmonic};
}
// Assemble the material entries for a range of outgoing modes. A material
// entry is diagonal in the local tangential/radial components, also after
// projecting onto either vertical-mirror eigenbasis.
template <class Scalar, class Consume>
void material_rows_eps(const Basis &bset, const Angular &a, const std::vector<double> &f,
                   const std::vector<double> &norm, Scalar epsilon, double r, double dr, int first,
                   int last, Consume consume, bool symmetric = false) {
    const auto &ms = bset.ms;
    const int n = ms.size(), nt = a.half;
    const auto [begin_harmonic, end_harmonic] = harmonic_support(f, nt);
    const Z I(0, 1);
#pragma omp parallel for schedule(static)
    for (int slot = 0; slot < n; slot++) {
        // Pair short and long columns so static OpenMP chunks of the upper
        // triangle contain approximately the same number of matrix entries.
        const int j = !symmetric ? slot : (slot % 2 ? n - 1 - slot / 2 : slot / 2);
        for (int i = first; i < (symmetric ? std::min(last, j + 1) : last); i++) {
            const auto row = ms[i], col = ms[j];
            const double *fw = f.data() + size_t(std::abs(row.m - col.m) / 6) * nt;
            int pi = bset.original[i] * nt, pj = bset.original[j] * nt;
            double diag = 0, cross = 0, rad = 0;
            // The second term is U(i,-j), with the incoming mirror phase.
            int terms = (bset.eigen && row.m && col.m) ? 2 : 1;
            for (int term = 0; term < terms; term++) {
                if (term) {
                    fw = f.data() + size_t((row.m + col.m) / 6) * nt;
                    pj = bset.mirror[j] * nt;
                }
                const int start = fw == f.data() ? 0 : begin_harmonic;
                const int end = fw == f.data() ? nt : end_harmonic;
                double dd = 0, rr = 0, cc = 0;
                if (row.pol == col.pol) {
#pragma omp simd reduction(+ : dd, rr)
                    for (int t = start; t < end; t++) {
                        dd += fw[t] * (a.pi[pi + t] * a.pi[pj + t] + a.tau[pi + t] * a.tau[pj + t]);
                        rr += fw[t] * a.d[pi + t] * a.d[pj + t];
                    }
                } else {
#pragma omp simd reduction(+ : cc)
                    for (int t = start; t < end; t++)
                        cc += fw[t] * (a.pi[pi + t] * a.tau[pj + t] + a.tau[pi + t] * a.pi[pj + t]);
                }
                double sign = term ? column_phase(bset, j) : 1.;
                diag += sign * dd;
                rad += sign * rr;
                cross += sign * cc;
            }
            Scalar scale =
                pair_norm(bset, i, j) * dr * r * r * (epsilon - 1.) * 6. / M_PI * norm[i] * norm[j];
            Z u[2][2]{};
            u[0][0] = scale * (row.pol == col.pol ? Z(diag) : ((row.pol == 0 ? -I : I) * cross));
            if (row.pol && col.pol)
                u[1][1] = scale * rad * std::sqrt(double(row.l * (row.l + 1)) * double(col.l * (col.l + 1))) /
                          epsilon;
            consume(i, j, u[0][0], u[1][1]);
        }
    }
}

template <class Consume>
void material_rows(const Basis &bset, const Angular &a, const std::vector<double> &f,
                   const std::vector<double> &norm, const Geometry &g, double r, double dr, int first,
                   int last, Consume consume, bool symmetric = false) {
    if (g.kappa == 0.) {
        material_rows_eps(bset,a,f,norm,g.index*g.index,r,dr,first,last,consume,symmetric);
    } else {
        const Z n(g.index,g.kappa);
        material_rows_eps(bset,a,f,norm,n*n,r,dr,first,last,consume,symmetric);
    }
}

#include "standing.hpp"
#include "prism_normal.hpp"
#if defined(WITH_CUDA) || defined(IITM_CPU_CHART)
#include "chart_host.hpp"
#endif

// Let V=wU and let H,J be the block-diagonal outgoing and regular waves.
// For all incident modes together, solve for X from
//   (I - VG - i VH T H^t) X = VJ + VH T.
// Then T_new = T (I + i H^t X) + i J^t X.
// This is the Woodbury form of the two-solve layer update. Transposes are
// bilinear (no complex conjugation). Only n right-hand sides are necessary.
void action_layer(Matrix &T, const Basis &bset, const Geometry &g, const Angular &a,
                  const std::vector<double> &f, const std::vector<double> &norm,
                  const std::vector<Wave> &waves, double r, double dr) {
    const auto &ms = bset.ms;
    const int n = T.n, k = ms.back().offset + ms.back().components();
    const Z I(0, 1);
    Matrix rhs(k, n);
    {
        Matrix den(k);
        // Keep VH and its product with T only for this strip of rows.
        constexpr int tile = 384;
        for (int first = 0; first < n; first += tile) {
            int last = std::min(n, first + tile), base = ms[first].offset;
            int rows = (last == n ? k : ms[last].offset) - base;
            Matrix vh(rows, n), feedback(rows, n);
            material_rows(bset, a, f, norm, g, r, dr, first, last, [&](int i, int j, Z tangential, Z radial) {
                const auto row = ms[i], col = ms[j];
                const auto &w = waves[j];
                for (int h = 0; h < row.components(); h++) {
                    int raw = row.offset + h;
                    Z v = (h == 0 ? tangential : radial);
                    if (h < col.components()) {
                        rhs(raw, j) = v * w.j[h];
                        vh(raw - base, j) = v * w.h[h];
                    }
                    for (int b = 0; b < col.components(); b++)
                        den(raw, col.offset + b) = Z(i == j && h == b) - v * w.g[h][b];
                }
            });
            product(vh, T, feedback, 1., 0.);
#pragma omp parallel for schedule(static)
            for (int j = 0; j < n; j++) {
                const auto &w = waves[j];
                int off = ms[j].offset;
                for (int t = 0; t < rows; t++) {
                    Z z = feedback(t, j);
                    rhs(base + t, j) += z;
                    for (int b = 0; b < ms[j].components(); b++)
                        den(base + t, off + b) -= I * z * w.h[b];
                }
            }
        }
        solve(den, rhs, false);
    }
    Matrix outgoing(n), next(n);
#pragma omp parallel for schedule(static)
    for (int j = 0; j < n; j++)
        for (int i = 0; i < n; i++) {
            Z hx = 0, jx = 0;
            for (int h = 0; h < ms[i].components(); h++) {
                Z x = rhs(ms[i].offset + h, j);
                hx += waves[i].h[h] * x;
                jx += waves[i].j[h] * x;
            }
            outgoing(i, j) = Z(i == j) + I * hx;
            next(i, j) = I * jx;
        }
    product(T, outgoing, next, 1., 1.);
    T.a.swap(next.a);
}
bool layer(Matrix &T, Basis &bset, const Geometry &g, const Grid &theta, const Angular &a, int L,
           double r, double dr, bool gpu, bool resident, bool first_layer, bool checkpoint, bool reuse_angles) {
    if (g.face_normal) {
        prism_trace(T, bset, g, theta, a, L, r, dr, gpu);
        return true;
    }
    const auto &ms = bset.ms;
    const Z I(0, 1);
    const int n = T.n, k = ms.back().offset + ms.back().components();
    const auto f = fourier(g, r, theta, L);
    auto waves = modal_waves(ms, r);
    std::vector<double> norm(n);
    for (int i = 0; i < n; i++) {
        norm[i] = g.mode_norm(ms[i], r, dr);
    }
#ifdef WITH_CUDA
    if (gpu && std::getenv("IITM_FAST_LAYERS") && !std::getenv("IITM_CUDA_REFERENCE")) {
        std::vector<ShellMode> modes(n);
        for (int i = 0; i < n; i++) {
            const auto v = ms[i];
            const auto &wave = waves[i];
            auto &m = modes[i];
            m.m = v.m;
            m.pol = v.pol;
            m.off = v.offset;
            m.index = bset.original[i];
            m.mirror = bset.mirror[i];
            m.norm = norm[i];
            m.angular_momentum = std::sqrt(double(v.l) * (v.l + 1));
            const double hmax = std::max({1., std::abs(wave.h[0]), std::abs(wave.h[1])});
            m.scale = std::ldexp(1., std::ilogb(hmax));
            for (int h = 0; h < 2; h++) {
                m.j[h] = wave.j[h] * m.scale;
                m.hr[h] = wave.h[h].real() / m.scale;
                m.hi[h] = wave.h[h].imag() / m.scale;
                for (int c = 0; c < 2; c++) {
                    m.gr[2 * h + c] = wave.g[h][c].real();
                    m.gi[2 * h + c] = wave.g[h][c].imag();
                }
            }
        }
        const auto [begin, end] = harmonic_support(f, a.half);
        return cuda_shell_action(T, modes, k, bset.eigen, a.pi, a.tau, a.d, f, a.half, begin, end,
                          dr * r * r * (g.index * g.index - 1) * 6 / M_PI, 1. / (g.index * g.index),
                          resident, first_layer, checkpoint, reuse_angles);
    }
#endif
    if (!gpu && !std::getenv("IITM_FULL_Q")) {
        action_layer(T, bset, g, a, f, norm, waves, r, dr);
        return true;
    }
    dense_layer(T, ms, waves, gpu, [&](auto consume) {
        material_rows(bset, a, f, norm, g, r, dr, 0, n, consume);
    });
    return true;
}
// A CPU worker can resume the balanced standing-wave columns directly between
// ordinary T-matrix checkpoints. Keep the last portable checkpoint until the
// whole packet has finished, including when a worker is interrupted.
void save_standing(const fs::path &path, const std::string &key, int layer, const StandingBlock &chart) {
    fs::path temp = path;
    temp += ".tmp";
    std::ofstream out(temp, std::ios::binary);
    out << key << '\n' << layer << ' ' << chart.regular.cols << '\n';
    for (const auto *v : {&chart.scale, &chart.regular.data, &chart.irregular.data})
        out.write(reinterpret_cast<const char *>(v->data()), v->size() * sizeof(double));
    out.close();
    if (!out)
        throw std::runtime_error("standing checkpoint write failed");
    fs::rename(temp, path);
}

int restore_standing(const fs::path &path, const std::string &key, int base, int stop,
                     Matrix &t, StandingBlock &chart) {
    std::ifstream in(path, std::ios::binary);
    std::string header, fields;
    if (!std::getline(in, header) || header != key)
        return base;
    int layer = 0, cols = 0;
    std::getline(in, fields);
    if (!(std::istringstream(fields) >> layer >> cols) || layer <= base || layer >= stop)
        return base;
    const int n = t.n;
    if ((cols != n && cols != 2 * n) ||
        fs::file_size(path) != size_t(in.tellg()) + sizeof(double) * size_t(n) * (1 + 2 * size_t(cols)))
        throw std::runtime_error("incomplete standing checkpoint " + path.string());
    std::vector<Z>().swap(t.a);
    chart.marched = layer - base;
    chart.scale.resize(n);
    chart.regular = RealArray(n, cols);
    chart.irregular = RealArray(n, cols);
    for (auto *v : {&chart.scale, &chart.regular.data, &chart.irregular.data})
        if (!in.read(reinterpret_cast<char *>(v->data()), v->size() * sizeof(double)))
            throw std::runtime_error("standing checkpoint read failed");
    return layer;
}

struct FileLock {
    int fd;
    explicit FileLock(const fs::path &p) {
        fd = open(p.c_str(), O_RDWR | O_CREAT, 0644);
        if (fd < 0 || flock(fd, LOCK_EX | LOCK_NB))
            throw std::runtime_error("sector already locked or unavailable");
    }
    ~FileLock() { close(fd); }
};
int main(int argc, char **argv) try {
    if (argc != 12 && argc != 13)
        throw std::runtime_error(
            "usage: ka index aspect L Nr Ntheta sector parity cpu|cuda folder stop_after_layer [fitted|midpoint|dispersion]");
    double ka = std::stod(argv[1]), aspect = std::stod(argv[3]);
    const Z ri = material_index(argv[2]);
    if (ri.imag() && std::getenv("IITM_FAST_LAYERS"))
        throw std::invalid_argument("absorbing media require complex FP64 layers");
    int L = std::stoi(argv[4]), nr = std::stoi(argv[5]), nt = std::stoi(argv[6]);
    int sector = std::stoi(argv[7]), parity = std::stoi(argv[8]), stop = std::stoi(argv[11]);
    std::string backend = argv[9];
    if (!(ka > 0 && aspect > 0 && std::isfinite(ka + aspect)) || L < 1 || L > 540 || nr < 1 ||
        nt < 2 || nt % 2 || sector < 0 || sector > 5 || parity < 0 || parity > 1 ||
        (backend != "cpu" && backend != "cuda") || stop < 1)
        throw std::runtime_error("invalid parameters");
    if (L > 256 && (!std::getenv("IITM_FAST_LAYERS") || std::getenv("IITM_CUDA_REFERENCE") ||
                    std::getenv("IITM_FULL_Q") || std::getenv("IITM_COMPLEX_ACTION")))
        throw std::invalid_argument("large orders require --fast-layers");
    const char *selected_rule = std::getenv("IITM_LAYER_RULE");
    std::string rule = selected_rule ? selected_rule : "radial";
    if (rule != "radial" && rule != "face-normal")
        throw std::invalid_argument("unknown IITM_LAYER_RULE");
    const bool face_normal = rule == "face-normal";
    if (face_normal && !ri.imag())
        throw std::invalid_argument("face-normal layers require a passive absorbing index");
    bool fitted = argc == 13;
    const bool dispersion = fitted && std::string(argv[12]) == "dispersion";
    const bool midpoint = dispersion || (fitted && std::string(argv[12]) == "midpoint");
    if (midpoint && (face_normal || ri.imag()))
        throw std::invalid_argument("midpoint radial panels require a lossless radial column");
    if (fitted && !midpoint && std::string(argv[12]) != "fitted")
        throw std::runtime_error("unknown quadrature");
    const char *fit_option = std::getenv("IITM_PHASE_FIT");
    const bool phase_fit = fit_option && std::string(fit_option) == "1";
    if (fit_option && !phase_fit && std::string(fit_option) != "0")
        throw std::invalid_argument("IITM_PHASE_FIT expects 0 or 1");
    double contact = 0.;
    if (const char *setting = std::getenv("IITM_CONTACT_MIX")) {
        char *end = nullptr;
        contact = std::strtod(setting, &end);
        if (end == setting || *end || !(contact >= 0. && contact <= 1.))
            throw std::invalid_argument("IITM_CONTACT_MIX expects a number in [0,1]");
    }
    const bool flow = phase_fit || contact > 0.;
    if (flow && !dispersion)
        throw std::invalid_argument("phase fit and contact mesh require dispersion");
    const char *selected_shape = std::getenv("IITM_HEX_SHAPE");
    const std::string shape = selected_shape ? selected_shape : "prism";
    const bool bullet = shape == "bullet";
    double bore = 0.;
    if (const char *v = std::getenv("IITM_HEX_BORE")) {
        char *end = nullptr;
        bore = std::strtod(v, &end);
        if (end == v || *end || !(bore > 0. && bore < 1.) || shape != "prism" || !fitted ||
            face_normal || contact > 0.)
            throw std::invalid_argument("IITM_HEX_BORE needs a ratio in (0,1), radial prism panels and no contact warp");
    }
    double cavity_mu = 0.;
    if (const char *v = std::getenv("IITM_HEX_CAVITY_MU")) {
        char *end = nullptr;
        cavity_mu = std::strtod(v, &end);
        if (end == v || *end || !(cavity_mu > 0. && cavity_mu < 1.) || bore ||
            shape != "prism" || !fitted || face_normal || contact > 0.)
            throw std::invalid_argument("Two end cavities need 0 < 2h/H < 1 and fitted radial prism panels without a bore");
    }
    const bool hollow = bore || cavity_mu;
    const char *polar_setting = std::getenv("IITM_POLAR_FROZEN");
    const bool frozen = polar_setting && std::string(polar_setting) == "1";
    if (dispersion && (shape != "prism" || frozen || ri.real() <= 1.))
        throw std::invalid_argument("dispersion requires a lossless prism, index > 1 and ordinary polar panels");
    if (frozen && (shape != "prism" || !midpoint || aspect < 1.))
        throw std::invalid_argument("frozen polar counts require a lossless midpoint prism with aspect >= 1");
    const char *nested_setting = std::getenv("IITM_RADIAL_NESTED");
    const bool nested = nested_setting && std::string(nested_setting) == "1";
    if (nested && (!frozen || nr < 24))
        throw std::invalid_argument("nested radial panels require frozen polar counts and at least 24 layers");
    FrozenPolar allocation;
    if (shape != "prism" && !midpoint)
        throw std::invalid_argument("hexagonal profiles require midpoint panels");
    if (bullet && (parity != 0 || aspect < 1./std::sqrt(3.)))
        throw std::invalid_argument("bullet needs parity slot 0 and body height >= half the diameter");
    const char *cap_setting = std::getenv("IITM_BULLET_MMAX");
    int mmax = cap_setting ? std::stoi(cap_setting) : 0;
    if (cap_setting && (!bullet || mmax < 3 || mmax > 440 || std::to_string(mmax) != cap_setting))
        throw std::invalid_argument("IITM_BULLET_MMAX requires a bullet and an integer in [3,440]");
    const bool bore_state = hollow && std::getenv("IITM_HOLLOW_STAGED");
    if (bore_state && (backend != "cuda" || ri.imag() || std::getenv("IITM_FULL_SECTORS")))
        throw std::invalid_argument("staged hollow charts require lossless CUDA mirror sectors");
    if (L > 384 && (!mmax || mmax > 178) && !(hollow && L <= 440 && backend == "cuda" &&
        std::getenv("IITM_CHART_TILE") && std::getenv("IITM_CUDA_CHART") && !ri.imag()))
        throw std::invalid_argument("orders above 384 require a restricted bullet or tiled hollow CUDA chart");
    const char *projection = std::getenv("IITM_CHART_PROJECT");
    const bool state_packets = projection || bore_state;
    const int output_degree = projection ? std::stoi(projection) : 0;
#ifdef IITM_CPU_CHART
    constexpr bool cpu_chart = true;
    if (!bullet || backend != "cpu" || !projection || ri.imag() || face_normal ||
        std::getenv("IITM_FULL_Q") || std::getenv("IITM_COMPLEX_ACTION"))
        throw std::invalid_argument("CPU chart requires a lossless projected bullet and the standard radial update");
#else
    constexpr bool cpu_chart = false;
#endif
    if (projection && (!mmax || (!cpu_chart && backend != "cuda") || output_degree < 3 || output_degree > 440 ||
                       (stop >= nr && output_degree > L)))
        throw std::invalid_argument("IITM_CHART_PROJECT requires a restricted chart bullet and a valid output order");
    if (L>440 && !projection)
        throw std::invalid_argument("orders above 440 require projected output");
    auto unique = modes(L, sector, parity);
    if (mmax)
        unique.erase(std::remove_if(unique.begin(),unique.end(),[mmax](const auto &v){
            return std::abs(v.m)>mmax;
        }),unique.end());
    auto ms = unique;
    if (bullet) {
        ms.clear();
        int offset=0;
        for (auto v : unique)
            for (int pol : {0,1}) {
                ms.push_back({v.l, v.m, pol, offset});
                offset += 1+pol;
            }
    }
    int n = int(ms.size());
    fs::path dir = argv[10];
    fs::create_directories(dir);
    const std::string id = "s" + std::to_string(sector) + "p" + std::to_string(parity);
    FileLock lock(dir / (id + ".lock"));
    std::ostringstream key;
    key << std::setprecision(17);
    if (hollow)
        key << (bore ? "IITMBOR" : "IITMCAV") << (dispersion ? "6" : nested ? "5" : frozen ? "4" : midpoint ? "3" : "2")
            << "_" << (bore ? bore : cavity_mu) << ' ';
    else if (mmax) key << "IITMBT" << mmax << ' ';
    else if (bullet) key << "IITMBUL4 ";
    else key << (shape=="droxtal" ? "IITMDRX" : face_normal ? "IITMFAC" : "IITMHEX") << (dispersion ? "6 " : nested ? "5 " : frozen ? "4 " : midpoint ? "3 " : fitted ? "2 " : "1 ");
    key << ka << ' ' << index_token(ri) << ' ' << aspect
        << ' ' << L << ' ' << nr << ' ' << nt << ' ' << sector << ' ' << parity << ' ' << n;
    double flat = ka * std::cbrt(4 * M_PI / (3 * (std::sqrt(3.) / 2) * aspect));
    // ka is defined by the volume of material, excluding the air channel.
    if (bore)
        flat /= std::cbrt((1. - bore) * (1. + bore));
    // Two similar pyramids of total height mu*H remove mu/3 of the volume.
    if (cavity_mu)
        flat /= std::cbrt(1. - cavity_mu / 3.);
    Geometry g{flat / std::sqrt(3.), flat / 2, flat * aspect / 2, ri.real(), ri.imag(), face_normal, nt};
    g.dispersion = dispersion;
    g.bore = bore;
    g.cavity_mu = cavity_mu;
    double rmin = bore ? bore * g.apothem : std::min(g.tip(), g.apothem);
    Grid radii, theta;
    if (shape!="prism") {
        g.profile.init(shape,ka,aspect);
        rmin = g.profile.core;
        std::vector<double> cuts{rmin,g.profile.outer};
        for (double r : g.profile.radial)
            if (r > rmin && r < g.profile.outer) cuts.push_back(r);
        std::sort(cuts.begin(), cuts.end());
        cuts.erase(std::unique(cuts.begin(), cuts.end(), [ka](double a,double b){
            return std::abs(a-b) < 1e-13*ka;
        }),cuts.end());
        radii = panels(nr,cuts,false,true);
    } else if (fitted) {
        double hi = std::hypot(g.side, g.halfheight);
        std::vector<double> cuts{rmin, hi};
        for (double r : {g.side, g.halfheight, std::hypot(g.apothem, g.halfheight)})
            if (r > rmin && r < hi)
                cuts.push_back(r);
        if (bore) {
            for (double r : {g.apothem, bore * g.side, std::hypot(bore * g.apothem, g.halfheight),
                             std::hypot(bore * g.side, g.halfheight)})
                if (r > rmin && r < hi)
                    cuts.push_back(r);
        }
        if (cavity_mu) {
            // The curve of the inner vertices also crosses the apothem
            // of the outer hexagon. Keep the ordering fixed on a panel.
            const double meet = g.tip() + g.halfheight * cavity_mu * (g.apothem / g.side);
            for (double r : {g.apothem, g.tip(), std::hypot(g.apothem, meet)})
                if (r > rmin && r < hi)
                    cuts.push_back(r);
        }
        // Round the allocation once on the coarsest grid. Every subsequent
        // doubling then halves the step on EACH interval, including short ones.
        int base = nr;
        if (nested)
            while (base % 2 == 0 && base / 2 >= 24)
                base /= 2;
        radii = contact > 0. ? contact_grid<Grid>(cuts, nr, g.apothem, g.halfheight, contact)
                             : panels(base, cuts, false, midpoint, {}, nr / base);
        if (bore) {
            // The first radius and the highest order give the most extreme
            // evanescent waves. Fail before allocating or saving any blocks.
            const auto v = wave(L, 1, radii.x.front());
            for (int h = 0; h < 2; ++h)
                if (!std::isfinite(v.j[h]) || !std::isfinite(v.h[h].imag()))
                    throw std::range_error("bore too small for FP64 radial waves at this L; "
                                           "try --shape FILE.obj --scaled-waves");
        }
        if (phase_fit) {
            matched_phase_weight(false, g.index*g.index, 0., *std::max_element(radii.w.begin(), radii.w.end()));
            g.fitted_weight.resize(L+1);
        }
        if (frozen)
            allocation.prepare(g, cuts);
    } else {
        radii = gauss(nr, rmin, std::hypot(g.side, g.halfheight));
        theta = gauss(nt, -1, 1);
    }
    bool device_angles = false;
#ifdef WITH_CUDA
    device_angles = backend == "cuda" && std::getenv("IITM_FAST_LAYERS") &&
                    !std::getenv("IITM_CUDA_REFERENCE") && !std::getenv("IITM_HOST_ANGLES");
#endif
    Angular tab = fitted || device_angles ? Angular{} : angular(ms, theta);
    int done = 0;
    fs::path file = dir / (id + ".bin"), temp = dir / (id + ".tmp");
    // Validate the portable checkpoint first, but delay the large allocation.
    // Keep an experimental radial policy out of ordinary restarts. The
    // portable .bin itself must retain its format for the SO(3) reader.
    const double series = radial_series_tolerance();
    const char *method = std::getenv("IITM_RADIAL_METHOD");
    const bool anchored = method && std::string(method) == "anchored";
    const bool chebyshev = method && std::string(method) == "chebyshev";
    const bool spectral = anchored || chebyshev || (method && std::string(method) == "spectral");
    const char *growth_option = std::getenv("IITM_CHART_GROWTH");
    const bool growth = growth_option && std::string(growth_option) == "1";
    if (growth_option && !growth && std::string(growth_option) != "0")
        throw std::invalid_argument("IITM_CHART_GROWTH expects 0 or 1");
    if (growth && (backend != "cuda" || !device_angles || shape != "prism" || ri.imag()))
        throw std::invalid_argument("chart growth requires a real CUDA prism chart");
    if (method && !spectral && std::string(method) != "neumann")
        throw std::invalid_argument("IITM_RADIAL_METHOD expects neumann, spectral, chebyshev or anchored");
    if (spectral && (!series || !fitted || shape != "prism" || !(g.index > 1.)))
        throw std::invalid_argument(
            "spectral methods require a positive radial tolerance and fitted lossless prism with index > 1");
    if (const char *v = std::getenv("IITM_CHART_CONCENTRATION")) {
        char *end = nullptr;
        g.concentration = std::strtod(v, &end);
        if (end == v || *end || !(g.concentration >= 0. && g.concentration <= .01))
            throw std::invalid_argument("IITM_CHART_CONCENTRATION expects a local cutoff in [0,0.01]");
        if (g.concentration && (backend != "cuda" || !device_angles || shape != "prism" || !fitted ||
                                ri.imag() || !(g.index > 1.) || projection))
            throw std::invalid_argument("mode concentration requires a fitted lossless CUDA prism chart");
        // Host charts can only be saved by the projected bullet writer.
        if (g.concentration && std::getenv("IITM_CHART_HOST_FROM"))
            throw std::invalid_argument("mode concentration does not support IITM_CHART_HOST_FROM, use IITM_CHART_TILE alone");
    }
    if (const char *v = std::getenv("IITM_CHART_ID")) {
        char *end = nullptr;
        g.interpolation = std::strtod(v, &end);
        if (end == v || *end || !(g.interpolation >= 0. && g.interpolation <= .001))
            throw std::invalid_argument("IITM_CHART_ID expects an interpolation tolerance in [0,0.001]");
        if (g.interpolation && (!g.concentration || !spectral || (!bore_state && std::getenv("IITM_CHART_FROM"))))
            throw std::invalid_argument(
                "IITM_CHART_ID requires chart concentration, spectral radial polynomials and no cross-order promotion");
    }
    if (const char *v = std::getenv("IITM_CHART_ID_INNER")) {
        g.inner_id = std::string(v) == "1";
        if ((!g.inner_id && std::string(v) != "0") ||
            (g.inner_id &&
             (!g.interpolation || !method || std::string(method) != "spectral" || std::getenv("IITM_CHART_TILE"))))
            throw std::invalid_argument(
                "IITM_CHART_ID_INNER expects 0 or 1, spectral interpolation and resident columns");
    }
    const auto policy = dir / (id + ".radial-series");
    // A replay compares short layer intervals from a portable T block.
    // Always read the seed separately. Never adopt another run's chart,
    // modify its files, or let a replay masquerade as an ordinary restart.
    const char *replay = std::getenv("IITM_BENCH_SEED");
    if (replay) {
        if (!series || flow || state_packets || !*replay || !fs::is_regular_file(replay) ||
            std::getenv("IITM_CHART_FROM"))
            throw std::invalid_argument("IITM_BENCH_SEED requires a portable block and radial series");
        for (const auto &item : fs::directory_iterator(dir))
            if (item.path().filename() != id + ".lock")
                throw std::invalid_argument("IITM_BENCH_SEED requires a fresh output directory");
    }
    const fs::path source_file = replay ? fs::path(replay) : file;
    if (series || flow || g.concentration || fs::exists(policy)) {
        const auto *flag = std::getenv("IITM_CUDA_CHART");
        const bool real_device =
            device_angles && flag && std::string(flag) == "1" && !std::getenv("IITM_CUDA_CHART_OFF");
        if ((series || g.concentration) && (cpu_chart || !std::getenv("IITM_FAST_LAYERS") ||
                       std::getenv("IITM_FULL_Q") || std::getenv("IITM_COMPLEX_ACTION") ||
                       (backend == "cuda" && !real_device) || ri.imag() || face_normal))
            throw std::invalid_argument("radial series requires real CPU standing waves or a real CUDA chart");
        std::ostringstream option;
        option << (anchored ? "Anchored1 " : chebyshev ? "Chebyshev1 " :
                   spectral ? "Spectral1 " : "Neumann1 ") << std::setprecision(17) << series;
        if (flow)
            option << " Flow1 " << phase_fit << ' ' << contact;
        if (g.concentration)
            option << " Concentration1 " << g.concentration;
        if (g.interpolation)
            option << " BandID1 " << g.interpolation;
        if (g.inner_id)
            option << " InnerID1";
        if (replay)
            option << " Replay1 " << fs::absolute(source_file).string();
        if (bore_state) {
            if (const char *from = std::getenv("IITM_CHART_FROM")) {
                std::ifstream prior(fs::path(from) / policy.filename());
                std::string line;
                if (!std::getline(prior, line) || line != option.str())
                    throw std::runtime_error("incompatible radial series at hollow stage transition");
            }
        }
        if (fs::exists(policy)) {
            std::ifstream saved(policy);
            std::string line;
            if (!std::getline(saved, line) || line != option.str())
                throw std::runtime_error("incompatible radial series checkpoint");
        } else {
            if (fs::exists(file) || fs::exists(dir / (id + ".standing")) ||
                fs::exists(dir / (id + ".state")) || fs::exists(dir / (id + ".chart-step")))
                throw std::runtime_error("radial series requires a compatible checkpoint or a fresh folder");
            std::ofstream out(policy);
            out << option.str() << '\n';
            out.close();
            if (!out) throw std::runtime_error("cannot record radial series policy");
        }
    }
    // A compatible native CPU/GPU snapshot already contains the evolving basis.
    std::ifstream input;
    if (state_packets && fs::exists(file))
        throw std::runtime_error("projected output already exists " + file.string());
    if (fs::exists(source_file)) {
        input.open(source_file, std::ios::binary);
        std::string header, line;
        if (!std::getline(input, header) || header != key.str() || !std::getline(input, line) ||
            !(std::istringstream(line) >> done) || done < 0 || done > nr || line != std::to_string(done) ||
            fs::file_size(source_file) != size_t(input.tellg()) + size_t(n) * n * sizeof(Z))
            throw std::runtime_error("incompatible or incomplete checkpoint " + source_file.string());
    }
    if (replay && (done == 0 || done >= stop))
        throw std::invalid_argument("replay needs a nonempty interval after the saved layer");
    const bool split = (sector == 0 || sector == 3) && !std::getenv("IITM_FULL_SECTORS");
    auto first = basis(ms, split ? 1 : 0, bullet ? 2 : 1), second = split ? basis(ms, -1, bullet ? 2 : 1) : Basis{};
    Matrix T(n, 0), plus(split ? int(first.ms.size()) : 0, 0), minus(int(second.ms.size()), 0);
    bool restored = false;
    const bool standing = !cpu_chart && backend == "cpu" && std::getenv("IITM_FAST_LAYERS") &&
                          !std::getenv("IITM_FULL_Q") && !std::getenv("IITM_COMPLEX_ACTION");
    StandingBlock first_chart, second_chart;
    const char *period = std::getenv("IITM_CHECKPOINT_EVERY");
    const int checkpoint_every = period ? std::stoi(period) : 8;
    if (checkpoint_every < 1)
        throw std::invalid_argument("checkpoint interval must be positive");
    const fs::path work_file = dir / (id + ".standing");
    const bool native_packet = standing && (sector == 1 || sector == 2) &&
                               std::getenv("IITM_STANDING_PACKET");
    std::string work_key;
    const bool has_work = fs::exists(work_file);
    const fs::path work_temp = work_file.string() + ".tmp";
    const bool abandoned_temp = fs::exists(work_temp);
    if (native_packet) {
        const auto stamp = fs::exists(file) ? fs::last_write_time(file).time_since_epoch().count() : 0;
        work_key = "IITMST1 " + key.str() + " " + std::to_string(done) + " " + std::to_string(stamp);
        if (has_work) {
            const int base = done;
            done = restore_standing(work_file, work_key, base, std::min(nr, stop), T, first_chart);
            restored = done > base;
        }
    }
    // A second FP64 matrix is required for interleaved mirror blocks. Bound
    // this extra allocation; larger mirror pairs use the host-backed path.
    const bool resident = !std::getenv("IITM_CUDA_HOST_MATRIX") &&
                          (!split || std::max(plus.n, minus.n) <= 4096);
#if defined(WITH_CUDA) || defined(IITM_CPU_CHART)
    // Lossless radial layers can march in a real chart that stays on the device.
    const char *chart_option = std::getenv("IITM_CUDA_CHART");
    bool chart_mode = cpu_chart || (device_angles && chart_option && std::string(chart_option) == "1" &&
                      !std::getenv("IITM_CUDA_CHART_OFF") && !face_normal && !ri.imag() &&
                      !std::getenv("IITM_FULL_Q") && !std::getenv("IITM_COMPLEX_ACTION"));
    if (bullet && backend=="cuda" && !chart_mode)
        throw std::invalid_argument("CUDA bullet requires fast chart layers");
    if (hollow && L > 384 && !chart_mode)
        throw std::invalid_argument("a large hollow prism requires a real CUDA chart");
    if (growth && !chart_mode)
        throw std::invalid_argument("chart growth requires IITM_CUDA_CHART=1");
    const bool require_chart = g.concentration || growth || bullet || ((series || std::getenv("IITM_CHART_REQUIRED")) && chart_mode);
    const bool unsplit = chart_mode && shape == "prism" && (sector == 1 || sector == 2);
    // A projected packet retains both real bases. Its restart always
    // reconditions them before advancing, independently of the old cadence.
    const bool projected_bullet = chart_mode && bullet && projection;
    const char *cadence = projected_bullet ? std::getenv("IITM_BULLET_ORTHO") :
                          unsplit ? std::getenv("IITM_UNSPLIT_ORTHO") : nullptr;
    const int adaptive_cap = cadence ? std::stoi(cadence) : 0;
    if (adaptive_cap < 0 || adaptive_cap > 16)
        throw std::invalid_argument(projected_bullet ? "IITM_BULLET_ORTHO must be between 0 and 16" :
                                                        "IITM_UNSPLIT_ORTHO must be between 0 and 16");
    const bool adaptive = !growth && adaptive_cap != 0;
    const char *nopiv = unsplit ? std::getenv("IITM_RADIAL_NOPIVOT") : nullptr;
    const bool check_no_pivot = nopiv && std::string(nopiv) == "1";
    const char *fixed = std::getenv("IITM_CHART_ORTHO");
    int chart_ortho = fixed ? std::stoi(fixed) : (growth ? 16 : 4);
    if (growth)
        chart_ortho = std::min(chart_ortho, 16);
    if (adaptive)
        chart_ortho = fixed ? std::min(chart_ortho, adaptive_cap) : adaptive_cap;
    if (chart_ortho < 1)
        throw std::invalid_argument("IITM_CHART_ORTHO must be positive");
    DeviceChart charts[2];
    charts[1].part = 1;
    // Separate cheap restart points from full T-matrix conversions.
    const char *finish_option = std::getenv("IITM_CHART_FINISH");
    const std::string finish = finish_option ? finish_option : "fp32";
    if (finish != "fp32" && finish != "final" && finish != "fp64")
        throw std::invalid_argument("IITM_CHART_FINISH expects fp32, final or fp64");
    const char *save_option = std::getenv("IITM_CHART_SAVE_EVERY");
    const int chart_save = save_option ? std::stoi(save_option) : 0;
    if (chart_save < 0)
        throw std::invalid_argument("negative chart save interval");
    int portable_layer = done;
    // A chart file continues the march when it belongs to this exact T checkpoint.
    auto chart_key = [&](int part) {
        const auto stamp = fs::exists(file) ? fs::last_write_time(file).time_since_epoch().count() : 0;
        return (g.interpolation ? "IITMCHID1 " : "IITMCH1 ") + std::to_string(part) + " " + key.str() + " " +
               std::to_string(portable_layer) + " " + std::to_string(stamp);
    };
    auto chart_file = [&](int part) { return dir / (id + ".chart" + std::to_string(part)); };
    // Both mirror parts are committed by a single rename. A crash during a
    // write leaves the previous snapshot and the portable checkpoint valid.
    const fs::path snapshot = dir / (id + ".chart-step");
    const fs::path snapshot_temp = snapshot.string() + ".tmp";
    auto snapshot_key = [&]() {
        std::string signature = "IITMSTEP1 " + chart_key(0) + " " + std::to_string(split) + " " + std::to_string(chart_ortho);
        if (adaptive)
            signature += " adaptive1";
        if (growth)
            signature += " growth1";
        if (check_no_pivot)
            signature += " dominance1";
        return signature;
    };
    // A projected run keeps the two real standing-wave matrices together
    // in one atomic checkpoint. Intermediate layers never go through a
    // truncated T-matrix, including at a change of spherical order.
    const fs::path state_file = dir / (id + ".state");
    if (state_packets) {
        if (!chart_mode || finish != "fp32" || checkpoint_every != nr || chart_save)
            throw std::invalid_argument("projected output requires one FP32 checkpoint per chart packet");
        auto source = state_file;
        const char *from = std::getenv("IITM_CHART_FROM");
        if (!fs::exists(source) && from)
            source = fs::path(from) / (id + ".state");
        if (fs::exists(source)) {
            std::ifstream in(source, std::ios::binary);
            std::string header, line;
            if (!std::getline(in,header) || !std::getline(in,line))
                throw std::runtime_error("missing chart state header");
            done = std::stoi(line);
            std::istringstream prev(header), cur(key.str());
            std::string old, now;
            int old_l=0, old_n=0;
            for (int k=0; k<10; ++k) {
                if (!(prev>>old) || !(cur>>now) || (k!=4 && k!=9 && old!=now))
                    throw std::runtime_error("incompatible projected checkpoint " + source.string());
                if (k==4) old_l=std::stoi(old);
                if (k==9) old_n=std::stoi(old);
            }
            if (done<=0 || done>=std::min(nr,stop) || line!=std::to_string(done) ||
                old_l<1 || old_l>L || (prev>>old) || (old_l==L && header!=key.str()))
                throw std::runtime_error("wrong checkpoint stage");
            int total=0;
            auto load_part = [&](int slot, const Basis &basis) {
                if (old_l==L) {
                    total+=int(basis.ms.size());
                    return charts[slot].read_state(in,basis,false);
                }
                std::string count;
                if (!std::getline(in,count)) return false;
                const int size=std::stoi(count);
                if (size<=0 || size>int(basis.ms.size())) return false;
                total+=size;
                return charts[slot].promote_rows(in,old_l,size,basis);
            };
            if (!load_part(0,first) || (split && !load_part(1,second)) || total!=old_n || in.peek()!=EOF)
                throw std::runtime_error("invalid projected checkpoint " + source.string());
            restored=true;
            std::clog << "chart continued at layer " << done << " from order " << old_l << '\n';
        } else if (from) {
            throw std::runtime_error("missing previous chart state");
        }
    }
    if (chart_mode && chart_save && done < std::min(nr, stop)) {
        std::ifstream in(snapshot, std::ios::binary);
        std::string header, layer;
        int later = 0;
        if (std::getline(in, header) && header == snapshot_key() && std::getline(in, layer) &&
            (std::istringstream(layer) >> later) && later > done && later < std::min(nr, stop)) {
            restored = (first.ms.empty() || charts[0].read_state(in, first, true)) &&
                       (!split || second.ms.empty() || charts[1].read_state(in, second, true)) &&
                       in.peek() == EOF;
            if (restored) {
                done = later;
                std::clog << "chart snapshot resumed at layer " << done << '\n';
            } else {
                charts[0].active = charts[1].active = false;
            }
        }
    }
    if (chart_mode && !replay && !restored && done > 0 && done < std::min(nr, stop)) {
        restored = split ? charts[0].restore(chart_file(0), chart_key(0), first) &&
                               charts[1].restore(chart_file(1), chart_key(1), second)
                         : charts[0].restore(chart_file(0), chart_key(0), first);
        if (!restored)
            charts[0].active = charts[1].active = false;
        const char *from = std::getenv("IITM_CHART_FROM");
        if (!restored && from) {
            // The driver names the folder of the previous stage when it promotes a block.
            const fs::path previous = fs::path(from) / (id + ".bin");
            std::vector<std::string> now;
            std::istringstream fields(key.str());
            for (std::string token; fields >> token;)
                now.push_back(token);
            if (fs::exists(previous)) {
                const long long stamp = fs::last_write_time(previous).time_since_epoch().count();
                auto old_file = [&](int part) { return fs::path(from) / (id + ".chart" + std::to_string(part)); };
                restored = charts[0].promote(old_file(0), now, done, stamp, first) &&
                           (!split || charts[1].promote(old_file(1), now, done, stamp, second));
                if (!restored)
                    charts[0].active = charts[1].active = false;
                std::clog << "chart of the previous stage " << (restored ? "promoted" : "not usable") << '\n';
            }
        }
        if (!restored)
            std::clog << "chart file not usable at layer " << done << '\n';
        else
            std::clog << "chart continues at layer " << done << '\n';
    }
#endif
    // A later order need only be representable at the resumed radius.
    // The full spherical core is used only when starting from scratch.
    if (cavity_mu && done < std::min(nr, stop)) {
        const auto v = wave(L, 1, done == 0 ? rmin : radii.x[done]);
        for (int h = 0; h < 2; ++h)
            if (!std::isfinite(v.j[h]) || !std::isfinite(v.h[h].imag()))
                throw std::range_error("end cavity leaves too small a core for this stage order");
    }
    // A bore starts with zero scattering. Form its regular identity directly
    // in the device basis, avoiding a zero complex matrix and two FP64 copies.
#if defined(WITH_CUDA) || defined(IITM_CPU_CHART)
    if (bore && chart_mode && !restored && done == 0) {
        charts[0].start_empty(first);
        if (split) charts[1].start_empty(second);
        restored = true;
    }
#endif
    if (!restored && done < std::min(nr, stop)) {
        if (input.is_open()) {
            if (split)
                read_mirror(input, ms, plus, first, minus, second);
            else {
                T.a.resize(size_t(n) * n);
                input.read(reinterpret_cast<char *>(T.a.data()), T.a.size() * sizeof(Z));
            }
            if (!input || input.peek() != EOF)
                throw std::runtime_error("incompatible or incomplete checkpoint " + source_file.string());
        } else {
            // A sphere inside the axial bore contains only the host medium.
            // Its T-matrix is identically zero in both reflection eigenbases.
            std::vector<std::array<Z, 2>> core(L + 1);
            if (!bore)
                for (int l = 1; l <= L; ++l)
                    for (int pol = 0; pol < 2; ++pol)
                        core[l][pol] = mie(l, pol, rmin, ri);
            auto initialize = [&](Matrix &part, const Basis &b) {
                part.a.resize(size_t(part.n) * part.n);
                for (int i = 0; i < part.n; ++i)
                    part(i, i) = core[b.ms[i].l][b.ms[i].pol];
            };
            initialize(split ? plus : T, first);
            if (split)
                initialize(minus, second);
        }
    }
    if (input.is_open())
        input.close();
#if defined(WITH_CUDA) || defined(IITM_CPU_CHART)
    if (chart_mode && !restored && done < std::min(nr, stop)) {
        // A real chart represents an energy-conserving T-matrix only.
        const double defect = split ? std::max(lossless_defect(plus), lossless_defect(minus)) : lossless_defect(T);
        const char *limit = std::getenv("IITM_CHART_MAX_DEFECT");
        const double max_defect = limit ? std::stod(limit) : 1e-5;
        std::clog << "chart start defect " << defect << '\n';
        if (!(defect <= max_defect && std::isfinite(max_defect))) {
            if (require_chart)
                throw std::runtime_error("lossless chart requires a more accurate checkpoint");
            std::clog << "chart mode needs a lossless checkpoint (defect " << defect
                      << "); using the standard CUDA layers\n";
            chart_mode = false;
        }
    }
#endif
    for (int rad = done; rad < std::min(nr, stop); rad++) {
        auto tic = Clock::now();
        double gram = 1.;
        if (fitted)
            theta = polar_grid(g, radii.x[rad], nt, allocation, L, spectral ? &gram : nullptr);
        if (phase_fit) {
            const double r = radii.x[rad], h = radii.w[rad], eps = g.index*g.index;
            for (int l = 1; l <= L; ++l) {
                const double z = double(l)*(l+1)/(r*r);
                for (int p = 0; p < 2; ++p)
                    g.fitted_weight[l][p] = matched_phase_weight(bool(p), eps, z, h);
            }
        }
        if (spectral) {
            const double r = radii.x[rad], h = radii.w[rad], eps = g.index * g.index;
            double weight = 1.;
            if (phase_fit) {
                for (int l = 1; l <= L; ++l)
                    weight = std::max({weight, g.fitted_weight[l][0], g.fitted_weight[l][1]});
            } else if (g.dispersion) {
                for (int l = 1; l <= L; ++l)
                    weight = std::max(weight, radial_phase_weight(true, eps, (double(l) * (l + 1)) / (r * r), h));
            }
            g.spectral_bound = radial_spectral_bound(L, r, h, eps, gram, weight);
        }
#ifdef WITH_CUDA
        if (device_angles) {
            tab.half = int(theta.x.size()) / 2;
            if (fitted || rad == done)
                cuda_prepare_angular(theta.x, L, sector, int(unique.size()), rad == done, mmax);
        } else
#endif
        if (fitted) {
            tab = angular(unique, theta);
            if (bullet && !cpu_chart) {
                for (auto *values : {&tab.pi, &tab.tau, &tab.d}) {
                    auto source = std::move(*values);
                    values->resize(2*source.size());
                    for (int i=0; i<n; ++i)
                        std::copy_n(source.data()+size_t(i/2)*tab.half, tab.half,
                                    values->data()+size_t(i)*tab.half);
                }
            }
        }
        const bool checkpoint = (rad + 1) % checkpoint_every == 0 || rad + 1 == std::min(nr, stop);
        const bool save_work = native_packet && checkpoint && rad + 1 < std::min(nr, stop);
        auto advance = [&](Matrix &part, Basis &b, StandingBlock &chart) {
            if (standing && part.n) {
                chart.advance(part, b, g, theta, tab, L, radii.x[rad], radii.w[rad]);
                if (save_work) {
                    save_standing(work_file, work_key, rad + 1, chart);
                    return;
                }
                if (checkpoint)
                    chart.finish(part, b);
                else
                    return;
            } else if (part.n) {
                const bool on_host = layer(part, b, g, theta, tab, L, radii.x[rad], radii.w[rad],
                                           backend == "cuda", resident, rad == done, checkpoint,
                                           split && b.eigen < 0 && plus.n > 0);
                if (!on_host)
                    return;
            }
            for (Z v : part.a)
                if (!std::isfinite(v.real()) || !std::isfinite(v.imag()))
                    throw std::runtime_error("nonfinite layer");
        };
#if defined(WITH_CUDA) || defined(IITM_CPU_CHART)
        if (chart_mode) {
            const auto f = fourier(g, radii.x[rad], theta, L);
            int id = 0;
            bool weights_sent = false;
            auto march = [&](Matrix &part, Basis &b) {
                auto &chart = charts[id];
                if (part.n) {
                    try {
                        if (!chart.active)
                            chart.start(part, b, radii.x[rad], done > 0);
                        chart.layer(b, g, f, tab, radii.x[rad], radii.w[rad], !weights_sent, chart_ortho, adaptive,
                                    check_no_pivot, growth, theta.w);
                    } catch (const std::runtime_error &e) {
                        if (std::string(e.what()).find("chart Gram") == std::string::npos)
                            throw;
                        if (adaptive || growth) {
                            // Restart from the last portable checkpoint. Never reuse
                            // the failed adaptive snapshot with a different cadence.
                            std::clog << e.what() << "; retrying with conservative chart cadence\n";
                            unsetenv("IITM_CHART_GROWTH");
                            setenv(projected_bullet ? "IITM_BULLET_ORTHO" : "IITM_UNSPLIT_ORTHO", "0", 1);
                            const std::string retry = std::to_string(std::min(4, chart_ortho));
                            setenv("IITM_CHART_ORTHO", retry.c_str(), 1);
                            close(lock.fd);
                            execv("/proc/self/exe", argv);
                            throw std::runtime_error("cannot retry with conservative chart cadence");
                        }
                        if (require_chart)
                            throw;
                        // The FP32 chart lost its basis. Run this packet again on the
                        // standard CUDA layers from the last T checkpoint.
                        std::clog << e.what() << "; this process continues on the standard CUDA layers\n";
                        setenv("IITM_CUDA_CHART_OFF", "1", 1);
                        close(lock.fd);
                        execv("/proc/self/exe", argv);
                        throw std::runtime_error("cannot restart on the standard CUDA layers");
                    }
                    weights_sent = true;
                    if (checkpoint && (!state_packets || rad+1==nr)) {
                        chart.finish(part, b, finish == "fp64" || (finish == "final" && rad + 1 == nr), output_degree);
                        for (Z v : part.a)
                            if (!std::isfinite(v.real()) || !std::isfinite(v.imag()))
                                throw std::runtime_error("nonfinite chart checkpoint");
                    }
                }
                ++id;
            };
            if (split) {
                march(plus, first);
                march(minus, second);
            } else
                march(T, first);
            if (chart_save && !checkpoint && (rad + 1 - done) % chart_save == 0) {
                std::ofstream out(snapshot_temp, std::ios::binary);
                out << snapshot_key() << '\n' << rad + 1 << '\n';
                for (auto &chart : charts)
                    if (chart.active)
                        chart.write_state(out, true);
                out.close();
                if (!out)
                    throw std::runtime_error("chart snapshot write failed");
                fs::rename(snapshot_temp, snapshot);
                std::clog << "chart snapshot saved at layer " << rad + 1 << '\n';
            }
        } else
#endif
        if (split) {
            advance(plus, first, first_chart);
            advance(minus, second, second_chart);
        } else
            advance(T, first, first_chart);
#if defined(WITH_CUDA) || defined(IITM_CPU_CHART)
        if (checkpoint && state_packets && rad+1<nr) {
            std::ofstream out(temp, std::ios::binary);
            out << key.str() << '\n' << rad+1 << '\n';
            for (auto &chart : charts)
                if (chart.active) chart.write_state(out,false);
            out.close();
            if (!out) throw std::runtime_error("chart state checkpoint write failed");
            fs::rename(temp,state_file);
        } else
#endif
        if (checkpoint && !save_work) {
            std::ofstream out(temp, std::ios::binary);
            if (projection) {
                while (!ms.empty() && ms.back().l>output_degree) ms.pop_back();
                out << std::setprecision(17) << "IITMBT" << mmax << ' ' << ka << ' ' << index_token(ri) << ' '
                    << aspect << ' ' << output_degree << ' ' << nr << ' ' << nt << ' ' << sector << ' '
                    << parity << ' ' << ms.size() << '\n' << nr << '\n';
            } else {
                out << key.str() << '\n' << rad + 1 << '\n';
            }
            if (split)
                write_mirror(out, ms, plus, first, minus, second);
            else
                out.write(reinterpret_cast<const char *>(T.a.data()), T.a.size() * sizeof(Z));
            out.close();
            if (!out)
                throw std::runtime_error("checkpoint write failed");
            fs::rename(temp, file);
#if defined(WITH_CUDA) || defined(IITM_CPU_CHART)
            if (chart_mode) {
                portable_layer = rad + 1;
                fs::remove(snapshot);
                fs::remove(snapshot_temp);
            }
            if (chart_mode && rad + 1 == std::min(nr, stop) && rad + 1 < nr) {
                for (int part : {0, 1})
                    if (charts[part].active)
                        charts[part].save(chart_file(part), chart_key(part));
            }
            if (chart_mode && rad + 1 == nr)
                for (int part : {0, 1})
                    fs::remove(chart_file(part));
#endif
            if (has_work || native_packet)
                fs::remove(work_file);
            if (abandoned_temp)
                fs::remove(work_temp);
        }
        std::cout << id << " layer " << rad + 1 << "/" << nr << " seconds "
                  << std::chrono::duration<double>(Clock::now() - tic).count() << std::endl;
    }
    return 0;
} catch (const std::exception &e) {
    std::cerr << e.what() << std::endl;
    return 1;
}
