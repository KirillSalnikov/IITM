#pragma once
#include "interface_layer.hpp"

// Each ray carries the unit normal of the first face it intersects. Integrate its
// dyad on the occupied angular arc, or on the complete sphere for the contact term.
struct Moments {
    std::vector<double> mass, tt, pp, rr, tr, tp, rp;
    explicit Moments(size_t size) : mass(size), tt(size), pp(size), rr(size), tr(size), tp(size), rp(size) {}
};
// Integral of exp(i order phi) on an azimuthal arc. The midpoint form also
// resolves short arcs near a vertex without subtracting nearly equal exponentials.
inline Z arc_moment(int order, double left, double right) {
    double width = right - left;
    if (!order)
        return width;
    double phase = order * (left + 0.5 * width);
    return (2. * std::sin(0.5 * order * width) / order) * Z(std::cos(phase), std::sin(phase));
}

inline Moments normal_moments(const Geometry &g, const Grid &theta, double r, int L, bool full) {
    const int nt = theta.x.size() / 2, nq = 1 + 2 * L / 6;
    Moments out(size_t(nt) * nq);
    const Z phase(std::cos(M_PI / 3), std::sin(M_PI / 3));
    const double ap = g.apothem, h = g.halfheight;
#pragma omp parallel for schedule(static)
    for (int t = 0; t < nt; t++) {
        const double mu = theta.x[t], s = std::sqrt(1 - mu * mu), rho = r * s, z = r * mu;
        if (!full && (std::abs(z) >= h || rho >= g.side))
            continue;
        const double arc = full || rho <= ap ? M_PI / 6 : M_PI / 6 - std::acos(ap / rho);
        const double w = theta.w[t] * (12 / M_PI);
        const double cut =
            std::clamp(M_PI / 6 - std::acos(std::clamp(ap * std::abs(mu) / (h * s), 0., 1.)), 0., arc);
        for (int q = 0; q < nq; ++q) {
            const int order = 6 * q, k = t + q * nt;
            double cap = arc_moment(order, 0., cut).real();
            Z side = arc_moment(order, cut, arc);
            Z lower = phase * arc_moment(order - 2, cut, arc);
            Z upper = std::conj(phase) * arc_moment(order + 2, cut, arc);
            // Side normal components (theta,phi,r) are
            // (mu cos(delta), sin(delta), s cos(delta)), delta=pi/6-phi.
            double cc = (.5 * side + .25 * (lower + upper)).real();
            double ss = side.real() - cc;
            double cs = (upper - lower).real() * .25; // integral of sin(order*phi) sin(delta) cos(delta)
            out.mass[k] = w * (cap + side.real());
            out.tt[k] = w * (s * s * cap + mu * mu * cc);
            out.pp[k] = w * ss;
            out.rr[k] = w * (mu * mu * cap + s * s * cc);
            out.tr[k] = w * s * mu * (cc - cap);
            out.tp[k] = w * mu * cs;
            out.rp[k] = w * s * cs;
        }
    }
    return out;
}

struct TraceComponent {
    int m, pol, h;
    double mirror_phase;
    int direct, mirror;
};
inline Matrix project_tensor(const Basis &basis, const Geometry &g, const Angular &tab, const Moments &f,
                             bool full) {
    const auto &ms = basis.ms;
    const int nt = tab.half;
    std::vector<TraceComponent> component;
    std::vector<double> xs, ys, zs;
    auto append = [&](int pol, int h, int id, int l) {
        int line = int(xs.size());
        xs.resize(line + nt);
        ys.resize(line + nt);
        zs.resize(line + nt);
        double norm = l ? std::sqrt((2. * l + 1) / (2. * l * (l + 1))) : 0.;
        for (int t = 0; t < nt; t++) {
            if (!l)
                zs[line + t] = std::sqrt(.5);
            else if (h)
                zs[line + t] = std::sqrt(l + .5) * tab.d[id * nt + t];
            else {
                xs[line + t] = norm * (pol ? tab.tau : tab.pi)[id * nt + t];
                ys[line + t] = norm * (pol ? tab.pi : tab.tau)[id * nt + t];
            }
        }
        return line;
    };
    for (int i = 0; i < int(ms.size()); i++)
        for (int h = 0; h < ms[i].components(); h++) {
            auto v = ms[i];
            int src = append(v.pol, h, basis.original[i], v.l);
            int refl = (basis.eigen && v.m) ? append(v.pol, h, basis.mirror[i], v.l) : src;
            component.push_back({v.m, v.pol, h, column_phase(basis, i), src, refl});
        }
    auto v = ms.front();
    // The full-vector contact term couples the radial monopole to electric modes.
    // It has no incident or outgoing wave and lives only in this symmetry sector.
    if (v.m % 6 == 0 && (v.l + v.m + v.pol) % 2 == 1 && basis.eigen != 1) {
        int src = append(1, 1, 0, 0);
        component.push_back({0, 1, 1, 1., src, src});
    }
    const int k = component.size();
    Matrix u(k);
    const Z eps = Z(g.index, g.kappa) * Z(g.index, g.kappa), chi = eps - 1., gamma = 1. - 1. / eps;

#pragma omp parallel for schedule(dynamic, 4)
    for (int j = 0; j < k; j++) {
        auto col = component[j];
        for (int i = 0; i <= j; i++) {
            auto row = component[i];
            const bool paired = basis.eigen && row.m && col.m;
            double mass = 0., dyad = 0.;
            for (int term = 0; term < 1 + int(paired); term++) {
                int sj = term ? col.mirror : col.direct, ri = row.direct;
                int q = (term ? -col.m : col.m) - row.m, start = std::abs(q) / 6 * nt;
                double m = 0, c = 0;
                const double sg = q < 0 ? -1. : 1.;
                if (!row.h && !col.h) {
#pragma omp simd reduction(+ : m, c)
                    for (int t = 0; t < nt; t++) {
                        int o = start + t;
                        double x = xs[ri + t], y = ys[ri + t], X = xs[sj + t], Y = ys[sj + t];
                        m += f.mass[o] * (x * X + y * Y);
                        c += f.tt[o] * x * X + f.pp[o] * y * Y + sg * f.tp[o] * (y * X - x * Y);
                    }
                } else if (row.h && col.h) {
#pragma omp simd reduction(+ : m, c)
                    for (int t = 0; t < nt; t++) {
                        double z = zs[ri + t] * zs[sj + t];
                        m += f.mass[start + t] * z;
                        c += f.rr[start + t] * z;
                    }
                } else if (row.h) {
#pragma omp simd reduction(+ : c)
                    for (int t = 0; t < nt; t++)
                        c += zs[ri + t] * (f.tr[start + t] * xs[sj + t] - sg * f.rp[start + t] * ys[sj + t]);
                } else {
#pragma omp simd reduction(+ : c)
                    for (int t = 0; t < nt; t++)
                        c += zs[sj + t] * (f.tr[start + t] * xs[ri + t] + sg * f.rp[start + t] * ys[ri + t]);
                }
                const double sign = term ? col.mirror_phase : 1.;
                mass += sign * m;
                dyad += sign * c;
            }
            Z phase = (basis.eigen && ((row.m == 0) != (col.m == 0))) ? std::sqrt(2.) : 1.;
            if (row.pol != col.pol)
                phase *= Z(0, row.pol ? 1 : -1);
            const Z entry = full ? Z(dyad - (i == j && row.h)) : chi * (mass - gamma * dyad);
            u(i, j) = phase * entry;
            if (i != j)
                u(j, i) = std::conj(phase) * entry;
        }
    }
    return u;
}

inline void prism_trace(Matrix &T, Basis &b, const Geometry &g, const Grid &theta, const Angular &tab, int L,
                        double r, double dr, bool gpu) {
    // At fixed angular truncation the continuation of the face normal along each
    // ray is independent of radius. Cache the signed contact matrix per mirror sector.
    if (!b.contact.n) {
        const auto v = b.ms.front();
        auto all = modes(L, (v.m % 6 + 6) % 6, (v.l + v.m + v.pol) % 2);
        auto grid = normal_polar_panels(std::max({6 * L + 48, 128, g.polar_nodes / 2}),
                           {-1., -g.halfheight / std::hypot(g.halfheight, g.apothem),
                            -g.halfheight / std::hypot(g.halfheight, g.side), 0.});
        int half = grid.x.size();
        for (int i = half - 1; i >= 0; i--) {
            grid.x.push_back(-grid.x[i]);
            grid.w.push_back(grid.w[i]);
        }
        auto table = angular(all, grid);
        b.contact = project_tensor(b, g, table, normal_moments(g, grid, 1., L, true), true);
    }
    const auto u = project_tensor(b, g, tab, normal_moments(g, theta, r, L, false), false);
    interface_action(T, b.ms, modal_waves(b.ms, r), u, b.contact, dr * r * r, gpu);
}
