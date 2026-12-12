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
struct Geometry {
    double side, apothem, halfheight, index;
    double kappa = 0.;
    bool face_normal = false;
    int polar_nodes = 0;
    HexProfile profile;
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
Grid panels(int count, std::vector<double> cuts, bool smooth, bool midpoint = false) {
    std::sort(cuts.begin(), cuts.end());
    cuts.erase(std::unique(cuts.begin(), cuts.end()), cuts.end());
    int n = int(cuts.size()) - 1;
    if (n < 1 || count < 2 * n)
        throw std::runtime_error("too few quadrature nodes for panels");
    int remaining = count - 2 * n, assigned = 0;
    Grid g;
    for (int j = 0; j < n; j++) {
        int cumulative = std::lround(remaining * (cuts[j + 1] - cuts.front()) / (cuts.back() - cuts.front()));
        int nodes = 2 + cumulative - assigned;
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
Grid polar_grid(const Geometry &g, double r, int nt) {
    std::vector<double> cuts{-1., 0.};
    if (g.face_normal)
        for (double d : {g.side, g.apothem})
            cuts.push_back(-g.halfheight / std::hypot(g.halfheight, d));
    if (g.halfheight < r)
        cuts.push_back(-g.halfheight / r);
    for (double d : {g.side, g.apothem})
        if (d < r)
            cuts.push_back(-std::sqrt(std::max(0., 1 - d * d / (r * r))));
    if (!g.profile.knots.empty())
        cuts = g.profile.polar_cuts(r);
    const int nodes = g.profile.asymmetric ? nt : nt/2;
    auto half = g.face_normal ? normal_polar_panels(nt / 2, cuts) : panels(nodes, cuts, true);
    // Keep the original panel abscissae and weights. Outside the prism all
    // material Fourier coefficients vanish, for every pair of modes.
    size_t kept = 0;
    for (size_t j = 0; j < half.x.size(); ++j) {
        const double x = half.x[j];
        if (r * std::sqrt(1 - x * x) < g.radius(r*x)) {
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
Matrix project(const Matrix &full, const Basis &b) {
    Matrix part(b.ms.size());
    for (int j = 0; j < part.n; j++)
        for (int i = 0; i < part.n; i++) {
            int r = b.original[i], c = b.original[j];
            Z v = full(r, c);
            if (b.ms[i].m && b.ms[j].m)
                v += column_phase(b, j) * full(r, b.mirror[j]);
            part(i, j) = pair_norm(b, i, j) * v;
        }
    return part;
}
void expand(Matrix &full, const Matrix &part, const Basis &b) {
    for (int j = 0; j < part.n; j++)
        for (int i = 0; i < part.n; i++) {
            int r = b.original[i], c = b.original[j], rr = b.mirror[i], cc = b.mirror[j];
            Z v = part(i, j) * ((r == rr) ? 1. : std::sqrt(.5)) * ((c == cc) ? 1. : std::sqrt(.5));
            full(r, c) += v;
            if (r != rr)
                full(rr, c) += column_phase(b, i) * v;
            if (c != cc)
                full(r, cc) += column_phase(b, j) * v;
            if (r != rr && c != cc)
                full(rr, cc) += column_phase(b, i) * column_phase(b, j) * v;
        }
}
std::pair<int, int> harmonic_support(const std::vector<double> &f, int nt) {
    int begin_harmonic = 0, end_harmonic = nt;
    if (f.size() > size_t(nt)) {
        // On the partial arcs the sixth harmonic is positive. Its support
        // contains every higher harmonic of a regular hexagon.
        while (begin_harmonic < nt && f[nt + begin_harmonic] == 0.)
            ++begin_harmonic;
        while (end_harmonic > begin_harmonic && f[nt + end_harmonic - 1] == 0.)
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
#ifdef WITH_CUDA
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
        int l = ms[i].l;
        norm[i] = std::sqrt((2. * l + 1) / (2. * l * (l + 1)));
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
            "usage: ka index aspect L Nr Ntheta sector parity cpu|cuda folder stop_after_layer [fitted|midpoint]");
    double ka = std::stod(argv[1]), aspect = std::stod(argv[3]);
    const Z ri = material_index(argv[2]);
    if (ri.imag() && std::getenv("IITM_FAST_LAYERS"))
        throw std::invalid_argument("absorbing media require complex FP64 layers");
    int L = std::stoi(argv[4]), nr = std::stoi(argv[5]), nt = std::stoi(argv[6]);
    int sector = std::stoi(argv[7]), parity = std::stoi(argv[8]), stop = std::stoi(argv[11]);
    std::string backend = argv[9];
    if (!(ka > 0 && aspect > 0 && std::isfinite(ka + aspect)) || L < 1 || L > 384 || nr < 1 ||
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
    const bool midpoint = fitted && std::string(argv[12]) == "midpoint";
    if (midpoint && (face_normal || ri.imag()))
        throw std::invalid_argument("midpoint radial panels require a lossless radial column");
    if (fitted && !midpoint && std::string(argv[12]) != "fitted")
        throw std::runtime_error("unknown quadrature");
    const char *selected_shape = std::getenv("IITM_HEX_SHAPE");
    const std::string shape = selected_shape ? selected_shape : "prism";
    const bool bullet = shape == "bullet";
    if (shape != "prism" && !midpoint)
        throw std::invalid_argument("hexagonal profiles require midpoint panels");
    if (bullet && (parity != 0 || aspect < 1./std::sqrt(3.)))
        throw std::invalid_argument("bullet needs parity slot 0 and body height >= half the diameter");
    auto unique = modes(L, sector, parity);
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
    key << std::setprecision(17) << (bullet ? "IITMBUL" : shape=="droxtal" ? "IITMDRX" : face_normal ? "IITMFAC" : "IITMHEX") << (midpoint ? "3 " : (fitted ? "2 " : "1 ")) << ka << ' ' << index_token(ri) << ' ' << aspect
        << ' ' << L << ' ' << nr << ' ' << nt << ' ' << sector << ' ' << parity << ' ' << n;
    double flat = ka * std::cbrt(4 * M_PI / (3 * (std::sqrt(3.) / 2) * aspect));
    Geometry g{flat / std::sqrt(3.), flat / 2, flat * aspect / 2, ri.real(), ri.imag(), face_normal, nt};
    double rmin = std::min(g.halfheight, g.apothem);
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
        radii = panels(nr, cuts, false, midpoint);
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
    Matrix T(n);
    int done = 0;
    fs::path file = dir / (id + ".bin"), temp = dir / (id + ".tmp");
    if (fs::exists(file)) {
        std::ifstream in(file, std::ios::binary);
        std::string header, s;
        std::getline(in, header);
        std::getline(in, s);
        done = std::stoi(s);
        if (header != key.str() || done < 0 || done > nr ||
            !in.read(reinterpret_cast<char *>(T.a.data()), T.a.size() * sizeof(Z)) || in.peek() != EOF)
            throw std::runtime_error("incompatible or incomplete checkpoint " + file.string());
    } else {
        std::vector<std::array<Z, 2>> core(L + 1);
        for (int l = 1; l <= L; ++l)
            for (int pol = 0; pol < 2; ++pol)
                core[l][pol] = mie(l, pol, rmin, ri);
        for (int i = 0; i < n; i++)
            T(i, i) = core[ms[i].l][ms[i].pol];
    }
    bool split = (sector == 0 || sector == 3) && !std::getenv("IITM_FULL_SECTORS");
    auto first = basis(ms, split ? 1 : 0, bullet ? 2 : 1), second = split ? basis(ms, -1, bullet ? 2 : 1) : Basis{};
    Matrix plus(split ? project(T, first) : Matrix(0)), minus(split ? project(T, second) : Matrix(0));
    if (split)
        std::vector<Z>().swap(T.a);
    const bool standing = backend == "cpu" && std::getenv("IITM_FAST_LAYERS") &&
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
        if (has_work)
            done = restore_standing(work_file, work_key, done, std::min(nr, stop), T, first_chart);
    }
    // A second FP64 matrix is required for interleaved mirror blocks. Bound
    // this extra allocation; larger mirror pairs use the host-backed path.
    const bool resident = !std::getenv("IITM_CUDA_HOST_MATRIX") &&
                          (!split || std::max(plus.n, minus.n) <= 4096);
#ifdef WITH_CUDA
    // Lossless radial layers can march in a real chart that stays on the device.
    const char *chart_option = std::getenv("IITM_CUDA_CHART");
    bool chart_mode = device_angles && chart_option && std::string(chart_option) == "1" &&
                      !std::getenv("IITM_CUDA_CHART_OFF") && !face_normal && !ri.imag() &&
                      !std::getenv("IITM_FULL_Q") && !std::getenv("IITM_COMPLEX_ACTION");
    if (bullet && backend=="cuda" && !chart_mode)
        throw std::invalid_argument("CUDA bullet requires fast chart layers");
    const bool require_chart = bullet || (std::getenv("IITM_CHART_REQUIRED") && chart_mode);
    const int chart_ortho = std::getenv("IITM_CHART_ORTHO") ? std::stoi(std::getenv("IITM_CHART_ORTHO")) : 4;
    if (chart_ortho < 1)
        throw std::invalid_argument("IITM_CHART_ORTHO must be positive");
    DeviceChart charts[2];
    charts[1].part = 1;
    // A chart file continues the march when it belongs to this exact T checkpoint.
    auto chart_key = [&](int part) {
        const auto stamp = fs::exists(file) ? fs::last_write_time(file).time_since_epoch().count() : 0;
        return "IITMCH1 " + std::to_string(part) + " " + key.str() + " " + std::to_string(done) + " " +
               std::to_string(stamp);
    };
    auto chart_file = [&](int part) { return dir / (id + ".chart" + std::to_string(part)); };
    bool restored = false;
    if (chart_mode && done > 0 && done < std::min(nr, stop)) {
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
        if (fitted)
            theta = polar_grid(g, radii.x[rad], nt);
#ifdef WITH_CUDA
        if (device_angles) {
            tab.half = int(theta.x.size()) / 2;
            if (fitted || rad == done)
                cuda_prepare_angular(theta.x, L, sector, int(unique.size()), rad == done);
        } else
#endif
        if (fitted) {
            tab = angular(unique, theta);
            if (bullet) {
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
#ifdef WITH_CUDA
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
                        chart.layer(b, g, f, tab.half, radii.x[rad], radii.w[rad], !weights_sent, chart_ortho);
                    } catch (const std::runtime_error &e) {
                        if (require_chart || std::string(e.what()).find("chart Gram") == std::string::npos)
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
                    if (checkpoint) {
                        chart.finish(part, b);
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
        } else
#endif
        if (split) {
            advance(plus, first, first_chart);
            advance(minus, second, second_chart);
        } else
            advance(T, first, first_chart);
        if (checkpoint && !save_work) {
            if (split) {
                T = Matrix(n);
                expand(T, plus, first);
                expand(T, minus, second);
            }
            std::ofstream out(temp, std::ios::binary);
            out << key.str() << '\n' << rad + 1 << '\n';
            out.write(reinterpret_cast<const char *>(T.a.data()), T.a.size() * sizeof(Z));
            out.close();
            if (!out)
                throw std::runtime_error("checkpoint write failed");
            fs::rename(temp, file);
#ifdef WITH_CUDA
            if (chart_mode && rad + 1 == std::min(nr, stop) && rad + 1 < nr) {
                done = rad + 1;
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
            if (split)
                std::vector<Z>().swap(T.a);
        }
        std::cout << id << " layer " << rad + 1 << "/" << nr << " seconds "
                  << std::chrono::duration<double>(Clock::now() - tic).count() << std::endl;
    }
    return 0;
} catch (const std::exception &e) {
    std::cerr << e.what() << std::endl;
    return 1;
}
