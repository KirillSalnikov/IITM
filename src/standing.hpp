// Lossless invariant imbedding in the real standing-wave basis.
// Included after material_rows(), since material assembly is shared with the
// outgoing-wave solver. All transposes below are ordinary transposes.
#ifdef SCIPY_BLAS
#define dgemm_ scipy_dgemm_
#define dgetrf_ scipy_dgetrf_
#define dgetrs_ scipy_dgetrs_
#endif
extern "C" void dgemm_(const char *, const char *, const int *, const int *, const int *, const double *,
                       const double *, const int *, const double *, const int *, const double *, double *,
                       const int *);
extern "C" void dgetrf_(const int *, const int *, double *, const int *, int *, int *);
extern "C" void dgetrs_(const char *, const int *, const int *, const double *, const int *, const int *,
                         double *, const int *, int *);
struct RealArray {
    int rows = 0, cols = 0;
    std::vector<double> data;
    RealArray() = default;
    RealArray(int m, int n) : rows(m), cols(n), data(size_t(m) * n) {}
    double &operator()(int i, int j) { return data[size_t(j) * rows + i]; }
    double operator()(int i, int j) const { return data[size_t(j) * rows + i]; }
};
inline void real_product(const RealArray &a, const RealArray &b, RealArray &c, double beta = 0.) {
    if (!a.rows || !b.cols || !a.cols)
        return;
    const double one = 1.;
    dgemm_("N", "N", &a.rows, &b.cols, &a.cols, &one, a.data.data(), &a.rows, b.data.data(), &b.rows, &beta,
           c.data.data(), &c.rows);
}
struct StandingBlock {
    RealArray regular, irregular;
    std::vector<double> scale;
    static Z phase(int pol) { return pol ? Z(0, 1) : Z(1, 0); }
    void start(const Matrix &t, const Basis &b, const std::vector<Wave> &waves) {
        int n = t.n;
        scale.resize(n);
        // A mixed-precision checkpoint can have a small lossless-unitarity
        // defect. A one-phase real basis would discard part of its field,
        // amplified near a standing-wave pole. Check each incoming column.
        double defect = 0.;
#pragma omp parallel for reduction(max : defect) schedule(static)
        for (int j = 0; j < n; ++j) {
            double power = 0.;
            for (int i = 0; i < n; ++i)
                power += std::norm(t(i, j));
            defect = std::max(defect, std::abs(power + t(j, j).real()) / (1. + power));
        }
        const bool complex_basis = defect > 2e-12 || std::getenv("IITM_COMPLEX_STANDING");
        const int columns = complex_basis ? 2 * n : n;
        regular = RealArray(n, columns);
        irregular = RealArray(n, columns);
        for (int i = 0; i < n; i++)
            scale[i] =
                std::ldexp(1., std::ilogb(std::max({1., std::abs(waves[i].h[0]), std::abs(waves[i].h[1])})));
        // A common complex phase chooses a real basis of regular solutions.
        // Left/right power-of-two scaling balances the evanescent modes.
        const Z chart(1., .375);
#pragma omp parallel for schedule(static)
        for (int j = 0; j < n; j++)
            for (int i = 0; i < n; i++) {
                Z z = std::conj(phase(b.ms[i].pol)) * t(i, j) * phase(b.ms[j].pol);
                if (complex_basis) {
                    // A=I+T, B=iT gives A+iB=I for any incoming matrix.
                    // Store the two real RHS panels side by side for real BLAS.
                    regular(i, j) = double(i == j) + (z.real() / scale[i]) * scale[j];
                    regular(i, n + j) = (z.imag() / scale[i]) * scale[j];
                    irregular(i, j) = (-z.imag() * scale[i]) * scale[j];
                    irregular(i, n + j) = (z.real() * scale[i]) * scale[j];
                } else {
                    z *= chart;
                    regular(i, j) = double(i == j) + (z.real() / scale[i]) * scale[j];
                    irregular(i, j) = (-z.imag() * scale[i]) * scale[j];
                }
            }
    }
    void finish(Matrix &t, const Basis &b) {
        if (scale.empty())
            return;
        int n = t.n;
        Matrix den(n), rhs(n);
#pragma omp parallel for schedule(static)
        for (int j = 0; j < n; j++)
            for (int i = 0; i < n; i++) {
                const Z a(regular(i, j), regular.cols == n ? 0. : regular(i, n + j));
                const Z bcoef(irregular(i, j), irregular.cols == n ? 0. : irregular(i, n + j));
                const Z ib(-bcoef.imag(), bcoef.real());
                den(j, i) = a + (ib / scale[i]) / scale[i];
                rhs(j, i) = -ib;
            }
        regular = RealArray();
        irregular = RealArray();
        solve(den, rhs, false);
        t.a.resize(size_t(n) * n);
#pragma omp parallel for schedule(static)
        for (int j = 0; j < n; j++)
            for (int i = 0; i < n; i++)
                t(i, j) =
                    (phase(b.ms[i].pol) * rhs(j, i) * std::conj(phase(b.ms[j].pol)) / scale[i]) / scale[j];
        scale.clear();
    }
    void advance(Matrix &t, const Basis &b, const Geometry &g, const Grid &theta, const Angular &a,
                 int L, double r, double dr) {
        const auto &ms = b.ms;
        int n = t.n;
        auto waves = modal_waves(ms, r);
        std::vector<double> norm(n);
        std::vector<int> electric, position(n, -1);
        for (int i = 0; i < n; i++) {
            int l = ms[i].l;
            norm[i] = std::sqrt((2. * l + 1) / (2. * l * (l + 1)));
            if (ms[i].pol) {
                position[i] = electric.size();
                electric.push_back(i);
            }
        }
        if (scale.empty()) {
            start(t, b, waves);
            std::vector<Z>().swap(t.a);
        }
        int q = electric.size();
        auto f = fourier(g, r, theta, L);
        RealArray vt(n, n), vr(q, q);
        material_rows(
            b, a, f, norm, g, r, dr, 0, n,
            [&](int i, int j, Z tangential, Z radial) {
                double v =
                    ms[i].pol == ms[j].pol ? tangential.real() : ((ms[i].pol ? 1. : -1.) * tangential.imag());
                vt(i, j) = vt(j, i) = v;
                if (ms[i].pol && ms[j].pol)
                    vr(position[i], position[j]) = vr(position[j], position[i]) = radial.real();
            },
            true);
        std::vector<double> c(q);
        for (int a = 0; a < q; a++) {
            const auto &w = waves[electric[a]];
            c[a] = .5 * (w.j[0] * w.h[1].imag() - w.h[0].imag() * w.j[1]);
        }
        RealArray den(q, q), coupling(n, q);
        std::vector<int> piv(q);
        if (q) {
            RealArray cnn(q, q);
#pragma omp parallel for schedule(static)
            for (int j = 0; j < q; j++) {
                for (int i = 0; i < n; i++)
                    coupling(i, j) = vt(i, electric[j]) * c[j];
                for (int i = 0; i < q; i++)
                    cnn(i, j) = c[i] * coupling(electric[i], j);
            }
            real_product(vr, cnn, den);
            for (int i = 0; i < q; i++)
                den(i, i) += 1;
            int info = 0;
            dgetrf_(&q, &q, den.data.data(), &q, piv.data(), &info);
            if (info)
                throw std::runtime_error("standing radial factorization failed");
        }
        // Independent incident columns share the same shell and radial factors.
        const char *setting = std::getenv("IITM_RHS_TILE");
        const int tile = setting ? std::stoi(setting) : (n > 8192 ? 512 : regular.cols);
        if (tile < 1)
            throw std::invalid_argument("IITM_RHS_TILE must be positive");
        for (int first = 0; first < regular.cols; ) {
            int columns = std::min(tile, regular.cols - first);
            RealArray ft(n, columns), fr(q, columns), xt(n, columns), xr(q, columns);
#pragma omp parallel for schedule(static)
            for (int j = 0; j < columns; j++)
                for (int i = 0; i < n; i++) {
                    const auto &w = waves[i];
                    double p = regular(i, first + j), v = irregular(i, first + j);
                    ft(i, j) = (w.j[0] * scale[i]) * p + (w.h[0].imag() / scale[i]) * v;
                    if (ms[i].pol)
                        fr(position[i], j) = (w.j[1] * scale[i]) * p + (w.h[1].imag() / scale[i]) * v;
                }
            real_product(vt, ft, xt);
            if (q) {
#pragma omp parallel for schedule(static)
                for (int j = 0; j < columns; j++)
                    for (int i = 0; i < q; i++)
                        fr(i, j) -= c[i] * xt(electric[i], j);
                real_product(vr, fr, xr);
                int info = 0;
                dgetrs_("N", &q, &columns, den.data.data(), &q, piv.data(), xr.data.data(), &q, &info);
                if (info)
                    throw std::runtime_error("standing radial solve failed");
                real_product(coupling, xr, xt, 1.);
            }
#pragma omp parallel for schedule(static)
            for (int j = 0; j < columns; j++)
                for (int i = 0; i < n; i++) {
                    const auto &w = waves[i];
                    double x = xt(i, j), y = ms[i].pol ? xr(position[i], j) : 0.;
                    regular(i, first + j) += (w.h[0].imag() * x + w.h[1].imag() * y) / scale[i];
                    irregular(i, first + j) -= (w.j[0] * x + w.j[1] * y) * scale[i];
                }
            first += columns;
        }
    }
};
