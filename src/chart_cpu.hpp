#pragma once
// CPU implementation of the lossless chart used by projected CUDA packets.
// Same physical row scaling, electric-first order and binary state format.
// Only the two live charts persist between layers. Angular integration and
// the optional conversion to a physical T matrix use double precision.
#ifdef SCIPY_BLAS
#define sgemm_ scipy_sgemm_
#define sgetrf_ scipy_sgetrf_
#define sgetrs_ scipy_sgetrs_
#define ssyrk_ scipy_ssyrk_
#define spotrf_ scipy_spotrf_
#define strsm_ scipy_strsm_
#endif
extern "C" {
void sgemm_(const char *,const char *,const int *,const int *,const int *,const float *,
            const float *,const int *,const float *,const int *,const float *,float *,const int *);
void sgetrf_(const int *,const int *,float *,const int *,int *,int *);
void sgetrs_(const char *,const int *,const int *,const float *,const int *,const int *,float *,const int *,int *);
void ssyrk_(const char *,const char *,const int *,const int *,const float *,const float *,const int *,
            const float *,float *,const int *);
void spotrf_(const char *,const int *,float *,const int *,int *);
void strsm_(const char *,const char *,const char *,const char *,const int *,const int *,const float *,
            const float *,const int *,float *,const int *);
}

namespace chart_backend {
using Floats = std::vector<float>;
struct Part {
    int n = 0, q = 0;
    Floats a, b;
};
inline Part parts[2];
inline void upload(int part, int n, int q, Floats &a, Floats &b, const std::vector<int> &) {
    if (q <= 0 || q > n || a.size() != size_t(n)*n || a.size() != b.size())
        throw std::runtime_error("invalid CPU chart dimensions");
    parts[part] = {n, q, std::move(a), std::move(b)};
}
inline void snapshot(int part, Floats &a, Floats &b) {
    a = parts[part].a;
    b = parts[part].b;
}
inline void condition(int n, std::vector<double> &a, std::vector<double> &b) {
    StandingBlock t;
    t.scale.assign(n, 1.);
    t.regular.rows = t.regular.cols = t.irregular.rows = t.irregular.cols = n;
    t.regular.data.swap(a);
    t.irregular.data.swap(b);
    t.orthonormalize();
    t.regular.data.swap(a);
    t.irregular.data.swap(b);
}
inline void finish(int part, Matrix &t, const Basis &basis, const std::vector<int> &order,
                   const std::vector<double> &scale) {
    auto &p = parts[part];
    const int n = p.n;
    StandingBlock back;
    back.scale = scale;
    back.regular = RealArray(n,n);
    back.irregular = RealArray(n,n);
#pragma omp parallel for schedule(static)
    for (int j=0; j<n; ++j)
        for (int d=0; d<n; ++d) {
            back.regular(order[d],j) = p.a[size_t(j)*n+d];
            back.irregular(order[d],j) = p.b[size_t(j)*n+d];
        }
    p = Part{};
    Matrix full(n,0);
    back.finish(full,basis);
    if (t.n == n) t.a.swap(full.a);
    else for (int j=0; j<t.n; ++j)
        std::copy_n(&full(0,j),t.n,&t(0,j));
}
inline constexpr float one = 1.f, zero = 0.f;
// Right preconditioning changes the basis of solutions, not the physical
// matrix. A power-of-two normalization keeps the Cholesky pivots comparable.
inline double stabilize(Part &p) {
    const int n = p.n;
    Floats gram(size_t(n)*n), factor(n);
    ssyrk_("U","T",&n,&n,&one,p.a.data(),&n,&zero,gram.data(),&n);
    ssyrk_("U","T",&n,&n,&one,p.b.data(),&n,&one,gram.data(),&n);
    for (int j=0; j<n; ++j) {
        const float d = gram[size_t(j)*n+j];
        if (!(d>0 && std::isfinite(d))) throw std::runtime_error("invalid CPU chart Gram diagonal");
        factor[j] = std::ldexp(1.f,-std::ilogb(std::sqrt(d)));
    }
#pragma omp parallel for schedule(static)
    for (int j=0; j<n; ++j) {
        const size_t k = size_t(j)*n;
        for (int i=0; i<=j; ++i) gram[k+i] *= factor[i]*factor[j];
        for (int i=0; i<n; ++i) {
            p.a[k+i] *= factor[j];
            p.b[k+i] *= factor[j];
        }
    }
    int info;
    spotrf_("U",&n,gram.data(),&n,&info);
    if (info) throw std::runtime_error("CPU chart Gram Cholesky failed");
    float lo = INFINITY, hi = 0.f;
    for (int i=0; i<n; ++i) {
        float d = gram[size_t(i)*n+i];
        if (!(d>0 && std::isfinite(d))) throw std::runtime_error("invalid CPU chart Cholesky pivot");
        lo = std::min(lo,d);
        hi = std::max(hi,d);
    }
    for (auto *x : {&p.a,&p.b})
        strsm_("R","U","N","N",&n,&n,&one,gram.data(),&n,x->data(),&n);
    return hi/lo;
}
inline void multiply(int rows, int cols, int k, const Floats &a, int lda, const Floats &b, Floats &out,
                     float beta = 0.f) {
    sgemm_("N","N",&rows,&cols,&k,&one,a.data(),&lda,b.data(),&k,&beta,out.data(),&rows);
}
inline void radial_response(int n, int q, const Floats &c, const Floats &vt, Floats &vr) {
    // Vr <- (I + Vr C Vt_ee C)^-1 Vr with pivoting, once for all incident columns.
    Floats den(size_t(q)*q), coupled(size_t(q)*q);
#pragma omp parallel for schedule(static)
    for (int j=0; j<q; ++j)
        for (int i=0; i<q; ++i)
            coupled[size_t(j)*q+i] = c[i]*vt[size_t(j)*n+i]*c[j];
    multiply(q,q,q,vr,q,coupled,den);
    for (int j=0; j<q; ++j) den[size_t(j)*q+j] += 1.f;
    std::vector<int> piv(q);
    int info;
    sgetrf_(&q,&q,den.data(),&q,piv.data(),&info);
    if (info) throw std::runtime_error("CPU chart radial LU failed");
    sgetrs_("N",&q,&q,den.data(),&q,piv.data(),vr.data(),&q,&info);
    if (info) throw std::runtime_error("CPU chart radial solve failed");
}
inline double layer(int part, const std::vector<ChartMode> &modes, const ChartLayer &lay,
                    const std::vector<double> &fourier, const Basis &basis, const std::vector<int> &order,
                    const Angular &angular, const Geometry &g, double radius, double width) {
    auto &p = parts[part];
    const int n = p.n, q = p.q;
    Basis sorted{};
    sorted.eigen = basis.eigen;
    sorted.polarizations = basis.polarizations;
    std::vector<double> norms(n);
    std::vector<int> pos(n,-1);
    Floats c(q), jt(n), yt(n), jr(q), yr(q), up(n), down(n);
    for (int i=0; i<n; ++i) {
        const auto &m = modes[i];
        sorted.ms.push_back(basis.ms[order[i]]);
        sorted.original.push_back(m.index); // The angular tables are shared by both polarizations.
        norms[i] = m.norm;
        jt[i] = m.jt; yt[i] = m.yt;
        up[i] = std::ldexp(1.f,m.shift);
        down[i] = std::ldexp(1.f,-m.shift);
        if (i<q) {
            pos[i] = i;
            c[i] = m.c; jr[i] = m.jr; yr[i] = m.yr;
        }
    }
#pragma omp parallel for schedule(static)
    for (int j=0; j<n; ++j)
        for (int i=0; i<n; ++i) {
            p.a[size_t(j)*n+i] *= up[i];
            p.b[size_t(j)*n+i] *= down[i];
        }
    const double ratio = lay.orthonormalize ? stabilize(p) : 0.;
    Floats vt(size_t(n)*n), vr(size_t(q)*q);
    {
        RealArray tangential(n,n), radial(q,q);
        grouped_material(sorted,angular,fourier,norms,pos,g,radius,width,tangential,radial);
#pragma omp parallel for schedule(static)
        for (size_t i=0; i<vt.size(); ++i) vt[i] = float(tangential.data[i]);
#pragma omp parallel for schedule(static)
        for (size_t i=0; i<vr.size(); ++i) vr[i] = float(radial.data[i]);
    }
    radial_response(n,q,c,vt,vr);
    const char *tile = std::getenv("IITM_RHS_TILE");
    const int block = std::min(n,tile ? std::stoi(tile) : 1024);
    if (block<1) throw std::invalid_argument("positive IITM_RHS_TILE required");
    Floats ft(size_t(n)*block), xt(ft.size()), fr(size_t(q)*block), xr(fr.size());
    for (int first=0; first<n; first+=block) {
        const int cols = std::min(n-first,block);
#pragma omp parallel for schedule(static)
        for (int j=0; j<cols; ++j) {
            const size_t k = size_t(first+j)*n;
            for (int i=0; i<n; ++i)
                ft[size_t(j)*n+i] = jt[i]*p.a[k+i]+yt[i]*p.b[k+i];
            for (int i=0; i<q; ++i)
                fr[size_t(j)*q+i] = jr[i]*p.a[k+i]+yr[i]*p.b[k+i];
        }
        multiply(n,cols,n,vt,n,ft,xt);
#pragma omp parallel for schedule(static)
        for (int j=0; j<cols; ++j)
            for (int i=0; i<q; ++i)
                fr[size_t(j)*q+i] -= c[i]*xt[size_t(j)*n+i];
        multiply(q,cols,q,vr,q,fr,xr);
#pragma omp parallel for schedule(static)
        for (int j=0; j<cols; ++j)
            for (int i=0; i<q; ++i)
                fr[size_t(j)*q+i] = c[i]*xr[size_t(j)*q+i];
        multiply(n,cols,q,vt,n,fr,xt,1.f);
        int invalid = 0;
#pragma omp parallel for schedule(static) reduction(|:invalid)
        for (int j=0; j<cols; ++j) {
            const size_t k = size_t(first+j)*n;
            for (int i=0; i<n; ++i) {
                const float x = xt[size_t(j)*n+i];
                p.a[k+i] += yt[i]*x+(i<q ? yr[i]*xr[size_t(j)*q+i] : 0.f);
                p.b[k+i] -= jt[i]*x+(i<q ? jr[i]*xr[size_t(j)*q+i] : 0.f);
                invalid |= !std::isfinite(p.a[k+i]) || !std::isfinite(p.b[k+i]);
            }
        }
        if (invalid) throw std::runtime_error("nonfinite CPU chart update");
    }
    return ratio;
}
} // namespace chart_backend
