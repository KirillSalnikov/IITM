#include "dense.hpp"
#include <cublas_v2.h>
#include <cuda_runtime.h>
#include <cusolverDn.h>
#include <stdexcept>
#include <string>
namespace {
using C = cuDoubleComplex;
static_assert(sizeof(C) == sizeof(Z), "FP64 complex ABI");
#define CHECK(x)                                                                                             \
    do {                                                                                                     \
        int status = int(x);                                                                                 \
        if (status)                                                                                          \
            throw std::runtime_error(std::string(#x) + " failed: " + std::to_string(status));                \
    } while (0)
template <class T> struct Buffer {
    T *p = nullptr;
    size_t cap = 0;
    ~Buffer() { cudaFree(p); }
    void reserve(size_t n) {
        if (n <= cap)
            return;
        CHECK(cudaFree(p));
        p = nullptr;
        cap = 0;
        CHECK(cudaMalloc(reinterpret_cast<void **>(&p), n * sizeof(T)));
        cap = n;
    }
};
struct Device {
    cublasHandle_t blas;
    cusolverDnHandle_t solver;
    Buffer<C> a, b, c, work;
    Buffer<int> piv, info;
    Device() {
        CHECK(cublasCreate(&blas));
        CHECK(cusolverDnCreate(&solver));
        info.reserve(1);
    }
    ~Device() {
        cusolverDnDestroy(solver);
        cublasDestroy(blas);
    }
    void upload(Buffer<C> &dev, const Matrix &mat) {
        dev.reserve(mat.a.size());
        CHECK(cudaMemcpy(dev.p, mat.a.data(), mat.a.size() * sizeof(C), cudaMemcpyHostToDevice));
    }
    void download(Matrix &mat, const Buffer<C> &dev) {
        CHECK(cudaMemcpy(mat.a.data(), dev.p, mat.a.size() * sizeof(C), cudaMemcpyDeviceToHost));
    }
    void check_info() {
        int v;
        CHECK(cudaMemcpy(&v, info.p, sizeof(v), cudaMemcpyDeviceToHost));
        if (v)
            throw std::runtime_error("CUDA LU info=" + std::to_string(v));
    }
};
Device &device() {
    static Device d;
    return d;
}
} // namespace
namespace {
void factor_solve(Device &d, Buffer<C> &den, Buffer<C> &rhs, int n) {
    int work = 0;
    d.piv.reserve(n);
    CHECK(cusolverDnZgetrf_bufferSize(d.solver, n, n, den.p, n, &work));
    d.work.reserve(work);
    CHECK(cusolverDnZgetrf(d.solver, n, n, den.p, n, d.work.p, d.piv.p, d.info.p));
    d.check_info();
    CHECK(cusolverDnZgetrs(d.solver, CUBLAS_OP_N, n, n, den.p, n, d.piv.p, rhs.p, n, d.info.p));
    d.check_info();
}
void multiply(Device &d, int n, const Buffer<C> &a, const Buffer<C> &b, Buffer<C> &c, double alpha,
              double beta) {
    C x = make_cuDoubleComplex(alpha, 0), y = make_cuDoubleComplex(beta, 0);
    CHECK(cublasZgemm(d.blas, CUBLAS_OP_N, CUBLAS_OP_N, n, n, n, &x, a.p, n, b.p, n, &y, c.p, n));
}
__global__ void identity(C *out, int n) {
    for (size_t i = blockDim.x * blockIdx.x + threadIdx.x; i < size_t(n) * n;
         i += size_t(blockDim.x) * gridDim.x)
        out[i] = make_cuDoubleComplex((i % (n + 1)) == 0 ? 1. : 0., 0.);
}
} // namespace
void cuda_solve(Matrix &a, Matrix &rhs) {
    auto &d = device();
    d.upload(d.a, a);
    d.upload(d.b, rhs);
    factor_solve(d, d.a, d.b, a.n);
    d.download(rhs, d.b);
}
// Keep the second solve and its three products on the device. Only three
// matrix buffers are needed: each dead factor is reused for the next input.
void cuda_update(Matrix &T, const Matrix &hh, const Matrix &jh, const Matrix &hj, const Matrix &jj) {
    auto &d = device();
    int n = T.n;
    d.upload(d.a, T);
    d.upload(d.b, hh);
    d.c.reserve(T.a.size());
    identity<<<256, 256>>>(d.c.p, n);
    CHECK(cudaGetLastError());
    multiply(d, n, d.a, d.b, d.c, -1., 1.);
    factor_solve(d, d.c, d.a, n);
    d.upload(d.b, jh);
    multiply(d, n, d.b, d.a, d.c, 1., 0.);
    d.upload(d.a, hj);
    d.upload(d.b, jj);
    multiply(d, n, d.c, d.a, d.b, 1., 1.);
    d.download(T, d.b);
}

#include "fast_cuda.hpp"
#include <cstdlib>
namespace {
using F = cuFloatComplex;
__device__ F fc(float x, float y = 0) { return make_cuFloatComplex(x, y); }
__device__ F add(F x, F y) { return cuCaddf(x, y); }
__device__ F sub(F x, F y) { return cuCsubf(x, y); }
__device__ F mul(F x, F y) { return cuCmulf(x, y); }
__device__ F times_i(F x) { return fc(-x.y, x.x); }
__device__ double warp_sum(double x) {
    for (int delta = 16; delta; delta /= 2)
        x += __shfl_down_sync(0xffffffffu, x, delta);
    return x;
}
__device__ void store_pair(int i, int j, const ShellMode &a, const ShellMode &b, int k, F v0, F v1,
                           F *den, F *rhs, F *vh) {
    for (int h = 0; h <= a.pol; h++) {
        F v = h ? v1 : v0;
        int row = a.off + h;
        rhs[row + k * j] = h <= b.pol ? mul(v, fc(b.j[h])) : fc(0);
        vh[row + k * j] = h <= b.pol ? mul(v, fc(b.hr[h], b.hi[h])) : fc(0);
        for (int c = 0; c <= b.pol; c++)
            den[row + k * (b.off + c)] =
                sub(fc(i == j && h == c), mul(v, fc(b.gr[2 * h + c], b.gi[2 * h + c])));
    }
}
__global__ void assemble(const ShellMode *modes, int n, int k, int eigen, const double *pi, const double *tau,
                         const double *ang, const double *f, int nt, double material, double inv_eps, F *den,
                         F *rhs, F *vh) {
    // For real material the tangential coupling is Hermitian and the
    // radial coupling is real symmetric, also in the mirror eigenbasis.
    const size_t pair = (size_t(blockIdx.x) * blockDim.x + threadIdx.x) / 32;
    if (pair >= size_t(n) * (n + 1) / 2)
        return;
    const int lane = threadIdx.x % 32;
    const int j = int(sqrt(2. * double(pair) + .25) - .5);
    const int i = int(pair - size_t(j) * (j + 1) / 2);
    const auto &a = modes[i], &b = modes[j];
    double tang = 0, rad = 0;
    int terms = (eigen && a.m && b.m) ? 2 : 1;
    for (int u = 0; u < terms; u++) {
        const double *weight = f + (abs(u ? a.m + b.m : a.m - b.m) / 6) * nt;
        int ia = a.index * nt, ib = (u ? b.mirror : b.index) * nt;
        double v = 0, w = 0;
        for (int q = lane; q < nt; q += 32) {
            double pp = pi[ia + q], tt = tau[ia + q];
            v += weight[q] *
                 (a.pol == b.pol ? pp * pi[ib + q] + tt * tau[ib + q] : pp * tau[ib + q] + tt * pi[ib + q]);
            if (a.pol && b.pol)
                w += weight[q] * ang[ia + q] * ang[ib + q];
        }
        double sign = u ? (b.pol ? -eigen : eigen) : 1.;
        tang += sign * v;
        rad += sign * w;
    }
    tang = warp_sum(tang);
    rad = warp_sum(rad);
    if (lane)
        return;
    double factor = material * a.norm * b.norm;
    if (eigen && ((a.m == 0) != (b.m == 0)))
        factor *= 1.4142135623730950488;
    F v0 = a.pol == b.pol ? fc(factor * tang) : fc(0, (a.pol ? 1 : -1) * factor * tang);
    F v1 = fc(factor * rad * a.angular_momentum * b.angular_momentum * inv_eps);
    store_pair(i, j, a, b, k, v0, v1, den, rhs, vh);
    if (i != j)
        store_pair(j, i, b, a, k, cuConjf(v0), v1, den, rhs, vh);
}
__global__ void scaled_input(const C *input, F *out, const ShellMode *modes, int n) {
    int ij = blockIdx.x * blockDim.x + threadIdx.x;
    if (ij >= n * n)
        return;
    double s = modes[ij % n].scale, ss = modes[ij / n].scale;
    out[ij] = fc(input[ij].x * s * ss, input[ij].y * s * ss);
}
__global__ void dress(F *den, F *rhs, const F *feedback, const ShellMode *modes, int k, int n) {
    int ij = blockIdx.x * blockDim.x + threadIdx.x;
    if (ij >= k * n)
        return;
    int row = ij % k, j = ij / k;
    const auto &m = modes[j];
    F v = feedback[ij];
    rhs[ij] = add(rhs[ij], v);
    for (int c = 0; c <= m.pol; c++) {
        int id = row + k * (m.off + c);
        den[id] = sub(den[id], times_i(mul(v, fc(m.hr[c], m.hi[c]))));
    }
}
__global__ void contract(const F *x, F *hj, F *jj, const ShellMode *modes, int k, int n) {
    int ij = blockIdx.x * blockDim.x + threadIdx.x;
    if (ij >= n * n)
        return;
    int i = ij % n, j = ij / n;
    const auto &m = modes[i];
    F hv = fc(0), jv = fc(0);
    for (int h = 0; h <= m.pol; h++) {
        F z = x[m.off + h + k * j];
        hv = add(hv, mul(fc(m.hr[h], m.hi[h]), z));
        jv = add(jv, mul(fc(m.j[h]), z));
    }
    hj[ij] = times_i(hv);
    jj[ij] = times_i(jv);
}
__global__ void accumulate(C *output, const F *delta, const ShellMode *modes, int n) {
    int ij = blockIdx.x * blockDim.x + threadIdx.x;
    if (ij >= n * n)
        return;
    double inv = (1. / modes[ij % n].scale) / modes[ij / n].scale;
    output[ij].x += delta[ij].x * inv;
    output[ij].y += delta[ij].y * inv;
}
template <class T> void upload_array(Buffer<T> &b, const std::vector<T> &v) {
    b.reserve(v.size());
    CHECK(cudaMemcpy(b.p, v.data(), v.size() * sizeof(T), cudaMemcpyHostToDevice));
}
struct ShellStorage {
    Buffer<ShellMode> modes;
    Buffer<double> pi, tau, angular, f;
    Buffer<F> den, rhs, vh, feedback, t, work;
    void gemm(int m, int n, int k, const F *a, const F *b, F *c, float beta) {
        F x = make_cuFloatComplex(1, 0), y = make_cuFloatComplex(beta, 0);
        CHECK(cublasCgemm(device().blas, CUBLAS_OP_N, CUBLAS_OP_N, m, n, k, &x, a, m, b, k, &y, c, m));
    }
};
} // namespace
void cuda_shell_action(Matrix &t, const std::vector<ShellMode> &modes, int k, int eigen,
                       const std::vector<double> &pi, const std::vector<double> &tau,
                       const std::vector<double> &angular, const std::vector<double> &f, int nt,
                       double material, double inv_eps) {
    static ShellStorage s;
    auto &d = device();
    int n = t.n;
    upload_array(s.modes, modes);
    upload_array(s.pi, pi);
    upload_array(s.tau, tau);
    upload_array(s.angular, angular);
    upload_array(s.f, f);
    s.den.reserve(size_t(k) * k);
    s.rhs.reserve(size_t(k) * n);
    s.vh.reserve(size_t(k) * n);
    s.feedback.reserve(size_t(k) * n);
    s.t.reserve(size_t(n) * n);
    d.upload(d.a, t);
    scaled_input<<<(n * n + 255) / 256, 256>>>(d.a.p, s.t.p, s.modes.p, n);
    assemble<<<(size_t(n) * (n + 1) / 2 + 3) / 4, 128>>>(s.modes.p, n, k, eigen, s.pi.p, s.tau.p, s.angular.p, s.f.p, nt,
                                       material, inv_eps, s.den.p, s.rhs.p, s.vh.p);
    CHECK(cudaGetLastError());
    s.gemm(k, n, n, s.vh.p, s.t.p, s.feedback.p, 0);
    dress<<<(k * n + 255) / 256, 256>>>(s.den.p, s.rhs.p, s.feedback.p, s.modes.p, k, n);
    int lwork = 0;
    d.piv.reserve(k);
    CHECK(cusolverDnCgetrf_bufferSize(d.solver, k, k, s.den.p, k, &lwork));
    s.work.reserve(lwork);
    CHECK(cusolverDnCgetrf(d.solver, k, k, s.den.p, k, s.work.p, d.piv.p, d.info.p));
    d.check_info();
    CHECK(cusolverDnCgetrs(d.solver, CUBLAS_OP_N, k, n, s.den.p, k, d.piv.p, s.rhs.p, k, d.info.p));
    d.check_info();
    contract<<<(n * n + 255) / 256, 256>>>(s.rhs.p, s.vh.p, s.feedback.p, s.modes.p, k, n);
    s.gemm(n, n, n, s.t.p, s.vh.p, s.feedback.p, 1);
    accumulate<<<(n * n + 255) / 256, 256>>>(d.a.p, s.feedback.p, s.modes.p, n);
    CHECK(cudaGetLastError());
    d.download(t, d.a);
}
