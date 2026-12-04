#include "dense.hpp"
#include <stdexcept>
#include <string>
#ifdef SCIPY_BLAS
#define zgesv_ scipy_zgesv_
#define zgemm_ scipy_zgemm_
#endif
extern "C" void zgesv_(const int *, const int *, Z *, const int *, int *, Z *, const int *, int *);
extern "C" void zgemm_(const char *, const char *, const int *, const int *, const int *, const Z *,
                       const Z *, const int *, const Z *, const int *, const Z *, Z *, const int *);
#ifdef WITH_CUDA
void cuda_solve(Matrix &, Matrix &);

#endif
void solve(Matrix &a, Matrix &rhs, bool gpu) {
    if (a.columns() != a.n || rhs.n != a.n)
        throw std::invalid_argument("LU and right-hand side dimensions differ");
    if (gpu) {
#ifdef WITH_CUDA
        cuda_solve(a, rhs);
        return;
#else
        throw std::runtime_error("build with CUDA=1");
#endif
    }
    int n = a.n, columns = rhs.columns(), info;
    std::vector<int> piv(n);
    zgesv_(&n, &columns, a.a.data(), &n, piv.data(), rhs.a.data(), &n, &info);
    if (info)
        throw std::runtime_error("LAPACK zgesv info=" + std::to_string(info));
}
void product(const Matrix &a, const Matrix &b, Matrix &dst, Z alpha, Z beta) {
    if (a.columns() != b.n || dst.n != a.n || dst.columns() != b.columns())
        throw std::invalid_argument("matrix product dimensions differ");
    int rows = a.n, inner = b.n, columns = b.columns();
    zgemm_("N", "N", &rows, &columns, &inner, &alpha, a.a.data(), &rows, b.a.data(), &inner, &beta,
           dst.a.data(), &rows);
}
