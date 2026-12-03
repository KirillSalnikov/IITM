#pragma once
#include <complex>
#include <vector>
using Z = std::complex<double>;
struct Matrix {
    int n;
    std::vector<Z> a;
    explicit Matrix(int n) : Matrix(n, n) {}
    Matrix(int rows, int columns) : n(rows), a(size_t(rows) * columns) {}
    int columns() const { return n ? int(a.size() / n) : 0; }
    Z &operator()(int i, int j) { return a[size_t(j) * n + i]; }
    Z operator()(int i, int j) const { return a[size_t(j) * n + i]; }
};
// CPU tensors use column-major FP64. The GPU backend uses the same layout.
void solve(Matrix &a, Matrix &rhs, bool gpu);
void product(const Matrix &a, const Matrix &b, Matrix &dst, Z alpha, Z beta);
#ifdef WITH_CUDA
void cuda_update(Matrix &T, const Matrix &hh, const Matrix &jh, const Matrix &hj, const Matrix &jj);
#endif
