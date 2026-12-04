#pragma once
#include "special.hpp"

// FP64 Johnson layer update shared by the analytic prism and mesh integrals.
template <class Rows>
void dense_layer(Matrix &T, const std::vector<Mode> &ms, const std::vector<Wave> &waves, bool gpu,
                 Rows rows) {
    const int n = T.n, k = ms.back().offset + ms.back().components();
    const Z I(0, 1);
    Matrix q(k);
    {
        Matrix den(k);
        rows([&](int i, int j, Z tangential, Z radial) {
            const auto row = ms[i], col = ms[j];
            for (int h = 0; h < row.components(); h++)
                for (int b = 0; b < col.components(); b++) {
                    Z v = (h == 0 ? tangential : radial);
                    q(row.offset + h, col.offset + b) = (h == b ? v : Z{});
                    den(row.offset + h, col.offset + b) = Z(i == j && h == b) - v * waves[j].g[h][b];
                }
        });
        solve(den, q, gpu); // q=(1-dr*U*G)^(-1) dr*U. G is applied in 1x1 / 2x2 blocks above.
    }
    Matrix jj(n), jh(n), hj(n), hh(n);
#pragma omp parallel for schedule(static)
    for (int j = 0; j < n; j++)
        for (int i = 0; i < n; i++) {
            const auto &a = waves[i];
            const auto &b = waves[j];
            Z vjj = 0, vjh = 0, vhj = 0, vhh = 0;
            for (int h = 0; h < ms[i].components(); h++)
                for (int z = 0; z < ms[j].components(); z++) {
                    Z v = I * q(ms[i].offset + h, ms[j].offset + z);
                    vjj += a.j[h] * v * b.j[z];
                    vjh += a.j[h] * v * b.h[z];
                    vhj += a.h[h] * v * b.j[z];
                    vhh += a.h[h] * v * b.h[z];
                }
            jj(i, j) = vjj;
            jh(i, j) = vjh + Z(i == j);
            hj(i, j) = vhj + Z(i == j);
            hh(i, j) = vhh;
        }
    std::vector<Z>().swap(q.a);
#ifdef WITH_CUDA
    if (gpu) {
        cuda_update(T, hh, jh, hj, jj);
        return;
    }
#endif
    Matrix den(n);
    for (int i = 0; i < n; i++)
        den(i, i) = 1.;
    product(T, hh, den, -1., 1.);
    std::vector<Z>().swap(hh.a);
    solve(den, T, gpu);
    product(jh, T, den, 1., 0.);
    product(den, hj, jj, 1., 1.);
    T.a.swap(jj.a);
}
