#pragma once
#include "special.hpp"

// U maps the continuous auxiliary field F=E+nn^T P to polarization P.
// contact is the projection of nn^T - e_r e_r^T over the entire sphere.
inline void interface_action(Matrix &T, const std::vector<Mode> &ms, const std::vector<Wave> &waves,
                             const Matrix &U, const Matrix &contact, double weight, bool gpu) {
    const int n = T.n, k = U.n;
    Matrix den(k), rhs(k, n), vh(k, n), feedback(k, n);
    product(U, contact, den, -1., 0.);
    const Z I(0, 1);
#pragma omp parallel for schedule(static)
    for (int j = 0; j < n; j++) {
        const auto m = ms[j];
        const auto &w = waves[j];
        for (int i = 0; i < k; i++)
            for (int a = 0; a < m.components(); a++) {
                const Z v = weight * U(i, m.offset + a);
                rhs(i, j) += v * w.j[a];
                vh(i, j) += v * w.h[a];
                for (int b = 0; b < m.components(); b++)
                    den(i, m.offset + b) -= v * w.g[a][b];
            }
    }
    product(vh, T, feedback, 1., 0.);
#pragma omp parallel for schedule(static)
    for (int j = 0; j < n; j++)
        for (int i = 0; i < k; i++) {
            const Z f = feedback(i, j);
            rhs(i, j) += f;
            for (int b = 0; b < ms[j].components(); b++)
                den(i, ms[j].offset + b) -= I * f * waves[j].h[b];
        }
    for (int i = 0; i < k; i++)
        den(i, i) += 1.;
    solve(den, rhs, gpu);
    Matrix out(n), next(n);
#pragma omp parallel for schedule(static)
    for (int j = 0; j < n; j++)
        for (int i = 0; i < n; i++) {
            Z hx = 0, jx = 0;
            for (int b = 0; b < ms[i].components(); b++) {
                const Z v = rhs(ms[i].offset + b, j);
                hx += waves[i].h[b] * v;
                jx += waves[i].j[b] * v;
            }
            out(i, j) = Z(i == j) + I * hx;
            next(i, j) = I * jx;
        }
    product(T, out, next, 1., 1.);
    T.a.swap(next.a);
}
