"""FP64 single-shell check for the coupled tangential and radial interpolation.

The initial shell supplies the interpolation. Each subsequent shell supplies
only the new principal submatrices and its own diagonal dispersion factors.
Fields are independent probes. No marching or SO(3) averaging in this test.
"""

import argparse
import csv
from pathlib import Path

import numpy as np
from compare import ASPECT
from vector_id import factors, interpolant
from vector_probe import degrees, gram


def weights(ell, pol, ka, r, h):
    eps = 1.3116**2
    chi = eps - 1
    x = r * ka * 0.5 * (4 * np.pi / (3 * np.sqrt(3) / 2 * ASPECT)) ** (1 / 3)
    ll = ell * (ell + 1.0)
    z = np.minimum(eps, ll / x**2)
    a = np.where(pol, (z * (4 * (1 - z) + 3 * chi) - eps) / (eps + chi * z), -1.0)
    w = np.sqrt(1 + h * h * chi * a / 12)
    d = np.sqrt(h * x * x * chi) * w
    # Spherical Wronskian in src/special.hpp and src/chart_host.hpp.
    return d, d[pol] / np.sqrt(eps), -np.sqrt(ll[pol]) / (2 * x**3)


def dense(t, r, pol, c, ft, fr):
    y = t @ ft
    a = (c[:, None] * t[np.ix_(pol, pol)]) * c
    y_r = np.linalg.solve(np.eye(len(r)) + r @ a, r @ (fr - c[:, None] * y[pol]))
    return y + t[:, pol] @ (c[:, None] * y_r), y_r


def reduced(bt, br, ht, hr, pol, c, ft, fr):
    a = hr.T @ (c[:, None] * ht[pol])
    z = bt @ (ht.T @ ft)
    w = br @ a
    y = np.linalg.solve(np.eye(len(br)) + w @ (bt @ a.T), br @ (hr.T @ fr) - w @ z)
    return ht @ (z + bt @ (a.T @ y)), hr @ y


def series(order, ka, steps, width, fractions, tol, cols=32):
    rng = np.random.default_rng(42)
    ell, m = degrees(order, 1)
    ft = rng.standard_normal((len(m), cols))
    initial = None
    for fraction in fractions:
        radius, t, r, pol, _ = gram(order, steps, fraction)
        if initial is None:
            initial = [
                factors(interpolant(k, az, tol), len(k))
                for k, az in ((t, m), (r, m[pol]))
            ]
            fr = rng.standard_normal((len(r), cols))
        (it, ht), (ir, hr) = initial
        dt, dr, c = weights(ell, pol, ka, radius, width)
        tt, t_r = dt[:, None] * t * dt, dr[:, None] * r * dr
        xt, xr = dense(tt, t_r, pol, c, ft, fr)
        zt, zr = reduced(
            t[np.ix_(it, it)],
            r[np.ix_(ir, ir)],
            dt[:, None] * ht,
            dr[:, None] * hr,
            pol,
            c,
            ft,
            fr,
        )
        src_t = ft.copy()
        src_t[pol] += c[:, None] * zr
        src_r = fr - c[:, None] * zt[pol]

        def rel(delta, ref):
            return 100 * np.linalg.norm(delta) / np.linalg.norm(ref)

        yield {
            "ka": ka,
            "L": order,
            "fraction": fraction,
            "tol": tol,
            "width": width,
            "cols": cols,
            "n": len(t),
            "nt": len(it),
            "q": len(r),
            "nr": len(ir),
            "t_error_pct": rel(zt - xt, xt),
            "r_error_pct": rel(zr - xr, xr),
            "t_residual_pct": rel(zt - tt @ src_t, xt),
            "r_residual_pct": rel(zr - t_r @ src_r, xr),
        }


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("out", type=Path)
    cli.add_argument("--order", type=int, default=184)
    cli.add_argument("--ka", type=float, default=100.0)
    cli.add_argument("--width", type=float, default=0.22)
    cli.add_argument("--nodes", type=int, default=224)
    cli.add_argument("--tol", type=float, default=1.0e-6)
    args = cli.parse_args()
    with args.out.open("x") as f:
        writer = None
        for row in series(
            args.order,
            args.ka,
            args.nodes,
            args.width,
            [0.5, 0.55, 0.65, 0.75, 0.9],
            args.tol,
        ):
            if writer is None:
                writer = csv.DictWriter(f, fieldnames=row.keys())
                writer.writeheader()
            writer.writerow(row)
            f.flush()
            print(row, flush=True)
