"""Vector spherical concentration on D6h prism shells, before dispersion and radial weights."""

import argparse
import csv
from pathlib import Path

import numpy as np
from slepian_probe import mask_grid


def waves(ell, m, mu):
    """Normalized harmonics and both tangential components, evaluated at cos(theta)=-mu."""
    x = -mu
    sin = np.sqrt((1 - x) * (1 + x))
    if np.any(sin == 0):
        raise ValueError("The quadrature must avoid the poles")
    y = np.zeros((len(m), len(mu)))
    tau = np.zeros_like(y)
    for ma in np.unique(m):
        k = abs(int(ma))
        if not k:
            raise ValueError("Use a non-mirror sector (1 or 2)")
        prev = np.zeros_like(x)
        val = np.ones_like(x)
        for j in range(1, k + 1):
            val *= sin * np.sqrt((2 * j - 1) / (2 * j))
        if ma > 0 and k % 2:
            val = -val
        for row in np.flatnonzero(m == ma):
            l = int(ell[row])
            norm = np.sqrt((2 * l + 1) / (4 * np.pi))
            aux = np.sqrt(l * l - k * k) * prev
            y[row] = norm * val
            tau[row] = norm * (l * x * val - aux) / sin / np.sqrt(l * (l + 1))
            prev, val = (
                val,
                ((2 * l + 1) * x * val - aux) / np.sqrt((l + 1) ** 2 - k * k),
            )
    pi = m[:, None] * y / sin / np.sqrt(ell * (ell + 1.0))[:, None]
    return y, pi, tau


def degrees(order, sector):
    idx = np.array(
        [
            (l, m)
            for l in range(1, order + 1)
            for m in range(-l, l + 1)
            if m % 6 == sector
        ]
    )
    ell, m = idx.T
    return ell, m


def gram(order, steps, fraction, sector=1, parity=0):
    r, mu, weight, arc = mask_grid(steps, fraction)
    ell, m = degrees(order, sector)
    pol = (ell + m + parity) % 2 == 1
    # In the real chart each wave has two transverse components. Electric
    # waves also have a radial component. Use the same axis conventions as
    # chart_assemble; only row/column phases differ between conventions.
    y, pi, tau = waves(ell, m, mu)
    u = np.where(pol[:, None], tau, pi)
    v = np.where(pol[:, None], pi, tau)
    g = np.zeros((len(m), len(m)))
    h = np.zeros_like(g)
    groups = [(k, np.flatnonzero(m == k)) for k in np.unique(m)]
    for i, (ma, a) in enumerate(groups):
        for mb, b in groups[i:]:
            w = 24.0 * weight * arc * np.sinc((ma - mb) * arc / np.pi)
            for out, block in (
                (g, (u[a] * w) @ u[b].T + (v[a] * w) @ v[b].T),
                (h, (y[a] * w) @ y[b].T),
            ):
                out[np.ix_(a, b)] = block
                out[np.ix_(b, a)] = block.T
    return r, g, h[np.ix_(pol, pol)], pol, m


def probe(order, steps, fraction, sector=1, parity=0):
    r, g, h, pol, m = gram(order, steps, fraction, sector, parity)
    row = {
        "L": order,
        "sector": sector,
        "parity": parity,
        "fraction": fraction,
        "r_over_a": r,
    }
    for key, mat in (("t", g), ("r", h)):
        eig = np.linalg.eigvalsh(mat)
        if eig[0] < -1.0e-9 or eig[-1] > 1.0 + 1.0e-9:
            raise ValueError((eig[0], eig[-1]))
        local = m if key == "t" else m[pol]
        blocks = [np.flatnonzero(local == k) for k in np.unique(local)]
        sub = np.concatenate([np.linalg.eigvalsh(mat[np.ix_(a, a)]) for a in blocks])
        row[key + "_n"] = len(eig)
        row[key + "_trace"] = float(eig.sum())
        for tol in (1.0e-3, 1.0e-6, 1.0e-10):
            for name, d in (
                ("rank", eig),
                ("block_rank", sub),
                ("rows", mat.diagonal()),
            ):
                row[f"{key}_{name}_{tol:g}"] = int(np.count_nonzero(d > tol))
        row[key + "_void_rank"] = int(np.count_nonzero(1 - eig > 1.0e-3))
    return row


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("out", type=Path)
    parser.add_argument("--orders", type=int, nargs="+", default=[48, 72])
    parser.add_argument("--nodes", type=int, default=128)
    parser.add_argument("--sector", type=int, choices=(1, 2), default=1)
    parser.add_argument("--parity", type=int, choices=(0, 1), default=0)
    args = parser.parse_args()
    with args.out.open("x") as out:
        writer = None
        for order in args.orders:
            for fraction in (0.0, 0.05, 0.25, 0.5, 0.75, 0.9, 0.98):
                row = probe(order, args.nodes, fraction, args.sector, args.parity)
                if writer is None:
                    writer = csv.DictWriter(out, fieldnames=row.keys())
                    writer.writeheader()
                writer.writerow(row)
                out.flush()


if __name__ == "__main__":
    main()
