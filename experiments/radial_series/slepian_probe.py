"""Concentration spectrum of a scalar prism-shell mask in one symmetry sector."""

import argparse
import csv
import itertools
from pathlib import Path

import numpy as np
from scipy.special import roots_legendre


def mask_grid(steps, fraction):
    # Units of the apothem. Height / vertex-to-vertex diameter = 1/0.7.
    side = 2 / np.sqrt(3.0)
    half = side / 0.7
    r = 1.0 + (np.hypot(side, half) - 1.0) * fraction
    cuts = sorted(
        {
            0.0,
            min(1.0, half / r),
            *(np.sqrt(1.0 - (d / r) ** 2) for d in (1.0, side) if d < r),
        }
    )
    u, w = roots_legendre(steps)
    t = (u + 1) * np.pi / 4.0
    blocks = [
        (a + (b - a) * np.sin(t) ** 2, (b - a) * np.sin(2 * t) * np.pi / 4 * w)
        for a, b in itertools.pairwise(cuts)
        if (a + b) / 2 < half / r
    ]
    mu, weight = (np.concatenate(seq) for seq in zip(*blocks, strict=True))
    rho = r * np.sqrt(1.0 - mu**2)
    arc = np.clip(np.pi / 6.0 - np.arccos(np.minimum(1.0, 1.0 / rho)), 0.0, np.pi / 6.0)
    return r, mu, weight, arc


def spectrum(order, steps, fraction):
    from scipy.special import sph_harm_y

    r, mu, weight, arc = mask_grid(steps, fraction)
    # Negative and positive hemispheres contribute equally in this parity.
    idx = np.array(
        [
            (l, m)
            for l in range(1, order + 1)
            for m in range(-l, l + 1)
            if m % 6 == 1 and (l + m) % 2 == 0
        ]
    )
    ell, m = idx.T
    y = sph_harm_y(ell[:, None], m[:, None], np.arccos(mu), 0.0).real
    g = np.zeros((len(m), len(m)))
    groups = [(v, np.flatnonzero(m == v)) for v in np.unique(m)]
    for i, (ma, a) in enumerate(groups):
        for mb, b in groups[i:]:
            w = 24.0 * weight * arc * np.sinc((ma - mb) * arc / np.pi)
            block = (y[a] * w) @ y[b].T
            g[np.ix_(a, b)] = block
            g[np.ix_(b, a)] = block.T
    ev = np.linalg.eigvalsh(g)
    if ev[0] < -1.0e-9 or ev[-1] > 1.0 + 1.0e-9:
        raise ArithmeticError("Mask is not a contraction, increase nodes")
    rank = int(np.count_nonzero(ev > 1.0e-3))
    rank_void = int(np.count_nonzero(1.0 - ev > 1.0e-3))
    return {
        "order": order,
        "fraction": fraction,
        "r_over_apothem": r,
        "modes": len(m),
        "area_fraction": (6.0 / np.pi) * np.dot(weight, arc),
        "trace_fraction": ev.mean(),
        "material_rank": rank,
        "void_rank": rank_void,
        "smaller_ratio": min(rank, rank_void) / len(m),
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("out", type=Path)
    parser.add_argument("--orders", type=int, nargs="+", default=[48, 72])
    parser.add_argument("--nodes", type=int, default=128)
    args = parser.parse_args()
    if min(args.orders) < 1 or args.nodes < 2:
        parser.error("Use positive orders and at least two nodes")
    with args.out.open("x") as out:
        rows = [
            spectrum(order, args.nodes, s)
            for order in args.orders
            for s in (0.0, 0.05, 0.25, 0.5, 0.75, 0.9, 0.98)
        ]
        writer = csv.DictWriter(out, fieldnames=rows[0].keys())
        writer.writeheader()
        writer.writerows(rows)


if __name__ == "__main__":
    main()
