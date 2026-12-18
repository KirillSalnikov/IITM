"""Interpolate vector harmonics within each m. Test reuse on a nested shell.

CPU setup uses an angular Gram matrix already built in FP64. Optional CUDA
timings use a synthetic field and include both changes of basis. This is
a material-product benchmark, not an IITM solver or a radial response.
"""

import argparse
import csv
from pathlib import Path
from time import perf_counter

import numpy as np
from scipy.linalg import solve_triangular
from scipy.linalg.lapack import dpstrf
from vector_probe import gram


def interpolant(g, m, tol):
    """Find I,H such that K is approximately H K[I,I] H.T, using only K_mm."""
    blocks = []
    for val in np.unique(m):
        rows = np.flatnonzero(m == val)
        fac, piv, k, info = dpstrf(g[np.ix_(rows, rows)], lower=1, tol=tol)
        if info < 0:
            raise ValueError(f"dpstrf argument {-info}")
        # LAPACK may keep one tiny pivot even if the whole block is negligible.
        if g[rows, rows].max() <= tol:
            k = 0
        if not k:
            continue
        perm = rows[piv - 1]
        h = np.eye(len(rows), k)
        if len(rows) > k:
            h[k:] = solve_triangular(
                fac[:k, :k], fac[k:, :k].T, lower=True, trans="T", check_finite=False
            ).T
        blocks.append((perm, h))
    return blocks


def factors(blocks, n):
    if not blocks:
        raise ValueError("No active block")
    i = np.concatenate([p[: h.shape[1]] for p, h in blocks])
    a = np.zeros((n, len(i)))
    first = 0
    for p, h in blocks:
        a[p, first : first + h.shape[1]] = h
        first += h.shape[1]
    return i, a


def gpu(g, blocks, idx, rows, cols):
    import torch

    # Batched local transforms. Flattening maps account for nonconsecutive
    # m, different group lengths and completely missing groups.
    dtype = torch.float32

    def device(x):
        return torch.as_tensor(x, device="cuda")

    def matrix(x):
        return torch.as_tensor(x, dtype=dtype, device="cuda")

    def elapsed(fn):
        for _ in range(5):
            fn()
        torch.cuda.synchronize()
        samples = []
        start, end = [torch.cuda.Event(enable_timing=True) for _ in range(2)]
        for _ in range(7):
            start.record()
            for _ in range(20):
                fn()
            end.record()
            end.synchronize()
            samples.append(start.elapsed_time(end) / 20)
        return float(np.median(samples))

    n = len(g)
    torch.manual_seed(7)
    torch.backends.cuda.matmul.allow_tf32 = False
    x = torch.randn(n, cols, device="cuda", dtype=dtype)
    full = matrix(g)
    small = matrix(g[np.ix_(idx, idx)])
    sub = matrix(g[np.ix_(rows, rows)])
    keep = device(rows)
    ns = len(blocks)
    u, v = [(max(h.shape[j] for _, h in blocks) + 7) & ~7 for j in (0, 1)]
    hpad = np.zeros((ns, u, v), dtype=np.float32)
    src = np.zeros((ns, u), dtype=np.int64)
    dest = np.full(n, ns * u, dtype=np.int64)
    take = np.zeros((ns, v), dtype=np.int64)
    pack = []
    for j, (p, h) in enumerate(blocks):
        r, k = h.shape
        hpad[j, :r, :k] = h
        src[j, :r] = p
        dest[p] = j * u + np.arange(r)
        take[j, :k] = len(pack) + np.arange(k)
        pack.extend(j * v + np.arange(k))
    h = device(hpad)
    src, dest, take, pack = map(device, (src.ravel(), dest, take.ravel(), pack))
    y = torch.zeros(ns * u + 1, cols, dtype=dtype, device="cuda")
    out = torch.zeros_like(x)

    def apply():
        tmp = x.index_select(0, src).view(ns, u, cols)
        local = torch.bmm(h.transpose(1, 2), tmp).view(-1, cols).index_select(0, pack)
        z = (small @ local).index_select(0, take).view(ns, v, cols)
        torch.bmm(h, z, out=y[:-1].view(ns, u, cols))
        return y.index_select(0, dest)

    def diagonal():
        return out.index_copy_(0, keep, sub @ x.index_select(0, keep))

    ref = full @ x

    def err(z):
        return float(100 * torch.linalg.norm(z - ref) / torch.linalg.norm(ref))

    return {
        "gpu_id_pct": err(apply()),
        "gpu_rows_pct": err(diagonal()),
        "dense_ms": elapsed(lambda: full @ x),
        "rows_ms": elapsed(diagonal),
        "id_ms": elapsed(apply),
    }


def trial(args):
    groups = {}
    for f in (args.start, args.end):
        r, g, h, pol, m = gram(args.order, args.nodes, f)
        for key, a, azimuth in (("t", g, m), ("r", h, m[pol])):
            if not len(a) or not np.any(a):
                raise ValueError("Empty operator")
            dt=0.
            if key not in groups:
                samples=[]
                for _ in range(5):
                    t=perf_counter()
                    groups[key]=interpolant(a,azimuth,args.cutoff)
                    samples.append(1000*(perf_counter()-t))
                dt=float(np.median(samples))
            blocks=groups[key]
            idx, basis = factors(blocks, len(a))
            rows = np.flatnonzero(a.diagonal() > args.cutoff)
            diag = np.zeros_like(a)
            diag[np.ix_(rows, rows)] = a[np.ix_(rows, rows)]
            projected = basis @ a[np.ix_(idx, idx)] @ basis.T
            defect=np.diag(a)+np.diag(projected)-2*np.sum(basis*a[:,idx],axis=1)
            row = {
                "L": args.order,
                "fraction": f,
                "r_over_a": r,
                "part": key,
                "tol": args.cutoff,
                "n": len(a),
                "keep_rows": len(rows),
                "keep_id": len(idx),
                "id_setup_ms": dt,
                "max_residual_energy":float(defect.max()),
                "trace_residual_energy":float(defect.sum()),
                "id_error_pct": 100 * np.linalg.norm(projected - a) / np.linalg.norm(a),
                "row_error_pct": 100 * np.linalg.norm(diag - a) / np.linalg.norm(a),
                "max_coeff": abs(basis).max(),
            }
            if args.cuda:
                row.update(gpu(a, blocks, idx, rows, len(m)))
            yield row


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("out", type=Path)
    parser.add_argument("--order", type=int, default=120)
    parser.add_argument("--nodes", type=int, default=160)
    parser.add_argument("--start", type=float, default=0.5)
    parser.add_argument("--end", type=float, default=0.55)
    parser.add_argument("--cutoff", type=float, default=1.0e-6)
    parser.add_argument("--cuda", action="store_true")
    args = parser.parse_args()
    if not 0 <= args.start < args.end < 1 or not 0 < args.cutoff < 1:
        parser.error("Use 0 <= start < end < 1 and 0 < cutoff < 1")
    from contextlib import nullcontext

    from compare import acquire_gpu, gpu_processes

    with acquire_gpu(blocking=True) if args.cuda else nullcontext():
        if args.cuda and gpu_processes():
            raise RuntimeError("CUDA device busy")
        with args.out.open("x") as f:
            writer = None
            for row in trial(args):
                if not writer:
                    writer = csv.DictWriter(f, fieldnames=row.keys())
                    writer.writeheader()
                writer.writerow(row)
                f.flush()
                print(row, flush=True)


if __name__ == "__main__":
    main()
