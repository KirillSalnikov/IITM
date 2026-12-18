"""Combine three independent IITM solutions before contracting over SO(3)."""

import argparse
import json
import tempfile
import time
from pathlib import Path

import numpy as np
from compare import BLOCKS, ROOT, average, errors


def header(path, *, allow_fitted=False):
    formats = (b"IITMHEX3", b"IITMHEX6")
    if allow_fitted:
        formats += (b"IITMHEX2",)
    with path.open("rb") as f:
        h = f.readline().split()
        if len(h) != 10 or h[0] not in formats or int(f.readline()) != int(h[5]):
            raise ValueError(f"Expected a completed compatible column block in {path}")
        offset = f.tell()
    n = int(h[-1])
    if path.stat().st_size != offset + 16 * n * n:
        raise ValueError(f"Invalid block size in {path}")
    return h, np.memmap(
        path, np.complex128, mode="r", shape=(n, n), order="F", offset=offset
    )


def lossless(x, y, z, sector, parity, order):
    """Newton-Schulz polar projection on one lossless block, in complex128."""
    n, m = x.shape[0], y.shape[0]
    u = 2 * x
    u[:m, :m] += 2 * (z - y)
    u.flat[:: n + 1] += 1
    for _ in range(5):
        e = u.conj().T @ u
        e.flat[:: n + 1] -= 1
        residual = np.linalg.norm(e, "fro")
        if not residual < 1:
            raise ArithmeticError(
                "Correction too large for controlled polar projection"
            )
        if residual < 1.0e-11:
            break
        u -= 0.5 * (u @ e)
    else:
        raise ArithmeticError("Polar projection did not converge")
    u.flat[:: n + 1] -= 1
    u *= 0.5
    # The SO(3) reader checks the mirror identity bit for bit in sectors 0,3.
    if sector in (0, 3):
        modes = np.array(
            [
                (l, k)
                for l in range(1, order + 1)
                for k in range(-l, l + 1)
                if k % 6 == sector
            ]
        )
        flip = np.arange(n) - modes[:, 1] // 3
        sign = 1 - 2 * ((modes.sum(axis=1) + parity) % 2)
        u = 0.5 * (u + u[np.ix_(flip, flip)] * sign[:, None] * sign[None, :])
    return u


def combine(large, coarse, fine, tmp, project=False, contract=None):
    signature = None
    for s, p in BLOCKS:
        name = f"s{s}p{p}.bin"
        ((a, x), (b, y), (c, z)) = [
            header(path / name) for path in (large, coarse, fine)
        ]
        if (
            a[:4] != b[:4]
            or b[:5] != c[:5]
            or a[5] != b[5]
            or a[6:9] != b[6:9]
            or b[6:] != c[6:]
            or int(a[4]) <= int(b[4])
            or int(b[5]) >= int(c[5])
            or tuple(map(int, a[7:9])) != (s, p)
        ):
            raise ValueError(
                f"Mismatched order, sector, grids or optics at block {name}"
            )
        config = (a[:7], b[:7], c[:7])
        if signature and config != signature:
            raise ValueError("Different settings in different sectors")
        signature = config
        # The degree ordering embeds the smaller input AND output subspaces
        # as the leading square. Do not mix the Mueller matrices themselves.
        n, m = x.shape[0], y.shape[0]
        if not 0 < m < n:
            raise ValueError("Invalid projection sizes")
        out_header = a.copy()
        if contract is not None:
            if not int(b[4]) <= contract <= int(a[4]):
                raise ValueError("Contraction order must retain all corrected modes")
            n = sum((l - s) // 6 - (-l - 1 - s) // 6 for l in range(1, contract + 1))
            x = x[:n, :n]
            out_header[4], out_header[-1] = str(contract).encode(), str(n).encode()
        with (tmp / name).open("wb") as f:
            # A temporary compatibility header for the SO(3) reader only.
            f.write(b" ".join(out_header) + b"\n" + a[5] + b"\n")
            if project:
                f.write(lossless(x, y, z, s, p, int(out_header[4])).T.tobytes())
                continue
            for first in range(0, n, 128):
                last = min(n, first + 128)
                tile = np.array(x[:, first:last], order="F", copy=True)
                if first < m:
                    end = min(m, last)
                    tile[:m, : end - first] += z[:, first:end] - y[:, first:end]
                f.write(tile.T.tobytes())
    return [[int(h[4]), int(h[5])] for h in signature]


def trial(
    large,
    coarse,
    fine,
    out,
    threads=4,
    reference=None,
    wavelength=0.532,
    project=False,
    contract=None,
    angles=181,
    resume=False,
):
    if angles < 2 or threads < 1 or not np.isfinite(wavelength) or wavelength <= 0:
        raise ValueError("Invalid wavelength, angle count or number of threads")
    if reference and contract is not None:
        raise ValueError("Compare the full T matrix without --contract")
    out.mkdir(parents=True, exist_ok=resume)
    info = {"project": project, "contract": contract}
    start = time.perf_counter()
    with tempfile.TemporaryDirectory(dir=out) as name:
        tmp = Path(name)
        info["orders_layers"] = combine(large, coarse, fine, tmp, project, contract)
        info["sources"] = [str(f.resolve()) for f in (large, coarse, fine)]
        info["combine_s"] = time.perf_counter() - start
        info["Csca"] = average(
            tmp,
            wavelength,
            ROOT / "build/compact_so3",
            threads,
            np.linspace(0, 180, angles),
            info,
        )
        info["extinction_minus_scattering_um2"] = info.pop("absorption_um2")
        info["combine_and_average_s"] = time.perf_counter() - start
        if reference:
            for s, p in BLOCKS:
                block = f"s{s}p{p}.bin"
                a, _ = header(tmp / block)
                b, _ = header(reference / block)
                if (
                    a[:5] != b[:5]
                    or a[6:] != b[6:]
                    or int(b[5]) != info["orders_layers"][2][1]
                ):
                    raise ValueError("Reference must be the full high-order fine grid")
            info["vs_full"] = errors(tmp, reference)
        for file in ("mueller.csv", "mueller.npz"):
            (tmp / file).replace(out / file)
    (out / "combination.json").write_text(
        json.dumps(info, indent=2, allow_nan=False) + "\n"
    )
    return info


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for k in ("large", "coarse", "fine", "out"):
        p.add_argument(k, type=Path)
    p.add_argument("--reference", type=Path)
    p.add_argument("--contract", type=int)
    p.add_argument("--project", action="store_true")
    p.add_argument("--threads", type=int, default=4)
    p.add_argument("--angles", type=int, default=181)
    p.add_argument("--wavelength", type=float, default=0.532)
    print(json.dumps(trial(**vars(p.parse_args()))))
