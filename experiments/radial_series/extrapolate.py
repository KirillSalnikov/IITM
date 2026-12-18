"""Experimental h² extrapolation of two fixed-order SciIce column runs."""

import argparse
import json
import tempfile
import time
from pathlib import Path

import numpy as np
from combine import BLOCKS, ROOT, average, header
from matrix_error import squared_norm


def load_study(folder):
    info = json.loads((folder / "study.json").read_text())
    plan = json.loads((folder / "large/stages.json").read_text())
    if info["mode"] == "sum" or len(plan["stages"]) != 1 or info["inputs"] != [plan]:
        raise ValueError(
            f"Expected a single, completed, fixed-order solution in {folder}"
        )
    return plan, Path(info.get("blocks", {}).get("large", folder / "large"))


def write_pair(coarse, fine, tmp, reference=None):
    """Write transient SO(3) input. An optional reference only measures error."""
    a, xroot = load_study(coarse)
    b, yroot = load_study(fine)
    n, N = a["nr"], b["nr"]
    common = (
        "ka",
        "index",
        "aspect",
        "nt",
        "wavelength",
        "radial_grid",
        "contraction_order",
        "angles",
    )
    if (
        n >= N
        or a["stages"][0][0] != b["stages"][0][0]
        or any(a[k] != b[k] for k in common)
    ):
        raise ValueError(
            "Use increasing layer counts with matching orders, grids and optics"
        )
    gain = n * n / (N * N - n * n)
    contract = b["contraction_order"]
    order = b["stages"][0][0]
    if not 1 <= contract <= order or b["radial_grid"] not in ("midpoint", "dispersion"):
        raise ValueError("Expected midpoint grids and a valid contraction order")
    tag = b"IITMHEX6" if b["radial_grid"] == "dispersion" else b"IITMHEX3"
    error = power = 0.0
    for s, p in BLOCKS:
        file = f"s{s}p{p}.bin"
        h, x = header(xroot / file)
        g, y = header(yroot / file)
        modes = [(l - s) // 6 - (-l - 1 - s) // 6 for l in range(1, order + 1)]
        if (
            h[:5] != g[:5]
            or h[6:] != g[6:]
            or g[0] != tag
            or tuple(map(float, g[1:4])) != (a["ka"], a["index"], a["aspect"])
            or tuple(map(int, g[4:])) != (order, N, a["nt"], s, p, sum(modes))
            or int(h[5]) != n
        ):
            raise ValueError(f"Inconsistent source blocks at {file}")
        if reference is not None:
            r, ref = header(reference / file, allow_fitted=True)
            if r[1:5] != g[1:5] or r[7:] != g[7:]:
                raise ValueError(f"Incompatible reference at {file}")
        keep = sum(modes[:contract])
        g[4], g[-1] = str(contract).encode(), str(keep).encode()
        # This temporary header is for the native reader, never for a restart.
        with (tmp / file).open("xb") as f:
            f.write(b" ".join(g) + b"\n" + g[5] + b"\n")
            for k in range(0, len(x) if reference is not None else keep, 64):
                cols = slice(k, k + 64)
                v = y[:, cols] + gain * (y[:, cols] - x[:, cols])
                if not np.isfinite(v).all():
                    raise ArithmeticError(f"Nonfinite extrapolation in {file}")
                if reference is not None:
                    weight = 2 if s in (1, 2) else 1
                    error += weight * squared_norm(v - ref[:, cols])
                    power += weight * squared_norm(ref[:, cols])
                if k < keep:
                    f.write(v[:keep, : keep - k].T.tobytes())
    result = {
        "ka": a["ka"],
        "layers": [n, N],
        "gain": gain,
        "order": order,
        "contract": contract,
        "wavelength": b["wavelength"],
        "angles": b["angles"],
        "sources": [str(folder.resolve()) for folder in (coarse, fine)],
    }
    if reference is not None:
        result.update(
            reference=str(reference.resolve()), T_frob_pct=100 * (error / power) ** 0.5
        )
    return result


def extrapolate(coarse, fine, out, threads, reference=None):
    if threads < 1:
        raise ValueError("Positive thread count required")
    out.mkdir(parents=True)
    t = time.perf_counter()
    with tempfile.TemporaryDirectory(dir=out) as name:
        tmp = Path(name)
        info = write_pair(coarse, fine, tmp, reference)
        info["combine_and_check_s"] = time.perf_counter() - t
        t = time.perf_counter()
        info["Csca"] = average(
            tmp,
            info["wavelength"],
            ROOT / "build/compact_so3",
            threads,
            np.linspace(0, 180, info["angles"]),
            info,
        )
        info["average_s"] = time.perf_counter() - t
        info["extinction_minus_scattering_um2"] = info.pop("absorption_um2")
        for file in ("mueller.csv", "mueller.npz"):
            (tmp / file).replace(out / file)
    (out / "pair.json").write_text(json.dumps(info, indent=2, allow_nan=False) + "\n")
    return info


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("coarse", type=Path)
    parser.add_argument("fine", type=Path)
    parser.add_argument("out", type=Path)
    parser.add_argument("--threads", type=int, default=4)
    parser.add_argument(
        "--reference",
        type=Path,
        help="Directory of full T blocks for a diagnostic only",
    )
    print(json.dumps(extrapolate(**vars(parser.parse_args()))))
