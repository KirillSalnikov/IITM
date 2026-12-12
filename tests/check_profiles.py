"""Cross-check layered C6v and D6h profiles against the independent OBJ integral."""

import sys
import tempfile
from pathlib import Path

import numpy as np
from scipy.spatial import ConvexHull

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "experiments/radial_order"))
sys.path.insert(0, str(ROOT / "scripts"))
import run
from hybrid_column import solve


def obj(path, shape):
    a, b = np.deg2rad([32.35, 71.81])
    if shape == "droxtal":
        rings = [(np.cos(t), np.sin(t)) for t in (a, b, np.pi - b, np.pi - a)]
    else:
        rings = [(0.0, 1.0), (2.0, 1.0), (2.0 + np.sqrt(3) * np.tan(np.deg2rad(62)) / 2, 0.0)]
    points = np.array(
        [
            (r * np.cos(t), r * np.sin(t), z)
            for z, r in rings
            for t in np.arange(6 if r else 1) * np.pi / 3
        ]
    )
    hull = ConvexHull(points)
    with path.open("w") as f:
        for x in points:
            print("v", *x, file=f)
        for t in hull.simplices:
            u, v, w = points[t]
            if np.dot(u - points.mean(0), np.cross(v - u, w - u)) < 0:
                t = t[::-1]
            print("f", *(t + 1), file=f)


def matrix(path):
    return np.load(path / "mueller.npz")["mueller_um2_per_sr"]


def error(a, b):
    return np.max(np.abs(a - b) / b[:, 0, 0, None, None])


def check(base, shape):
    path = base / (shape + ".obj")
    obj(path, shape)
    out = base / shape
    out.mkdir()
    plan = {
        "ka": 1.0,
        "index": 1.3116,
        "aspect": 2.0 / np.sqrt(3),
        "shape": shape,
        "wavelength": 0.532,
        "stages": [[6, 96]],
        "nt": 160,
        "nr": 96,
        "radial_grid": "midpoint",
        "angles": 181,
        "contraction_order": 6,
    }
    solve(plan, out, True, 1, 1, 1)
    result = matrix(out / "average-L6")
    folder = base / (shape + "-mesh")
    assert run.main(
        [
            "-o",
            str(folder),
            "-k",
            "1",
            "--shape",
            str(path),
            "--symmetry",
            "auto",
            "--case",
            "6",
            "96",
            "160",
            "--fp64",
            "-d",
            "cpu",
            "-j",
            "1",
        ]
    ) in (None, 0)
    ref = matrix(folder / "L6-r96-t160")[::10]
    diff = error(result, ref)
    print(shape, "relative error vs OBJ", diff)
    assert diff < 0.005
    if "--cuda" in sys.argv:
        cuda = base / (shape + "-cuda")
        cuda.mkdir()
        # Two packets also exercise chart restart.
        solve(plan, cuda, False, 1, 1, 1, cuda_chart=True, packet=48)
        diff = error(matrix(cuda / "average-L6"), result)
        print(shape, "relative error CUDA vs CPU", diff)
        assert diff < 2.0e-4


if __name__ == "__main__":
    with tempfile.TemporaryDirectory() as tmp:
        for shape in ("bullet", "droxtal"):
            check(Path(tmp), shape)
