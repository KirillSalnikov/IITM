"""Physical and geometric cross-checks of the polygonal IITM solver, ka_eq=1."""

import json
import os
import sys
import tempfile
from pathlib import Path

import numpy as np
from scipy.spatial import ConvexHull
from scipy.spatial.transform import Rotation

root = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(root / "scripts"))
import run
from obj_geometry import inspect_obj, core_geometry
from orientations import evaluate

run.bin_dir = Path(os.environ.get("IITM_TEST_BIN", root / "build"))
case = "L4-r32-t64"


def prism(path, polygon):
    n = len(polygon)
    v = [(x, y, z) for z in (-1, 1) for x, y in polygon]
    f = [list(range(n - 1, -1, -1)), list(range(n, 2 * n))]
    f.extend((i, (i + 1) % n, n + (i + 1) % n, n + i) for i in range(n))
    obj(path, v, f)


def obj(path, vertices, faces):
    path.write_text(
        "".join("v %.17g %.17g %.17g\n" % tuple(p) for p in vertices)
        + "".join("f " + " ".join(str(int(i) + 1) for i in f) + "\n" for f in faces)
    )


def solve(folder, path, symmetry="auto", device="cpu"):
    args = [
        "-o",
        str(folder),
        "-k",
        "1",
        "--shape",
        str(path),
        "--symmetry",
        symmetry,
        "--case",
        "4",
        "32",
        "64",
        "--fp64",
        "-d",
        device,
        "-j",
        "1",
    ]
    assert run.main(args) in (None, 0)
    grid = folder / case
    with np.load(grid / "mueller.npz") as f:
        m = f["mueller_um2_per_sr"]
    assert m.shape == (1801, 4, 4)
    assert json.loads((grid / "summary.json").read_text())["energy_balance_relative"] < 1e-10
    return grid, m


def rel(a, b):
    return float(np.max(np.abs(a - b) / b[:, 0, 0, None, None]))


def main():
    with tempfile.TemporaryDirectory() as name:
        w = Path(name)
        theta = np.arange(0, 181, 15)
        pose = Rotation.from_euler("ZYZ", [0.4, 0.7, -0.31]).as_matrix()
        for sides in (4, 5, 6):
            obj_file = w / f"prism{sides}.obj"
            phi = 2 * np.pi * np.arange(sides) / sides
            prism(obj_file, np.column_stack((np.cos(phi), np.sin(phi))))
            meta = inspect_obj(obj_file)[2]
            assert (
                meta["rotation_order"] == sides and meta["horizontal_mirror"] and meta["vertical_mirror"]
            )
            a, x = solve(w / f"auto{sides}", obj_file)
            b, y = solve(w / f"all{sides}", obj_file, "none")
            limit = 1e-4 if sides == 6 else 3e-12
            assert rel(x, y) < limit
            assert rel(evaluate(a, pose, theta, 0.532), evaluate(b, pose, theta, 0.532)) < limit
        # A centrosymmetric irregular hull has only the identity and inversion.
        points = np.array(
            [[1, 0.11, 0.08], [0.26, 1.31, -0.17], [0.12, 0.4, 1.15], [-0.83, -0.72, 0.45]]
        )
        points = np.vstack([points, -points])
        inv = w / "inversion.obj"
        obj(inv, points, ConvexHull(points).simplices)
        assert inspect_obj(inv)[2]["isometries"] == 2
        a, x = solve(w / "inv", inv)
        b, y = solve(w / "inv-full", inv, "none")
        assert rel(x, y) < 3e-12
        assert rel(evaluate(a, pose, theta, 0.532), evaluate(b, pose, theta, 0.532)) < 3e-12
        # The centroid of this concave U lies outside its material.
        concave = w / "u.obj"
        prism(concave, [(-2, -2), (2, -2), (2, 2), (1, 2), (1, -1), (-1, -1), (-1, 2), (-2, 2)])
        vertices, tri, _ = inspect_obj(concave)
        assert core_geometry(vertices, tri)[2] == 0
        a, x = solve(w / "concave", concave)
        b, y = solve(w / "concave-full", concave, "none")
        assert rel(x, y) < 3e-12
        tetra = root / "examples/shapes/asymmetric-tetrahedron.obj"
        assert inspect_obj(tetra)[2]["isometries"] == 1
        a, x = solve(w / "tetra", tetra)
        b, y = solve(w / "tetra", tetra)  # read saved sectors again
        assert np.array_equal(x, y)
        lines = tetra.read_text().splitlines()
        points = np.array([line.split()[1:] for line in lines if line.startswith("v ")], float)
        faces = [np.array(line.split()[1:], int) - 1 for line in lines if line.startswith("f ")]
        turn = Rotation.from_euler("Z", 0.67).as_matrix()
        rot = w / "turned.obj"
        obj(rot, points @ turn.T + [2.0, -3.0, 1.0], faces)
        b, y = solve(w / "turned", rot)
        assert rel(x, y) < 3e-12
        assert rel(evaluate(a, pose, theta, 0.532), evaluate(b, pose @ turn.T, theta, 0.532)) < 3e-12
        if "--cuda" in sys.argv:
            _, y = solve(w / "cuda", tetra, device="cuda")
            assert rel(x, y) < 2e-10
        invalid = w / "open.obj"
        obj(invalid, points, faces[:-1])
        try:
            inspect_obj(invalid)
        except ValueError as e:
            assert "closed" in str(e)
        else:
            raise AssertionError("an open surface was accepted")
        print(
            "OBJ geometry, inversion, mirrors, orientation covariance, lossless energy and restart passed."
        )


if __name__ == "__main__":
    main()
