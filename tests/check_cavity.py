"""Regression tests for two coaxial hexagonal pyramidal end cavities."""
import json
import sys
import tempfile
from pathlib import Path

import numpy as np
from scipy.spatial.transform import Rotation

from check_hollow import ROOT, cli, error, solve

EXAMPLE = ROOT / "examples/shapes/concave-hexagon-mu080.obj"


def model(path, mu, offset=0.):
    """Independently rotate, translate and rescale an example in physical units."""
    lines = EXAMPLE.read_text().splitlines()
    vertices = np.array([s.split()[1:] for s in lines if s.startswith("v ")], float)
    on_axis = np.linalg.norm(vertices[:, :2], axis=1) < 1e-10
    vertices[on_axis, 2] *= (1 - mu) / 0.2
    vertices[2, 0] += offset
    vertices = Rotation.from_rotvec([.31, .12, .47]).apply(vertices) / 7. + [3., -9., 7.]
    with path.open("w") as stream:
        for pt in vertices:
            print("v", *pt, file=stream)
        for line in lines:
            if line.startswith("f "):
                print(line, file=stream)


def cpu(root):
    for bad in (-1, 0, "nan", 1, 1.05):
        assert "cavity" in cli("-k", 3, "--cavity-mu", bad, "--plan", fail=True)
    for conflict in (["--shape", EXAMPLE], ["--bore", 0.5]):
        assert "cavity" in cli("-k", 3, "--cavity-mu", .8, *conflict, "--plan", fail=True)
    obj = root / "cavity.obj"
    for mu in (.25, .6, .8, .91):
        model(obj, mu)
        opts = ["--cavity-mu", mu]
        direct = json.loads(cli("-k", 3, *opts, "--plan"))["shape"]
        found = json.loads(cli("-k", 3, "--shape", obj, "--plan"))["shape"]
        assert found["isometries"] == 24 and found["backend"] == "analytic_hex"
        for key in ("cavity_mu", "hex_aspect", "inner_radius", "outer_radius", "core_material"):
            np.testing.assert_allclose(found[key], direct[key], rtol=2e-10)
        folder, x = solve(root, f"exact{mu}", [*opts, "--fp64"])
        assert (folder / "s1p0.bin").read_bytes()[:8] == b"IITMCAV2"
        _, automatic = solve(root, f"automatic{mu}", ["--shape", obj, "--fp64"])
        assert error(automatic, x) < 1e-7
        generic, y = solve(root, f"generic{mu}", ["--shape", obj, "--symmetry", "none"])
        assert (generic / "mesh.json").exists()
        print(f"mu={mu} full OBJ vs analytic max {error(y, x):.6g}", flush=True)
        assert error(y, x) < .005
    model(obj, .8)
    assert "empty core" in cli("-k", 3, "--shape", obj, "--scaled-waves", "--plan", fail=True)
    medium = ["-n", "1.3116+0.15i"]
    _, x = solve(root, "abs", ["--cavity-mu", .8, *medium])
    _, y = solve(root, "absmesh", ["--shape", obj, "--symmetry", "none", *medium])
    assert error(y, x) < .005
    model(obj, .8, .1)
    assert json.loads(cli("-k", 3, "--shape", obj, "--plan"))["shape"]["backend"] == "mesh"
    staged = [
        "staged-column", "--ka", 3, "--device", "cpu", "--threads", 2,
        "--nr", 96, "--nt", 128, "--stages", "10:18,12:96", "--average-order", 11,
        "--so3-batch", 2,
    ]
    outputs = []
    for label, params in [("explicit", ["--cavity-mu", .8]), ("model", ["--shape", EXAMPLE])]:
        path = root / label
        cli(*staged, *params, "--output", path)
        with np.load(path / "average-L11/mueller.npz") as f:
            outputs.append(f["mueller_um2_per_sr"])
        cli(*staged, *params, "--output", path, "--resume")
        assert "schedule" in cli(*staged, "--cavity-mu", .75, "--output", path, "--resume", fail=True)
    assert error(*outputs) < 1e-7
    assert "compact" in cli(*staged, "--cavity-mu", .8, "--compact-checkpoints", "--plan", fail=True)
    print("Cavity geometry, mesh, absorbing index and staged restarts passed.")


def cuda(root):
    _, reference = solve(root, "reference", ["--cavity-mu", .8], size=(6, 25, 136, 224))
    path = root / "layers"
    args = [
        "staged-column", "--ka", 6, "--cavity-mu", .8, "--device", "cuda", "--threads", 2,
        "--nr", 136, "--nt", 224, "--stages", "20:20,23:79,25:136", "--packet-layers", 19,
        "--compact-checkpoints", "--so3-batch", 4, "--output", path,
    ]
    cli(*args)
    assert not list(path.rglob("*.state"))
    assert len(list(path.glob("s?p?.bin"))) == 8
    with np.load(path / "mueller.npz") as f:
        delta = error(f["mueller_um2_per_sr"], reference[::10])
    print(f"mu=0.8 compact CUDA stages vs CPU {delta:.6g}")
    assert delta < .005
    assert "schedule" in cli(*args, "--resume", "--cavity-mu", .75, fail=True)
    resumed = json.loads(cli(*args, "--resume"))
    assert resumed["cuda_process_s"] == 0
    print("Compact cavity checkpoints and CUDA restart passed.")


if __name__ == "__main__":
    with tempfile.TemporaryDirectory() as name:
        (cuda if "--cuda" in sys.argv else cpu)(Path(name))
