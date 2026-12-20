"""Cross-check a through-hole against the independent polygonal layer solver."""

import json
import os
import subprocess
import sys
import tempfile
from pathlib import Path

import numpy as np
from scipy.spatial.transform import Rotation

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))
from average import blocks
from obj_geometry import inspect_obj

BIN = Path(os.environ.get("IITM_TEST_BIN", ROOT / "build"))
ENV = {k: v for k, v in os.environ.items() if not k.startswith("IITM_")}
ENV.update(IITM_BIN_DIR=str(BIN), OPENBLAS_NUM_THREADS="1", OMP_NUM_THREADS="1")


def tube(path, ratio, twist=0.0):
    vertices, faces = [], []
    for r, offset in ((1.0, 0), (ratio, twist)):
        for z in (-1 / 0.7, 1 / 0.7):
            phi = np.arange(6) * np.pi / 3 + offset
            vertices.extend(zip(r * np.cos(phi), r * np.sin(phi), [z] * 6))
    for i in range(6):
        j = (i + 1) % 6
        faces.extend(
            [
                (i, j, j + 6, i + 6),
                (12 + j, 12 + i, 18 + i, 18 + j),
                (i, 12 + i, 12 + j, j),
                (i + 6, j + 6, 18 + j, 18 + i),
            ]
        )
    pts = Rotation.from_rotvec([0.3, 0.1, 0.5]).apply(vertices) + [2, -1, 4]
    with path.open("w") as stream:
        for pt in pts:
            print("v", *pt, file=stream)
        for f in faces:
            print("f", *(x + 1 for x in f), file=stream)


def cli(*args, fail=False):
    cmd = [sys.executable, ROOT / "iitm", *args]
    p = subprocess.run(
        list(map(str, cmd)), env=ENV, capture_output=True, text=True, check=False
    )
    assert bool(p.returncode) == fail, p.stderr
    return p.stderr if fail else p.stdout


def solve(root, name, args, device="cpu", size=(3, 12, 96, 128)):
    ka, lmax, nr, nt = size
    dst = root / name
    cli(
        "-k",
        ka,
        "--case",
        lmax,
        nr,
        nt,
        "-d",
        device,
        "-j",
        2,
        "--chunk",
        nr,
        "--checkpoint-every",
        nr,
        "-o",
        dst,
        *args,
    )
    sub = dst / f"L{lmax}-r{nr}-t{nt}"
    with np.load(sub / "mueller.npz") as f:
        values = f["mueller_um2_per_sr"]
    assert values.shape == (1801, 4, 4)
    assert np.isfinite(values).all() and np.min(values[:, 0, 0]) > 0
    return sub, values


def error(a, b):
    return float(np.max(abs(a - b) / b[:, 0, 0, None, None]))


def test_cpu(root):
    for x in ("-1", "0", "nan", "1", "1.1"):
        assert "ratio" in cli("-k", 3, "--bore", x, "--plan", fail=True)
    plan = json.loads(cli("-k", 200, "--bore", 0.5, "--plan"))
    assert plan["initial_order"] > 300
    assert plan["min_grids_for_tolerance"] == 3
    if plan["order_limit"] <= 300:
        assert not plan["enough_candidate_grids"] and not plan["candidate_grids"]
    example = ROOT / "examples/shapes/hollow-hexagon.obj"
    opts = [
        "staged-column",
        "--ka",
        200,
        "--device",
        "cuda",
        "--stages",
        "352:330,405:730,440:1480",
        "--nt",
        1972,
        "--nr",
        1480,
        "--average-order",
        339,
        "--so3-batch",
        32,
        "--plan",
    ]
    direct = json.loads(cli(*opts, "--bore", 0.5))
    obj = json.loads(cli(*opts, "--obj", example))
    meta = obj.pop("shape")
    assert meta["backend"] == "analytic_hex" and meta["isometries"] == 24
    assert meta["use_horizontal"] and meta["use_vertical"] and meta["cyclic"] == 6
    assert obj["bore_state"] and obj["packet_layers"] == 128
    for name in ("bore", "aspect"):
        np.testing.assert_allclose(obj.pop(name), direct.pop(name), rtol=2e-14)
    assert obj == direct
    cost = obj["resources"]
    assert (
        32 < cost["average_RAM_GiB"] < 35 and cost["T_GiB"] < cost["storage_budget_GiB"]
    )
    assert "cannot be combined" in cli(
        *opts, "--shape", example, "--bore", 0.3, fail=True
    )
    assert "not allowed" in cli(*opts, "--shape", example, "--aspect", 1.2, fail=True)
    assert "1..147" in cli("-k", 3, "--so3-batch", 0, "--plan", fail=True)
    shape = root / "tube.obj"
    tube(shape, 0.5, np.pi / 6)
    assert "bore" not in inspect_obj(shape)[2]
    assert "regular hexagonal" in cli(*opts, "--shape", shape, fail=True)
    assert (
        json.loads(cli("-k", 3, "--shape", shape, "--plan"))["shape"]["backend"]
        == "mesh"
    )
    # Check the numerical path on rotated, translated input with the same physics.
    tube(shape, 0.5)
    stages = [
        "staged-column",
        "--ka",
        3,
        "--nr",
        96,
        "--nt",
        128,
        "--stages",
        "10:16,12:96",
        "--average-order",
        11,
        "--so3-batch",
        2,
    ]

    def run_stages(name, *geometry):
        folder = root / name
        cmd = [*stages, "--output", folder, *geometry]
        cli(*cmd)
        with np.load(folder / "average-L11/mueller.npz") as f:
            return f["mueller_um2_per_sr"], cmd

    direct, _ = run_stages("by-params", "--bore", 0.5)
    loaded, cmd = run_stages("by-obj", "--shape", shape)
    assert error(loaded, direct) < 1e-6
    cli(*cmd, "--resume")
    tube(shape, 0.4)
    assert "schedule" in cli(*cmd, "--resume", fail=True)
    for b in (0.25, 0.5, 0.75, 0.95):
        tube(shape, b)
        geom = json.loads(cli("-k", 3, "--shape", shape, "--plan"))["shape"]
        assert geom["isometries"] == 24 and geom["core_material"] == 0
        assert geom["backend"] == "analytic_hex" and abs(geom["bore"] - b) < 1e-12
        plan = json.loads(cli("-k", 3, "--bore", b, "--plan"))
        assert plan["accuracy"]["successive"] == 2
        assert abs(geom["outer_radius"] - plan["shape"]["outer_radius"]) < 1e-12
        sub, x = solve(root, f"exact{b}", ["--bore", b, "--fp64"])
        assert len(list(blocks(sub))) == 12
        if b == 0.5:
            # Exercise q=0 and every nonzero azimuthal difference separately.
            power = []
            for width in (1, 2, 147):
                dest = root / f"so3-{width}"
                diagnostics = json.loads(
                    cli(
                        "average-blocks",
                        sub,
                        "--order",
                        12,
                        "--wavelength",
                        0.532,
                        "--so3-batch",
                        width,
                        "--output",
                        dest,
                    )
                )
                with np.load(dest / "mueller.npz") as f:
                    assert error(f["mueller_um2_per_sr"], x[::10]) < 1e-10
                power.append([diagnostics["Csca"], diagnostics["extinction_um2"]])
            np.testing.assert_allclose(power[:2], [power[2]] * 2, rtol=2e-13)
        _, y = solve(root, f"auto{b}", ["--shape", shape])
        assert error(y, x) < 2e-7, (b, error(y, x))
        generic, z = solve(root, f"mesh{b}", ["--shape", shape, "--scaled-waves"])
        assert (generic / "mesh.json").exists()
        print(f"bore {b} vs mesh {error(x, z):.3g}")
        assert error(x, z) < 0.005, (b, error(x, z))
    tube(shape, 0.5)
    medium = ["-n", "1.3116+0.15i"]
    _, x = solve(root, "abs", ["--bore", 0.5, *medium])
    _, y = solve(root, "absmesh", ["--shape", shape, "--scaled-waves", *medium])
    assert error(x, y) < 0.001, error(x, y)
    assert "radial" in cli(
        "-k",
        3,
        "--bore",
        0.5,
        *medium,
        "--layer-rule",
        "face-normal",
        "--plan",
        fail=True,
    )
    # A different bore cannot silently resume or contribute one of the sectors.
    sub = root / "exact0.5" / "L12-r96-t128"
    other = root / "exact0.25" / sub.name
    (sub / "s2p0.bin").write_bytes((other / "s2p0.bin").read_bytes())
    with np.testing.assert_raises_regex(ValueError, "Inconsistent"):
        list(blocks(sub))
    assert "Incompatible checkpoint" in cli(
        "-k",
        3,
        "--bore",
        0.5,
        "--fp64",
        "-d",
        "cpu",
        "--case",
        12,
        96,
        128,
        "-o",
        sub.parent,
        fail=True,
    )


def test_cuda(root):
    size = (10, 42, 136, 224)
    _, ref = solve(root, "ref", ["--bore", "0.5"], size=size)
    folder, trial = solve(root, "cuda", ["--bore", "0.5"], device="cuda", size=size)
    print(f"CUDA hollow vs CPU {error(trial, ref):.3g}")
    assert error(trial, ref) < 0.001
    assert "BandID1" in (folder / "s1p0.radial-series").read_text()
    dest = root / "staged"
    args = [
        "staged-column",
        "--ka",
        10,
        "--bore",
        0.5,
        "--nr",
        136,
        "--nt",
        224,
        "--device",
        "cuda",
        "--threads",
        2,
        "--packet-layers",
        64,
        "--output",
        dest,
    ]
    stages = ["--stages", "37:16,42:136"]
    cli(*args, *stages)
    with np.load(dest / "mueller.npz") as f:
        delta = error(f["mueller_um2_per_sr"], trial[::10])
        print(f"staged CUDA vs uniform {delta:.3g}")
        assert delta < 0.005
    assert json.loads(cli(*args, *stages, "--resume"))["cuda_process_s"] == 0
    assert "schedule" in cli(*args, "--stages", "37:17,42:136", "--resume", fail=True)
    assert "same lossless" in cli(
        *args[:-1],
        root / "other",
        "--ka",
        11,
        *stages,
        "--reuse-stages",
        dest,
        fail=True,
    )


if __name__ == "__main__":
    with tempfile.TemporaryDirectory() as name:
        (test_cuda if "--cuda" in sys.argv else test_cpu)(Path(name))
