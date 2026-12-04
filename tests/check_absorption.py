"""Lossy sphere and polyhedral regression checks for the complex FP64 IITM path."""

import json
import os
from pathlib import Path
import subprocess
import sys
import tempfile
from types import SimpleNamespace

import numpy as np
from scipy.special import jve, spherical_jn, spherical_yn

from check_obj import prism, root, run

BINS = run.bin_dir


def exact_sphere(l, pol, x, m):
    # Independent reference, direct scaled cylindrical Bessel functions (AMOS).
    # Common exponential scaling cancels in the ratio even at Im(m*x)>700.
    z = m * x
    d = jve(l - 0.5, z) / jve(l + 0.5, z) - l / z
    f = m * d if pol == 0 else d / m
    j, y = spherical_jn(l, x), spherical_yn(l, x)
    dj, dy = spherical_jn(l, x, True) + j / x, spherical_yn(l, x, True) + y / x
    return -(f * j - dj) / (f * (j + 1j * y) - dj - 1j * dy)


def sphere_worker(folder, x, token, layers, core_fraction, L=5):
    # Enclose every quadrature circle in a cube. The integration stops at x, so
    # its material profile in the integrated ball is an exactly homogeneous sphere.
    from obj_geometry import read_surface

    box = folder / "cube.obj"
    prism(box, [(-2, -2), (2, -2), (2, 2), (-2, 2)])
    v, tri, *_ = read_surface(box)
    surface = folder / "sphere.mesh"
    with surface.open("w") as stream:
        print(core_fraction, 1, 1, len(tri), file=stream)
        np.savetxt(stream, 4 * v[tri].reshape(-1, 9))
    file = folder / f"sphere-{x}-{token}-{layers}.bin"
    subprocess.run(
        [
            str(BINS / "iitm_mesh_cpu"),
            str(surface),
            str(x),
            token,
            str(L),
            str(layers),
            "24",
            str(2 * L + 1),
            "0",
            "-1",
            "cpu",
            str(file),
            "64",
            "sphere-test",
        ],
        check=True,
        env={**os.environ, "OPENBLAS_NUM_THREADS": "1", "OMP_NUM_THREADS": "1"},
    )
    with file.open("rb") as stream:
        stream.readline()
        assert int(stream.readline()) == layers
        block = np.fromfile(stream, np.complex128).reshape((2 * L, 2 * L), order="F")
    m = complex(token.replace("i", "j"))
    expected = np.array([exact_sphere(l, p, x, m) for l in range(1, L + 1) for p in (0, 1)])
    weights = np.repeat(2 * np.arange(1, L + 1) + 1, 2)

    def sections(coeff):
        sca = weights @ abs(coeff) ** 2
        ext = -weights @ coeff.real
        return np.array([sca, ext, ext - sca])

    relative = np.max(abs(sections(block.diagonal()) / sections(expected) - 1))
    error = np.max(abs(block - np.diag(expected))) / np.max(abs(expected))
    return error, relative


def shifted_sphere_check():
    from orientations import waves

    x, L, index = 3., 24, 1.3116+10j
    raw = subprocess.check_output(
        [BINS / "check_shifted_sphere", str(x), str(L), "320", "1.3116+10i"],
        env={**os.environ, "OMP_NUM_THREADS": "1", "OPENBLAS_NUM_THREADS": "1"})
    block = np.frombuffer(raw, complex).reshape((2*L, 2*L), order="F")
    ids = [2*l*(l+1)+pol for l in range(1,L+1) for pol in (0,1)]
    incident = waves(np.array([[0., 0., 1.]]), L)[0][0, ids, 0].conj()
    exact = incident * [exact_sphere(l,p,x,index) for l in range(1,L+1) for p in (0,1)]
    actual = block @ incident
    theta = np.linspace(0, np.pi, 181)
    far = waves(np.column_stack((np.sin(theta), np.zeros_like(theta), np.cos(theta))), L)[0][:, ids, :]
    def intensity(coef):
        return np.sum(abs(np.einsum("tni,n->ti", far, coef))**2, axis=1)
    relative = np.max(abs(intensity(actual)/intensity(exact)-1))
    print(f"Translated absorbing sphere: maximum angular intensity error {100*relative:.4f}%")
    assert relative < .005


def face_normal_check(folder, cuda):
    from average import blocks
    opts = SimpleNamespace(ka=2., index="1.3116+10.0i", aspect=1.65,
                           layer_rule="face-normal", wavelength=.532, fast_layers=False)
    grid = (8, 24, 64)
    dest = folder / "face-normal"
    for s in range(4):
        for p in (0, 1):
            run.execute(dest, grid, (s,p), 9, "cpu", 1, opts)
            assert run.checkpoint(dest, (s,p), grid, opts) == 9
            run.execute(dest, grid, (s,p), 24, "cpu", 1, opts)
    result = run.finish_average(dest, grid, opts, 1)
    summary = json.loads((dest/"summary.json").read_text())
    assert np.isfinite(result).all() and summary["absorption_um2"] > 0
    assert summary["max_column_passivity_violation"] < 1e-12
    radial = SimpleNamespace(**{**vars(opts), "layer_rule": "radial"})
    try:
        run.checkpoint(dest, (0,1), grid, radial)
    except ValueError:
        pass
    else:
        raise AssertionError("radial worker accepted face-normal checkpoint")
    # Cross-check self-conjugate sectors against an independent unprojected solve.
    from unittest.mock import patch
    for s in (0,3):
        for parity in (0,1):
            block = f"s{s}p{parity}.bin"
            def values(root):
                with (root/block).open("rb") as f:
                    assert f.readline().startswith(b"IITMFAC2 ") and int(f.readline())==24
                    return np.fromfile(f, complex)
            saved = values(dest)
            full = folder / "full-normal-sector"
            with patch.dict(os.environ, {"IITM_FULL_SECTORS": "1"}):
                run.execute(full, grid, (s,parity), 24, "cpu", 1, opts)
            assert np.allclose(saved, values(full), rtol=2e-10, atol=1e-12)
            if cuda:
                gpu = folder / "gpu-normal-sector"
                run.execute(gpu, grid, (s,parity), 24, "cuda", 1, opts)
                assert np.allclose(saved, values(gpu), rtol=2e-10, atol=1e-12)
    # At first order in susceptibility both material rules give the same amplitude.
    # Resolve both sets of polar panels before comparing normalization and TE/TM phase.
    first_order = []
    for rule in ("radial", "face-normal"):
        dilute = SimpleNamespace(**{**vars(opts), "index": "1.00001+0.00001i", "layer_rule": rule})
        small = folder / ("dilute-" + rule)
        run.execute(small, (8,24,512), (1,0), 24, "cpu", 1, dilute)
        with (small/"s1p0.bin").open("rb") as f:
            f.readline()
            f.readline()
            first_order.append(np.fromfile(f, complex))
    assert np.linalg.norm(first_order[1]-first_order[0]) < 3e-5*np.linalg.norm(first_order[0])
    for _, _, t, mirrored in blocks(dest):
        if not mirrored:
            loss = -(t+t.conj().T)/2 - t.conj().T @ t
            assert np.linalg.eigvalsh(loss)[0] >= -1e-12


def main():
    with tempfile.TemporaryDirectory() as name:
        w = Path(name)
        shifted_sphere_check()
        face_normal_check(w, "--cuda" in sys.argv)
        for token in ("1.3116+0.02i", "1.3116+10i"):
            # Isolate the core, then exercise a finite shell with independent radial grids.
            core = sphere_worker(w, 1.3, token, 2, 1 - 1e-12)
            coarse = sphere_worker(w, 1.3, token, 64, 0.55)
            fine = sphere_worker(w, 1.3, token, 256, 0.55)
            print(f"sphere {token} core {core}, coarse {coarse}, fine {fine}", flush=True)
            assert max(core) < 1e-10 and max(fine) < 0.002
            assert fine[0] < coarse[0] and fine[1] < coarse[1]
        large = sphere_worker(w, 20.0, "1.3116+10i", 2, 1 - 1e-12, L=36)
        print(f"sphere ka=20, equated truncation L=36: {large}", flush=True)
        assert max(large) < 1e-9
        deep = sphere_worker(w, 80.0, "1.3116+10i", 2, 1 - 1e-12)
        assert max(deep) < 1e-8
        phi = np.arange(6) * np.pi / 3
        path = w / "hex.obj"
        prism(path, np.column_stack((np.cos(phi), np.sin(phi))))
        solutions = []
        for tag, sym, dev in [("hex", "auto", "cpu"), ("full", "none", "cpu")] + (
            [("cuda", "auto", "cuda"), ("obj-cuda", "none", "cuda")] if "--cuda" in sys.argv else []
        ):
            dest = w / tag
            args = [
                "-o",
                str(dest),
                "-k",
                "1",
                "--shape",
                str(path),
                "--symmetry",
                sym,
                "-n",
                "1.3116+10i",
                "--case",
                "5",
                "48",
                "96",
                "-d",
                dev,
                "-j",
                "2",
            ]
            grid = dest / "L5-r48-t96"
            if tag == "cuda":
                # Exercise the CUDA worker without waiting for the production scheduler's idle-GPU policy.
                opts = SimpleNamespace(
                    ka=1.0,
                    index="1.3116+10i",
                    aspect=2 / np.sqrt(3),
                    fast_layers=False,
                    wavelength=0.532,
                )
                for sector in range(4):
                    for parity in (0, 1):
                        run.execute(grid, (5, 48, 96), (sector, parity), 48, "cuda", 1, opts)
                run.finish_average(grid, (5, 48, 96), opts, 1)
            else:
                assert run.main(args) in (None, 0)
            summary = json.loads((grid / "summary.json").read_text())
            assert 0 < summary["absorption_um2"] < summary["extinction_um2"]
            assert summary["max_column_passivity_violation"] < 1e-10
            assert "energy_balance_relative" not in summary
            with np.load(grid / "mueller.npz") as f:
                solutions.append(f["mueller_um2_per_sr"])
            if tag == "hex":
                stamp = (grid / "s0p0.bin").stat().st_mtime_ns
                assert run.main(args) in (None, 0)
                assert (grid / "s0p0.bin").stat().st_mtime_ns == stamp

        def delta(a, b):
            return np.max(abs(a - b) / b[:, 0, 0, None, None])

        assert delta(solutions[0], solutions[1]) < 0.01
        if "--cuda" in sys.argv:
            assert delta(solutions[0], solutions[2]) < 1e-9 and delta(solutions[1], solutions[3]) < 1e-9
        print("Absorbing hexagonal prism, full OBJ and passivity checks passed.")


if __name__ == "__main__":
    main()
