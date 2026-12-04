"""Small regressions for mirror-sector projection, checkpoint resume and compact SO(3)."""

import os
from pathlib import Path
import subprocess
import sys
import tempfile
from unittest.mock import patch
import numpy as np

here = Path(os.environ.get("IITM_TEST_BIN", Path(__file__).resolve().parents[1] / "build"))
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
import average as so3
import size_series as series
from types import SimpleNamespace


def sector(folder, sector, parity, stop, split, full_q=False, fast=False, aspect=1.6495721976846451,
           order=12, dense_shells=False):
    env = dict(os.environ, OPENBLAS_NUM_THREADS="1", OMP_NUM_THREADS="1")
    if fast:
        env["IITM_FAST_LAYERS"] = "1"
        env["IITM_RHS_TILE"] = "3"  # Exercise short final tiles and both checkpoint charts.
    else:
        env.pop("IITM_FAST_LAYERS", None)
    if dense_shells:
        env["IITM_DENSE_SHELLS"] = "1"
    else:
        env.pop("IITM_DENSE_SHELLS", None)
    if full_q:
        env["IITM_FULL_Q"] = "1"
    else:
        env.pop("IITM_FULL_Q", None)
    if split:
        env.pop("IITM_FULL_SECTORS", None)
    else:
        env["IITM_FULL_SECTORS"] = "1"
    subprocess.run(
        [
            here / "iitm_hex_cpu",
            "6",
            "1.3116",
            str(aspect),
            str(order),
            "24",
            "64",
            str(sector),
            str(parity),
            "cpu",
            folder,
            str(stop),
            "fitted",
        ],
        env=env,
        stdout=subprocess.DEVNULL,
        check=True,
    )
    with (folder / f"s{sector}p{parity}.bin").open("rb") as f:
        f.readline()
        if int(f.readline()) != stop:
            raise ValueError("unexpected checkpoint layer")
        return np.fromfile(f, np.complex128)


def quadrature_support(folder):
    # Reference trace and azimuth-changing coefficient from the unpruned quadrature.
    cases = [
        (0.25, 10, -4.688413606821902 + 2.624343861554458j, -0.031971033992149 - 0.031771287397299j),
        (4.0, 4, -5.765165625194506 + 3.038944404435864j, -0.001829603398361 - 0.004053949609966j),
    ]
    for aspect, col, trace, coupling in cases:
        data = sector(folder / f"aspect-{aspect}", 1, 1, 24, True, fast=True, aspect=aspect)
        n = int(np.sqrt(data.size))
        block = data.reshape((n, n), order="F")
        np.testing.assert_allclose([block.trace(), block[1, col]], [trace, coupling], rtol=1e-10, atol=1e-13)


def reduced_shell_error(folder):
    worst = 0.
    for s, aspect in ((0, 0.4), (1, 1.6495721976846451)):
        ref = sector(folder / f"dense-{s}", s, 1, 24, True, fast=True, aspect=aspect, order=40, dense_shells=True)
        dst = folder / f"reduced-{s}"
        sector(dst, s, 1, 16, True, fast=True, aspect=aspect, order=40)
        actual = sector(dst, s, 1, 24, True, fast=True, aspect=aspect, order=40)
        worst = max(worst, np.linalg.norm(actual - ref) / np.linalg.norm(ref))
    return worst


def mirror_error(folder):
    worst = 0.0
    for s in range(4):
        for p in (0, 1):
            ref = sector(folder / "plain", s, p, 24, False, full_q=True)
            split = sector(folder / "split", s, p, 24, True)
            sector(folder / "resume", s, p, 8, False, full_q=True)
            resumed = sector(folder / "resume", s, p, 24, True)
            sector(folder / "standing", s, p, 8, True, fast=True)
            standing = sector(folder / "standing", s, p, 24, True, fast=True)
            for block in (split, resumed, standing):
                worst = max(worst, np.linalg.norm(block - ref) / np.linalg.norm(ref))
    return worst


def handoff_error(folder):
    # A mixed-precision checkpoint can slightly violate lossless unitarity.
    # Both continuations must preserve exactly the same incoming complex field.
    source = folder / "handoff-input"
    sector(source, 1, 0, 8, True)
    checkpoint = source / "s1p0.bin"
    with checkpoint.open("rb") as stream:
        header = stream.readline() + stream.readline()
        values = np.fromfile(stream, np.complex128)
    values[0] += 3e-5 + 2e-5j
    results = []
    for name, fast in (("complex", False), ("standing", True)):
        dest = folder / ("handoff-" + name)
        dest.mkdir()
        with (dest / checkpoint.name).open("wb") as stream:
            stream.write(header)
            values.tofile(stream)
        results.append(sector(dest, 1, 0, 16, True, fast=fast))
    return np.linalg.norm(results[0] - results[1]) / np.linalg.norm(results[0])


def compact_error(folder):
    order = 7
    az = np.array([m % 6 for l in range(1, order + 1) for m in range(-l, l + 1)])
    local = np.array([np.sum(az[:i] == value) for i, value in enumerate(az)])
    full = np.zeros((2, len(az), 2, len(az)), complex, order="F")
    compact = np.zeros((2, max(local) + 1, 2, len(az)), complex, order="F")
    rng = np.random.default_rng(42)
    for j in range(len(az)):
        for i in np.flatnonzero(az == az[j]):
            block = rng.normal(size=(2, 2)) + 1j * rng.normal(size=(2, 2))
            full[:, i, :, j] = compact[:, local[i], :, j] = block
    angles = np.linspace(0, np.pi, 19)
    angles.tofile(folder / "theta")
    result = []
    for matrix, flags in ((full, []), (compact, ["compact"])):
        matrix.ravel(order="F").tofile(folder / "matrix")
        subprocess.run(
            [
                here / "compact_so3",
                str(order),
                str(len(angles)),
                folder / "matrix",
                folder / "theta",
                folder / "result",
                "6",
                *flags,
            ],
            env=dict(os.environ, OMP_NUM_THREADS="2"),
            check=True,
        )
        result.append(np.fromfile(folder / "result"))
    return np.max(abs(result[0] - result[1]))


def check_native_average(folder):
    binary = here / "compact_so3"
    assert so3.supports_native_blocks(binary)
    plain = folder / "plain"
    angles = np.linspace(0, 180, 19)
    def evaluate():
        diagnostics = {}
        csca = so3.average(plain, .532, binary, 2, angles, diagnostics)
        with np.load(plain / "mueller.npz") as result:
            return result["mueller_um2_per_sr"], [csca, *diagnostics.values()]
    with patch.object(so3, "supports_native_blocks", return_value=False):
        reference, reference_diagnostics = evaluate()
    native, diagnostics = evaluate()
    np.testing.assert_array_equal(native, reference)
    np.testing.assert_allclose(diagnostics, reference_diagnostics, rtol=2e-13, atol=1e-14)


def check_series_restart(folder):
    # The first average may finish in the background. Retain its blocks until
    # both outputs are validated and do not launch a conditional third grid.
    cases = [(120, 10, 12), (121, 12, 14), (122, 14, 16)]
    options = SimpleNamespace(average_gib=46, native_blocks=True)
    row = dict(node=1, **series.physical(6.5))
    data = np.ones((1801, 7))
    data[:, 0] = np.linspace(0, 180, len(data))
    data[:, 3] = 0.8
    scheduled = []
    def solve(case, opts, node_dir, qualified, pool, pending):
        scheduled.append((pool is not None, pending is not None))
        dest = node_dir / 'L{}-r{}-t{}'.format(*case)
        dest.mkdir()
        (dest / 's0p0.bin').touch()
        np.savetxt(dest/'mueller.csv', data, delimiter=',', header='theta and elements')
        return pool.submit(data.copy) if pool is not None else data
    with patch.object(series, 'grids', return_value=cases), patch.object(series, 'available_ram', return_value=64*series.GIB), patch.object(series, 'run_case', side_effect=solve):
        series.run_node(folder, row, [], options, [])
        assert row['state'] == 'average_checked_1pct'
        assert (folder / 'node-001/L120-r10-t12/series_average.json').exists()
        assert not (folder / 'node-001/L120-r10-t12/s0p0.bin').exists()
        assert (folder / 'node-001/L121-r12-t14/s0p0.bin').exists()
        series.run_node(folder, row, [], options, [])
        assert scheduled == [(True, False), (False, True)]


def check_cuda_angles(folder):
    for case, (aspect, sector, fitted, tiled) in enumerate((
        (.25, 0, True, False), (1.6495721976846451, 1, True, False),
        (4., 3, True, True), (1.2, 2, False, False),
    )):
        outputs = []
        for host in (True, False):
            dest = folder / f"cuda-{case}-{int(host)}"
            dest.mkdir()
            env = dict(os.environ, IITM_FAST_LAYERS="1", OMP_NUM_THREADS="2")
            if host:
                env["IITM_HOST_ANGLES"] = "1"
            else:
                env.pop("IITM_HOST_ANGLES", None)
            if tiled:
                env["IITM_CUDA_TILE"] = "13"
            else:
                env.pop("IITM_CUDA_TILE", None)
            for stop in (9, 32):
                cmd = [here / "iitm_hex_cuda", "6", "1.3116", str(aspect), "24",
                       "32", "96", str(sector), "0", "cuda", dest, str(stop)]
                subprocess.run(cmd + (["fitted"] if fitted else []), env=env,
                               check=True, stdout=subprocess.DEVNULL)
            with (dest / f"s{sector}p0.bin").open("rb") as f:
                f.readline()
                assert int(f.readline()) == 32
                outputs.append(np.fromfile(f, np.complex128))
        np.testing.assert_array_less(np.linalg.norm(outputs[1]-outputs[0]),
                                     1e-5*np.linalg.norm(outputs[0]))


if __name__ == "__main__":
    with tempfile.TemporaryDirectory() as name:
        folder = Path(name)
        if sys.argv[1:] == ["--cuda"]:
            check_cuda_angles(folder)
            print("CUDA angular recurrence, mirror, tiling and checkpoint checks passed")
            sys.exit(0)
        quadrature_support(folder)
        reduced = reduced_shell_error(folder)
        mirror = mirror_error(folder)
        handoff = handoff_error(folder)
        compact = compact_error(folder)
        check_native_average(folder)
        check_series_restart(folder)
        print(
            f"Mirror and restart error {mirror:.3e}, mixed checkpoint error {handoff:.3e}, "
            f"compact average maximum difference {compact:.3e}, reduced shells {reduced:.3e}"
        )
        if not (max(mirror, handoff, compact, reduced) < 1e-12):
            raise SystemExit(1)
