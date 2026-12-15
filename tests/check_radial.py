"""Small full-sector and restart checks for midpoint column layers."""
import os
from pathlib import Path
import subprocess
import sys
import tempfile

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "experiments/radial_order"))
from average_order import average_order
from staged_column import saved_layer

BIN = Path(os.environ.get("IITM_TEST_BIN", ROOT / "build"))
ASPECT = 1.6495721976846451


def block(dest, nr, sector=1, parity=0, device="cpu", order=12, stop=None, **options):
    env = dict(os.environ, OPENBLAS_NUM_THREADS="1", OMP_NUM_THREADS="1", IITM_FAST_LAYERS="1",
               IITM_POLAR_FROZEN="1", IITM_RADIAL_NESTED="1", IITM_CHECKPOINT_EVERY=str(nr), IITM_HEX_SHAPE="prism")
    if device == "cuda":
        env.update(IITM_CUDA_CHART="1", IITM_CHART_REQUIRED="1", IITM_CHART_FINISH="final")
    env.update(options)
    args = [BIN / f"iitm_hex_{device}", "6", "1.3116", str(ASPECT), str(order), str(nr), "96",
            str(sector), str(parity), device, dest, str(stop or nr), "midpoint"]
    return args, env


def run(settings, fail=False):
    args, env = settings
    proc = subprocess.run(args, env=env, text=True, capture_output=True)
    assert bool(proc.returncode) == fail, proc.stderr
    return proc.stderr


def read(path):
    with path.open("rb") as f:
        header = f.readline().split()
        assert header[0] == b"IITMHEX5" and int(f.readline()) == int(header[5])
        return np.fromfile(f, np.complex128)


def dispersion(root, gpu=False):
    """Check all mirror parities, the standing and outgoing backends, and checkpoint isolation."""
    def solve(folder, s, p, stop=32, device="cpu", direct=False, rule="dispersion", **kwargs):
        args, env = block(folder, 32, s, p, device, order=15, stop=stop,
                          IITM_POLAR_FROZEN="0", IITM_RADIAL_NESTED="0", **kwargs)
        args[-1] = rule
        if direct:
            env.pop("IITM_FAST_LAYERS")
        return args, env

    def load(filename):
        with filename.open("rb") as f:
            assert f.readline().split()[0] == b"IITMHEX6" and int(f.readline()) == 32
            return np.fromfile(f, np.complex128)

    reference = root / "phase-reference"
    candidate = root / "phase-test"
    for s in range(4):
        for p in (0, 1):
            name = f"s{s}p{p}.bin"
            run(solve(reference, s, p, direct=True))
            settings = dict(device="cuda" if gpu else "cpu")
            run(solve(candidate, s, p, stop=16, **settings))
            assert "incompatible" in run(solve(candidate, s, p, rule="midpoint", **settings), fail=True)
            run(solve(candidate, s, p, **settings))
            x, y = load(reference / name), load(candidate / name)
            assert np.linalg.norm(y-x) / np.linalg.norm(x) < (1.e-4 if gpu else 2.e-11)
    plan = dict(ka=6, index=1.3116, aspect=ASPECT, nr=32, nt=96, radial_grid="dispersion")
    assert saved_layer(candidate / "s0p0.bin", plan, 15, 0, 0, 32) == 32
    average_order(candidate, root / "phase-avg", 14, .532, 1)
    assert np.isfinite(np.load(root / "phase-avg/mueller.npz")["mueller_um2_per_sr"]).all()
    # Ensure this path has an observable effect and the correction decreases under refinement.
    diffs = []
    for nr in (32, 64):
        values = []
        for rule in ("dispersion", "midpoint"):
            folder = root / f"case-{nr}-{rule}"
            args, env = block(folder, nr, 1, order=15, IITM_POLAR_FROZEN="0", IITM_RADIAL_NESTED="0")
            args[-1] = rule
            run((args, env))
            with (folder / "s1p0.bin").open("rb") as f:
                f.readline()
                f.readline()
                values.append(np.fromfile(f, np.complex128))
        diffs.append(np.linalg.norm(values[0]-values[1]))
    assert 0 < diffs[1] < .45 * diffs[0]
    assert "dispersion" in run(solve(root / "bad-profile", 0, 0, IITM_HEX_SHAPE="droxtal"), fail=True)
    args, env = solve(root / "bad-frozen", 0, 0)
    env["IITM_POLAR_FROZEN"] = "1"
    assert "dispersion" in run((args, env), fail=True)


def cpu(root):
    dispersion(root)
    from hybrid_column import unsplit_options
    assert unsplit_options({}, True) == dict(IITM_UNSPLIT_ORTHO="0", IITM_RADIAL_NOPIVOT="0")
    assert unsplit_options(dict(unsplit_ortho=12, radial_no_pivot=True), True) == dict(
        IITM_UNSPLIT_ORTHO="12", IITM_RADIAL_NOPIVOT="1")
    for args, gpu in ((dict(unsplit_ortho=17), True), (dict(unsplit_ortho=12), False),
                      (dict(shape="bullet", radial_no_pivot=True), True),
                      (dict(radial_no_pivot="false"), True)):
        try:
            unsplit_options(args, gpu)
        except ValueError:
            pass
        else:
            raise AssertionError("Invalid unsplit settings accepted")
    # Use enough modes and angles to exercise the single-worker BLAS path.
    for s in (1, 2):
        test, control = root / f"grouped{s}", root / f"pairs{s}"
        for dest, method in ((test, "auto"), (control, "pairs")):
            run(block(dest, 24, s, order=32, IITM_MATERIAL_ASSEMBLY=method))
        name = f"s{s}p0.bin"
        np.testing.assert_allclose(read(test / name), read(control / name), atol=2e-12, rtol=2e-11)
    for nr in (24, 48, 96):
        dest = root / str(nr)
        for s in range(4):
            for p in (0, 1):
                run(block(dest, nr, s, p))
        average_order(dest, root / f"avg{nr}", 12, .532, 1)
    # Exercise multiple stripes, including a cut in a degree and the m=0 modes.
    for sector in (0, 3):
        prefix = f"s{sector}p0.bin"
        mirror, full = root / f"mirror{sector}", root / f"full{sector}"
        run(block(mirror, 24, sector, order=24, stop=12))
        run(block(mirror, 24, sector, order=24))
        run(block(full, 24, sector, order=24, IITM_FULL_SECTORS="1"))
        np.testing.assert_allclose(read(mirror / prefix), read(full / prefix), atol=2e-12, rtol=2e-11)
        # A completed file must pass the size check even if no work remains.
        with (mirror / prefix).open("ab") as stream:
            stream.write(b"x")
        assert "incompatible" in run(block(mirror, 24, sector, order=24), fail=True)
    run(block(root / "resume", 48, stop=16))
    wrong = run(block(root / "resume", 48, IITM_RADIAL_NESTED="0"), fail=True)
    assert "incompatible" in wrong
    run(block(root / "resume", 48))
    np.testing.assert_allclose(read(root / "resume/s1p0.bin"), read(root / "48/s1p0.bin"),
                               atol=2e-12, rtol=2e-11)
    assert "frozen" in run(block(root / "droxtal", 48, IITM_HEX_SHAPE="droxtal"), fail=True)
    plan = dict(ka=6, index=1.3116, aspect=ASPECT, nr=48, nt=96, radial_grid="midpoint", polar_frozen=True, radial_nested=True)
    assert saved_layer(root / "48/s1p0.bin", plan, 12, 1, 0, 48) == 48
    average_order(root / "48", root / "extra", 12, .532, 1, coarse=root / "24")
    try:
        average_order(root / "96", root / "wrong", 12, .532, 1, coarse=root / "24")
    except ValueError as exc:
        assert "matching" in str(exc)
    else:
        raise AssertionError("non-doubled layers accepted")
    def error(name):
        def data(f):
            return np.load(root / f / "mueller.npz")["mueller_um2_per_sr"]
        ref = data("avg96")
        return np.max(np.abs(data(name) - ref) / ref[:, 0, 0, None, None])
    assert error("extra") < error("avg48") < .01
    print("Frozen quadrature, resume, SO(3) and extrapolation passed", error("avg48"), error("extra"))
    import staged_column
    trial = root / "paired"
    config = dict(ka=6, index=1.3116, aspect=ASPECT, nr=48, nt=96, stages=[(12,48)],
                  output=trial, threads=1, wavelength=.532, richardson=True)
    stats = staged_column.run(**config)
    assert stats["richardson"] and stats["matrix_s"] >= stats["coarse_matrix_s"] > 0
    assert (trial / "coarse/s1p0.bin").exists()
    staged_column.run(**config, resume=True)
    np.testing.assert_allclose(np.load(trial / "average-L12/mueller.npz")["mueller_um2_per_sr"],
                               np.load(root / "extra/mueller.npz")["mueller_um2_per_sr"],
                               rtol=1e-10, atol=1e-12)
    try:
        staged_column.run(**dict(config, stages=[(10,25),(12,48)], output=root/"invalid"))
    except ValueError as exc:
        assert "even" in str(exc)
    else:
        raise AssertionError("odd layer endpoint accepted")


def cuda(root):
    dispersion(root, gpu=True)
    for s in (0, 1, 3):
        prefix = f"s{s}p0"
        dest, restart = root / f"gpu{s}", root / f"resume{s}"
        restart.mkdir()
        args, env = block(dest, 96, s, device="cuda", order=30, IITM_CHART_SAVE_EVERY="48")
        # Save a link to the committed snapshot while the original run finishes.
        # The second run must recover without a portable T checkpoint.
        snap = restart / (prefix + ".chart-step")
        with subprocess.Popen(args, env=env, stderr=subprocess.PIPE, stdout=subprocess.DEVNULL,
                              text=True) as proc:
            for line in proc.stderr:
                if "chart snapshot saved at layer 48" in line:
                    os.link(dest / snap.name, snap)
            assert proc.wait() == 0 and snap.exists()
        resumed = block(restart, 96, s, device="cuda", order=30, IITM_CHART_SAVE_EVERY="48")
        assert "resumed at layer 48" in run(resumed)
        assert not snap.exists()
        exact = root / f"cpu{s}"
        run(block(exact, 96, s, order=30))
        a, b, ref = [read(f / (prefix + ".bin")) for f in (dest, restart, exact)]
        err = np.linalg.norm(a-ref)/np.linalg.norm(ref)
        drift = np.linalg.norm(a-b)/np.linalg.norm(a)
        assert err < 1e-4 and drift < 1e-6, (s, err, drift)
        print("GPU chart, sector", s, "error vs CPU", err, "restart drift", drift)
    for s in (1, 2, 3):
        base, accelerated = root / f"default{s}", root / f"unsplit{s}"
        settings = dict(nr=96, sector=s, order=30, device="cuda", IITM_CHART_LOG="1")
        run(block(base, **settings))
        log = run(block(accelerated, **settings, IITM_UNSPLIT_ORTHO="12", IITM_RADIAL_NOPIVOT="1"))
        assert ("radial LU" in log) == (s in (1, 2))
        if s != 3:
            # Radial conditioning may cap the first doubling below eight.
            # Check that the schedule actually expands and respects the cap.
            intervals = [int(line.split()[-1]) for line in log.splitlines() if "next interval" in line]
            assert "dominant" in log and intervals
            assert 1 <= min(intervals) < max(intervals) <= 12 and max(intervals) >= 8, intervals
        name = f"s{s}p0.bin"
        dense, fast = read(base / name), read(accelerated / name)
        error = np.linalg.norm(dense-fast) / np.linalg.norm(dense)
        assert error < 1.e-4, (s, error)
        print("Adaptive CUDA sector", s, "relative error", error)
    # A broken second mirror snapshot must fall back to both portable parts.
    folder = root / "fallback"
    settings = block(folder, 48, 0, device="cuda", order=22)
    run(block(folder, 48, 0, device="cuda", order=22, stop=24))
    path = folder / "s0p0.bin"
    with path.open("ab") as stream:
        stream.write(b"x")
    assert "incompatible" in run(settings, fail=True)
    with path.open("r+b") as stream:
        stream.truncate(path.stat().st_size-1)
    (folder / "s0p0.chart1").write_bytes(b"truncated")
    log = run(settings)
    assert log.count("conditioned in FP64") == 2, log
    run(block(root / "reference", 48, 0, order=22))
    ref = read(root / "reference/s0p0.bin")
    assert np.linalg.norm(read(path)-ref) / np.linalg.norm(ref) < 1e-4


if __name__ == "__main__":
    with tempfile.TemporaryDirectory() as tmp:
        (cuda if "--cuda" in sys.argv else cpu)(Path(tmp))
