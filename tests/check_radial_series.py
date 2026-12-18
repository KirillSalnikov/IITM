"""Small CPU/CUDA checks for shell polynomials and the mixed-grid sum."""

import json
import os
import subprocess
import sys
import tempfile
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "experiments/radial_series"))
from combine import combine, header, lossless
from compare import ASPECT, BLOCKS
from extrapolate import write_pair
from matrix_error import compare_blocks
from replay200 import difference, timings
from report import metrics
from so3_budget import degree_power, select_order

BIN = Path(os.environ.get("IITM_TEST_BIN", ROOT / "build"))


def solve(
    folder,
    order=16,
    nr=48,
    series=0.0,
    sector=1,
    parity=0,
    stop=None,
    fail=False,
    method="neumann",
    device="cpu",
    growth=False,
    phase=False,
    contact=0.0,
    grid="midpoint",
    ka=6,
    concentration=0.0,
    storage="resident",
    interpolation=0.0,
    inner=False,
    nt=96,
    seed=None,
):
    env = dict(
        {k: v for k, v in os.environ.items() if not k.startswith("IITM_")},
        IITM_FAST_LAYERS="1",
        IITM_RADIAL_SERIES=str(series),
        IITM_RADIAL_LOG="1",
        IITM_RADIAL_METHOD=method,
        IITM_PHASE_FIT="1" if phase else "0",
        IITM_CONTACT_MIX=str(contact),
        IITM_CHECKPOINT_EVERY=str(nr),
        OMP_NUM_THREADS="1",
        OPENBLAS_NUM_THREADS="1",
    )
    if seed is not None:
        env["IITM_BENCH_SEED"] = str(seed)
    if device == "cuda":
        env.update(
            IITM_CUDA_CHART="1",
            IITM_CHART_REQUIRED="1",
            IITM_CUDA_TF32_PRODUCTS="0",
            IITM_CHART_LOG="1",
        )
    env["IITM_CHART_CONCENTRATION"] = str(concentration)
    env["IITM_CHART_ID"] = str(interpolation)
    env["IITM_CHART_ID_INNER"] = "1" if inner else "0"
    if storage in ("tiles", "host"):
        env["IITM_CHART_TILE"] = "64"
    if storage == "host":
        env["IITM_CHART_HOST_FROM"] = "1"
    if growth:
        env["IITM_CHART_GROWTH"] = "1"
    cmd = [
        BIN / f"iitm_hex_{device}",
        str(ka),
        "1.3116",
        str(ASPECT),
        str(order),
        str(nr),
        str(nt),
        str(sector),
        str(parity),
        device,
        folder,
        str(stop or nr),
        grid,
    ]
    r = subprocess.run(cmd, check=False, capture_output=True, env=env, text=True)
    assert bool(r.returncode) == fail, r.stderr
    return r.stderr + r.stdout


def check_concentration():
    from vector_id import factors, interpolant
    from vector_probe import gram
    from vector_response import dense, reduced

    # Both vector-polarization conventions have unit energy on a full sphere.
    for sector, parity in ((1, 0), (2, 1)):
        _, t, r, _, _ = gram(24, 64, 0.0, sector, parity)
        for k in (t, r):
            assert np.max(abs(k - np.eye(len(k)))) < 1.0e-11
    _, t, r, pol, m = gram(36, 80, 0.65)
    _, t1, r1, _, _ = gram(36, 80, 0.8)
    for k, j, az in ((t, t1, m), (r, r1, m[pol])):
        assert np.linalg.eigvalsh(k - j)[0] > -1.0e-10
        idx, h = factors(interpolant(k, az, 1.0e-6), len(k))
        assert len(idx) < len(k) and np.array_equal(h[idx], np.eye(len(idx)))
        d = np.eye(len(k))
        d[:, idx] -= h
        assert np.max(np.diag(d @ j @ d.T)) <= 1.00001e-6

    rng = np.random.default_rng(42)
    ht = rng.normal(size=(len(t), 9)) / np.sqrt(len(t))
    hr = rng.normal(size=(len(r), 7)) / np.sqrt(len(r))
    bt = t[:9, :9]
    br = r[:7, :7]
    c = rng.normal(size=len(r))
    ft = rng.normal(size=(len(t), 4))
    fr = rng.normal(size=(len(r), 4))
    expected = dense(ht @ bt @ ht.T, hr @ br @ hr.T, pol, c, ft, fr)
    actual = reduced(bt, br, ht, hr, pol, c, ft, fr)
    for x, y in zip(actual, expected, strict=True):
        assert np.linalg.norm(x - y) < 1.0e-11 * np.linalg.norm(y)
    print("Vector concentration, nested masks and coupled response passed")


def check_replay(root):
    log = """s3p0 layer 751/1200 seconds 9
chart part 0 layer 1 pivot_ratio 2 next interval 4
chart part 1 layer 1 pivot_ratio 2 next interval 4
s3p0 layer 752/1200 seconds 0.9
s3p0 layer 753/1200 seconds 0.1
s3p0 layer 754/1200 seconds 2"""
    stats = timings(log, 750, 754, 14)
    assert stats["middle_s"] == 1 and stats["middle_s_with_ortho"] == 0.9
    assert stats["middle_steps_with_ortho"] == 1 and stats["orthogonalizations"] == 2
    with np.testing.assert_raises_regex(RuntimeError, "layer number"):
        timings(log.replace("752/", "753/"), 750, 754, 14)
    with np.testing.assert_raises_regex(RuntimeError, "incomplete"):
        timings(log, 750, 755, 14)

    source = root / "source"
    solve(source, stop=12)
    seed = source / "s1p0.bin"
    before = seed.read_bytes()
    target = root / "replay"
    opts = {"series": 0.001, "method": "spectral"}
    log = solve(target, stop=16, seed=seed, **opts)
    assert "layer 13/48" in log and "layer 12/48" not in log
    assert "incompatible" in solve(target, fail=True, **opts)
    assert "fresh output" in solve(target, seed=seed, fail=True, **opts)
    assert "fresh output" in solve(source, seed=seed, fail=True, **opts)
    assert "radial series" in solve(root / "no-series", seed=seed, fail=True)
    stale = root / "stale"
    stale.mkdir()
    temp = stale / "s1p0.tmp"
    temp.write_bytes(before)
    assert "fresh output" in solve(stale, seed=temp, fail=True, **opts)
    assert temp.read_bytes() == before
    assert "incompatible" in solve(
        root / "wrong-order", seed=seed, order=18, fail=True, **opts
    )
    assert "nonempty interval" in solve(
        root / "empty", seed=seed, stop=12, fail=True, **opts
    )
    # Compare both the accumulated matrix and its change from layer 12.
    reference = root / "exact"
    solve(reference, stop=16)
    ref = reference / seed.name
    trial = target / seed.name
    total, update = difference(ref, trial, seed)

    def values(path):
        with path.open("rb") as f:
            f.readline()
            f.readline()
            return np.fromfile(f, np.complex128)

    a, b, c = map(values, (ref, trial, seed))
    delta = 100 * np.linalg.norm(a - b)
    np.testing.assert_allclose(total, delta / np.linalg.norm(a))
    np.testing.assert_allclose(update, delta / np.linalg.norm(a - c))
    assert difference(ref, trial, None) == (total, None)
    with np.testing.assert_raises_regex(ValueError, "Mismatched outputs"):
        difference(ref, seed, None)
    assert before == seed.read_bytes()


def check(root):
    check_concentration()
    check_replay(root)
    for x in (-1, "nan", 0.01, 1.0e-6):
        assert "IITM_CHART_ID" in solve(root / "bad-id", interpolation=x, fail=True)
    assert "IITM_CHART_ID_INNER" in solve(root / "bad-inner", inner=True, fail=True)
    name = "s1p0.bin"
    assert "lossless CUDA prism" in solve(root / "bad", concentration=1e-6, fail=True)
    for cutoff in (-0.1, 0.02, "nan", "5e-5x"):
        assert "local cutoff" in solve(root / "bad", concentration=cutoff, fail=True)
    assert "chart growth" in solve(root / "bad", growth=True, fail=True)
    solve(root / "ref")
    log = solve(root / "fallback", series="1e-30")
    assert "terms=0" in log
    assert (root / "fallback" / name).read_bytes() == (root / "ref" / name).read_bytes()
    log = solve(root / "two", series=0.002)
    assert "terms=1" in log and "terms=2" in log
    log = solve(root / "three", series=1.0e-6)
    assert "terms=3" in log
    _, a = header(root / "ref" / name)
    for method in ("chebyshev", "anchored", "spectral"):
        log = solve(root / method, series=0.00005, method=method)
        assert f"radial {method}" in log and "terms=2" in log
        assert "incompatible" in solve(root / method, series=0.00005, fail=True)
        assert "positive radial tolerance" in solve(
            root / "bad", method=method, fail=True
        )
        log = solve(root / (method + "-lu"), series=1.0e-30, method=method)
        assert "terms=0" in log
        assert (root / (method + "-lu") / name).read_bytes() == (
            root / "ref" / name
        ).read_bytes()
    assert "IITM_RADIAL_METHOD" in solve(root / "bad", method="oops", fail=True)
    for folder in ("two", "three", "chebyshev", "anchored", "spectral"):
        _, b = header(root / folder / name)
        assert np.linalg.norm(b - a) / np.linalg.norm(a) < 1.0e-3
    assert "incompatible" in solve(root / "two", series=1.0e-6, fail=True)
    assert "incompatible" in solve(root / "two", series=0, fail=True)
    assert "compatible" in solve(root / "ref", series=0.002, fail=True)
    for bad in ("nan", "-1", "1e-3foo", "0.1"):
        assert "IITM_RADIAL_SERIES" in solve(root / "bad", series=bad, fail=True)
    solve(root / "resume", series=0.002, stop=24)
    solve(root / "resume", series=0.002)
    _, b = header(root / "resume" / name)
    assert (
        np.linalg.norm(b - header(root / "two" / name)[1]) / np.linalg.norm(a) < 1.0e-9
    )
    options = {
        "phase": True,
        "contact": 0.08,
        "grid": "dispersion",
        "method": "spectral",
        "series": 0.001,
    }
    solve(root / "flow", **options)
    solve(root / "flow-resume", stop=24, **options)
    solve(root / "flow-resume", **options)
    x, y = (header(root / d / name)[1] for d in ("flow", "flow-resume"))
    assert np.linalg.norm(x - y) < 1.0e-9 * np.linalg.norm(x)
    for update in ({"phase": False}, {"contact": 0.0}):
        assert "incompatible" in solve(root / "flow", fail=True, **(options | update))
    assert "require dispersion" in solve(root / "bad", phase=True, fail=True)
    for value in ("nan", "foo", "-1", 1.01):
        assert "IITM_CONTACT_MIX" in solve(root / "bad", contact=value, fail=True)
    for folder, order, nr in (("large", 14, 20), ("coarse", 10, 20), ("fine", 10, 40)):
        for s, p in BLOCKS:
            solve(root / folder, order, nr, sector=s, parity=p)
    power = degree_power(root / "large")
    # Independent prefix norms on dense slices, including both partner sectors.
    for q in (2, 7, 10, 14):
        expected = 0.0
        for s, p in BLOCKS:
            mat = header(root / "large" / f"s{s}p{p}.bin")[1]
            k = sum(m % 6 == s for l in range(1, q + 1) for m in range(-l, l + 1))
            expected += (2 if s in (1, 2) else 1) * np.linalg.norm(mat[:k, :k]) ** 2
        assert np.isclose(sum(power[: q + 1]), expected, rtol=1.0e-13, atol=1.0e-14)
    out = select_order(power, 1.0)
    assert out["integrated_bound_pct"] <= 1 and out["previous_bound_pct"] > 1
    assert select_order([0, 5.0, 0.0, 0.0], 0.001)["order"] == 1
    assert select_order([0.0, 0.0, 1.0], 1.0)["order"] == 2
    dest = root / "sum"
    dest.mkdir()
    combine(root / "large", root / "coarse", root / "fine", dest)
    _, x = header(root / "large" / name)
    _, y = header(root / "coarse" / name)
    _, z = header(root / "fine" / name)
    _, out = header(dest / name)
    m = y.shape[0]
    assert np.allclose(out[:m, :m], x[:m, :m] + (z - y))
    assert np.array_equal(out[m:], x[m:]) and np.array_equal(out[:, m:], x[:, m:])
    comparison = compare_blocks(root / "large", dest, root / "coarse", root / "fine")
    assert comparison["relative_frobenius_pct"]["sum"] < 1e-10
    assert abs(comparison["cosine_to_residual"] - 1) < 1e-10
    assert abs(comparison["covered_squared_error_fraction"] - 1) < 1e-10
    reference = np.zeros((1801, 7))
    reference[:, 0] = np.linspace(0, 180, 1801)
    reference[:, 1] = 4
    reference[:, 3] = 2
    trial = reference.copy()
    trial[1427, 5] = -0.02
    trial[-1, 3] = 2.03
    m = metrics(trial, reference)
    assert m["M34_max_pct"] == 0.5 and m["M34_angle_deg"] == 142.7
    assert m["element"] == "M22" and m["angle_deg"] == 180.0
    assert m["max_pct"] < 1 < m["LDR_180_pct"] and not m["mueller_ldr_within_1pct"]
    for folder, layers in [("coarse", 20), ("fine", 40)]:
        parent = root / f"pair-{folder}"
        (parent / "large").mkdir(parents=True)
        plan = {
            "ka": 6.0,
            "index": 1.3116,
            "aspect": ASPECT,
            "nt": 96,
            "nr": layers,
            "radial_grid": "midpoint",
            "stages": [[10, layers]],
            "contraction_order": 10,
            "angles": 181,
            "wavelength": 0.532,
        }
        (parent / "large/stages.json").write_text(json.dumps(plan))
        (parent / "study.json").write_text(
            json.dumps(
                {
                    "mode": folder,
                    "inputs": [plan],
                    "blocks": {"large": str(root / folder)},
                }
            )
        )
    pair = root / "extrapolated"
    pair.mkdir()
    info = write_pair(root / "pair-coarse", root / "pair-fine", pair, root / "fine")
    assert info["gain"] == 1 / 3 and info["T_frob_pct"] > 0
    assert np.allclose(header(pair / name)[1], (4 * z - y) / 3)
    try:
        write_pair(root / "pair-fine", root / "pair-coarse", pair)
    except ValueError:
        pass
    else:
        raise AssertionError("Reversed extrapolation grids were accepted")
    u = 2 * lossless(x, y, z, 1, 0, 14) + np.eye(x.shape[0])
    assert np.linalg.norm(u.conj().T @ u - np.eye(len(u))) < 1.0e-10
    try:
        combine(root / "large", root / "fine", root / "coarse", dest)
    except ValueError:
        pass
    else:
        raise AssertionError("Reversed correction grids were accepted")


def check_device(root):
    # Exercise the folded coefficient, both Horner paths, and LU. Compare
    # to the same polynomial in FP64 so truncation does not mask a CUDA bug.
    for i, (method, tol, k) in enumerate(
        (
            ("chebyshev", 0.01, 1),
            ("anchored", 5.0e-5, 2),
            ("spectral", 1.0e-7, 3),
            ("spectral", 1.0e-30, 0),
            ("neumann", 0.002, 2),
        )
    ):
        sector = i % 2
        settings = {"series": tol, "method": method, "sector": sector}
        a, b = root / f"cpu{i}", root / f"cuda{i}"
        cpu = solve(a, **settings)
        gpu = solve(b, device="cuda", growth=True, **settings)
        assert f"terms={k}" in cpu and f"terms={k}" in gpu, (method, tol, k)
        assert " pivot_ratio " in gpu and "retrying" not in gpu
        name = f"s{sector}p0.bin"
        x, y = header(a / name)[1], header(b / name)[1]
        error = np.linalg.norm(x - y) / np.linalg.norm(x)
        assert error < 1.0e-4, (method, tol, error)
        print(f"CUDA {method}, requested k={k}, relative T error {error:.2e}")
    for sector in (0, 1):
        a, b = root / f"phase-cpu{sector}", root / f"phase-cuda{sector}"
        options = {
            "sector": sector,
            "phase": True,
            "contact": 0.08,
            "grid": "dispersion",
            "method": "spectral",
            "series": 0.001,
        }
        solve(a, **options)
        solve(b, device="cuda", growth=True, **options)
        x, y = (header(folder / f"s{sector}p0.bin")[1] for folder in (a, b))
        error = np.linalg.norm(x - y) / np.linalg.norm(x)
        assert error < 1.0e-4
        print(f"CUDA phase fitted, sector {sector}, relative T error {error:.2e}")

    for sector in (0, 1):
        opts = {
            "device": "cuda",
            "sector": sector,
            "ka": 20,
            "order": 46,
            "nr": 80,
            "series": 0.001,
            "method": "spectral",
            "growth": True,
            "grid": "dispersion",
        }
        filename = f"s{sector}p0.bin"
        base = root / f"full{sector}"
        solve(base, **opts)
        x = header(base / filename)[1]
        assert "incompatible" in solve(base, concentration=1.0e-6, fail=True, **opts)
        assert "IITM_CHART_HOST_FROM" in solve(
            root / f"host{sector}",
            concentration=1.0e-6,
            storage="host",
            fail=True,
            **opts,
        )
        assert not (root / f"host{sector}" / f"s{sector}p0.radial-series").exists()
        for storage in ("resident", "tiles"):
            dst = root / f"compact-{sector}-{storage}"
            log = solve(dst, concentration=1.0e-6, storage=storage, **opts)
            assert "concentration n=" in log and "retrying" not in log
            y = header(dst / filename)[1]
            error = np.linalg.norm(x - y) / np.linalg.norm(x)
            assert error < 1.0e-3, (sector, storage, error)
            print(
                f"CUDA concentration {storage}, sector {sector}, relative T error {error:.2e}"
            )
        assert "incompatible" in solve(dst, concentration=1.0e-5, fail=True, **opts)
        assert "incompatible" in solve(dst, fail=True, **opts)

    # Both mirror parities and one unsplit sector. The three variants
    # retain all incident columns. Rebuild a basis after a native restart.
    for sec in (1, 3):
        opts = {
            "device": "cuda",
            "series": 0.001,
            "method": "spectral",
            "growth": True,
            "grid": "dispersion",
            "sector": sec,
            "ka": 32,
            "order": 64,
            "nr": 136,
            "nt": 352,
        }
        key = f"s{sec}p0.bin"
        ref = root / f"base-id-{sec}"
        solve(ref, **opts)
        expected = header(ref / key)[1]
        opts.update(concentration=1e-6, interpolation=1e-7)
        for storage, inner in (("tiles", False), ("resident", True)):
            dst = root / f"interp-{sec}-{storage}"
            log = solve(dst, storage=storage, inner=inner, **opts)
            assert "angular id n=" in log and "retrying" not in log
            assert ("band=10" in log) == inner
            if inner:
                assert any(
                    "angular id n=" in line and "band=10" in line
                    for line in log.splitlines()
                )
            x = header(dst / key)[1]
            err = np.linalg.norm(x - expected) / np.linalg.norm(expected)
            assert err < 0.001, (sec, storage, err)
            print(
                f"CUDA angular interpolation {storage}, sector {sec}, relative T error {err:.2e}"
            )
        assert "incompatible" in solve(dst, inner=False, fail=True, **opts)
        assert "resident columns" in solve(
            root / f"bad-tiles-{sec}", storage="tiles", inner=True, fail=True, **opts
        )
        resume = root / f"restart-{sec}"
        solve(resume, stop=59, inner=True, **opts)
        replay = root / f"replay-{sec}"
        log = solve(replay, seed=resume / key, inner=True, **opts)
        assert "layer 60/136" in log and "chart continues" not in log
        diff = np.linalg.norm(x - header(replay / key)[1]) / np.linalg.norm(x)
        assert diff < 1e-4, (sec, diff)
        assert "incompatible" in solve(
            resume, inner=True, fail=True, **{**opts, "interpolation": 1e-6}
        )
        log = solve(resume, inner=True, **opts)
        assert "chart continues at layer 59" in log
        diff = np.linalg.norm(x - header(resume / key)[1]) / np.linalg.norm(x)
        assert diff < 1.0e-5, (sec, diff)
        print(
            f"CUDA angular interpolation restart sector {sec}, relative T error {diff:.2e}"
        )


if __name__ == "__main__":
    with tempfile.TemporaryDirectory() as name:
        if "--cuda" in sys.argv:
            check_device(Path(name))
        else:
            check(Path(name))
            print(
                "Radial polynomials, LU fallback, restart, mixed-grid sum and polar projection passed"
            )
