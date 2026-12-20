"""Independent normalization, off-diagonal power, angular and LDR checks."""

import sys
import tempfile
from pathlib import Path

import numpy as np

sys.path.insert(
    0, str(Path(__file__).resolve().parents[1] / "experiments" / "radial_order")
)
from angle_bound import (
    adaptive_average,
    amplitude_tail,
    cosine_floor,
    ldr_interval,
    relative_error,
    run,
)

WAVE = 0.532


def rejects(f, *args, **kw):
    try:
        f(*args, **kw)
    except (ValueError, FileExistsError):
        return
    raise AssertionError(f"expected refusal from {f.__name__}")


def sphere(a, b, theta):
    # Independent scalar Mie recurrences for an operator diagonal in ell,m.
    u = np.cos(np.deg2rad(theta))
    prev = np.zeros_like(u)
    pi = np.ones_like(u)
    left, right = np.zeros((2, len(u)), complex)
    for k, (A, B) in enumerate(zip(a, b), 1):
        tau = k * u * pi - (k + 1) * prev
        weight = (2 * k + 1) / (k * (k + 1))
        left += weight * (A * pi + B * tau)
        right += weight * (B * pi + A * tau)
        prev, pi = pi, ((2 * k + 1) * u * pi - (k + 1) * prev) / k
    x, y = np.array([right, left]) * WAVE / (2 * np.pi)
    v = (abs(x) ** 2 + abs(y) ** 2) / 2.0
    r = (abs(x) ** 2 - abs(y) ** 2) / 2.0
    c = x * y.conj()
    return np.column_stack((theta, v, r, v, c.real, c.imag, c.real))


def write(path, a):
    np.savetxt(
        path, a, delimiter=",", comments="", header="theta_deg,M11,M12,M22,M33,M34,M44"
    )


def check_sphere(tmp):
    ell = np.arange(1, 13)
    a = 0.3**ell
    b = (0.27 + 0.14j) ** ell
    angles = np.linspace(0, 180, 181)
    n = 6
    full = sphere(a, b, angles)
    trunc = sphere(a[:n], b[:n], angles)
    joint = np.diag((2 * ell + 1) * (abs(a) ** 2 + abs(b) ** 2))
    table = tmp / "degree.npz"
    np.savez(table, joint=joint)
    mean = tmp / "mueller.csv"
    write(mean, trunc)
    out = tmp / "report"
    summary = run(table, out, WAVE, order=n, mueller=mean, minimum=full[:, 1].min())
    diag = summary["mean"]
    assert abs(diag["relative_power_difference"]) < 2e-13
    dense = sphere(a, b, np.linspace(0.0, 180.0, 16391))
    assert 0 < diag["continuous"]["lower_full_M11"] <= dense[:, 1].min()
    err = abs(full[:, 1:] - trunc[:, 1:]) / full[:, 1, None]
    assert err.max() <= diag["continuous"]["relative_bound"]
    assert err[-1].max() <= diag["backward"]["relative_bound"]
    assert diag["LDR_interval"][0] == 0.0
    # A single omitted, dual-symmetric shell saturates the addition-theorem
    # estimate in the forward direction. This detects a factor-of-two error.
    single = np.zeros_like(a)
    single[-1] = 0.1
    limit = amplitude_tail(np.diag((2 * ell + 1) * 2 * single**2), WAVE)
    f = sphere(single, single, angles)[0, 1]
    np.testing.assert_allclose(limit[-2] ** 2, f, rtol=1.0e-13)
    assert limit[-1] == 0.0
    # Refuse overwrites, incomparable grids and normalization changes.
    rejects(run, table, out, WAVE)
    rejects(run, table, tmp / "new", WAVE / 2, order=n, mueller=mean)
    rejects(run, table, tmp / "new", WAVE, order=n)
    rejects(run, table, tmp / "new", WAVE, mueller=mean)
    rejects(run, table, tmp / "new", WAVE, order=13, mueller=mean)
    for bad in [trunc[::30], trunc[:-1], trunc.copy()]:
        if len(bad) == len(trunc):
            bad[:, 1] *= 1.1
        write(mean, bad)
        rejects(run, table, tmp / "new", WAVE, order=n, mueller=mean)
    assert not (tmp / "new").exists()


def check_mixed():
    # Tight frames with the exact two properties used in the proof:
    # orthogonality in the direction mean and scalar per-degree row Gram.
    rng = np.random.default_rng(591)
    order = 5
    j = np.repeat(np.arange(1, order + 1), 2 * np.arange(1, order + 1) + 1)
    n = len(j)
    grid = 2 * n + 1
    v = np.exp(2j * np.pi * np.outer(np.arange(grid), np.arange(n)) / grid) / np.sqrt(
        4 * np.pi
    )
    op = np.zeros((grid, 2, 2 * n), complex)
    op[:, 0, :n] = v
    op[:, 1, n:] = v
    deg = np.tile(j, 2)
    for _ in range(3):
        t = rng.standard_normal((2 * n, 2 * n)) + 1j * rng.standard_normal(
            (2 * n, 2 * n)
        )
        t *= 0.47 ** (deg[:, None] + 2 * deg)
        joint = np.zeros((order, order))
        np.add.at(joint, (deg[None, :] - 1, deg[:, None] - 1), abs(t) ** 2)
        eps = amplitude_tail(joint, WAVE)
        assert np.all(np.diff(eps) <= 0)
        np.testing.assert_allclose(eps, amplitude_tail(joint.T, WAVE))
        for k, r in enumerate(eps, 1):
            tail = t * ((deg[:, None] > k) | (deg[None, :] > k))
            for shift in (0, 1, 7, 23):
                field = (
                    2
                    * WAVE
                    * (np.roll(op, shift, 0) @ tail @ op.conj().transpose(0, 2, 1))
                )
                assert (
                    np.sqrt(0.5 * np.mean(np.sum(abs(field) ** 2, axis=(1, 2))))
                    <= r + 1e-14
                )


def check_ratios():
    rng = np.random.default_rng(248)
    for _ in range(200):
        x, y = rng.random(2)
        delta = rng.standard_normal(2) * 0.07
        u, v = np.abs(np.array([x, y]) + delta)
        lower, upper = ldr_interval(x * x + y * y, x * x - y * y, np.linalg.norm(delta))
        assert lower <= (v / u) ** 2 + 1e-13 and (
            upper is None or (v / u) ** 2 <= upper + 1e-13
        )
    assert ldr_interval(1.0, 0.0, 2.0) == [0.0, None]
    for c in ([1.0, 0.0, 1.0], [2.0, -0.3, 0.5], [1] + [0] * 80 + [0.9, -0.08, 0.099]):
        check = np.polynomial.chebyshev.chebval(np.linspace(-1, 1, 100001), c).min()
        assert cosine_floor(np.asarray(c, float)) <= check + 1e-12
    rejects(ldr_interval, 1.0, 2.0, 0.1)
    rejects(relative_error, 1.0, -1.0)
    for v in (np.ones((2, 3)), np.zeros((2, 2)), -np.eye(3), np.eye(3) * np.nan):
        rejects(amplitude_tail, v, WAVE)
    rejects(amplitude_tail, np.eye(2), 0.0)


def check_auto(tmp):
    # Near-dual partial waves have a very weak backward intensity. The
    # provisional intensity floor must not authorize the first candidate.
    source = tmp / "near_dual"
    source.mkdir()
    full = 12
    a = 0.3 ** np.arange(1, full + 1)
    b = 0.998 * a
    for s in range(4):
        for h in range(2):
            diag = np.array(
                [
                    -(a, b)[(l + m + h) % 2][l - 1]
                    for l in range(1, full + 1)
                    for m in range(-l, l + 1)
                    if m % 6 == s
                ]
            )
            with (source / f"s{s}p{h}.bin").open("wb") as f:
                f.write(
                    f"IITMHEX6 4 1.3116 1.5 {full} 24 48 {s} {h} {len(diag)}\n24\n".encode(
                        "ascii"
                    )
                )
                np.diag(diag).astype(complex).tofile(f)

    def average(src, dest, k, wl, threads, grid, record_optics):
        assert src == source and threads == 1 and record_optics and wl == WAVE
        dest.mkdir()
        vals = sphere(a[:k], b[:k], grid)
        write(dest / "mueller.csv", vals)
        mu = np.zeros((len(grid), 4, 4))
        for i, j, col in [
            (0, 0, 1),
            (0, 1, 2),
            (1, 0, 2),
            (1, 1, 3),
            (2, 2, 4),
            (2, 3, 5),
            (3, 3, 6),
        ]:
            mu[:, i, j] = vals[:, col]
        mu[:, 3, 2] = -mu[:, 2, 3]
        np.savez(
            dest / "mueller.npz",
            theta_deg=grid,
            mueller_um2_per_sr=mu,
            wavelength_um=wl,
        )
        return {"contraction_order": k, "contraction_seconds": 0.0}

    out = tmp / "adaptive"
    r = adaptive_average(source, out, WAVE, 1, 5, 0.01, average)
    assert len(r["history"]) >= 2
    assert r["untruncated"] or r["relative_bound"] <= 0.01
    with np.load(out / "mueller.npz") as z:
        np.testing.assert_allclose(z["theta_deg"], np.linspace(0, 180, 5))
        v = np.loadtxt(out / "mueller.csv", delimiter=",", skiprows=1)
        assert v.shape == (5, 7)
        np.testing.assert_allclose(v[:, 1], z["mueller_um2_per_sr"][:, 0, 0])
    rejects(adaptive_average, source, out, WAVE, 1, 5, 0.01, average)
    rejects(adaptive_average, source, tmp / "invalid", WAVE, 1, 5, 0.0, average)
    assert not (tmp / "invalid").exists()

    def changed(*args, **kw):
        report = average(*args, **kw)
        # Simulate another solver replacing a just-read block.
        f = source / "s1p0.bin"
        copy = f.with_suffix(".new")
        copy.write_bytes(f.read_bytes())
        copy.replace(f)
        return report

    rejects(adaptive_average, source, tmp / "changed", WAVE, 1, 5, 0.01, changed)
    assert not (tmp / "changed" / "mueller.csv").exists()


if __name__ == "__main__":
    with tempfile.TemporaryDirectory() as tmp:
        check_sphere(Path(tmp))
        check_auto(Path(tmp))
    check_mixed()
    check_ratios()
    print(
        "PASS: angular truncation, dual-shell equality, mixed degrees and depolarization interval"
    )
