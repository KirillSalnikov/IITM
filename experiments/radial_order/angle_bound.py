"""Control the effect of T-matrix truncation at each scattering angle.

Read degree.npz from a full power_tail.py pass. All bounds concern the
finite input operator and the uniform SO(3) mean, not discretization error.
"""

import argparse
import json
from pathlib import Path

import numpy as np


def amplitude_tail(joint, wavelength):
    """Bound the RMS Jones perturbation divided by sqrt(2), uniformly in angle.

    joint[i-1, j-1] = ||P_j T P_i||_F**2 (both transverse families).
    Isotropy makes either the incident or the outgoing direction uniform
    at fixed scattering angle. Apply the vector addition theorem on the
    degree-restricted side and integrate the other side by orthonormality.
    """
    t = np.asarray(joint)
    if (
        t.ndim != 2
        or t.shape[0] != t.shape[1]
        or not 1 <= len(t) <= 440
        or t.dtype.kind not in "fiu"
    ):
        raise ValueError("expected a real, square degree power table of order 1..440")
    t = t.astype(float, copy=False)
    if not np.isfinite(t).all() or t.min() < 0 or not 0 < t.sum() < np.inf:
        raise ValueError("expected finite nonnegative powers with a positive sum")
    if not np.isfinite(wavelength) or wavelength <= 0:
        raise ValueError("wavelength must be finite and positive")
    order = np.arange(1, len(t) + 1)
    above = np.triu(t, 1).sum(axis=0)
    below = np.tril(t, -1).sum(axis=1)
    # Put the diagonal on the larger side. This minimizes the sum of
    # square roots among the two disjoint ways to assign it.
    small = np.minimum(above, below)
    large = np.maximum(above, below) + np.diag(t)

    def tail(x):
        return np.r_[np.cumsum(x[:0:-1])[::-1], 0.0]

    weighted = np.sqrt(2 * order + 1) * (np.sqrt(small) + np.sqrt(large))
    # One unrestricted addition theorem can be tighter at small K.
    envelope = np.sqrt(len(t) * (len(t) + 2) * tail(small + large))
    eps = (wavelength / (np.sqrt(8.0) * np.pi)) * np.minimum(tail(weighted), envelope)
    if not np.isfinite(eps).all():
        raise ValueError("nonfinite amplitude bound")
    return eps


def relative_error(eps, floor):
    """Bound |delta M_ij| / full M11 where full M11 is at least floor."""
    if not np.all(np.asarray(floor) > 0) or not np.isfinite(floor).all():
        raise ValueError("minimum M11 must be finite and positive")
    r = eps / np.sqrt(floor)
    return r * (2.0 + r)


def _coefficients(a, order):
    # Uniform theta samples over 0..pi. The even extension is periodic.
    n = len(a) - 1
    if n < 2 * order:
        raise ValueError("need at least 2*order+1 angles (including 0 and 180)")
    c = np.fft.rfft(np.r_[a, a[-2:0:-1]]).real / n
    c[[0, -1]] *= 0.5
    noise = np.abs(c[2 * order + 1 :]).sum()
    if not np.isfinite(c).all() or noise > 1.0e-8 * np.max(a):
        raise ValueError("M11 not band-limited at twice the supplied order")
    return c[: 2 * order + 1], float(noise)


def cosine_floor(c):
    """Lower bound for a finite cosine series between nodes in exact arithmetic.

    Linear interpolation has local error <= max |h^2 f''|/8. Bound the
    second derivative by the same device, up to a global bound on h^8 f^8.
    Only the finite series is enclosed. No interval arithmetic is assumed.
    """
    n = 32 * len(c)
    z = (np.arange(len(c)) * np.pi / n) ** 2
    guard = np.sum(abs(c) * z**4)
    for r in (3, 2, 1, 0):
        v = c * (-z) ** r
        v[0] *= 2.0
        a = np.fft.irfft(v, n=2 * n)[: n + 1] * n
        if not r:
            return float(np.min(np.minimum(a[1:], a[:-1]) - guard / 8.0))
        guard = np.maximum(abs(a[1:]), abs(a[:-1])) + guard / 8.0


def ldr_interval(i, h, eps):
    """Enclose the full backscatter cross/co-polarized power ratio.

    The norm differences of the two orthogonal Jones components have
    Euclidean norm <= eps. Use tangents from the origin to that disk.
    A null upper endpoint denotes a potentially unbounded ratio.
    """
    if (
        not np.isfinite([i, h, eps]).all()
        or eps < 0
        or i <= 0
        or abs(h) > i * (1.0 + 1.0e-10)
    ):
        raise ValueError("unphysical backscatter or error radius")
    h = float(np.clip(h, -i, i))
    if eps >= np.sqrt(i):
        return [0.0, None]
    angle = np.arctan2(np.sqrt(i - h), np.sqrt(i + h))
    delta = np.arcsin(eps / np.sqrt(i))
    upper = None if angle + delta >= np.pi / 2 else float(np.tan(angle + delta) ** 2)
    return [float(np.tan(max(0.0, angle - delta)) ** 2), upper]


def first_match(eps, intensity, tol):
    if intensity <= 0:
        return None
    ids = np.flatnonzero(relative_error(eps, intensity) <= tol)
    return int(ids[0]) + 1 if len(ids) else None


def analyze_mean(path, order, joint, wavelength, eps, tol):
    """Use a supplied mean to transfer an intensity lower bound to the full T."""
    if not 1 <= order <= len(joint):
        raise ValueError("order outside the reference table")
    head = "theta_deg,M11,M12,M22,M33,M34,M44"
    with path.open() as f:
        if f.readline().strip() != head:
            raise ValueError("expected native mueller.csv columns")
        u = np.loadtxt(f, delimiter=",", ndmin=2)
    if (
        u.shape[1] != 7
        or not np.isfinite(u).all()
        or not np.allclose(u[:, 0], np.linspace(0, 180, len(u)), rtol=0.0, atol=1.0e-8)
    ):
        raise ValueError("need a finite, uniform 0..180 degree grid")
    a = u[:, 1]
    if (
        a.min() < 0
        or a.max() <= 0
        or (np.abs(u[:, 2:]) > a[:, None] * (1.0 + 1e-8)).any()
    ):
        raise ValueError("unphysical Mueller entries")
    c, noise = _coefficients(a, order)
    j = np.arange(0, len(c), 2)
    measured = 4 * np.pi * np.sum(c[j] / (1.0 - j**2))
    expected = joint[:order, :order].sum() * wavelength**2 / (2 * np.pi)
    if not (
        0.0 < expected < np.inf
        and 0.0 < measured < np.inf
        and abs(measured / expected - 1.0) <= 1.0e-6
    ):
        raise ValueError(
            "wrong order, wavelength or normalization: integrated M11 and retained power disagree"
        )
    radius = eps[order - 1]

    def report(value):
        full = max(0.0, np.sqrt(max(0.0, value)) - radius) ** 2
        bound = float(relative_error(radius, full)) if full > 0 else None
        return {
            "lower_full_M11": float(full),
            "relative_bound": bound,
            "first_K": first_match(eps, full, tol),
        }

    # The extra margin is a numerical diagnostic for sampled data. It is
    # not a bound for error made by the original scattering calculation.
    margin = noise + 64 * np.finfo(float).eps * len(c) * np.sum(abs(c))
    floor = max(0.0, min(float(a.min()), cosine_floor(c) - margin))
    return {
        "order": int(order),
        "points": len(u),
        "amplitude_bound": float(radius),
        "relative_power_difference": float(measured / expected - 1),
        "series_margin": float(margin),
        "cosine_lower_M11": floor,
        "discrete": report(a.min()),
        "continuous": report(floor),
        "forward": report(a[0]),
        "backward": report(a[-1]),
        "LDR_interval": ldr_interval(a[-1], u[-1, 3], radius)
        if a[-1] > 0
        else [0.0, None],
    }


def run(
    degree, output, wavelength, *, minimum=None, mueller=None, order=None, tol=0.01
):
    if not 0.0 < tol < 1.0:
        raise ValueError("tol must be between 0 and 1")
    if (mueller is None) != (order is None):
        raise ValueError("supply --mueller and --order together")
    if output.exists():
        raise FileExistsError(output)
    with np.load(degree, allow_pickle=False) as data:
        if "joint" not in data:
            raise ValueError("need degree.npz from the full power_tail pass")
        joint = data["joint"]
    eps = amplitude_tail(joint, wavelength)
    result = {"source_order": len(joint), "wavelength": wavelength, "tol": tol}
    columns = {"K": np.arange(1, len(joint) + 1), "rms_bound": eps}
    if minimum is not None:
        columns["relative_bound"] = relative_error(eps, minimum)
        result.update(min_M11=minimum, first_K=first_match(eps, minimum, tol))
    if mueller is not None:
        result["mean"] = analyze_mean(
            mueller, order, joint.astype(float), wavelength, eps, tol
        )
    output.mkdir(parents=True, exist_ok=False)
    np.savetxt(
        output / "amplitude.csv",
        np.column_stack(list(columns.values())),
        delimiter=",",
        header=",".join(columns),
        comments="",
    )
    text = json.dumps(result, indent=2, allow_nan=False)
    (output / "summary.json").write_text(text + "\n")
    return result


def adaptive_average(source, output, wavelength, threads, points, tol, average_order):
    """Average at a trial radiating order, verify it, and enlarge it if needed.

    The pilot floor is only a way to choose the first order. No angular
    tolerance is accepted on the strength of the pilot alone.
    """
    import time

    from power_tail import run as power_table

    if not (
        0.0 < tol < 1.0
        and np.isfinite(wavelength)
        and wavelength > 0
        and threads > 0
        and points >= 2
    ):
        raise ValueError("use 0 < angular tolerance < 1 and positive dimensions")

    def signature():
        # A concurrent restart may replace even a sector with the same header.
        stats = {f.name: f.stat() for f in source.glob("s[0-3]p[01].bin")}
        return {
            name: (st.st_dev, st.st_ino, st.st_size, st.st_mtime_ns)
            for name, st in stats.items()
        }

    start = time.monotonic()
    stamp = signature()
    if "s0p0.bin" not in stamp:
        raise ValueError("provide a complete native T matrix")
    output.mkdir(parents=True, exist_ok=False)
    audit = output / "verification"
    meta = power_table(source, audit / "power", tol=tol, verbose=False)
    if stamp != signature():
        raise ValueError("T matrix changed during the power pass")
    full = meta["order"]
    table = audit / "power" / "degree.npz"
    with np.load(table, allow_pickle=False) as data:
        joint = data["joint"]
    eps = amplitude_tail(joint, wavelength)
    pilot = tol * meta["power"] * wavelength**2 / (8 * np.pi**2)
    k = first_match(eps, pilot, tol) or full
    history = []
    while True:
        # Keep every requested angle as an exact node. Extra samples use
        # the same SO(3) coefficients as the requested angular grid.
        step = max(1, (2 * k + points - 2) // (points - 1))
        grid = np.linspace(0.0, 180.0, step * (points - 1) + 1)
        dest = audit / f"K{k}"
        report = average_order(
            source, dest, k, wavelength, threads, grid, record_optics=True
        )
        if stamp != signature():
            raise ValueError("T matrix changed during averaging")
        measured = analyze_mean(dest / "mueller.csv", k, joint, wavelength, eps, tol)
        (dest / "angular.json").write_text(
            json.dumps(measured, indent=2, allow_nan=False) + "\n"
        )
        upper = measured["continuous"]["relative_bound"]
        history.append(
            {
                "order": k,
                "points": len(grid),
                "bound": upper,
                "seconds": report["contraction_seconds"],
            }
        )
        if k == full or (upper is not None and upper <= tol):
            break
        # A vanishing lower bound does not certify anything. In that case
        # use the entire finite operator instead of trusting a relative error.
        proposed = measured["continuous"]["first_K"]
        k = full if proposed is None else min(full, max(k + 1, proposed))

    path = dest / "mueller.csv"
    with path.open() as f:
        header = f.readline().strip()
        values = np.loadtxt(f, delimiter=",", ndmin=2)
    with np.load(dest / "mueller.npz", allow_pickle=False) as data:
        theta = data["theta_deg"][::step]
        mu = data["mueller_um2_per_sr"][::step]
        if (
            mu.shape != (points, 4, 4)
            or not np.isfinite(mu).all()
            or not np.allclose(
                theta, np.linspace(0.0, 180.0, points), rtol=0.0, atol=1.0e-10
            )
            or not np.isclose(
                float(data["wavelength_um"]), wavelength, rtol=1.0e-13, atol=0.0
            )
            or not np.allclose(values[::step, 1], mu[:, 0, 0], rtol=1.0e-12, atol=0.0)
        ):
            raise ValueError("inconsistent angular products")
    np.savetxt(
        output / "mueller.csv",
        values[::step],
        delimiter=",",
        header=header,
        comments="",
    )
    np.savez_compressed(
        output / "mueller.npz",
        theta_deg=theta,
        mueller_um2_per_sr=mu,
        wavelength_um=wavelength,
    )
    report.update(
        source_order=full,
        angular_tolerance=tol,
        relative_bound=upper,
        untruncated=(k == full),
        pilot_intensity=pilot,
        requested_points=points,
        history=history,
        angular_check=measured,
        total_seconds=time.monotonic() - start,
    )
    (output / "contraction.json").write_text(
        json.dumps(report, indent=2, allow_nan=False) + "\n"
    )
    return report


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("degree", type=Path, help="degree.npz from a full power_tail.py run")
    p.add_argument("output", type=Path, help="fresh directory")
    p.add_argument(
        "--wavelength",
        type=float,
        required=True,
        help="wavelength in the units of the cross sections",
    )
    p.add_argument(
        "--tol", type=float, default=0.01, help="fraction of full M11, default 0.01"
    )
    p.add_argument(
        "--min-m11",
        type=float,
        help="user-supplied lower bound for full M11 in the angular range of interest",
    )
    p.add_argument(
        "--mueller",
        type=Path,
        help="native mueller.csv averaged from this T matrix at --order",
    )
    p.add_argument("--order", type=int, help="order used to generate --mueller")
    args = p.parse_args()
    try:
        ret = run(
            args.degree,
            args.output,
            args.wavelength,
            minimum=args.min_m11,
            mueller=args.mueller,
            order=args.order,
            tol=args.tol,
        )
        print(json.dumps(ret, indent=2, allow_nan=False))
    except (ValueError, OSError) as exc:
        p.error(str(exc))
