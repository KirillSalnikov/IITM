"""Choose the SO(3) contraction order by an integrated Mueller error budget."""

import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "experiments/radial_order"))
from average_order import average_order


def degree_power(source):
    """Hilbert-Schmidt power grouped by max(outgoing degree, incident degree).

    Native prism blocks are column-major. Read each coefficient once. The
    two circular sectors with multiplicity two have omitted conjugate partners.
    """
    header0 = None
    policy0 = None
    for sector in range(4):
        for parity in range(2):
            stem = source / f"s{sector}p{parity}"
            path = stem.with_suffix(".bin")
            policy_file = stem.with_suffix(".radial-series")
            policy = policy_file.read_bytes() if policy_file.exists() else b""
            with path.open("rb") as stream:
                header = stream.readline().split()
                done = int(stream.readline())
                offset = stream.tell()
            if (
                len(header) != 10
                or header[0]
                not in {b"IITMHEX2", b"IITMHEX3", b"IITMHEX4", b"IITMHEX5", b"IITMHEX6"}
                or done != int(header[5])
                or tuple(map(int, header[7:9])) != (sector, parity)
                or (
                    header0 is not None and (header[:7] != header0 or policy0 != policy)
                )
            ):
                raise ValueError(f"Incomplete or incompatible prism block {path}")
            order, n = int(header[4]), int(header[-1])
            if order < 1 or n < 0 or path.stat().st_size != offset + 16 * n * n:
                raise ValueError(f"Invalid order or size of {path}")
            if header0 is None:
                header0, policy0 = header[:7], policy
                power = np.zeros(order + 1)
            degree = np.arange(1, order + 1)
            count = (degree - sector) // 6 - (-degree - 1 - sector) // 6
            if count.sum() != n:
                raise ValueError(f"Unexpected mode count in {path}")
            if n == 0:
                continue
            weight = 2 if sector in (1, 2) else 1
            row_degree = np.repeat(degree, count)
            # Map the transpose as (incident column, outgoing row, re/im).
            block = np.memmap(
                path, dtype=np.float64, mode="r", offset=offset, shape=(n, n, 2)
            )
            j = 0
            for ell, width in enumerate(count, 1):
                if not width:
                    continue
                tile = block[j : j + width]
                row_power = np.einsum("ijk,ijk->j", tile, tile)
                power += weight * np.bincount(
                    np.maximum(row_degree, ell), weights=row_power, minlength=order + 1
                )
                j += width
            del tile, block
    if not np.isfinite(power).all() or power.sum() <= 0:
        raise ValueError("Invalid scattering power")
    return power


def select_order(power, pct):
    """Relative integrated absolute error per Mueller entry, scaled by total Csca."""
    if not np.isfinite(pct) or not 0 < pct <= 100:
        raise ValueError("Use a positive percentage up to 100")
    p = np.asarray(power, dtype=float)
    if (
        p.ndim != 1
        or len(p) < 2
        or np.any(p < 0)
        or not np.isfinite(p.sum())
        or p.sum() <= 0
    ):
        raise ValueError("Invalid degree power")
    # Form tails directly, avoiding cancellation when q is close to L.
    eta = np.r_[np.cumsum(p[:0:-1])[::-1], 0.0] / p.sum()
    bounds = 100 * np.sqrt(eta * (4.0 - 3.0 * eta))
    q = int(np.flatnonzero(bounds[1:] <= pct)[0]) + 1
    return {
        "full_order": len(p) - 1,
        "order": q,
        "integrated_budget_pct": pct,
        "integrated_bound_pct": float(bounds[q]),
        "omitted_power_fraction": float(eta[q]),
        "previous_bound_pct": float(bounds[q - 1]) if q > 1 else None,
    }


def run(source, output, pct, wavelength, threads, angles):
    if not (threads > 0 and angles > 1 and np.isfinite(wavelength) and wavelength > 0):
        raise ValueError("Invalid wavelength, threads or angles")
    start = time.perf_counter()
    power = degree_power(source)
    result = select_order(power, pct)
    result["selection_s"] = time.perf_counter() - start
    if output is not None:
        report = average_order(
            source,
            output,
            result["order"],
            wavelength,
            threads,
            np.linspace(0.0, 180.0, angles),
            record_optics=True,
        )
        if not np.isclose(
            result["omitted_power_fraction"],
            report["omitted_power_fraction"],
            atol=2.0e-12,
            rtol=1.0e-8,
        ):
            raise ArithmeticError("Inconsistent truncated power")
        result["average_s"] = report["contraction_seconds"]
        result["total_s"] = time.perf_counter() - start
        (output / "integrated_budget.json").write_text(
            json.dumps(result, indent=2) + "\n"
        )
    return result


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("source", type=Path)
    cli.add_argument(
        "--integrated-pct",
        type=float,
        required=True,
        help="Bound relative to total scattering, not a pointwise guarantee",
    )
    cli.add_argument(
        "--output",
        type=Path,
        help="Optional new folder. Without it only estimate the order.",
    )
    cli.add_argument("--wavelength", type=float, default=0.532)
    cli.add_argument("--threads", type=int, default=8)
    cli.add_argument("--angles", type=int, default=1801)
    args = cli.parse_args()
    print(
        json.dumps(
            run(
                args.source,
                args.output,
                args.integrated_pct,
                args.wavelength,
                args.threads,
                args.angles,
            ),
            indent=2,
        )
    )
