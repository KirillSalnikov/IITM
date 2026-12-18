"""Compare complete runs on matching angles with a finer IITM reference."""

import argparse
import csv
from pathlib import Path

import numpy as np


def compare(reference, paths):
    ref = np.loadtxt(reference, delimiter=",", skiprows=1)
    if ref.shape[1] != 7 or not np.isfinite(ref).all() or np.min(ref[:, 1]) <= 0:
        raise ValueError("Expected six finite elements and positive M11")
    for path in paths:
        for row in csv.DictReader((path / "runs.csv").open()):
            if not row["run"].startswith("pass0_"):
                continue
            value = np.loadtxt(
                path / row["run"] / "mueller.csv", delimiter=",", skiprows=1
            )
            ids = np.rint(
                np.interp(value[:, 0], ref[:, 0], np.arange(len(ref)))
            ).astype(int)
            if value.shape[1] != 7 or not np.allclose(
                value[:, 0], ref[ids, 0], atol=1.0e-9, rtol=0.0
            ):
                raise ValueError("Reference must include all tested angles")
            d = 100 * abs(value[:, 1:] - ref[ids, 1:]) / ref[ids, 1:2]
            i, j = np.unravel_index(d.argmax(), d.shape)

            def ldr(a):
                return (a[-1, 1] - a[-1, 3]) / (a[-1, 1] + a[-1, 3])

            yield {
                "case": path.name,
                "method": row["tol"],
                "nr": row["nr"],
                "grid": row["grid"],
                "relative_to_LU_pct": row["max_mueller_pct"],
                "relative_to_fine_pct": d[i, j],
                "worst_element": ("M11", "M12", "M22", "M33", "M34", "M44")[j],
                "theta": value[i, 0],
                "back_M11_pct": d[-1, 0],
                "LDR_relative_pct": 100 * abs(ldr(value) / ldr(ref[ids]) - 1),
                "fallback": row["fallback"],
                "one": row["one"],
                "two": row["two"],
                "three": row["three"],
            }


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("reference", type=Path)
    p.add_argument("cases", type=Path, nargs="+")
    p.add_argument("--output", type=Path, required=True)
    a = p.parse_args()
    rows = list(compare(a.reference, a.cases))
    with a.output.open("w") as f:
        writer = csv.DictWriter(f, fieldnames=rows[0].keys())
        writer.writeheader()
        writer.writerows(rows)
