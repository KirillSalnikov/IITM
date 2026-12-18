"""Reproducible wall-clock and accuracy comparison of complete IITM runs."""

import argparse
import csv
import json
import os
import re
import statistics
import subprocess
import sys
import time
from collections import Counter
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "scripts"))
from average import average
from run import acquire_gpu, gpu_processes

# Interleave mirror and general sectors. Both methods march the identical grid.
BLOCKS = [(s, p) for s in (1, 0, 2, 3) for p in (0, 1)]
ASPECT = 1.6495721976846451


def read_block(path):
    with path.open("rb") as f:
        h = f.readline().split()
        assert int(f.readline()) == int(h[5])
        return np.fromfile(f, np.complex128).reshape((int(h[-1]),) * 2, order="F")


def errors(folder, reference):
    num, den, worst = 0.0, 0.0, 0.0
    for s, p in BLOCKS:
        path = f"s{s}p{p}.bin"
        x, ref = (read_block(r / path) for r in (folder, reference))
        # Sectors ±1 and ±2 enter twice when the full matrix is restored.
        weight = 1 if s in (0, 3) else 2
        n = float(np.sum(abs(x - ref) ** 2))
        d = float(np.sum(abs(ref) ** 2))
        num += weight * n
        den += weight * d
        worst = max(worst, (n / d) ** 0.5)
    x, ref = (
        np.loadtxt(r / "mueller.csv", delimiter=",", skiprows=1)
        for r in (folder, reference)
    )
    assert np.array_equal(x[:, 0], ref[:, 0]) and (ref[:, 1] > 0).all()
    diff = 100 * abs(x[:, 1:] - ref[:, 1:]) / ref[:, 1:2]
    i, j = np.unravel_index(diff.argmax(), diff.shape)
    return {
        "T_rel_frob_pct": 100 * (num / den) ** 0.5,
        "T_worst_block_pct": 100 * worst,
        "max_mueller_pct": float(diff[i, j]),
        "theta": float(x[i, 0]),
        "element": ("M11", "M12", "M22", "M33", "M34", "M44")[j],
        "back_M11_pct": float(diff[-1, 0]),
        "max_normalized_abs": float(
            np.max(abs(x[:, 2:] / x[:, 1:2] - ref[:, 2:] / ref[:, 1:2]))
        ),
    }


def measure(a, folder, tol):
    folder.mkdir()
    t = str(a.threads)
    env = {k: v for k, v in os.environ.items() if not k.startswith("IITM_")}
    env.update(
        OMP_NUM_THREADS=t,
        OPENBLAS_NUM_THREADS=t,
        OMP_WAIT_POLICY="PASSIVE",
        IITM_FAST_LAYERS="1",
        IITM_PHASE_FIT="1" if getattr(a, "phase_fit", False) else "0",
        IITM_CONTACT_MIX=str(getattr(a, "contact_mix", 0.0)),
        IITM_LAYER_RULE="radial",
        IITM_CHECKPOINT_EVERY=str(a.nr),
        IITM_RADIAL_SERIES=tol,
        IITM_RADIAL_METHOD=a.method if float(tol) > 0 else "neumann",
        IITM_RADIAL_LOG="1",
    )
    if a.device == "cuda":
        env.update(
            IITM_CUDA_CHART="1",
            IITM_CHART_ID_INNER="1" if getattr(a, "inner", False) else "0",
            IITM_CHART_ID=str(getattr(a, "interpolation", 0.0)),
            IITM_CHART_CONCENTRATION=str(getattr(a, "concentration", 0.0)),
            IITM_CHART_LOG="1",
            IITM_CHART_GROWTH="1" if getattr(a, "growth", False) else "0",
            IITM_CHART_REQUIRED="1",
            IITM_CUDA_TF32_PRODUCTS="0",
            IITM_RADIAL_NOPIVOT="1",
            IITM_UNSPLIT_ORTHO="8",
        )
    begin = time.perf_counter()
    for s, p in BLOCKS:
        cmd = [
            a.build / f"iitm_hex_{a.device}",
            str(a.ka),
            "1.3116",
            str(ASPECT),
            str(a.order),
            str(a.nr),
            str(a.nt),
            str(s),
            str(p),
            a.device,
            folder,
            str(a.nr),
            a.grid,
        ]
        with (folder / f"s{s}p{p}.log").open("w") as log:
            subprocess.run(
                cmd, env=env, stdout=log, stderr=subprocess.STDOUT, check=True
            )
    mid = time.perf_counter()
    angles = np.linspace(0, 180, a.angles)
    contract = a.contract
    budget = {}
    if getattr(a, "integrated_pct", None) is not None:
        from so3_budget import degree_power, select_order

        budget = select_order(degree_power(folder), a.integrated_pct)
        budget["selection_s"] = time.perf_counter() - mid
        contract = budget["order"]
    if contract is not None:
        sys.path.insert(0, str(ROOT / "experiments/radial_order"))
        from average_order import average_order

        diag = average_order(
            folder,
            folder,
            contract,
            0.532,
            a.threads,
            angles,
            resume_output=True,
            record_optics=True,
        )
        if budget:
            if not np.isclose(
                budget["omitted_power_fraction"],
                diag["omitted_power_fraction"],
                atol=2.0e-12,
                rtol=1.0e-8,
            ):
                raise ArithmeticError("Inconsistent truncated power")
            (folder / "integrated_budget.json").write_text(
                json.dumps(budget, indent=2) + "\n"
            )
        csca = diag["Csca"]
    else:
        diag = {}
        csca = average(
            folder, 0.532, ROOT / "build/compact_so3", a.threads, angles, diag
        )
    end = time.perf_counter()
    raw = "\n".join(f.read_text() for f in folder.glob("s*p*.log"))
    counts = Counter(map(int, re.findall(r"terms=(\d+)", raw)))
    norms = [float(v) for v in re.findall(r"norm=([.\de+\-]+) terms=", raw)]
    if float(tol) > 0 and not counts:
        raise RuntimeError(
            "No radial series decisions. Check binary or shell compression."
        )
    result = {
        "run": folder.name,
        "device": a.device,
        "ka": a.ka,
        "L": a.order,
        "nr": a.nr,
        "nt": a.nt,
        "angles": a.angles,
        "contract": contract or a.order,
        "integrated_bound_pct": budget.get("integrated_bound_pct"),
        "selection_s": budget.get("selection_s", 0.0),
        "grid": a.grid,
        "tol": tol,
        "method": a.method if float(tol) > 0 else "lu",
        "growth": getattr(a, "growth", False),
        "concentration": getattr(a, "concentration", 0.0),
        "reduced_layers": raw.count("concentration n="),
        "interpolation": getattr(a, "interpolation", 0.0),
        "interpolated_layers": raw.count("angular id n="),
        "inner": getattr(a, "inner", False),
        "inner_layers": len(re.findall(r"angular id [^\n]+band=1[0-3]\b", raw)),
        "phase_fit": getattr(a, "phase_fit", False),
        "contact_mix": getattr(a, "contact_mix", 0.0),
        "orthogonalizations": raw.count(" pivot_ratio "),
        "max_pivot_ratio": max(
            map(float, re.findall(r"pivot_ratio ([.\de+\-]+)", raw)), default=None
        ),
        "retries": raw.count("retrying with conservative chart cadence"),
        "solve_s": mid - begin,
        "average_s": end - mid,
        "total_s": end - begin,
        "layers_s": sum(
            map(float, re.findall(r"layer \d+/\d+ seconds ([.\de+\-]+)", raw))
        ),
        "Csca": csca,
        "energy": diag["energy_balance_relative"],
        "fallback": counts[0],
        "one": counts[1],
        "two": counts[2],
        "three": counts[3],
        "max_norm": max(norms, default=None),
    }
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("out", type=Path)
    parser.add_argument("--device", choices=["cpu", "cuda"], default="cpu")
    parser.add_argument("--build", type=Path, default=ROOT / "build")
    parser.add_argument("--threads", type=int, default=4)
    group = parser.add_mutually_exclusive_group()
    group.add_argument(
        "--integrated-pct",
        type=float,
        help="Select SO(3) order by integrated power budget, including selection time",
    )
    group.add_argument(
        "--contract", type=int, help="Spherical order for the analytical SO(3) mean"
    )
    parser.add_argument("--angles", type=int, default=181)
    parser.add_argument("--ka", type=float, default=20.0)
    parser.add_argument("--order", type=int, default=54)
    parser.add_argument("--nr", type=int, default=128)
    parser.add_argument("--nt", type=int, default=192)
    parser.add_argument(
        "--grid", choices=["midpoint", "dispersion"], default="midpoint"
    )
    parser.add_argument("--repeat", type=int, default=2)
    parser.add_argument(
        "--method",
        choices=("neumann", "chebyshev", "anchored", "spectral"),
        default="neumann",
    )
    parser.add_argument(
        "--growth",
        action="store_true",
        help="Adapt CUDA chart normalization in all sectors",
    )
    parser.add_argument(
        "--phase-fit",
        action="store_true",
        help="Match the exact homogeneous cell trace in the trial",
    )
    parser.add_argument(
        "--contact-mix",
        type=float,
        default=0.0,
        help="Fraction of the face intersection radius in the trial mesh monitor (0 to 1)",
    )
    parser.add_argument(
        "--concentration",
        type=float,
        default=0.0,
        help="Skip weak vector waves on each CUDA shell. Local energy threshold. Compare to the same settings at the first --tol without mode selection.",
    )
    parser.add_argument(
        "--interpolation",
        type=float,
        default=0.0,
        help="Use m-block interpolative decomposition on outer layers. Requires --concentration and a spectral method. Compare to row selection alone.",
    )
    parser.add_argument(
        "--inner",
        action="store_true",
        help="Include the homogeneous-sphere correction on eligible inner layers. Requires --interpolation and --method spectral.",
    )
    parser.add_argument("--tol", nargs="+", default=["1e-4", "2e-3"])
    parser.add_argument(
        "--reference-neumann",
        type=float,
        help="Compare to the original Neumann solver at this tolerance and the original normalization cadence (default reference is LU)",
    )
    a = parser.parse_args()
    if a.reference_neumann is not None and not 0 < a.reference_neumann <= 0.01:
        parser.error("--reference-neumann must be in (0, 0.01]")
    if not 0 <= a.contact_mix <= 1 or (
        (a.phase_fit or a.contact_mix) and a.grid != "dispersion"
    ):
        parser.error("--phase-fit and --contact-mix in [0,1] require --grid dispersion")
    if not 0 <= a.concentration <= 0.01 or (a.concentration and a.device != "cuda"):
        parser.error("--concentration requires CUDA and a threshold in [0,0.01]")
    if not 0 <= a.interpolation <= 0.001 or (
        a.interpolation
        and (
            not a.concentration
            or a.method == "neumann"
            or a.reference_neumann is not None
        )
    ):
        parser.error(
            "--interpolation needs --concentration, a spectral method, a tolerance in (0,0.001] and the same radial reference"
        )
    if a.inner and (not a.interpolation or a.method != "spectral"):
        parser.error("--inner requires --interpolation and --method spectral")
    if a.growth and a.device != "cuda":
        parser.error("--growth requires --device cuda")
    if a.integrated_pct is not None and not 0 < a.integrated_pct <= 100:
        parser.error("--integrated-pct must be in (0,100]")
    if a.contract is not None and not 1 <= a.contract <= a.order:
        parser.error("Contraction order must be positive and at most --order")
    if (
        a.repeat < 1
        or a.angles < 2
        or a.threads < 1
        or any(not 0 < float(t) <= 0.01 for t in a.tol)
        or len(set(a.tol)) != len(a.tol)
    ):
        parser.error("Use positive repeats and unique tolerances in (0, 0.01].")
    a.out.mkdir(parents=True, exist_ok=False)
    results = []
    reference = argparse.Namespace(**vars(a))
    reference.interpolation = 0.0
    reference.inner = False
    if not a.interpolation:
        reference.concentration = 0.0
    if a.concentration and a.reference_neumann is None:
        order = [a.tol[0]] + a.tol
    else:
        reference.method = "neumann"
        reference.growth = False
        reference.phase_fit = False
        reference.contact_mix = 0.0
        order = [str(a.reference_neumann or 0)] + a.tol
    for rep in range(a.repeat):
        for i in range(len(order)) if rep % 2 == 0 else reversed(range(len(order))):
            folder = a.out / f"pass{rep}_method{i}"
            settings = a if i else reference
            if a.device == "cuda":
                while True:
                    with acquire_gpu(blocking=True):
                        if not gpu_processes():
                            result = measure(settings, folder, order[i])
                            break
                    time.sleep(15)
            else:
                result = measure(settings, folder, order[i])
            result["variant"] = i
            result.update(errors(folder, a.out / "pass0_method0"))
            results.append(result)
            print(json.dumps(result), flush=True)
            with (a.out / "runs.csv").open("w") as f:
                w = csv.DictWriter(f, fieldnames=result.keys())
                w.writeheader()
                w.writerows(results)
    for i, t in enumerate(order):
        group = [r for r in results if r["variant"] == i]
        med = {
            k: statistics.median(r[k] for r in group)
            for k in ("solve_s", "average_s", "total_s", "layers_s")
        }
        if i == 0:
            base = med
        print(
            "reference" if i == 0 else "trial",
            group[0]["method"],
            t,
            med,
            "speedup",
            base["total_s"] / med["total_s"],
        )


if __name__ == "__main__":
    main()
