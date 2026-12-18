"""Fresh CPU or CUDA timings for the SciIce column, staged order and analytical SO(3) mean."""

import argparse
import json
import os
import sys
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

from combine import trial
from compare import ASPECT, ROOT

sys.path.insert(0, str(ROOT / "experiments/radial_order"))
from staged_column import solve_stages


def study(
    out,
    size,
    mode,
    threads,
    coarse=None,
    low=None,
    project=False,
    angles=181,
    resume=False,
    grid="dispersion",
    device="cpu",
    fixed_order=False,
    packet=256,
):
    if size == 20:
        ka, nt, order, base, nr, limit, low0, coarse0 = (
            20.0,
            192,
            [41, 48, 54],
            56,
            96,
            36,
            34,
            36,
        )
        ends = [25, 40]
    elif size == 30:
        ka, nt, order, base, nr, limit, low0, coarse0 = (
            29.765856584602147,
            320,
            [64, 76, 92],
            112,
            160,
            52,
            50,
            64,
        )
        ends = [28, 65]
    elif size == 35:
        ka, nt, order, base, nr, limit, low0, coarse0 = (
            35.323972729121344,
            384,
            [78, 90, 108],
            128,
            192,
            64,
            60,
            76,
        )
        ends = [32, 74]
    elif size in (80, 100):
        # Extend the previously measured 80 schedule by keeping the same
        # physical stage boundaries (35% and 62.5% of the radial march).
        ka = float(size)
        nt, order, base, nr, limit, low0, coarse0 = (
            (768, [135, 142, 147], 320, 480, 127, 112, 208)
            if size == 80
            else (960, [169, 178, 184], 400, 600, 159, 140, 260)
        )
        ends = [round(0.35 * base), round(0.625 * base)]
    else:
        raise ValueError("Unsupported size")
    low = low0 if low is None else low
    coarse = coarse0 if coarse is None else coarse
    if not 3 <= low <= limit or not 8 <= coarse < nr:
        raise ValueError("Invalid correction grid")

    blocks = {}
    grid_seconds = {}

    def solve(n, folder, layers_only, small=False, pool=None):
        stage = (
            [[low, n]]
            if small
            else [[l, round(n * k / base)] for l, k in zip(order, ends + [base])]
        )
        if fixed_order and not small:
            stage = [[order[-1], n]]
        plan = {
            "ka": ka,
            "index": 1.3116,
            "aspect": ASPECT,
            "nr": n,
            "nt": nt,
            "stages": stage,
            "wavelength": 0.532,
            "contraction_order": limit,
            "radial_grid": grid,
            "angles": angles,
        }
        if device == "cuda":
            plan.update(
                contraction_order=min(limit, stage[-1][0]),
                unsplit_ortho=8,
                radial_no_pivot=True,
            )
        folder.mkdir(exist_ok=resume)
        manifest = folder / "stages.json"
        if manifest.exists():
            if json.loads(manifest.read_text()) != plan:
                raise ValueError(f"Different parameters in {manifest}")
        else:
            manifest.write_text(json.dumps(plan, indent=2))
        if device == "cuda":
            from hybrid_column import solve as hybrid_solve

            started = time.perf_counter()
            blocks[folder.name] = hybrid_solve(
                plan,
                folder,
                False,
                threads,
                min(threads, 4),
                threads,
                cuda_chart=True,
                packet=packet,
                layers_only=True,
            )
            grid_seconds[folder.name] = time.perf_counter() - started
            return []
        blocks[folder.name] = folder
        return solve_stages(
            plan,
            folder,
            threads,
            min(threads, 8),
            resume,
            layers_only=layers_only,
            sector_pool=pool,
        )

    out.mkdir(parents=True, exist_ok=resume)
    if resume and (out / "study.json").exists():
        raise ValueError("This calculation is already complete")
    config = {
        "size": size,
        "mode": mode,
        "low": low,
        "coarse": coarse,
        "project": project,
        "grid": grid,
        "angles": angles,
        "threads": threads,
        "nr": nr,
        "nt": nt,
        "order": order,
    }
    if fixed_order:
        config["fixed_order"] = True
    if device != "cpu":
        config["device"] = device
        if packet != 256:
            config["packet"] = packet
    settings = out / "settings.json"
    if settings.exists():
        if json.loads(settings.read_text()) != config:
            raise ValueError("Resume requires identical study settings")
    else:
        settings.write_text(json.dumps(config, indent=2))
    start = time.perf_counter()
    if mode == "sum":
        with ThreadPoolExecutor(min(threads, 8)) as pool:
            jobs = solve(coarse, out / "large", True, pool=pool)
            jobs += solve(nr, out / "lo1", True, True, pool=pool)
            jobs += solve(coarse, out / "lo0", True, True, pool=pool)
            for job in jobs:
                job.result()
        matrix_s = time.perf_counter() - start
        trial(
            blocks["large"],
            blocks["lo0"],
            blocks["lo1"],
            out / "mean",
            threads,
            project=project,
            contract=limit,
            angles=angles,
            resume=resume,
        )
        folder = out / "mean"
    else:
        n = {"short": base, "fine": nr, "coarse": coarse}[mode]
        folder = out / "large" / f"average-L{limit}"
        if device == "cuda":
            import numpy as np
            from average_order import average_order

            solve(n, out / "large", True)
            matrix_s = time.perf_counter() - start
            average_order(
                blocks["large"],
                folder,
                limit,
                0.532,
                threads,
                np.linspace(0, 180, angles),
                resume_output=resume,
            )
        else:
            matrix_s = solve(n, out / "large", False)["matrix_s"]
    result = {
        "mode": mode,
        "device": device,
        "grid_seconds": grid_seconds,
        "blocks": {k: str(v.resolve()) for k, v in blocks.items()},
        "timing_scope": "resume_invocation" if resume else "complete_run",
        "total_s": time.perf_counter() - start,
        "solve_s": matrix_s,
        "ka": ka,
        "nt": nt,
        "threads": threads,
        "mean": str(folder),
        "project": project,
        "inputs": [
            json.loads(p.read_text()) for p in sorted(out.glob("*/stages.json"))
        ],
    }
    (out / "study.json").write_text(json.dumps(result, indent=2))
    print(
        mode, round(result["total_s"], 4), round(result["solve_s"], 4), out, flush=True
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("out", type=Path)
    p.add_argument(
        "--size",
        type=int,
        choices=(20, 30, 35, 80, 100),
        default=20,
        help="30 and 35 use the archived ka=29.7658565846 and 35.3239727291 sizes",
    )
    p.add_argument("--mode", choices=("sum", "coarse", "short", "fine"), default="sum")
    p.add_argument("--coarse", type=int)
    p.add_argument("--low", type=int)
    p.add_argument("--threads", type=int, default=8)
    p.add_argument("--angles", type=int, default=181)
    p.add_argument("--project", action="store_true")
    p.add_argument("--resume", action="store_true")
    p.add_argument(
        "--fixed-order",
        action="store_true",
        help="Use the final spherical order from the first layer on the large grid",
    )
    p.add_argument(
        "--packet",
        type=int,
        default=256,
        help="Maximum layers per CUDA process, default 256",
    )
    p.add_argument("--device", choices=("cpu", "cuda"), default="cpu")
    p.add_argument("--grid", choices=("midpoint", "dispersion"), default="dispersion")
    a = p.parse_args()
    if a.packet < 1 or a.device == "cpu" and a.packet != 256:
        p.error("A custom positive packet length requires CUDA")
    if a.angles < 2 or a.threads < 1 or a.project and a.mode != "sum":
        p.error("Invalid threads or projection")
    if any(k.startswith("IITM_") for k in os.environ):
        p.error("Run with a clean IITM environment")
    study(**vars(a))
