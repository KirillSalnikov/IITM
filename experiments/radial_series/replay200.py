"""Compare two CUDA algorithms on the same short intervals of the SciIce ka=200 run.

An optional portable T block is read once per solver run. Native chart files
are deliberately ignored. The full matrices live only in a temporary directory.
"""

import argparse
import json
import os
import re
import subprocess
import sys
import tempfile
import time
from pathlib import Path

import numpy as np
from compare import ROOT, acquire_gpu, gpu_processes

sys.path.insert(0, str(ROOT / "experiments/radial_order"))
from staged_column import promote

PLAN = json.loads((ROOT / "experiments/radial_order/ka200.json").read_text())
# Target order, sector, layer already completed. At a stage boundary use
# the same order promotion as a fresh staged_column.py computation.
CASES = {
    "inner": (300, 1, 0),
    "inner3": (300, 3, 0),
    "promote3": (340, 3, 120),
    "edge3": (368, 3, 750),
    "outer3": (368, 3, 992),
}


def block(path):
    with path.open("rb") as f:
        meta = f.readline().split()
        step = int(f.readline())
        offset = f.tell()
    if (
        len(meta) != 10
        or meta[0] != b"IITMHEX3"
        or path.stat().st_size != offset + 16 * int(meta[-1]) ** 2
    ):
        raise ValueError(f"Bad portable block {path}")
    return meta, step, np.memmap(path, dtype=np.complex128, mode="r", offset=offset)


def difference(reference, trial, seed):
    key, step, a = block(reference)
    other, end, b = block(trial)
    if other != key or step != end:
        raise ValueError("Mismatched outputs")
    c = None
    if seed:
        original, start, c = block(seed)
        if original != key or start >= step:
            raise ValueError("Wrong seed basis or layer")
    err = den = update = 0.0
    for j in range(0, len(a), 2**20):
        s = slice(j, j + 2**20)
        err += np.sum(abs(a[s] - b[s]) ** 2)
        den += np.sum(abs(a[s]) ** 2)
        if c is not None:
            update += np.sum(abs(a[s] - c[s]) ** 2)
    if den <= 0 or not np.isfinite(den + err + update):
        raise ArithmeticError("Invalid reference or nonfinite T block")
    return 100 * np.sqrt(err / den), 100 * np.sqrt(err / update) if update else None


def timings(log, start, stop, elapsed):
    # Both mirror parts can reorthogonalize during the same timed layer.
    times = []
    conditioned = []
    offset = 0
    for m in re.finditer(rf"layer (\d+)/{PLAN['nr']} seconds ([.\de+\-]+)", log):
        if int(m[1]) != start + len(times) + 1:
            raise RuntimeError("Unexpected layer number")
        times.append(float(m[2]))
        conditioned.append("pivot_ratio" in log[offset : m.start()])
        offset = m.end()
    if len(times) != stop - start or "retrying" in log:
        raise RuntimeError("Retry or incomplete layer interval")
    t = np.asarray(times)
    if not np.all(np.isfinite(t) & (t > 0)):
        raise ValueError("Invalid layer timing")
    middle = t[1:-1]
    mask = np.array(conditioned[1:-1])
    return {
        "elapsed_s": elapsed,
        "first_s": t[0],
        "last_s": t[-1],
        "middle_s": middle.sum(),
        "middle_avg_s": middle.mean(),
        "median_s": np.median(middle),
        "interpolated": log.count("angular id n="),
        "selected": log.count("concentration n="),
        "orthogonalizations": log.count("pivot_ratio"),
        "middle_steps_with_ortho": int(mask.sum()),
        "middle_s_with_ortho": middle[mask].sum(),
    }


def measure(args, variant, folder, seed):
    order, sector, start = CASES[args.case]
    stop = start + args.steps
    folder.mkdir()
    trial = variant == "id"
    env = {k: v for k, v in os.environ.items() if not k.startswith("IITM_")}
    env.update(
        OMP_NUM_THREADS=str(args.threads),
        OPENBLAS_NUM_THREADS=str(args.threads),
        OMP_WAIT_POLICY="PASSIVE",
        IITM_FAST_LAYERS="1",
        IITM_LAYER_RULE="radial",
        IITM_CHECKPOINT_EVERY=str(PLAN["nr"]),
        IITM_RADIAL_SERIES=".001",
        IITM_RADIAL_METHOD="spectral",
        IITM_RADIAL_LOG="1",
        IITM_CUDA_CHART="1",
        IITM_CHART_LOG="1",
        IITM_CHART_GROWTH="1",
        IITM_CHART_REQUIRED="1",
        IITM_CUDA_TF32_PRODUCTS="0",
        IITM_RADIAL_NOPIVOT="1",
        IITM_UNSPLIT_ORTHO="8",
        IITM_CHART_CONCENTRATION="1e-6",
        IITM_CHART_ID="1e-7" if trial else "0",
        IITM_CHART_ID_INNER="1" if trial else "0",
    )
    if seed:
        env["IITM_BENCH_SEED"] = str(seed.resolve())
    command = [
        args.build / "iitm_hex_cuda",
        PLAN["ka"],
        PLAN["index"],
        PLAN["aspect"],
        order,
        PLAN["nr"],
        PLAN["nt"],
        sector,
        0,
        "cuda",
        folder,
        stop,
        PLAN["radial_grid"],
    ]
    logfile = args.out / (variant + ".log")
    with logfile.open("x") as f:
        t = time.perf_counter()
        subprocess.run(
            list(map(str, command)),
            env=env,
            stdout=f,
            stderr=subprocess.STDOUT,
            check=True,
        )
        elapsed = time.perf_counter() - t
    log = logfile.read_text()
    stats = timings(log, start, stop, elapsed)
    if trial and not stats["interpolated"]:
        raise RuntimeError("No layers used interpolation")
    print(variant, json.dumps(stats), flush=True)
    return stats, folder / f"s{sector}p0.bin"


def replay(args, tmp):
    order, sector, start = CASES[args.case]
    seed = args.seed
    from_order = order
    if seed:
        meta, step, _ = block(seed)
        from_order = {end: L for L, end in PLAN["stages"]}.get(start, order)
        if step != start or list(map(int, meta[4:9])) != [
            from_order,
            PLAN["nr"],
            PLAN["nt"],
            sector,
            0,
        ]:
            raise ValueError(
                "Wrong source, expected the start block specified by --case"
            )
    result = {}
    while True:
        with acquire_gpu(blocking=True):
            if not gpu_processes():
                if seed and from_order != order:
                    target = tmp / "promoted.bin"
                    promote(seed, target, order, start, sector)
                    seed = target
                for variant in ("id", "rows") if sector == 3 else ("rows", "id"):
                    result[variant] = measure(args, variant, tmp / variant, seed)
                a, ref = result["rows"]
                b, trial = result["id"]
                diff, increment = difference(ref, trial, seed)
                break
        time.sleep(2)
    return {
        "case": args.case,
        "L": order,
        "sector": sector,
        "first": start + 1,
        "last": start + args.steps,
        "reference": a,
        "trial": b,
        "elapsed_speedup": a["elapsed_s"] / b["elapsed_s"],
        "middle_speedup": a["middle_s"] / b["middle_s"],
        "T_pct": diff,
        "delta_pct": increment,
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("out", type=Path)
    parser.add_argument("--case", choices=CASES, required=True)
    parser.add_argument("--build", type=Path, default=ROOT / "build")
    parser.add_argument("--seed", type=Path)
    parser.add_argument("--steps", type=int, default=32)
    parser.add_argument("--threads", type=int, default=8)
    args = parser.parse_args()
    order, _, start = CASES[args.case]
    if bool(start) != bool(args.seed):
        parser.error("Pass --seed for promote3, edge3 and outer3 only")
    if (
        args.threads < 1
        or args.steps < 3
        or start + args.steps > dict(PLAN["stages"])[order]
    ):
        parser.error(
            "Use positive threads and at least three layers in the selected stage"
        )
    args.out.mkdir(parents=True, exist_ok=False)
    with tempfile.TemporaryDirectory(dir=args.out) as folder:
        result = replay(args, Path(folder))
    summary = json.dumps(result, indent=2, allow_nan=False)
    (args.out / "summary.json").write_text(summary + "\n")
    print(summary)


if __name__ == "__main__":
    main()
