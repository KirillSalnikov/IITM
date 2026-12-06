"""Experimental staged spherical order for the fitted, lossless hexagonal-column solver."""
import argparse
import fcntl
from concurrent.futures import ThreadPoolExecutor
import json
import os
from pathlib import Path
import subprocess
import sys
import time

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "scripts"))
from average import average, check_native_order


def promote(source, target, order, step, sector):
    with source.open("rb") as stream:
        header = stream.readline().split()
        done = int(stream.readline())
        n = int(header[-1])
        offset = stream.tell()
    old_order = int(header[4])
    if (done != step or source.stat().st_size != offset + 16 * n * n
            or order <= old_order):
        raise ValueError(f"Incompatible stage checkpoint {source}")
    # Native ordering is by degree first, so every retained mode keeps its index.
    extra = sum(1 for l in range(old_order + 1, order + 1) for m in range(-l, l + 1)
                if m % 6 == sector)
    header[4], header[-1] = str(order).encode(), str(n + extra).encode()
    temporary = target.with_suffix(".tmp")
    with temporary.open("wb") as stream:
        stream.write(b" ".join(header) + b"\n" + str(step).encode() + b"\n")
        new_offset = stream.tell()
        stream.truncate(new_offset + 16 * (n + extra)**2)
    if n:
        old = np.memmap(source, np.complex128, "r", offset=offset, shape=(n, n), order="F")
        new = np.memmap(temporary, np.complex128, "r+", offset=new_offset,
                        shape=(n + extra, n + extra), order="F")
        new[:n, :n] = old
        new.flush()
        del old, new
    temporary.replace(target)


def run(ka, index, aspect, nr, nt, stages, output, threads, wavelength, contraction_order=None,
        workers=1, resume=False, radial_grid="gauss", angles=181):
    if (not stages or stages[-1][1] != nr or min(nr,nt,threads) < 1 or nt % 2
        or any(l <= prev_l or stop <= prev_stop for (prev_l,prev_stop),(l,stop)
               in zip([(0,0)] + stages, stages))):
        raise ValueError("Orders and layer endpoints must increase and the last endpoint must equal Nr")
    if not all(np.isfinite(v) and v > 0 for v in (ka, index, aspect, wavelength)):
        raise ValueError("ka, index, aspect and wavelength must be positive finite values")
    if stages[-1][0] > 368:
        raise ValueError("The hexagonal layer solver supports orders up to 368")
    check_native_order(contraction_order or stages[-1][0], ROOT / "build/compact_so3")
    if contraction_order is not None and not 1 <= contraction_order <= stages[-1][0]:
        raise ValueError("Invalid contraction order")
    if not 1 <= workers <= min(8, threads):
        raise ValueError("Workers must fit within the requested threads and eight sectors")
    if angles < 2:
        raise ValueError("At least two output angles are required")
    if radial_grid not in ("gauss", "midpoint"):
        raise ValueError("Unknown radial grid")
    if resume:
        if not output.is_dir():
            raise FileNotFoundError(output)
    else:
        output.mkdir(parents=True, exist_ok=False)
    plan = dict(ka=ka, index=index, aspect=aspect, nr=nr, nt=nt, wavelength=wavelength,
                stages=[list(pair) for pair in stages], contraction_order=contraction_order or stages[-1][0])
    if angles != 181:
        plan["angles"] = angles
    if radial_grid != "gauss":
        plan["radial_grid"] = radial_grid
    with (output / ".staged.lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        manifest = output / "stages.json"
        if resume:
            if not manifest.is_file() or json.loads(manifest.read_text()) != plan:
                raise ValueError("The saved physical parameters and stage schedule must match --resume")
        else:
            temporary = manifest.with_suffix(".tmp")
            temporary.write_text(json.dumps(plan, indent=2))
            temporary.replace(manifest)
        return solve_stages(plan, output, threads, workers, resume)


def solve_stages(plan, output, threads, workers, resume):
    ka, index, aspect = plan["ka"], plan["index"], plan["aspect"]
    nr, nt, stages = plan["nr"], plan["nt"], plan["stages"]
    wavelength, contraction_order = plan["wavelength"], plan["contraction_order"]
    stage_dirs = [output if stop == nr else output / f"stage-{i+1}"
                  for i, (_, stop) in enumerate(stages)]
    for folder in stage_dirs:
        folder.mkdir(exist_ok=True)
    rule = "midpoint" if plan.get("radial_grid") == "midpoint" else "fitted"
    per_worker = threads // workers
    env = dict(os.environ, OPENBLAS_NUM_THREADS=str(per_worker), OMP_NUM_THREADS=str(per_worker),
               IITM_FAST_LAYERS="1", IITM_CHECKPOINT_EVERY="128", IITM_LAYER_RULE="radial")

    def solve_sector(pair):
        sector, parity = pair
        name = f"s{sector}p{parity}.bin"
        for i, (order, stop) in enumerate(stages):
            folder = stage_dirs[i]
            if i and not (folder / name).exists():
                promote(stage_dirs[i-1] / name, folder / name, order, stages[i-1][1], sector)
            command = [ROOT / "build/iitm_hex_cpu", str(ka), str(index), str(aspect), str(order),
                       str(nr), str(nt), str(sector), str(parity), "cpu", folder, str(stop), rule]
            with (folder / f"s{sector}p{parity}.log").open("a") as log:
                subprocess.run(command, env=env, stdout=log, stderr=subprocess.STDOUT, check=True)

    # Sectors 1 and 2 have no vertical-mirror split and take the longest.
    pairs = [(sector, parity) for sector in (1, 2, 0, 3) for parity in (0, 1)]
    t = time.monotonic()
    with ThreadPoolExecutor(max_workers=workers) as pool:
        list(pool.map(solve_sector, pairs))
    matrix_s = time.monotonic()-t
    theta = np.linspace(0., 180., plan.get("angles", 181))
    if contraction_order is None or contraction_order == stages[-1][0]:
        average(output,wavelength,ROOT/"build/compact_so3",threads,theta)
    else:
        from average_order import average_order
        contracted = output / f"average-L{contraction_order}"
        average_order(output, contracted, contraction_order, wavelength, threads, theta,
                      resume_output=resume)

    stats = dict(ka=ka,index=index,aspect=aspect,nr=nr,nt=nt,stages=stages,threads=threads,workers=workers,
                 contraction_order=contraction_order or stages[-1][0],matrix_s=matrix_s,total_s=time.monotonic()-t)
    stats["timing_scope"] = "resume_invocation" if resume else "complete_run"
    timing_file = "resume-timing.json" if resume else "timing.json"
    (output / timing_file).write_text(json.dumps(stats, indent=2))
    return stats


def main(argv=None):
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--ka",type=float,required=True)
    p.add_argument("--index",type=float,default=1.3116)
    p.add_argument("--aspect",type=float,default=1.6495721976846451)
    p.add_argument("--wavelength",type=float,default=.532)
    p.add_argument("--nr",type=int,required=True)
    p.add_argument("--nt",type=int,required=True)
    p.add_argument("--stages",required=True,help="Increasing order:completed-layer pairs, e.g. 40:305,54:480")
    p.add_argument("--average-order",type=int,help="Highest mode in angular contraction; full matrix is retained")
    p.add_argument("--radial-grid", choices=("gauss","midpoint"), default="gauss",
                   help="Radial nodes within each geometry panel (default: gauss)")
    p.add_argument("--angles", type=int, default=181, help="Number of scattering angles, including 0 and 180 degrees")
    p.add_argument("--threads",type=int,default=2)
    p.add_argument("--resume",action="store_true",help="Continue a saved run with the same physical parameters and stages")
    p.add_argument("--workers",type=int,default=1,help="Concurrent sectors sharing the thread budget")
    p.add_argument("--output",type=Path,required=True)
    a=p.parse_args(argv)
    try:
        pairs = [tuple(map(int, stage.split(":"))) for stage in a.stages.split(",")]
        if any(len(pair) != 2 for pair in pairs):
            raise ValueError
    except ValueError:
        p.error("--stages expects comma-separated order:layer pairs")
    print(run(a.ka,a.index,a.aspect,a.nr,a.nt,pairs,a.output.resolve(),a.threads,a.wavelength,a.average_order,a.workers,a.resume,a.radial_grid,a.angles))


if __name__ == "__main__":
    main()
