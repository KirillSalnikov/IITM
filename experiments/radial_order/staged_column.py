"""Experimental staged spherical order for the fitted, lossless hexagonal-column solver."""
import argparse
from contextlib import contextmanager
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
from average import average, check_native_order, bullet_limit
from run import acquire_gpu, gpu_processes


@contextmanager
def gpu_packet():
    while True:
        with acquire_gpu(blocking=True):
            if not gpu_processes():
                yield
                return
        time.sleep(2)


def restricted_count(order, sector, cap):
    return sum((min(l,cap)-sector)//6 - (-min(l,cap)-1-sector)//6 for l in range(1, order+1))


def saved_layer(path, plan, order, sector, parity, stop):
    if not path.exists():
        return 0
    with path.open("rb") as stream:
        header = stream.readline().split()
        layer = int(stream.readline())
        offset = stream.tell()
    fmt = b"IITMHEX3" if plan.get("radial_grid") == "midpoint" else b"IITMHEX2"
    if plan.get("radial_grid") == "dispersion":
        fmt = b"IITMHEX6"
    if plan.get("polar_frozen", False):
        fmt = b"IITMHEX5" if plan.get("radial_nested", False) else b"IITMHEX4"
    if plan.get("shape", "prism") != "prism":
        fmt = {"bullet": b"IITMBUL4", "droxtal": b"IITMDRX3"}[plan["shape"]]
    modes = sum((l-sector)//6 - (-l-1-sector)//6 for l in range(1, order+1))
    if fmt == b"IITMBUL4":
        cap = plan.get("bullet_mmax")
        if cap:
            fmt = f"IITMBT{cap}".encode()
            modes = restricted_count(order, sector, cap)
        modes *= 2
    state = path.suffix == ".state"
    if state:
        # Atomic real charts contain one unsplit matrix pair, or two equal
        # reflection parts. The order and the full count are in the header.
        parts = 2 if sector in (0, 3) else 1
        part = modes//parts
        bytes_expected = offset + parts*(len(str(part))+1+8*part+8*part*part)
        if not plan.get("project_output") or layer <= 0 or layer >= plan["nr"]:
            raise ValueError(f"Unexpected chart state {path}")
    else:
        bytes_expected = offset + 16*modes*modes
    if (len(header) != 10 or header[0] != fmt
            or tuple(map(float, header[1:4])) != (plan["ka"], plan["index"], plan["aspect"])
            or tuple(map(int, header[4:])) != (order, plan["nr"], plan["nt"], sector, parity, modes)
            or not 0 <= layer <= stop or path.stat().st_size != bytes_expected):
        raise ValueError(f"Incompatible stage checkpoint {path}")
    return layer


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
    cap = bullet_limit(header[0].decode())
    if cap:
        extra = 2*(restricted_count(order, sector, cap) - restricted_count(old_order, sector, cap))
    elif header[0] in (b"IITMBUL3", b"IITMBUL4"):
        extra *= 2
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
        workers=1, resume=False, radial_grid="gauss", angles=181, device="cpu", tf32_products=False,
        nested_radial=False, richardson=False):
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
    if tf32_products and device != "cuda":
        raise ValueError("TF32 products require CUDA")
    if device not in ("cpu", "cuda") or (device == "cuda" and workers != 1):
        raise ValueError("CUDA uses one sector worker per card")
    if not (ROOT / "build" / f"iitm_hex_{device}").is_file():
        raise FileNotFoundError(f"Build iitm_hex_{device} before starting")
    if angles < 2:
        raise ValueError("At least two output angles are required")
    if radial_grid not in ("gauss", "midpoint", "dispersion"):
        raise ValueError("Unknown radial grid")
    if radial_grid == "dispersion" and (index <= 1 or nested_radial or richardson):
        raise ValueError("Dispersion requires index > 1 and a single non-nested grid")
    if richardson:
        nested_radial = True
        if nr < 48 or any(stop % 2 for _, stop in stages):
            raise ValueError("Richardson requires Nr >= 48 and even layer endpoints")
    if nested_radial:
        if nr < 24 or aspect < 1:
            raise ValueError("Nested midpoint panels require Nr >= 24 and aspect >= 1")
        radial_grid = "midpoint"
    if resume:
        if not output.is_dir():
            raise FileNotFoundError(output)
    else:
        output.mkdir(parents=True, exist_ok=False)
    plan = dict(ka=ka, index=index, aspect=aspect, nr=nr, nt=nt, wavelength=wavelength,
                stages=[list(pair) for pair in stages], contraction_order=contraction_order or stages[-1][0])
    if nested_radial:
        plan.update(polar_frozen=True, radial_nested=True)
    if richardson:
        plan["richardson"] = True
    if tf32_products:
        plan["tf32_products"] = True
    if device != "cpu":
        plan["device"] = device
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


def solve_stages(plan, output, threads, workers, resume, *, layers_only=False, sector_pool=None):
    ka, index, aspect = plan["ka"], plan["index"], plan["aspect"]
    nr, nt, stages = plan["nr"], plan["nt"], plan["stages"]
    wavelength, contraction_order = plan["wavelength"], plan["contraction_order"]
    stage_dirs = [output if stop == nr else output / f"stage-{i+1}"
                  for i, (_, stop) in enumerate(stages)]
    for folder in stage_dirs:
        folder.mkdir(exist_ok=True)
    rule = plan.get("radial_grid", "fitted")
    per_worker = threads // workers
    env = dict(os.environ, OPENBLAS_NUM_THREADS=str(per_worker), OMP_NUM_THREADS=str(per_worker),
               IITM_FAST_LAYERS="1", IITM_CHECKPOINT_EVERY="128", IITM_LAYER_RULE="radial",
               IITM_HEX_SHAPE="prism", IITM_POLAR_FROZEN="1" if plan.get("polar_frozen") else "0",
               IITM_RADIAL_NESTED="1" if plan.get("radial_nested") else "0")

    device = plan.get("device", "cpu")
    env["IITM_CUDA_TF32_PRODUCTS"] = "1" if plan.get("tf32_products") else "0"
    binary = ROOT / "build" / f"iitm_hex_{device}"

    def advance(command, stop, log):
        begin = time.monotonic()
        subprocess.run([*command, str(stop), rule], env=env, stdout=log,
                       stderr=subprocess.STDOUT, check=True)
        return time.monotonic() - begin

    def solve_sector(pair):
        elapsed = 0.
        sector, parity = pair
        name = f"s{sector}p{parity}.bin"
        for i, (order, stop) in enumerate(stages):
            folder = stage_dirs[i]
            path = folder / name
            if i and not path.exists():
                promote(stage_dirs[i-1] / name, path, order, stages[i-1][1], sector)
            saved = saved_layer(path, plan, order, sector, parity, stop)
            if saved == stop:
                continue
            command = [binary, str(ka), str(index), str(aspect), str(order),
                       str(nr), str(nt), str(sector), str(parity), device, folder]
            with (folder / f"s{sector}p{parity}.log").open("a") as log:
                if device == "cpu":
                    elapsed += advance(command, stop, log)
                    continue
                # Release the shared GPU lock at least once per 64 new layers.
                while True:
                    end = min(saved + 64, stop)
                    with gpu_packet():
                        elapsed += advance(command, end, log)
                    if end == stop:
                        break
                    saved = end
        return elapsed

    # Sectors 1 and 2 have no vertical-mirror split and take the longest.
    pairs = [(sector, parity) for sector in (1, 2, 0, 3) for parity in (0, 1)]
    t = time.monotonic()
    if sector_pool is not None:
        # Multi-index sums share a single CPU budget across independent grids.
        # Idle mirror-sector workers take the next low-order correction.
        if device != "cpu" or not layers_only or plan.get("richardson"):
            raise ValueError("A shared sector pool needs independent CPU layer jobs")
        return [sector_pool.submit(solve_sector, pair) for pair in pairs]
    coarse = None
    coarse_stats = None
    if plan.get("richardson"):
        # The same physical order transitions on N/2 and N layers. Only one
        # SO(3) contraction, after combining the two complex T-matrices.
        coarse = output / "coarse"
        coarse_plan = dict(plan, nr=nr//2, stages=[[l, stop//2] for l, stop in stages], richardson=False)
        coarse_stats = solve_stages(coarse_plan, coarse, threads, workers, resume, layers_only=True)
    with ThreadPoolExecutor(max_workers=workers) as pool:
        worker_times = list(pool.map(solve_sector, pairs))
    matrix_s = time.monotonic()-t
    theta = np.linspace(0., 180., plan.get("angles", 181))
    if layers_only:
        return dict(matrix_s=matrix_s, worker_s=sum(worker_times))
    if coarse is None and (contraction_order is None or contraction_order == stages[-1][0]):
        average(output,wavelength,ROOT/"build/compact_so3",threads,theta)
    else:
        from average_order import average_order
        contracted = output / f"average-L{contraction_order}"
        average_order(output, contracted, contraction_order, wavelength, threads, theta,
                      resume_output=resume, coarse=coarse)

    stats = dict(ka=ka,index=index,aspect=aspect,nr=nr,nt=nt,stages=stages,threads=threads,workers=workers,
                 contraction_order=contraction_order or stages[-1][0],matrix_s=matrix_s,total_s=time.monotonic()-t)
    if coarse_stats:
        stats.update(coarse_matrix_s=coarse_stats["matrix_s"], richardson=True)
    if device == "cuda":
        worker_s = sum(worker_times) + (coarse_stats["worker_s"] if coarse_stats else 0.)
        stats.update(device=device, cuda_process_s=worker_s, average_s=stats["total_s"]-matrix_s)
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
    p.add_argument("--radial-grid", choices=("gauss","midpoint","dispersion"), default="gauss",
                   help="Gauss (default), midpoint, or experimental phase-corrected midpoint (dispersion)")
    p.add_argument("--nested-radial", action="store_true",
                   help="Use nested midpoint panels with frozen polar counts")
    p.add_argument("--richardson", action="store_true",
                   help="Combine nested Nr/2 and Nr T-matrices, then average once. Use even endpoints")
    p.add_argument("--angles", type=int, default=181, help="Number of scattering angles, including 0 and 180 degrees")
    p.add_argument("--device", choices=("cpu", "cuda"), default="cpu", help="Layer solver backend; CUDA uses one worker")
    p.add_argument("--tf32-products", action="store_true", help="Allow TF32 in CUDA layer matrix products (experimental)")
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
    print(run(a.ka,a.index,a.aspect,a.nr,a.nt,pairs,a.output.resolve(),a.threads,a.wavelength,a.average_order,a.workers,a.resume,a.radial_grid,a.angles,a.device,a.tf32_products,a.nested_radial,a.richardson))


if __name__ == "__main__":
    main()
