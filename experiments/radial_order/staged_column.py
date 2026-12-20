"""Experimental staged spherical order for the fitted, lossless hexagonal-column solver."""
import argparse
from contextlib import contextmanager
import fcntl
from concurrent.futures import ThreadPoolExecutor
import json
import os
from pathlib import Path
import subprocess
import shutil
import sys
import time

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
BIN = Path(os.environ.get("IITM_BIN_DIR", ROOT / "build"))
sys.path.insert(0, str(ROOT / "scripts"))
from average import average, check_native_order, bullet_limit
from refinement import GIB, apply_batch_flag, batch_flag, mode_counts, so3_batch, so3_ram
from run import acquire_gpu, configure_hollow_cuda, gpu_processes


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
    if plan.get("bore"):
        fmt = f"IITMBOR{chr(fmt[-1])}_{plan['bore']:.17g}".encode()
    if plan.get("cavity_mu"):
        fmt = f"IITMCAV{chr(fmt[-1])}_{plan['cavity_mu']:.17g}".encode()
    shape = plan.get("shape", "prism")
    if isinstance(shape, dict) and shape.get("backend") == "analytic_hex":
        shape = "prism"
    if shape != "prism":
        fmt = {"bullet": b"IITMBUL4", "droxtal": b"IITMDRX3"}[shape]
    modes = sum((l-sector)//6 - (-l-1-sector)//6 for l in range(1, order+1))
    if fmt == b"IITMBUL4":
        cap = plan.get("bullet_mmax")
        if cap:
            fmt = f"IITMBT{cap}".encode()
            modes = restricted_count(order, sector, cap)
        modes *= 2
    state = path.suffix == ".state"
    if state:
        # With one polarization per (l,m), odd orders leave a single
        # unpaired m=0 column in one of the vertical reflection parts.
        if sector in (0, 3):
            plus = modes//2 + int(modes % 2 and parity == 1)
            parts = (plus, modes-plus)
        else:
            parts = (modes,)
        bytes_expected = offset + sum(len(str(k))+1+8*k+8*k*k for k in parts)
        if not (plan.get("project_output") or plan.get("bore_state")) or layer <= 0 or layer >= plan["nr"]:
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


def stage_resources(plan):
    """Storage for a fresh run, including retained states and a contraction scratch copy."""
    order = plan["stages"][-1][0]
    contracted = plan["contraction_order"]
    def matrix_bytes(l):
        return 32 * sum(n*n for n in mode_counts(l)[:4])

    disk = matrix_bytes(order)
    scratch = matrix_bytes(contracted) if contracted != order or plan.get("richardson") else 0
    if plan.get("bore_state"):
        # Two real FP32 standing-wave arrays per part. For split sectors
        # sum squared sizes of the two mirror parts, not the full sector.
        states = 0
        for degree, _ in plan["stages"]:
            for sector,n in enumerate(mode_counts(degree)[:4]):
                entries = n*n if sector in (1,2) else (n//2)**2 + ((n+1)//2)**2
                states += 16*(entries+n)
    else:
        states = sum(matrix_bytes(l) for l,_ in plan["stages"][:-1])
    if plan.get("compact_checkpoints"):
        # One sector in flight, plus space for atomic state replacement.
        active = [max(mode_counts(degree)[:4]) for degree,_ in plan["stages"]]
        states = 8 * sum(n*n+n for n in active + [max(active)])
    if plan.get("richardson"):
        states = 2*states + disk
    required = disk + states + scratch + GIB
    return dict(T_GiB=round(disk/GIB, 3), storage_budget_GiB=round(required/GIB, 3),
                so3_batch=so3_batch(contracted) or "all",
                average_RAM_GiB=round(so3_ram(contracted, True, True, True)/GIB, 3))


def import_states(previous, output, plan):
    """Reuse complete earlier packets only, without modifying their source."""
    source = json.loads((previous / "stages.json").read_text())
    ignore = {"stages", "contraction_order", "angles", "packet_layers"}
    def settings(x):
        return {k:v for k,v in x.items() if k not in ignore}
    if not plan.get("bore_state") or plan.get("richardson") or settings(source) != settings(plan):
        raise ValueError("Reuse requires the same lossless CUDA bore, physics, grid and radial rule")
    for idx, (order, stop) in enumerate(plan["stages"][:-1]):
        if idx >= len(source["stages"]) or source["stages"][idx][0] != order:
            break
        final = idx == len(source["stages"])-1
        if not final and source["stages"][idx][1] != stop:
            break
        here = output / f"stage-{idx+1}"
        there = previous if final else previous / f"stage-{idx+1}"
        for sector in range(4):
            for parity in range(2):
                path = there / f"s{sector}p{parity}.state"
                if saved_layer(path, plan, order, sector, parity, stop) != stop:
                    raise ValueError(f"No matching state for layer {stop} in {path}")
                here.mkdir(exist_ok=True)
                for suffix in (".radial-series", ".state"):
                    src = path.with_suffix(suffix)
                    # A separate inode protects the original on all restart paths.
                    dest = here / src.name
                    tmp = dest.with_suffix(suffix+".tmp")
                    shutil.copyfile(src, tmp)
                    tmp.replace(dest)
        if final:
            break
    if not (output / "stage-1" / "s0p0.state").exists():
        raise ValueError("No compatible leading stages to import")


def run(ka, index, aspect, nr, nt, stages, output, threads, wavelength, contraction_order=None,
        workers=1, resume=False, radial_grid="gauss", angles=181, device="cpu", tf32_products=False,
        nested_radial=False, richardson=False, bore=None, packet_layers=None, plan_only=False, reuse=None,
        obj_geometry=None, cavity_mu=None, compact_checkpoints=False):
    if (not stages or stages[-1][1] != nr or min(nr,nt,threads) < 1 or nt % 2
        or any(l <= prev_l or stop <= prev_stop for (prev_l,prev_stop),(l,stop)
               in zip([(0,0)] + stages, stages))):
        raise ValueError("Orders and layer endpoints must increase and the last endpoint must equal Nr")
    if not all(np.isfinite(v) and v > 0 for v in (ka, index, aspect, wavelength)):
        raise ValueError("ka, index, aspect and wavelength must be positive finite values")
    if bore is not None and not 0 < bore < 1:
        raise ValueError("--bore needs a diameter ratio in (0,1)")
    if cavity_mu is not None and (not 0 < cavity_mu < 1 or bore is not None):
        raise ValueError("--cavity-mu needs 0 < 2h/H < 1 and excludes --bore")
    use_state = (bore is not None or cavity_mu is not None) and device == "cuda" and index > 1
    if compact_checkpoints and (not use_state or richardson or reuse):
        raise ValueError("--compact-checkpoints requires independent CUDA hollow-column stages")
    if use_state and (tf32_products or stages[0][0] < 6):
        raise ValueError("Hollow CUDA stages require L >= 6 and TF32 disabled")
    if packet_layers is not None and (not use_state or packet_layers < 1):
        raise ValueError("--packet-layers requires a positive size and a lossless CUDA hollow prism with index > 1")
    if stages[-1][0] > (440 if use_state else 368):
        raise ValueError("Orders 369..440 require a lossless CUDA hollow prism with index > 1")
    check_native_order(contraction_order or stages[-1][0], BIN / "compact_so3", check_memory=not plan_only)
    if contraction_order is not None and not 1 <= contraction_order <= stages[-1][0]:
        raise ValueError("Invalid contraction order")
    if not 1 <= workers <= min(8, threads):
        raise ValueError("Workers must fit within the requested threads and eight sectors")
    if tf32_products and device != "cuda":
        raise ValueError("TF32 products require CUDA")
    if device not in ("cpu", "cuda") or (device == "cuda" and workers != 1):
        raise ValueError("CUDA uses one sector worker per card")
    if not plan_only and not (BIN / f"iitm_hex_{device}").is_file():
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
    if resume and reuse:
        raise ValueError("Choose --resume or --reuse-stages")
    if resume:
        if not output.is_dir():
            raise FileNotFoundError(output)
    plan = dict(ka=ka, index=index, aspect=aspect, nr=nr, nt=nt, wavelength=wavelength,
                stages=[list(pair) for pair in stages], contraction_order=contraction_order or stages[-1][0])
    if obj_geometry is not None:
        # Keep the original OBJ identity and body axes for restart checks.
        plan["shape"] = obj_geometry
    if bore is not None:
        plan["bore"] = bore
    if cavity_mu is not None:
        plan["cavity_mu"] = cavity_mu
    if use_state:
        plan.update(bore_state=True, packet_layers=packet_layers or 128)
    if compact_checkpoints:
        plan["compact_checkpoints"] = True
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
    resources = stage_resources(plan)
    if plan_only:
        return dict(**plan, resources=resources)
    if not resume:
        output.parent.mkdir(parents=True, exist_ok=True)
        if shutil.disk_usage(output.parent).free < resources["storage_budget_GiB"] * GIB:
            raise OSError("Insufficient disk space for stages and angular contraction")
        output.mkdir(exist_ok=False)
    with (output / ".staged.lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        manifest = output / "stages.json"
        if resume:
            if not manifest.is_file() or json.loads(manifest.read_text()) != plan:
                raise ValueError("The saved physical parameters and stage schedule must match --resume")
        else:
            temporary = manifest.with_suffix(".tmp")
            temporary.write_text(json.dumps(plan, indent=2))
            if reuse:
                import_states(reuse, output, plan)
                (output / "imported-from.txt").write_text(str(reuse.resolve())+"\n")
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
    state_packets = plan.get("bore_state", False)
    for var in ("IITM_HEX_CAVITY_MU", "IITM_HEX_BORE", "IITM_HOLLOW_STAGED", "IITM_CHART_FROM"):
        env.pop(var, None)
    if plan.get("bore"):
        env["IITM_HEX_BORE"] = str(plan["bore"])
    if plan.get("cavity_mu"):
        env["IITM_HEX_CAVITY_MU"] = str(plan["cavity_mu"])
    if state_packets:
        env.update(IITM_HOLLOW_STAGED="1", IITM_CHECKPOINT_EVERY=str(nr), IITM_CHART_SAVE_EVERY="0")
    env["IITM_CUDA_TF32_PRODUCTS"] = "1" if plan.get("tf32_products") else "0"
    binary = BIN / f"iitm_hex_{device}"

    def advance(command, stop, log, packet_env=env):
        begin = time.monotonic()
        subprocess.run([*command, str(stop), rule], env=packet_env, stdout=log,
                       stderr=subprocess.STDOUT, check=True)
        return time.monotonic() - begin

    def release_states(name, sector, parity):
        # A saved block is the durable restart point for a completed sector.
        # Require a full-size, finite lossless result before releasing any
        # of its chart states. Never visit paths outside these stage folders.
        final = output / name
        if saved_layer(final, plan, stages[-1][0], sector, parity, nr) != nr:
            raise ValueError(f"Incomplete final block {final}")
        paths = []
        for folder, (order, stop) in zip(stage_dirs, stages):
            path = (folder / name).with_suffix(".state")
            if path.exists():
                if path.is_symlink() or folder.is_symlink():
                    raise ValueError(f"Refusing a linked state path {path}")
                saved_layer(path, plan, order, sector, parity, stop)
                paths.append(path)
        if not paths:
            return
        with final.open("rb") as f:
            n = int(f.readline().split()[-1])
            f.readline()
            total = error = 0.
            for lo in range(0, n, 32):
                cols = min(n - lo, 32)
                t = np.fromfile(f, np.complex128, count=n*cols).reshape(cols,n)
                norm = np.sum(t.real*t.real + t.imag*t.imag, axis=1)
                total += norm.sum()
                error += np.abs(norm + t.diagonal(offset=lo).real).sum()
            if not np.isfinite(total+error) or total <= 0 or error > 1e-4*total:
                raise ValueError(f"Energy balance check failed for {final}, keeping restart states")
            os.fsync(f.fileno())
        fd = os.open(output, os.O_RDONLY | os.O_DIRECTORY)
        try:
            os.fsync(fd)
        finally:
            os.close(fd)
        print(f"Checked {name} before releasing chart states, relative balance {error/total:.3g}",flush=True)
        for path in paths:
            path.unlink()

    def solve_sector(pair):
        elapsed = 0.
        sector, parity = pair
        name = f"s{sector}p{parity}.bin"
        compact = plan.get("compact_checkpoints")
        if compact and (output / name).exists():
            release_states(name, sector, parity)
            return elapsed
        for i, (order, stop) in enumerate(stages):
            folder = stage_dirs[i]
            path = folder / name
            previous = stages[i-1][1] if i else 0
            packet_env = env
            if state_packets:
                packet_env = env.copy()
                configure_hollow_cuda(packet_env, order)
                if i:
                    packet_env["IITM_CHART_FROM"] = str(stage_dirs[i-1])
                if stop < nr or not path.exists():
                    path = path.with_suffix(".state")
            elif i and not path.exists():
                promote(stage_dirs[i-1] / name, path, order, previous, sector)
            saved = saved_layer(path, plan, order, sector, parity, stop)
            if saved == stop:
                continue
            if state_packets and not saved:
                saved = previous
            if saved < previous:
                raise ValueError(f"Stale stage checkpoint {path}")
            command = [binary, str(ka), str(index), str(aspect), str(order),
                       str(nr), str(nt), str(sector), str(parity), device, folder]
            with (folder / f"s{sector}p{parity}.log").open("a") as log:
                if device == "cpu":
                    elapsed += advance(command, stop, log)
                    continue
                while saved < stop:
                    end = min(saved + plan.get("packet_layers", 64), stop)
                    with gpu_packet():
                        elapsed += advance(command, end, log, packet_env)
                    written = folder / name
                    if state_packets and end < nr:
                        written = written.with_suffix(".state")
                    if saved_layer(written, plan, order, sector, parity, stop) != end:
                        raise ValueError(f"Missing completed packet at layer {end} in {folder}")
                    saved = end
        if compact:
            release_states(name, sector, parity)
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
        average(output,wavelength,BIN / "compact_so3",threads,theta)
    else:
        from average_order import average_order
        contracted = output / f"average-L{contraction_order}"
        average_order(output, contracted, contraction_order, wavelength, threads, theta,
                      resume_output=resume, coarse=coarse, record_optics=bool(plan.get("bore") or plan.get("cavity_mu")))

    stats = dict(ka=ka,index=index,aspect=aspect,nr=nr,nt=nt,stages=stages,threads=threads,workers=workers,
                 contraction_order=contraction_order or stages[-1][0],matrix_s=matrix_s,total_s=time.monotonic()-t)
    if plan.get("bore"):
        stats["bore"] = plan["bore"]
    if plan.get("cavity_mu"):
        stats["cavity_mu"] = plan["cavity_mu"]
    if coarse_stats:
        stats.update(coarse_matrix_s=coarse_stats["matrix_s"], richardson=True)
    if device == "cuda":
        worker_s = sum(worker_times) + (coarse_stats["worker_s"] if coarse_stats else 0.)
        stats.update(device=device, cuda_process_s=worker_s, average_s=stats["total_s"]-matrix_s)
    stats["timing_scope"] = "resume_invocation" if resume else "complete_run"
    if (output / "imported-from.txt").exists():
        stats["timing_scope"] = "continuation"
    stats["resources"] = stage_resources(plan)
    timing_file = "resume-timing.json" if resume else "timing.json"
    (output / timing_file).write_text(json.dumps(stats, indent=2))
    return stats


def main(argv=None):
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--ka",type=float,required=True)
    p.add_argument("--index",type=float,default=1.3116)
    from mesh_run import column_shape_flags, prepare
    column_shape_flags(p, 1.6495721976846451)
    p.add_argument("--wavelength",type=float,default=.532)
    p.add_argument("--compact-checkpoints", action="store_true",
                   help="release CUDA stage states only after validating their completed T block")
    p.add_argument("--packet-layers",type=int,help="Hollow CUDA layers between restart points (default 128)")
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
    p.add_argument("--plan",action="store_true",help="Report resources and stages without creating any files")
    p.add_argument("--reuse-stages",type=Path,help="Copy compatible hollow CUDA states from a previous run")
    p.add_argument("--output",type=Path)
    batch_flag(p)
    a=p.parse_args(argv)
    apply_batch_flag(p, a)
    if a.output is None and not a.plan:
        p.error("--output is required unless --plan is selected")
    meta = None
    if a.shape:
        if a.cavity_mu is not None:
            p.error("Supply either --shape or --cavity-mu")
        _, _, meta = prepare(a, p)
        if meta["backend"] != "analytic_hex":
            p.error("staged-column requires a regular hexagonal prism, solid or with an aligned "
                    "hexagonal through-hole or two pyramidal end cavities. For other shapes use ./iitm --shape FILE.obj -k KA")
        a.bore = meta.get("bore")
        a.cavity_mu = meta.get("cavity_mu")
    try:
        pairs = [tuple(map(int, stage.split(":"))) for stage in a.stages.split(",")]
        if any(len(pair) != 2 for pair in pairs):
            raise ValueError
    except ValueError:
        p.error("--stages expects comma-separated order:layer pairs")
    result = run(a.ka,a.index,a.aspect,a.nr,a.nt,pairs,(a.output or Path(".")).resolve(),
                 a.threads,a.wavelength,a.average_order,a.workers,a.resume,a.radial_grid,a.angles,
                 a.device,a.tf32_products,a.nested_radial,a.richardson,a.bore,a.packet_layers,a.plan,a.reuse_stages,
                 obj_geometry=meta,cavity_mu=a.cavity_mu,compact_checkpoints=a.compact_checkpoints)
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
