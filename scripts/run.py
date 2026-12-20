"""Compute the IITM T matrix and its orientation average for a built-in prism or a closed OBJ particle."""

from material import passive_index, is_absorbing, layer_flags, check_layer_rule
import argparse
import copy
import concurrent.futures
import tempfile
import shutil
import fcntl
import json
import os
from pathlib import Path
import subprocess
import time
import numpy as np
from average import average, supports_native_blocks, supports_d6h_pairs, check_native_order, native_order_limit
from refinement import (GIB, batch_flag, apply_batch_flag, so3_batch, accuracy_flags, accuracy_options, adaptive_grids, passes, available_ram,
                        worker_ram, so3_ram, mode_counts, cpu_workers)
import math

bin_dir = Path(os.environ.get('IITM_BIN_DIR',Path(__file__).resolve().parents[1] / "build"))


def acquire_gpu(*, blocking=False):
    runtime = Path(os.environ.get("XDG_RUNTIME_DIR", tempfile.gettempdir()))
    lock = (runtime / f"iitm-{os.getuid()}-gpu.lock").open("a+")
    try:
        fcntl.flock(lock, fcntl.LOCK_EX if blocking else fcntl.LOCK_EX | fcntl.LOCK_NB)
    except BlockingIOError:
        lock.close()
        return None
    return lock


def gpu_processes():
    return subprocess.check_output(
        ["nvidia-smi", "--query-compute-apps=pid", "--format=csv,noheader,nounits"],
        text=True, timeout=10,
    ).strip()


def write(path, value):
    tmp = path.with_suffix(".tmp")
    tmp.write_text(json.dumps(value, indent=2, allow_nan=False) + "\n")
    tmp.replace(path)


def hollow_parameters(args):
    """Return only explicit geometry fields. Keep solid matrix headers unchanged."""
    return {k: getattr(args,k) for k in ("bore", "cavity_mu") if getattr(args,k,None)}


def checkpoint(folder, key, case, args):
    path = folder / f"s{key[0]}p{key[1]}.bin"
    if not path.exists():
        return 0
    with path.open("rb") as f:
        header = f.readline().split()
        done = int(f.readline())
        offset = f.tell()
        size = os.fstat(f.fileno()).st_size
    L, nr, nt = case
    s, p = key
    expected = b"IITMFAC2" if getattr(args, "layer_rule", "radial") == "face-normal" else b"IITMHEX2"
    if getattr(args, "bore", None):
        expected = f"IITMBOR2_{args.bore:.17g}".encode()
    if getattr(args, "cavity_mu", None):
        expected = f"IITMCAV2_{args.cavity_mu:.17g}".encode()
    if (
        len(header) != 10 or header[0] != expected
        or [float(header[1]), passive_index(header[2].decode()), float(header[3])] != [args.ka, args.index, args.aspect]
        or list(map(int, header[4:9])) != [L, nr, nt, s, p]
        or not 0 <= done <= nr
        or size != offset + 16 * int(header[-1]) ** 2
    ):
        raise ValueError(f"Incompatible checkpoint {path}")
    return done


def idle_block(folder, key):
    # A standalone worker can be finishing a packet on the same grid.
    with (folder / f"s{key[0]}p{key[1]}.lock").open("a+") as lock:
        try:
            fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError:
            return False
    return True


def cache_local_workers(threads):
    """Choose one allowed hardware thread per core in two distinct L3 domains."""
    if not threads or not hasattr(os, "sched_getaffinity") or not shutil.which("taskset"):
        return {}
    domains = {}
    seen_cores = set()
    try:
        for cpu in sorted(os.sched_getaffinity(0)):
            base = Path(f"/sys/devices/system/cpu/cpu{cpu}")
            siblings = (base / "topology/thread_siblings_list").read_text().strip()
            if siblings in seen_cores:
                continue
            cache = base / "cache/index3"
            if (cache / "level").read_text().strip() != "3":
                return {}
            shared = (cache / "shared_cpu_list").read_text().strip()
            domains.setdefault(shared, []).append(cpu)
            seen_cores.add(siblings)
    except OSError:
        return {}
    groups = [cores[:threads] for cores in domains.values() if len(cores) >= threads]
    if len(groups) < 2:
        return {}
    return {"cpu1": groups[0], "cpu2": groups[1]}


def configure_hollow_cuda(environment, order):
    """Use one real transfer basis throughout a lossless CUDA sector."""
    for k, v in (("CUDA_CHART", "1"), ("CHART_REQUIRED", "1"), ("CHART_GROWTH", "1"),
                 ("CUDA_TF32_PRODUCTS", "0"), ("RADIAL_METHOD", "spectral"), ("RADIAL_SERIES", ".001"),
                 ("CHART_CONCENTRATION", "1e-6"), ("CHART_ID", "1e-7"), ("RADIAL_NOPIVOT", "1")):
        environment.setdefault("IITM_" + k, v)
    if order > 256:
        environment.setdefault("IITM_CHART_TILE", "1536")


def execute(folder, case, key, stop, backend, threads, args, fitted=True, cuda_tile=None, cpu_set=None, standing_packet=False):
    folder.mkdir(exist_ok=True, parents=True)
    exe = bin_dir / ("iitm_hex_cpu" if backend == "cpu" else "iitm_hex_cuda")
    cmd = [
        str(exe),
        *map(
            str, [args.ka, args.index, args.aspect, *case, *key, backend, folder, stop]
        ),
    ]
    if cpu_set:
        cmd = ["taskset", "--cpu-list", ",".join(map(str, cpu_set)), *cmd]
    if fitted:
        cmd.append("fitted")
    environment = dict(
        os.environ,
        OPENBLAS_NUM_THREADS=str(threads),
        OMP_NUM_THREADS=str(threads),
        OMP_WAIT_POLICY="PASSIVE",
    )
    environment["IITM_LAYER_RULE"] = getattr(args, "layer_rule", "radial")
    environment["IITM_CHECKPOINT_EVERY"] = str(getattr(args, "checkpoint_every", 8))
    environment.pop("IITM_HEX_BORE", None)
    environment.pop("IITM_HOLLOW_STAGED", None)
    environment.pop("IITM_HEX_CAVITY_MU", None)
    if hollow_parameters(args):
        if getattr(args, "cavity_mu", None):
            environment["IITM_HEX_CAVITY_MU"] = str(args.cavity_mu)
        else:
            environment["IITM_HEX_BORE"] = str(args.bore)
        if args.fast_layers and args.device == backend == "cuda" and args.index > 1:
            # One device owns all sectors. A hybrid job must be able to
            # exchange portable checkpoints with the CPU between packets.
            configure_hollow_cuda(environment, case[0])
            if args.bore_snapshots:
                environment.setdefault("IITM_CHART_SAVE_EVERY", "128")
    if getattr(args, "fast_layers", False):
        environment["IITM_FAST_LAYERS"] = "1"
        if backend == "cpu" and (folder / f"s{key[0]}p{key[1]}.cuda.log").exists():
            environment["IITM_COMPLEX_STANDING"] = "1"
    else:
        environment.pop("IITM_FAST_LAYERS", None)
    if standing_packet:
        environment["IITM_STANDING_PACKET"] = "1"
        environment.setdefault("IITM_CHECK_REAL_CHART", "1")
    if cuda_tile is not None and backend == "cuda":
        environment["IITM_CUDA_TILE"] = str(cuda_tile)
    with (folder / f"s{key[0]}p{key[1]}.{backend}.log").open("a") as log:
        subprocess.run(
            cmd,
            stdout=log,
            stderr=subprocess.STDOUT,
            check=True,
            env=environment,
        )


def gpu_gate(root, args, tiled=False):
    # Build two independent full small blocks on this GPU before using target data.
    case = (16, 32, 96)
    if tiled or hollow_parameters(args):
        args = copy.copy(args)
        args.ka = 6.0
    key = (1, 1)
    parts = []
    with tempfile.TemporaryDirectory(dir=root, prefix="gpu-control-") as name:
        for backend in ("cpu", "cuda"):
            dest = Path(name) / backend
            execute(dest, case, key, case[1], backend, 2, args, cuda_tile=7 if tiled else None)
            path = dest / "s1p1.bin"
            with path.open("rb") as f:
                f.readline()
                f.readline()
                parts.append(np.fromfile(f, complex))
    error = float(np.linalg.norm(parts[1] - parts[0]) / np.linalg.norm(parts[0]))
    write(root / "gpu_check.json", {"relative_matrix_error": error})
    if not error <= (1e-4 if getattr(args, "fast_layers", False) else 1e-8):
        raise ArithmeticError(f"CUDA block differs from CPU by {error}")


def run_case(case, args, root, qualified, average_pool=None, previous_average=None):
    L, nr, nt = case
    folder = root / f"L{L}-r{nr}-t{nt}"
    folder.mkdir(exist_ok=True)
    keys = [(s, p) for s in range(4) for p in (0, 1)]
    done = {k: checkpoint(folder, k, case, args) for k in keys}
    if min(done.values()) < nr:
        counts = [sum((l - s) // 6 - (-l - 1 - s) // 6 for l in range(1, L + 1)) for s in range(4)]
        sizes = {k: 16 * counts[k[0]]**2 + 256 for k in keys}
        new_files = sum(sizes[k] for k in keys if not done[k])
        slots = (args.cpu_workers if args.device != "cuda" else 0) + (args.device != "cpu")
        scratch = sum(sorted((sizes[k] for k in keys if done[k] < nr), reverse=True)[:slots])
        if new_files + scratch > shutil.disk_usage(folder).free:
            raise OSError("insufficient free disk space for the T matrix and atomic checkpoints")
    # Reuse an averaged grid after a restart only when all input blocks are
    # complete and older than the committed outputs with matching physical units.
    summary = folder / "summary.json"
    csv = folder / "mueller.csv"
    full = folder / "mueller.npz"
    if not args.matrix_only and min(done.values()) == nr and all(f.is_file() for f in (summary, csv, full)):
        newest_input = max(
            (folder / f"s{s}p{p}.bin").stat().st_mtime_ns for s, p in keys
        )
        meta = json.loads(summary.read_text())
        if (
            min(f.stat().st_mtime_ns for f in (summary, csv, full)) >= newest_input
            and meta.get("wavelength_um") == args.wavelength
            and meta.get("layer_rule", "radial") == getattr(args, "layer_rule", "radial")
            and meta.get("case") == list(case)
        ):
            data = np.loadtxt(csv, delimiter=",", skiprows=1)
            if data.shape == (1801, 7) and np.isfinite(data).all():
                return data
    active = {}
    workers = (
        []
        if args.device == "cuda"
        else [(f"cpu{i + 1}", "cpu") for i in range(args.cpu_workers)]
    )
    if args.device != "cpu":
        workers.append(("cuda", "cuda"))
    if args.total_threads:
        workers.sort(key=lambda worker: worker[1] != "cuda")
    cpu_sets = {}
    if (args.fast_layers and L >= 100 and args.cpu_workers == 2 and
            args.total_threads and args.total_threads % 2 == 0):
        cpu_sets = cache_local_workers(args.total_threads // 2)
    assigned_cpus = {}
    thread_counts = {}
    failed_gpu = False

    def progress():
        saved = dict(done)
        for key, name in active.values():
            saved[key] = checkpoint(folder, key, case, args)
        write(
            root / "status.json",
            dict(
                stage="layers",
                case=case,
                done_layers=sum(saved.values()),
                total_layers=8 * nr,
                assigned={v[1]: list(v[0]) for v in active.values()},
                worker_threads=dict(thread_counts),
                worker_cpus=dict(assigned_cpus),
                concurrent_average_threads=avg_threads(args)
                if previous_average is not None and not previous_average.done()
                else 0,
                gpu_qualified=bool(qualified),
                local_time=time.strftime("%F %T %z"),
            ),
        )

    if args.device != "cpu" and (
        not (bin_dir / "iitm_hex_cuda").exists() or not shutil.which("nvidia-smi")
    ):
        if args.device == "cuda":
            raise RuntimeError("No CUDA worker or nvidia-smi found")
        failed_gpu = True
    last_probe = 0

    def work(key, backend, stop, slot, threads, cpu_set, standing_packet, mirror_packet):
        try:
            tiled = L > 256
            if backend == "cuda" and tiled not in qualified:
                gpu_gate(root, args, tiled=tiled)
                qualified.append(tiled)
            job = args
            if mirror_packet:
                job = copy.copy(args)
                job.checkpoint_every = args.mirror_packet_layers
            execute(
                folder,
                case,
                key,
                stop,
                backend,
                threads,
                job,
                cpu_set=cpu_set,
                standing_packet=standing_packet,
            )
        finally:
            if slot:
                slot.close()

    with concurrent.futures.ThreadPoolExecutor(max_workers=len(workers)) as pool:
        while min(done.values()) < nr or active:
            for f in list(active):
                if not f.done():
                    continue
                key, name = active.pop(f)
                del thread_counts[name]
                assigned_cpus.pop(name, None)
                try:
                    f.result()
                except Exception as e:
                    if name != "cuda" or args.device == "cuda":
                        raise
                    failed_gpu = True
                    write(
                        root / "gpu_failure.json",
                        dict(case=case, block=key, error=repr(e)),
                    )
                done[key] = checkpoint(folder, key, case, args)
            for name, backend in workers:
                if any(v[1] == name for v in active.values()):
                    continue
                available = []
                for key in keys:
                    if done[key] == nr or any(v[0] == key for v in active.values()):
                        continue
                    if idle_block(folder, key):
                        done[key] = checkpoint(folder, key, case, args)
                        if done[key] < nr:
                            available.append(key)
                if not available:
                    continue
                threads = args.gpu_host_threads if backend == "cuda" else args.threads
                if args.total_threads:
                    budget = args.total_threads
                    if previous_average is not None and not previous_average.done():
                        budget -= avg_threads(args)
                    free = budget - sum(thread_counts.values())
                    if free <= 0:
                        continue
                    if backend == "cuda":
                        # A single unassigned block can coexist with a long CPU
                        # solve. Release idle host threads to that solve on its
                        # next packet while CUDA continues with its usual budget.
                        cpu_work = len(available) > 1 or (
                            args.fast_layers and any(n.startswith("cpu") for n in thread_counts)
                        )
                        threads = min(free, args.gpu_host_threads) if cpu_work and args.device == "hybrid" else free
                    else:
                        idle_cpu = sum(
                            b == "cpu" and n not in thread_counts for n, b in workers
                        )
                        slots = min(idle_cpu, len(available), free)
                        threads = (free + slots - 1) // slots
                        if args.fast_layers:
                            # Rebalance when an overlapping average releases threads.
                            # Without a cap, the first short packet can retain the
                            # whole budget while other workers keep one thread.
                            running_cpu = sum(n.startswith("cpu") for n in thread_counts)
                            cpu_slots = min(args.cpu_workers, running_cpu + len(available))
                            gpu_threads = thread_counts.get("cuda", 0)
                            fair_share = (budget - gpu_threads + cpu_slots - 1) // cpu_slots
                            threads = min(threads, max(1, fair_share))
                slot = None
                if backend == "cuda":
                    if failed_gpu or time.monotonic() - last_probe < 15:
                        continue
                    last_probe = time.monotonic()
                    slot = acquire_gpu()
                    if slot is None:
                        continue
                    try:
                        if gpu_processes():
                            slot.close()
                            continue
                    except (OSError, ValueError, subprocess.SubprocessError) as error:
                        slot.close()
                        if args.device == "cuda":
                            raise
                        failed_gpu = True
                        write(
                            root / "gpu_failure.json",
                            dict(case=case, error=repr(error)),
                        )
                        continue
                # Keep the cheaper mirror sectors on CPU while CUDA handles an unsplit sector.
                mirror_layers = getattr(args, "mirror_packet_layers", 0)
                unsplit_on_gpu = mirror_layers and any(name == "cuda" and k[0] in (1, 2)
                                                        for k, name in active.values())
                key = max(available, key=lambda k: (
                    bool(backend == "cpu" and unsplit_on_gpu and k[0] in (0, 3)),
                    done[k], backend == "cuda" and k[0] in (1, 2)))
                # A fast GPU consumes a packet in seconds; throttle failed GPU
                # probes only. Keep the CPU tail short when it can strand the GPU.
                if backend == "cuda" and args.fast_layers:
                    last_probe = 0
                cpu_set = cpu_sets.get(name)
                if cpu_set and (len(cpu_set) != threads or "cuda" in thread_counts):
                    cpu_set = None
                if cpu_set:
                    assigned_cpus[name] = cpu_set
                packet = args.chunk
                native_layers = getattr(args, "standing_packet_layers", 0)
                standing_packet = bool(cpu_set and key[0] in (1, 2) and native_layers)
                mirror_packet = backend == "cpu" and unsplit_on_gpu and key[0] in (0, 3)
                if args.fast_layers and backend == "cpu" and args.device == "hybrid":
                    cpu_packet = native_layers if standing_packet else 8
                    packet = min(packet, mirror_layers if mirror_packet else cpu_packet)
                stop = min(nr, done[key] + packet)
                active[pool.submit(work, key, backend, stop, slot, threads, cpu_set, standing_packet, mirror_packet)] = (
                    key,
                    name,
                )
                thread_counts[name] = threads
            progress()
            if active:
                concurrent.futures.wait(
                    active, timeout=10, return_when=concurrent.futures.FIRST_COMPLETED
                )
            elif min(done.values()) < nr:
                time.sleep(3)
    if args.matrix_only:
        write(folder / "matrix.json", dict(case=case, ka=args.ka, index=args.index, aspect=args.aspect,
                                           wavelength_um=args.wavelength, complete_blocks=len(keys),
                                           **hollow_parameters(args)))
        return None
    if average_pool is not None:
        return average_pool.submit(
            finish_average, folder, case, args, avg_threads(args)
        )
    if previous_average is not None:
        previous_average.result()
    threads = args.total_threads or args.threads
    write(
        root / "status.json", dict(stage="analytic_average", case=case, threads=threads)
    )
    return finish_average(folder, case, args, threads)


def avg_threads(args):
    # During overlap, keep a quarter of the CPU budget for GPU/CPU shell jobs.
    return max(
        1, args.total_threads - max(args.gpu_host_threads, args.total_threads // 4)
    )


def finish_average(folder, case, args, threads):
    start = time.monotonic()
    diagnostics = {}
    csca = average(
        folder,
        args.wavelength,
        bin_dir / "compact_so3",
        threads,
        np.linspace(0, 180, 1801),
        diagnostics=diagnostics,
    )
    write(
        folder / "summary.json",
        dict(
            case=case,
            csca_um2=csca,
            index=args.index,
            wavelength_um=args.wavelength,
            average_s=time.monotonic() - start,
            fast_layers=args.fast_layers,
            layer_rule=getattr(args, "layer_rule", "radial"),
            average_threads=threads,
            random_orientation="analytic SO(3)",
            **hollow_parameters(args),
            **diagnostics,
        ),
    )
    return np.loadtxt(folder / "mueller.csv", delimiter=",", skiprows=1)


def difference(test, reference):
    if not np.array_equal(test[:, 0], reference[:, 0]):
        raise ValueError("Angle grids differ")
    if not (np.isfinite(test).all() and np.isfinite(reference).all() and np.all(reference[:, 1] > 0)):
        raise ValueError("convergence comparison requires finite data and positive reference M11")
    err = abs(test[:, 1:] - reference[:, 1:]) / reference[:, 1, None]
    pk = np.argmax(err, axis=0)

    def ldr(a):
        denom = a[-1, 1] + a[-1, 3]
        return (a[-1, 1] - a[-1, 3]) / denom if denom else None

    left, right = ldr(test), ldr(reference)
    relative = None
    if left is not None and right is not None:
        if right:
            relative = float(abs(left / right - 1))
        elif left == 0:
            relative = 0.

    return dict(
        max_diff_over_reference_M11=err[pk, np.arange(6)].tolist(),
        angles_deg=reference[pk, 0].tolist(),
        relative_LDR_180=relative if relative is not None and math.isfinite(relative) else None,
    )


def converged(comparison):
    return passes(comparison, {"percent": 1., "ldr_percent": 1.})


def bore_order_limit(args):
    binary = bin_dir / "compact_so3"
    if not args.fp64 and not is_absorbing(args.index) and binary.is_file() and supports_d6h_pairs(binary):
        return min(440 if args.device in ("auto","cuda") and args.index > 1 else 368, native_order_limit(binary, d6h=True))
    return 256


def candidate_grids(args, options):
    if hollow_parameters(args):
        # The air fraction changes the outer radius at fixed equivalent volume.
        from mesh_run import grids
        return grids(args, options, {"outer_radius": args.bore_outer}, order_limit=bore_order_limit(args))
    return adaptive_grids(args.ka, options)


def bore_plan(args, options, grids):
    from mesh_run import initial_order
    binary = bin_dir / "compact_so3"
    native = binary.is_file() and supports_native_blocks(binary)
    paired = native and supports_d6h_pairs(binary)
    required = options["successive"] + 1
    memory = []
    for order, _, _ in grids:
        # Four residues, each with two mirror parities and complex FP64 storage.
        t_bytes = 32 * sum(n*n for n in mode_counts(order)[:4])
        ram = so3_ram(order, native, single_incident=paired, vertical_pairs=paired)
        memory.append(dict(L=order, so3_batch=so3_batch(order) or "all", saved_T_GiB=round(t_bytes / GIB, 4), average_RAM_GiB=round(ram / GIB, 3)))
    return dict(initial_order=initial_order(args.ka, args.bore_outer), order_limit=bore_order_limit(args),
                min_grids_for_tolerance=required, enough_candidate_grids=len(grids) >= required,
                resources_per_grid=memory)


def automatic_case(args, root, options):
    native = supports_native_blocks(bin_dir / "compact_so3")
    paired = native and supports_d6h_pairs(bin_dir / "compact_so3")
    ram = available_ram()
    budget = min(args.average_gib * GIB, ram or math.inf)
    qualified, cases, comparisons = [], [], []
    previous, streak = None, 0
    reason = "angular_order_limit"
    for case in candidate_grids(args, options):
        l, _, nt = case
        if so3_ram(l, native, single_incident=paired, vertical_pairs=paired) > budget:
            reason = "average_memory_limit"
            break
        workers = args.cpu_workers or cpu_workers(args.device, args.ka, l, nt)
        if ram and (args.device != "cuda" or args.layer_rule == "face-normal"):
            per_worker = worker_ram(l, nt, args.layer_rule)
            if per_worker > ram:
                reason = "worker_memory_limit"
                break
            workers = min(workers, max(1, ram // per_worker))
            if args.layer_rule == "face-normal" and args.device == "hybrid":
                if ram < 2 * per_worker:
                    reason = "worker_memory_limit"
                    break
                workers = min(workers, ram // per_worker - 1)
        job = copy.copy(args)
        job.cpu_workers = int(workers)
        modes = max(mode_counts(l))
        job.standing_packet_layers = 32 if (75 <= args.ka <= 95 and workers == 2 and
            shutil.disk_usage(root).free > (32 + 64*workers)*modes**2 + 32*sum(c*c for c in mode_counts(l)[:4])) else 0
        print(f"Grid {len(cases)+1}: L={l}, Nr={case[1]}, Ntheta={nt}", flush=True)
        current = run_case(case, job, root, qualified)
        cases.append(case)
        if previous is not None:
            comparison = difference(previous, current)
            comparisons.append(comparison)
            streak = streak + 1 if passes(comparison, options) else 0
            if streak >= options["successive"]:
                reason = "tolerance_met"
                break
        previous = current
        if len(cases) == options["max_grids"]:
            reason = "grid_count_limit"
    passed = reason == "tolerance_met"
    output = "L{}-r{}-t{}".format(*cases[-1]) if cases else None
    status = dict(stage="converged" if passed else "convergence_open", reason=reason,
                  accuracy=options, passed_comparisons=streak, cases=cases, comparisons=comparisons,
                  output=output)
    write(root / "status.json", status)
    print(f"{status['stage']} ({reason}); results: {root / output if output else root}", flush=True)
    return 0 if passed else 2


def main(argv=None, auto_default=False, prepared_geometry=None):
    p = argparse.ArgumentParser(description=__doc__, epilog="Size sweep: ./iitm series --help")
    p.add_argument("out", nargs="?", type=Path, help="output directory (alternative to -o)")
    p.add_argument("-o", "--output", type=Path, help="output and restart directory")
    size = p.add_mutually_exclusive_group()
    size.add_argument("-k", "--ka", type=float, help="equivalent-volume size parameter")
    size.add_argument("-r", "--radius", type=float, help="equivalent-volume radius in micrometres")
    p.add_argument("-n", "--index", type=passive_index, default=1.3116, help="passive refractive index, e.g. 1.3116 or 1.3116+10i")
    from mesh_run import prepare, shape_flags, solve_mesh
    shape_flags(p, 1.6495721976846451)
    p.add_argument("-w", "--wavelength", type=float, default=0.532, help="vacuum wavelength in micrometres")
    p.add_argument("--auto", action="store_true", help="select and refine grids to measured convergence")
    p.add_argument("--plan", action="store_true", help="print adaptive candidate grids without running the solver")
    p.add_argument("--average-gib", type=float, default=46, help="memory budget for automatic analytic averaging")
    accuracy_flags(p)
    p.add_argument(
        "--case", action="append", nargs=3, type=int, metavar=("L", "NR", "NTHETA")
    )
    p.add_argument(
        "--refine-if-needed",
        nargs=3,
        type=int,
        metavar=("L", "NR", "NTHETA"),
        help="additional finer case, run only if the last grid comparison exceeds 1 percent",
    )
    p.add_argument("-d", "--device", choices=("auto", "hybrid", "cpu", "cuda"), default=None)
    p.add_argument("--threads", type=int)
    p.add_argument(
        "--cpu-workers",
        type=int,
        help="independent blocks solved simultaneously on CPU",
    )
    p.add_argument(
        "-j", "--total-threads",
        type=int,
        help="share a total CPU thread budget between active workers; use it for analytic averaging",
    )
    p.add_argument(
        "--fast-layers",
        action="store_true",
        help="use lossless real transfer on CPU, scaled mixed precision on CUDA; overlap analytical averaging of consecutive grids",
    )
    p.add_argument("--fp64", action="store_true", help="use the full double-precision layer solver")
    p.add_argument("--gpu-host-threads", type=int, default=2)
    p.add_argument("--chunk", type=int, help="maximum layers per worker packet")
    p.add_argument("--matrix-only", action="store_true", help="save the T matrix and skip orientation averaging")
    p.add_argument("--checkpoint-every", type=int, help="checkpoint interval in layers within each packet")
    layer_flags(p)
    batch_flag(p)
    args = p.parse_args(argv)
    apply_batch_flag(p, args)
    if args.output and args.out:
        p.error("specify the output only once")
    args.out = args.output or args.out
    if not args.out and not args.plan:
        p.error("supply -o DIR")
    wants_policy = any((args.auto, args.accuracy is not None, args.strict, args.min_grid,
                        args.max_grids is not None, args.ldr_percent is not None, args.plan,
                        args.convergence_quantity!='mueller-and-ldr'))
    if wants_policy and (args.case or args.refine_if_needed or args.matrix_only):
        p.error("automatic convergence requires analytic averaging and automatically selected grids")
    auto = wants_policy or (auto_default and not (args.case or args.refine_if_needed or args.matrix_only))
    geometry = prepared_geometry if prepared_geometry is not None else prepare(args, p)
    check_layer_rule(p, args, geometry)
    if geometry and geometry[2]["backend"] == "analytic_hex":
        args.aspect = geometry[2]["hex_aspect"]
        args.bore = geometry[2].get("bore")
        args.cavity_mu = geometry[2].get("cavity_mu")
        if hollow_parameters(args):
            args.bore_outer = geometry[2]["outer_radius"]
            if args.matrix_only and not args.case:
                p.error("specify --case L NR NTHETA for a hollow prism matrix without averaging")
    if geometry and args.shape and args.ka is None and args.radius is None:
        args.radius = geometry[2]["equivalent_radius_obj"]
    if (auto_default or hollow_parameters(args)) and args.ka is None and args.radius is None:
        p.error("supply -k KA or -r RADIUS")
    if not all(math.isfinite(x) and x > 0 for x in (args.wavelength, args.aspect, args.average_gib)):
        p.error("wavelength, aspect, refractive index and average memory budget must be positive and finite")
    if args.radius is not None:
        args.ka = 2*math.pi*args.radius/args.wavelength
    elif args.ka is None:
        args.ka = 80.
    if not (math.isfinite(args.ka) and args.ka > 0):
        p.error("size must be positive and finite")
    if hollow_parameters(args) and args.device in (None, "auto"):
        args.device = "cuda" if (bin_dir/"iitm_hex_cuda").exists() and shutil.which("nvidia-smi") else "cpu"
    if hollow_parameters(args) and not args.fp64 and not is_absorbing(args.index):
        args.fast_layers = True
    dedicated = bool(hollow_parameters(args)) and args.device == "cuda" and args.fast_layers and not is_absorbing(args.index) and args.index > 1
    args.bore_snapshots = bool(dedicated and args.checkpoint_every is None)
    if args.checkpoint_every is None:
        args.checkpoint_every = 2147483647 if args.bore_snapshots else 8
    if args.chunk is None:
        args.chunk = 2147483647 if dedicated else (32 if auto else 16)
    options = accuracy_options(p, args, geometry, order_limit=bore_order_limit(args) if hollow_parameters(args) else 256)
    if auto and args.index == 1:
        p.error("index 1 gives zero scattering; relative Mueller and LDR errors are undefined")
    if is_absorbing(args.index):
        if args.fast_layers:
            p.error("absorbing media require complex FP64 layers; omit --fast-layers")
        args.fp64 = True
    if geometry and geometry[2]["backend"] == "mesh":
        if args.cpu_workers not in (None,1):
            p.error("the OBJ worker processes one sector at a time; set -j for its CPU threads")
        if args.refine_if_needed and len(args.case or []) < 2:
            p.error("--refine-if-needed requires at least two explicit OBJ grids")
        if args.chunk < 1:
            p.error("--chunk must be positive")
        args.checkpoint_every=min(args.chunk,args.checkpoint_every)
        if args.matrix_only and not args.case:
            p.error("specify --case L NR NTHETA for an OBJ matrix without averaging")
        if args.fast_layers:
            p.error("general OBJ sectors use FP64 layers")
        if args.device in (None,"auto"):
            args.device = "cuda" if args.ka >= 3 and (bin_dir/"iitm_mesh_cuda").exists() and shutil.which("nvidia-smi") else "cpu"
        if any(n is not None and n < 1 for n in (args.checkpoint_every,args.threads,args.total_threads)):
            p.error("threads and checkpoint interval must be positive")
        return solve_mesh(args, options, geometry, args.out.resolve() if args.out else None, args.plan)
    if args.device in (None, "auto"):
        args.device = "cpu" if auto and args.ka < 3 else "hybrid"
    if args.fast_layers and args.fp64:
        p.error("choose either --fp64 or --fast-layers")
    if args.plan:
        grids = list(candidate_grids(args, options))
        plan = dict(ka=args.ka, index=args.index, device=args.device, accuracy=options,
                    layer_rule=args.layer_rule, layer_precision="complex FP64" if args.fp64 else "fast layers",
                    candidate_grids=grids)
        if geometry:
            plan["shape"] = geometry[2]
        if hollow_parameters(args):
            plan.update(bore_plan(args, options, grids))
        print(json.dumps(plan, indent=2))
        return 0
    if auto and args.threads is None and args.total_threads is None:
        args.total_threads = min(16, len(os.sched_getaffinity(0)))
    if args.threads is None:
        args.threads = 7
    if auto:
        args.fast_layers = not args.fp64
    else:
        args.cpu_workers = 1 if args.cpu_workers is None else args.cpu_workers
    if args.matrix_only and args.refine_if_needed:
        p.error("conditional convergence requires averaged results")
    if args.checkpoint_every < 1:
        p.error("checkpoint interval must be positive")
    for L, nr, nt in (args.case or []) + ([args.refine_if_needed] if args.refine_if_needed else []):
        max_order = 440 if dedicated else 368
        if not (1 <= L <= max_order and nr > 0 and nt >= 2 and nt % 2 == 0):
            p.error("invalid L, radial or polar grid")
        if L > 256:
            if not args.fast_layers:
                p.error("orders above 256 require --fast-layers")
            if not args.matrix_only:
                try:
                    check_native_order(L, bin_dir / "compact_so3")
                except (ValueError, MemoryError) as exc:
                    p.error(str(exc))
        if L > 256 and args.device != "cuda" and args.cpu_workers > 1:
            meminfo = Path("/proc/meminfo")
            if meminfo.is_file():
                available = int(next(line.split()[1] for line in meminfo.read_text().splitlines()
                                     if line.startswith("MemAvailable:"))) * 1024
                block = (L * (L + 2) + 5) // 6 + L
                if 68 * block**2 * args.cpu_workers > available:
                    p.error("insufficient available RAM for concurrent large CPU blocks; reduce --cpu-workers")
    if args.total_threads is not None and args.total_threads < 1:
        p.error("--total-threads must be positive")
    root = args.out.resolve()
    root.mkdir(exist_ok=True, parents=True)
    if (
        min(
            args.threads,
            args.cpu_workers if args.cpu_workers is not None else 1,
            args.gpu_host_threads,
            args.chunk,
            args.wavelength,
        )
        <= 0
    ):
        p.error("threads, chunk, and wavelength must be positive")
    with (root / "run.lock").open("a+") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        identity_path = root / "input.json"
        identity = dict(ka=args.ka, index=args.index, aspect=args.aspect, wavelength=args.wavelength,
                        fast_layers=args.fast_layers)
        if args.layer_rule != "radial":
            identity["layer_rule"] = args.layer_rule
        if geometry:
            identity["shape"] = geometry[2]
            if not identity_path.exists() and any(root.glob("L*-r*-t*/*.bin")):
                p.error("select an output directory with matching shape identity")
        if identity_path.exists() and json.loads(identity_path.read_text()) != identity:
            p.error("this output directory has different input or precision; select another directory")
        if args.fp64 and not identity_path.exists() and any(root.glob("L*-r*-t*/*.bin")):
            p.error("existing blocks have unrecorded precision; use a fresh directory for --fp64")
        if geometry or auto or args.fp64 or identity_path.exists():
            write(identity_path, identity)
        if auto:
            return automatic_case(args, root, options)
        cases = args.case or [[137, 384, 576], [141, 768, 768]]
        results = []
        previous = None
        qualified = []
        pipeline = (
            not args.matrix_only and args.fast_layers
            and args.device == "hybrid"
            and (args.total_threads or 0) > max(2, args.gpu_host_threads)
        )
        with concurrent.futures.ThreadPoolExecutor(max_workers=1) as average_pool:
            for index, case in enumerate(cases):
                pending = (
                    previous
                    if isinstance(previous, concurrent.futures.Future)
                    else None
                )
                background = (
                    average_pool if pipeline and index + 1 < len(cases) else None
                )
                current = run_case(case, args, root, qualified, background, pending)
                if previous is not None:
                    left = pending.result() if pending is not None else previous
                    if isinstance(current, concurrent.futures.Future):
                        current = current.result()
                    results.append(difference(left, current))
                previous = current
        if args.matrix_only:
            write(root / "status.json", dict(stage="matrix_complete", cases=cases))
            return
        extra = args.refine_if_needed or (
            [147, 960, 896] if args.case is None else None
        )
        if extra and results and not converged(results[-1]):
            if any(x < y for x, y in zip(extra, cases[-1])) or extra == cases[-1]:
                raise ValueError("Conditional case must refine the final grid")
            write(
                root / "initial_comparisons.json",
                dict(cases=cases, comparisons=results),
            )
            t = run_case(extra, args, root, qualified)
            results.append(difference(previous, t))
            cases.append(extra)
        passed = converged(results[-1]) if results else None
        write(
            root / "status.json",
            dict(
                stage="complete",
                cases=cases,
                comparisons=results,
                converged_to_one_percent=passed,
            ),
        )


if __name__ == "__main__":
    raise SystemExit(main())
