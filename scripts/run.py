"""Run independent hexagonal IITM blocks and analytically average their Mueller matrix."""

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
from average import average

bin_dir = Path(__file__).resolve().parents[1] / "build"


def acquire_gpu():
    runtime = Path(os.environ.get("XDG_RUNTIME_DIR", tempfile.gettempdir()))
    lock = (runtime / f"iitm-{os.getuid()}-gpu.lock").open("a+")
    try:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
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
    if (
        header[0] != b"IITMHEX2"
        or list(map(float, header[1:4])) != [args.ka, args.index, args.aspect]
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


def execute(folder, case, key, stop, backend, threads, args, fitted=True, cuda_tile=None):
    folder.mkdir(exist_ok=True, parents=True)
    exe = bin_dir / ("iitm_hex_cpu" if backend == "cpu" else "iitm_hex_cuda")
    cmd = [
        str(exe),
        *map(
            str, [args.ka, args.index, args.aspect, *case, *key, backend, folder, stop]
        ),
    ]
    if fitted:
        cmd.append("fitted")
    environment = dict(
        os.environ,
        OPENBLAS_NUM_THREADS=str(threads),
        OMP_NUM_THREADS=str(threads),
        OMP_WAIT_POLICY="PASSIVE",
    )
    environment["IITM_CHECKPOINT_EVERY"] = str(getattr(args, "checkpoint_every", 8))
    if getattr(args, "fast_layers", False):
        environment["IITM_FAST_LAYERS"] = "1"
        if backend == "cpu" and (folder / f"s{key[0]}p{key[1]}.cuda.log").exists():
            environment["IITM_COMPLEX_STANDING"] = "1"
    else:
        environment.pop("IITM_FAST_LAYERS", None)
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
    if tiled:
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
    if args.matrix_only and min(done.values()) < nr:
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

    def work(key, backend, stop, slot, threads):
        try:
            tiled = L > 256
            if backend == "cuda" and tiled not in qualified:
                gpu_gate(root, args, tiled=tiled)
                qualified.append(tiled)
            execute(
                folder,
                case,
                key,
                stop,
                backend,
                threads,
                args,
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
                # Prefer a large unsplit sector on CUDA when progress is tied.
                key = max(
                    available,
                    key=lambda k: (done[k], backend == "cuda" and k[0] in (1, 2)),
                )
                # A fast GPU consumes a packet in seconds; throttle failed GPU
                # probes only. Keep the CPU tail short when it can strand the GPU.
                if backend == "cuda" and args.fast_layers:
                    last_probe = 0
                packet = args.chunk
                if args.fast_layers and backend == "cpu" and args.device == "hybrid":
                    packet = min(packet, 8)
                stop = min(nr, done[key] + packet)
                active[pool.submit(work, key, backend, stop, slot, threads)] = (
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
                                           wavelength_um=args.wavelength, complete_blocks=len(keys)))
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
            wavelength_um=args.wavelength,
            average_s=time.monotonic() - start,
            fast_layers=args.fast_layers,
            average_threads=threads,
            random_orientation="analytic SO(3)",
            **diagnostics,
        ),
    )
    return np.loadtxt(folder / "mueller.csv", delimiter=",", skiprows=1)


def difference(test, reference):
    if not np.array_equal(test[:, 0], reference[:, 0]):
        raise ValueError("Angle grids differ")
    err = abs(test[:, 1:] - reference[:, 1:]) / reference[:, 1, None]
    pk = np.argmax(err, axis=0)

    def ldr(a):
        return (a[-1, 1] - a[-1, 3]) / (a[-1, 1] + a[-1, 3])

    return dict(
        max_diff_over_reference_M11=err[pk, np.arange(6)].tolist(),
        angles_deg=reference[pk, 0].tolist(),
        relative_LDR_180=float(abs(ldr(test) / ldr(reference) - 1)),
    )


def converged(comparison):
    return (
        max(*comparison["max_diff_over_reference_M11"], comparison["relative_LDR_180"])
        <= 0.01
    )


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("out", type=Path)
    p.add_argument("--ka", type=float, default=80)
    p.add_argument("--index", type=float, default=1.3116)
    p.add_argument("--aspect", type=float, default=1.6495721976846451)
    p.add_argument("--wavelength", type=float, default=0.532)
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
    p.add_argument("--device", choices=("hybrid", "cpu", "cuda"), default="hybrid")
    p.add_argument("--threads", type=int, default=7)
    p.add_argument(
        "--cpu-workers",
        type=int,
        default=1,
        help="independent blocks solved simultaneously on CPU",
    )
    p.add_argument(
        "--total-threads",
        type=int,
        help="share a total CPU thread budget between active workers; use it for analytic averaging",
    )
    p.add_argument(
        "--fast-layers",
        action="store_true",
        help="use lossless real transfer on CPU, scaled mixed precision on CUDA; overlap analytical averaging of consecutive grids",
    )
    p.add_argument("--gpu-host-threads", type=int, default=2)
    p.add_argument("--chunk", type=int, default=16)
    p.add_argument("--matrix-only", action="store_true", help="save the T matrix and skip orientation averaging")
    p.add_argument("--checkpoint-every", type=int, default=8, help="checkpoint interval in layers within each packet")
    args = p.parse_args()
    if args.matrix_only and args.refine_if_needed:
        p.error("conditional convergence requires averaged results")
    if args.checkpoint_every < 1:
        p.error("checkpoint interval must be positive")
    for L, nr, nt in (args.case or []) + ([args.refine_if_needed] if args.refine_if_needed else []):
        if not (1 <= L <= 368 and nr > 0 and nt >= 2 and nt % 2 == 0):
            p.error("invalid L, radial or polar grid")
        if L > 256 and not (args.matrix_only and args.fast_layers):
            p.error("orders above 256 require --fast-layers --matrix-only")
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
            args.cpu_workers,
            args.gpu_host_threads,
            args.chunk,
            args.wavelength,
        )
        <= 0
    ):
        p.error("threads, chunk, and wavelength must be positive")
    with (root / "run.lock").open("a+") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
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
    main()
