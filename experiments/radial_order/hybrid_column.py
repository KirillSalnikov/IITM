"""Build the eight native blocks of a lossless SciIce column and average over SO(3)."""
import argparse
from concurrent.futures import ThreadPoolExecutor, as_completed
from contextlib import ExitStack
import fcntl
import json
import os
import shutil
from pathlib import Path
import subprocess
from threading import Event
import time

import numpy as np

from staged_column import ROOT, promote, saved_layer, restricted_count
from average import native_order_limit, supports_c6v_pairs, supports_d6h_pairs
from average_order import average_order
from refinement import available_ram, so3_ram, restricted_ram
from run import acquire_gpu, gpu_processes, write


SECTORS = [(s, p) for s in (1, 2, 3, 0) for p in (1, 0)]


def card_available(output):
    """Treat a GPU still initializing after boot as busy, never as free."""
    try:
        busy = gpu_processes()
    except (subprocess.CalledProcessError, subprocess.TimeoutExpired) as exc:
        write(output / "cuda.json", dict(phase="waiting_for_driver", reason=str(exc)))
        return False
    if busy:
        write(output / "cuda.json", dict(phase="waiting_for_shared_GPU"))
        return False
    return True


def unsplit_options(plan, cuda_chart):
    cap = plan.get("unsplit_ortho", 0)
    guard = plan.get("radial_no_pivot", False)
    if type(cap) is not int or not 0 <= cap <= 16 or type(guard) is not bool:
        raise ValueError("unsplit_ortho must be an integer in [0,16] and radial_no_pivot must be boolean")
    if (cap or guard) and (not cuda_chart or plan.get("shape", "prism") != "prism"):
        raise ValueError("Unsplit-sector options require --cuda-chart and a hexagonal prism")
    return dict(IITM_UNSPLIT_ORTHO=str(cap), IITM_RADIAL_NOPIVOT="1" if guard else "0")


def solve(plan, output, cpu_only, cpu_threads, host_threads, average_threads, cuda_chart=False, packet=32,
          cpu_finish=(), packet_check=None, *, chart_save=128, chart_finish="fp32", layers_only=False):
    unsplit_env = unsplit_options(plan, cuda_chart and not cpu_only)
    stages = plan["stages"]
    nr, nt = plan["nr"], plan["nt"]
    shape = plan.get("shape", "prism")
    if shape not in ("prism", "droxtal", "bullet"):
        raise ValueError("Unknown hexagonal profile")
    frozen = plan.get("polar_frozen", False)
    if not isinstance(frozen, bool) or (frozen and (shape != "prism" or plan["aspect"] < 1)):
        raise ValueError("Frozen polar counts require a prism with aspect >= 1")
    nested = plan.get("radial_nested", False)
    if not isinstance(nested, bool) or (nested and (not frozen or nr < 24)):
        raise ValueError("Nested grids require frozen polar counts and at least 24 layers")
    if plan["radial_grid"] == "dispersion" and (shape != "prism" or frozen or plan["index"] <= 1):
        raise ValueError("Dispersion requires a prism with index > 1 and ordinary polar panels")
    if packet < 1 or chart_save < 0 or chart_finish not in ("fp32", "final", "fp64"):
        raise ValueError("Invalid packet size, chart save interval or chart finish")
    both = shape == "bullet"
    if both and not (cpu_only or (cuda_chart and not cpu_finish)):
        raise ValueError("Bullet requires --cpu-only or --cuda-chart without --cpu-finish")
    cap = plan.get("bullet_mmax", 0)
    if "bullet_mmax" in plan:
        if not both or type(cap) is not int or not 3 <= cap <= 440:
            raise ValueError("bullet_mmax requires a bullet and an integer in [3,440]")
        if stages and stages[-1][0] > 300 and cap > 178:
            raise ValueError("Maximum azimuth limit above order 300 is 178")
        if chart_finish != "fp32":
            raise ValueError("Use the tiled FP32 chart conversion for restricted bullets")
    if type(plan.get("chart_tile", 3072)) is not int or plan.get("chart_tile", 3072) < 1:
        raise ValueError("chart_tile must be a positive integer")
    reserve = plan.get("disk_reserve_gib", 0)
    if type(reserve) is not int or reserve < 0:
        raise ValueError("disk_reserve_gib must be a nonnegative integer")
    project = plan.get("project_output", False)
    order_avg = plan["contraction_order"]
    if type(project) is not bool or (project and (
            not cap or not cuda_chart or cpu_only or cpu_finish or not 3 <= order_avg <= 440
            or type(plan.get("chart_host_from", 38000)) is not int or plan.get("chart_host_from", 38000) < 1)):
        raise ValueError("project_output requires restricted CUDA charts and a valid projection order")
    if (not stages or stages[-1][0] > (540 if project else 440 if cap else 384) or stages[-1][1] != nr or nt <= 0 or nt % 2
            or any(l <= prev_l or stop <= prev_stop
                   for (l, stop), (prev_l, prev_stop) in zip(stages, [[0, 0]] + stages))
            or plan["radial_grid"] not in ("midpoint", "dispersion") or plan["angles"] < 2
            or not 1 <= order_avg <= stages[-1][0]
            or any(not np.isfinite(plan[k]) or plan[k] <= 0
                   for k in ("ka", "index", "aspect", "wavelength"))):
        raise ValueError("Invalid column plan or radial schedule")

    # A nearly finished FP64 block can stay on the CPU while the GPU takes
    # the remaining sectors. Never convert it to an FP32 chart mid-march.
    devices = ["cpu"] if cpu_only else (["cuda"] if cuda_chart and not cpu_finish else ["cpu", "cuda"])
    for name in ["compact_so3", *(f"iitm_hex_{d}" for d in devices)]:
        if not (ROOT / "build" / name).is_file():
            raise FileNotFoundError(f"Build {name} before starting")
    if both and order_avg > 256 and not supports_c6v_pairs(ROOT / "build/compact_so3"):
        raise ValueError("Rebuild compact_so3 for native C6v orders above 256")
    if cap:
        caps = subprocess.check_output([ROOT / "build/compact_so3", "--workspace"], text=True)
        if "iitm_c6v_restricted 440 8" not in caps.splitlines():
            raise ValueError("Rebuild compact_so3 for the restricted bullet basis")
    if not cap and order_avg > 256 and order_avg > native_order_limit(ROOT / "build/compact_so3"):
        raise ValueError("Contraction order exceeds the compiled SO(3) limit")

    folders = [output / f"L{l}-mid{nr}-{nt}" for l, _ in stages]
    for folder in folders:
        folder.mkdir(exist_ok=True)
    cancelled = Event()

    def latest(idx, s, p):
        folder = folders[idx]
        order, stop = stages[idx]
        path = folder / f"s{s}p{p}.bin"
        if project:
            if path.exists():
                if stop != nr:
                    raise ValueError(f"Unexpected final matrix in intermediate stage {path}")
                order = order_avg
            else:
                path = path.with_suffix(".state")
        layer = saved_layer(path, plan, order, s, p, stop)
        if project and path.suffix == ".bin" and layer != nr:
            raise ValueError(f"Incomplete projected output {path}")
        return layer

    def packet_has_space(idx, sector):
        # The previous state must survive until the atomic rename. Leave
        # room for either a new real state or the projected complex block.
        n = 2*restricted_count(stages[idx][0], sector, cap)
        keep = 2*restricted_count(order_avg, sector, cap)
        state_bytes = (4 if sector in (0, 3) else 8)*n*n
        matrix_bytes = 16*keep*keep if idx == len(stages)-1 else 0
        reserve = int(plan.get("disk_reserve_gib", 0))*2**30
        required = max(state_bytes, matrix_bytes) + reserve + 1024**2
        if shutil.disk_usage(output).free < required:
            write(output/"cuda.json", dict(phase="waiting_for_disk", required_bytes=required))
            return False
        ram = available_ram()
        required = max(2*state_bytes, state_bytes+matrix_bytes) + 4*2**30
        if ram and ram < required:
            write(output/"cuda.json", dict(phase="waiting_for_RAM", required_bytes=required))
            return False
        return True

    def advance(device, s, p, idx, done):
        order, stop = stages[idx]
        folder = folders[idx]
        path = folder / f"s{s}p{p}.bin"
        if idx and not done:
            done = stages[idx - 1][1]
            if not project:
                promote(folders[idx - 1] / path.name, path, order, done, s)
        end = min(stop, done + (packet if device == "cuda" else 32))
        threads = str(cpu_threads if device == "cpu" else host_threads)
        env = dict(os.environ, IITM_HEX_SHAPE=shape, IITM_FAST_LAYERS="1", IITM_LAYER_RULE="radial",
                   IITM_POLAR_FROZEN="1" if frozen else "0", IITM_RADIAL_NESTED="1" if nested else "0",
                   IITM_CHECKPOINT_EVERY="16", IITM_CUDA_3M_PRODUCTS="1",
                   IITM_CUDA_TF32_PRODUCTS="0", OMP_WAIT_POLICY="PASSIVE",
                   OPENBLAS_NUM_THREADS=threads, OMP_NUM_THREADS=threads)
        if cap:
            env.update(IITM_BULLET_MMAX=str(cap), IITM_CHART_TILE=str(plan.get("chart_tile", 3072)))
        if device == "cuda" and cuda_chart:
            # Use the end-of-process checkpoint. A global multiple of packet
            # can land just a few layers after a stage boundary.
            env.update(unsplit_env, IITM_CUDA_CHART="1", IITM_CHECKPOINT_EVERY=str(nr),
                       IITM_CHART_SAVE_EVERY=str(chart_save), IITM_CHART_FINISH=chart_finish)
            if project:
                env.update(IITM_CHART_PROJECT=str(order_avg), IITM_CHART_SAVE_EVERY="0",
                           IITM_CHART_HOST_FROM=str(plan.get("chart_host_from", 38000)))
            if idx:
                env["IITM_CHART_FROM"] = str(folders[idx - 1])
        elif device == "cuda" and s in (1, 2) and order >= 340:
            env.setdefault("IITM_CUDA_TILE", "512")
        trial = None
        measure = False
        if (project and device == "cuda" and s in (1, 2)
                and env.get("IITM_CHART_PIPELINE") == "auto"
                and env.get("IITM_BULLET_FACTORED") == "1"):
            from chart_pipeline import PipelineTrial
            n = 2*restricted_count(order, s, cap)
            if n >= int(env["IITM_CHART_HOST_FROM"]):
                trial = PipelineTrial(output, ROOT/"build/iitm_hex_cuda", order, s, done, path.with_suffix(".state"))
                env["IITM_CHART_PIPELINE"] = "1" if trial.enabled else "0"
                measure = idx > 0 and trial.can_measure(plan,n,end)
                if measure:
                    end = done + 8
                    env["IITM_CHART_LOG"] = "1"
        command = [ROOT / "build" / f"iitm_hex_{device}",
                   *map(str, (plan["ka"], plan["index"], plan["aspect"], order, nr, nt, s, p)),
                   device, folder, str(end), plan["radial_grid"]]
        write(output / f"{device}.json", dict(time=time.strftime("%Y-%m-%d %H:%M:%S %z"), phase="layers",
                                              chart=device == "cuda" and cuda_chart, sector=s, parity=p, order=order,
                                              checkpoint=done, through=end))
        begin = time.monotonic()
        with (folder / f"s{s}p{p}.{device}.log").open("a+b") as log:
            start = log.tell()
            result = subprocess.run(command, env=env, stdout=log, stderr=subprocess.STDOUT)
            if result.returncode > 0 and trial and trial.enabled and latest(idx,s,p) != end:
                trial.disable("runtime failure")
                env["IITM_CHART_PIPELINE"] = "0"
                log.write(b"Retrying the projected packet with synchronous transfers\n")
                log.flush()
                result = subprocess.run(command, env=env, stdout=log, stderr=subprocess.STDOUT)
            if (result.returncode and project and device == "cuda"
                    and env.get("IITM_BULLET_FACTORED") == "1"):
                # The .state is replaced only at the end of a projected packet.
                # A Gram failure is recoverable from the unchanged previous snapshot.
                log.seek(max(start, log.tell() - 4096))
                if b"chart Gram matrix is not positive definite" in log.read():
                    env.update(IITM_BULLET_FACTORED="0", IITM_CHART_ORTHO="4", IITM_BULLET_ORTHO="0")
                    log.write(b"Retrying the projected packet with dense products and interval 4\n")
                    log.flush()
                    result = subprocess.run(command, env=env, stdout=log, stderr=subprocess.STDOUT)
            if result.returncode and device == "cuda" and not cuda_chart and "IITM_CUDA_TILE" not in env:
                log.seek(max(start, log.tell() - 2048))
                tail = log.read().lower()
                if b"alloc" in tail or b"out of memory" in tail:
                    env["IITM_CUDA_TILE"] = "256"
                    result = subprocess.run(command, env=env, stdout=log, stderr=subprocess.STDOUT)
            result.check_returncode()
            if measure:
                reference_seconds = time.monotonic() - begin
                log.seek(start)
                reference_log = log.read()
        if latest(idx, s, p) != end:
            raise RuntimeError(f"Missing layer {end} of {path}")
        if measure:
            try:
                trial.measure(command,env,reference_log,reference_seconds)
            except (OSError, ValueError) as exc:
                print(f"Transfer trial skipped: {exc}", flush=True)
        if packet_check is not None:
            packet_check(path.with_suffix(".state") if project and end < nr else path, end)
        if project and end == nr:
            path.with_suffix(".state").unlink(missing_ok=True)
        if project and idx:
            (folders[idx-1] / path.with_suffix(".state").name).unlink(missing_ok=True)
        if idx and cuda_chart and device == "cuda":
            # The next stage has its own chart now.
            for part in (0, 1):
                (folders[idx - 1] / f"s{s}p{p}.chart{part}").unlink(missing_ok=True)
            if cap and not packet_check:
                # The replacement has been validated. Starting at the latest
                # available stage keeps storage proportional to one final T.
                (folders[idx - 1] / path.name).unlink(missing_ok=True)
        with (output / f"{device}-packets.csv").open("a") as log:
            log.write(f"{int(time.time())},{s},{p},{order},{done},{end},{time.monotonic()-begin:.4f}\n")

    def worker(device):
        pairs = SECTORS if cpu_only or device == "cuda" else [pair for pair in SECTORS if pair[0] in (3, 0)]
        if cuda_chart:
            pairs = [(s, p) for s, p in pairs if (f"s{s}p{p}" in cpu_finish) == (device == "cpu")]
        if both:
            pairs = [(s,p) for s,p in pairs if p == 0]
        while not cancelled.is_set():
            busy = False
            for s, p in pairs:
                with ExitStack() as locks:
                    lease = locks.enter_context((output / f"claim-s{s}p{p}.lock").open("a"))
                    try:
                        fcntl.flock(lease, fcntl.LOCK_EX | fcntl.LOCK_NB)
                    except BlockingIOError:
                        busy = True
                        continue
                    start_idx = 0
                    if cap:
                        for k in reversed(range(len(stages))):
                            if latest(k, s, p):
                                start_idx = k
                                break
                    for idx, (order, stop) in enumerate(stages[start_idx:], start_idx):
                        done = latest(idx, s, p)
                        if done < stop:
                            break
                    else:
                        continue
                    if device == "cuda":
                        if project and not packet_has_space(idx, s):
                            busy = True
                            break
                        slot = acquire_gpu()
                        if slot is None:
                            # The lease covers the entire card. Trying another sector cannot acquire it.
                            previous = done or (stages[idx-1][1] if idx else 0)
                            write(output / "cuda.json", dict(phase="waiting_for_GPU_lock", sector=s, parity=p,
                                                            order=order, checkpoint=previous))
                            busy = True
                            break
                        locks.enter_context(slot)
                        if not card_available(output):
                            busy = True
                            break
                    advance(device, s, p, idx, done)
                    busy = False
                    break
            else:
                if not busy:
                    break
            if busy:
                cancelled.wait(5)
        write(output / f"{device}.json", dict(phase="sectors_complete"))

    with ThreadPoolExecutor(len(devices)) as pool:
        futures = [pool.submit(worker, device) for device in devices]
        try:
            for future in as_completed(futures):
                future.result()
        finally:
            cancelled.set()

    if layers_only:
        # A multi-grid study must add complex amplitudes before its only SO(3) mean.
        return folders[-1]

    paired = (supports_c6v_pairs if both else supports_d6h_pairs)(ROOT / "build/compact_so3")
    ram = available_ram()
    needed = restricted_ram(order_avg, cap) if cap else so3_ram(order_avg, True, not both, vertical_pairs=paired)
    while ram and ram < needed:
        write(output / "average.json", dict(phase="waiting_for_RAM"))
        time.sleep(20)
        ram = available_ram()
    write(output / "average.json", dict(phase="contracting", order=order_avg, required_bytes=needed))
    angles = np.linspace(0, 180, plan["angles"])
    report = average_order(folders[-1], output / f"average-L{order_avg}", order_avg,
                           plan["wavelength"], average_threads, angles, resume_output=True)
    if project:
        report.update(construction_order=stages[-1][0], projected_order=order_avg)
        # No full final T was serialized, so its discarded norm is unknown.
        report["omitted_power_fraction"] = None
        write(output / f"average-L{order_avg}" / "contraction.json", report)
    write(output / "average.json", dict(phase="complete", order=order_avg))
    write(output / "complete.json", dict(report, shape=shape, physical_convergence="not independently established"))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path)
    parser.add_argument("--plan", type=Path, default=Path(__file__).with_name("ka200.json"))
    parser.add_argument("--resume", action="store_true", help="Continue a matching plan from disk")
    parser.add_argument("--cpu-only", action="store_true", help="Compute all eight blocks on CPU")
    parser.add_argument("--cpu-threads", type=int, default=8)
    parser.add_argument("--host-threads", type=int, default=6, help="Host threads for the CUDA worker")
    parser.add_argument("--average-threads", type=int, default=12)
    parser.add_argument("--cuda-chart", action="store_true",
                        help="Lossless layers in an FP32 real chart on the card; the card takes all blocks")
    parser.add_argument("--cpu-finish", action="append", default=[],
                        choices=[f"s{s}p{p}" for s, p in SECTORS if s in (0, 3)],
                        help="With --cuda-chart, leave this mirror block on CPU (repeatable)")
    parser.add_argument("--packet", type=int, default=32,
                        help="Layers per CUDA process and shared-GPU lock (128 suits --cuda-chart)")
    parser.add_argument("--frozen-polar", action="store_true",
                        help="Fix polar node counts inside each radial panel of a lossless column")
    parser.add_argument("--nested-radial", action="store_true",
                        help="Halve each panel step for doubled Nr. Implies --frozen-polar and Nr >= 24")
    parser.add_argument("--unsplit-ortho", type=int, default=None, metavar="MAX",
                        help="Experimental adaptive CUDA orthogonalization for prism sectors 1/2 (1–16, 0 disables)")
    parser.add_argument("--radial-no-pivot", action="store_true",
                        help="Skip CUDA pivot search only after checking each radial system in prism sectors 1/2")
    parser.add_argument("--chart-save", type=int, default=128,
                        help="Layers between in-process chart snapshots (0 disables them)")
    parser.add_argument("--chart-finish", choices=("fp32", "final", "fp64"), default=None,
                        help="Complex solve precision. final uses FP64 only on the last layer")
    args = parser.parse_args()
    if min(args.cpu_threads, args.host_threads, args.average_threads, args.packet) < 1:
        parser.error("Thread counts and the packet length must be positive")
    if args.cpu_finish and not args.cuda_chart:
        parser.error("--cpu-finish requires --cuda-chart")
    if args.cuda_chart and args.cpu_only:
        parser.error("--cuda-chart needs the card")
    if args.chart_save < 0 or (args.chart_finish is not None and not args.cuda_chart):
        parser.error("Use a nonnegative --chart-save and --chart-finish only with --cuda-chart")
    plan = json.loads(args.plan.read_text())
    if args.unsplit_ortho is not None:
        plan["unsplit_ortho"] = args.unsplit_ortho
    if args.radial_no_pivot:
        plan["radial_no_pivot"] = True
    try:
        unsplit_options(plan, args.cuda_chart)
    except ValueError as exc:
        parser.error(str(exc))
    if args.nested_radial:
        plan["radial_nested"] = True
    if args.frozen_polar or args.nested_radial:
        plan["polar_frozen"] = True
    if args.chart_finish is not None and args.chart_finish != "fp32":
        plan["chart_finish"] = args.chart_finish
    finish = plan.get("chart_finish", "fp32")
    if finish != "fp32" and (not args.cuda_chart or args.cpu_finish):
        parser.error("FP64 chart finish requires --cuda-chart for all blocks")
    output = args.output.resolve()
    if not args.resume:
        output.mkdir(parents=True)
    with (output / "target.lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        manifest = output / "plan.json"
        if args.resume:
            if json.loads(manifest.read_text()) != plan:
                parser.error("The saved plan differs from the requested plan")
            if (output / "complete.json").exists():
                return
        else:
            write(manifest, plan)
        solve(plan, output, args.cpu_only, args.cpu_threads, args.host_threads, args.average_threads,
              args.cuda_chart, args.packet, args.cpu_finish, chart_save=args.chart_save, chart_finish=finish)


if __name__ == "__main__":
    main()
