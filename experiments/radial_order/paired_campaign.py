"""Run a resumable single-GPU IITM + MBS-fast comparison with checkpoint handoffs."""

import argparse
import fcntl
import json
import os
import shutil
import subprocess
import time
from pathlib import Path

import numpy as np
from hybrid_column import ROOT, SECTORS, solve, write
from staged_column import gpu_packet, saved_layer


class YieldAfterPacket(Exception):
    pass


def load(path):
    return json.loads(path.read_text())


def check_curve(path, mbs=False):
    data = np.loadtxt(path, skiprows=1, delimiter=None if mbs else ",")
    if (
        data.shape != (181, 18 if mbs else 7)
        or not np.isfinite(data).all()
        or not np.allclose(data[:, 0], np.arange(181), rtol=0, atol=1e-8)
        or np.min(data[:, 2 if mbs else 1]) <= 0
    ):
        raise ValueError(f"Bad angular matrix: {path}")


def check_iitm(folder, plan):
    if load(folder / "plan.json") != plan:
        raise ValueError(f"Different IITM plan in {folder}")
    order = plan["contraction_order"]
    result = load(folder / "complete.json")
    if result["contraction_order"] != order:
        raise ValueError(f"Invalid order in {folder}")
    check_curve(folder / f"average-L{order}" / "mueller.csv")
    return result


def release_scratch(folder, plan):
    # Only for a calculation owned by this queue, after the final matrix and
    # its SO(3) result have been checked. Keep every final native T block.
    pairs = [(s, p) for s, p in SECTORS if plan.get("shape") != "bullet" or p == 0]

    def path(l, s, p):
        return folder / f"L{l}-mid{plan['nr']}-{plan['nt']}" / f"s{s}p{p}.bin"

    final, stop = plan["stages"][-1]
    for s, p in pairs:
        if saved_layer(path(final, s, p), plan, final, s, p, stop) != stop:
            raise ValueError("Missing final T block")
    for order, _ in plan["stages"]:
        for s, p in pairs:
            block = path(order, s, p)
            for part in (0, 1):
                block.with_suffix(f".chart{part}").unlink(missing_ok=True)
            if order != final:
                block.unlink(missing_ok=True)


def iitm(folder, plan, until, compact):
    folder.mkdir(exist_ok=True, parents=True)
    with (folder / "target.lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        manifest = folder / "plan.json"
        if not manifest.exists():
            if any(p.name != "target.lock" for p in folder.iterdir()):
                raise ValueError(f"Unmanaged output {folder}")
            write(manifest, plan)
        if load(manifest) != plan:
            raise ValueError(f"Plan changed in {folder}")

        def packet_check(path, layer):
            if time.time() >= until:
                raise YieldAfterPacket
            if shutil.disk_usage(folder).free < 40 * 2**30:
                raise OSError("Less than 40 GiB free after a packet")

        if not (folder / "complete.json").exists():
            packet_check(None, 0)
            solve(plan, folder, False, 1, 6, 16, cuda_chart=True, packet=128, packet_check=packet_check)
        result = check_iitm(folder, plan)
        if compact:
            release_scratch(folder, plan)
        return result


def mbs(folder, case, binary, until):
    folder.mkdir(exist_ok=True, parents=True)
    out = folder / "result"
    out.mkdir(exist_ok=True)
    marker = out / "yield_after_checkpoint"
    status = out / "fullauto_status.json"
    cmd = [str(binary), *case["mbs"], "--output", str(out)]
    env = dict(os.environ, OMP_WAIT_POLICY="PASSIVE", OPENBLAS_NUM_THREADS="1")
    env.pop("MBS_GPU_STREAM_BEAMS", None)
    if case.get("stream_beams"):
        env["MBS_GPU_STREAM_BEAMS"] = "1"
    if not status.exists() or load(status)["status"] != "converged":
        with gpu_packet(), (folder / "worker.log").open("ab") as log:
            if time.time() >= until:
                raise YieldAfterPacket
            marker.unlink(missing_ok=True)
            with subprocess.Popen(cmd, stdout=log, stderr=subprocess.STDOUT, env=env) as proc:
                while proc.poll() is None:
                    if time.time() >= until:
                        marker.touch(exist_ok=True)
                    try:
                        proc.wait(timeout=5)
                    except subprocess.TimeoutExpired:
                        pass
            if proc.returncode == 75 and (out / "fullauto_checkpoint.bin").stat().st_size:
                raise YieldAfterPacket
            if proc.returncode:
                raise RuntimeError(f"MBS exit {proc.returncode}, see {folder}/worker.log")
    info = load(status)
    if info["status"] != "converged" or info["requested_theta"] != 181:
        raise ValueError("No converged fullauto curve")
    check_curve(out / "mueller_fullauto.dat", mbs=True)
    return {k: info.get(k) for k in ("status", "requested_theta", "evaluated_theta", "combined_error95")}


def run(args):
    base = args.directory.resolve()
    cases = load(base / "cases.json")
    jobs = {f"{c['id']}/{method}": c for c in cases for method in ("iitm", "mbs")}
    plans = {c["id"]: load(base / "plans" / (c["id"] + ".json")) for c in cases}
    prior = next(iter(jobs))
    for file in (args.mbs, ROOT / "build/iitm_hex_cuda", ROOT / "build/compact_so3"):
        if not os.access(file, os.X_OK):
            raise FileNotFoundError(file)
    if args.previous and load(args.previous / "plan.json") != plans[cases[0]["id"]]:
        raise ValueError("First case does not match the predecessor")
    path = base / "queue.json"
    state = load(path) if path.exists() else {"start": time.time(), "jobs": {}}
    records = state["jobs"]
    for key in jobs:
        records.setdefault(key, {"status": "queued"})
    until = state["start"] + args.hours * 3600
    state["deadline"] = until

    def save(phase, active=None):
        state.update(phase=phase, active=active, updated=time.time())
        write(path, state)
        print(time.ctime(), phase, active or "", flush=True)

    if args.previous:
        records[prior].update(status="external", path=str(args.previous))
        save("waiting_for_IITM", prior)
        while not (args.previous / "complete.json").exists():
            if time.time() >= until:
                save("budget_reached")
                return
            time.sleep(20)
        result = check_iitm(args.previous, plans[cases[0]["id"]])
        records[prior].update(status="finished", result=result, path=str(args.previous))
        save("predecessor_complete")
    # Give every shape an initial turn. Long fullauto jobs continue from their
    # durable snapshots in a second pass without holding up later shapes.
    while time.time() < until:
        pending = [k for k in jobs if records[k]["status"] in ("queued", "running", "checkpointed")]
        if not pending:
            save(
                "finished_with_errors"
                if any(r["status"] == "error" for r in records.values())
                else "finished"
            )
            return
        key = min(pending, key=lambda k: records[k].get("passes", 0))
        name, method = key.split("/")
        rec = records[key]
        case = jobs[key]
        plan = plans[name]
        output = base / "results" / key
        rec.update(status="running", path=str(output), started=time.time())
        save("running", key)
        try:
            if method == "mbs":
                deadline = min(until, time.time() + args.slice_hours * 3600)
                result = mbs(output, case, args.mbs.resolve(), deadline)
            else:
                result = iitm(output, plan, until, args.release_scratch)
            rec.update(status="finished", result=result)
        except YieldAfterPacket:
            rec.update(status="checkpointed")
        except (
            OSError,
            ValueError,
            RuntimeError,
            ArithmeticError,
            subprocess.SubprocessError,
            MemoryError,
        ) as exc:
            rec.update(status="error", error=str(exc))
            import traceback

            traceback.print_exc()
        rec.update(
            passes=rec.get("passes", 0) + 1, seconds=rec.get("seconds", 0) + time.time() - rec["started"]
        )
        save(rec["status"], key)
    save("budget_reached")


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("directory", type=Path)
    p.add_argument("--previous", type=Path)
    p.add_argument("--mbs", type=Path, required=True)
    p.add_argument("--hours", type=float, default=48)
    p.add_argument("--slice-hours", type=float, default=3.0)
    p.add_argument("--release-scratch", action="store_true")
    args = p.parse_args()
    if min(args.hours, args.slice_hours) <= 0:
        p.error("positive hours required")
    with (args.directory / "queue.lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        run(args)
