"""Orchestrate general FP64 IITM sectors, checkpoints, and exact SO(3) averaging."""

from material import passive_index
import fcntl
import json
import math
import os
from pathlib import Path
import shutil
import subprocess
import numpy as np
from refinement import available_ram, GIB


def shape_flags(parser, default_aspect):
    shape = parser.add_mutually_exclusive_group()
    shape.add_argument(
        "-a", "--aspect", type=float, default=default_aspect, help="prism height / flat-to-flat diameter"
    )
    shape.add_argument(
        "--shape",
        "--obj",
        type=Path,
        metavar="FILE.obj",
        help="closed OBJ surface, scaled to the specified equivalent radius",
    )
    parser.add_argument(
        "--symmetry",
        choices=("auto", "none"),
        default="auto",
        help="detect symmetries of the OBJ or solve all coupled modes",
    )


def prepare(args, parser):
    if not args.shape:
        if args.symmetry != "auto":
            parser.error("--symmetry none requires --shape")
        return None
    from obj_geometry import core_geometry, inspect_obj

    try:
        v, tri, meta = inspect_obj(args.shape, args.symmetry)
    except (ValueError, OSError) as exc:
        parser.error(str(exc))
    meta["cyclic"] = meta["rotation_order"] if args.symmetry == "auto" else 1
    meta["use_horizontal"] = meta["horizontal_mirror"] and args.symmetry == "auto"
    meta["use_inversion"] = meta["inversion"] and not meta["use_horizontal"] and args.symmetry == "auto"
    meta["use_vertical"] = meta["vertical_mirror"] and args.symmetry == "auto"
    meta["backend"] = "analytic_hex" if meta["hex_aspect"] and args.symmetry == "auto" else "mesh"
    meta["inner_radius"], meta["outer_radius"], meta["core_material"] = core_geometry(v, tri)
    if meta["backend"] == "analytic_hex":
        args.aspect = meta["hex_aspect"]
    return v, tri, meta


def layouts(L, meta):
    cyclic = meta["cyclic"]
    for s in sorted({m % cyclic for m in range(-L, L + 1)}):
        if meta["use_vertical"] and s > (-s) % cyclic and s != 0:
            continue
        for parity in (
            [0, 1] if meta["use_horizontal"] else [2, 3] if meta.get("use_inversion", False) else [-1]
        ):
            ms = [
                (l, m, p)
                for l in range(1, L + 1)
                for m in range(-l, l + 1)
                if m % cyclic == s
                for p in (0, 1)
                if parity < 0 or (l + (m if parity < 2 else 0) + p) % 2 == parity % 2
            ]
            if ms:
                yield s, parity, np.array(ms)


def block_path(folder, sector, parity):
    return folder / f"obj-s{sector}-p{parity}.bin"


def mesh_blocks(folder, info):
    L, nr, nt = info["grid"]
    meta = info["shape"]
    cyclic = meta["cyclic"]
    for s, parity, ms in layouts(L, meta):
        path = block_path(folder, s, parity)
        with path.open("rb") as f:
            h = f.readline().split()
            done = int(f.readline())
            offset = f.tell()
        n = len(ms)
        if (
            len(h) != 11
            or h[0] != b"IITMOBJ1"
            or h[1].decode() != meta["sha256"]
            or [float(h[2]), passive_index(h[3].decode())] != [info["ka"], info["index"]]
            or list(map(int, h[4:])) != [L, nr, nt, cyclic, s, parity, n]
            or done != nr
            or path.stat().st_size != offset + 16 * n * n
        ):
            raise ValueError(f"incomplete or incompatible {path}")
        matrix = np.memmap(path, mode="r", dtype=np.complex128, offset=offset, shape=(n, n), order="F")
        yield L, ms, matrix, False
        if meta["use_vertical"] and s != (-s) % cyclic:
            mirror = ms.copy()
            mirror[:, 1] *= -1
            yield L, mirror, matrix, True


def grids(args, options, meta):
    if args.case:
        yield from args.case
        return
    x = args.ka * meta["outer_radius"]
    l = max(3, math.ceil(x + 3 * np.cbrt(x) + 1))
    r = max(16, 3 * l)
    t = max(24, 4 * l)
    lo = options["min_grid"] or (1, 1, 2)
    l, r, t = max(l, lo[0]), max(r, lo[1]), max(t, lo[2])
    count = 0
    while l <= 256 and (not options["max_grids"] or count < options["max_grids"]):
        yield (l, r, t)
        count += 1
        if l == 256:
            break
        l, r, t = min(256, max(l + 2, math.ceil(l * 1.16))), math.ceil(r * 1.4), 2 * math.ceil(t * 0.7)


def solve_mesh(args, options, geom, root, plan=False):
    from run import bin_dir, write, difference
    from average import average

    v, tri, meta = geom
    automatic = not args.case
    proposed = list(grids(args, options, meta))
    if not proposed and args.matrix_only:
        raise ValueError("specify an explicit supported grid")
    if plan:
        counts = [len(ms) for _, _, ms in layouts(proposed[0][0], meta)] if proposed else []
        print(
            json.dumps(
                dict(
                    ka=args.ka,
                    index=args.index,
                    shape=meta,
                    candidate_grids=proposed,
                    layer_precision="complex FP64",
                    initial_stored_blocks=len(counts),
                    largest_initial_block=max(counts, default=0),
                ),
                indent=2,
            )
        )
        return 0
    root.mkdir(exist_ok=True, parents=True)
    identity = dict(
        shape=meta,
        ka=args.ka,
        index=args.index,
        wavelength=args.wavelength,
        layer_precision="complex FP64",
    )
    path = root / "input.json"
    threads = args.total_threads or args.threads or 4
    backend = "cpu" if args.device in ("auto", None, "cpu") else "cuda"
    with (root / "run.lock").open("a+") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        if path.exists():
            if json.loads(path.read_text()) != identity:
                raise ValueError("different input, mesh or symmetry in output directory")
        elif any(root.glob("L*-r*-t*")):
            raise ValueError("unidentified previous grid in mesh output directory")
        write(path, identity)
        surface = root / "body.mesh"
        with surface.open("w") as f:
            print(meta["inner_radius"], meta["outer_radius"], meta["core_material"], len(tri), file=f)
            np.savetxt(f, v[tri].reshape(-1, 9), fmt="%.17g")
        previous = None
        streak = 0
        comparisons = []
        dest = None
        cases = list(proposed)
        reason = "grid_count_limit" if options["max_grids"] else "order_limit"
        for level, case in enumerate(cases):
            L, nr, nt = case
            if L > 256 or L < 1 or nr < 1 or nt < 2 or nt % 2:
                raise ValueError("invalid OBJ grid (L 1..256, positive Nr, even Ntheta)")
            sectors = list(layouts(L, meta))
            # The dense layer stores two local (K,K) matrices; the update uses up to six modal matrices.
            nmax = max(len(ms) for _, _, ms in sectors)
            kmax = max(len(ms) + int(ms[:, 2].sum()) for _, _, ms in sectors)
            ram = (
                16 * max(2 * kmax * kmax + nmax * nmax, kmax * kmax + 5 * nmax * nmax, 6 * nmax * nmax)
                + 24 * nmax * nt
                + GIB // 4
            )
            if ram > available_ram() > 0:
                reason = "worker_memory_limit"
                break
            if not args.matrix_only:
                b = L * (L + 2)
                cyclic = meta["cyclic"]
                counts = np.bincount([m % cyclic for l in range(1, L + 1) for m in range(-l, l + 1)])
                estimate = (
                    64 * (b * max(counts) + sum(int(n) ** 2 for n in counts))
                    + 192 * L**2 * (2 * L + 3)
                    + GIB
                )
                budget = min(args.average_gib * GIB, available_ram() or math.inf)
                if estimate > budget:
                    reason = "average_memory_limit"
                    break
            folder = root / ("L%d-r%d-t%d" % tuple(case))
            folder.mkdir(exist_ok=True)
            info = dict(**identity, grid=list(case))
            write(folder / "mesh.json", info)
            env = dict(os.environ, OPENBLAS_NUM_THREADS=str(threads), OMP_NUM_THREADS=str(threads))
            for s, p, ms in sectors:
                file = block_path(folder, s, p)
                # The worker validates the checkpoint header and file length also on a complete block.
                needed = 16 * len(ms) ** 2 + 512
                if (not file.exists() or file.stat().st_size < needed - 512) and shutil.disk_usage(
                    folder
                ).free < needed:
                    raise OSError("insufficient free disk for OBJ block")
                write(
                    root / "status.json",
                    dict(stage="layers", grid=case, sector=s, parity=p, device=backend),
                )
                cmd = [
                    bin_dir / f"iitm_mesh_{backend}",
                    surface,
                    args.ka,
                    args.index,
                    *case,
                    meta["cyclic"],
                    s,
                    p,
                    backend,
                    file,
                    args.checkpoint_every,
                    meta["sha256"],
                ]
                subprocess.run(list(map(str, cmd)), check=True, env=env)
            dest = folder
            if args.matrix_only:
                continue
            angles = np.linspace(0, 180, 1801)
            diag = {}
            power = average(folder, args.wavelength, bin_dir / "compact_so3", threads, angles, diag)
            write(folder / "summary.json", dict(case=case, index=args.index, csca_um2=power, **diag))
            with np.load(folder / "mueller.npz") as f:
                curr = f["mueller_um2_per_sr"]
            if previous is not None:

                def six(m):
                    return np.column_stack(
                        [angles, m[:, 0, 0], m[:, 0, 1], m[:, 1, 1], m[:, 2, 2], m[:, 2, 3], m[:, 3, 3]]
                    )

                delta = difference(six(previous), six(curr))
                all_err = 100 * np.max(np.abs(curr - previous) / curr[:, 0, 0, None, None])
                ldr = delta["relative_LDR_180"]
                ok = (
                    all_err <= options["percent"]
                    and ldr is not None
                    and 100 * ldr <= options["ldr_percent"]
                )
                streak = streak + 1 if ok else 0
                comparisons.append(
                    dict(grid=case, max_16_over_M11_pct=float(all_err), relative_LDR_180=ldr)
                )
                if automatic and streak >= options["successive"]:
                    reason = "tolerance"
                    break
                if args.refine_if_needed and level == len(proposed) - 1 and not ok:
                    finer = args.refine_if_needed
                    if list(case) == finer or any(a > b for a, b in zip(case, finer)):
                        raise ValueError("conditional grid must refine the final case")
                    cases.append(finer)
            previous = curr
        passed = reason == "tolerance"
        if passed:
            stage = "converged"
        elif automatic or reason in ("worker_memory_limit", "average_memory_limit"):
            stage = "convergence_open"
        else:
            stage = "matrix_complete" if args.matrix_only else "complete"
        status = dict(
            stage=stage,
            reason=reason if stage in ("convergence_open", "converged") else None,
            output=dest.name if dest else None,
            comparisons=comparisons,
        )
        write(root / "status.json", status)
        print(json.dumps(status))
        return 0 if stage != "convergence_open" else 2
