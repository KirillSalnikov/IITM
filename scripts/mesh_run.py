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
from mesh_worker import MeshWorker


def column_shape_flags(parser, default_aspect):
    """Geometry options shared by the automatic and staged column drivers."""
    parser.add_argument("--bore", type=float, metavar="RATIO",
                        help="coaxial hexagonal through-hole diameter / outer diameter (0 < ratio < 1)")
    parser.add_argument("--cavity-mu", type=float, metavar="MU",
                        help="two blind hexagonal pyramids cut from opposite ends, mu = 2*depth/height in (0,1)")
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
    parser.set_defaults(symmetry="auto", point_joined=False, scaled_waves=False)


def shape_flags(parser, default_aspect):
    parser.add_argument('--scaled-waves', action='store_true',
                        help='scale outgoing radial waves in the mesh layer update')
    parser.add_argument('--point-joined', action='store_true',
                        help='allow convex closed shells joined at exactly one common vertex; verify no overlap')
    column_shape_flags(parser, default_aspect)
    parser.add_argument(
        "--symmetry",
        choices=("auto", "none"),
        default="auto",
        help="detect symmetries of the OBJ or solve all coupled modes",
    )


def prepare(args, parser):
    bore = getattr(args, "bore", None)
    mu = getattr(args, "cavity_mu", None)
    if mu is not None:
        if bore is not None or args.shape or not 0 < mu < 1:
            parser.error("--cavity-mu needs 0 < 2h/H < 1 without --bore or --shape")
        if not math.isfinite(args.aspect) or args.aspect <= 0:
            parser.error("aspect must be positive and finite")
    if bore is not None:
        if args.shape or not 0 < bore < 1:
            parser.error("--bore needs a diameter ratio in (0,1) and cannot be combined with --shape")
        if not math.isfinite(args.aspect) or args.aspect <= 0:
            parser.error("aspect must be positive and finite")
    if not args.shape:
        if args.point_joined or args.scaled_waves:
            parser.error('--point-joined and --scaled-waves require --shape')
        if args.symmetry != "auto":
            parser.error("--symmetry none requires --shape")
        if mu is not None:
            flat = (4*math.pi / (3*math.sqrt(3)/2 * args.aspect * (1.-mu/3))) ** (1./3)
            return None, None, dict(backend="analytic_hex", hex_aspect=args.aspect, cavity_mu=mu,
                                    outer_radius=flat*math.hypot(1/math.sqrt(3), args.aspect/2),
                                    inner_radius=flat*min(1., (1.-mu)*args.aspect)/2, core_material=1,
                                    cyclic=6, use_vertical=True, use_horizontal=True, isometries=24)
        if bore is not None:
            flat = (4*math.pi / (3*math.sqrt(3)/2 * args.aspect * (1.-bore)*(1.+bore))) ** (1./3)
            return None, None, dict(backend="analytic_hex", hex_aspect=args.aspect, bore=bore,
                                    outer_radius=flat*math.hypot(1/math.sqrt(3), args.aspect/2),
                                    inner_radius=flat*bore/2, core_material=0, cyclic=6,
                                    use_vertical=True, use_horizontal=True, isometries=24)
        return None
    from obj_geometry import core_geometry, inspect_obj

    try:
        v, tri, meta = inspect_obj(args.shape, args.symmetry, args.point_joined)
    except (ValueError, OSError) as exc:
        parser.error(str(exc))
    meta["cyclic"] = meta["rotation_order"] if args.symmetry == "auto" else 1
    meta["use_horizontal"] = meta["horizontal_mirror"] and args.symmetry == "auto"
    meta["use_inversion"] = meta["inversion"] and not meta["use_horizontal"] and args.symmetry == "auto"
    meta["use_vertical"] = meta["vertical_mirror"] and args.symmetry == "auto"
    meta['self_vertical'] = bool(args.point_joined and meta['use_vertical'] and meta['cyclic']==2)
    meta['scaled_waves'] = args.scaled_waves
    meta["backend"] = "analytic_hex" if meta["hex_aspect"] and args.symmetry == "auto" else "mesh"
    meta["inner_radius"], meta["outer_radius"], meta["core_material"] = core_geometry(v, tri)
    if meta.get("bore") and (args.scaled_waves or meta["core_material"]):
        meta["backend"] = "mesh"
    if args.scaled_waves and meta["core_material"]:
        parser.error("--scaled-waves requires an empty core. Omit it for a solid core or two blind cavities.")
    if meta.get("cavity_mu") and not meta["core_material"]:
        meta["backend"] = "mesh"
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


def block_path(folder, sector, parity, vertical=-1):
    suffix = f'-v{vertical}' if vertical>=0 else ''
    return folder / f"obj-s{sector}-p{parity}{suffix}.bin"


def vertical_projection(ms, vertical):
    """Columns are orthonormal eigenvectors of reflection phi -> -phi."""
    keep = [i for i, (_,m,p) in enumerate(ms) if m>0 or (m==0 and p%2==vertical)]
    reduced = ms[keep]
    basis = np.zeros((len(ms),len(keep)))
    lookup = {tuple(row):i for i,row in enumerate(ms)}
    for j,(l,m,p) in enumerate(reduced):
        basis[keep[j],j] = 1 if m==0 else 1/np.sqrt(2)
        if m:
            basis[lookup[l,-m,p],j] = (-1)**int(vertical+p+m)/np.sqrt(2)
    return reduced,basis


def kernel_layouts(L,meta):
    for s,p,ms in layouts(L,meta):
        if meta.get('self_vertical'):
            for v in (0,1):
                reduced,_ = vertical_projection(ms,v)
                if len(reduced):yield s,p,v,reduced
        else:
            yield s,p,-1,ms


def mesh_blocks(folder, info):
    L, nr, nt = info["grid"]
    meta = info["shape"]
    cyclic = meta["cyclic"]
    for s, parity, ms in layouts(L, meta):
        if meta.get('self_vertical'):
            complete = np.zeros((len(ms),len(ms)),complex)
            for vertical in (0,1):
                reduced,basis = vertical_projection(ms,vertical)
                if not len(reduced):continue
                v = load_mesh_block(folder,info,s,parity,reduced,vertical)
                complete += basis@v@basis.T
            yield L,ms,complete,False
            continue
        v = load_mesh_block(folder,info,s,parity,ms)
        yield L, ms, v, False
        if meta["use_vertical"] and s != (-s) % cyclic:
            mirror = ms.copy()
            mirror[:, 1] *= -1
            yield L, mirror, v, True


def load_mesh_block(folder,info,s,parity,ms,vertical=-1):
    L,nr,nt = info['grid']
    meta = info['shape']
    cyclic = meta['cyclic']
    path = block_path(folder, s, parity,vertical)
    with path.open("rb") as f:
        h = f.readline().split()
        done = int(f.readline())
        offset = f.tell()
    n = len(ms)
    if (
        len(h) != (12 if vertical>=0 else 11)
        or h[0] != ('IITMOBJ'+('V' if vertical>=0 else '')+('2' if meta.get('scaled_waves') else '1')).encode()
        or h[1].decode() != meta["sha256"]
        or [float(h[2]), passive_index(h[3].decode())] != [info["ka"], info["index"]]
        or list(map(int, h[4:11])) != [L, nr, nt, cyclic, s, parity, n]
        or (vertical>=0 and int(h[11])!=vertical)
        or done != nr
        or path.stat().st_size != offset + 16 * n * n
    ):
        raise ValueError(f"incomplete or incompatible {path}")
    matrix = np.memmap(path, mode="r", dtype=np.complex128, offset=offset, shape=(n, n), order="F")
    return matrix


def initial_order(ka, outer_radius):
    x = ka * outer_radius
    return max(3, math.ceil(x + 3 * np.cbrt(x) + 1))


def grids(args, options, meta, *, order_limit=256):
    if args.case:
        yield from args.case
        return
    l = initial_order(args.ka, meta["outer_radius"])
    r = max(16, 3 * l)
    t = max(24, 4 * l)
    lo = options["min_grid"] or (1, 1, 2)
    l, r, t = max(l, lo[0]), max(r, lo[1]), max(t, lo[2])
    count = 0
    while l <= order_limit and (not options["max_grids"] or count < options["max_grids"]):
        yield (l, r, t)
        count += 1
        if l == order_limit:
            break
        l, r, t = min(order_limit, max(l + 2, math.ceil(l * 1.16))), math.ceil(r * 1.4), 2 * math.ceil(t * 0.7)


def measured_mesh_change(previous,current,ldr,options):
    if previous.shape!=current.shape or current.shape[-2:]!=(4,4):
        raise ValueError('incompatible Mueller arrays')
    if not np.isfinite(previous).all() or not np.isfinite(current).all() or np.any(current[:,0,0]<=0):
        raise ValueError('nonfinite matrix or nonpositive M11 cannot certify convergence')
    error=float(100*np.max(np.abs(current-previous)/current[:,0,0,None,None]))
    matrix_ok=error<=options['percent']
    ldr_ok=ldr is not None and math.isfinite(ldr) and 100*ldr<=options['ldr_percent']
    return dict(max_16_over_M11_pct=error,relative_LDR_180=ldr,matrix_passed=bool(matrix_ok),
                ldr_passed=bool(ldr_ok),passed=bool(matrix_ok and
                    (options.get('convergence_quantity')=='mueller' or ldr_ok)))


def solve_mesh(args, options, geom, root, plan=False):
    from run import bin_dir, write, difference
    from average import average

    v, tri, meta = geom
    automatic = not args.case
    proposed = list(grids(args, options, meta))
    if not proposed and args.matrix_only:
        raise ValueError("specify an explicit supported grid")
    if plan:
        counts = [len(ms) for _, _, _, ms in kernel_layouts(proposed[0][0], meta)] if proposed else []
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
    persistent=backend=='cuda' and os.environ.get('IITM_MESH_PERSISTENT')=='1'
    with (root / "run.lock").open("a+") as lock, MeshWorker(bin_dir/'iitm_mesh_cuda',threads,persistent) as worker:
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
        # A looser stopping policy must not regress to a coarser cached grid.
        finest_cached=-1
        for index,case in enumerate(cases):
            folder=root/('L%d-r%d-t%d'%tuple(case))
            required=[folder/name for name in ['summary.json','mueller.csv','mueller.npz','mesh.json']]
            if all(p.is_file() for p in required):
                if json.loads((folder/'mesh.json').read_text())==dict(**identity,grid=list(case)):
                    finest_cached=index
        new_layer_updates=0;reused_average_count=0
        reason = "grid_count_limit" if options["max_grids"] else "order_limit"
        for level, case in enumerate(cases):
            L, nr, nt = case
            if L > 256 or L < 1 or nr < 1 or nt < 2 or nt % 2:
                raise ValueError("invalid OBJ grid (L 1..256, positive Nr, even Ntheta)")
            sectors = list(kernel_layouts(L, meta))
            # The dense layer stores two local (K,K) matrices; the update uses up to six modal matrices.
            nmax = max(len(ms) for _, _, _, ms in sectors)
            kmax = max(len(ms) + int(ms[:, 2].sum()) for _, _, _, ms in sectors)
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
            case_new_layers=0;block_files=[]
            for s, p, vertical, ms in sectors:
                actual_backend=backend
                if backend=='cuda' and len(ms)<int(os.environ.get('IITM_MESH_CUDA_MIN_MODES','0')):
                    actual_backend='cpu'
                env['IITM_MESH_VERTICAL_PARITY'] = str(vertical)
                env['IITM_MESH_WAVE_SCALE'] = '1' if meta.get('scaled_waves') else '0'
                file = block_path(folder, s, p,vertical)
                block_files.append(file)
                before=0
                if file.exists():
                    with file.open('rb') as f:f.readline();before=int(f.readline())
                # The worker validates the checkpoint header and file length also on a complete block.
                needed = 16 * len(ms) ** 2 + 512
                if (not file.exists() or file.stat().st_size < needed - 512) and shutil.disk_usage(
                    folder
                ).free < needed:
                    raise OSError("insufficient free disk for OBJ block")
                write(
                    root / "status.json",
                    dict(stage="layers", grid=case, sector=s, parity=p,vertical_parity=vertical,
                         device=actual_backend,requested_device=backend,
                         linear_solver='FP32 LU with FP64 refinement, residual <=1e-12' if actual_backend=='cuda' and os.environ.get('IITM_CUDA_IRS') else 'FP64 LU',
                         convergence_quantity=options.get('convergence_quantity','mueller-and-ldr')),
                )
                cmd = [
                    bin_dir / f"iitm_mesh_{actual_backend}",
                    surface,
                    args.ka,
                    args.index,
                    *case,
                    meta["cyclic"],
                    s,
                    p,
                    actual_backend,
                    file,
                    args.checkpoint_every,
                    meta["sha256"],
                ]
                try:
                    worker.run(cmd,env)
                except subprocess.CalledProcessError:
                    if actual_backend!='cuda' or os.environ.get('IITM_MESH_GPU_CPU_FALLBACK')!='1':raise
                    print('CUDA block failed; resuming its last verified checkpoint on CPU',flush=True)
                    worker.__exit__(None,None,None)
                    cmd[0]=bin_dir/'iitm_mesh_cpu';cmd[10]='cpu'
                    subprocess.run(list(map(str,cmd)),check=True,env=env)
                    actual_backend='cpu_fallback'
                with (root/'solver_execution.jsonl').open('a') as execution:
                    print(json.dumps(dict(grid=case,sector=s,parity=p,vertical=vertical,
                        device=actual_backend,start_layer=before,
                        fp64_residual_tolerance=1e-12 if actual_backend=='cuda' and os.environ.get('IITM_CUDA_IRS') else None,
                        GPU_material_assembly=actual_backend=='cuda' and bool(os.environ.get('IITM_MESH_GPU_ASSEMBLY')),
                        persistent_cuda_worker=persistent)),file=execution)
                case_new_layers+=nr-before
            new_layer_updates+=case_new_layers
            dest = folder
            if args.matrix_only:
                continue
            angles = np.linspace(0, 180, 1801)
            outputs=[folder/name for name in ['summary.json','mueller.csv','mueller.npz']]
            cached=all(p.is_file() for p in outputs)
            if cached:
                saved=json.loads(outputs[0].read_text())
                cached=(saved['case']==list(case) and saved['index']==args.index and
                        saved.get('wavelength_um',identity['wavelength'])==args.wavelength and
                        min(p.stat().st_mtime_ns for p in outputs)>=max(p.stat().st_mtime_ns for p in block_files))
            if cached:
                reused_average_count+=1
            else:
                diag = {}
                power = average(folder, args.wavelength, bin_dir / "compact_so3", threads, angles, diag)
                write(folder / "summary.json", dict(case=case, index=args.index, csca_um2=power, **diag))
            with np.load(folder / "mueller.npz") as f:
                curr = f["mueller_um2_per_sr"]
                if curr.shape!=(1801,4,4) or not np.array_equal(f['theta_deg'],angles):
                    raise ValueError('incompatible cached averaging angles')
            if previous is not None:

                def six(m):
                    return np.column_stack(
                        [angles, m[:, 0, 0], m[:, 0, 1], m[:, 1, 1], m[:, 2, 2], m[:, 2, 3], m[:, 3, 3]]
                    )

                delta = difference(six(previous), six(curr))
                ldr = delta["relative_LDR_180"]
                measurement=measured_mesh_change(previous,curr,ldr,options)
                ok=measurement['passed']
                streak = streak + 1 if ok else 0
                comparisons.append(
                    dict(grid=case,reused_average=cached,new_layer_updates=case_new_layers,**measurement)
                )
                if automatic and streak >= options["successive"] and level>=finest_cached:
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
            convergence_quantity=options.get('convergence_quantity','mueller-and-ldr'),
            matrix_tolerance_percent=options['percent'],ldr_tolerance_percent=options['ldr_percent'],
            successive_refinements_required=options['successive'],
            matrix_converged=len(comparisons)>=options['successive'] and all(c['matrix_passed'] for c in comparisons[-options['successive']:]),
            ldr_converged=len(comparisons)>=options['successive'] and all(c['ldr_passed'] for c in comparisons[-options['successive']:]),
            new_layer_updates=new_layer_updates,reused_average_count=reused_average_count,
            convergence_scope='Measured grid changes of all 16 elements divided by fine-grid M11 at each angle; '
                +('LDR diagnostic only' if options.get('convergence_quantity')=='mueller' else 'LDR also required')
                +'; no rigorous absolute-error guarantee',
        )
        write(root / "status.json", status)
        print(json.dumps(status))
        return 0 if stage != "convergence_open" else 2
