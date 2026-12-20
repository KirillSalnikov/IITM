"""Resumable logarithmic size sweep for a prism or an imported OBJ particle."""
from material import passive_index, is_absorbing, layer_flags, check_layer_rule
import argparse
from concurrent.futures import Future, ThreadPoolExecutor
import csv
import fcntl
import json
import math
from pathlib import Path
import shutil
import time
import threading
from types import SimpleNamespace

import numpy as np
from refinement import (GIB, grids, mode_counts, so3_ram, available_ram, worker_ram, cpu_workers,
                        accuracy_flags, accuracy_options, adaptive_grids, passes, batch_flag, apply_batch_flag)
from average import supports_native_blocks, supports_d6h_pairs
from run import bin_dir, bore_order_limit, converged, difference, run_case, write

WAVELENGTH = 0.532
ASPECT = 1.6495721976846451
INDEX = 1.3116



def starting_grids(cases, last_sizes, coarse_started, average_gib, native=False, root=None, paired=False):
    """Start at the middle grid when both preceding sizes required their finest grid.

    A successful middle/fine pair is sufficient evidence to try it again.
    The new size still has to pass its own full Mueller and LDR comparison.
    """
    if len(cases) != 3 or coarse_started or len(last_sizes) < 2:
        return cases
    last_order = cases[-1][0]
    if last_order > 256 or so3_ram(last_order, native, paired, paired) > average_gib * GIB:
        return cases
    for row in last_sizes[-2:]:
        if (row.get('state') not in ('average_checked_1pct', 'average_computed_refinement_open')
                or row.get('max_mueller_delta_pct') is None or row.get('relative_LDR_delta_pct') is None
                or len(grids(row['ka_eq'])) != 3 or row.get('L') != grids(row['ka_eq'])[-1][0]):
            return cases
        if row['state'] == 'average_checked_1pct':
            first = 'L{}-r{}-t{}'.format(*grids(row['ka_eq'])[0])
            if root is None or not (root/f"node-{row['node']:03d}"/first/'series_average.json').is_file():
                return cases
    return cases[1:]


def physical(r, wavelength=WAVELENGTH, aspect=ASPECT):
    x=2*math.pi*r/wavelength
    flat=r*(4*math.pi/(3*(math.sqrt(3)/2)*aspect))**(1/3)
    return dict(radius_eq_um=r,ka_eq=x,height_um=aspect*flat,flat_to_flat_um=flat)


def append_result_index(root, nodes):
    fields=['node','radius_eq_um','ka_eq','height_um','flat_to_flat_um','state','L',
            'nr','ntheta','max_mueller_delta_pct','relative_LDR_delta_pct','output']
    temp=root/'sizes.csv.tmp'
    with temp.open('w') as stream:
        writer=csv.DictWriter(stream,fieldnames=fields,extrasaction='ignore')
        writer.writeheader()
        for row in nodes:
            writer.writerow(row)
    temp.replace(root/'sizes.csv')


def read_json(path):
    return json.loads(path.read_text())


def remove_check_blocks(old_dir):
    # These are intermediate quadrature grids owned by this series. Keep their Mueller files.
    for s in range(4):
        for p in (0,1):
            (old_dir/f's{s}p{p}.bin').unlink(missing_ok=True)


def save_average(case_dir, case, data):
    if data.shape != (1801, 7) or not np.isfinite(data).all() or np.min(data[:,1]) <= 0:
        raise ValueError(f'invalid Mueller matrix {case_dir}')
    write(case_dir/'series_average.json', dict(case=case))


def run_node(root, row, qualified, args, last_sizes):
    folder = root/f"node-{row['node']:03d}"
    folder.mkdir(exist_ok=True)
    with (folder/'run.lock').open('a+') as lock, ThreadPoolExecutor(max_workers=1) as average_pool:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        run_node_grids(root, row, qualified, args, last_sizes, folder, average_pool)


def run_node_grids(root, row, qualified, args, last_sizes, folder, average_pool):
    paired = getattr(args, "d6h_pairs", False)
    def mean_ram(order):
        return so3_ram(order, args.native_blocks, single_incident=paired, vertical_pairs=paired)

    identity=folder/'physical.json'
    physical_params={k:row[k] for k in ('radius_eq_um','ka_eq','height_um','flat_to_flat_um')}
    if identity.exists() and read_json(identity)!=physical_params:
        raise ValueError(f'physical parameters changed for {folder}')
    write(identity,physical_params)
    x=row['ka_eq']
    # Avoid mixed-precision evaluation of very high evanescent modes at small x.
    lane='cpu' if x<3 else 'gpu'
    device='cpu' if lane=='cpu' else ('hybrid' if x<=95 else 'cuda')
    policy = getattr(args, "accuracy_policy", None)
    if getattr(args, 'device', None) not in (None, 'auto'):
        device = args.device
    elif policy and x > 95:
        device = 'hybrid'
    opts=SimpleNamespace(ka=x,layer_rule=getattr(args,"layer_rule","radial"),index=getattr(args,'index',INDEX),aspect=getattr(args,'aspect',ASPECT),
                         wavelength=getattr(args,'wavelength',WAVELENGTH),
                         device=device,threads=4,total_threads=getattr(args,'total_threads',None) or (8 if lane=='cpu' else 16),
                         gpu_host_threads=4,fast_layers=not getattr(args,"fp64",False),chunk=32 if x<95 else 64,
                         checkpoint_every=8 if x<95 else 32,matrix_only=False)
    previous=None
    prev_dir=None
    err=None
    if policy:
        cases = list(adaptive_grids(x, policy))
        row.update(accuracy=policy, comparisons=[], state="average_computed_refinement_open", reason="angular_order_limit")
    else:
        cases = grids(x)
        first = folder / 'L{}-r{}-t{}'.format(*cases[0])
        cases = starting_grids(cases, last_sizes, first.exists(), args.average_gib, args.native_blocks, root, paired)
    streak = 0
    for level, case in enumerate(cases):
        L,nr,nt=case
        if L>368:
            break
        opts.cpu_workers=cpu_workers(device, x, L, nt)
        # A mirror block has two smaller charts. Amortize conversion back to T
        # and disk writes while unsplit blocks keep the GPU busy.
        opts.mirror_packet_layers = min(32,opts.chunk) if (
            opts.fast_layers and device == 'hybrid' and 75 <= x <= 95 and L >= 150) else 0
        if opts.layer_rule == "face-normal":
            ram = available_ram()
            per_worker = worker_ram(L,nt,opts.layer_rule)
            host_gpu_worker = int(device == "hybrid")
            if ram and ram < (1+host_gpu_worker)*per_worker:
                row["reason"] = "worker_memory_limit"
                break
            if ram:
                opts.cpu_workers = min(opts.cpu_workers, ram//per_worker-host_gpu_worker)
        matrix_only = L>256 or mean_ram(L)>args.average_gib*GIB
        if policy and matrix_only:
            row['reason'] = 'average_memory_limit' if L <= 256 else 'angular_order_limit'
            break
        if L>256 and args.fp64:
            row['reason']='angular_order_limit'
            break
        if matrix_only and previous is not None:
            break
        opts.matrix_only=matrix_only
        case_dir=folder/f'L{L}-r{nr}-t{nt}'
        cache=case_dir/'series_average.json'
        if cache.exists():
            data=np.loadtxt(case_dir/'mueller.csv',delimiter=',',skiprows=1)
            if data.shape!=(1801,7) or not np.isfinite(data).all():
                raise ValueError(f'invalid completed average {case_dir}')
        else:
            counts=mode_counts(L)
            matrix_bytes=32*sum(c*c for c in counts[:4])
            packed_bytes=0 if args.native_blocks else 64*max(counts)*L*(L+2)
            existing=sum(f.stat().st_size for f in case_dir.glob('*.bin'))
            scratch=16*max(counts)**2 * (1 if device=='cuda' else opts.cpu_workers+int(device=='hybrid'))
            required=max(0,matrix_bytes-existing)+max(scratch,0 if matrix_only else packed_bytes)
            free_disk = shutil.disk_usage(root).free
            # Reserve both generations of the largest two-panel FP64 standing
            # checkpoint per CPU worker, in addition to the portable files.
            n = max(counts)
            native_scratch = 2 * opts.cpu_workers * (8*n*(1 + 4*n) + 512)
            opts.standing_packet_layers = 32 if (75 <= x <= 95 and opts.cpu_workers == 2 and
                                                 free_disk >= required + native_scratch) else 0
            if required>free_disk:
                raise OSError(f'insufficient disk for node {row["node"]}, grid {case}: {required/GIB:.1f} GiB needed')
            report_lane = 'series' if getattr(args, 'total_threads', None) or getattr(args, 'device', 'auto') != 'auto' else lane
            write(root/f'current_{report_lane}.json',dict(node=row['node'],**physical_params,case=case,device=device,
                                           matrix_only=matrix_only,started=time.strftime('%F %T %z')))
            # The second grid is mandatory for a convergence estimate. Its layers can
            # start while the first grid is being averaged. Further grids are conditional.
            background = None
            if (level == 0 and len(cases) > 1 and L >= 120 and device == 'hybrid' and args.native_blocks
                    and not matrix_only):
                next_L, _, next_nt = cases[1]
                next_workers = cpu_workers(device, x, next_L, next_nt)
                if (next_L <= 256 and mean_ram(next_L) <= args.average_gib*GIB
                        and mean_ram(L) + (1+next_workers)*worker_ram(next_L, next_nt, opts.layer_rule) < available_ram()):
                    background = average_pool
            pending = previous if isinstance(previous, Future) else None
            data=run_case(list(case),SimpleNamespace(**vars(opts)),folder,qualified,background,pending)
            if not matrix_only and not isinstance(data, Future):
                save_average(case_dir, case, data)
        if isinstance(previous, Future):
            previous = previous.result()
            save_average(prev_dir, cases[level-1], previous)
        if previous is not None:
            err=difference(previous,data)
            if prev_dir!=case_dir:
                remove_check_blocks(prev_dir)
        row.update(L=L,nr=nr,ntheta=nt,output=str(case_dir.relative_to(root)))
        if matrix_only:
            row['state']='matrix_complete_average_pending'
            break
        previous,prev_dir=data,case_dir
        if err is not None:
            ldr = err['relative_LDR_180']
            row.update(max_mueller_delta_pct=100*max(err['max_diff_over_reference_M11']),
                       relative_LDR_delta_pct=100*ldr if ldr is not None else None)
            if policy:
                row["comparisons"].append(dict(grid=case, **err))
            passed = passes(err, policy) if policy else converged(err)
            streak = streak + 1 if passed else 0
            if streak >= (policy['successive'] if policy else 1):
                row['state'] = 'average_converged' if policy else 'average_checked_1pct'
                if policy:
                    row.update(reason='tolerance_met', passed_comparisons=streak)
                break
        if policy:
            row['passed_comparisons'] = streak
            if level + 1 == policy['max_grids']:
                row['reason'] = 'grid_count_limit'
        row['state']='average_computed_refinement_open'
    if policy and row.get('output'):
        # A previous sweep may have discarded this grid's blocks after refinement.
        # Publish an output directory that still contains the selected T matrix.
        selected = root / row['output']
        if any(not (selected/f's{s}p{p}.bin').exists() for s in range(4) for p in (0,1)):
            run_case((row['L'], row['nr'], row['ntheta']), opts, folder, qualified)
    write(folder/'result.json',row)


def obj_series(root, args, geometry, policy, max_radius):
    from run import main as solve
    nodes = [dict(node=i,radius_eq_um=float(r),ka_eq=2*math.pi*r/args.wavelength,state="queued")
             for i,r in enumerate(np.geomspace(args.radius_min,max_radius,args.count),1)]
    shape_args = (["--shape", str(args.shape), "--symmetry", args.symmetry] if args.shape else
                  ["--cavity-mu", str(args.cavity_mu), "--aspect", str(args.aspect)] if args.cavity_mu else
                  ["--bore", str(args.bore), "--aspect", str(args.aspect)])
    common = [*shape_args, "--auto",
              "-n",str(args.index),"-w",str(args.wavelength),"-d",args.device,
              "-e",str(policy["percent"]),"--ldr-percent",str(policy["ldr_percent"]),
              "--average-gib",str(args.average_gib)]
    common.extend(["--layer-rule",args.layer_rule])
    if args.strict: common.append("--strict")
    if args.convergence_quantity != "mueller-and-ldr":
        common.extend(["--convergence-quantity", args.convergence_quantity])
    if args.fp64: common.append("--fp64")
    if args.total_threads: common.extend(["-j",str(args.total_threads)])
    if args.min_grid: common.extend(["--min-grid",*map(str,args.min_grid)])
    if args.max_grids: common.extend(["--max-grids",str(args.max_grids)])
    append_result_index(root,nodes)
    for row in nodes:
        folder=root/f"node-{row['node']:03d}"
        result=folder/"result.json"
        if result.exists():
            saved=read_json(result)
            if saved.get("accuracy")==policy and saved.get("state")=="average_converged":
                dest=root/saved["output"]
                if (dest/"mueller.npz").exists() and (dest/"mueller.csv").exists():
                    if geometry[2]["backend"]=="mesh":
                        from mesh_run import layouts, block_path
                        expected=[block_path(dest,s,p) for s,p,_ in layouts(saved["L"],geometry[2])]
                    else:
                        expected=[dest/f"s{s}p{p}.bin" for s in range(4) for p in (0,1)]
                    if all(file.is_file() for file in expected):
                        row.update(saved)
                        append_result_index(root,nodes)
                        continue
        solve([*common,"-k",str(row["ka_eq"]),"-o",str(folder)],prepared_geometry=geometry)
        status=read_json(folder/"status.json")
        row.update(accuracy=policy,state="average_converged" if status["stage"]=="converged" else "average_computed_refinement_open", reason=status["reason"])
        if status["output"]:
            dest=folder/status["output"]
            row["output"]=str(dest.relative_to(root))
            row["L"],row["nr"],row["ntheta"]=read_json(dest/"summary.json")["case"]
        if status["comparisons"]:
            last=status["comparisons"][-1]
            row["max_mueller_delta_pct"]=(last["max_16_over_M11_pct"] if "max_16_over_M11_pct" in last else 100*max(last["max_diff_over_reference_M11"]))
            if last["relative_LDR_180"] is not None:
                row["relative_LDR_delta_pct"]=100*last["relative_LDR_180"]
        write(result,row)
        append_result_index(root,nodes)
    return 0 if all(row["state"]=="average_converged" for row in nodes) else 2


def main(argv=None, auto_default=False):
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('out', nargs='?', type=Path)
    parser.add_argument('-o','--output',type=Path)
    parser.add_argument('--auto', action='store_true', help='refine each size to the requested accuracy')
    accuracy_flags(parser)
    parser.add_argument('-n','--index',type=passive_index,default=INDEX,help='passive index, e.g. 1.3116+10i')
    parser.add_argument('-w','--wavelength',type=float,default=WAVELENGTH,help='vacuum wavelength in micrometres')
    from mesh_run import prepare, shape_flags
    shape_flags(parser, ASPECT)
    parser.add_argument('-d','--device',choices=('auto','cpu','hybrid','cuda'),default='auto')
    parser.add_argument('-j','--total-threads',type=int,help='CPU thread budget; process sizes sequentially')
    parser.add_argument('--fp64',action='store_true',help='use full FP64 for layer solves')
    parser.add_argument('--radius-min',type=float,default=.02)
    upper=parser.add_mutually_exclusive_group(required=True)
    upper.add_argument('--radius-max',type=float)
    upper.add_argument('--keq-max',type=float)
    parser.add_argument('-N','--count',type=int,default=200)
    parser.add_argument('--average-gib',type=float,default=46)
    layer_flags(parser)
    batch_flag(parser)
    args=parser.parse_args(argv)
    apply_batch_flag(parser, args)
    if bool(args.out) == bool(args.output):
        parser.error("supply one output directory with -o DIR or a positional path")
    args.out = args.output or args.out
    geometry = prepare(args, parser)
    check_layer_rule(parser,args,geometry)
    limit = 256
    if geometry and (geometry[2].get("bore") or geometry[2].get("cavity_mu")) and geometry[2]["backend"] == "analytic_hex":
        limit = bore_order_limit(args)
    policy = accuracy_options(parser, args, geometry, order_limit=limit)
    adaptive = auto_default or args.auto or args.fp64 or any((args.accuracy is not None, args.strict,
               args.ldr_percent is not None, args.max_grids is not None, args.min_grid))
    args.fp64 = args.fp64 or is_absorbing(args.index)
    args.accuracy_policy = policy if adaptive else None
    if not math.isfinite(args.average_gib) or args.average_gib <= 0:
        parser.error("--average-gib must be positive and finite")
    if adaptive and available_ram():
        args.average_gib = min(args.average_gib, available_ram()/GIB)
    if not all(math.isfinite(v) and v > 0 for v in (args.wavelength,args.aspect)):
        parser.error("physical parameters must be positive and finite")
    if adaptive and args.index == 1:
        parser.error("relative convergence is undefined at zero scattering")
    if args.total_threads is not None and args.total_threads < 1:
        parser.error("thread budget must be positive")
    args.native_blocks = supports_native_blocks(bin_dir / "compact_so3")
    args.d6h_pairs = args.native_blocks and supports_d6h_pairs(bin_dir / "compact_so3")
    max_radius=args.radius_max if args.radius_max is not None else args.keq_max*args.wavelength/(2*math.pi)
    if not math.isfinite(max_radius) or not 0<args.radius_min<max_radius or args.count<2:
        parser.error('invalid size span or node count')
    root=args.out.resolve()
    root.mkdir(exist_ok=True,parents=True)
    with (root/'series.lock').open('a+') as lock:
        fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
        config=dict(radius_min_um=args.radius_min,radius_max_um=max_radius,count=args.count,
                    index=args.index,wavelength_um=args.wavelength,aspect=args.aspect,spacing='geometric')
        if geometry:
            config["shape"] = geometry[2]
            config.pop("aspect")
        if args.layer_rule != 'radial':
            config['layer_rule'] = args.layer_rule
        if args.fp64:
            config['precision'] = 'fp64'
        if (root/'settings.json').exists() and read_json(root/'settings.json')!=config:
            raise ValueError('incompatible series settings at output path')
        if geometry and not (root/'settings.json').exists() and any(root.glob('node-*')):
            parser.error("unidentified previous series at output path")
        write(root/'settings.json',config)
        if geometry:
            return obj_series(root,args,geometry,policy,max_radius)
        nodes=[]
        for i,r in enumerate(np.geomspace(args.radius_min,max_radius,args.count),1):
            row=dict(node=i,**physical(float(r),args.wavelength,args.aspect),state='queued')
            if grids(row['ka_eq'])[0][0] > (256 if adaptive else 368):
                row['state']='requires_higher_order'
            result=root/f'node-{i:03d}'/'result.json'
            if result.exists():
                saved = read_json(result)
                if saved.get('accuracy') == args.accuracy_policy:
                    if not adaptive:
                        row.update(saved)
                    elif saved.get('state') == 'average_converged' and saved.get('output'):
                        dest = root / saved['output']
                        files = ['mueller.csv', 'mueller.npz', *(f's{s}p{p}.bin' for s in range(4) for p in (0,1))]
                        if all((dest / name).is_file() for name in files):
                            row.update(saved)
            nodes.append(row)
        append_result_index(root,nodes)
        index_lock=threading.Lock()
        def work_lane(lane, indices):
            qualified=[]
            for idx in indices:
                row=nodes[idx].copy()
                if row['state']!='queued':
                    continue
                try:
                    run_node(root,row,qualified,args,nodes[max(0,idx-2):idx])
                except Exception as exc:
                    write(root/f'error_{lane}.json',dict(node=row['node'],error=repr(exc)))
                    raise
                with index_lock:
                    nodes[idx]=row
                    append_result_index(root,nodes)
                print(f"{row['node']}/{args.count} ka_eq={row['ka_eq']:.9g} {row['state']}",flush=True)
            write(root/f'current_{lane}.json',dict(stage='all_supported_nodes_processed'))
        if args.total_threads or args.device != 'auto':
            write(root/'current.json',dict(stage='running',execution='sequential_sizes',progress='current_series.json'))
            work_lane('series',range(len(nodes)))
        else:
            write(root/'current.json',dict(stage='running',cpu='current_cpu.json',gpu='current_gpu.json'))
            with ThreadPoolExecutor(max_workers=2) as pool:
                jobs=[pool.submit(work_lane,lane,[i for i,n in enumerate(nodes)
                          if (n['ka_eq']<3)==(lane=='cpu')]) for lane in ('cpu','gpu')]
                for job in jobs:
                    job.result()
        counts={key:sum(n['state']==key for n in nodes) for key in sorted({n['state'] for n in nodes})}
        write(root/'current.json',dict(stage='all_supported_nodes_processed',counts=counts,
                                       accuracy=args.accuracy_policy))
        if adaptive:
            print(f"{root/'sizes.csv'}  {counts}")
            return 0 if all(row['state']=='average_converged' for row in nodes) else 2

if __name__=='__main__':
    raise SystemExit(main())
