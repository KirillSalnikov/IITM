"""Resumable logarithmic size sweep for the fixed SciIce column."""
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
from average import supports_native_blocks
from run import bin_dir, converged, difference, run_case, write

WAVELENGTH = 0.532
ASPECT = 1.6495721976846451
INDEX = 1.3116
GIB = 1024**3


def grids(x):
    # The small-size sequence resolves the weak backscatter LDR of a faceted body.
    # At larger x, scale shells and angular abscissae independently from the ka=80 run.
    sizes = ((1.76, 56, 9.6, 184, 9.6, 384),
             (1.84, 64, 12., 208, 11.2, 432),
             (2.03, 72, 15., 240, 14., 480))
    result = []
    for order, min_l, rad, min_r, theta, min_t in sizes:
        if x < .55 and min_l > 64:
            break
        result.append((max(min_l,math.ceil(order*x)), max(min_r,math.ceil(rad*x)),
                       2*math.ceil(max(min_t,theta*x)/2)))
    return result


def mode_counts(L):
    return [sum((l-s)//6-(-l-1-s)//6 for l in range(1,L+1)) for s in range(6)]


def so3_ram(L, native=False):
    n=L*(L+2)
    counts=mode_counts(L)
    # sum of same-residue pairs is the number of packed degree elements.
    q=2*L+3
    input_bytes = 0 if native else 64*n*max(counts)
    return (input_bytes+64*sum(c*c for c in counts)+192*L**2*q
            +4096*L*q + 8*(2*L+1)*(2*(2*L//6)+1)*L + 1*GIB)


def starting_grids(cases, last_sizes, coarse_started, average_gib, native=False):
    """Start finer when two successive sizes failed to converge on their finest grid pair."""
    if len(cases) != 3 or coarse_started or len(last_sizes) < 2:
        return cases
    last_order = cases[-1][0]
    if last_order > 256 or so3_ram(last_order, native) > average_gib * GIB:
        return cases
    for row in last_sizes[-2:]:
        if (row.get('state') != 'average_computed_refinement_open'
                or row.get('max_mueller_delta_pct') is None or row.get('relative_LDR_delta_pct') is None
                or len(grids(row['ka_eq'])) != 3 or row.get('L') != grids(row['ka_eq'])[-1][0]):
            return cases
    return cases[1:]


def available_ram():
    info = Path('/proc/meminfo')
    if not info.exists():
        return 0
    return int(next(line.split()[1] for line in info.read_text().splitlines()
                    if line.startswith('MemAvailable:'))) * 1024


def worker_ram(L, ntheta):
    modes = max(mode_counts(L))
    return 128*modes**2 + 24*modes*ntheta + GIB//2


def cpu_workers(device, x, L, ntheta):
    if device == 'cpu':
        return 2
    if device == 'cuda':
        return 1
    if x < 75:
        return 3
    # Reserve room for two dense CPU blocks and their concurrent CUDA host worker.
    return 2 if available_ram() >= 3*worker_ram(L, ntheta) else 1


def physical(r):
    x=2*math.pi*r/WAVELENGTH
    flat=r*(4*math.pi/(3*(math.sqrt(3)/2)*ASPECT))**(1/3)
    return dict(radius_eq_um=r,ka_eq=x,height_um=ASPECT*flat,flat_to_flat_um=flat)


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
    identity=folder/'physical.json'
    physical_params={k:row[k] for k in ('radius_eq_um','ka_eq','height_um','flat_to_flat_um')}
    if identity.exists() and read_json(identity)!=physical_params:
        raise ValueError(f'physical parameters changed for {folder}')
    write(identity,physical_params)
    x=row['ka_eq']
    # Avoid mixed-precision evaluation of very high evanescent modes at small x.
    lane='cpu' if x<3 else 'gpu'
    device='cpu' if lane=='cpu' else ('hybrid' if x<=95 else 'cuda')
    opts=SimpleNamespace(ka=x,index=INDEX,aspect=ASPECT,wavelength=WAVELENGTH,
                         device=device,threads=4,total_threads=8 if lane=='cpu' else 16,
                         gpu_host_threads=4,fast_layers=True,chunk=32 if x<95 else 64,
                         checkpoint_every=8 if x<95 else 32,matrix_only=False)
    previous=None
    prev_dir=None
    err=None
    cases = grids(x)
    first = folder / 'L{}-r{}-t{}'.format(*cases[0])
    cases = starting_grids(cases, last_sizes, first.exists(), args.average_gib, args.native_blocks)
    for level, case in enumerate(cases):
        L,nr,nt=case
        if L>368:
            break
        opts.cpu_workers=cpu_workers(device, x, L, nt)
        matrix_only = L>256 or so3_ram(L, args.native_blocks)>args.average_gib*GIB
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
            if required>shutil.disk_usage(root).free:
                raise OSError(f'insufficient disk for node {row["node"]}, grid {case}: {required/GIB:.1f} GiB needed')
            write(root/f'current_{lane}.json',dict(node=row['node'],**physical_params,case=case,device=device,
                                           matrix_only=matrix_only,started=time.strftime('%F %T %z')))
            # The second grid is mandatory for a convergence estimate. Its layers can
            # start while the first grid is being averaged. Further grids are conditional.
            background = None
            if (level == 0 and len(cases) > 1 and L >= 120 and device == 'hybrid' and args.native_blocks
                    and not matrix_only):
                next_L, _, next_nt = cases[1]
                next_workers = cpu_workers(device, x, next_L, next_nt)
                if (next_L <= 256 and so3_ram(next_L, True) <= args.average_gib*GIB
                        and so3_ram(L, True) + (1+next_workers)*worker_ram(next_L, next_nt) < available_ram()):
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
            row.update(max_mueller_delta_pct=100*max(err['max_diff_over_reference_M11']),
                       relative_LDR_delta_pct=100*err['relative_LDR_180'])
            if converged(err):
                row['state']='average_checked_1pct'
                break
        row['state']='average_computed_refinement_open'
    write(folder/'result.json',row)


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('out',type=Path)
    parser.add_argument('--radius-min',type=float,default=.02)
    upper=parser.add_mutually_exclusive_group(required=True)
    upper.add_argument('--radius-max',type=float)
    upper.add_argument('--keq-max',type=float)
    parser.add_argument('--count',type=int,default=200)
    parser.add_argument('--average-gib',type=float,default=46)
    args=parser.parse_args()
    args.native_blocks = supports_native_blocks(bin_dir / "compact_so3")
    max_radius=args.radius_max if args.radius_max is not None else args.keq_max*WAVELENGTH/(2*math.pi)
    if not 0<args.radius_min<max_radius or args.count<2:
        parser.error('invalid size span or node count')
    root=args.out.resolve()
    root.mkdir(exist_ok=True,parents=True)
    with (root/'series.lock').open('a+') as lock:
        fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
        config=dict(radius_min_um=args.radius_min,radius_max_um=max_radius,count=args.count,
                    index=INDEX,wavelength_um=WAVELENGTH,aspect=ASPECT,spacing='geometric')
        if (root/'settings.json').exists() and read_json(root/'settings.json')!=config:
            raise ValueError('incompatible series settings at output path')
        write(root/'settings.json',config)
        nodes=[]
        for i,r in enumerate(np.geomspace(args.radius_min,max_radius,args.count),1):
            row=dict(node=i,**physical(float(r)),state='queued')
            if grids(row['ka_eq'])[0][0]>368:
                row['state']='requires_higher_order'
            result=root/f'node-{i:03d}'/'result.json'
            if result.exists():
                row.update(read_json(result))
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
        write(root/'current.json',dict(stage='running',cpu='current_cpu.json',gpu='current_gpu.json'))
        with ThreadPoolExecutor(max_workers=2) as pool:
            jobs=[pool.submit(work_lane,lane,[i for i,n in enumerate(nodes)
                      if (n['ka_eq']<3)==(lane=='cpu')]) for lane in ('cpu','gpu')]
            for job in jobs:
                job.result()
        counts={key:sum(n['state']==key for n in nodes) for key in sorted({n['state'] for n in nodes})}
        write(root/'current.json',dict(stage='all_supported_nodes_processed',counts=counts))

if __name__=='__main__':
    main()
