"""Grid selection and measured convergence of orientation-averaged IITM results."""
import math
from pathlib import Path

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


def so3_ram(L, native=False, single_incident=False, vertical_pairs=False):
    n=L*(L+2)
    counts=mode_counts(L)
    # sum of same-residue pairs is the number of packed degree elements.
    q=2*L+3
    input_bytes = 0 if native else 64*n*max(counts)
    bytes_per_pair = 32 if native and single_incident else 64
    pairs = sum(c*c for c in counts)
    if vertical_pairs:
        if not native:
            raise ValueError("Vertical pairing requires native blocks")
        # Only v = m_out - m_in >= 0 is stored. The unpaired diagonal
        # has L modes for m=0 and L-|m|+1 for each nonzero m.
        same_m = L*L + 2*sum(j*j for j in range(1, L+1))
        pairs = (pairs+same_m)//2
    # D6h reconstructs the first diagonal helicity block from the second.
    dm = 128 if single_incident and vertical_pairs else 192
    return (input_bytes+bytes_per_pair*pairs+dm*L**2*q
            +4096*L*q + 8*(2*L+1)*(2*(2*L//6)+1)*L + 1*GIB)


def restricted_ram(L, mcap):
    # C6v pair batches in so3_average.f90. Cauchy-Schwarz bounds the
    # number of degree pairs for any v by that for v = 0.
    mcap = min(mcap, L)
    same_m = L*L + 2*sum((L-m+1)**2 for m in range(1, mcap+1))
    pairs = min(8, 1 + 2*mcap//6)*same_m
    q = 2*L+3
    return (64*pairs + 192*L**2*q + 4096*L*q
            + 8*(2*L+1)*(2*(2*L//6)+1)*L + 2*GIB)


def available_ram():
    info = Path('/proc/meminfo')
    if not info.exists():
        return 0
    return int(next(line.split()[1] for line in info.read_text().splitlines()
                    if line.startswith('MemAvailable:'))) * 1024


def worker_ram(L, ntheta, layer_rule="radial"):
    modes = max(mode_counts(L))
    if layer_rule == "face-normal":
        # Angular components include tangential, radial and one auxiliary monopole.
        k = 2*modes + 1
        matrices = 3*k*k + 3*k*modes + 3*modes*modes
        return 16*matrices + 96*modes*max(ntheta, 12*L+96, 256) + GIB//2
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



def accuracy_flags(parser):
    group = parser.add_argument_group("adaptive grid and convergence")
    group.add_argument("-e", "--accuracy", type=float, metavar="PERCENT",
                       help="maximum change of Mueller elements and backscatter LDR (default 1%%)")
    group.add_argument("--strict", action="store_true", help="require two consecutive passing refinements")
    group.add_argument("--ldr-percent", type=float, help="optionally tighten the relative backscatter LDR tolerance")
    group.add_argument('--convergence-quantity',choices=('mueller-and-ldr','mueller'),
                       default='mueller-and-ldr',
                       help='stop on Mueller changes plus LDR, or retain LDR as a separate diagnostic')
    group.add_argument("--min-grid", nargs=3, type=int, metavar=("L", "NR", "NTHETA"),
                       help="lower bounds on the automatically selected initial grid")
    group.add_argument("--max-grids", type=int, help="stop with an open convergence status at this many grids")


def accuracy_options(parser, args):
    percent = 1. if args.accuracy is None else args.accuracy
    ldr = percent if args.ldr_percent is None else args.ldr_percent
    if not (math.isfinite(percent) and math.isfinite(ldr) and 0 < ldr <= percent):
        parser.error("accuracy must be positive and finite; --ldr-percent must lie in (0, accuracy]")
    if args.max_grids is not None and args.max_grids < 2 + int(args.strict):
        parser.error("--max-grids must allow two grids (three with --strict)")
    if args.min_grid:
        l, r, t = args.min_grid
        if not (1 <= l <= 256 and r > 0 and t >= 2 and t % 2 == 0):
            parser.error("--min-grid requires 1 <= L <= 256, NR > 0 and even NTHETA >= 2")
    return dict(percent=percent, ldr_percent=ldr, successive=1+int(args.strict),
                min_grid=args.min_grid, max_grids=args.max_grids,
                convergence_quantity=getattr(args,'convergence_quantity','mueller-and-ldr'))


def adaptive_grids(ka, options):
    """Continue past the calibrated SciIce grids, raising all three resolutions."""
    if ka > 256/1.76:
        return
    seeds = grids(ka)
    floor = options["min_grid"] or (1, 1, 2)
    case = tuple(max(x, y) for x, y in zip(seeds[0], floor))
    count = 0
    while case[0] <= 256:
        yield case
        count += 1
        if case[0] == 256 or count == options["max_grids"]:
            break
        l, r, t = case
        grown = (math.ceil(1.10*l), math.ceil(1.25*r), 2*math.ceil(1.25*t/2))
        seed = seeds[count] if count < len(seeds) else grown
        case = tuple(x if x > y else z for x, y, z in zip(seed, case, grown))
        case = (min(case[0], 256), *case[1:])


def passes(comparison, options):
    ldr = comparison["relative_LDR_180"]
    matrix=100*max(comparison['max_diff_over_reference_M11'])<=options['percent']
    return matrix and (options.get('convergence_quantity')=='mueller' or
                      (ldr is not None and 100*ldr<=options['ldr_percent']))
