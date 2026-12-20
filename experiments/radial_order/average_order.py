"""Contract radiating spherical modes from a completed native hexagonal T-matrix."""
import argparse
import os
import json
from pathlib import Path
import sys
import tempfile
import time

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
BIN = Path(os.environ.get("IITM_BIN_DIR", ROOT / "build"))
sys.path.insert(0, str(ROOT / "scripts"))
from refinement import apply_batch_flag, batch_flag, so3_batch
from average import average, bore_ratio, bullet_limit, check_native_order


def coarse_block(path, fine_header, size):
    """Match a complete N-layer frozen block to its 2N-layer counterpart."""
    with path.open("rb") as stream:
        header = stream.readline().split()
        done = int(stream.readline())
        offset = stream.tell()
    if (not (fine_header[0] == b"IITMHEX5" or fine_header[0].startswith((b"IITMBOR5_", b"IITMCAV5_"))) or done < 24 or len(header) != 10 or
            header[:5] != fine_header[:5] or header[6:] != fine_header[6:] or
            done != int(header[5]) or done * 2 != int(fine_header[5]) or
            path.stat().st_size != offset + 16 * size**2):
        raise ValueError(f"Expected matching complete nested N and 2N blocks at {path}")
    if not size:
        return None
    return np.memmap(path, np.complex128, "r", offset=offset, shape=(size, size), order="F")


def average_order(source, output, order, wavelength, threads, angles=None, *, resume_output=False, coarse=None, record_optics=False):
    source = source.resolve()
    if order < 1:
        raise ValueError("Positive contraction order required")
    if angles is None:
        angles = np.arange(181.)
    start = time.monotonic()
    output.mkdir(parents=True, exist_ok=resume_output)
    total = retained = 0.
    common = None
    with (source / "s0p0.bin").open("rb") as stream:
        tag = stream.readline().split()[0]
        cap = bullet_limit(tag.decode())
        both = bool(cap) or tag in (b"IITMBUL3", b"IITMBUL4")
    if not cap:
        check_native_order(order, BIN / "compact_so3", both=both)
    with tempfile.TemporaryDirectory(dir=output) as temp:
        scratch = Path(temp)
        for sector in range(4):
            for parity in range(1 if both else 2):
                name = f"s{sector}p{parity}.bin"
                path = source / name
                with path.open("rb") as stream:
                    header = stream.readline().split()
                    completed = stream.readline()
                    offset = stream.tell()
                if (len(header) != 10 or header[0] != tag or (not cap and bore_ratio(tag.decode()) is None and tag not in (b"IITMHEX2", b"IITMHEX3", b"IITMHEX4", b"IITMHEX5", b"IITMHEX6", b"IITMDRX3", b"IITMBUL3", b"IITMBUL4")) or
                        (common is not None and common != header[:7]) or
                        int(completed) != int(header[5]) or
                        tuple(map(int, header[7:9])) != (sector, parity)):
                    raise ValueError(f"Incomplete or inconsistent source {path}")
                common = header[:7]
                full_order, size = int(header[4]), int(header[-1])
                if order > full_order or path.stat().st_size != offset + 16 * size**2:
                    raise ValueError(f"Invalid order or matrix size in {path}")
                # Combine complex amplitudes before the quadratic SO(3) contraction.
                lower = coarse_block(coarse / name, header, size) if coarse is not None else None
                if order == full_order and coarse is None:
                    (scratch / name).symlink_to(path)
                    continue
                # Count the modes in the file's order. A degree prefix is contiguous.
                keep = sum((l-sector)//6 - (-l-1-sector)//6 for l in range(1, order+1))
                if cap:
                    from staged_column import restricted_count
                    keep = restricted_count(order, sector, cap)
                if both:
                    keep *= 2
                if keep > size:
                    raise ValueError(f"Invalid native mode count in {path}")
                header[4], header[-1] = str(order).encode(), str(keep).encode()
                with (scratch / name).open("wb") as stream:
                    stream.write(b" ".join(header) + b"\n" + completed)
                    if not size:
                        continue
                    matrix = np.memmap(path, np.complex128, "r", offset=offset,
                                       shape=(size, size), order="F")
                    multiplicity = 2 if sector in (1, 2) else 1
                    for j in range(0, size, 32):
                        tile = matrix[:, j:j+32]
                        if lower is not None:
                            tile = (4. * tile - lower[:, j:j+32]) / 3.
                            if not np.isfinite(tile).all():
                                raise ValueError(f"Nonfinite extrapolated coefficients in {path}")
                        total += multiplicity * (np.sum(tile.real**2) + np.sum(tile.imag**2))
                        if j < keep:
                            kept = tile[:keep, :keep-j]
                            retained += multiplicity * (np.sum(kept.real**2) + np.sum(kept.imag**2))
                            np.ascontiguousarray(kept.T).tofile(stream)
        diagnostics = {} if cap or record_optics else None
        csca = average(scratch, wavelength, BIN / "compact_so3", threads, angles, diagnostics)
        for filename in ("mueller.csv", "mueller.npz"):
            (scratch / filename).replace(output / filename)
    report = dict(contraction_order=order, source=str(source.resolve()),
                  omitted_power_fraction=(max(0., 1-retained/total) if total else 0.),
                  contraction_seconds=time.monotonic()-start)
    if not both:
        report["so3_batch"] = so3_batch(order) or "all"
    if cap or record_optics:
        # For lossless projected fields this difference measures closure,
        # including the truncated modes, not physical absorption.
        diagnostics["extinction_minus_scattering_um2"] = diagnostics.pop("absorption_um2")
        report.update(diagnostics)
        if cap:
            report["bullet_mmax"] = cap
        if record_optics:
            report["Csca"] = csca
    if coarse is not None:
        report.update(radial_extrapolation="(4*T(2N)-T(N))/3", coarse_source=str(coarse.resolve()))
    (output / "contraction.json").write_text(json.dumps(report, indent=2))
    return report

def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("source", type=Path, help="Directory with four C6v or eight mirror-parity native blocks")
    parser.add_argument("--coarse", type=Path,
                        help="Matching nested N-layer blocks for Richardson extrapolation of a 2N-layer source")
    order = parser.add_mutually_exclusive_group(required=True)
    order.add_argument("--order", type=int, help="Highest multipole in the contraction")
    order.add_argument("--angular-tol", type=float,
                       help="Adapt the order to this fraction of full M11 at every angle (0.01 = 1%%)")
    parser.add_argument("--wavelength", type=float, required=True, help="Physical wavelength in micrometres")
    parser.add_argument("--angles", type=int, default=181, help="Number of uniformly spaced angles including 0 and 180 degrees")
    parser.add_argument("--threads", type=int, default=2)
    parser.add_argument("--output", type=Path, required=True, help="New directory for the Mueller matrix and diagnostics")
    batch_flag(parser)
    args = parser.parse_args(argv)
    apply_batch_flag(parser, args)
    if (args.angles < 2 or args.threads < 1 or not np.isfinite(args.wavelength)
            or args.wavelength <= 0):
        parser.error("Use positive threads and wavelength, and at least two angles")
    if args.angular_tol is not None:
        if args.coarse is not None:
            parser.error("--angular-tol requires a single native source, omit --coarse")
        from angle_bound import adaptive_average
        try:
            result = adaptive_average(args.source, args.output, args.wavelength, args.threads,
                                      args.angles, args.angular_tol, average_order)
        except (ValueError, OSError) as exc:
            parser.error(str(exc))
        print(json.dumps(result, indent=2))
        return
    result = average_order(args.source, args.output, args.order, args.wavelength, args.threads,
                           np.linspace(0., 180., args.angles), coarse=args.coarse, record_optics=True)
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
