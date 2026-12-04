"""Stream the parity blocks into the MSTM angular contraction; reconstruct the vertical mirror."""

import argparse
import tempfile
import subprocess
import os
from pathlib import Path
import numpy as np


def blocks(folder):
    seen = None
    for s in range(4):
        for p in range(2):
            path = folder / f"s{s}p{p}.bin"
            with path.open("rb") as f:
                h = f.readline().decode().strip().split()
                done = int(f.readline())
                offset = f.tell()
            magic, ka, index, aspect, L, nr, nt, sector, parity, n = h
            L, nr, n = map(int, (L, nr, n))
            if (
                magic not in ("IITMHEX1", "IITMHEX2")
                or (int(sector), int(parity), done) != (s, p, nr)
                or (seen and seen != h[:7])
            ):
                raise ValueError(f"Inconsistent or incomplete {path}")
            seen = h[:7]
            ms = np.array(
                [
                    (l, m, (l + m + p) % 2)
                    for l in range(1, L + 1)
                    for m in range(-l, l + 1)
                    if m % 6 == s
                ],
                int,
            ).reshape(-1, 3)
            if len(ms) != n or path.stat().st_size != offset + 16 * n * n:
                raise ValueError(f"Wrong block size {path}")
            if not n:
                continue
            v = np.memmap(
                path,
                mode="r",
                dtype=np.complex128,
                offset=offset,
                shape=(n, n),
                order="F",
            )
            yield L, ms, v, False
            if s in (1, 2):
                mirrored = ms.copy()
                mirrored[:, 1] *= -1
                yield L, mirrored, v, True


def supports_native_blocks(binary):
    result = subprocess.run([binary, "--workspace"], capture_output=True, text=True)
    return result.returncode == 0 and "iitm_blocks 1" in result.stdout.splitlines()


def average(folder, wavelength, binary, threads, angles, diagnostics=None):
    with tempfile.TemporaryDirectory(dir=folder, prefix="mstm-") as name:
        tmp = Path(name)
        native = supports_native_blocks(binary)
        packed = None
        power = 0.0
        extinction_sum = 0.0
        max_column_defect = 0.0
        for L, ms, v, mirrored in blocks(folder):
            if L > 256:
                raise ValueError("analytic averaging supports orders up to 256; use orientations.py for this grid")
            if mirrored and native:
                continue
            if packed is None and not native:
                q = 2 * L * (L + 2)
                az = np.array(
                    [m % 6 for l in range(1, L + 1) for m in range(-l, l + 1)]
                )
                local = np.empty(len(az), int)
                width = max(np.bincount(az))
                for sector in range(6):
                    local[az == sector] = np.arange(np.count_nonzero(az == sector))
                packed = np.memmap(
                    tmp / "t.bin",
                    mode="w+",
                    dtype=np.complex128,
                    shape=(2 * width, q),
                    order="F",
                )
            multiplicity = 2 if native and ms[0, 1] % 6 in (1, 2) else 1
            extinction_sum -= multiplicity * v.diagonal().real.sum()
            if not native:
                l, m, p = ms.T
                ids = 2 * (l * (l + 1) + m - 1) + (1 - p)
                sign = np.where(mirrored & (p == 1), -1, 1)
            for i in range(0, len(ms), 32):
                sl = slice(i, i + 32)
                vals = np.array(v[:, sl])
                # Sum this small tile locally; a multi-threaded BLAS dot here
                # can oversubscribe both scheduled CPU workers.
                column_power = np.einsum("ij,ij->j", vals.real, vals.real)
                column_power += np.einsum("ij,ij->j", vals.imag, vals.imag)
                power += multiplicity * column_power.sum()
                if diagnostics is not None:
                    defect = np.abs(column_power + v.diagonal()[sl].real) / (1 + column_power)
                    max_column_defect = max(max_column_defect, float(defect.max()))
                if not native:
                    packed[np.ix_(2 * local[ids // 2] + ids % 2, ids[sl])] = (
                        vals * sign[:, None] * sign[sl]
                    )
        if packed is not None:
            packed.flush()
            del packed
        np.deg2rad(angles).tofile(tmp / "theta.bin")
        env = dict(os.environ, OMP_NUM_THREADS=str(threads), OPENBLAS_NUM_THREADS="1", GOTO_NUM_THREADS="1")
        subprocess.run(
            [
                binary,
                str(L),
                str(len(angles)),
                folder if native else tmp / "t.bin",
                tmp / "theta.bin",
                tmp / "mueller.bin",
                "6",
                "iitm-blocks" if native else "compact",
            ],
            env=env,
            check=True,
        )
        mean = np.fromfile(tmp / "mueller.bin").reshape(
            (4, 4, len(angles)), order="F"
        ).transpose(2, 0, 1) * (0.5 * (wavelength / (2 * np.pi)) ** 2)
        if not np.isfinite(mean).all() or np.min(mean[:, 0, 0]) <= 0:
            raise ArithmeticError("Invalid averaged field")
        # Randomly oriented mirror-symmetric particles have six independent elements.
        vals = np.column_stack(
            [
                angles,
                mean[:, 0, 0],
                mean[:, 1, 0],
                mean[:, 1, 1],
                mean[:, 2, 2],
                mean[:, 2, 3],
                mean[:, 3, 3],
            ]
        )
        output = folder / "mueller.csv.tmp"
        np.savetxt(
            output,
            vals,
            delimiter=",",
            header="theta_deg,M11,M12,M22,M33,M34,M44",
            comments="",
        )
        output.replace(folder / "mueller.csv")
        # Mirror symmetry and reciprocity of the randomly oriented isotropic prism.
        full = np.zeros_like(mean)
        for a, b in [(0, 0), (1, 0), (1, 1), (2, 2), (2, 3), (3, 3)]:
            full[:, a, b] = mean[:, a, b]
        full[:, 0, 1] = full[:, 1, 0]
        full[:, 3, 2] = -full[:, 2, 3]
        with (folder / "mueller.npz.tmp").open("wb") as stream:
            np.savez_compressed(
                stream,
                theta_deg=angles,
                mueller_um2_per_sr=full,
                wavelength_um=wavelength,
            )
        (folder / "mueller.npz.tmp").replace(folder / "mueller.npz")
        unit = wavelength**2 / (2 * np.pi)
        if diagnostics is not None:
            diagnostics.update(
                extinction_um2=extinction_sum * unit,
                energy_balance_relative=abs(power - extinction_sum) / power if power else 0.0,
                max_column_energy_defect=max_column_defect,
            )
        return power * unit


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("folder", type=Path)
    parser.add_argument("--wavelength", type=float, default=0.532)
    parser.add_argument("--threads", type=int, default=4)
    opts = parser.parse_args()
    binary = Path(__file__).resolve().parents[1] / "build" / "compact_so3"
    print(
        "Csca_um2",
        average(
            opts.folder,
            opts.wavelength,
            binary,
            opts.threads,
            np.linspace(0, 180, 1801),
        ),
    )
