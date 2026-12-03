"""Small regressions for mirror-sector projection, checkpoint resume and compact SO(3)."""

import os
from pathlib import Path
import subprocess
import tempfile
import numpy as np

here = Path(__file__).resolve().parents[1] / "build"


def sector(folder, sector, parity, stop, split, full_q=False, fast=False):
    env = dict(os.environ, OPENBLAS_NUM_THREADS="1", OMP_NUM_THREADS="1")
    if fast:
        env["IITM_FAST_LAYERS"] = "1"
        env["IITM_RHS_TILE"] = "3"  # Exercise short final tiles and both checkpoint charts.
    else:
        env.pop("IITM_FAST_LAYERS", None)
    if full_q:
        env["IITM_FULL_Q"] = "1"
    else:
        env.pop("IITM_FULL_Q", None)
    if split:
        env.pop("IITM_FULL_SECTORS", None)
    else:
        env["IITM_FULL_SECTORS"] = "1"
    subprocess.run(
        [
            here / "iitm_hex_cpu",
            "6",
            "1.3116",
            "1.6495721976846451",
            "12",
            "24",
            "64",
            str(sector),
            str(parity),
            "cpu",
            folder,
            str(stop),
            "fitted",
        ],
        env=env,
        stdout=subprocess.DEVNULL,
        check=True,
    )
    with (folder / f"s{sector}p{parity}.bin").open("rb") as f:
        f.readline()
        if int(f.readline()) != stop:
            raise ValueError("unexpected checkpoint layer")
        return np.fromfile(f, np.complex128)


def mirror_error(folder):
    worst = 0.0
    for s in range(4):
        for p in (0, 1):
            ref = sector(folder / "plain", s, p, 24, False, full_q=True)
            split = sector(folder / "split", s, p, 24, True)
            sector(folder / "resume", s, p, 8, False, full_q=True)
            resumed = sector(folder / "resume", s, p, 24, True)
            sector(folder / "standing", s, p, 8, True, fast=True)
            standing = sector(folder / "standing", s, p, 24, True, fast=True)
            for block in (split, resumed, standing):
                worst = max(worst, np.linalg.norm(block - ref) / np.linalg.norm(ref))
    return worst


def handoff_error(folder):
    # A mixed-precision checkpoint can slightly violate lossless unitarity.
    # Both continuations must preserve exactly the same incoming complex field.
    source = folder / "handoff-input"
    sector(source, 1, 0, 8, True)
    checkpoint = source / "s1p0.bin"
    with checkpoint.open("rb") as stream:
        header = stream.readline() + stream.readline()
        values = np.fromfile(stream, np.complex128)
    values[0] += 3e-5 + 2e-5j
    results = []
    for name, fast in (("complex", False), ("standing", True)):
        dest = folder / ("handoff-" + name)
        dest.mkdir()
        with (dest / checkpoint.name).open("wb") as stream:
            stream.write(header)
            values.tofile(stream)
        results.append(sector(dest, 1, 0, 16, True, fast=fast))
    return np.linalg.norm(results[0] - results[1]) / np.linalg.norm(results[0])


def compact_error(folder):
    order = 7
    az = np.array([m % 6 for l in range(1, order + 1) for m in range(-l, l + 1)])
    local = np.array([np.sum(az[:i] == value) for i, value in enumerate(az)])
    full = np.zeros((2, len(az), 2, len(az)), complex, order="F")
    compact = np.zeros((2, max(local) + 1, 2, len(az)), complex, order="F")
    rng = np.random.default_rng(42)
    for j in range(len(az)):
        for i in np.flatnonzero(az == az[j]):
            block = rng.normal(size=(2, 2)) + 1j * rng.normal(size=(2, 2))
            full[:, i, :, j] = compact[:, local[i], :, j] = block
    angles = np.linspace(0, np.pi, 19)
    angles.tofile(folder / "theta")
    result = []
    for matrix, flags in ((full, []), (compact, ["compact"])):
        matrix.ravel(order="F").tofile(folder / "matrix")
        subprocess.run(
            [
                here / "compact_so3",
                str(order),
                str(len(angles)),
                folder / "matrix",
                folder / "theta",
                folder / "result",
                "6",
                *flags,
            ],
            env=dict(os.environ, OMP_NUM_THREADS="2"),
            check=True,
        )
        result.append(np.fromfile(folder / "result"))
    return np.max(abs(result[0] - result[1]))


if __name__ == "__main__":
    with tempfile.TemporaryDirectory() as name:
        folder = Path(name)
        mirror = mirror_error(folder)
        handoff = handoff_error(folder)
        compact = compact_error(folder)
        print(
            f"Mirror and restart error {mirror:.3e}, mixed checkpoint error {handoff:.3e}, "
            f"compact average maximum difference {compact:.3e}"
        )
        if not (max(mirror, handoff, compact) < 1e-12):
            raise SystemExit(1)
