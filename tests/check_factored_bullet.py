"""Compare the projected GPU bullet with dense CUDA, including both mirrors and RAM-backed tiles."""
import os
from pathlib import Path
import subprocess
import sys
import tempfile

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "experiments/radial_order"))
from average_order import average_order


def solve(dest, exe, factored, cadence):
    dest.mkdir()
    for sector in (1, 3, 0, 2):
        env = dict(os.environ, OPENBLAS_NUM_THREADS="2", OMP_NUM_THREADS="2",
                   OMP_WAIT_POLICY="PASSIVE", IITM_HEX_SHAPE="bullet", IITM_FAST_LAYERS="1",
                   IITM_BULLET_MMAX="50", IITM_CUDA_CHART="1", IITM_CHART_PROJECT="44",
                   IITM_CHART_TILE="4096", IITM_CHECKPOINT_EVERY="224", IITM_CHART_SAVE_EVERY="0",
                   IITM_CHART_FINISH="fp32", IITM_CHART_LOG="1", IITM_CHART_ORTHO=str(cadence),
                   IITM_BULLET_FACTORED=str(int(factored)),
                   IITM_CHART_HOST_FROM="1" if sector == 2 and factored else "38000")
        result = subprocess.run([exe, "20", "1.3116", "2.0210779381872377", "90", "224", "320",
                                 str(sector), "0", "cuda", dest, "224", "midpoint"],
                                env=env, text=True, stdout=subprocess.PIPE, stderr=subprocess.STDOUT)
        if result.returncode:
            raise RuntimeError(result.stdout[-1500:])
        used = result.stdout.count("polar product")
        if factored and (not used or (sector == 2 and "host=1" not in result.stdout)):
            raise AssertionError(f"Missing polar products or host path for sector {sector}")
        print(f"sector {sector}, {used} factored updates", flush=True)
    output = dest / "average"
    average_order(dest, output, 44, .532, 2)
    return np.load(output / "mueller.npz")["mueller_um2_per_sr"]


def matrix(folder, sector):
    with (folder / f"s{sector}p0.bin").open("rb") as f:
        n = int(f.readline().split()[-1])
        assert int(f.readline()) == 224
        a = np.fromfile(f, np.complex128)
        assert len(a) == n*n
        return a


def main():
    exe = Path(os.getenv("IITM_TEST_BIN", ROOT / "build")) / "iitm_hex_cuda"
    dense = Path(os.getenv("IITM_DENSE_BIN", exe))
    with tempfile.TemporaryDirectory() as work:
        ref, fast = Path(work)/"dense", Path(work)/"polar"
        a = solve(ref, dense, False, 4)
        b = solve(fast, exe, True, int(os.getenv("IITM_TEST_ORTHO", "4")))
        for s in range(4):
            t = matrix(ref, s)
            error = np.linalg.norm(t-matrix(fast, s)) / np.linalg.norm(t)
            print(f"sector {s} relative T error {error:.6g}")
            assert error < 1e-4
        assert a.shape == b.shape == (181, 4, 4)
        error = abs(b-a)/a[:, 0, 0, None, None]
        print(f"Peak difference relative to M11 {error.max():.6g}, back M11 {error[-1,0,0]:.6g}")
        assert error.max() < 1.e-4


if __name__ == "__main__":
    main()
