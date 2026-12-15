"""Regressions for the C6v basis, exact SO(3) batches and projected chart restart."""
import os
import subprocess
import sys
import tempfile
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "experiments/radial_order"))
import hybrid_column as hybrid
from average import blocks, average
from average_order import average_order
from staged_column import saved_layer


def read(path):
    return np.load(path / "mueller.npz")["mueller_um2_per_sr"]


def relative(a, b):
    return np.max(abs(a-b)/b[:, 0, 0, None, None])


def compare_zero_padding(folder, reference, cap):
    # Rebuild a full angular basis with exact zeros in the omitted rows
    # and columns. m=+/-24 straddles the boundary between v batches 0 and 1.
    pad = folder.parent / "padded"
    pad.mkdir()
    for order, modes, matrix, mirrored in blocks(folder):
        if mirrored:
            continue
        s = modes[0, 1] % 6
        mask = np.array([abs(m) <= cap for l in range(1, order+1) for m in range(-l, l+1)
                         if m % 6 == s for _ in range(2)])
        full = np.zeros((len(mask), len(mask)), dtype=np.complex128)
        full[np.ix_(mask, mask)] = matrix
        name = f"s{s}p0.bin"
        with (folder/name).open("rb") as src, (pad/name).open("wb") as out:
            h = src.readline().split()
            h[0], h[-1] = b"IITMBUL4", str(len(mask)).encode()
            out.write(b" ".join(h) + b"\n" + src.readline())
            full.T.tofile(out)
    average(pad, .532, ROOT/"build/compact_so3", 2, np.arange(181.))
    assert relative(read(pad), read(reference)) < 2.e-11


def check_polar_refinement(tmp):
    # The long bullet has tiny polar caps on its last shells. Allocating
    # nodes by delta-cos(theta) undersamples the oscillatory polar waves.
    matrices = []
    for nt in (320, 640):
        dest = tmp / f"polar-{nt}"
        env = dict(os.environ, IITM_HEX_SHAPE="bullet", IITM_FAST_LAYERS="1",
                   IITM_BULLET_MMAX="8", IITM_CHECKPOINT_EVERY="48",
                   OPENBLAS_NUM_THREADS="1", OMP_NUM_THREADS="1")
        subprocess.run([ROOT/"build/iitm_hex_cpu", "20", "1.3116", "2.0210779381872377",
                        "70", "48", str(nt), "1", "0", "cpu", dest, "48", "midpoint"],
                       env=env, stdout=subprocess.DEVNULL, check=True)
        with (dest/"s1p0.bin").open("rb") as stream:
            assert stream.readline().split()[0] == b"IITMBT8"
            assert int(stream.readline()) == 48
            matrices.append(np.fromfile(stream, np.complex128))
    assert np.linalg.norm(matrices[0]-matrices[1])/np.linalg.norm(matrices[1]) < 5.e-4


def check(tmp, gpu):
    check_polar_refinement(tmp)
    cap = 25
    plan = dict(ka=12., index=1.3116, aspect=2.0210779381872377, shape="bullet",
                wavelength=.532, nr=48, nt=96, angles=181, stages=[[22, 16], [34, 48]],
                radial_grid="midpoint", contraction_order=34, bullet_mmax=cap)
    cpu = tmp / "cpu"
    cpu.mkdir()
    hybrid.solve(plan, cpu, True, 1, 1, 2)
    src = cpu / "L34-mid48-96"
    compare_zero_padding(src, cpu / "average-L34", cap)
    try:
        saved_layer(src/"s0p0.bin", dict(plan, bullet_mmax=24), 34, 0, 0, 48)
    except ValueError:
        pass
    else:
        raise AssertionError("Mismatched azimuth limit accepted")
    average_order(src, cpu/"average-L27", 27, .532, 2)
    if not gpu:
        return
    projected = dict(plan, chart_tile=17, chart_host_from=220, project_output=True,
                     contraction_order=27)
    dest = tmp / "cuda"
    dest.mkdir()
    def interrupt(path, end):
        if end == 32:
            assert path.suffix == ".state"
            raise InterruptedError
    try:
        hybrid.solve(projected, dest, False, 1, 1, 2, cuda_chart=True, packet=16,
                     packet_check=interrupt)
    except InterruptedError:
        pass
    else:
        raise AssertionError("interruption hook was missed")
    hybrid.solve(projected, dest, False, 1, 1, 2, cuda_chart=True, packet=16)
    err = relative(read(dest/"average-L27"), read(cpu/"average-L27"))
    print("Projected CUDA and CPU normalized difference", err)
    assert err < 2.e-5
    assert not list(dest.rglob("*.state"))
    assert not list((dest/"L22-mid48-96").glob("*.bin"))


if __name__ == "__main__":
    with tempfile.TemporaryDirectory() as name:
        check(Path(name), "--cuda" in sys.argv)
