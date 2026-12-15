"""Lossless CPU chart against the full FP64 standing-wave solver, without CUDA."""
from pathlib import Path
import os
import subprocess
import tempfile

import numpy as np


def read_matrix(path):
    with path.open("rb") as stream:
        n = int(stream.readline().split()[-1])
        assert int(stream.readline()) == 112
        return np.fromfile(stream, np.complex128).reshape((n, n), order="F")


def run():
    build = Path(os.environ.get("IITM_TEST_BIN", Path(__file__).resolve().parents[1] / "build"))
    env = {k: v for k, v in os.environ.items() if not k.startswith("IITM_")}
    env.update(IITM_HEX_SHAPE="bullet", IITM_FAST_LAYERS="1", IITM_BULLET_MMAX="16",
               IITM_CHECKPOINT_EVERY="112", IITM_RHS_TILE="73", OMP_NUM_THREADS="1", OPENBLAS_NUM_THREADS="1")
    chart = dict(env, IITM_CHART_ORTHO="16", IITM_BULLET_ORTHO="16", IITM_CHART_PROJECT="28", IITM_CHART_FINISH="fp32")
    with tempfile.TemporaryDirectory() as work:
        root = Path(work)
        for sector in (3, 0, 1):
            def march(exe, name, stop, settings, order=28):
                cmd = [build / exe, "10", "1.3116", "2.0210779381872377", str(order), "112", "256",
                       str(sector), "0", "cpu", root / name, str(stop), "midpoint"]
                p = subprocess.run(cmd, env=settings, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True)
                if p.returncode:
                    raise RuntimeError(p.stdout[-1400:])

            march("iitm_hex_cpu", "ref", 112, env)
            if sector == 0:
                # Promote a lower-order state, then compare the same packet
                # with and without a mid-stage save.
                prefix = dict(chart, IITM_CHART_ORTHO="8", IITM_BULLET_ORTHO="0")
                march("iitm_hex_cpu_chart", "low", 18, prefix, order=24)
                lifted = dict(chart, IITM_CHART_FROM=str(root / "low"))
                march("iitm_hex_cpu_chart", "lift", 112, lifted)
                march("iitm_hex_cpu_chart", "mid", 43, lifted)
                march("iitm_hex_cpu_chart", "resume", 112, dict(chart, IITM_CHART_FROM=str(root / "mid")))
                first = read_matrix(root / "lift/s0p0.bin")
                second = read_matrix(root / "resume/s0p0.bin")
                assert np.linalg.norm(first - second) < 1e-4 * np.linalg.norm(first)
            march("iitm_hex_cpu_chart", "prefix", 43, chart)
            march("iitm_hex_cpu_chart", "chart", 112, dict(chart, IITM_CHART_FROM=str(root / "prefix")))
            name = f"s{sector}p0.bin"
            expected = read_matrix(root / "ref" / name)
            actual = read_matrix(root / "chart" / name)
            err = np.linalg.norm(actual - expected) / np.linalg.norm(expected)
            defect = abs((abs(actual)**2).sum(axis=0) + actual.diagonal().real).max()
            print(f"sector {sector}: relative Frobenius {err:.4g}, lossless defect {defect:.4g}")
            assert err < 1e-4 and defect < 1e-4


if __name__ == "__main__":
    run()
