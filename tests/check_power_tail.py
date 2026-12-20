"""Independent check of reflected sector weights, shell tails and header checks."""

from pathlib import Path
import sys
import tempfile

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "experiments" / "radial_order"))
from power_tail import analyze, degree_table


def example(root, magic, index):
    rng = np.random.default_rng(8149)
    L = 9
    full = []
    for s in range(4):
        for h in range(1 if magic == "IITMBUL4" else 2):
            l = np.array(
                [
                    i
                    for i in range(1, L + 1)
                    for m in range(-i, i + 1)
                    if m % 6 == s
                    for a in range(2 if magic == "IITMBUL4" else 1)
                ]
            )
            n = len(l)
            # Unequal row and column tails reveal a Fortran/C transpose.
            z = (rng.normal(size=(n, n)) + 1j * rng.normal(size=(n, n))) * (
                0.1 ** (l[:, None] * 0.21 + l * 0.64)
            )
            z[np.diag_indices(n)] = -np.abs(z.diagonal())
            with (root / f"s{s}p{h}.bin").open("wb") as stream:
                stream.write(f"{magic} 4 {index} 1.65 {L} 16 24 {s} {h} {n}\n16\n".encode())
                z.T.tofile(stream)
            mult = 2 if s in (1, 2) else 1
            full.append((mult, l, z))
    for batch in (1, 3, 1024):
        diag, joint, _ = degree_table(root, False, batch)
        vals, result = analyze(diag, joint, 0.01, lossless="i" not in index)
        p = sum(m * np.vdot(z, z).real for m, l, z in full)
        assert np.isclose(result["power"], p)
        for k in range(1, L + 1):
            t = sum(m * np.vdot(z[l > k, :], z[l > k, :]).real for m, l, z in full)
            q = sum(m * np.vdot(z[:, l > k], z[:, l > k]).real for m, l, z in full)
            keep = sum(m * (abs(z[np.ix_(l <= k, l <= k)]) ** 2).sum() for m, l, z in full)
            assert np.isclose(vals["output_tail"][k - 1], t / p)
            assert np.isclose(vals["input_tail"][k - 1], q / p)
            assert np.isclose(vals["fraction"][k - 1], 1 - keep / p)
        assert (
            vals["safe_bound"][-1] == 0.0 and vals["safe_bound"][result["measured_K"] - 1] <= 0.01
        )
        if result["measured_K"] > 1:
            assert vals["safe_bound"][result["measured_K"] - 2] > 0.01
    if "i" in index:
        assert result["trace_estimated_K"] is None
        with np.testing.assert_raises(ValueError):
            degree_table(root, True)
    else:
        d0, p0, _ = degree_table(root, True)
        np.testing.assert_allclose(d0, diag)
        assert p0 is None
    with (root / "s3p0.bin").open("ab") as f:
        f.write(b"x")
    with np.testing.assert_raises(ValueError):
        degree_table(root)


if __name__ == "__main__":
    for kind, n in [
        ("IITMHEX2", "1.31"),
        ("IITMHEX3", "1.31+0.01i"),
        ("IITMBOR2_0.5", "1.31"),
        ("IITMCAV2_0.8", "1.31"),
        ("IITMBUL4", "1.31"),
        ("IITMDRX3", "1.31"),
    ]:
        with tempfile.TemporaryDirectory() as d:
            example(Path(d), kind, n)
    # A perfectly lossless family of independent scalar phase shifts.
    v = (np.exp(1j * np.linspace(1.0, 0.001, 20)) - 1) / 2.0
    data, reply = analyze(-v.real, np.diag(abs(v) ** 2), 0.01)
    assert (data["trace_estimate"] >= data["safe_bound"] - 1.0e-12).all()
    assert abs(reply["signed_energy"]) < 1.0e-12
    print("Native sector powers, two-sided cropping and conditional trace estimate passed.")
