"""Choose an SO(3) averaging order by streaming a completed native T matrix.

The full pass bounds the integrated absolute error of each Mueller entry,
normalized by the full integral of M11. It does not bound any single angle
or error of the original solver. --trace is a conditional, cheaper estimate.
"""

import argparse
import json
from pathlib import Path
import sys
import time

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "scripts"))
from average import blocks
from material import is_absorbing


def degree_table(source, only_diagonal=False, batch=64):
    """Read each unique native block once, counting its reflected twin when present."""
    if batch < 1:
        raise ValueError("the column batch must be positive")
    if (source / "mesh.json").exists():
        raise ValueError("select native prism, bullet or droxtal blocks")
    with (source / "s0p0.bin").open("rb") as stream:
        header = stream.readline(2048).decode("ascii").split()
    if len(header) != 10 or int(header[4]) < 1 or int(header[4]) > 440:
        raise ValueError("invalid native order or block header")
    if only_diagonal and is_absorbing(header[2]):
        raise ValueError("the trace estimate requires a lossless medium, omit --trace")
    order = int(header[4])
    trace = np.zeros(order)
    joint = None if only_diagonal else np.zeros((order, order))
    for L, modes, t, mirrored in blocks(source):
        if mirrored:
            continue
        if L != order:
            raise ValueError("inconsistent order")
        m = int(modes[0, 1]) % 6
        if m > 3 or not (modes[:, 1] % 6 == m).all():
            raise ValueError("expected native D6h or C6v sectors")
        factor = 2 if m in (1, 2) else 1
        deg = modes[:, 0] - 1
        if (np.diff(deg) < 0).any():
            raise ValueError("native modes must be ordered by degree")
        first = np.r_[0, np.flatnonzero(np.diff(deg)) + 1]
        active = deg[first]
        trace[active] -= factor * np.add.reduceat(t.diagonal().real, first)
        if only_diagonal:
            continue
        # The file stores columns consecutively. Aggregate rows first in
        # small slabs; there is no second copy of the full complex matrix.
        part = np.zeros((L, len(first)))
        for j in range(0, len(t), batch):
            z = t[:, j : j + batch].T
            v = np.square(z.real) + np.square(z.imag)
            np.add.at(part, deg[j : j + batch], np.add.reduceat(v, first, axis=1))
        joint[:, active] += factor * part
    if not np.isfinite(trace).all() or joint is not None and not np.isfinite(joint).all():
        raise ValueError("nonfinite T matrix")
    return trace, joint, header[:7]


def tail(v):
    """Strictly higher degrees. Do not subtract two nearly equal totals."""
    return np.r_[np.cumsum(v[:0:-1])[::-1], 0.0]


def envelope(d):
    # d(4-3d) increases only up to 2/3.
    d = np.clip(d, 0.0, 2.0 / 3.0)
    return np.sqrt(d * (4.0 - 3.0 * d))


def analyze(diag, joint, tol, *, lossless=True):
    if not 0 < tol < 1:
        raise ValueError("choose a relative tolerance in (0,1)")
    if joint is None and not lossless:
        raise ValueError("the trace estimate requires a lossless medium")

    def first(error):
        # The full order always has zero truncation error.
        return int(np.flatnonzero(error <= tol)[0] + 1)

    data = dict(degree=np.arange(1, len(diag) + 1), trace=diag)
    result = dict(
        order=len(diag),
        tol=tol,
        trace_total=float(diag.sum()),
        negative_shells=int(np.sum(diag < 0)),
        trace_estimated_K=None,
    )
    if lossless and diag.sum() > 0 and not (diag < 0).any():
        # Conditional on an exactly unitary and reciprocal operator.
        trace_tail = 2.0 * tail(diag) / diag.sum()
        est = envelope(trace_tail)
        data.update(trace_tail_bound=trace_tail, trace_estimate=est)
        result["trace_estimated_K"] = first(est)
    elif joint is None:
        raise ValueError("nonpositive extinction or negative shell, omit --trace")
    if joint is None:
        return data, result
    total = float(joint.sum())
    if not (np.isfinite(total) and total > 0) or (joint < 0).any():
        raise ValueError("the matrix must have positive scattering power")
    # Group entries by max(input degree, output degree). Each off-diagonal
    # element is counted once; reciprocity is not needed for this identity.
    shells = np.tril(joint).sum(axis=1) + np.triu(joint, 1).sum(axis=0)
    omitted = tail(shells) / total
    incoming, outgoing = joint.sum(axis=1), joint.sum(axis=0)
    bound = np.sqrt(np.maximum(0.0, omitted * (4.0 - 3.0 * omitted)))
    order = first(bound)
    data.update(
        power=shells,
        fraction=omitted,
        incoming=incoming,
        outgoing=outgoing,
        input_tail=tail(incoming) / total,
        output_tail=tail(outgoing) / total,
        safe_bound=bound,
    )
    result.update(
        measured_K=order,
        power=total,
        signed_energy=(total / float(diag.sum()) - 1.0 if diag.sum() > 0 else None),
        tail=float(omitted[order - 1]),
        integrated_bound=float(bound[order - 1]),
        prev_bound=float(bound[order - 2]) if order > 1 else None,
    )
    if result["trace_estimated_K"] is not None:
        result["at_trace_K"] = float(bound[result["trace_estimated_K"] - 1])
    return data, result


def run(source, output, tol=0.01, trace=False, batch=64, *, verbose=True):
    if output.exists():
        raise FileExistsError(output)
    tic = time.monotonic()
    diag, joint, meta = degree_table(source, trace, batch)
    data, result = analyze(diag, joint, tol, lossless=not is_absorbing(meta[2]))
    result.update(header=meta, seconds=time.monotonic() - tic)
    output.mkdir(parents=True, exist_ok=False)
    if joint is not None:
        np.savez_compressed(output / "degree.npz", joint=joint, diag=diag)
    np.savetxt(
        output / "bounds.csv",
        np.column_stack(list(data.values())),
        header=",".join(data),
        comments="",
        delimiter=",",
    )
    text = json.dumps(result, indent=2, allow_nan=False)
    (output / "summary.json").write_text(text + "\n")
    if verbose:
        print(text)
    return result


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("source", type=Path, help="folder with complete native *.bin blocks")
    parser.add_argument("output", type=Path, help="new folder for the estimates")
    parser.add_argument(
        "--tol", type=float, default=0.01, help="relative integrated bound (0.01 = 1%%)"
    )
    parser.add_argument("--batch", type=int, default=64, help="number of native columns per read")
    parser.add_argument("--trace", action="store_true", help="conditional diagonal estimate only")
    opt = parser.parse_args()
    try:
        if not 0 < opt.tol < 1:
            raise ValueError("choose a relative tolerance in (0,1)")
        run(opt.source, opt.output, opt.tol, opt.trace, opt.batch)
    except (ValueError, OSError) as exc:
        parser.error(str(exc))
