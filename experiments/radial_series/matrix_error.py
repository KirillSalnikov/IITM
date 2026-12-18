"""Measure full complex T error in tiles, without storing a fourth matrix."""

import argparse
import json
from pathlib import Path

import numpy as np
from combine import BLOCKS, header


def squared_norm(x):
    v = x.T.ravel()
    return float(np.vdot(v, v).real)


def compare_blocks(large, reference, lo0=None, lo1=None, *, contract=None):
    if (lo0 is None) != (lo1 is None):
        raise ValueError("Both correction grids are required")
    total = covered = update = 0.0
    per_block = {}
    base_ext = ref_ext = base_power = 0.0
    numerator = {"base": 0.0}
    if lo0 is not None:
        numerator["sum"] = 0.0
    signature = None
    for s, p in BLOCKS:
        file = f"s{s}p{p}.bin"
        a, x = header(large / file)
        b, ref = header(reference / file, allow_fitted=True)
        if a[1:5] != b[1:5] or a[7:] != b[7:] or tuple(map(int, a[7:9])) != (s, p):
            raise ValueError(f"Different bases or physical problems in {file}")
        config = [a[:7], b[:7]]
        if lo0 is not None:
            c, y = header(lo0 / file)
            d, z = header(lo1 / file)
            if (
                c[:4] != a[:4]
                or c[5:9] != a[5:9]
                or c[:5] != d[:5]
                or c[6:] != d[6:]
                or len(y) > len(x)
                or int(d[5]) <= int(c[5])
            ):
                raise ValueError(f"Invalid correction grids in {file}")
            config.extend([c[:7], d[:7]])
        if signature and config != signature:
            raise ValueError("Inconsistent grids across sectors")
        signature = config
        denominator = 0.0
        weight = 2 if s in (1, 2) else 1
        keep = (
            len(x)
            if contract is None
            else sum((l - s) // 6 - (-l - 1 - s) // 6 for l in range(1, contract + 1))
        )
        if not 0 < keep <= len(x):
            raise ValueError("Invalid contraction order")
        ref_ext -= weight * ref.diagonal().real.sum()
        base_ext -= weight * x.diagonal()[:keep].real.sum()
        err = dict.fromkeys(numerator, 0.0)
        for k in range(0, len(x), 128):
            section = slice(k, k + 128)
            if k < keep:
                base_power += weight * squared_norm(x[:keep, k : min(keep, k + 128)])
            r = ref[:, section]
            delta = x[:, section] - r
            denominator += squared_norm(r)
            err["base"] += squared_norm(delta)
            if lo0 is not None:
                m = len(y)
                if k < m:
                    block = delta[:m, : min(m - k, 128)]
                    corr = z[:, section] - y[:, section]
                    covered += weight * squared_norm(block)
                    update += weight * squared_norm(corr)
                    block += corr
                err["sum"] += squared_norm(delta)
        total += weight * denominator
        per_block[file] = {}
        for name, value in err.items():
            numerator[name] += weight * value
            per_block[file][name] = 100 * (value / denominator) ** 0.5
    diagnostics = {}
    if lo0 is not None and numerator["base"] and update:
        # In the real Frobenius inner product, r = T_ref - T_base.
        # 2 <r,d> = ||r||^2 + ||d||^2 - ||r-d||^2 for update d.
        norm = numerator["base"]
        diagnostics["covered_squared_error_fraction"] = covered / norm
        diagnostics["update_to_error_norm"] = (update / norm) ** 0.5
        diagnostics["cosine_to_residual"] = (norm + update - numerator["sum"]) / (
            2 * (norm * update) ** 0.5
        )
    return {
        **diagnostics,
        "reference_balance_pct": 100 * abs(ref_ext / total - 1),
        "base_balance_pct": 100 * abs(base_ext / base_power - 1),
        "reference": str(reference.resolve()),
        "relative_frobenius_pct": {
            key: 100 * (value / total) ** 0.5 for key, value in numerator.items()
        },
        "per_block_pct": per_block,
    }


def evaluate(folder, reference):
    info = json.loads((folder / "study.json").read_text())
    if info["project"]:
        raise ValueError("This diagnostic requires the additive, unprojected sum")
    names = ["large", "lo0", "lo1"] if info["mode"] == "sum" else ["large"]
    paths = [Path(info.get("blocks", {}).get(k, folder / k)) for k in names]
    result = compare_blocks(
        paths[0], reference, *paths[1:], contract=info["inputs"][0]["contraction_order"]
    )
    temp = folder / "matrix_error.json.tmp"
    temp.write_text(json.dumps(result, indent=2, allow_nan=False) + "\n")
    temp.replace(folder / "matrix_error.json")
    return result


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("folder", type=Path)
    parser.add_argument("reference", type=Path)
    args = parser.parse_args()
    print(evaluate(args.folder, args.reference)["relative_frobenius_pct"])
