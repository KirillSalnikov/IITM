"""Generate the five matched IITM and MBS-fast plans from extracted SciIce tables."""

import argparse
import json
from pathlib import Path

import numpy as np


def prepare(root, data):
    root.mkdir(exist_ok=True, parents=True)
    (root / "plans").mkdir()
    grid = root / "theta181.txt"
    np.savetxt(grid, np.arange(181), fmt="%d")
    cases = []
    for name, ka in [
        ("Column", 200),
        ("Column", 205),
        ("Droxtal", 200),
        ("Plate", 200),
        ("Bullet", 200),
    ]:
        source = data / name / f"{name}_complete_lmd0.532_n1.3116_k0.txt"
        a = np.genfromtxt(source, names=True, delimiter=",")
        # Some size series restart outside the requested range. Use only a local bracket.
        centre = int(np.argmin(np.abs(a["xeq"] - ka)))
        a = a[max(0, centre - 1) : centre + 2]
        if np.any(np.diff(a["xeq"]) <= 0) or not a["xeq"].min() <= ka <= a["xeq"].max():
            raise ValueError(f"Unsorted or insufficient xeq values in {source}")

        def ratio(k, a=a, ka=ka):
            return float(np.interp(ka, a["xeq"], a[k]) / np.interp(ka, a["xeq"], a["D"]))

        if name == "Column":
            spec = [1, 1 / 0.7, 1]
            if abs(ratio("L") - spec[1]) > 1.0e-6:
                raise ValueError("This column plan assumes D/L=0.7")
        elif name == "Plate":
            spec = [1, ratio("h"), 1]
        elif name == "Droxtal":
            spec = [4, 1]
        else:
            spec = [2, ratio("L"), 1]
        key = name.lower() + str(ka)
        if key == "column200":
            plan = json.loads(Path(__file__).with_name("ka200.json").read_text())
        else:
            # Schedules are capacity-limited experiments. No convergence claim.
            stages, nt, order = {
                "column205": ([[308, 123], [349, 769], [378, 1230]], 1968, 298),
                "droxtal200": ([[268, 470], [298, 840]], 1792, 245),
                "plate200": ([[184, 315], [248, 630], [312, 1024], [348, 1536], [380, 2048]], 2048, 298),
                "bullet200": ([[215, 300], [249, 700], [268, 2100]], 2304, 256),
            }[key]
            plan = {
                "ka": float(ka),
                "index": 1.3116,
                "aspect": spec[1] * 2 / np.sqrt(3) if name != "Droxtal" else 1.0,
                "shape": {"Droxtal": "droxtal", "Bullet": "bullet"}.get(name, "prism"),
                "wavelength": 0.532,
                "nr": stages[-1][1],
                "nt": nt,
                "stages": stages,
                "radial_grid": "midpoint",
                "contraction_order": order,
                "angles": 181,
            }
        (root / "plans" / (key + ".json")).write_text(json.dumps(plan, indent=2) + "\n")
        opts = [
            "--method",
            "po",
            "--ri",
            "1.3116",
            "0",
            "--wavelength-um",
            ".532",
            "--close",
            "--particle",
            *map(str, spec),
            "--k-eq",
            str(ka),
            "--backend",
            "cuda",
            "--theta-grid-file",
            str(grid),
            "--fullauto",
            "0.04",
            "--fullauto-max-rounds",
            "128",
            "--checkpoint",
            "--fullauto-checkpoint-seconds",
            "300",
        ]
        cases.append(
            {
                "id": key,
                "shape": name,
                "ka": ka,
                "source": str(source),
                "particle": spec,
                "mbs": opts,
                "stream_beams": name == "Column",
            }
        )
    (root / "cases.json").write_text(json.dumps(cases, indent=2) + "\n")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("directory", type=Path)
    parser.add_argument("sciice", type=Path)
    args = parser.parse_args()
    prepare(args.directory.resolve(), args.sciice.resolve())
