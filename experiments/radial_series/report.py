"""Summarize the two SciIce column benchmarks on exactly matching angle grids."""

import argparse
import csv
import fcntl
import io
import json
from pathlib import Path

import numpy as np
from compare import ASPECT, ROOT
from matrix_error import evaluate

ELEMENTS = ("M11", "M12", "M22", "M33", "M34", "M44")


def read(path):
    return json.loads(path.read_text())


def curve(path):
    with path.open() as f:
        if f.readline().strip().split(",") != ["theta_deg", *ELEMENTS]:
            raise ValueError(f"Unexpected columns in {path}")
        data = np.loadtxt(f, delimiter=",")
    if (
        data.shape != (1801, 7)
        or not np.isfinite(data).all()
        or not np.allclose(data[:, 0], np.linspace(0, 180, 1801), rtol=0, atol=1e-10)
        or np.any(data[:, 1] <= 0)
    ):
        raise ValueError(f"Expected a positive intensity at all 1801 angles in {path}")
    return data


def ldr(data):
    a, b = data[-1, [1, 3]]
    if a + b <= 0:
        raise ValueError("Undefined backscatter LDR")
    return (a - b) / (a + b)


def metrics(data, ref):
    diff = 100 * abs(data[:, 1:] - ref[:, 1:]) / ref[:, 1:2]
    i, j = np.unravel_index(diff.argmax(), diff.shape)
    if not ldr(ref) > 0:
        raise ValueError("A positive reference LDR is needed for relative comparison")
    result = {
        "max_pct": diff[i, j],
        "angle_deg": round(data[i, 0], 1),
        "element": ELEMENTS[j],
        "M11_0_pct": diff[0, 0],
        "M11_90_pct": diff[900, 0],
        "M11_180_pct": diff[-1, 0],
        "LDR_180_pct": 100 * abs(ldr(data) / ldr(ref) - 1),
    }
    result["mueller_ldr_within_1pct"] = (
        max(result["max_pct"], result["LDR_180_pct"]) <= 1
    )
    for j, key in enumerate(ELEMENTS):
        k = diff[:, j].argmax()
        result[f"{key}_max_pct"] = diff[k, j]
        result[f"{key}_angle_deg"] = round(data[k, 0], 1)
    return result


def check(plan, ka):
    if (
        plan["ka"],
        plan["index"],
        plan["aspect"],
        plan["wavelength"],
        plan["angles"],
    ) != (ka, 1.3116, ASPECT, 0.532, 1801):
        raise ValueError("Mixed particle, wavelength or angle grid")


def control(base, ka):
    if ka == 80:
        folder = ROOT / "examples/sciice-ka80"
        meta = read(folder / "comparison.json")
        if (meta["ka"], meta["index"], meta["wavelength_um"], meta["iitm_grid"]) != (
            80,
            1.3116,
            0.532,
            [147, 960, 896],
        ) or not np.isclose(meta["height_um"] / meta["flat_um"], ASPECT, rtol=1e-12):
            raise ValueError("Wrong ka=80 reference")
        return folder / "iitm.csv"
    gpu = base / "ka100_dense"
    cpu = base / "ka100_reference"
    if (gpu / "complete.json").exists():
        plan = read(gpu / "plan.json")
        path = gpu / "average-L184/mueller.csv"
    elif any((cpu / key).exists() for key in ["timing.json", "resume-timing.json"]):
        plan = read(cpu / "stages.json")
        path = cpu / "mueller.csv"
    else:
        return None
    check(plan, ka)
    if (plan["stages"], plan["nr"], plan["nt"], plan["contraction_order"]) != (
        [[184, 1200]],
        1200,
        1120,
        184,
    ):
        raise ValueError("Unexpected ka=100 reference grid")
    return path


def rows_for(base, ka):
    refpath = control(base, ka)
    ref = curve(refpath) if refpath else None
    fixed = sorted(
        folder.name.split("_", 1)[1]
        for folder in base.glob(f"ka{ka}_fixed*")
        if folder.is_dir()
    )
    for mode in ("sum", "short", "coarse", *fixed):
        root = base / f"ka{ka}_{mode}"
        study = root / "study.json"
        if mode == "coarse":
            if not (root / "contraction.json").exists():
                continue
            diag = read(root / "contraction.json")
            source = Path(diag["source"])
            parent = base / f"ka{ka}_sum"
            info = read(parent / "study.json")
            if (
                source.resolve()
                != Path(info.get("blocks", {}).get("large", parent / "large")).resolve()
            ):
                raise ValueError("Mismatched first term of the sum")
            check(read(parent / "large/stages.json"), ka)
            path = root / "mueller.csv"
            nr = read(parent / "large/stages.json")["nr"]
            timing = {}
            if info.get("grid_seconds") and info["timing_scope"] == "complete_run":
                solve = info["grid_seconds"]["large"]
                avg = diag["contraction_seconds"]
                timing.update(
                    device=info["device"],
                    threads=info["threads"],
                    timing_scope="separately_timed",
                    solve_s=solve,
                    post_s=avg,
                    total_s=solve + avg,
                )
        else:
            if not study.exists():
                continue
            info = read(study)
            if mode in fixed and not read(root / "settings.json").get("fixed_order"):
                raise ValueError(f"Expected a single order in {root}")
            if (
                info["mode"] != ("coarse" if mode in fixed else mode)
                or info["ka"] != ka
            ):
                raise ValueError(f"Inconsistent study {study}")
            for plan in info["inputs"]:
                check(plan, ka)
            nr = read(root / "large/stages.json")["nr"]
            path = Path(info["mean"]) / "mueller.csv"
            timing = {
                "device": info.get("device", "cpu"),
                "threads": info["threads"],
                "timing_scope": info["timing_scope"],
            }
            if info["timing_scope"] == "complete_run":
                timing.update(
                    total_s=info["total_s"],
                    solve_s=info["solve_s"],
                    post_s=info["total_s"] - info["solve_s"],
                )
            if mode == "sum":
                balance = read(path.with_name("combination.json"))
                timing["balance_pct"] = 100 * balance["energy_balance_relative"]
                timing["max_column_defect"] = balance["max_column_energy_defect"]
        study_dir = base / f"ka{ka}_{'sum' if mode == 'coarse' else mode}"
        matrix_path = study_dir / "matrix_error.json"
        if (
            not matrix_path.exists()
            and refpath
            and (study_dir / "study.json").exists()
            and not read(study_dir / "study.json")["project"]
        ):
            folder = (
                base / "ka80_dense"
                if ka == 80
                else (
                    base / "ka100_dense/L184-mid1200-1120"
                    if (base / "ka100_dense/complete.json").exists()
                    else base / "ka100_reference"
                )
            )
            if (folder / "s0p0.bin").is_file():
                evaluate(study_dir, folder)
        if matrix_path.exists():
            diagnostics = read(matrix_path)
            if "base_balance_pct" in diagnostics:
                timing.setdefault("balance_pct", diagnostics["base_balance_pct"])
                timing["ref_balance_pct"] = diagnostics["reference_balance_pct"]
            timing["T_frob_pct"] = diagnostics["relative_frobenius_pct"][
                "sum" if mode == "sum" else "base"
            ]
        data = curve(path)
        row = {
            "ka": ka,
            "mode": mode,
            "nr": nr,
            "M11_180": data[-1, 1],
            "LDR_180": ldr(data),
            **timing,
            "path": path,
            "reference": refpath,
        }
        if ref is not None:
            row.update(metrics(data, ref))
            if "T_frob_pct" in row:
                row["all_within_1pct"] = bool(
                    row["mueller_ldr_within_1pct"] and row["T_frob_pct"] <= 1.0
                )
        yield row


def render(rows):
    labels = {
        "short": "Быстрая схема",
        "sum": "Сумма",
        "coarse": "Без поправки",
        "fixed": "Постоянный L",
    }
    devices = {r["device"].upper() for r in rows if "device" in r}
    if len(devices) > 1:
        raise ValueError("Compare the same device within each study")
    hardware = next(iter(devices), "CPU/CUDA")
    text = [
        "# Проверка суммы трёх комплексных Т-матриц",
        "",
        "Столбик SciIce, m = 1,3116, λ = 0,532 мкм. Все ошибки указаны в процентах. Для шести независимых элементов делитель равен M₁₁ контрольной сетки на том же угле. Для LDR делитель равен LDR контрольной сетки при 180°. Расхождение комплексных Т-матриц измерено по относительной норме Фробениуса до усреднения. Угловая сетка содержит 1801 точку с шагом 0,1°.",
        "",
        f"Время включает построение блоков на {hardware} и аналитическое усреднение на CPU. В столбце «Слои» указано число слоёв основной сетки. Для проверки без поправки повторно использованы блоки суммы. На CUDA для этой строки сложены отдельно замеренные времена построения и усреднения. Прочерк означает отсутствие отдельного замера или незавершённый контроль.",
        "",
        "Контрольные сетки IITM имеют L = 147, 960 слоёв и 896 полярных узлов при ka = 80 и L = 184, 1200 слоёв и 1120 узлов при ka = 100. Расхождение с ними характеризует чувствительность к дискретизации. В последнем столбце проверены одновременно Т-матрица, максимум по диаграмме и LDR назад. Баланс равен 100 |Cext − Csca| / Csca.",
        "",
        "| ka | Схема | Слои | Время, с | Т-матрица, % | Макс., % | Где | M₁₁ назад, % | LDR назад, % | Баланс, % | Все ≤ 1% |",
        "|---:|:---|---:|---:|---:|---:|:---|---:|---:|---:|:---:|",
    ]
    for row in rows:

        def fmt(key, r=row):
            if key not in r:
                return "—"
            return f"{r[key]:.3g}" if abs(r[key]) < 0.0001 else f"{r[key]:.4f}"

        passed = {True: "да", False: "нет", None: "—"}[row.get("all_within_1pct")]
        peak = (
            f"{row['element']} при {row['angle_deg']:.1f}°" if "element" in row else "—"
        )
        text.append(
            f"| {row['ka']} | {labels.get(row['mode'], 'Постоянный L')} | {row['nr']} | {fmt('total_s')} | {fmt('T_frob_pct')} | {fmt('max_pct')} | {peak} | {fmt('M11_180_pct')} | {fmt('LDR_180_pct')} | {fmt('balance_pct')} | {passed} |"
        )
    for ka in (80, 100):
        pair = {
            r["mode"]: r
            for r in rows
            if r["ka"] == ka and "total_s" in r and r["mode"] in ("sum", "short")
        }
        successful = [
            r
            for r in rows
            if r["ka"] == ka and r.get("all_within_1pct") and "total_s" in r
        ]
        if successful:
            best = min(successful, key=lambda r: r["total_s"])
            name = labels.get(best["mode"], "Постоянный L")
            text.extend(
                [
                    "",
                    f"При ka = {ka} быстрее всего прошёл все три проверки вариант «{name}» с числом слоёв {best['nr']}. Полное время {best['total_s']:.2f} с.",
                ]
            )
        if len(pair) == 2 and pair["sum"]["threads"] == pair["short"]["threads"]:
            ratio = pair["short"]["total_s"] / pair["sum"]["total_s"]
            text.extend(
                [
                    "",
                    f"При ka = {ka} отношение времени быстрой схемы ко времени суммы равно {ratio:.3f}.",
                ]
            )
    return "\n".join(text) + "\n"


def report(base):
    with (base / ".report.lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)
        rows = [row for ka in (80, 100) for row in rows_for(base, ka)]
        csvfile = io.StringIO()
        out = csv.DictWriter(
            csvfile, fieldnames=list(dict.fromkeys(k for row in rows for k in row))
        )
        out.writeheader()
        out.writerows(rows)
        for key, value in [
            ("results.csv", csvfile.getvalue()),
            ("results.md", render(rows)),
        ]:
            temp = base / (key + ".tmp")
            temp.write_text(value)
            temp.replace(base / key)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("base", type=Path)
    report(parser.parse_args().base)
