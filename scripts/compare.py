"""Compare angular Mueller matrices of the same hexagonal column in physical units."""
import argparse
import os
from pathlib import Path
import tempfile

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.backends.backend_pdf import PdfPages
import numpy as np
from scipy.fft import dct

ELEMENTS = ("M11", "M12", "M22", "M33", "M34", "M44")
HEADER = ("theta_deg", *ELEMENTS)


def read_matrix(path):
    with path.open() as stream:
        if tuple(stream.readline().strip().split(",")) != HEADER:
            raise ValueError(f"Expected columns {', '.join(HEADER)} in {path}")
        matrix = np.loadtxt(stream, delimiter=",", ndmin=2)
    if (matrix.shape[1] != len(HEADER) or len(matrix) < 2 or not np.isfinite(matrix).all()
        or not np.all(np.diff(matrix[:, 0]) > 0) or not np.all(matrix[:, 1] > 0)
        or not np.allclose(matrix[[0, -1], 0], [0, 180])):
        raise ValueError(f"Invalid angular matrix in {path}")
    return matrix


def evaluate_iitm(matrix, order, angles):
    # The SO(3) averages for a mirror-symmetric particle are cosine
    # polynomials of degree <= 2L. Evaluate them at the actual MBS nodes.
    theta = matrix[:, 0]
    if len(theta) <= 2 * order or not np.allclose(theta, np.linspace(0, 180, len(theta))):
        raise ValueError("IITM needs a uniform angular grid resolving degree 2L")
    coeff = dct(matrix[:, 1:], type=1, axis=0) / (len(theta) - 1)
    coeff[[0, -1]] *= .5
    coeff = coeff[:2 * order + 1]
    degrees = np.arange(len(coeff))
    original = np.cos(np.deg2rad(theta[:, None]) * degrees) @ coeff
    if np.max(np.abs(original - matrix[:, 1:]) / matrix[:, 1, None]) > 1e-8:
        raise ValueError("The indicated order does not reproduce the IITM input")
    return np.cos(np.deg2rad(angles[:, None]) * degrees) @ coeff


def comparison(iitm, mbs, order, stage, output, title):
    theta = mbs[:, 0]
    ref = evaluate_iitm(iitm, order, theta)
    error = 100 * np.abs(mbs[:, 1:] - ref) / ref[:, :1]
    peaks = np.argmax(error, axis=0)
    worst = np.unravel_index(error.argmax(), error.shape)
    label = {"pilot": "MBS-fast · пилот", "intermediate": "MBS-fast · промежуточный",
             "final": "MBS-fast · итог"}[stage]
    c1, c2 = "#1c5983", "#a73b50"
    output = Path(output)
    output.parent.mkdir(exist_ok=True, parents=True)
    with tempfile.NamedTemporaryFile(dir=output.parent, suffix=".pdf", delete=False) as fp:
        tmp = Path(fp.name)
    try:
        with PdfPages(tmp, metadata={"Title": title}) as pdf:
            for errors in (False, True):
                fig, axes = plt.subplots(2, 3, figsize=(11.69, 8.27))
                fig.subplots_adjust(left=.08, right=.97, top=.80, bottom=.14, wspace=.28, hspace=.45)
                fig.text(.075,.935, "Расхождение по углам" if errors else title, fontsize=20, weight="bold")
                if errors:
                    subtitle = (r"$100\,|M_{ij}^{\rm MBS}-M_{ij}^{\rm IITM}|/M_{11}^{\rm IITM}$, %."
                                f"   Максимум по {len(theta)} углам MBS: {ELEMENTS[worst[1]]}, "
                                f"{error[worst]:.2f}% при {theta[worst[0]]:.2f}°.")
                else:
                    subtitle = f"IITM L={order} и {label}. Интенсивность в мкм²/ср, поляризационные элементы нормированы на свой M₁₁."
                fig.text(.075, .873, subtitle, fontsize=11)
                for j, ax in enumerate(axes.flat):
                    ij = ELEMENTS[j][1:]
                    ax.set_title(rf"$M_{{{ij}}}$" + (r"$\,/\,M_{11}$" if j and not errors else ""), loc="left")
                    if errors:
                        ax.plot(theta, error[:, j], "." if stage=="pilot" else "-", color=c2, lw=1.2, ms=3.5)
                        idx = peaks[j]
                        x, y = theta[idx], error[idx, j]
                        ax.scatter(x, y, marker="D", s=32, facecolor="#e59f33", edgecolor="#523719", zorder=5, clip_on=False)
                        ax.annotate(f"{y:.2f}% · {x:.2f}°", (x, y), xytext=(-5 if x>90 else 5, 6),
                                    textcoords="offset points", ha="right" if x>90 else "left", fontsize=9)
                        ax.set_ylim(0, max(1e-12, 1.27*y))
                        ax.set_ylabel("Ошибка, %")
                    else:
                        for a, method, color, fmt in ((iitm, f"IITM L={order}", c1, "-"),
                                                      (mbs, label, c2, "." if stage=="pilot" else "--")):
                            y = a[:, j+1] if j==0 else a[:, j+1]/a[:, 1]
                            ax.plot(a[:, 0], y, fmt, lw=1.25, ms=4, color=color, label=method)
                        if j==0:
                            ax.set_yscale("log")
                            ax.set_ylabel("мкм²/ср")
                    ax.set(xlim=(0, 180), xticks=np.arange(0,181,30), xlabel="Угол рассеяния, °")
                    ax.grid(alpha=.22)
                if errors:
                    fig.text(.075,.05, f"Опора: IITM L={order}. {label}. Ромб отмечает максимум каждого элемента на вычисленных углах.", fontsize=10)
                else:
                    fig.legend(*axes.flat[0].get_legend_handles_labels(), loc="lower center", ncol=2, frameon=False)
                pdf.savefig(fig)
                plt.close(fig)
        os.replace(tmp, output)
    finally:
        tmp.unlink(missing_ok=True)
    return dict(order=int(order), mbs_stage=stage, angles=len(theta),
                maxima={name:dict(percent=float(error[peaks[j],j]),angle_deg=float(theta[peaks[j]]))
                        for j,name in enumerate(ELEMENTS)})


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("iitm", type=Path)
    parser.add_argument("mbs", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--order", type=int, required=True)
    parser.add_argument("--mbs-stage", choices=("pilot","intermediate","final"), required=True)
    parser.add_argument("--title", default="Сравнение матриц Мюллера")
    args = parser.parse_args()
    comparison(read_matrix(args.iitm),read_matrix(args.mbs),args.order,args.mbs_stage,args.output,args.title)
