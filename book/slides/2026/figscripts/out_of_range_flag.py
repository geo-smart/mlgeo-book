"""Slide figure: error and ensemble disagreement across the training bound
(lecture 25, book 4.7 §6.4).

Left: error rate per compositional-range bin. Right: mean ensemble
disagreement per bin. Bins are the distance of a test sample's SiO2 from
its rock type's mean, in standard deviations; the training bound (1 standard
deviation) is where the mapped range of the field campaign ends. Both
quantities rise past it.

Every number is copied from the executed outputs of
book/Chapter4-DeepLearning/mlgeo_4.7_ModelTraining.ipynb (Section 6.4
out-of-range table: n / error rate / mean disagreement per range bin, and
); re-verify there after any
notebook re-run. Data: synthetic lithology table (mlgeo_synth.geochem_table).

Regenerate: pixi run python book/slides/2026/figscripts/out_of_range_flag.py
"""
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402  (backend must be set first)
import numpy as np  # noqa: E402

plt.rcParams.update({
    "font.size": 20, "axes.titlesize": 23, "axes.titleweight": "bold",
    "axes.labelsize": 21, "xtick.labelsize": 20, "ytick.labelsize": 18,
})

# Executed-notebook numbers (Section 6.4 ood_table).
n = [2046, 824, 130]
bins = [f"{name}\nn = {k}" for name, k in
        zip(["within 1\n(trained)", "1 to 2", "more than 2"], n)]
error_rate = np.array([0.050, 0.076, 0.085])
disagreement = np.array([0.011, 0.015, 0.019])

fig, (axl, axr) = plt.subplots(1, 2, figsize=(15, 5.9), sharex=True,
                               gridspec_kw={"wspace": 0.32})

for ax, vals, color, ylabel, title in [
    (axl, error_rate, "#b3402a", "fraction of test samples wrong",
     "Error rate"),
    (axr, disagreement, "#1f77b4", "mean ensemble disagreement",
     "Mean disagreement of the 5 members"),
]:
    bars = ax.bar(bins, vals, color=color, width=0.5)
    for b, v in zip(bars, vals):
        ax.text(b.get_x() + b.get_width() / 2, v * 1.03, f"{v:.3f}",
                ha="center", va="bottom", fontsize=22, fontweight="bold")
    ax.set_ylabel(ylabel)
    ax.set_title(title, loc="left")
    ax.set_ylim(0, vals.max() * 1.55)
    ax.spines[["top", "right"]].set_visible(False)
    ax.axvline(0.5, color="#3a3630", lw=2, ls="--",
               ymax=0.99 if ax is axl else 0.62)
    ax.text(0.44, vals.max() * 0.5, "training bound", fontsize=17,
            color="#3a3630", ha="right", rotation=90, va="center")

for ax in (axl, axr):
    ax.set_xlabel("SiO2 distance from the rock type's mean\n(standard deviations)")

fig.suptitle("Trained on SiO2 within 1 standard deviation of each rock type's mean;\n"
             "tested on a new draw over the full range (synthetic, mlgeo_synth)",
             x=0.01, y=0.995, ha="left", va="top",
             fontsize=18, fontweight="normal", color="#6e675c")
fig.tight_layout(rect=(0, 0, 1, 0.88), w_pad=2.5)
fig.subplots_adjust(top=0.80)

out = (Path(__file__).resolve().parent.parent / "figs" / "mlgeo_4.7_ModelTraining"
       / "out_of_range_slide.png")
out.parent.mkdir(parents=True, exist_ok=True)
fig.savefig(out, dpi=130, bbox_inches="tight", pad_inches=0.05)
print(f"wrote {out}")
