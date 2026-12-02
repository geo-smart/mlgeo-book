"""The data slide of lecture 23c: notebook 4.6, cell 4, redrawn at lecture scale.

Two test records of the notebook (a high-SNR and a low-SNR record, chosen by the rule of cell 4: the
first test record with SNR above 15 and the first with SNR below 3), with the clean signal and the
P and S arrival times. The parameter draws repeat the notebook's make_records (cell 3, seed 0) in the
same order, so the records are the notebook's records 701 and 702. No training.

Writes figs/lec23c_encdec/data.png. Run from the repository root (a few seconds):
    pixi run python book/slides/2026/figscripts/lec23c_data.py
"""
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402

import mlgeo_synth  # noqa: E402

FIGS = Path(__file__).resolve().parent.parent / "figs" / "lec23c_encdec"
FS, DURATION = 25.0, 32.0                      # notebook cell 1
NS = int(FS * DURATION)
t = np.arange(NS) / FS
plt.rcParams.update({"font.size": 20, "axes.titlesize": 22})
MUTED = "#6e675c"


def record_params(n, seed, noise_colors=(0.0, 2.0)):
    """The parameter draws of make_records (notebook cell 3), in the same order."""
    rng = np.random.default_rng(seed)
    rows = []
    for _ in range(n):
        rows.append(dict(magnitude=rng.uniform(1, 3), distance_km=rng.uniform(5, 60),
                         snr=float(np.exp(rng.uniform(np.log(1.5), np.log(30)))),
                         noise_color=float(rng.uniform(*noise_colors)), seed=int(rng.integers(2**31))))
    return rows


params = record_params(1100, seed=0)
te = np.arange(700, 1100)
snr = np.array([p["snr"] for p in params])
picks = [int(te[np.argmax(snr[te] > 15)]), int(te[np.argmax(snr[te] < 3)])]

fig, axes = plt.subplots(2, 1, figsize=(17, 7.6), sharex=True)
for ax, i in zip(axes, picks):
    kw = params[i]
    _, x, info = mlgeo_synth.synthetic_seismogram(DURATION, FS, **kw)
    _, c, _ = mlgeo_synth.synthetic_seismogram(DURATION, FS, **{**kw, "snr": 1e12})
    s = x.std()
    ax.plot(t, x / s, color="#AAAAAA", lw=1.2, label="recorded")
    ax.plot(t, c / s, color="#222222", lw=1.5, label="clean signal")
    ax.axvline(info["t_p"], color="#4477AA", lw=3, label="P arrival")
    ax.axvline(info["t_s"], color="#EE6677", lw=3, label="S arrival")
    ax.set_title(f"test record {i}: M{kw['magnitude']:.1f} at {kw['distance_km']:.0f} km, "
                 f"SNR {kw['snr']:.1f}, noise color {kw['noise_color']:.1f}", loc="left")
    ax.set_yticks([])
    ax.spines[["top", "right", "left"]].set_visible(False)
    print(i, {k: round(v, 2) for k, v in kw.items() if k != "seed"}, "t_p", round(info["t_p"], 2),
          "t_s", round(info["t_s"], 2))
axes[0].legend(loc="upper right", ncol=4, frameon=False, fontsize=19, bbox_to_anchor=(1.0, 1.45))
axes[1].set_xlabel("time (s), 25 samples per second")
fig.text(0.01, -0.02, "Synthetic (mlgeo_synth), one vertical station; records of notebook 4.6, cell 4. "
         "Noise color 0: white; 2: mostly low frequencies, as the ocean microseism.",
         ha="left", va="top", fontsize=18, color=MUTED)
fig.tight_layout()
fig.savefig(FIGS / "data.png", dpi=110, bbox_inches="tight", pad_inches=0.15, facecolor="white")
print("wrote data.png")
