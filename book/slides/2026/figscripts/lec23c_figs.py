"""Cartoons for lecture 23c (encoder-decoders), tied to notebook 4.6 (mlgeo_4.6_AutoEncoder.ipynb).

Sources of the numbers on the figures:
- figs/lec23c_encdec/numbers.json: values dumped from a full execution of notebook 4.6 (seeds 0, 1, 2);
  its "_source" entry gives the notebook cell of each value. Every shape, weight count, error and
  percentage printed on a figure is read from this file; derived values (sums, ratios, the 0.64 s
  bottleneck spacing) are computed here from it.
- Recomputed here with the notebook's own code, no training: the example records drawn as icons
  (the notebook's make_records draws, mlgeo_synth.synthetic_seismogram, seed 0 for the test record with
  SNR nearest 6, as in notebook cell 37; seed 1 and default_rng(5) for the masked record of cell 40) and
  the Gaussian label traces (sigma 0.2 s). These are data and targets, never network outputs.
- Redrawn paper figures (figure 7): channel counts and sizes read on the figures of the arXiv versions
  (U-Net, arXiv:1505.04597 Fig. 1; PhaseNet, arXiv:1803.03211 Fig. 5) and the descriptions in
  figs/lec23c_encdec/papers/SOURCES.md. Years on the timeline: year of the journal or proceedings,
  arXiv year for preprints (Prithvi 2023).
- No figure carries its own source line: the credits and the notebook cells are on the slides (.credit),
  where the type is larger.

Figures (figs/lec23c_encdec/):
 1. anatomy.png            the notebook's encoder-decoder, channels x samples per block, bottleneck highlighted
 2. skip.png               the same with skip connections (U-Net): what the skips and the bottleneck carry
 3. multitask.png          one encoder, two decoders (clean waveform; P, S, no-arrival), the combined loss
 4. pretrain_finetune.png  masked pretraining without labels, then the picker on 20 labeled records
 5. moe_vs_unet.png        U-Net (all paths on) / mixture of experts (learned router) / multi-task decoders (all on)
 6. timeline.png           from the autoencoder (2006) to Earth-science foundation models (2025)
 8. denoise_board.png, pick_board.png   the two leaderboards: bar = mean of 3 seeds, dot = one seed
 7. after_*.png            redrawn cartoons of paper figures that cannot be reproduced:
                           after_hinton2006_autoencoder.png, after_ronneberger2015_unet.png,
                           after_zhu2019_phasenet.png, after_zhu2019_deepdenoiser.png,
                           after_shazeer2017_moe.png

Regenerate (from the repository root, a few seconds):
    pixi run python book/slides/2026/figscripts/lec23c_figs.py
"""
import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
from matplotlib.patches import FancyArrowPatch, FancyBboxPatch, Polygon, Rectangle  # noqa: E402

import mlgeo_synth  # noqa: E402

HERE = Path(__file__).resolve().parent
FIGS = HERE.parent / "figs" / "lec23c_encdec"
FIGS.mkdir(parents=True, exist_ok=True)
N = json.loads((FIGS / "numbers.json").read_text())
plt.rcParams.update({"font.size": 20, "axes.titlesize": 22, "axes.titleweight": "bold"})
INK, MUTED, LIGHT = "#26241f", "#6e675c", "#e8e4dc"
ENC, DEC, LAT, SKIP, ROUTE, RED = "#0072B2", "#009E73", "#E69F00", "#D55E00", "#CC79A7", "#D55E00"
DEC2 = "#56B4E9"
P_C, S_C, NO_C = "#4477AA", "#EE6677", "#8a857c"   # colors of P and S in the notebook's figures


def save(fig, name):
    fig.savefig(FIGS / name, dpi=110, bbox_inches="tight", pad_inches=0.15, facecolor="white")
    plt.close(fig)
    print("wrote", name)


def canvas(w, h, xmax, ymax):
    fig = plt.figure(figsize=(w, h))
    ax = fig.add_axes([0, 0, 1, 1])        # data units map to inches: xmax / w units per inch
    ax.set_xlim(0, xmax); ax.set_ylim(0, ymax); ax.axis("off")
    return fig, ax


def arrow(ax, p, q, color=INK, lw=2.5, ms=22, rad=0.0, ls="-", z=4):
    ax.add_patch(FancyArrowPatch(p, q, arrowstyle="-|>", mutation_scale=ms, color=color, lw=lw,
                                 linestyle=ls, connectionstyle=f"arc3,rad={rad}", zorder=z))


def box(ax, x, y, w, h, text, fc, fs=20, tc="white", ec="none", lw=2, weight="bold", ls="-"):
    ax.add_patch(FancyBboxPatch((x, y), w, h, boxstyle="round,pad=0.02,rounding_size=0.2", fc=fc, ec=ec,
                                lw=lw, ls=ls, zorder=2))
    ax.text(x + w / 2, y + h / 2, text, ha="center", va="center", fontsize=fs, color=tc, weight=weight, zorder=3)


def trapezoid(ax, x0, x1, yc, h0, h1, color, text="", fs=20, alpha=1.0, hatch=None):
    ax.add_patch(Polygon([[x0, yc - h0 / 2], [x1, yc - h1 / 2], [x1, yc + h1 / 2], [x0, yc + h0 / 2]],
                         fc=color, ec="white" if hatch else "none", alpha=alpha, hatch=hatch, zorder=2, lw=0))
    if text:
        ax.text((x0 + x1) / 2, yc, text, ha="center", va="center", fontsize=fs, color="white", weight="bold", zorder=3)


def wave(ax, x0, y0, w, h, y, color=INK, lw=1.6, frame=True, ylim=None, tt=None, **kw):
    """Draw the series y inside the rectangle (x0, y0, w, h) of data coordinates."""
    tt = np.linspace(0, 1, len(y)) if tt is None else (tt - tt[0]) / (tt[-1] - tt[0])
    lo, hi = (np.nanmin(y), np.nanmax(y)) if ylim is None else ylim
    yy = (np.asarray(y) - lo) / (hi - lo)
    ax.plot(x0 + w * tt, y0 + 0.06 * h + 0.88 * h * yy, color=color, lw=lw, zorder=3, **kw)
    if frame:
        ax.add_patch(Rectangle((x0, y0), w, h, fill=False, ec=LIGHT, lw=1.5, zorder=1))


# ------------------------------------------------------------------ the example records (data, not outputs)
FS, DURATION = N["setup"]["fs_hz"], N["setup"]["duration_s"]
NS = N["setup"]["samples"]
SIGMA = N["setup"]["gaussian_label_sigma_s"]
t = np.arange(NS) / FS


def record_params(n, seed, noise_colors=(0.0, 2.0)):
    """The parameter draws of the notebook's make_records (cell 3), in the same order."""
    rng = np.random.default_rng(seed)
    rows = []
    for _ in range(n):
        rows.append(dict(magnitude=rng.uniform(1, 3), distance_km=rng.uniform(5, 60),
                         snr=float(np.exp(rng.uniform(np.log(1.5), np.log(30)))),
                         noise_color=float(rng.uniform(*noise_colors)), seed=int(rng.integers(2**31))))
    return rows


def build(kw):
    _, x, info = mlgeo_synth.synthetic_seismogram(DURATION, FS, **kw)
    _, c, _ = mlgeo_synth.synthetic_seismogram(DURATION, FS, **{**kw, "snr": 1e12})
    s = x.std()
    return x / s, c / s, info


n_tr, n_va, n_te = N["setup"]["n_train"], N["setup"]["n_validation"], N["setup"]["n_test"]
params = record_params(n_tr + n_va + n_te, seed=0)
te = np.arange(n_tr + n_va, n_tr + n_va + n_te)
k_ex = int(te[np.argmin([abs(params[k]["snr"] - 6) for k in te])])     # as notebook cell 37
noisy_ex, clean_ex, info_ex = build(params[k_ex])
tp_ex, ts_ex = info_ex["t_p"], info_ex["t_s"]
snr_ex = params[k_ex]["snr"]
P_lab = np.exp(-(t - tp_ex) ** 2 / (2 * SIGMA ** 2))
S_lab = np.exp(-(t - ts_ex) ** 2 / (2 * SIGMA ** 2))
NO_lab = np.clip(1 - P_lab - S_lab, 0, None)
lab_sum = P_lab + S_lab + NO_lab
P_lab, S_lab, NO_lab = P_lab / lab_sum, S_lab / lab_sum, NO_lab / lab_sum

# the first unlabeled record of section 6 (notebook cell 40) and its four hidden 1-s stretches
un_x, _, _ = build(record_params(1, seed=1)[0])
hidden = np.zeros(NS)
for start in np.random.default_rng(5).integers(0, NS - 25, 4):
    hidden[start:start + 25] = 1

SH = N["shapes"]
W = N["weights"]
shape = {k: tuple(v[1:]) for k, v in SH.items()}     # (channels, samples)


def chw(c):
    return 0.35 + 0.07 * c        # drawn width of a block of c channels


# ------------------------------------------------------------------ 1. anatomy
order = ["input", "encoder block 1", "encoder block 2", "encoder block 3", "encoder block 4", "bottleneck (b=8)",
         "decoder block 1", "decoder block 2", "decoder block 3", "decoder block 4"]
blocks = [shape[k] for k in order] + [(1, NS)]        # last: the output convolution, 1 channel (cell 11)
colors = [MUTED] + [ENC] * 4 + [LAT] + [DEC] * 4 + [MUTED]
fig, ax = canvas(17, 7.6, 34, 15.2)
yc, H = 8.0, 9.0
x = 4.3
xs = []
for (c, s), col in zip(blocks, colors):
    w, h = chw(c), H * s / NS
    if col == LAT:
        ax.add_patch(FancyBboxPatch((x - 0.35, yc - h / 2 - 0.35), w + 0.7, h + 0.7, boxstyle="round,pad=0,rounding_size=0.2",
                                    fc="#fbe3b0", ec=LAT, lw=2.5, zorder=1))
    ax.add_patch(Rectangle((x, yc - h / 2), w, h, fc=col, ec="none", zorder=2))
    ax.text(x + w / 2, yc + h / 2 + 0.2 + (0.35 if col == LAT else 0), f"{c}", ha="center", va="bottom", fontsize=20,
            weight="bold", color=INK)
    ax.text(x + w / 2, yc - h / 2 - 0.2 - (0.35 if col == LAT else 0), f"{s}", ha="center", va="top", fontsize=20,
            color=MUTED)
    xs.append((x, w))
    x += w + 1.25
for (x0, w0), (x1, _) in zip(xs[:-1], xs[1:]):
    arrow(ax, (x0 + w0 + 0.08, yc), (x1 - 0.08, yc), lw=2, ms=16)
# record icons at both ends (data: the clean signal is the input and the target of the autoencoder)
wave(ax, 0.1, yc - 1.4, 3.3, 2.8, clean_ex, INK, lw=1.2)
ax.text(1.75, yc + 1.7, "record", ha="center", va="bottom", fontsize=20, weight="bold")
arrow(ax, (3.45, yc), (xs[0][0] - 0.08, yc), lw=2, ms=16)
xe = xs[-1][0] + xs[-1][1]
arrow(ax, (xe + 0.08, yc), (xe + 0.75, yc), lw=2, ms=16)
wave(ax, xe + 0.8, yc - 1.4, 3.3, 2.8, clean_ex, INK, lw=1.2)
ax.text(xe + 2.45, yc + 1.7, "same length", ha="center", va="bottom", fontsize=20, weight="bold")
# brackets
for i0, i1, label, col in [(1, 4, "encoder: length halves", ENC), (6, 9, "decoder: length doubles", DEC)]:
    a, b = xs[i0][0], xs[i1][0] + xs[i1][1]
    ax.plot([a, a, b, b], [13.55, 13.8, 13.8, 13.55], color=col, lw=2.5)
    ax.text((a + b) / 2, 13.95, label, ha="center", va="bottom", fontsize=21, color=col, weight="bold")
bc, bs = shape["bottleneck (b=8)"]
ae8 = N["autoencoder"]["b=8"]
xb = xs[5][0] + xs[5][1] / 2
ax.text(xb, 2.25, f"bottleneck: {bc} × {bs} = {bc * bs} numbers", ha="center", va="center", fontsize=21,
        color="#a06d00", weight="bold")
ax.text(xb, 1.2, f"{ae8['compression_ratio']:g} times fewer than the {NS} of the record", ha="center", va="center",
        fontsize=19, color=MUTED)
ax.text(0.1, 0.3, "above a block: channels;  below: samples (25 per second)", ha="left", va="center", fontsize=18,
        color=MUTED)
save(fig, "anatomy.png")

# ------------------------------------------------------------------ 2. skip connections (U-Net)
fig, ax = canvas(17, 9.0, 34, 18)
lev_y = {NS: 14.6, NS // 2: 11.6, NS // 4: 8.6, NS // 8: 5.6, NS // 16: 2.6}
bh = 1.5
enc_keys = ["input", "encoder block 1", "encoder block 2", "encoder block 3", "encoder block 4"]
enc_x = [3.2, 5.0, 6.9, 8.9, 10.9]
enc_pos = {}
for k, xx in zip(enc_keys, enc_x):
    c, s = shape[k]
    w = chw(c)
    ax.add_patch(Rectangle((xx, lev_y[s] - bh / 2), w, bh, fc=MUTED if k == "input" else ENC, ec="none", zorder=2))
    ax.text(xx + w / 2, lev_y[s] + bh / 2 + 0.12, f"{c}", ha="center", va="bottom", fontsize=19, weight="bold")
    enc_pos[s] = (xx, w)
for (s0, (x0, w0)), (s1, (x1, w1)) in zip(list(enc_pos.items())[:-1], list(enc_pos.items())[1:]):
    arrow(ax, (x0 + w0 + 0.05, lev_y[s0] - bh / 2 + 0.2), (x1 - 0.08, lev_y[s1] + 0.2), color=ENC, lw=2, ms=16)
c, s = shape["bottleneck (b=8)"]
xbn = 14.4
ax.add_patch(FancyBboxPatch((xbn - 0.3, lev_y[s] - bh / 2 - 0.3), chw(c) + 0.6, bh + 0.6,
                            boxstyle="round,pad=0,rounding_size=0.2", fc="#fbe3b0", ec=LAT, lw=2.5, zorder=1))
ax.add_patch(Rectangle((xbn, lev_y[s] - bh / 2), chw(c), bh, fc=LAT, ec="none", zorder=2))
ax.text(xbn + chw(c) / 2, lev_y[s] + bh / 2 + 0.4, f"{c}", ha="center", va="bottom", fontsize=19, weight="bold")
x4, w4 = enc_pos[NS // 16]
arrow(ax, (x4 + w4 + 0.05, lev_y[s]), (xbn - 0.35, lev_y[s]), color=ENC, lw=2, ms=16)
# decoder: each block, then the copy of the encoder output of the same length (white box)
dec_keys = ["decoder block 1", "decoder block 2", "decoder block 3", "decoder block 4"]
dec_x = [17.4, 19.6, 21.9, 24.0]
prev = (xbn + chw(c) / 2, lev_y[s] + bh / 2 + 0.3)
for k, xx in zip(dec_keys, dec_x):
    cd, sd = shape[k]
    xe_, we_ = enc_pos[sd]
    ce = shape[enc_keys[list(enc_pos).index(sd)]][0]
    wd, ws = chw(cd), chw(ce)
    yb = lev_y[sd]
    arrow(ax, prev, (xx + wd / 2, yb - bh / 2 - 0.05), color=DEC, lw=2, ms=16)
    ax.add_patch(Rectangle((xx, yb - bh / 2), wd, bh, fc=DEC, ec="none", zorder=2))
    ax.add_patch(Rectangle((xx + wd, yb - bh / 2), ws, bh, fc="white", ec=ENC, lw=2, zorder=2))
    ax.text(xx + (wd + ws) / 2, yb + bh / 2 + 0.12, f"{cd} + {ce}", ha="center", va="bottom", fontsize=19,
            weight="bold")
    arrow(ax, (xe_ + we_ + 0.1, yb), (xx - 0.1, yb), color=SKIP, lw=3, ms=20)
    prev = (xx + (wd + ws) / 2, yb + bh / 2 + 0.6)
# output
xo = 26.4
ax.add_patch(Rectangle((xo, lev_y[NS] - bh / 2), chw(1), bh, fc=MUTED, ec="none", zorder=2))
ax.text(xo + chw(1) / 2, lev_y[NS] + bh / 2 + 0.12, "1", ha="center", va="bottom", fontsize=19, weight="bold")
arrow(ax, (dec_x[-1] + chw(8) + chw(1) + 0.05, lev_y[NS]), (xo - 0.08, lev_y[NS]), lw=2, ms=16)
for s_, y_ in lev_y.items():
    ax.text(1.9, y_, f"{s_}", ha="right", va="center", fontsize=19, color=MUTED)
ax.text(1.9, 16.6, "samples", ha="right", va="center", fontsize=19, color=MUTED)
ax.text(15.5, 16.6, "skip: copy the encoder output, join it to the decoder's channels", ha="center",
        va="center", fontsize=20, color=SKIP, weight="bold")
# what each path carries: the clean example record at full rate, and its rms over 16 samples
win = (t >= tp_ex - 2) & (t <= ts_ex + 4)
step = NS // shape["bottleneck (b=8)"][1]
rms16 = np.sqrt((clean_ex ** 2).reshape(-1, step).mean(1))
t16 = (np.arange(len(rms16)) + 0.5) * step / FS
w16 = (t16 >= tp_ex - 2) & (t16 <= ts_ex + 4)
lim = (-np.abs(clean_ex[win]).max(), np.abs(clean_ex[win]).max())
wave(ax, 28.3, 12.4, 5.6, 3.6, clean_ex[win], INK, lw=1.2, tt=t[win], ylim=lim)
ax.plot([28.3 + 5.6 * (tp_ex - t[win][0]) / (t[win][-1] - t[win][0])] * 2, [12.5, 15.9], color=P_C, lw=2, zorder=4)
ax.text(31.1, 12.15, f"{NS} samples, {1 / FS:.2f} s apart:\nthe timing of the P onset", ha="center", va="top",
        fontsize=19, color=SKIP)
wave(ax, 28.3, 3.6, 5.6, 3.6, rms16[w16], LAT, lw=2.5, tt=t16[w16], ylim=(0, lim[1]), drawstyle="steps-mid")
ax.text(31.1, 3.35, f"{shape['bottleneck (b=8)'][1]} samples, {step / FS:.2f} s apart:\nwhere the energy is (context)",
        ha="center", va="top", fontsize=19, color="#a06d00")
ax.text(31.1, 7.5, "for example: rms over 16 samples", ha="center", va="bottom", fontsize=18, color=MUTED)
arrow(ax, (xbn + chw(8) + 0.4, lev_y[NS // 16]), (28.2, 4.8), color=LAT, lw=2, ms=14, rad=0.12)
dl = N["denoise_leaderboard"]
u, e = dl["U-Net (encoder-decoder with skips)"], dl["encoder-decoder, no skips"]
ax.text(0.2, 0.5, f"denoising, test error (3 seeds):  no skips {e['error']:.3f} ± {e['± std (3 seeds)']:.3f}  →  "
        f"with skips {u['error']:.3f} ± {u['± std (3 seeds)']:.3f};  {int(e['weights']):,} → {int(u['weights']):,} weights",
        ha="left", va="center", fontsize=19, color=INK)
save(fig, "skip.png")

# ------------------------------------------------------------------ 3. multi-task
fig, ax = canvas(17, 8.6, 34, 17.2)
wave(ax, 0.1, 7.2, 4.2, 2.8, noisy_ex, MUTED, lw=1.0)
ax.text(2.2, 10.2, "recorded", ha="center", va="bottom", fontsize=20, weight="bold")
arrow(ax, (4.4, 8.6), (5.1, 8.6), lw=2, ms=16)
trapezoid(ax, 5.2, 9.6, 8.6, 6.0, 2.0, ENC, "shared\nencoder", fs=20)
ax.add_patch(Rectangle((9.8, 7.9), 0.7, 1.4, fc=LAT, ec="none", zorder=2))
for yd, col, lab in [(13.2, DEC, "decoder 1"), (4.0, DEC2, "decoder 2")]:
    arrow(ax, (10.6, 8.6 + (0.4 if yd > 8 else -0.4)), (11.4, yd + (-0.6 if yd > 8 else 0.6)), color=col, lw=2.5, ms=18)
    trapezoid(ax, 11.5, 15.7, yd, 1.8, 4.2, col)
    ax.text(13.6, yd + (2.4 if yd > 8 else -2.4), lab, ha="center", va="bottom" if yd > 8 else "top", fontsize=20,
            weight="bold", color=col)
    arrow(ax, (7.4, 8.6 + (2.2 if yd > 8 else -2.2)), (11.6, yd + (-1.2 if yd > 8 else 1.2)), color=SKIP, lw=1.8,
          ms=14, ls="--", rad=-0.15 if yd > 8 else 0.15)
ax.text(7.4, 12.5, "skips to\nboth", ha="center", va="center", fontsize=18, color=SKIP)
# targets (data, not network outputs)
win = (t >= tp_ex - 3) & (t <= ts_ex + 5)
wave(ax, 16.6, 11.8, 6.2, 2.8, clean_ex[win], INK, lw=1.4, tt=t[win])
ax.text(19.7, 14.85, "clean signal", ha="center", va="bottom", fontsize=20, weight="bold")
ax.text(19.7, 11.55, f"1 × {shape['decoder block 4'][1]} samples", ha="center", va="top", fontsize=18, color=MUTED)
ax.add_patch(Rectangle((16.6, 2.6), 6.2, 2.8, fill=False, ec=LIGHT, lw=1.5))
for yv, col in [(P_lab, P_C), (S_lab, S_C), (NO_lab, NO_C)]:
    wave(ax, 16.6, 2.6, 6.2, 2.8, yv[win], col, lw=2.2, tt=t[win], ylim=(0, 1), frame=False)
ax.text(16.7, 5.65, "P", color=P_C, fontsize=20, weight="bold", va="bottom")
ax.text(17.6, 5.65, "S", color=S_C, fontsize=20, weight="bold", va="bottom")
ax.text(18.5, 5.65, "no arrival", color=NO_C, fontsize=20, weight="bold", va="bottom")
ax.text(19.7, 2.35, f"3 × {shape['decoder block 4'][1]} samples,\nGaussians of σ = {SIGMA:g} s", ha="center",
        va="top", fontsize=18, color=MUTED)
for yd in (13.2, 4.0):
    arrow(ax, (15.8, yd), (16.5, yd), lw=2, ms=16)
ax.text(19.7, 16.4, "targets", ha="center", va="center", fontsize=19, color=MUTED)
# the loss
box(ax, 24.0, 6.4, 9.8, 5.2, "", "white", ec=INK, lw=2)
ax.text(28.9, 10.4, r"$\mathcal{L} = \mathcal{L}_{wave} + \lambda\,\mathcal{L}_{pick}$", ha="center", va="center",
        fontsize=26, zorder=3)
ax.text(28.9, 8.0, "wave: squared error\npick: cross-entropy, every sample\nλ = 1", ha="center", va="center",
        fontsize=18, color=MUTED, zorder=3, linespacing=1.3)
arrow(ax, (22.9, 13.2), (25.5, 11.7), color=DEC, lw=2.5, ms=18)
arrow(ax, (22.9, 4.0), (25.5, 6.3), color=DEC2, lw=2.5, ms=18)
arrow(ax, (23.9, 8.4), (10.7, 8.4), color=RED, lw=2.5, ms=20, ls=(0, (4, 3)))
ax.text(17.2, 8.75, "gradients of both losses → the shared encoder", ha="center", va="bottom", fontsize=18,
        color=RED)
mt = N["pick_per_seed"]["multi-task (U-Net, shared encoder, 2 decoders)"]
two = W["U-Net b=8"] + W["picker U-Net"]
ax.text(24.0, 16.4, f"{W['multi-task U-Net']:,} weights for both tasks", ha="left", va="center", fontsize=19)
ax.text(24.0, 15.4, f"two U-Nets: {W['U-Net b=8']:,} + {W['picker U-Net']:,} = {two:,}", ha="left", va="center",
        fontsize=19, color=MUTED)
ax.text(24.0, 4.6, "P picks within 0.5 s, by seed:", ha="left", va="center", fontsize=19)
ax.text(24.0, 3.6, ",  ".join(f"{r['pct_P_within_0.5s']:.1f}%" for r in mt), ha="left", va="center",
        fontsize=19, color=MUTED)
ax.text(24.0, 2.6, f"seed 2: {mt[2]['pct_P_picks_within_0.5s_of_S']:.1f}% of P picks on S", ha="left",
        va="center", fontsize=18, color=MUTED)
save(fig, "multitask.png")

# ------------------------------------------------------------------ 4. pretrain, then fine-tune
pre = N["pretraining"]
fl = N["few_label_leaderboard"]
fig = plt.figure(figsize=(17, 9.4))
ax = fig.add_axes([0.0, 0.06, 0.57, 0.92])
ax.set_xlim(0, 19.4); ax.set_ylim(0, 16); ax.axis("off")
ax.text(0.1, 15.4, f"1. pretrain: {pre['masked_records']:,} records, no arrival times", ha="left", va="center",
        fontsize=22, weight="bold", color=ENC)
masked = np.where(hidden == 1, 0.0, un_x)
lim = (-np.abs(un_x).max(), np.abs(un_x).max())
wave(ax, 0.1, 10.6, 5.6, 3.0, masked, INK, lw=1.0, ylim=lim)
for s0 in np.flatnonzero(np.diff(np.r_[0, hidden]) == 1):
    ax.add_patch(Rectangle((0.1 + 5.6 * s0 / NS, 10.6), 5.6 * 25 / NS, 3.0, fc=SKIP, alpha=0.18, ec="none", zorder=2))
ax.text(2.9, 10.3, "four 1-s stretches set to 0", ha="center", va="top", fontsize=18, color=SKIP)
arrow(ax, (5.9, 12.1), (6.6, 12.1), lw=2, ms=16)
trapezoid(ax, 6.7, 8.8, 12.1, 3.4, 1.2, ENC, "enc.", fs=18)
trapezoid(ax, 8.9, 11.0, 12.1, 1.2, 3.4, NO_C, "dec.", fs=18)
arrow(ax, (11.2, 12.1), (11.9, 12.1), lw=2, ms=16)
wave(ax, 12.0, 10.6, 5.6, 3.0, un_x, INK, lw=1.0, ylim=lim)
ax.text(14.8, 10.3, "target: the record;\nloss on the hidden samples", ha="center", va="top", fontsize=18, color=MUTED)
ax.text(0.1, 7.6, f"2. fine-tune the picker: {pre['labeled_train']} labeled records", ha="left", va="center",
        fontsize=22, weight="bold", color=DEC)
ax.text(0.1, 6.6, "the encoder starts from stage 1", ha="left", va="center", fontsize=19, color=ENC)
for x0, title, hatch, nw in [(1.0, "fine-tuned", None, W["picker U-Net"]),
                             (11.3, "encoder frozen", "///", W["picker trained weights, encoder frozen"])]:
    trapezoid(ax, x0 + 0.6, x0 + 3.2, 3.4, 3.4, 1.2, ENC, "" if hatch else "enc.", fs=18,
              alpha=0.45 if hatch else 1.0, hatch=hatch)
    if hatch:
        ax.text(x0 + 1.9, 3.4, "enc.", ha="center", va="center", fontsize=18, color=ENC, weight="bold", zorder=4)
    trapezoid(ax, x0 + 3.3, x0 + 5.9, 3.4, 1.2, 3.4, DEC, "picker", fs=17)
    ax.text(x0 + 3.25, 5.3, title, ha="center", va="bottom", fontsize=21, weight="bold")
    ax.text(x0 + 3.25, 1.2, f"{nw:,} of {W['picker U-Net']:,}\nweights updated", ha="center", va="center",
            fontsize=19, color=MUTED)
ax2 = fig.add_axes([0.75, 0.15, 0.24, 0.72])
fps = N["few_label_per_seed"]
rows = [("STA/LTA", "STA/LTA (no training)", None, NO_C),
        ("from scratch", "from scratch, 20 labeled records", "from scratch", MUTED),
        ("masked, frozen", "masked pretraining, encoder frozen, 20 labeled records", "masked pretraining, encoder frozen", ENC),
        ("masked, fine-tuned", "masked pretraining, fine-tuned, 20 labeled records", "masked pretraining, fine-tuned", ENC),
        ("denoising, fine-tuned", "denoising pretraining, fine-tuned, 20 labeled records", "denoising pretraining, fine-tuned",
         DEC),
        ("500 labels", "reference: picker alone, 500 labeled records (section 5)", None, INK)]
rng_j = np.random.default_rng(0)            # vertical jitter of the dots, for legibility only
for i, (lab, key, runs_key, col) in enumerate(rows):
    v = fl[key]["% P picks within 0.5 s"]
    hatch = "///" if "frozen" in lab else None
    ax2.barh(i, v, color=col, alpha=0.3, hatch=hatch, edgecolor="white", height=0.7)
    if runs_key:
        vals = [r["pct_P_within_0.5s"] for r in fps[runs_key]]
        ax2.scatter(vals, i + rng_j.uniform(-0.22, 0.22, len(vals)), s=55, color=col, edgecolor="white", zorder=3)
    elif key.startswith("reference"):
        vals = [r["pct_P_within_0.5s"] for r in N["pick_per_seed"]["picker alone (U-Net, 1 decoder)"]]
        ax2.scatter(vals, [i] * len(vals), s=55, color=col, edgecolor="white", zorder=3)
    ax2.text(101, i, f"{v:.1f}", va="center", fontsize=19)
ax2.set_yticks(range(len(rows)), [r[0] for r in rows], fontsize=19)
ax2.set_xlim(0, 100)
ax2.set_xlabel("% P picks within 0.5 s", fontsize=19)
ax2.tick_params(axis="x", labelsize=18)
ax2.spines[["top", "right"]].set_visible(False)
ax2.set_title("test; bar: mean, dot: one run", fontsize=19, loc="left")
save(fig, "pretrain_finetune.png")

# ------------------------------------------------------------------ 5. mixture of experts vs U-Net vs multi-task decoders
moe = N["mixture_of_experts"]
fig = plt.figure(figsize=(17, 8.8))
# (a) U-Net: every path, every record
ax = fig.add_axes([0.0, 0.08, 0.31, 0.86]); ax.set_xlim(0, 10); ax.set_ylim(0, 14); ax.axis("off")
ax.set_title("U-Net", fontsize=24, color=INK)
ys = [11.0, 8.4, 5.8]
for i, y_ in enumerate(ys):
    ax.add_patch(Rectangle((0.6 + 0.9 * i, y_ - 0.6), 1.0, 1.2, fc=ENC, zorder=2))
    ax.add_patch(Rectangle((8.4 - 0.9 * i, y_ - 0.6), 1.0, 1.2, fc=DEC, zorder=2))
    arrow(ax, (1.7 + 0.9 * i, y_), (8.3 - 0.9 * i, y_), color=SKIP, lw=3, ms=18)
    if i < 2:
        arrow(ax, (1.1 + 0.9 * i, y_ - 0.65), (1.9 + 0.9 * i, ys[i + 1] + 0.65), color=ENC, lw=2, ms=14)
        arrow(ax, (8.0 - 0.9 * i, ys[i + 1] + 0.65), (8.8 - 0.9 * i, y_ - 0.65), color=DEC, lw=2, ms=14)
ax.add_patch(Rectangle((4.4, 2.6), 1.2, 1.2, fc=LAT, zorder=2))
arrow(ax, (3.0, 5.15), (4.35, 3.4), color=ENC, lw=2, ms=14)
arrow(ax, (5.65, 3.4), (7.0, 5.15), color=DEC, lw=2, ms=14)
ax.text(5.0, 12.3, "skip = join (concatenate)", ha="center", va="center", fontsize=19, color=SKIP)
ax.text(5.0, 1.3, "every record takes every path;\nthe path does not depend on the input", ha="center", va="center",
        fontsize=19, color=MUTED)
# (b) mixture of experts, as in the notebook (section 7)
ax = fig.add_axes([0.33, 0.08, 0.43, 0.86]); ax.set_xlim(0, 14); ax.set_ylim(0, 14); ax.axis("off")
ax.set_title("mixture of experts", fontsize=24, color=INK)
trapezoid(ax, 0.2, 2.8, 6.6, 4.6, 1.6, ENC, "enc.", fs=19)
box(ax, 3.4, 10.6, 2.6, 1.5, "router", ROUTE, fs=20)
arrow(ax, (1.5, 8.95), (3.3, 11.3), color=ROUTE, lw=2, ms=16, rad=-0.25)
ax.text(4.5, 10.45, "reads each\nencoder output,\ntime-averaged", ha="center", va="top", fontsize=17, color=ROUTE)
arrow(ax, (2.9, 6.6), (6.9, 9.0), color=INK, lw=2, ms=16)
arrow(ax, (2.9, 6.6), (6.9, 4.0), color=INK, lw=2, ms=16)
trapezoid(ax, 7.0, 9.4, 9.0, 1.0, 2.2, DEC, "", fs=18)
trapezoid(ax, 7.0, 9.4, 4.0, 1.0, 2.2, DEC2, "", fs=18)
ax.text(8.2, 7.75, "expert 1", ha="center", va="top", fontsize=19, weight="bold", color=DEC)
ax.text(8.2, 5.35, "expert 2", ha="center", va="bottom", fontsize=19, weight="bold", color=DEC2)
ax.add_patch(plt.Circle((11.2, 6.6), 0.55, fc="white", ec=INK, lw=2, zorder=3))
ax.text(11.2, 6.6, "Σ", ha="center", va="center", fontsize=24, zorder=4)
arrow(ax, (9.5, 9.0), (10.8, 7.05), lw=2, ms=16)
arrow(ax, (9.5, 4.0), (10.8, 6.15), lw=2, ms=16)
ax.text(9.9, 8.6, "$× w_1$", ha="left", va="center", fontsize=19, color=ROUTE)
ax.text(10.35, 4.9, "$× w_2$", ha="left", va="center", fontsize=19, color=ROUTE)
ax.plot([6.1, 11.2], [11.35, 11.35], color=ROUTE, lw=2, ls="--", zorder=3)
arrow(ax, (11.2, 11.35), (11.2, 7.2), color=ROUTE, lw=2, ms=14, ls="--")
ax.text(8.0, 12.7, "both experts run; $w_1 + w_2 = 1$ per record", ha="center", va="center", fontsize=18, color=ROUTE)
arrow(ax, (11.8, 6.6), (12.5, 6.6), lw=2, ms=16)
ax.text(13.3, 6.6, "clean\nsignal", ha="center", va="center", fontsize=18)
wb = moe["router_mean_weight_by_regime"]
ct = moe["crosstab"]
n_low, n_high = ct["0"]["0"] + ct["0"]["1"], ct["1"]["0"] + ct["1"]["1"]
ax.text(0.2, 1.7, f"low-frequency noise ({n_low} records):  $w_1$ = {wb['0'][0]:.3f},  $w_2$ = {wb['0'][1]:.3f}",
        ha="left", va="center", fontsize=18)
ax.text(0.2, 0.9, f"high-frequency noise ({n_high} records):  $w_1$ = {wb['1'][0]:.3f},  $w_2$ = {wb['1'][1]:.3f}",
        ha="left", va="center", fontsize=18)
ax.text(0.2, 0.1, f"never told the regime; {moe['router_agreement_pct']:.0f}% of test records routed by regime",
        ha="left", va="center", fontsize=18, color=MUTED)
# (c) multi-task decoders: both run on every record, the two losses are summed; nothing is routed
ax = fig.add_axes([0.78, 0.08, 0.22, 0.86]); ax.set_xlim(0, 7); ax.set_ylim(0, 14); ax.axis("off")
ax.set_title("multi-task decoders", fontsize=24, color=INK)
trapezoid(ax, 0.1, 2.0, 7.0, 3.6, 1.4, ENC, "enc.", fs=18)
arrow(ax, (2.05, 7.4), (2.9, 9.55), color=DEC, lw=2.5, ms=16)
arrow(ax, (2.05, 6.6), (2.9, 4.45), color=DEC2, lw=2.5, ms=16)
box(ax, 2.6, 9.6, 2.3, 1.4, "wave", DEC, fs=18)
box(ax, 2.6, 3.0, 2.3, 1.4, "picks", DEC2, fs=18)
ax.add_patch(plt.Circle((6.1, 7.0), 0.5, fc="white", ec=INK, lw=2, zorder=3))
ax.text(6.1, 7.0, "+", ha="center", va="center", fontsize=24, zorder=4)
arrow(ax, (5.0, 10.0), (5.85, 7.45), lw=2, ms=14)
arrow(ax, (5.0, 4.0), (5.85, 6.55), lw=2, ms=14)
ax.text(3.5, 12.3, "both run on every\nrecord; losses summed", ha="center", va="center", fontsize=19, color=INK)
ax.text(3.5, 1.4, "no router:\nnothing is chosen", ha="center", va="center", fontsize=19, color=MUTED)
save(fig, "moe_vs_unet.png")

# ------------------------------------------------------------------ 6. timeline
ARCH, SEIS, MOE, FOUND = "#0072B2", "#009E73", "#CC79A7", "#D55E00"
steps = [
    ("2006", "deep autoencoder", "pretrained layer by layer, it beats PCA", "Hinton & Salakhutdinov", ARCH),
    ("2015", "U-Net", "skips join encoder and decoder at each scale", "Ronneberger et al.", ARCH),
    ("2017", "Transformer", "encoder and decoder built from attention", "Vaswani et al.", ARCH),
    ("2017", "sparse experts", "a gate sends each input to k of n experts", "Shazeer et al.", MOE),
    ("2019", "PhaseNet", "1-D U-Net: P, S and noise probabilities", "Zhu & Beroza", SEIS),
    ("2019", "DeepDenoiser", "spectrogram masks split earthquake, noise", "Zhu et al.", SEIS),
    ("2020", "EQTransformer", "one encoder, three decoders: detection, P, S", "Mousavi et al.", SEIS),
    ("2022", "masked autoencoder", "hide 75% of an image, rebuild, keep encoder", "He et al.", FOUND),
    ("2022", "Switch Transformer", "a router sends each token to 1 expert", "Fedus et al.", MOE),
    ("2023", "Prithvi", "masked pretraining on satellite images", "Jakubik et al.", FOUND),
    ("2025", "Aurora", "pretrained once, fine-tuned for 4 tasks", "Bodnar et al.", FOUND),
]
# Two columns (6 and 5 rows) so that the figure is about 2.5 times wider than tall, the shape of the space
# under a slide title: the type then shows at about 27 px on a 1600 x 900 slide. The source line of the
# years (figs/lec23c_encdec/papers/SOURCES.md) is on the slide, as a credit line.
fig, ax = canvas(18.4, 7.4, 18.4, 7.4)
y0, dy, ncol1 = 6.75, 1.12, 6
for i, (yr, name, line, who, col) in enumerate(steps):
    c, r = (0, i) if i < ncol1 else (1, i - ncol1)
    x0, y_ = 9.35 * c, y0 - dy * r
    ax.text(x0 + 1.05, y_ + 0.2, yr, ha="right", va="center", fontsize=24, weight="bold", color=INK)
    ax.scatter([x0 + 1.4], [y_ + 0.2], s=330, color=col, zorder=3)
    nm = ax.text(x0 + 1.75, y_ + 0.2, name, ha="left", va="center", fontsize=25, weight="bold", color=col)
    ax.annotate("  " + who, xycoords=nm, xy=(1, 0.5), va="center", ha="left", fontsize=21, color=MUTED)
    ax.text(x0 + 1.75, y_ - 0.27, line, ha="left", va="center", fontsize=22, color=INK)
for c, n in [(0, ncol1), (1, len(steps) - ncol1)]:
    ax.plot([9.35 * c + 1.4] * 2, [y0 - dy * (n - 1) + 0.2, y0 + 0.2], color=LIGHT, lw=5, zorder=1)
for xl, lab, col in [(0.4, "encoder-decoder", ARCH), (4.4, "seismology", SEIS), (7.6, "mixture of experts", MOE),
                     (11.6, "pretraining, foundation models", FOUND)]:
    ax.scatter([xl + 0.15], [0.25], s=260, color=col)
    ax.text(xl + 0.4, 0.25, lab, color=col, fontsize=22, ha="left", va="center")
save(fig, "timeline.png")

# ------------------------------------------------------------------ 7a. after Ronneberger et al. (2015), Fig. 1
fig, ax = canvas(17, 9.0, 34, 18)
# channel counts and map sizes as printed on Fig. 1 of arXiv:1505.04597: the last box of each level
enc = [(64, "568²"), (128, "280²"), (256, "136²"), (512, "64²")]
dec = [(64, "388²"), (128, "196²"), (256, "100²"), (512, "52²")]
ly = [15.2, 11.8, 8.4, 5.0]
for lv in range(4):
    x0, xd = 1.5 + 2.2 * lv, 31.5 - 2.2 * lv
    c, sz = enc[lv]
    ax.add_patch(Rectangle((x0, ly[lv] - 0.9), 1.0, 1.8, fc=ENC, zorder=2))
    ax.text(x0 + 0.5, ly[lv] + 1.05, f"{c}", ha="center", va="bottom", fontsize=19, weight="bold")
    ax.text(x0 + 0.5, ly[lv] - 1.05, sz, ha="center", va="top", fontsize=18, color=MUTED)
    cd, sd = dec[lv]
    ax.add_patch(Rectangle((xd, ly[lv] - 0.9), 1.0, 1.8, fc=DEC, zorder=2))
    ax.add_patch(Rectangle((xd - 1.0, ly[lv] - 0.9), 1.0, 1.8, fc="white", ec=ENC, lw=2, zorder=2))
    ax.text(xd + 0.5, ly[lv] + 1.05, f"{cd}", ha="center", va="bottom", fontsize=19, weight="bold")
    ax.text(xd + 0.5, ly[lv] - 1.05, sd, ha="center", va="top", fontsize=18, color=MUTED)
    arrow(ax, (x0 + 1.1, ly[lv]), (xd - 1.1, ly[lv]), color="#9a9a9a", lw=3, ms=20)
    if lv < 3:
        arrow(ax, (x0 + 1.1, ly[lv] - 0.5), (x0 + 2.1, ly[lv + 1] + 0.5), color=RED, lw=2.5, ms=18)
        arrow(ax, (xd - 1.1, ly[lv + 1] + 0.5), (xd - 1.1, ly[lv] - 0.95), color=DEC, lw=2.5, ms=18)
ax.add_patch(Rectangle((16.0, 1.6), 2.0, 1.4, fc=LAT, zorder=2))
ax.text(17.0, 3.1, "1024", ha="center", va="bottom", fontsize=19, weight="bold")
ax.text(18.2, 2.3, "28²", ha="left", va="center", fontsize=18, color=MUTED)
arrow(ax, (1.5 + 2.2 * 3 + 1.1, ly[3] - 0.5), (15.9, 2.3), color=RED, lw=2.5, ms=18)
arrow(ax, (18.1, 2.6), (31.5 - 2.2 * 3 - 1.1, ly[3] - 0.5), color=DEC, lw=2.5, ms=18)
ax.text(0.2, 17.4, "image tile: 1 channel, 572²", ha="left", va="center", fontsize=19)
ax.text(33.9, 17.4, "segmentation map: 2 classes, 388²", ha="right", va="center", fontsize=19)
ax.text(17.0, 13.5, "copy and crop", ha="center", va="center", fontsize=20, color="#7a7a7a")
ax.text(0.2, 0.5, "3×3 convolutions, 2×2 max pool: size ÷ 2, channels × 2", ha="left", va="center",
        fontsize=19, color=RED)
ax.text(33.9, 0.5, "2×2 up-convolution: size × 2", ha="right", va="center", fontsize=19, color=DEC)
save(fig, "after_ronneberger2015_unet.png")

# ------------------------------------------------------------------ 7b. after Zhu & Beroza (2019), Fig. 5
fig, ax = canvas(17, 8.6, 34, 17.2)
pn_enc = [(8, 3001), (11, 751), (16, 188), (22, 47)]
pn_bot = (32, 12)
pn_dec = [(44, 47), (32, 188), (22, 751), (16, 3001)]
ly = [13.6, 10.6, 7.6, 4.6]
xs_e = [5.0, 7.2, 9.4, 11.6]
xs_d = [27.0, 24.4, 21.8, 19.0]
ax.add_patch(Rectangle((2.6, ly[0] - 0.8), 0.6, 1.6, fc=MUTED, zorder=2))
ax.text(2.4, ly[0], "3001", ha="right", va="center", fontsize=18, color=MUTED)
ax.text(2.9, ly[0] + 0.95, "3", ha="center", va="bottom", fontsize=19, weight="bold")
arrow(ax, (3.3, ly[0]), (4.9, ly[0]), lw=2, ms=16)
ax.text(2.9, 15.9, "3 components", ha="center", va="center", fontsize=19)
for lv in range(4):
    c, s = pn_enc[lv]
    ax.add_patch(Rectangle((xs_e[lv], ly[lv] - 0.8), 0.25 + 0.05 * c, 1.6, fc=ENC, zorder=2))
    ax.text(xs_e[lv] + (0.25 + 0.05 * c) / 2, ly[lv] + 0.95, f"{c}", ha="center", va="bottom", fontsize=19, weight="bold")
    if lv > 0:
        ax.text(xs_e[lv] - 0.2, ly[lv], f"{s}", ha="right", va="center", fontsize=18, color=MUTED)
    cd, sd = pn_dec[3 - lv]
    wd = 0.25 + 0.05 * cd
    ax.add_patch(Rectangle((xs_d[lv], ly[lv] - 0.8), wd, 1.6, fc=DEC, zorder=2))
    ax.text(xs_d[lv] + wd / 2, ly[lv] + 0.95, f"{cd}", ha="center", va="bottom", fontsize=19, weight="bold")
    arrow(ax, (xs_e[lv] + 0.25 + 0.05 * c + 0.1, ly[lv]), (xs_d[lv] - 0.1, ly[lv]), color="#9a9a9a", lw=3, ms=18)
    we = 0.25 + 0.05 * c
    nxt = (xs_e[lv + 1] - 0.1, ly[lv + 1] + 0.3) if lv < 3 else (14.3, 1.7)
    arrow(ax, (xs_e[lv] + we + 0.05, ly[lv] - 0.5), nxt, color=RED, lw=2.2, ms=16)
    if lv < 3:
        cl = pn_dec[3 - lv - 1][0]
        prv = (xs_d[lv + 1] + 0.25 + 0.05 * cl + 0.05, ly[lv + 1] + 0.5)
    else:
        prv = (17.7, 1.7)
    arrow(ax, prv, (xs_d[lv] - 0.08, ly[lv] - 0.3), color=DEC, lw=2.2, ms=16)
ax.add_patch(Rectangle((14.4, 1.0), 3.2, 1.4, fc=LAT, zorder=2))
ax.text(16.0, 1.7, f"{pn_bot[0]} × {pn_bot[1]}", ha="center", va="center", fontsize=19, weight="bold", zorder=3)
wl = 0.25 + 0.05 * 16
ax.add_patch(Rectangle((29.0, ly[0] - 0.8), 0.6, 1.6, fc=MUTED, zorder=2))
arrow(ax, (xs_d[0] + wl + 0.1, ly[0]), (28.9, ly[0]), lw=2, ms=16)
ax.text(29.3, ly[0] + 0.95, "3", ha="center", va="bottom", fontsize=19, weight="bold")
ax.text(29.9, ly[0], "P, S, noise\nprobabilities", ha="left", va="center", fontsize=19)
ax.text(5.8, 2.5, "convolution, 7 samples,\nstride 4: length ÷ 4", ha="center", va="center", fontsize=19, color=RED)
ax.text(27.5, 2.5, "deconvolution:\nlength × 4", ha="center", va="center", fontsize=19, color=DEC)
ax.text(16.0, 15.5, "skip connections: concatenate", ha="center", va="center", fontsize=20, color="#7a7a7a")
ax.text(0.3, 9.1, "samples\n(100 per s)", ha="left", va="center", fontsize=18, color=MUTED)
save(fig, "after_zhu2019_phasenet.png")

# ------------------------------------------------------------------ 7c. after Zhu, Mousavi & Beroza (2019), Fig. 2
fig, ax = canvas(17, 6.2, 34, 12.4)
wave(ax, 0.1, 4.6, 4.6, 2.8, noisy_ex, MUTED, lw=1.0)
ax.text(2.4, 7.7, "noisy record", ha="center", va="bottom", fontsize=20, weight="bold")
arrow(ax, (4.8, 6.0), (5.8, 6.0), lw=2, ms=16)
box(ax, 5.9, 5.0, 3.0, 2.0, "STFT", MUTED, fs=20)
arrow(ax, (9.0, 6.0), (10.0, 6.0), lw=2, ms=16)
ax.text(9.5, 3.6, "real,\nimaginary", ha="center", va="top", fontsize=18, color=MUTED)
trapezoid(ax, 10.1, 12.4, 6.0, 4.0, 1.4, ENC, "", fs=18)
trapezoid(ax, 12.5, 14.8, 6.0, 1.4, 4.0, DEC, "", fs=18)
ax.text(12.45, 8.6, "network", ha="center", va="center", fontsize=20, weight="bold")
for yy, lab, col in [(9.4, "signal mask", SEIS), (2.6, "noise mask", NO_C)]:
    arrow(ax, (14.9, 6.0), (16.4, yy), color=col, lw=2.5, ms=16)
    box(ax, 16.5, yy - 0.9, 4.0, 1.8, lab, col, fs=19)
    arrow(ax, (20.6, yy), (21.6, yy), lw=2, ms=16)
    ax.text(22.0, yy, "× STFT", ha="left", va="center", fontsize=19)
    arrow(ax, (24.3, yy), (25.3, yy), lw=2, ms=16)
    box(ax, 25.4, yy - 0.9, 3.2, 1.8, "inverse\nSTFT", MUTED, fs=17)
    arrow(ax, (28.7, yy), (29.5, yy), lw=2, ms=16)
    ax.text(31.6, yy, "signal" if yy > 6 else "noise", ha="center", va="center", fontsize=20, weight="bold", color=col)
ax.text(17.0, 0.4, "each mask has the size of the spectrogram: a weight for every time and frequency",
        ha="center", va="center", fontsize=19, color=MUTED)
save(fig, "after_zhu2019_deepdenoiser.png")

# ------------------------------------------------------------------ 7d. after Shazeer et al. (2017), Fig. 1
fig, ax = canvas(17, 7.4, 34, 14.8)
ax.text(1.5, 7.0, "input", ha="center", va="center", fontsize=21, weight="bold")
arrow(ax, (2.6, 7.0), (4.2, 7.0), lw=2, ms=16)
box(ax, 4.3, 5.9, 4.6, 2.2, "gating\nnetwork", ROUTE, fs=20)
experts_y = [12.2, 9.6, 7.0, 4.4, 1.8]
labels_e = ["expert 1", "expert 2", "expert 3", "...", "expert n"]
chosen = {1, 4}
for i, (yy, lab) in enumerate(zip(experts_y, labels_e)):
    on = i in chosen
    if lab == "...":
        ax.text(16.0, yy, "...", ha="center", va="center", fontsize=26, color=MUTED)
        continue
    box(ax, 14.0, yy - 0.8, 4.0, 1.6, lab, DEC if on else "white", fs=19, tc="white" if on else MUTED,
        ec="none" if on else LIGHT)
    arrow(ax, (9.0, 7.0), (13.9, yy), color=ROUTE if on else LIGHT, lw=2.5 if on else 1.5, ms=16,
          ls="-" if on else "--")
    if on:
        arrow(ax, (18.1, yy), (22.2, 7.3 if yy > 7 else 6.7), color=DEC, lw=2.5, ms=16)
        ax.text(12.0 if yy > 7 else 12.7, 7.9 if yy > 7 else 4.3, f"$G_{{{'2' if i == 1 else 'n'}}}(x)$",
                ha="center", va="center", fontsize=20, color=ROUTE)
ax.add_patch(plt.Circle((22.9, 7.0), 0.65, fc="white", ec=INK, lw=2, zorder=3))
ax.text(22.9, 7.0, "Σ", ha="center", va="center", fontsize=26, zorder=4)
arrow(ax, (23.6, 7.0), (25.0, 7.0), lw=2, ms=16)
ax.text(25.2, 7.0, r"$y = \sum_i G_i(x)\,E_i(x)$", ha="left", va="center", fontsize=23)
ax.text(25.2, 4.8, "here 2 of n experts run\n(k = 4 in most of their runs);\nthe others are skipped", ha="left", va="center",
        fontsize=19, color=MUTED)
save(fig, "after_shazeer2017_moe.png")

# ------------------------------------------------------------------ 7e. after Hinton & Salakhutdinov (2006), Fig. 1
fig, ax = canvas(17, 8.4, 34, 16.8)


def layer(ax, xc, y, n, col):
    w = 1.4 if n == "image" else 0.8 + 3.6 * np.log10(n) / np.log10(2000)
    ax.add_patch(Rectangle((xc - w / 2, y - 0.3), w, 0.6, fc=col, ec="none", zorder=2))
    ax.text(xc + w / 2 + 0.2, y, f"{n}", ha="left", va="center", fontsize=18, color=MUTED)


# 1. pretraining: four RBMs, each trained on the features of the one below
ax.text(4.6, 16.0, "1. pretrain", ha="center", va="center", fontsize=22, weight="bold")
pairs = [("image", 2000), (2000, 1000), (1000, 500), (500, 30)]
for i, (lo, hi) in enumerate(pairs):
    yb = 0.9 + 3.6 * i
    ax.add_patch(Rectangle((1.0, yb - 0.6), 7.6, 3.0, fill=False, ec=MUTED, lw=1.5, ls="--"))
    layer(ax, 4.2, yb, lo, MUTED if lo == "image" else ENC)
    layer(ax, 4.2, yb + 1.8, hi, LAT if hi == 30 else ENC)
    ax.plot([4.2, 4.2], [yb + 0.3, yb + 1.5], color=INK, lw=1.5)
    ax.text(4.5, yb + 0.9, f"$W_{i + 1}$", ha="left", va="center", fontsize=18)
    ax.text(1.2, yb + 2.1, "RBM", ha="left", va="center", fontsize=18, color=MUTED)
# 2. unrolling: encoder W1..W4, decoder W4^T..W1^T
ax.text(17.0, 16.0, "2. unroll", ha="center", va="center", fontsize=22, weight="bold")
seq = ["image", 2000, 1000, 500, 30, 500, 1000, 2000, "image"]
wl = ["$W_1$", "$W_2$", "$W_3$", "$W_4$", "$W_4^T$", "$W_3^T$", "$W_2^T$", "$W_1^T$"]
for i, n in enumerate(seq):
    yy = 0.7 + 1.8 * i
    col = MUTED if n == "image" else (LAT if n == 30 else (ENC if i < 4 else DEC))
    layer(ax, 17.0, yy, n, col)
    if i < len(seq) - 1:
        ax.plot([17.0, 17.0], [yy + 0.3, yy + 1.5], color=INK, lw=1.5)
        ax.text(16.7, yy + 0.9, wl[i], ha="right", va="center", fontsize=18)
ax.text(12.6, 3.4, "encoder", ha="center", va="center", fontsize=20, color=ENC, weight="bold")
ax.text(12.6, 11.9, "decoder", ha="center", va="center", fontsize=20, color=DEC, weight="bold")
ax.text(12.6, 7.9, "code layer", ha="center", va="center", fontsize=20, color=SKIP, weight="bold")
# 3. fine-tuning: the unrolled network, every weight matrix changed by backpropagation of the rebuilding error
ax.text(28.6, 16.0, "3. fine-tune", ha="center", va="center", fontsize=22, weight="bold")
wft = ["$W_1+\\varepsilon_1$", "$W_2+\\varepsilon_2$", "$W_3+\\varepsilon_3$", "$W_4+\\varepsilon_4$",
       "$W_4^T+\\varepsilon_5$", "$W_3^T+\\varepsilon_6$", "$W_2^T+\\varepsilon_7$", "$W_1^T+\\varepsilon_8$"]
for i, n in enumerate(seq):
    yy = 0.7 + 1.8 * i
    col = MUTED if n == "image" else (LAT if n == 30 else (ENC if i < 4 else DEC))
    layer(ax, 28.6, yy, n, col)
    if i < len(seq) - 1:
        ax.plot([28.6, 28.6], [yy + 0.3, yy + 1.5], color=INK, lw=1.5)
        ax.text(28.3, yy + 0.9, wft[i], ha="right", va="center", fontsize=18, color=RED)
arrow(ax, (33.4, 14.9), (33.4, 1.0), color=RED, lw=2.5, ls=(0, (4, 3)))
ax.text(33.0, 8.0, "backpropagate the rebuilding error", ha="center", va="center", fontsize=18, color=RED,
        rotation=90)
arrow(ax, (9.0, 10.0), (11.2, 10.0), lw=2.5)
arrow(ax, (21.6, 8.4), (23.4, 8.4), lw=2.5)
save(fig, "after_hinton2006_autoencoder.png")


# ------------------------------------------------------------------ 8. leaderboards: bar = mean, dot = one seed
def leaderboard(name, rows, xlabel, xlim, cols, note_fmt="{:.3f}", better="lower"):
    """rows: (label, mean, per-seed values or None, color, [column texts]); ranked as given."""
    fig = plt.figure(figsize=(17, 1.05 * max(len(rows), 5) + 1.6))   # 3-row boards get thicker bars
    ax = fig.add_axes([0.25, 1.25 / fig.get_figheight(), 0.42, 1 - 1.75 / fig.get_figheight()])
    n = len(rows)
    for i, (lab, m, seeds, col, _) in enumerate(rows):
        y = n - 1 - i
        ax.barh(y, min(m, xlim[1]), color=col, alpha=0.35 if seeds else 0.2, height=0.7, edgecolor="none")
        txt = note_fmt.format(m)
        if seeds:
            ax.scatter(seeds, y + np.array([-0.18, 0.0, 0.18])[:len(seeds)], s=110, color=col, edgecolor="white",
                       lw=1.5, zorder=3)
            txt += " ± " + note_fmt.format(np.std(seeds, ddof=1))
        if m > xlim[1]:                     # off the axis: the value is written inside the bar
            ax.text(0.98 * xlim[1], y, txt + " →", va="center", ha="right", fontsize=19, color=INK)
        else:
            ax.text(m + 0.012 * (xlim[1] - xlim[0]), y + 0.28, txt, va="center", ha="left", fontsize=19,
                    color=INK, weight="bold" if i == 0 else "normal")
    ax.set_yticks(range(n), [r[0] for r in rows][::-1], fontsize=20)
    ax.set_xlim(*xlim); ax.set_ylim(-0.6, n - 0.4)
    ax.set_xlabel(xlabel + ("  (lower is better)" if better == "lower" else "  (higher is better)"), fontsize=19)
    ax.tick_params(axis="x", labelsize=18)
    ax.spines[["top", "right"]].set_visible(False)
    xs = [0.70, 0.80, 0.90]
    for x, head in zip(xs, cols):
        fig.text(x + 0.04, ax.get_position().y1 + 0.02, head, ha="center", va="bottom", fontsize=19, color=MUTED,
                 weight="bold")
    for i, r in enumerate(rows):
        y = ax.transData.transform((0, n - 1 - i))[1] / fig.dpi / fig.get_figheight()
        for x, v in zip(xs, r[4]):
            fig.text(x + 0.04, y, v, ha="center", va="center", fontsize=19, color=INK)
    save(fig, name)


dps = N["denoise_per_seed"]
dlb = N["denoise_leaderboard"]
ref_gain = "reference: best gain per frequency, knows the clean signal"
ref_w = "reference: Wiener filter that knows the clean spectrum"
band_key = [k for k in dlb if k.startswith("band-pass")][0]
den_rows = []
for lab, key, col in [("U-Net", "U-Net (encoder-decoder with skips)", DEC), (f"best gain, reference", ref_gain, NO_C),
                      ("no skips", "encoder-decoder, no skips", ENC), ("Wiener, reference", ref_w, NO_C),
                      (band_key, band_key, MUTED), ("recorded trace", "recorded trace, unfiltered", MUTED)]:
    d = dlb[key]
    seeds = [r["error"] for r in dps[key]] if key in dps else None
    den_rows.append((lab, d["error"], seeds, col,
                     [f"{d['SNR gain (dB)']:.1f}", f"{int(d['weights']):,}" if d["weights"] else "0",
                      f"{d['train time (s)']:.1f}" if d["train time (s)"] else "0"]))
den_rows.sort(key=lambda r: r[1])
leaderboard("denoise_board.png", den_rows, "error = rms(output − clean) / rms(clean), 400 test records", (0, 1.0),
            ["dB gain", "weights", "train (s)"])

pps = N["pick_per_seed"]
plb = N["pick_leaderboard"]
st_key = [k for k in plb if k.startswith("STA/LTA")][0]
pick_rows = []
for lab, key, col in [("picker alone (U-Net)", "picker alone (U-Net, 1 decoder)", DEC2),
                      ("multi-task U-Net", "multi-task (U-Net, shared encoder, 2 decoders)", DEC),
                      ("STA/LTA", st_key, MUTED)]:
    d = plb[key]
    seeds = [r["pct_P_within_0.5s"] for r in pps[key]] if key in pps else None
    pick_rows.append((lab, d["% P picks within 0.5 s"], seeds, col,
                      [f"{d['median P error (s)']:.2f}", f"{int(d['weights']):,}" if d["weights"] else "0",
                       f"{d['train time (s)']:.1f}" if d["train time (s)"] else "0"]))
leaderboard("pick_board.png", pick_rows, "% of P picks within 0.5 s, 400 test records", (0, 100),
            ["median (s)", "weights", "train (s)"], note_fmt="{:.1f}", better="higher")
