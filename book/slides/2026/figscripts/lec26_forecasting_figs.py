"""Figures for lecture 26 (forecasting: skill, horizons and intervals), tied to notebook 4.9
(book/Chapter4-DeepLearning/mlgeo_4.9_timeseriesforecast.ipynb).

Sources of the numbers on the figures:
- figs/lec26_forecasting/numbers.json: values from the executed notebook 4.9 (2026-12-06), reproduced by running
  its code cells in order; "cell" in each entry is the 0-based cell index. Every score on a figure (test MAE, MASE,
  skill, seed values, coverage, CRPS, error by lead, horizons, rare-event strata) is read from this file.
- Recomputed here with the notebook's own code and seeds: the station (cell 3, mlgeo_synth.gnss_series, seed 11),
  the split and the least-squares fit (cells 6, 10, 11), the baselines on one test forecast date (cell 11), the
  interval of the least-squares fit from its validation errors (cell 28), the events (cell 40, seed 0).
  These are data; the script stops if they disagree with numbers.json.
- Retrained here, seed 0, with the code of cells 18, 19, 25-28: the quantile LSTM, for the interval, CRPS and
  event panels (about 10 s on one CPU thread). The script stops if its test coverage, CRPS, the CRPS of the one
  forecast drawn, or its event flags differ from numbers.json.
- One test forecast date is drawn on baselines.png, interval.png and pinball_crps.png: index 30 of the 276 test
  forecast dates (last observed day 2022-01-30), the date of the notebook's interval figure (cell 31). It was not
  chosen on the scores.
- No figure carries its own source line: credits and notebook cells go on the slides (.credit).

Figures (figs/lec26_forecasting/):
 1. station.png        the synthetic GNSS station: position, true trend + seasons, seasons and noise; the split
 2. baselines.png      persistence, seasonal naive, trend + seasons and the floor from one test date, with the data
 2b. mase.png          why every 90-day forecast has a MASE above 1: error against lead and the one-day MASE scale
 3. board.png          test leaderboard: bar = mean of 3 seeds, dot = one seed; the floor marked
 4. recursive.png      recursive (gradient boosting) against direct (LSTM) forecasting; error at lead 1 and lead 90
 5. interval.png       90% intervals from one test date, days outside marked; coverage over the test year
 6. pinball_crps.png   the pinball loss (tilted V) for tau = 0.95 and 0.5; CRPS as the area between CDF and step
 7. horizon.png        test MAE against lead time for every forecast; the floor, lead 4 and lead 48 marked
 8. rare.png           three injected events in the test year; days outside the quantile LSTM's lead-1 90% interval

Regenerate (from the repository root, about 20 s):
    pixi run python book/slides/2026/figscripts/lec26_forecasting_figs.py
"""
import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.dates as mdates  # noqa: E402
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
import torch  # noqa: E402
from matplotlib.patches import FancyArrowPatch, FancyBboxPatch, Rectangle  # noqa: E402
from torch import nn  # noqa: E402

import mlgeo_synth  # noqa: E402

HERE = Path(__file__).resolve().parent
FIGS = HERE.parent / "figs" / "lec26_forecasting"
FIGS.mkdir(parents=True, exist_ok=True)
N = json.loads((FIGS / "numbers.json").read_text())
plt.rcParams.update({"font.size": 20, "axes.titlesize": 22, "axes.titleweight": "bold", "axes.labelsize": 20,
                     "xtick.labelsize": 18, "ytick.labelsize": 18, "mathtext.fontset": "dejavusans"})
INK, MUTED, LIGHT = "#26241f", "#6e675c", "#e8e4dc"
RED = "#b3402a"
# the notebook's colors (cell 1), persistence and seasonal naive darkened to read on a projector
C = {"observed": "#222222", "persistence": "#8a8a8a", "seasonal naive": "#a8962a", "trend + seasons": "#4477AA",
     "true trend + seasons": "#000000", "gradient boosting": "#228833", "LSTM": "#EE6677",
     "quantile LSTM": "#AA3377"}
C_TRAIN, C_VAL, C_TEST = "#d9d4ca", "#4477AA", "#EE6677"


def save(fig, name):
    fig.savefig(FIGS / name, dpi=110, bbox_inches="tight", pad_inches=0.15, facecolor="white")
    plt.close(fig)
    print("wrote", name)


def canvas(w, h, xmax, ymax):
    fig = plt.figure(figsize=(w, h))
    ax = fig.add_axes((0, 0, 1, 1))
    ax.set_xlim(0, xmax); ax.set_ylim(0, ymax); ax.axis("off")
    return fig, ax


def arrow(ax, p, q, color=INK, lw=2.5, ms=22, rad=0.0, ls="-", z=4):
    ax.add_patch(FancyArrowPatch(p, q, arrowstyle="-|>", mutation_scale=ms, color=color, lw=lw,
                                 linestyle=ls, connectionstyle=f"arc3,rad={rad}", zorder=z))


def box(ax, x, y, w, h, text, fc, fs=20, tc="white", ec="none", lw=2, weight="bold"):
    ax.add_patch(FancyBboxPatch((x, y), w, h, boxstyle="round,pad=0.02,rounding_size=0.2", fc=fc, ec=ec,
                                lw=lw, zorder=2))
    ax.text(x + w / 2, y + h / 2, text, ha="center", va="center", fontsize=fs, color=tc, weight=weight, zorder=3)


def close(a, b, tol, what):
    assert abs(a - b) <= tol, f"{what}: {a} here, {b} in numbers.json"


# ------------------------------------------------------------------ the station, notebook 4.9 cells 3, 6, 10, 11
TRUE = dict(velocity_mm_yr=12.0, annual_mm=3.0, semiannual_mm=1.0, white_mm=1.0, flicker_mm=2.0, random_walk_mm=0.5)
gnss = mlgeo_synth.gnss_series(n_years=8.0, seed=11, **TRUE)
dates = gnss["date"]
y = gnss["disp_mm"].to_numpy()
signal = (gnss["trend_mm"] + gnss["seasonal_mm"]).to_numpy()
noise = y - signal
year, doy = dates.dt.year.to_numpy(), dates.dt.dayofyear.to_numpy()
SYS = N["system"]
assert len(y) == SYS["n_days"]
close(round(noise.std(), 2), SYS["noise_std_mm"], 1e-9, "noise std")

train, val, test = (np.where(m)[0] for m in [year <= 2020, year == 2021, year == 2022])
H = 90
LEAD = np.arange(1, H + 1)


def forecast_dates(days, step=1):
    return np.arange(days[0] - 1, days[-1] - H + 1, step)


o_val, o_test = forecast_dates(val), forecast_dates(test)
NAIVE_MAE = np.mean(np.abs(np.diff(y[train])))
close(round(NAIVE_MAE, 3), N["split"]["MASE_denominator_mm"], 1e-9, "MASE denominator")


def ahead(o, series=y):
    return series[o[:, None] + LEAD]


t_yr = np.arange(len(y)) / 365.25


def design(t):
    annual = [np.sin(2 * np.pi * t), np.cos(2 * np.pi * t)]
    semiannual = [np.sin(4 * np.pi * t), np.cos(4 * np.pi * t)]
    return np.stack([np.ones_like(t), t, *annual, *semiannual], axis=-1)


coef = np.linalg.lstsq(design(t_yr[train]), y[train], rcond=None)[0]
close(round(coef[1], 2), N["least_squares_fit"]["velocity_mm_yr"], 1e-9, "fitted velocity")


def baselines(o):
    return {"persistence": np.repeat(y[o][:, None], H, axis=1),
            "seasonal naive": y[o[:, None] + LEAD - 365],
            "trend + seasons": design(t_yr[o[:, None] + LEAD]) @ coef,
            "true trend + seasons": ahead(o, signal)}


base_val, base_test = baselines(o_val), baselines(o_test)
LB = N["leaderboard_test"]["rows"]
for k, p in base_test.items():
    close(round(np.abs(p - ahead(o_test)).mean(), 3), LB[k]["MAE_mm"], 1e-9, f"test MAE {k}")

K_DATE = 30                       # the forecast date of the notebook's interval figure (cell 34)
J = o_test[K_DATE]

# ------------------------------------------------------------------ quantile LSTM, seed 0 (cells 18, 24-27)
torch.set_num_threads(1)
CONTEXT = 90
o_train = np.arange(CONTEXT - 1, train[-1] - H + 1, 2)
SCALE = (ahead(o_train) - y[o_train][:, None]).std()


def inputs(o, series=y):
    idx = o[:, None] + np.arange(-CONTEXT + 1, 1)
    X = np.stack([(series[idx] - series[o][:, None]) / SCALE,
                  np.sin(2 * np.pi * doy[idx] / 365.25), np.cos(2 * np.pi * doy[idx] / 365.25)], axis=-1)
    return torch.tensor(X, dtype=torch.float32)


def targets(o):
    return torch.tensor((ahead(o) - y[o][:, None]) / SCALE, dtype=torch.float32)


data = (inputs(o_train), targets(o_train), inputs(o_val), targets(o_val))


class LSTMForecaster(nn.Module):
    def __init__(self, n_out=1, hidden=32):
        super().__init__()
        self.n_out = n_out
        self.lstm = nn.LSTM(3, hidden, batch_first=True)
        self.head = nn.Linear(hidden, H * n_out)

    def forward(self, x):
        h, _ = self.lstm(x)
        out = self.head(h[:, -1])
        return out if self.n_out == 1 else out.view(-1, H, self.n_out)


def one_epoch(model, opt, criterion, X, yy, batch_size, g):
    order = torch.randperm(len(X), generator=g)
    for i in range(0, len(X), batch_size):
        idx = order[i:i + batch_size]
        opt.zero_grad()
        loss = criterion(model(X[idx]), yy[idx])
        loss.backward()
        opt.step()


def train_model(model, data, criterion, epochs=20, lr=3e-3, batch_size=32, seed=0):
    Xtr, ytr, Xva, yva = data
    opt = torch.optim.Adam(model.parameters(), lr=lr)
    g = torch.Generator().manual_seed(seed)
    best, best_state = np.inf, None
    for _ in range(epochs):
        model.train()
        one_epoch(model, opt, criterion, Xtr, ytr, batch_size, g)
        model.eval()
        with torch.no_grad():
            val_loss = criterion(model(Xva), yva).item()
        if val_loss < best:
            best, best_state = val_loss, {k: v.clone() for k, v in model.state_dict().items()}
    model.load_state_dict(best_state)


QUANTILES = np.round(np.arange(0.05, 0.96, 0.05), 2)
TAU = torch.tensor(QUANTILES, dtype=torch.float32)


def pinball(pred, target):
    diff = target[..., None] - pred
    return torch.maximum(TAU * diff, (TAU - 1) * diff).mean()


def coverage(q, obs):
    return ((obs >= q[..., 0]) & (obs <= q[..., -1])).mean()


def crps(q, obs):
    diff = obs[..., None] - q
    return 2 * np.maximum(QUANTILES * diff, (QUANTILES - 1) * diff).mean()


torch.manual_seed(0)
qnet = LSTMForecaster(n_out=len(QUANTILES))
train_model(qnet, data, pinball, seed=0)
qnet.eval()
with torch.no_grad():
    q_lstm = np.sort(qnet(inputs(o_test)).numpy() * SCALE + y[o_test][:, None, None], axis=-1)
err_val = ahead(o_val) - base_val["trend + seasons"]
q_ls = base_test["trend + seasons"][..., None] + np.quantile(err_val, QUANTILES, axis=0).T
obs = ahead(o_test)
IV = N["intervals_test"]["rows"]
close(round(coverage(q_lstm, obs), 3), IV["quantile LSTM"]["coverage_per_seed"][0], 1e-9, "quantile LSTM coverage")
close(round(crps(q_lstm, obs), 3), IV["quantile LSTM"]["CRPS_per_seed"][0], 1e-9, "quantile LSTM CRPS")
close(round(coverage(q_ls, obs), 3), IV["trend + seasons + validation errors"]["coverage_90"], 1e-9, "LS coverage")
C1 = N["crps_one_forecast"]
close(round(crps(q_lstm[K_DATE, 29][None], obs[K_DATE, 29][None]), 2), C1["CRPS_mm"], 1e-9, "CRPS of the forecast drawn")
print(f"retrained quantile LSTM, seed 0: coverage {coverage(q_lstm, obs):.3f}, CRPS {crps(q_lstm, obs):.3f} mm")


# ------------------------------------------------------------------ 1. the station
def station():
    fig, axes = plt.subplots(2, 1, figsize=(17, 7.6), sharex=True, gridspec_kw=dict(height_ratios=[1.6, 1]))
    ax = axes[0]
    spans = [("2015-01-01", "2020-12-31", C_TRAIN, 0.35, "train: 2015 to 2020"),
             ("2021-01-01", "2021-12-31", C_VAL, 0.15, "validation\n2021"),
             ("2022-01-01", "2022-12-31", C_TEST, 0.15, "test\n2022")]
    for a in axes:
        for d0, d1, col, al, _ in spans:
            a.axvspan(pd.Timestamp(d0), pd.Timestamp(d1), color=col, alpha=al, lw=0)
    for d0, d1, col, _, lab in spans:
        mid = pd.Timestamp(d0) + (pd.Timestamp(d1) - pd.Timestamp(d0)) / 2
        ax.text(mid, 1.02, lab, transform=ax.get_xaxis_transform(), ha="center", va="bottom", fontsize=20,
                weight="bold", color=INK if col == C_TRAIN else col)
    ax.plot(dates, y, color=C["observed"], lw=0.6)
    ax.plot(dates, signal, color=C["trend + seasons"], lw=2.4)
    ax.text(pd.Timestamp("2015-03-01"), 80, "observed, daily", fontsize=20, color=C["observed"], weight="bold")
    ax.text(pd.Timestamp("2015-03-01"), 64, f"true trend ({TRUE['velocity_mm_yr']:.0f} mm/yr) + seasons",
            fontsize=20, color=C["trend + seasons"], weight="bold")
    ax.set_ylabel("east (mm)")
    ax.spines[["top", "right"]].set_visible(False)
    a = axes[1]
    a.plot(dates, noise, color=C["persistence"], lw=0.7)
    a.plot(dates, gnss["seasonal_mm"], color=C["trend + seasons"], lw=2.4)
    a.set_ylabel("mm")
    a.set_ylim(-9, 9)
    a.text(1.005, 0.72, "seasons\n3 + 1 mm", transform=a.transAxes, fontsize=19, color=C["trend + seasons"],
           weight="bold", va="center")
    a.text(1.005, 0.22, f"noise\nstd {SYS['noise_std_mm']:.2f} mm", transform=a.transAxes, fontsize=19,
           color=MUTED, weight="bold", va="center")
    a.xaxis.set_major_locator(mdates.YearLocator())
    a.xaxis.set_major_formatter(mdates.DateFormatter("%Y"))
    a.spines[["top", "right"]].set_visible(False)
    fig.subplots_adjust(hspace=0.12, right=0.86)
    save(fig, "station.png")


# ------------------------------------------------------------------ 2. baselines from one test forecast date
def baselines_fig():
    fig, ax = plt.subplots(figsize=(17, 7.2))
    past = np.arange(J - 120, J + 1)
    fut = J + LEAD
    ax.axvspan(dates.iloc[J], dates.iloc[fut[-1]], color=C_TEST, alpha=0.08, lw=0)
    ax.plot(dates.iloc[past], y[past], color=C["observed"], lw=1.3)
    ax.plot(dates.iloc[fut], y[fut], "o", color=C["observed"], ms=4.5, mfc="white", mew=1.4)
    ax.axvline(dates.iloc[J], color=MUTED, lw=1.5)
    ax.text(dates.iloc[J], 1.01, f"forecast date {dates.iloc[J].date()}", transform=ax.get_xaxis_transform(),
            ha="center", va="bottom", fontsize=19, color=MUTED)
    ax.text(dates.iloc[J - 118], y[past].max() + 1.0, "observed", fontsize=20, weight="bold", color=C["observed"])
    order = ["persistence", "trend + seasons", "true trend + seasons", "seasonal naive"]
    for name in order:
        p = base_test[name][K_DATE]
        ax.plot(dates.iloc[fut], p, color=C[name], lw=3.2, ls="--" if name.startswith("true") else "-")
    # labels at the right end, spread vertically so that they do not overlap
    ends = {n: base_test[n][K_DATE][-1] for n in order}
    ypos = dict(ends)
    lab_order = sorted(order, key=lambda n: ends[n])
    for a, b in zip(lab_order[:-1], lab_order[1:]):
        if ypos[b] - ypos[a] < 2.2:
            ypos[b] = ypos[a] + 2.2
    for name in order:
        lab = "floor: true trend + seasons" if name.startswith("true") else name
        ax.text(dates.iloc[fut[-1]] + pd.Timedelta(days=3), ypos[name],
                f"{lab}  {LB[name]['MAE_mm']:.2f} mm", fontsize=19, color=C[name], weight="bold", va="center")
    ax.text(dates.iloc[fut[-1]] + pd.Timedelta(days=3), max(ypos.values()) + 3.0, "test MAE, all of 2022",
            fontsize=19, color=MUTED, va="center")
    ax.set_ylabel("east (mm)")
    ax.xaxis.set_major_locator(mdates.MonthLocator(bymonth=[10, 12, 2, 4]))
    ax.xaxis.set_major_formatter(mdates.DateFormatter("%b %Y"))
    ax.spines[["top", "right"]].set_visible(False)
    fig.subplots_adjust(right=0.66)
    save(fig, "baselines.png")


# ------------------------------------------------------------------ 3. leaderboard
def board():
    PS = N["leaderboard_test"]["per_seed_test_MAE_mm"]
    rows = [("LSTM", PS["LSTM"]), ("gradient boosting", PS["gradient boosting"]), ("trend + seasons", None),
            ("persistence", None)]
    fig = plt.figure(figsize=(17, 6.4))
    ax = fig.add_axes((0.2, 0.17, 0.47, 0.73))
    n = len(rows)
    xmax = 3.2
    for i, (name, seeds) in enumerate(rows):
        r = LB[name]
        yy = n - 1 - i
        ax.barh(yy, r["MAE_mm"], color=C[name], alpha=0.4 if seeds else 0.3, height=0.7, edgecolor="none")
        txt = f"{r['MAE_mm']:.2f}"
        if seeds:
            ax.scatter(seeds, yy + np.array([-0.18, 0.0, 0.18]), s=130, color=C[name], edgecolor="white", lw=1.5,
                       zorder=3)
            txt += f" ± {r['std_3seeds_ddof1']:.2f}"
        ax.text(max([r["MAE_mm"]] + (seeds or [])) + 0.04, yy + 0.22, txt, va="center", ha="left", fontsize=20,
                color=INK, weight="bold" if i == 0 else "normal")
    floor = LB["true trend + seasons"]["MAE_mm"]
    ax.axvline(floor, color=C["true trend + seasons"], lw=2.5, ls="--")
    ax.text(floor - 0.04, n - 0.35, f"floor {floor:.2f} mm\n(true trend + seasons)", ha="right", va="bottom",
            fontsize=19, color=INK)
    ax.set_yticks(range(n), [r[0] for r in rows][::-1], fontsize=21)
    ax.set_xlim(0, xmax); ax.set_ylim(-0.6, n + 0.6)
    ax.set_xlabel("test MAE over 90 days, 2022 (mm)  (lower is better)", fontsize=20)
    ax.spines[["top", "right"]].set_visible(False)
    sn = LB["seasonal naive"]["MAE_mm"]
    fig.text(0.2, 0.02, f"seasonal naive: {sn:.2f} mm, off the scale", fontsize=19, color=MUTED, ha="left")
    cols = [("MASE", lambda r: f"{r['MASE']:.2f}"), ("skill", lambda r: f"{r['skill_vs_persistence']:.2f}"),
            ("weights", lambda r: f"{r['weights']:,}" if r["weights"] else "0")]
    xs = [0.75, 0.84, 0.94]
    for x, (head, _) in zip(xs, cols):
        fig.text(x, 0.93, head, ha="center", va="bottom", fontsize=20, color=MUTED, weight="bold")
    for i, (name, _) in enumerate(rows):
        yf = ax.transData.transform((0, n - 1 - i))[1] / fig.dpi / fig.get_figheight()
        for x, (_, f) in zip(xs, cols):
            fig.text(x, yf, f(LB[name]), ha="center", va="center", fontsize=20, color=INK)
    fig.text(0.845, 0.02, "skill = 1 − MAE / MAE of persistence", fontsize=19, color=MUTED, ha="center")
    save(fig, "board.png")


# ------------------------------------------------------------------ 4. recursive against direct
def recursive():
    LM = N["lead_time_test"]["MAE_mm_by_lead"]
    floor = LM["true trend + seasons"][-1]          # the floor at lead 90, as in the notebook's text (cell 37)
    fig, ax = canvas(17, 8.2, 34, 16.4)
    cw, ch = 1.15, 1.0                      # one cell = one day

    def cells(x0, y0, kinds):
        for i, kind in enumerate(kinds):
            fc = {"obs": "#c9c3b8", "pred": C["gradient boosting"], "out": "white", "lstm": C["LSTM"]}[kind]
            ec = C["gradient boosting"] if kind == "out" else "white"
            ax.add_patch(Rectangle((x0 + i * cw, y0), cw * 0.92, ch, fc=fc, ec=ec, lw=2.5 if kind == "out" else 1,
                                   zorder=3))

    # recursive: three steps of the loop
    ax.text(0.3, 15.6, "recursive: gradient boosting, one day per step", fontsize=23, weight="bold",
            color=C["gradient boosting"], va="center")
    for s in range(3):
        y0 = 13.0 - 1.75 * s
        kinds = ["obs"] * (7 - s) + ["pred"] * s
        cells(1.6, y0, kinds)
        ax.text(1.2, y0 + ch / 2, f"step {s + 1}", fontsize=19, ha="right", va="center", color=MUTED)
        box(ax, 11.0, y0 - 0.05, 3.0, ch + 0.1, "trees", C["gradient boosting"], fs=19)
        arrow(ax, (1.6 + 7 * cw + 0.1, y0 + ch / 2), (10.9, y0 + ch / 2), lw=2, ms=18)
        arrow(ax, (14.1, y0 + ch / 2), (15.3, y0 + ch / 2), lw=2, ms=18)
        cells(15.4, y0, ["out"])
        ax.text(15.4 + cw * 0.46, y0 + ch / 2, f"+{s + 1}", fontsize=18, ha="center", va="center",
                color=C["gradient boosting"], weight="bold", zorder=5)
        if s < 2:     # the prediction becomes an input of the next step
            arrow(ax, (15.4 + cw * 0.46, y0 - 0.05), (1.6 + (6 - s) * cw + cw * 0.46, y0 - 1.75 + ch + 0.05),
                  color=C["gradient boosting"], lw=2.2, ms=18, rad=-0.08)
    ax.text(1.6, 8.55, "… 90 steps: each prediction is fed back as an input", fontsize=20, color=INK, va="center")
    # direct
    ax.text(0.3, 6.6, "direct: LSTM, all 90 days at once", fontsize=23, weight="bold", color=C["LSTM"],
            va="center")
    y0 = 4.1
    cells(1.6, y0, ["obs"] * 7)
    ax.text(1.2, y0 + ch / 2, "once", fontsize=19, ha="right", va="center", color=MUTED)
    arrow(ax, (1.6 + 7 * cw + 0.1, y0 + ch / 2), (10.9, y0 + ch / 2), lw=2, ms=18)
    box(ax, 11.0, y0 - 0.05, 3.0, ch + 0.1, "LSTM", C["LSTM"], fs=19)
    arrow(ax, (14.1, y0 + ch / 2), (15.3, y0 + ch / 2), lw=2, ms=18)
    for i in range(3):
        ax.add_patch(Rectangle((15.4 + i * cw, y0), cw * 0.92, ch, fc="white", ec=C["LSTM"], lw=2.5, zorder=3))
        ax.text(15.4 + i * cw + cw * 0.46, y0 + ch / 2, f"+{i + 1}", fontsize=18, ha="center", va="center",
                color=C["LSTM"], weight="bold", zorder=5)
    ax.text(15.4 + 3 * cw + 0.1, y0 + ch / 2, "… +90", fontsize=19, va="center", color=C["LSTM"], weight="bold")
    ax.text(1.6, 2.3, "observed days (the past year for the trees, 90 days for the LSTM)", fontsize=19,
            color=MUTED, va="center")
    ax.add_patch(Rectangle((1.6, 1.0), cw * 0.92, ch * 0.8, fc="#c9c3b8", ec="white", zorder=3))
    ax.text(1.6 + cw + 0.2, 1.4, "observed", fontsize=19, va="center", color=MUTED)
    ax.add_patch(Rectangle((6.0, 1.0), cw * 0.92, ch * 0.8, fc=C["gradient boosting"], ec="white", zorder=3))
    ax.text(6.0 + cw + 0.2, 1.4, "predicted, used as input", fontsize=19, va="center", color=MUTED)
    # the measured result: test MAE at lead 1 and lead 90, mean of 3 seeds (numbers.json, cell 36)
    x0 = 23.2
    ax.add_patch(FancyBboxPatch((x0, 1.0), 10.5, 14.3, boxstyle="round,pad=0,rounding_size=0.3", fc="white",
                                ec=LIGHT, lw=2.5))
    ax.text(x0 + 5.25, 14.3, "test MAE (mm), 3 seeds", fontsize=21, ha="center", va="center", weight="bold")
    ax.text(x0 + 5.0, 12.9, "lead 1", fontsize=20, ha="center", color=MUTED, va="center")
    ax.text(x0 + 8.3, 12.9, "lead 90", fontsize=20, ha="center", color=MUTED, va="center")
    for yy, name in [(11.2, "gradient boosting"), (8.4, "LSTM")]:
        ax.text(x0 + 0.5, yy, "trees" if name.startswith("grad") else "LSTM", fontsize=21, color=C[name],
                weight="bold", va="center")
        ax.text(x0 + 5.0, yy, f"{LM[name][0]:.2f}", fontsize=26, ha="center", va="center")
        ax.text(x0 + 8.3, yy, f"{LM[name][-1]:.2f}", fontsize=26, ha="center", va="center", weight="bold",
                color=C[name])
    ax.text(x0 + 0.5, 5.6, "floor", fontsize=21, color=INK, weight="bold", va="center")
    ax.text(x0 + 5.0, 5.6, f"{LM['true trend + seasons'][0]:.2f}", fontsize=26, ha="center", va="center")
    ax.text(x0 + 8.3, 5.6, f"{LM['true trend + seasons'][-1]:.2f}", fontsize=26, ha="center", va="center")
    ax.text(x0 + 5.25, 3.3, f"at lead 90, trees +{LM['gradient boosting'][-1] - floor:.2f} mm\n"
            f"above the floor, LSTM +{LM['LSTM'][-1] - floor:.2f} mm", fontsize=19, ha="center", va="center",
            color=INK)
    save(fig, "recursive.png")


# ------------------------------------------------------------------ 5. intervals from one test date
def interval():
    fig, axes = plt.subplots(1, 2, figsize=(17, 6.6), sharey=True)
    past = np.arange(J - 60, J + 1)
    fut = J + LEAD
    yo = y[fut]
    panels = [("least squares + validation errors", q_ls[K_DATE], C["trend + seasons"],
               IV["trend + seasons + validation errors"], "1 fit"),
              ("quantile LSTM (seed 0 drawn)", q_lstm[K_DATE], C["quantile LSTM"], IV["quantile LSTM"], "3 seeds")]
    for ax, (title, q, col, row, nseed) in zip(axes, panels):
        ax.fill_between(dates.iloc[fut], q[:, 0], q[:, -1], color=col, alpha=0.25, lw=0)
        ax.plot(dates.iloc[fut], q[:, 9], color=col, lw=2.5)
        ax.plot(dates.iloc[past], y[past], color=C["observed"], lw=1.3)
        out = (yo < q[:, 0]) | (yo > q[:, -1])
        ax.plot(dates.iloc[fut][~out], yo[~out], "o", color=C["observed"], ms=5, mfc="white", mew=1.3)
        ax.plot(dates.iloc[fut][out], yo[out], "o", color=RED, ms=9)
        ax.axvline(dates.iloc[J], ymax=0.6, color=MUTED, lw=1.5)
        ax.set_title(title, fontsize=21, color=col, loc="left")
        wb = dict(fc="white", ec="none", alpha=0.9, pad=2)
        ax.text(0.03, 0.95, f"this date: {out.sum()} of 90 days outside", transform=ax.transAxes, fontsize=19,
                color=RED, va="top", bbox=wb, zorder=6)
        cov = f"{100 * row['coverage_90']:.1f}%"
        if row["coverage_std_ddof1"] is not None:
            cov += f" ± {100 * row['coverage_std_ddof1']:.1f}"
        ax.text(0.03, 0.83, f"all of 2022: {cov} inside ({nseed})", transform=ax.transAxes, fontsize=19,
                color=INK, va="top", weight="bold", bbox=wb, zorder=6)
        ax.text(0.03, 0.71, f"width {row['width_lead1_mm']:.1f} mm at lead 1, {row['width_lead90_mm']:.1f} mm "
                f"at lead 90", transform=ax.transAxes, fontsize=19, color=col, va="top")
        ax.xaxis.set_major_locator(mdates.MonthLocator(bymonth=[12, 2, 4]))
        ax.xaxis.set_major_formatter(mdates.DateFormatter("%b %Y"))
        ax.spines[["top", "right"]].set_visible(False)
    lo = min(q_ls[K_DATE].min(), q_lstm[K_DATE].min(), y[past].min())
    hi = max(q_ls[K_DATE].max(), q_lstm[K_DATE].max(), y[past].max(), yo.max())
    axes[0].set_ylim(lo - 1, hi + 0.8 * (hi - lo))
    axes[0].set_ylabel("east (mm)")
    fig.subplots_adjust(wspace=0.06)
    save(fig, "interval.png")


# ------------------------------------------------------------------ 6. pinball loss and CRPS
def pinball_crps():
    fig, axes = plt.subplots(1, 2, figsize=(17, 6.6), gridspec_kw=dict(width_ratios=[1, 1.15]))
    ax = axes[0]
    e = np.linspace(-4, 4, 201)
    for tau, col, ls in [(0.95, C["quantile LSTM"], "-"), (0.5, MUTED, "--")]:
        ax.plot(e, np.maximum(tau * e, (tau - 1) * e), color=col, lw=3.5, ls=ls)
    ax.text(2.1, 3.0, "τ = 0.95", fontsize=21, color=C["quantile LSTM"], weight="bold", ha="right")
    ax.text(-0.6, 1.6, "τ = 0.5", fontsize=21, color=MUTED, weight="bold", ha="right")
    ax.text(3.95, 0.05, "0.95 per mm of\nunder-forecast", fontsize=19, color=C["quantile LSTM"], ha="right",
            va="bottom")
    ax.annotate("0.05 per mm of\nover-forecast", xy=(-2.6, 0.13), xytext=(-3.9, 3.0), fontsize=19,
                color=C["quantile LSTM"], ha="left", va="bottom",
                arrowprops=dict(arrowstyle="->", color=C["quantile LSTM"], lw=1.5))
    ax.axvline(0, color=LIGHT, lw=1.5, zorder=0)
    ax.set(xlabel="y − q (mm)", ylabel="pinball loss (mm)", xlim=(-4, 4), ylim=(0, 4))
    ax.set_title("pinball loss of one quantile", loc="left")
    ax.spines[["top", "right"]].set_visible(False)
    # CRPS of one forecast: the 19 quantiles of the quantile LSTM (seed 0), test date index 30, lead 30
    ax = axes[1]
    lead = 30
    q = q_lstm[K_DATE, lead - 1]
    yo = obs[K_DATE, lead - 1]
    xs = np.linspace(min(q[0], yo) - 5.5, max(q[-1], yo) + 2.0, 600)
    cdf = np.interp(xs, q, QUANTILES, left=np.nan, right=np.nan)
    step = (xs >= yo).astype(float)
    inside = ~np.isnan(cdf)
    ax.fill_between(xs[inside], cdf[inside], step[inside], color=C["quantile LSTM"], alpha=0.25, lw=0)
    ax.plot(q, QUANTILES, "o-", color=C["quantile LSTM"], ms=7, lw=2.5)
    ax.plot(xs, step, color=INK, lw=3)
    ax.text(yo - 0.2, 0.42, f"observed\n{yo:.1f} mm", fontsize=19, color=INK, va="center", ha="right",
            weight="bold")
    ax.text(q[-1] - 1.6, 0.4, "forecast CDF:\n19 quantiles", fontsize=19, color=C["quantile LSTM"], ha="left",
            va="center", weight="bold")
    ax.set(xlabel="east (mm), lead 30 days", ylabel="probability ≤ x", ylim=(-0.03, 1.08))
    ax.set_title("CRPS: area between CDF and step", loc="left")
    ax.text(0.02, 0.97, f"this forecast: {crps(q[None], np.array([yo])):.2f} mm\n"
            f"2022 mean: {IV['quantile LSTM']['CRPS_mm']:.2f} mm\n(3 seeds)", transform=ax.transAxes,
            fontsize=19, color=INK, ha="left", va="top")
    ax.spines[["top", "right"]].set_visible(False)
    fig.subplots_adjust(wspace=0.22)
    save(fig, "pinball_crps.png")


# ------------------------------------------------------------------ 7. error against lead
def horizon():
    LM = N["lead_time_test"]["MAE_mm_by_lead"]
    HZ = N["lead_time_test"]["horizons_days"]
    h_floor = HZ["LSTM beats true trend + seasons up to lead"]
    assert h_floor == HZ["gradient boosting beats true trend + seasons up to lead"]
    h_pers = N["lead_time_test"]["persistence beats trend + seasons up to lead"]
    fig, ax = plt.subplots(figsize=(17, 6.8))
    names = ["persistence", "trend + seasons", "gradient boosting", "LSTM", "true trend + seasons"]
    for name in names:
        ax.plot(LEAD, LM[name], color=C[name], lw=3.2, ls="--" if name.startswith("true") else "-")
        lab = "floor: true trend + seasons" if name.startswith("true") else name
        dy = {"true trend + seasons": -0.07, "LSTM": 0.05, "trend + seasons": 0.06}.get(name, 0)
        ax.text(91.5, LM[name][-1] + dy, lab, fontsize=20, color=C[name], weight="bold", va="center")
    ax.axvspan(0.5, h_floor + 0.5, color=C["LSTM"], alpha=0.15, lw=0)
    ax.annotate(f"leads 1 to {h_floor} d: both learned\nmodels below the floor", xy=(h_floor, 1.45),
                xytext=(12, 1.22), fontsize=19, color=INK, va="center",
                arrowprops=dict(arrowstyle="-", color=INK, lw=1.5))
    ax.axvline(h_pers, color=C["persistence"], lw=2, ls=":")
    ax.text(h_pers - 1, 3.55, f"persistence beats trend\n+ seasons up to lead {h_pers} d", fontsize=19,
            color=MUTED, va="center", ha="right")
    ax.set(xlabel="lead time (days)", ylabel="test MAE (mm)", xlim=(0, 90), ylim=(0.95, 3.9))
    ax.set_xticks([1, 10, 20, 30, 40, 50, 60, 70, 80, 90])
    ax.spines[["top", "right"]].set_visible(False)
    fig.subplots_adjust(right=0.72)
    save(fig, "horizon.png")


# ------------------------------------------------------------------ 8. events flagged by the interval (cell 40)
def rare():
    EF = N["event_flags"]
    ev = mlgeo_synth.inject_rare_events(np.zeros(len(test)), rate_per_year=6.0, duration_days=(2, 6),
                                        shape="spike", tail="gpd", seed=0)
    amp = ev["amplitude"].to_numpy()
    assert ev["event_id"].max() + 1 == EF["n_events"] and int((amp > 0).sum()) == EF["event_days"]
    close(round(amp.max(), 1), EF["largest_mm"], 1e-9, "largest event")
    y_ev = y.copy()
    y_ev[test] += ev["value"].to_numpy()
    o1 = np.arange(test[0] - 1, test[-1])
    with torch.no_grad():
        q1 = np.sort(qnet(inputs(o1, y_ev)).numpy()[:, 0] * SCALE + y_ev[o1][:, None], axis=-1)
    flag = (y_ev[o1 + 1] < q1[:, 0]) | (y_ev[o1 + 1] > q1[:, -1])
    assert flag.tolist() == EF["flag_by_day"], "event flags differ from numbers.json"
    groups = {"no event": amp == 0, "event, size < 10 mm": (amp > 0) & (amp < 10), "event, size ≥ 10 mm": amp >= 10}
    fig, axes = plt.subplots(1, 2, figsize=(17, 6.6), gridspec_kw=dict(width_ratios=[1.35, 1]))
    ax = axes[0]
    d = dates.iloc[test]
    ax.plot(d, y_ev[test], color=C["observed"], lw=1.3)
    ev_day, quiet = amp > 0, amp == 0
    ax.plot(d[flag & ev_day], y_ev[test][flag & ev_day], "o", color=RED, ms=10, zorder=4)
    ax.plot(d[flag & quiet], y_ev[test][flag & quiet], "o", color=C["persistence"], ms=6, zorder=3)
    ax.set_ylabel("east (mm)")
    ax.set_title(f"2022 with {EF['n_events']} events added", loc="left")
    k = int(np.argmax(amp))
    ax.annotate(f"largest: {EF['largest_mm']:.1f} mm", xy=(d.iloc[k], y_ev[test][k]),
                xytext=(d.iloc[k] - pd.Timedelta(days=170), y_ev[test][k] - 12), fontsize=19, color=RED,
                va="center", arrowprops=dict(arrowstyle="-", color=RED, lw=1.5))
    ax.text(0.02, 0.97, "flagged: event day", transform=ax.transAxes, fontsize=19, color=RED, weight="bold",
            va="top")
    ax.text(0.02, 0.87, "flagged: no event", transform=ax.transAxes, fontsize=19, color=MUTED, weight="bold",
            va="top")
    ax.xaxis.set_major_locator(mdates.MonthLocator(bymonth=[1, 4, 7, 10]))
    ax.xaxis.set_major_formatter(mdates.DateFormatter("%b"))
    ax.spines[["top", "right"]].set_visible(False)
    ax = axes[1]
    G = EF["groups"]
    keys = ["no event", "event, size < 10 mm", "event, size ≥ 10 mm"]
    labels = ["no event", "< 10 mm", "≥ 10 mm"]
    cols = [C["persistence"], RED, RED]
    for i, (key, col) in enumerate(zip(keys, cols)):
        g = G[key]
        assert g["flagged"] == int(flag[groups[key]].sum())
        ax.bar(i, g["fraction"], width=0.6, color=col, alpha=0.8)
        ax.text(i, g["fraction"] + 0.02, f"{g['flagged']} of {g['days']}", ha="center", va="bottom", fontsize=20)
    ax.axhline(0.10, color=INK, ls="--", lw=2)
    ax.text(1.01, 0.10, "10%", transform=ax.get_yaxis_transform(), fontsize=19, color=INK, va="center")
    ax.set_xticks(range(3), labels, fontsize=19)
    ax.set_ylabel("days outside the interval")
    ax.set_ylim(0, 0.62)
    ax.set_title("lead-1 90% interval; dashed: 10%", loc="left")
    ax.spines[["top", "right"]].set_visible(False)
    fig.subplots_adjust(wspace=0.28)
    save(fig, "rare.png")


# ------------------------------------------------------------------ 2b. why MASE is above 1 at 90 days
def mase():
    LM = N["lead_time_test"]["MAE_mm_by_lead"]
    scale = N["split"]["MASE_denominator_mm"]
    fig, ax = plt.subplots(figsize=(17, 3.9))
    for name in ["persistence", "LSTM", "true trend + seasons"]:
        ax.plot(LEAD, LM[name], color=C[name], lw=3.2, ls="--" if name.startswith("true") else "-")
        lab = "truth: true trend + seasons" if name.startswith("true") else name
        dy = {"LSTM": 0.07, "true trend + seasons": -0.07}.get(name, 0)
        ax.text(91.5, LM[name][-1] + dy, lab, fontsize=20, color=C[name], weight="bold", va="center")
    ax.axhline(scale, color=RED, lw=2.5)
    ax.fill_between([0, 90], 0, scale, color=RED, alpha=0.08, lw=0)
    ax.text(48, 1.22, f"MASE < 1: error below {scale:.3f} mm, the mean one-day change of the training years",
            fontsize=19, color=RED, ha="center", va="center")
    ax.set(xlabel="lead (days)", ylabel="test MAE (mm)", xlim=(0, 90), ylim=(1.0, 3.9))
    ax.set_xticks([1, 10, 20, 30, 40, 50, 60, 70, 80, 90])
    ax.spines[["top", "right"]].set_visible(False)
    fig.subplots_adjust(right=0.74)
    save(fig, "mase.png")


station()
baselines_fig()
mase()
board()
recursive()
interval()
pinball_crps()
horizon()
rare()
