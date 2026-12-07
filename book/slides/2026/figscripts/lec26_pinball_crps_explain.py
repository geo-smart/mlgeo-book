"""Explainer figures for the pinball loss and CRPS (lecture deck lec26_forecasting).

Run from the repository root:
    pixi run python book/slides/2026/figscripts/lec26_pinball_crps_explain.py

Writes into book/slides/2026/figs/lec26_forecasting/:
    explain_pinball.png   the pinball loss for one quantile level, with two worked costs
    explain_quantile.png  why the mean pinball loss is smallest at the quantile
    explain_crps.png      CRPS as the area between a forecast CDF and the step at the observation
and prints every number drawn on them. All values are illustrative ("for example"), except the
noise standard deviation of 2.38 mm, which is the synthetic station of notebook 4.9 (section 1).
"""
from math import erf, exp, pi, sqrt
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402

OUT = Path(__file__).resolve().parents[1] / "figs" / "lec26_forecasting"
plt.rcParams.update({"font.size": 20, "axes.titlesize": 22, "axes.titleweight": "bold", "axes.labelsize": 20,
                     "xtick.labelsize": 18, "ytick.labelsize": 18, "mathtext.fontset": "dejavusans"})
QCOL, MCOL, OBS, GREY = "#AA3377", "#666666", "#222222", "#BBBBBB"


def pinball(d, tau):
    """Loss of one observation; d = observation - quantile."""
    return np.maximum(tau * d, (tau - 1) * d)


# ---------------------------------------------------------------- 1. the tilted V
d = np.linspace(-4, 4, 401)
fig, ax = plt.subplots(figsize=(15, 6.2))
ax.plot(d, pinball(d, 0.95), color=QCOL, lw=4, label=r"$\tau$ = 0.95")
ax.plot(d, pinball(d, 0.5), color=MCOL, lw=3, ls="--", label=r"$\tau$ = 0.5 (half the absolute error)")
for dd, txt, xy in [(2.0, "observation 2 mm ABOVE q\ncost 0.95 × 2 = 1.9", (0.25, 2.75)),
                    (-2.0, "observation 2 mm BELOW q\ncost 0.05 × 2 = 0.1", (-3.95, 2.2))]:
    ax.plot(dd, pinball(dd, 0.95), "o", color=QCOL, ms=14, zorder=4)
    ax.annotate(txt, (dd, pinball(dd, 0.95)), xytext=xy, fontsize=19, color=QCOL,
                arrowprops=dict(arrowstyle="->", color=QCOL, lw=1.8))
ax.axvline(0, color=GREY, lw=1)
ax.set(xlabel="observation − quantile forecast q  (mm)", ylabel="loss (mm)", ylim=(-0.1, 4.0))
ax.text(0.01, 0.98, r"$L_\tau(y, q) = \tau\,(y-q)$  if $y \geq q$" "\n" r"$L_\tau(y, q) = (1-\tau)\,(q-y)$  if $y < q$",
        transform=ax.transAxes, ha="left", va="top", fontsize=24,
        bbox=dict(boxstyle="round,pad=0.4", fc="white", ec=GREY))
ax.legend(loc="lower right", fontsize=18, frameon=False)
ax.spines[["top", "right"]].set_visible(False)
plt.tight_layout()
fig.savefig(OUT / "explain_pinball.png", dpi=110)
plt.close(fig)
print("pinball: tau 0.95, +2 mm ->", pinball(2.0, 0.95), "; -2 mm ->", round(pinball(-2.0, 0.95), 3))

# ---------------------------------------------------------------- 2. the minimum is the quantile
rng = np.random.default_rng(0)
obs = 88.0 + 2.38 * rng.standard_normal(200)          # 200 possible positions tomorrow, for example
qs = np.linspace(82, 95, 521)
mean_loss = {tau: np.array([pinball(obs - q, tau).mean() for q in qs]) for tau in (0.5, 0.95)}
q_best = {tau: qs[np.argmin(mean_loss[tau])] for tau in mean_loss}
emp = {tau: np.quantile(obs, tau) for tau in mean_loss}

fig, (a0, a1) = plt.subplots(1, 2, figsize=(15, 6.2), gridspec_kw={"width_ratios": [1, 1.25]})
a0.scatter(rng.uniform(0, 1, obs.size), obs, s=22, color=OBS, alpha=0.6)
for tau, c, ls in [(0.95, QCOL, "-"), (0.5, MCOL, "--")]:
    frac = (obs <= q_best[tau]).mean()
    a0.axhline(q_best[tau], color=c, lw=3, ls=ls)
    a0.text(1.03, q_best[tau], f"{q_best[tau]:.1f} mm\n{frac:.0%} below", color=c, fontsize=18, va="center")
a0.set(xticks=[], ylabel="east position (mm)", xlim=(0, 1.55), title="200 possible observations")
a0.spines[["top", "right", "bottom"]].set_visible(False)
for tau, c, ls in [(0.95, QCOL, "-"), (0.5, MCOL, "--")]:
    a1.plot(qs, mean_loss[tau], color=c, lw=3.5, ls=ls, label=rf"$\tau$ = {tau}")
    a1.plot(q_best[tau], mean_loss[tau].min(), "o", color=c, ms=13)
a1.set(xlabel="quantile forecast q (mm)", ylabel="mean loss over the 200 (mm)", title="slide q, keep the lowest",
       ylim=(0, 3.2))
a1.legend(fontsize=18, frameon=False, loc="upper center")
a1.spines[["top", "right"]].set_visible(False)
plt.tight_layout()
fig.savefig(OUT / "explain_quantile.png", dpi=110)
plt.close(fig)
for tau in (0.5, 0.95):
    print(f"tau {tau}: best q {q_best[tau]:.2f} mm, empirical quantile {emp[tau]:.2f} mm, "
          f"fraction below {(obs <= q_best[tau]).mean():.3f}")


# ---------------------------------------------------------------- 3. CRPS as an area
def Phi(z):
    return 0.5 * (1 + erf(z / sqrt(2)))


def crps_normal(mu, sigma, y):
    """Closed form for a Gaussian forecast (Gneiting & Raftery 2007)."""
    z = (y - mu) / sigma
    return sigma * (z * (2 * Phi(z) - 1) + 2 * exp(-z * z / 2) / sqrt(2 * pi) - 1 / sqrt(pi))


y_obs = 86.6
x = np.linspace(78, 96, 1801)
cases = [("a single number", 85.0, None), ("sharp, on target", 86.3, 1.0),
         ("wide", 86.3, 4.0), ("sharp, off target", 83.0, 1.0)]
fig, axes = plt.subplots(1, 4, figsize=(16, 5.6), sharey=True)
for ax, (name, mu, sig) in zip(axes, cases):
    step = (x >= y_obs).astype(float)
    if sig is None:
        F = (x >= mu).astype(float)
        crps = abs(y_obs - mu)
    else:
        F = np.array([Phi((xx - mu) / sig) for xx in x])
        crps = crps_normal(mu, sig, y_obs)
    area = np.trapezoid((F - step) ** 2, x)
    ax.fill_between(x, F, step, color=QCOL, alpha=0.3, step=None)
    ax.plot(x, step, color=OBS, lw=2.5)
    ax.plot(x, F, color=QCOL, lw=3.5)
    ax.set_title(f"{name}\nCRPS {crps:.2f} mm", fontsize=20)
    ax.set(xlabel="east (mm)", xticks=[80, 85, 90, 95])
    ax.spines[["top", "right"]].set_visible(False)
    print(f"CRPS {name}: closed form {crps:.3f} mm, numerical area {area:.3f} mm")
axes[0].set_ylabel("probability ≤ x")
axes[0].text(y_obs + 0.4, 0.45, "observed\n86.6", fontsize=17, color=OBS)
fig.suptitle(r"CRPS $= \int \left(F(x) - \mathbb{1}\{x \geq y\}\right)^2 dx$:"
             "  the area between the forecast CDF (purple) and the step at the observation (black)",
             fontsize=19, y=0.99)
plt.tight_layout()
fig.savefig(OUT / "explain_crps.png", dpi=110)
plt.close(fig)
print("CRPS of a single number equals its absolute error:", abs(y_obs - 85.0))
