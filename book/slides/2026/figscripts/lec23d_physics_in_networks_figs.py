"""Cartoons for lecture 23d (where to put the physics in a network), tied to notebook 4.8 (mlgeo_4.8_PINN.ipynb).

Sources of the numbers on the figures:
- figs/lec23d_physics_in_networks/numbers.json: values dumped by a cell appended to notebook 4.8 during the execution
  that produced the saved notebook (the cell is removed afterwards), so times and scores match its printed outputs;
  each top-level key names the notebook section. Every error, accuracy, U and K printed on a figure is read from this
  file; means over seeds are computed here from the per-seed values.
- Recomputed here with the notebook's own code: the true plume field (section 1, exact Fourier solution), the station
  records (section 1, default_rng(0)), the first simulations of the prior (section 3, default_rng(1)), the dawn
  reports of the fog example (section 4) and the SINDy library of the clean field (section 5.2). These are data.
- Retrained here, seed 0, with the code of section 2: the network fitted to the stations only and the PINN (the
  lambda kept on validation), for the Hovmoller panels of pinn_result.png (about 20 s on one CPU thread). The script
  stops if their field errors differ from numbers.json.
- Map (plume_map.png): Natural Earth 1:110m land (naciscdn.org, cached by pooch), south polar stereographic
  (EPSG:3031); stations, start and the 50S circle from section 1.
- Crops of reproduced CC BY figures (papers/, see papers/SOURCES.md): beucler2024_fig1_q_rh_panels.png (the q and RH
  panels of Beucler et al. 2024, Fig. 1, side by side) and gao2026_fig1a_sindy_shred.png (panel A of Gao et al. 2026,
  Fig. 1, the letter and the top of panel C painted white); williams2024_fig3a_truth_shred_rows.png (the ground-truth
  and SHRED rows of Williams et al. 2024, Fig. 3A); yuval2020_fig2a_mean_precipitation.png (panel a of Yuval &
  O'Gorman 2020, Fig. 2, letter painted white); harder2023_fig8_lr_hr_soft_smcl.png (four panels of Harder et al.
  2023, Fig. 8, rearranged 2 x 2, colorbar cut); cuomo2022_fig2_loss_terms.png (the
  dashed physics-informed box of Cuomo et al. 2022, Fig. 2: output u, derivative nodes, three loss terms);
  yuval2020_fig1abc_no_colorbar.png and yuval2020_fig1abc_tropics.png (Yuval & O'Gorman 2020, Fig. 1, colorbar cut;
  the second also cut below 45S, for the literature thumbnail).
- Redrawn paper figures: after_raissi2019_burgers.png follows Fig. 1 of Raissi et al. (2019) (arXiv:1711.10561):
  equation, N_u = 100 and N_f = 10,000 read in the paper; the field is the exact solution computed here (Cole-Hopf);
  the 100 marked points and the collocation dots are drawn at random, for example. after_brunton2016_sindy.png
  follows Fig. 1 of Brunton et al. (2016) for the Lorenz system with its classic values sigma 10, rho 28, beta 8/3.
- No figure carries its own source line: credits and notebook cells go on the slides (.credit).

Figures (figs/lec23d_physics_in_networks/):
 0. plume_map.png       the 50S circle, the six stations and the start of the plume on a south polar map
 1. four_places.png, four_places_numbers.png, four_places_results.png   one network, the four places physics can
                         enter, numbered in the notebook's order (1 loss, 2 data, 3 inputs, 4 architecture); the second
                         lists the notebook's result for each place in four boxes (no longer on a slide); the third is
                         the diagram with each place labelled by its result (the summary slide)
    four_places_tasks.png  the four places with the notebook section and Your-turn cell of each (hand-off slide)
 2. hovmoller.png        the plume at 50S: longitude-time diagram, six stations, the equation with U and K
 3. pinn_loss.png        the PINN: (x, t) -> q, automatic derivatives, residual, data term, total loss; U, K trained
    lambda_sweep.png     validation rms against lambda: how the weight of the physics term was chosen
 4. pinn_result.png      truth, network on stations only, PINN (seed 0), with the recovered U and K
    pinn_board.png       field error: bar = mean of 3 seeds, dot = one seed, baselines as rows
 5. sim_training.png     simulations -> network -> (U, K); in range and out of range
 6. features.png         fog: raw (T, Td) vs the RH feature; balanced accuracy against training size, present and +4 C
 7. shred.png            SHRED in miniature: 3 sensor histories -> LSTM -> decoder -> field; error against interpolation
 8. sindy.png            SINDy in miniature: library columns, coefficients after thresholding against the truth
 9. after_raissi2019_burgers.png, after_brunton2016_sindy.png   redrawn cartoons of paper figures that are not CC BY
    rasp2018_design.png  the training and test climates of the networks of Rasp et al. (2018), Fig. 5B (schematic)

Regenerate (from the repository root, about 20 s):
    pixi run python book/slides/2026/figscripts/lec23d_physics_in_networks_figs.py   (about 40 s)
"""
import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import torch  # noqa: E402
from matplotlib.patches import Circle, FancyArrowPatch, FancyBboxPatch, Rectangle  # noqa: E402
from torch import nn  # noqa: E402

HERE = Path(__file__).resolve().parent
FIGS = HERE.parent / "figs" / "lec23d_physics_in_networks"
FIGS.mkdir(parents=True, exist_ok=True)
N = json.loads((FIGS / "numbers.json").read_text())
plt.rcParams.update({"font.size": 20, "axes.titlesize": 22, "axes.titleweight": "bold", "axes.labelsize": 20,
                     "xtick.labelsize": 18, "ytick.labelsize": 18, "mathtext.fontset": "dejavusans"})
INK, MUTED, LIGHT = "#26241f", "#6e675c", "#e8e4dc"
# one color per place, used on every figure of the deck
C_DATA, C_IN, C_ARCH, C_LOSS = "#0072B2", "#009E73", "#E69F00", "#D55E00"
NET = "#56B4E9"
ST_TR, ST_VA = "#EE6677", "#4477AA"     # training and validation stations, as in the notebook's figures


def save(fig, name):
    fig.savefig(FIGS / name, dpi=110, bbox_inches="tight", pad_inches=0.15, facecolor="white")
    plt.close(fig)
    print("wrote", name)


def canvas(w, h, xmax, ymax, fig=None, rect=(0, 0, 1, 1)):
    fig = plt.figure(figsize=(w, h)) if fig is None else fig
    ax = fig.add_axes(rect)
    ax.set_xlim(0, xmax); ax.set_ylim(0, ymax); ax.axis("off")
    return fig, ax


def arrow(ax, p, q, color=INK, lw=2.5, ms=22, rad=0.0, ls="-", z=4):
    ax.add_patch(FancyArrowPatch(p, q, arrowstyle="-|>", mutation_scale=ms, color=color, lw=lw,
                                 linestyle=ls, connectionstyle=f"arc3,rad={rad}", zorder=z))


def box(ax, x, y, w, h, text, fc, fs=20, tc="white", ec="none", lw=2, weight="bold", ls="-"):
    ax.add_patch(FancyBboxPatch((x, y), w, h, boxstyle="round,pad=0.02,rounding_size=0.2", fc=fc, ec=ec,
                                lw=lw, ls=ls, zorder=2))
    ax.text(x + w / 2, y + h / 2, text, ha="center", va="center", fontsize=fs, color=tc, weight=weight, zorder=3)


def tag(ax, x, y, num, color, fs=22):
    """A numbered disc marking one of the four places."""
    ax.add_patch(Circle((x, y), 0.42, fc=color, ec="white", lw=2, zorder=6))
    ax.text(x, y, str(num), ha="center", va="center", fontsize=fs, color="white", weight="bold", zorder=7)


def mean(v):
    return float(np.mean(v))


# ------------------------------------------------------------------ the system of notebook 4.8, cell 3 (data)
R_EARTH, LAT, DAY = 6.371e6, 50.0, 86400.0
CIRC = 2 * np.pi * R_EARTH * np.cos(np.radians(LAT))
LON = np.arange(360.0)
S = N["setup"]
U_TRUE, K_TRUE = S["U_true_m_s"], S["K_true_m2_s"]
LON0, WIDTH = S["lon0_E"], S["width_deg"]
STATIONS = np.array(S["stations_E"])
NOISE = S["noise"]
t_obs = np.arange(S["n_times"]) * 6 * 3600.0
days = t_obs / DAY
TRAIN, VAL = [0, 1, 2, 3, 4], 5


def simulate(U, K, lon0, width, t):
    # notebook 4.8 cell 3: exact solution of q_t + U q_x = K q_xx on the latitude circle
    k = 2 * np.pi * np.fft.rfftfreq(360, d=CIRC / 360)
    dist = (LON - lon0 + 180) % 360 - 180
    q0 = np.exp(-0.5 * (dist / width) ** 2)
    modes = np.fft.rfft(q0)[None] * np.exp(-1j * k * U * t[:, None] - K * k ** 2 * t[:, None])
    return np.fft.irfft(modes, n=360, axis=-1)


truth = simulate(U_TRUE, K_TRUE, LON0, WIDTH, t_obs)
obs = truth[:, STATIONS] + NOISE * np.random.default_rng(0).standard_normal((len(t_obs), len(STATIONS)))
far = np.min(np.abs((LON[None] - STATIONS[:, None] + 180) % 360 - 180), axis=0) > 5


def field_error(field):
    return np.sqrt(((field - truth)[:, far] ** 2).mean())


def hovmoller(ax, f, lon=LON, d=days, stations=True, val=True):
    ax.pcolormesh(lon, d, f, cmap="Greys", shading="auto", vmin=0, vmax=1, rasterized=True)
    if stations:
        for s in STATIONS[TRAIN]:
            ax.axvline(s, color=ST_TR, lw=2.2)
        if val:
            ax.axvline(STATIONS[VAL], color=ST_VA, lw=2.6, ls="--")
    ax.set_xticks([0, 90, 180, 270, 360])
    ax.set_xlim(0, 359)


# ------------------------------------------------------------------ retrain seed 0 (notebook 4.8 cells 9 and 14)
torch.set_num_threads(1)
TS, XS = 10 * DAY, CIRC / (2 * np.pi)


def as_t(a):
    return torch.tensor(np.asarray(a, dtype=np.float32))


T_ST, X_ST = np.meshgrid(t_obs / TS, np.radians(STATIONS), indexing="ij")
x_tr, t_tr, q_tr = as_t(X_ST[:, TRAIN].ravel()), as_t(T_ST[:, TRAIN].ravel()), as_t(obs[:, TRAIN].ravel())
T_GRID, X_GRID = (as_t(a) for a in np.meshgrid(t_obs / TS, np.radians(LON), indexing="ij"))


class FieldNet(nn.Module):
    def __init__(self, width=32):
        super().__init__()
        self.f = nn.Sequential(nn.Linear(3, width), nn.Tanh(), nn.Linear(width, width), nn.Tanh(),
                               nn.Linear(width, width), nn.Tanh(), nn.Linear(width, 1))

    def forward(self, x, t):
        return self.f(torch.stack([torch.sin(x), torch.cos(x), t], dim=-1))[..., 0]


def d(y, x):
    return torch.autograd.grad(y, x, torch.ones_like(y), create_graph=True)[0]


def fit_field(weight, seed, steps=3000, n_col=500, lr=5e-3):
    torch.manual_seed(seed)
    net = FieldNet()
    log_U = nn.Parameter(torch.tensor(np.log(10.0 * TS / XS), dtype=torch.float32))
    log_K = nn.Parameter(torch.tensor(np.log(3e5 * TS / XS ** 2), dtype=torch.float32))
    opt = torch.optim.Adam(list(net.parameters()) + [log_U, log_K], lr=lr)
    g = torch.Generator().manual_seed(seed)
    for _ in range(steps):
        opt.zero_grad()
        loss = ((net(x_tr, t_tr) - q_tr) ** 2).mean()
        if weight > 0:
            x = (2 * np.pi * torch.rand(n_col, generator=g)).requires_grad_(True)
            t = torch.rand(n_col, generator=g).requires_grad_(True)
            q = net(x, t)                   # notebook 4.8, section 2, residual(): same order of derivatives
            q_t = d(q, t)
            q_x = d(q, x)
            r = q_t + log_U.exp() * q_x - log_K.exp() * d(q_x, x)
            loss = loss + weight * (r ** 2).mean()
        loss.backward()
        opt.step()
    with torch.no_grad():
        field = net(X_GRID, T_GRID).numpy()
    return field, log_U.exp().item() * XS / TS, log_K.exp().item() * XS ** 2 / TS


RUNS = N["PINN vs plain, 3 seeds"]
PLAIN, PINN = RUNS["network, stations only"], RUNS["PINN"]
LAMBDA = N["lambda chosen on validation station"]
plain_field, _, _ = fit_field(0.0, 0)
pinn_field, U0, K0 = fit_field(LAMBDA, 0)
for name, f, ref in [("plain", plain_field, PLAIN["field_error"][0]), ("PINN", pinn_field, PINN["field_error"][0])]:
    e = field_error(f)
    assert abs(e - ref) < 2e-3, f"{name}: field error {e:.4f} here, {ref} in numbers.json"
    print(f"retrained {name}, seed 0: field error {e:.4f} (numbers.json {ref})")
assert abs(U0 - PINN["U"][0]) < 0.05 and abs(K0 / PINN["K"][0] - 1) < 0.01

# the numbers each place gave (for four_places_numbers.png and the result figures)
FOG = N["fog balanced accuracy, rows"]


def fog(inputs, n, col):
    return [r[col] for r in FOG if r["inputs"].startswith(inputs) and r["n"] == n]


SIM = N["simulation-trained network"]
SH = N["SHRED and plain networks"]
SHB = N["SHRED baselines"]
SI = N["SINDy coefficients"]
BASE = N["field baselines"]
RERUN = N["rerun check rms, seed 0"]


# ------------------------------------------------------------------ 1. the four places
def place_label(ax, x, y, num, color, name, what):
    """Disc + name on one line, centered at x; the short description under it."""
    half = 0.24 * len(name) + 0.1
    tag(ax, x - half - 0.5, y, num, color)
    ax.text(x, y, name, ha="center", va="center", fontsize=24, color=color, weight="bold")
    for i, line in enumerate(what.split("\n")):
        ax.text(x, y - 1.0 - 0.85 * i, line, ha="center", va="center", fontsize=20, color=INK)


def four_places():
    """One network and the four places, numbered in the order of notebook 4.8 (sections 2 to 5)."""
    fig, ax = canvas(17, 6.6, 34, 13.2)
    yc = 6.3
    # 2. the training set: a stack of simulated longitude-time diagrams (cartoon)
    for i in range(3):
        ax.add_patch(Rectangle((1.4 + 0.35 * i, yc - 1.6 - 0.35 * i), 3.6, 3.2, fc="white", ec=C_DATA, lw=2.5,
                               zorder=2 + i))
    for k in range(4):
        ax.plot([2.3 + 0.7 * k, 3.0 + 0.7 * k], [yc - 2.1, yc + 0.6], color=MUTED, lw=4, zorder=6,
                alpha=0.25 + 0.15 * k)
    ax.text(3.4, yc - 3.1, "training set", ha="center", va="center", fontsize=20, color=MUTED)
    arrow(ax, (5.7, yc - 0.3), (8.1, yc - 0.3), lw=2.5)
    # the network: inputs, two hidden layers, output
    layers = [(9.0, 3, C_IN), (12.2, 5, NET), (15.4, 5, NET), (18.6, 1, INK)]
    pos = []
    for x, n, col in layers:
        ys = yc - 0.3 + 1.25 * (np.arange(n) - (n - 1) / 2)
        pos.append([(x, y) for y in ys])
        for y in ys:
            ax.add_patch(Circle((x, y), 0.42, fc=col, ec="white", lw=2, zorder=4))
    for a, b in zip(pos[:-1], pos[1:]):
        for p in a:
            for q in b:
                ax.plot([p[0], q[0]], [p[1], q[1]], color=MUTED, lw=0.9, alpha=0.6, zorder=1)
    ax.add_patch(FancyBboxPatch((11.3, yc - 3.7), 5.0, 6.8, boxstyle="round,pad=0,rounding_size=0.3", fill=False,
                                ec=C_ARCH, lw=3, ls="--", zorder=0))
    # 1. the loss
    arrow(ax, (19.2, yc - 0.3), (21.4, yc - 0.3), lw=2.5)
    box(ax, 21.6, yc - 1.9, 11.8, 3.2, "data + λ × residual²", C_LOSS, fs=23)
    place_label(ax, 27.5, yc + 3.4, 1, C_LOSS, "loss", "the equation's residual")
    place_label(ax, 3.4, yc + 4.4, 2, C_DATA, "data", "train on\nsimulations")
    place_label(ax, 9.0, yc - 4.9, 3, C_IN, "inputs", "physical features (RH)")
    place_label(ax, 13.8, yc + 5.6, 4, C_ARCH, "architecture", "structure inside")
    ax.plot([13.8, 13.8], [yc + 3.15, yc + 4.1], color=C_ARCH, lw=2, ls="--")
    save(fig, "four_places.png")


def four_places_numbers():
    """The four places as four boxes, each with what notebook 4.8 measured (no diagram: large type)."""
    sh = {m: mean(v["test_rms"]) for m, v in SH.items()}
    fogm = {(inp, n, c): mean(fog(inp, n, c)) for inp in ["raw", "physical"] for n in [200] for c in ["present", "warmer"]}
    res = [
        (1, C_LOSS, "loss: PINN", [
            "field error {:.3f}".format(PINN["field_error_mean"]),
            "without physics {:.3f}".format(PLAIN["field_error_mean"]),
            "U {:.1f} m/s, K {:.2f} × 10⁶ m²/s".format(PINN["U_mean"], PINN["K_mean"] / 1e6),
            "failed: λ = 100, field smeared"]),
        (2, C_DATA, "data: simulations", [
            "observed: U {:.1f} to {:.1f} m/s".format(min(SIM["observed_U"]), max(SIM["observed_U"])),
            "45 m/s jet: U {:.1f} to {:.1f}".format(min(SIM["fast45_U"]), max(SIM["fast45_U"])),
            "rerun misses the stations by {:.3f}".format(RERUN["fast jet, U = 45 m/s"]),
            "failed: outside the simulated range"]),
        (3, C_IN, "inputs: RH", [
            "200 mornings: RH {:.3f}, raw {:.3f}".format(fogm["physical", 200, "present"], fogm["raw", 200, "present"]),
            "4 °C warmer: raw {:.3f}, RH {:.3f}".format(fogm["raw", 200, "warmer"], fogm["physical", 200, "warmer"]),
            "balanced accuracy, 3 seeds",
            "RH did not fail"]),
        (4, C_ARCH, "architecture / structure", [
            "SHRED {:.3f}; plain network {:.3f}".format(sh["SHRED: LSTM + decoder"], sh["network, 2-day window"]),
            "last time only {:.3f}".format(sh["network, last time only"]),
            "SINDy, clean field: U, K to 3 digits",
            "failed: SINDy at noise {}".format(NOISE)]),
    ]
    fig, ax = canvas(17, 7.2, 34, 14.4)
    for k, (num, col, head, lines) in enumerate(res):
        x0, y0 = 0.3 + 17.0 * (k % 2), 7.35 - 7.25 * (k // 2)
        ax.add_patch(FancyBboxPatch((x0, y0), 16.3, 6.85, boxstyle="round,pad=0,rounding_size=0.3", fc="white",
                                    ec=col, lw=3, zorder=1))
        tag(ax, x0 + 1.0, y0 + 5.95, num, col, fs=22)
        ax.text(x0 + 1.9, y0 + 5.95, head, ha="left", va="center", fontsize=26, color=col, weight="bold")
        for i, line in enumerate(lines):
            ax.text(x0 + 0.8, y0 + 4.6 - 1.15 * i, line, ha="left", va="center", fontsize=24,
                    color=MUTED if line.startswith(("failed", "RH did", "balanced")) else INK)
    save(fig, "four_places_numbers.png")


def four_places_results():
    """The diagram of four_places.png, each place labelled with what notebook 4.8 measured there (numbers.json)."""
    sh = {m: mean(v["test_rms"]) for m, v in SH.items()}
    fog200 = {inp: mean(fog(inp, 200, "present")) for inp in ["raw", "physical"]}
    fig, ax = canvas(17.5, 7.4, 35, 14.8)
    yc, ox = 7.2, 0.8                                  # center line of the network; shift right of four_places.png
    for i in range(3):                                 # 2. the training set (cartoon)
        ax.add_patch(Rectangle((ox + 1.4 + 0.35 * i, yc - 1.6 - 0.35 * i), 3.6, 3.2, fc="white", ec=C_DATA, lw=2.5,
                               zorder=2 + i))
    for k in range(4):
        ax.plot([ox + 2.3 + 0.7 * k, ox + 3.0 + 0.7 * k], [yc - 2.1, yc + 0.6], color=MUTED, lw=4, zorder=6,
                alpha=0.25 + 0.15 * k)
    ax.text(ox + 3.4, yc - 3.1, "3,000 simulations", ha="center", va="center", fontsize=20, color=MUTED)
    arrow(ax, (ox + 5.7, yc - 0.3), (ox + 8.1, yc - 0.3), lw=2.5)
    layers = [(9.0, 3, C_IN), (12.2, 5, NET), (15.4, 5, NET), (18.6, 1, INK)]
    pos = []
    for x, n, col in layers:
        ys = yc - 0.3 + 1.25 * (np.arange(n) - (n - 1) / 2)
        pos.append([(ox + x, y) for y in ys])
        for y in ys:
            ax.add_patch(Circle((ox + x, y), 0.42, fc=col, ec="white", lw=2, zorder=4))
    for a, b in zip(pos[:-1], pos[1:]):
        for p in a:
            for q in b:
                ax.plot([p[0], q[0]], [p[1], q[1]], color=MUTED, lw=0.9, alpha=0.6, zorder=1)
    ax.add_patch(FancyBboxPatch((ox + 11.3, yc - 3.7), 5.0, 6.8, boxstyle="round,pad=0,rounding_size=0.3",
                                fill=False, ec=C_ARCH, lw=3, ls="--", zorder=0))
    arrow(ax, (ox + 19.2, yc - 0.3), (ox + 21.4, yc - 0.3), lw=2.5)
    box(ax, ox + 21.6, yc - 1.9, 11.8, 3.2, "data + λ × residual²", C_LOSS, fs=23)

    def result(x, y, num, color, name, lines, fail=None):
        """Disc + name, then the measured result (first line bold), then the measured failure in red, if any."""
        half = 0.24 * len(name) + 0.1
        tag(ax, x - half - 0.5, y, num, color)
        ax.text(x, y, name, ha="center", va="center", fontsize=24, color=color, weight="bold")
        for i, line in enumerate(lines):
            ax.text(x, y - 1.0 - 0.9 * i, line, ha="center", va="center", fontsize=21, color=INK,
                    weight="bold" if i == 0 else "normal")
        if fail:
            ax.text(x, y - 1.0 - 0.9 * len(lines), fail, ha="center", va="center", fontsize=21, color="#b3402a")

    lam100 = N["lambda sweep, seed 0"]["100.0"]
    result(ox + 27.5, yc + 4.6, 1, C_LOSS, "loss", [
        "field error {:.3f}".format(PINN["field_error_mean"]),
        "{:.3f} without physics".format(PLAIN["field_error_mean"])])
    # the failure of the loss goes under its box, in the lower right (seed 0 of the lambda sweep)
    ax.text(ox + 27.5, yc - 2.9, "failed: λ = 100, U = {:.1f} m/s".format(lam100["U"]), ha="center", va="center",
            fontsize=21, color="#b3402a")
    ax.text(ox + 27.5, yc - 3.8, "largest value of the field {:.2f} (truth 1)".format(lam100["max_field"]),
            ha="center", va="center", fontsize=21, color="#b3402a")
    result(ox + 3.4, yc + 4.6, 2, C_DATA, "data", [
        "U = {:.1f} to {:.1f} m/s".format(min(SIM["observed_U"]), max(SIM["observed_U"]))],
        fail="failed: 45 m/s jet, {:.1f} to {:.1f}".format(min(SIM["fast45_U"]), max(SIM["fast45_U"])))
    result(ox + 9.6, yc - 4.95, 3, C_IN, "inputs", [
        "fog: RH {:.3f}, raw {:.3f}".format(fog200["physical"], fog200["raw"])])
    result(ox + 13.8, yc + 6.6, 4, C_ARCH, "architecture", [
        "SHRED {:.3f}; plain network {:.3f}".format(sh["SHRED: LSTM + decoder"], sh["network, 2-day window"]),
        "SINDy: U, K to 3 digits"], fail="failed: SINDy at noise {}".format(NOISE))
    save(fig, "four_places_results.png")




def four_places_tasks():
    """The hand-off strip: each place, the notebook section that builds it and its Your-turn cell (notebook 4.8)."""
    fig, ax = canvas(17, 2.3, 34, 4.6)
    tasks = [(1, C_LOSS, "loss", "section 2 · Your turn (1)"), (2, C_DATA, "data", "section 3 · Your turn (2)"),
             (3, C_IN, "inputs", "section 4 · Your turn (3)"), (4, C_ARCH, "architecture", "section 5 · Your turn (4)")]
    for k, (num, col, name, where) in enumerate(tasks):
        x0 = 0.2 + 8.5 * k
        ax.add_patch(FancyBboxPatch((x0, 0.3), 8.1, 4.0, boxstyle="round,pad=0,rounding_size=0.3", fc="white",
                                    ec=col, lw=3))
        tag(ax, x0 + 1.0, 3.1, num, col, fs=22)
        ax.text(x0 + 1.8, 3.1, name, ha="left", va="center", fontsize=26, color=col, weight="bold")
        ax.text(x0 + 4.05, 1.4, where, ha="center", va="center", fontsize=21, color=INK)
    save(fig, "four_places_tasks.png")


four_places()
four_places_numbers()
four_places_results()
four_places_tasks()

# ------------------------------------------------------------------ 2. the plume and its equation
fig = plt.figure(figsize=(17, 7.6))
ax = fig.add_axes([0.06, 0.13, 0.46, 0.72])
hovmoller(ax, truth)
ax.set(xlabel="longitude (°E)", ylabel="time (days)")
for s in STATIONS:
    ax.text(s, 10.25, f"{s}", ha="center", va="bottom", fontsize=17, color=ST_VA if s == STATIONS[VAL] else ST_TR,
            weight="bold")
ax.text(-8, 11.4, "stations along 50°S (°E)", ha="left", va="bottom", fontsize=18, color=MUTED)
# the streak: center longitude of the plume, U t on the circle
deg_per_day = U_TRUE * DAY / CIRC * 360
dd = np.array([1.0, 3.6])
ax.annotate("", xy=(LON0 + deg_per_day * dd[1], dd[1]), xytext=(LON0 + deg_per_day * dd[0], dd[0]),
            arrowprops=dict(arrowstyle="-|>", color=C_LOSS, lw=3.5, mutation_scale=26))
ax.text(LON0 + deg_per_day * 2.3 + 14, 2.0, "slope: U", ha="left", va="center", fontsize=21, color=C_LOSS,
        weight="bold", bbox=dict(fc="white", ec="none", alpha=0.85))
# the widening: plus and minus one standard deviation of the plume, sqrt(width^2 + 2 K t), at day 0.5 and day 6.5
for dk in [0.5, 6.5]:
    sd = np.sqrt((WIDTH * CIRC / 360) ** 2 + 2 * K_TRUE * dk * DAY) / CIRC * 360
    c = LON0 + deg_per_day * dk
    ax.annotate("", xy=(c - sd, dk), xytext=(c + sd, dk),
                arrowprops=dict(arrowstyle="<|-|>", color=C_DATA, lw=3, mutation_scale=20))
ax.text(c - sd - 4, 6.5, "widening: K", ha="right", va="center", fontsize=21, color=C_DATA,
        weight="bold", bbox=dict(fc="white", ec="none", alpha=0.85))
ax2 = fig.add_axes([0.55, 0.0, 0.45, 1.0])
ax2.set_xlim(0, 10); ax2.set_ylim(0, 10); ax2.axis("off")
ax2.text(5, 8.2, r"$\frac{\partial q}{\partial t} + U\,\frac{\partial q}{\partial x} = K\,\frac{\partial^2 q}{\partial x^2}$",
         ha="center", va="center", fontsize=36)
ax2.text(5, 6.3, "q: aerosol optical depth of the plume\n(scaled: initial peak = 1)", ha="center", va="center",
         fontsize=20, color=INK)
ax2.text(0.6, 4.2, "U", fontsize=28, color=C_LOSS, weight="bold", va="center")
ax2.text(1.6, 4.2, f"the jet carries it east:\n{U_TRUE:.0f} m/s, for example", fontsize=20, va="center")
ax2.text(0.6, 2.0, "K", fontsize=28, color=C_DATA, weight="bold", va="center")
ax2.text(1.6, 2.0, f"storm-track eddies mix it:\n{K_TRUE / 1e6:.0f} × 10⁶ m²/s, for example", fontsize=20,
         va="center")
ax2.text(0.6, 0.4, f"one trip around 50°S: {S['days_per_circuit']:.1f} days", fontsize=19, color=MUTED, va="center")
save(fig, "hovmoller.png")

# ------------------------------------------------------------------ 3. the PINN loss
fig, ax = canvas(17, 8.4, 34, 16.8)
# network (sin x, cos x, t) -> q: the periodic input encoding is the one structural constraint inside the PINN
IN_Y = [11.4, 9.5, 7.6]
for y, lab in zip(IN_Y, ["sin x", "cos x", "t"]):
    box(ax, 0.1, y - 0.7, 2.5, 1.4, lab, C_IN, fs=20)
ax.text(1.35, 5.9, "periodic by\nconstruction", ha="center", va="center", fontsize=18, color=C_ARCH, weight="bold")
for x in [4.2, 6.4]:
    for y in np.linspace(7.0, 12.0, 5):
        ax.add_patch(Circle((x, y), 0.38, fc=NET, ec="white", lw=1.5, zorder=4))
ax.add_patch(Circle((9.0, 9.5), 0.6, fc=INK, ec="white", lw=2, zorder=4))
ax.text(9.0, 9.5, "q", ha="center", va="center", fontsize=24, color="white", weight="bold", zorder=5)
for x0, ys0, x1, ys1 in [(2.7, IN_Y, 4.2, np.linspace(7, 12, 5)), (4.2, np.linspace(7, 12, 5), 6.4,
                         np.linspace(7, 12, 5)), (6.4, np.linspace(7, 12, 5), 9.0, [9.5])]:
    for a in ys0:
        for b in ys1:
            ax.plot([x0, x1], [a, b], color=MUTED, lw=0.8, alpha=0.6, zorder=1)
ax.text(5.3, 13.4, "network", ha="center", va="center", fontsize=20, weight="bold")
# path 1: data term at the stations
arrow(ax, (9.7, 9.1), (12.6, 4.3), lw=2.5)
box(ax, 12.7, 2.4, 9.4, 2.8, "", "white", ec=ST_TR, lw=2.5)
ax.text(17.4, 4.3, "data term, 5 stations", ha="center", va="center", fontsize=20, weight="bold", color=ST_TR)
ax.text(17.4, 3.1, r"mean $(\hat q - q_{obs})^2$", ha="center", va="center", fontsize=21)
# path 2: automatic derivatives at collocation points
arrow(ax, (9.7, 9.9), (12.6, 12.6), lw=2.5)
box(ax, 12.7, 11.4, 9.4, 3.6, "", "white", ec=C_LOSS, lw=2.5)
ax.text(17.4, 14.2, "automatic differentiation", ha="center", va="center", fontsize=20, weight="bold",
        color=C_LOSS)
ax.text(17.4, 13.05, r"$q_t,\ q_x,\ q_{xx}$", ha="center", va="center", fontsize=20)
ax.text(17.4, 12.0, "at 500 random points", ha="center", va="center", fontsize=20)
arrow(ax, (17.4, 11.3), (17.4, 9.9), lw=2.5)
box(ax, 12.7, 6.9, 9.4, 2.9, "", "white", ec=C_LOSS, lw=2.5)
ax.text(17.4, 8.95, "residual of the equation", ha="center", va="center", fontsize=20, weight="bold",
        color=C_LOSS)
ax.text(17.4, 7.65, r"$r = q_t + U\,q_x - K\,q_{xx}$", ha="center", va="center", fontsize=22)
# U and K as trained knobs
for y, lab, col in [(9.3, "U", C_LOSS), (7.4, "K", C_DATA)]:
    ax.add_patch(Circle((24.0, y), 0.62, fc="white", ec=col, lw=3, zorder=4))
    ax.plot([24.0, 24.35], [y, y + 0.45], color=col, lw=3, zorder=5)
    ax.text(25.0, y, lab, ha="left", va="center", fontsize=24, color=col, weight="bold")
    arrow(ax, (23.3, y), (22.2, y - 0.2 if lab == "U" else y + 0.1), color=col, lw=2, ms=16)
ax.text(24.0, 10.9, "trained with the weights", ha="left", va="center", fontsize=19, color=INK, weight="bold")
ax.text(26.0, 9.3, "first guess 10 m/s", ha="left", va="center", fontsize=19, color=MUTED)
ax.text(26.0, 7.4, "first guess 3 × 10⁵ m²/s", ha="left", va="center", fontsize=19, color=MUTED)
# total
box(ax, 23.4, 1.8, 10.2, 4.2, "", "#fbe3d4", ec=C_LOSS, lw=3)
ax.text(28.5, 5.1, "loss", ha="center", va="center", fontsize=22, weight="bold", color=C_LOSS)
ax.text(28.5, 3.8, r"data $+\ \lambda\cdot$ mean $r^2$", ha="center", va="center", fontsize=22)
ax.text(28.5, 2.5, f"λ = {LAMBDA:g}, chosen on validation", ha="center", va="center", fontsize=18, color=MUTED)
arrow(ax, (22.2, 3.8), (23.3, 3.8), lw=2.5)
arrow(ax, (22.2, 7.0), (24.3, 6.1), lw=2.5, rad=0.2)
# update: dashed path under the boxes, back to the network
ax.plot([28.5, 28.5, 5.3], [1.7, 1.0, 1.0], color=MUTED, lw=2.2, ls=(0, (5, 4)))
arrow(ax, (5.3, 1.0), (5.3, 6.3), color=MUTED, lw=2.2, ls=(0, (5, 4)))
ax.text(14.0, 0.35, "each step updates the weights, U and K", ha="center", va="center", fontsize=19,
        color=MUTED)
save(fig, "pinn_loss.png")

# ------------------------------------------------------------------ 3b. choosing lambda on the validation station
SW = N["lambda sweep, seed 0"]
SE = N["lambda sampling error"]
lam = np.array([float(k) for k in SW])
val = np.array([SW[k]["val_rms"] for k in SW])
fig, ax = plt.subplots(figsize=(17, 6.6))
best = val.min()
ax.axhspan(best, best + SE, color=C_LOSS, alpha=0.12, lw=0)
ax.text(0.0072, best + SE + 0.003, f"best + sampling error ({SE:.3f}): cannot be told apart", ha="left",
        va="bottom", fontsize=19, color=C_LOSS)
ax.plot(lam, val, "-o", color=C_LOSS, ms=14, lw=2.5)
lv = SW[str(LAMBDA)]["val_rms"]
ax.scatter([LAMBDA], [lv], s=700, facecolor="none", edgecolor=INK, lw=2.5, zorder=5)
ax.annotate(f"kept: λ = {LAMBDA:g}, the\nlargest inside the band", xy=(LAMBDA * 1.25, lv - 0.002), xytext=(3.0, 0.012),
            fontsize=20, weight="bold", ha="left", va="center", arrowprops=dict(arrowstyle="-", color=INK, lw=1.5))
for k in SW:
    up = float(k) >= 10
    ax.text(float(k), SW[k]["val_rms"] + (0.008 if up else -0.017), f"U = {SW[k]['U']:.1f}", ha="center",
            va="bottom" if up else "top", fontsize=19, color=MUTED)
ax.set(xscale="log", xlabel="λ, weight of the physics term", ylabel="rms error, validation station",
       ylim=(0, 0.15), xlim=(0.006, 170))
ax.set_xticks(lam, [f"{v:g}" for v in lam])
ax.minorticks_off()
ax.set_title("seed 0; U in m/s (truth 20); measurement error 0.03", fontsize=20, weight="normal", color=MUTED,
             loc="left")
ax.spines[["top", "right"]].set_visible(False)
save(fig, "lambda_sweep.png")

# ------------------------------------------------------------------ 4. the PINN result
fig = plt.figure(figsize=(17, 8.2))
axes = [fig.add_axes([0.06 + 0.31 * j, 0.34, 0.28, 0.58]) for j in range(3)]
panels = [("truth", truth, f"U = {U_TRUE:.0f} m/s, K = {K_TRUE / 1e6:.1f} × 10⁶ m²/s", ""),
          ("network, stations only", plain_field, f"field error {PLAIN['field_error'][0]:.3f}", "no U, no K"),
          (f"PINN, λ = {LAMBDA:g}", pinn_field, f"field error {PINN['field_error'][0]:.3f}",
           f"U = {U0:.1f} m/s, K = {K0 / 1e6:.2f} × 10⁶ m²/s")]
for j, (ax, (name, f, l1, l2)) in enumerate(zip(axes, panels)):
    hovmoller(ax, np.clip(f, 0, 1))
    ax.set_title(name, pad=12)
    ax.set_xlabel("longitude (°E)")
    if j:
        ax.set_yticklabels([])
    xc = 0.06 + 0.31 * j + 0.14
    fig.text(xc, 0.15, l1, ha="center", va="center", fontsize=21)
    fig.text(xc, 0.07, l2, ha="center", va="center", fontsize=21, color=C_LOSS if j == 2 else MUTED,
             weight="bold" if j == 2 else "normal")
axes[0].set_ylabel("time (days)")
fig.text(0.5, -0.01, "seed 0;  red: 5 training stations, blue dashed: validation station", ha="center",
         va="center", fontsize=19, color=MUTED)
save(fig, "pinn_result.png")


# ------------------------------------------------------------------ 4b. leaderboard: bar = mean, dot = one seed
def leaderboard(name, rows, xlabel, xlim, cols, note_fmt="{:.3f}"):
    """rows: (label, mean, per-seed values or None, color, [column texts]); ranked as given."""
    fig = plt.figure(figsize=(17, 1.05 * max(len(rows), 5) + 1.6))
    ax = fig.add_axes([0.25, 1.25 / fig.get_figheight(), 0.42, 1 - 1.75 / fig.get_figheight()])
    n = len(rows)
    for i, (lab, m, seeds, col, _) in enumerate(rows):
        y = n - 1 - i
        ax.barh(y, m, color=col, alpha=0.35 if seeds else 0.2, height=0.7, edgecolor="none")
        txt = note_fmt.format(m)
        if seeds:
            ax.scatter(seeds, y + np.array([-0.18, 0.0, 0.18])[:len(seeds)], s=110, color=col, edgecolor="white",
                       lw=1.5, zorder=3)
            txt += " ± " + note_fmt.format(np.std(seeds, ddof=1))
        ax.text(max(m, max(seeds) if seeds else m) + 0.012 * (xlim[1] - xlim[0]), y + 0.28, txt, va="center",
                ha="left", fontsize=19, color=INK, weight="bold" if i == 0 else "normal")
    ax.set_yticks(range(n), [r[0] for r in rows][::-1], fontsize=20)
    ax.set_xlim(*xlim); ax.set_ylim(-0.6, n - 0.4)
    ax.set_xlabel(xlabel + "  (lower is better)", fontsize=19)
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


pinn_rows = [
    (f"PINN, λ = {LAMBDA:g}", PINN["field_error_mean"], PINN["field_error"], C_LOSS,
     [f"{PINN['U_mean']:.1f}", f"{PINN['K_mean'] / 1e6:.2f}", f"{mean(PINN['time_s']):.1f}"]),
    ("interpolation, 5 stations", BASE["interpolation between 5 stations"], None, MUTED, ["–", "–", "0"]),
    ("network, stations only", PLAIN["field_error_mean"], PLAIN["field_error"], NET,
     ["–", "–", f"{mean(PLAIN['time_s']):.1f}"]),
    ("no plume (q = 0)", BASE["no plume (q = 0)"], None, MUTED, ["–", "–", "0"]),
]
pinn_rows.sort(key=lambda r: r[1])
leaderboard("pinn_board.png", pinn_rows, "field error: rms(field − truth) away from stations", (0, 0.3),
            ["U (m/s)", "K (10⁶)", "train (s)"])

# ------------------------------------------------------------------ 5. physics in the data: train on simulations
rng = np.random.default_rng(1)            # the prior draws of notebook 4.8 cells 26-27, same order
U_sim = rng.uniform(10, 30, 3000)
K_sim = np.exp(rng.uniform(np.log(3e5), np.log(3e6), 3000))
lon0_sim, width_sim = rng.uniform(120, 180, 3000), rng.uniform(8, 16, 3000)
fig = plt.figure(figsize=(17, 6.9))         # wide enough to fill the 1536 x 619 px figure area of the slide
_, ax = canvas(17, 6.9, 21, 15.2, fig=fig, rect=(0, 0, 0.62, 1))
for i in range(4):          # the first four simulations of the prior, stacked
    x0, y0 = 0.4 + 0.55 * (3 - i), 3.2 + 0.85 * (3 - i)
    sub = fig.add_axes([x0 / 21 * 0.62, y0 / 15.2, 4.0 / 21 * 0.62, 6.2 / 15.2])
    sub.pcolormesh(LON, days, simulate(U_sim[i], K_sim[i], lon0_sim[i], width_sim[i], t_obs), cmap="Greys",
                   shading="auto", vmin=0, vmax=1, rasterized=True)
    sub.set_xticks([]); sub.set_yticks([])
    for sp in sub.spines.values():
        sp.set_color(C_DATA); sp.set_linewidth(2.5)
    if i == 0:
        sub.set_title(f"U = {U_sim[i]:.1f} m/s", fontsize=20, weight="normal", pad=4)
ax.text(3.4, 14.3, "3,000 simulations", ha="center", va="center", fontsize=22, weight="bold", color=C_DATA)
ax.text(3.4, 2.0, "U 10 to 30 m/s\nK 0.3 to 3 × 10⁶ m²/s", ha="center", va="center", fontsize=19)
arrow(ax, (6.6, 7.6), (8.6, 7.6), lw=2.5)
ax.text(10.3, 9.6, "6 stations\n× 41 times", ha="center", va="center", fontsize=19)
box(ax, 8.8, 6.2, 3.4, 2.8, "", NET)
ax.text(10.5, 7.6, "246", ha="center", va="center", fontsize=20, color="white", weight="bold", zorder=4)
arrow(ax, (12.4, 7.6), (13.6, 7.6), lw=2.5)
box(ax, 13.7, 6.2, 3.0, 2.8, "64, 32", NET, fs=20)
arrow(ax, (16.9, 7.6), (17.9, 7.6), lw=2.5)
ax.text(19.5, 7.6, "U, K,\nstart,\nwidth", ha="center", va="center", fontsize=20, weight="bold")
ax.text(13.0, 4.6, "trained on the simulations only;\nno equation in the loss", ha="center", va="center",
        fontsize=19, color=MUTED)
# the results
ax2 = fig.add_axes([0.69, 0.25, 0.30, 0.64])
ax2.axvspan(10, 30, color=C_DATA, alpha=0.12, lw=0)
ax2.text(20, 2.0, "range of the\nsimulations", ha="center", va="bottom", fontsize=20, color=C_DATA)
ax2.plot([0, 50], [0, 50], color=INK, lw=1.5)
ax2.scatter([20] * 3, SIM["observed_U"], s=150, color=ST_VA, edgecolor="white", lw=1.5, zorder=4)
ax2.scatter([45] * 3, SIM["fast45_U"], s=150, color=C_LOSS, edgecolor="white", lw=1.5, zorder=4)
ax2.annotate(f"observed plume:\n{min(SIM['observed_U']):.1f} to {max(SIM['observed_U']):.1f}", xy=(19.5, 21),
             xytext=(1, 41), fontsize=20, ha="left", va="center", color=ST_VA,
             arrowprops=dict(arrowstyle="-", color=ST_VA, lw=1.5))
ax2.text(42.5, 21.5, f"45 m/s jet:\n{min(SIM['fast45_U']):.1f}\nto {max(SIM['fast45_U']):.1f}", fontsize=20,
         ha="center", va="bottom", color=C_LOSS)
ax2.set(xlim=(0, 50), ylim=(0, 50), xlabel="true U (m/s)", ylabel="network's U (m/s)")
ax2.tick_params(labelsize=20)
ax2.set_title("one dot per seed", fontsize=20, weight="normal", color=MUTED, loc="left")
ax2.spines[["top", "right"]].set_visible(False)
fig.text(0.84, 0.03, f"rerun − stations: {RERUN['observed (section 1)']:.3f} observed,\n"
         f"{RERUN['fast jet, U = 45 m/s']:.3f} for the 45 m/s jet (seed 0)", ha="center", va="bottom", fontsize=20)
save(fig, "sim_training.png")

# ------------------------------------------------------------------ 6. physics in the inputs: fog at dawn
def e_sat(T):
    return 6.1094 * np.exp(17.625 * T / (T + 243.04))


def dawn(n, seed, warming=0.0):
    # notebook 4.8 section 4, dawn_obs: T, vapor pressure e, wind, RH, fog
    r6 = np.random.default_rng(seed)
    T = r6.normal(4, 3, n)
    rh = 100 * e_sat(T - r6.exponential(1.5, n)) / e_sat(T)
    wind = r6.gamma(2.0, 1.5, n)
    T = T + warming
    fogp = ((rh > 95) & (wind < 3)) ^ (r6.random(n) < 0.05)
    return T, rh / 100 * e_sat(T), wind, rh, fogp


T, e, wind, RH, fogp = (a[:1000] for a in dawn(7000, 0))          # the first 1,000 mornings of the present
Tw, ew, _, _, fogw = (a[:1000] for a in dawn(5000, 1, 4.0))       # the first 1,000 of the +4 C climate
FOGC, CLR = "#4477AA", "#BBBBBB"
fig, axes = plt.subplots(1, 3, figsize=(18, 6.6), gridspec_kw={"width_ratios": [1, 1, 1.25]})
ax = axes[0]
ax.scatter(Tw, ew, s=10, color="#e9c46a", alpha=0.6)
ax.scatter(T[~fogp], e[~fogp], s=14, color=CLR)
ax.scatter(T[fogp], e[fogp], s=14, color=FOGC)
tt = np.linspace(-8, 20, 100)
ax.plot(tt, 0.95 * e_sat(tt), color=INK, lw=2.5, ls="--")
ax.text(-7, 7.3, "RH = 95%", fontsize=19, color=INK, rotation=22)
ax.text(9.5, 3.0, "+4 °C climate", fontsize=19, color="#c9a227", weight="bold")
ax.set(xlabel="T (°C)", ylabel="vapor pressure e (hPa)", xlim=(-8, 20), ylim=(0, 22))
ax.set_title("raw: T, e, wind", color=MUTED)
ax = axes[1]
ax.scatter(wind[~fogp], RH[~fogp], s=14, color=CLR, label="clear")
ax.scatter(wind[fogp], RH[fogp], s=14, color=FOGC, label="fog")
ax.add_patch(Rectangle((0, 95), 3, 6, fill=False, ec=INK, lw=2.5, ls="--"))
ax.annotate("fog rule: RH > 95%,\nwind < 3 m/s", xy=(3, 95), xytext=(3.8, 62), fontsize=18, ha="left",
            va="center", bbox=dict(fc="white", ec="none", alpha=0.9),
            arrowprops=dict(arrowstyle="-", color=INK, lw=1.5, relpos=(0.1, 1.0)))
ax.set(xlabel="wind (m/s)", ylabel="relative humidity (%)", xlim=(0, 10), ylim=(40, 101))
ax.set_title("physical: RH, wind", color=C_IN)
ax.legend(loc="lower left", fontsize=18, markerscale=3, frameon=False)
ax = axes[2]
nn_ = [50, 200, 1000]
for inp, col, lab in [("raw", MUTED, "raw"), ("physical", C_IN, "RH")]:
    for clim, mk, ls, off in [("present", "o", "-", -0.04), ("warmer", "s", "--", 0.04)]:
        m = [mean(fog(inp, n, clim)) for n in nn_]
        ax.plot(nn_, m, ls, color=col, lw=2.5)
        for n in nn_:
            v = fog(inp, n, clim)
            ax.scatter([n * 10 ** off] * len(v), v, s=70, marker=mk, color=col if clim == "present" else "white",
                       edgecolor=col, lw=2, zorder=3)
ax.axhline(N["fog rule ceiling"], color=INK, lw=1.5, ls=":")
ax.text(52, N["fog rule ceiling"] + 0.006, f"the rule itself {N['fog rule ceiling']:.3f}", ha="left",
        va="bottom", fontsize=17)
ax.text(110, 0.66, "200 mornings, mean of 3:", color=INK, fontsize=19)
ax.text(110, 0.615, f"RH {mean(fog('physical', 200, 'present')):.3f}, +4 °C {mean(fog('physical', 200, 'warmer')):.3f}",
        color=C_IN, fontsize=19, weight="bold")
ax.text(110, 0.57, f"raw {mean(fog('raw', 200, 'present')):.3f}, +4 °C {mean(fog('raw', 200, 'warmer')):.3f}",
        color=MUTED, fontsize=19, weight="bold")
ax.scatter([], [], marker="o", color=INK, label="present climate")
ax.scatter([], [], marker="s", color="white", edgecolor=INK, lw=2, label="4 °C warmer")
ax.legend(loc="lower right", fontsize=17, frameon=False)
ax.set(xscale="log", xticks=nn_, xticklabels=["50", "200", "1000"], ylim=(0.45, 0.98),
       xlabel="training mornings", ylabel="balanced accuracy (test)")
ax.set_title("dot = one seed, line = mean", color=MUTED, fontsize=19, weight="normal")
for a in axes:
    a.spines[["top", "right"]].set_visible(False)
plt.tight_layout(w_pad=2.5)
save(fig, "features.png")

# ------------------------------------------------------------------ 7. SHRED in miniature
SENS = [0, 2, 4]                                 # stations at 175E, 265E, 355E (notebook 4.8 cell 44)
L, k_end = 8, 12                                 # the 8 times (2 days) ending at day 3: the plume is near 220E
fig = plt.figure(figsize=(17, 7.2))
_, ax = canvas(17, 7.2, 26, 11.0, fig=fig, rect=(0, 0, 0.64, 1))
ax.text(2.6, 10.3, "3 sensors, last 2 days", ha="center", va="center", fontsize=20, weight="bold")
for j, sidx in enumerate(SENS):
    y0 = 6.9 - 2.9 * j
    sub = fig.add_axes([0.4 / 26 * 0.66, y0 / 11.0, 4.6 / 26 * 0.66, 2.1 / 11.0])
    sub.plot(days[k_end - L + 1:k_end + 1], obs[k_end - L + 1:k_end + 1, sidx], "o-", color=ST_TR, lw=2, ms=6)
    sub.set_ylim(-0.1, 1.0); sub.set_xticks([]); sub.set_yticks([])
    for sp in ["top", "right"]:
        sub.spines[sp].set_visible(False)
    ax.text(5.4, y0 + 1.05, f"{STATIONS[sidx]}°E", ha="left", va="center", fontsize=19, color=ST_TR)
    arrow(ax, (7.3, y0 + 1.05), (9.0, 5.4), lw=1.8, ms=16)
box(ax, 9.1, 3.9, 4.6, 3.0, "LSTM\n32", "#CC79A7", fs=21)
arrow(ax, (13.9, 5.4), (15.0, 5.4), lw=2.5)
box(ax, 15.1, 3.9, 4.6, 3.0, "decoder\n64 → 72", C_ARCH, fs=21)
arrow(ax, (19.9, 5.4), (20.9, 5.4), lw=2.5)
ax.text(11.4, 2.5, "reads the 8 times\nin order", ha="center", va="center", fontsize=18, color=MUTED)
ax.text(17.4, 2.5, "last state\n→ field", ha="center", va="center", fontsize=18, color=MUTED)
sub = fig.add_axes([21.0 / 26 * 0.66, 3.0 / 11.0, 4.6 / 26 * 0.66, 4.8 / 11.0])
lon5 = LON[::5]
sub.plot(lon5, truth[k_end, ::5], color=INK, lw=2.5, label="target")
interp3 = np.interp(lon5, STATIONS[SENS], obs[k_end, SENS], period=360)
sub.plot(lon5, interp3, color=MUTED, lw=2, ls="--", label="interpolation")
sub.scatter(STATIONS[SENS], obs[k_end, SENS], s=60, color=ST_TR, zorder=4)
sub.set_xticks([0, 180, 360]); sub.set_yticks([]); sub.set_ylim(-0.1, 1.0)
sub.tick_params(labelsize=17)
sub.spines[["top", "right", "left"]].set_visible(False)
ax.text(23.5, 9.2, "field, every 5°", ha="center", va="center", fontsize=20, weight="bold")
ax.text(23.5, 1.4, "black: target, dashed:\ninterpolation (day 3)", ha="center", va="center", fontsize=17,
        color=MUTED)
# the error: SHRED against a plain network on the same windows (no recurrence) and the baselines
ax3 = fig.add_axes([0.83, 0.12, 0.16, 0.74])
rows = [("SHRED", mean(SH["SHRED: LSTM + decoder"]["test_rms"]), SH["SHRED: LSTM + decoder"]["test_rms"], "#CC79A7"),
        ("plain net,\n2 days", mean(SH["network, 2-day window"]["test_rms"]), SH["network, 2-day window"]["test_rms"],
         NET),
        ("plain net,\nlast time", mean(SH["network, last time only"]["test_rms"]),
         SH["network, last time only"]["test_rms"], NET),
        ("interpolation", SHB["interp_3_sensors"], None, MUTED),
        ("no plume", SHB["no_plume"], None, MUTED)]
for i, (lab, m, seeds, col) in enumerate(rows):
    y = len(rows) - 1 - i
    ax3.barh(y, m, color=col, alpha=0.35 if seeds else 0.2, height=0.7)
    if seeds:
        ax3.scatter(seeds, y + np.array([-0.18, 0, 0.18]), s=100, color=col, edgecolor="white", lw=1.5, zorder=3)
    ax3.text(max([m] + (seeds or [])) + 0.008, y, f"{m:.3f}", va="center", ha="left", fontsize=19, weight="bold" if i == 0 else "normal")
ax3.set_yticks(range(len(rows)), [r[0] for r in rows][::-1], fontsize=18)
ax3.set(xlim=(0, 0.28), xticks=[0, 0.1, 0.2], xlabel="test rms error")
ax3.set_title("200 held-out\nsimulations", fontsize=19, weight="normal", color=MUTED, loc="left")
ax3.spines[["top", "right"]].set_visible(False)
save(fig, "shred.png")

# ------------------------------------------------------------------ 8. SINDy in miniature
TERMS = ["q", "q_x", "q_xx", "q q_x", "q^2", "q_xxx"]
TEX = {"q": "$q$", "q_x": "$q_x$", "q_xx": "$q_{xx}$", "q q_x": "$q\\,q_x$", "q^2": "$q^2$", "q_xxx": "$q_{xxx}$"}
dx = CIRC / 360 / 1e6                            # 1,000 km (notebook 4.8 cell 51)
ddx = lambda a: (np.roll(a, -1, -1) - np.roll(a, 1, -1)) / (2 * dx)          # noqa: E731
ddx2 = lambda a: (np.roll(a, -1, -1) - 2 * a + np.roll(a, 1, -1)) / dx ** 2  # noqa: E731
t_hour = np.arange(241) * 3600.0
clean = simulate(U_TRUE, K_TRUE, LON0, WIDTH, t_hour)
h = 72                                           # day 3
q = clean[h]
cols = {"q_t": (clean[h + 1] - clean[h - 1]) / (2 / 24), "q": q, "q_x": ddx(q), "q_xx": ddx2(q),
        "q q_x": q * ddx(q), "q^2": q ** 2, "q_xxx": ddx(ddx2(q))}
fig = plt.figure(figsize=(17, 8.0))
win = (LON > 150) & (LON < 300)
for j, name in enumerate(cols):
    a = fig.add_axes([0.01 + 0.075 * j + (0.03 if j else 0), 0.12, 0.065, 0.66])
    v = cols[name][win]
    a.plot(v / np.abs(v).max(), LON[win], color=C_LOSS if name == "q_t" else INK, lw=2.5)
    a.axvline(0, color=LIGHT, lw=1.5)
    a.set_xlim(-1.2, 1.2); a.set_xticks([]); a.set_yticks([])
    for sp in a.spines.values():
        sp.set_visible(False)
    a.set_title("$q_t$" if name == "q_t" else TEX[name], fontsize=22, weight="normal",
                color=C_LOSS if name == "q_t" else INK)
fig.text(0.075, 0.45, "=", fontsize=34, ha="center", va="center")
fig.text(0.33, 0.9, "library of candidate terms (day 3, clean field)", ha="center", fontsize=20, weight="bold")
fig.text(0.33, 0.04, "longitude 150 to 300°E, bottom to top; each column scaled to its largest value",
         ha="center", fontsize=17, color=MUTED)
ax = fig.add_axes([0.62, 0.12, 0.37, 0.7])
versions = ["truth", "clean", "noisy", "noisy, smoothed"]
heads = ["truth", "clean", "noisy", "smoothed\n{0} h, {0}°".format(N["SINDy smoothing (h and deg)"])]
for c, ver in enumerate(versions):
    for r, term in enumerate(TERMS):
        v = SI[ver][term]
        y = len(TERMS) - 1 - r
        if v == 0:
            ax.add_patch(Rectangle((c, y), 0.94, 0.9, fc="#f4f2ee", ec="none"))
            ax.text(c + 0.47, y + 0.45, "0", ha="center", va="center", fontsize=19, color="#b5afa5")
        else:
            col = C_DATA if v < 0 else C_LOSS
            alpha = 0.25 + 0.6 * min(1, abs(v) / 1.7) ** 0.3
            ax.add_patch(Rectangle((c, y), 0.94, 0.9, fc=col, alpha=alpha, ec="none"))
            ax.text(c + 0.47, y + 0.45, f"{v:.3f}".replace("-", "−"), ha="center", va="center", fontsize=19, color=INK,
                    weight="bold")
for c, hd in enumerate(heads):
    ax.text(c + 0.47, 6.15, hd, ha="center", va="bottom", fontsize=19, weight="bold")
for c, ver in enumerate(versions[1:], start=1):
    ax.text(c + 0.47, -0.2, f"{SI[ver]['threshold']:g}", ha="center", va="top", fontsize=18, color=MUTED)
ax.text(0.47, -0.2, "threshold", ha="center", va="top", fontsize=18, color=MUTED)
for r, term in enumerate(TERMS):
    ax.text(-0.12, len(TERMS) - 1 - r + 0.45, TEX[term], ha="right", va="center", fontsize=22)
ax.set_xlim(-0.9, 4.0); ax.set_ylim(-0.8, 7.3); ax.axis("off")
fig.text(0.81, 0.9, "coefficients ξ after thresholding", ha="center", fontsize=20, weight="bold")
fig.text(0.81, 0.02, "x in 1,000 km, t in days: −U = −1.728, K = 0.0864", ha="center", fontsize=17, color=MUTED)
save(fig, "sindy.png")


# ------------------------------------------------------------------ 9a. after Raissi et al. (2019), Fig. 1: Burgers
def burgers_exact(t, x, nu=0.01 / np.pi, n=4001):
    """u(t, x) of u_t + u u_x = nu u_xx, u(0, x) = -sin(pi x), by the Cole-Hopf transform (quadrature)."""
    if t == 0:
        return -np.sin(np.pi * x)
    s = np.sqrt(4 * nu * t)
    eta = np.linspace(-8 * s, 8 * s, n)
    y = x[:, None] - eta[None]
    logw = -np.cos(np.pi * y) / (2 * np.pi * nu) - eta[None] ** 2 / (4 * nu * t)
    w = np.exp(logw - logw.max(axis=1, keepdims=True))
    return -(np.sin(np.pi * y) * w).sum(1) / w.sum(1)


tb = np.linspace(0, 1, 101)
xb = np.linspace(-1, 1, 256)
ub = np.array([burgers_exact(t, xb) for t in tb])
fig = plt.figure(figsize=(17, 9.0))
ax = fig.add_axes([0.07, 0.50, 0.80, 0.40])
im = ax.pcolormesh(tb, xb, ub.T, cmap="RdBu_r", vmin=-1, vmax=1, shading="auto", rasterized=True)
rp = np.random.default_rng(0)                    # 100 initial and boundary points, drawn for example
cand = np.concatenate([np.c_[np.zeros(256), xb], np.c_[tb, -np.ones(101)], np.c_[tb, np.ones(101)]])
pick = cand[rp.choice(len(cand), 100, replace=False)]
col_pts = rp.uniform([0, -1], [1, 1], (400, 2))  # 400 of the collocation points, for example
ax.scatter(col_pts[:, 0], col_pts[:, 1], s=6, color=INK, alpha=0.45, zorder=3)
ax.scatter(pick[:, 0], pick[:, 1], s=110, marker="x", color=INK, lw=2.5, zorder=4, clip_on=False)
for ts in [0.25, 0.5, 0.75]:
    ax.axvline(ts, color="white", lw=2.5)
ax.set(xlabel="t", ylabel="x")
ax.tick_params(labelsize=22)
cb = fig.colorbar(im, ax=ax, pad=0.015, fraction=0.03)
cb.ax.tick_params(labelsize=22)
cb.set_label("u(t, x)")
ax.set_title(r"$u_t + u\,u_x - (0.01/\pi)\,u_{xx} = 0$,   $u(0, x) = -\sin(\pi x)$,   $u(t, \pm 1) = 0$",
             fontsize=22, weight="normal", pad=18)
ax.scatter([], [], s=110, marker="x", color=INK, lw=2.5, label="100 initial and boundary points with data")
ax.scatter([], [], s=40, color=INK, alpha=0.6, label="collocation points: residual only (10,000 in the paper)")
ax.legend(loc="upper center", bbox_to_anchor=(0.5, -0.2), ncol=2, frameon=False, fontsize=19, handletextpad=0.3,
          columnspacing=1.5)
for j, ts in enumerate([0.25, 0.5, 0.75]):
    a = fig.add_axes([0.07 + 0.285 * j, 0.06, 0.23, 0.21])
    a.plot(xb, ub[int(round(ts * 100))], color=INK, lw=3)
    a.set(xlim=(-1, 1), ylim=(-1.15, 1.15), xlabel="x", yticks=[-1, 0, 1])
    a.tick_params(labelsize=22)
    a.set_title(f"t = {ts:.2f}", fontsize=20, weight="normal")
    a.spines[["top", "right"]].set_visible(False)
    if j == 0:
        a.set_ylabel("u")
save(fig, "after_raissi2019_burgers.png")

# ------------------------------------------------------------------ 9b. after Brunton et al. (2016), Fig. 1: SINDy
sig, rho, beta = 10.0, 28.0, 8.0 / 3.0


def lorenz(v):
    x, y, z = v
    return np.array([sig * (y - x), x * (rho - z) - y, x * y - beta * z])


v = np.array([-8.0, 7.0, 27.0])
dt, traj = 0.002, []
for _ in range(10000):                           # 20 time units, 4th-order Runge-Kutta
    k1 = lorenz(v); k2 = lorenz(v + dt / 2 * k1); k3 = lorenz(v + dt / 2 * k2); k4 = lorenz(v + dt * k3)
    v = v + dt / 6 * (k1 + 2 * k2 + 2 * k3 + k4)
    traj.append(v)
traj = np.array(traj)
fig, ax = canvas(17, 7.6, 34, 15.2)
sub = fig.add_axes([0.0, 0.14, 0.24, 0.66])
sub.plot(traj[500:, 0], traj[500:, 2], color=C_DATA, lw=0.8)
sub.axis("off")
ax.text(4.0, 13.8, "data X and Ẋ", ha="center", va="center", fontsize=22, weight="bold")
ax.text(4.0, 1.2, "Lorenz system", ha="center", va="center", fontsize=19, color=MUTED)
arrow(ax, (8.3, 7.4), (9.8, 7.4), lw=2.5)
# library: columns of candidate functions, values of the first samples
lib_names = ["1", "x", "y", "z", "x²", "xy", "xz", "y²", "yz", "z²"]
xs_, ys_, zs_ = traj[::40, 0], traj[::40, 1], traj[::40, 2]
lib = np.stack([np.ones_like(xs_), xs_, ys_, zs_, xs_ ** 2, xs_ * ys_, xs_ * zs_, ys_ ** 2, ys_ * zs_, zs_ ** 2], 1)
lib = lib[:40] / np.abs(lib[:40]).max(0)
sub = fig.add_axes([10.2 / 34, 2.6 / 15.2, 9.0 / 34, 9.6 / 15.2])
sub.imshow(lib, aspect="auto", cmap="RdBu_r", vmin=-1, vmax=1, interpolation="nearest")
sub.set_xticks(range(10), lib_names, fontsize=19)
sub.xaxis.tick_top(); sub.set_yticks([])
ax.text(14.7, 13.8, "library Θ(X)", ha="center", va="center", fontsize=22, weight="bold")
ax.text(14.7, 1.6, "one row per time", ha="center", va="center", fontsize=19, color=MUTED)
ax.text(20.0, 7.4, "×", ha="center", va="center", fontsize=34)
# sparse coefficients of the Lorenz system
XI = np.zeros((10, 3))
XI[1, 0], XI[2, 0] = -sig, sig
XI[1, 1], XI[2, 1], XI[6, 1] = rho, -1, -1
XI[5, 2], XI[3, 2] = 1, -beta
sub = fig.add_axes([21.4 / 34, 2.6 / 15.2, 4.2 / 34, 9.6 / 15.2])
sub.imshow(np.where(XI == 0, np.nan, np.sign(XI)), aspect="auto", cmap="RdBu_r", vmin=-1.6, vmax=1.6,
           interpolation="nearest")
sub.set_facecolor("#f4f2ee")
sub.set_xticks(range(3), ["ẋ", "ẏ", "ż"], fontsize=20)
sub.xaxis.tick_top(); sub.set_yticks(range(10), lib_names, fontsize=19)
for (r, c), val in np.ndenumerate(XI):
    if val:
        txt = "−8/3" if abs(val + beta) < 1e-9 else f"{val:g}".replace("-", "−")
        sub.text(c, r, txt, ha="center", va="center", fontsize=19, weight="bold")
ax.text(23.5, 13.8, "sparse Ξ", ha="center", va="center", fontsize=22, weight="bold")
arrow(ax, (26.2, 7.4), (27.4, 7.4), lw=2.5)
ax.text(30.9, 9.2, "ẋ = −10x + 10y", ha="center", va="center", fontsize=21)
ax.text(30.9, 7.4, "ẏ = 28x − y − xz", ha="center", va="center", fontsize=21)
ax.text(30.9, 5.6, "ż = xy − (8/3) z", ha="center", va="center", fontsize=21)
ax.text(30.9, 13.8, "the equations", ha="center", va="center", fontsize=22, weight="bold")
ax.text(30.9, 3.4, "σ = 10, ρ = 28, β = 8/3", ha="center", va="center", fontsize=19, color=MUTED)
save(fig, "after_brunton2016_sindy.png")

# ------------------------------------------------------------------ 9c. the design of Rasp et al. (2018), Fig. 5B
# Which climates each network of their Fig. 5B was trained on, and where it was tested (SST increase 0 to 4 K in
# steps of 1 K, the x axis of Fig. 5B). Series names and marker colors as in the paper's legend; a schematic, no values.
fig, ax = plt.subplots(figsize=(7.6, 6.9))
rows_r = [("NNCAM", [0], "#dc3232", "o"), ("NNCAM+4K", [4], "#d23c8c", "X"), ("NNCAM-ref+4K", [0, 4], "#c85a14", "D")]
for i, (name, trained, col, mk) in enumerate(rows_r):
    y = len(rows_r) - i
    for t in trained:
        ax.add_patch(Rectangle((t - 0.42, y - 0.36), 0.84, 0.72, fc=col, alpha=0.22, ec=col, lw=2.5))
    ax.scatter(range(5), [y] * 5, s=170, marker=mk, color=col, zorder=3)
    ax.text(-0.55, y + 0.52, name, ha="left", va="center", fontsize=21, color=col, weight="bold")
ax.text(-0.55, 0.35, "CTRLCAM: conventional scheme, no training", ha="left", va="center", fontsize=20,
        color=MUTED)
ax.add_patch(Rectangle((1.55, 4.15), 0.5, 0.34, fc=INK, alpha=0.22, ec=INK, lw=2))
ax.text(2.15, 4.32, "training climate", ha="left", va="center", fontsize=20)
ax.set(xlim=(-0.6, 4.6), ylim=(0.0, 4.6), xlabel="SST increase (K)")
ax.set_xticks(range(5)); ax.set_yticks([])
ax.tick_params(labelsize=20)
ax.set_title("trained on, tested at", fontsize=22, loc="left")
ax.spines[["top", "right", "left"]].set_visible(False)
save(fig, "rasp2018_design.png")

# ------------------------------------------------------------------ 0. map: the 50S circle, the stations, the start
import geopandas as gpd  # noqa: E402
from matplotlib import patheffects  # noqa: E402
import pooch  # noqa: E402
from pyproj import Transformer  # noqa: E402
from shapely.geometry import box as sbox  # noqa: E402

CACHE = Path(pooch.os_cache("mlgeo-figscripts"))
land = gpd.read_file(pooch.retrieve("https://naciscdn.org/naturalearth/110m/physical/ne_110m_land.zip",
                                    known_hash=None, fname="ne_110m_land.zip", path=CACHE, progressbar=False))
land = land.clip(sbox(-180, -90, 180, -15)).to_crs(3031)
to_xy = Transformer.from_crs(4326, 3031, always_xy=True).transform


def pxy(lon, lat):
    x, y = to_xy(np.asarray(lon, float), np.full(np.shape(lon), lat, float))
    return np.asarray(x) / 1e6, np.asarray(y) / 1e6     # 1,000 km


HALO = [patheffects.withStroke(linewidth=6, foreground="white")]      # labels stay legible over the coastlines
fig, ax = plt.subplots(figsize=(9, 9))
land.geometry.scale(1e-6, 1e-6, origin=(0, 0)).plot(ax=ax, color="#ece6da", edgecolor=MUTED, lw=0.8)
for lat, ls in [(-30, ":"), (-70, ":")]:
    ax.plot(*pxy(np.arange(361), lat), color=LIGHT if lat == -70 else "#d8d2c6", lw=1.2, ls=ls)
ax.plot(*pxy(np.arange(361), -LAT), color=INK, lw=2.5)
lx, ly = pxy([75], -LAT - 11)
ax.text(lx[0], ly[0], "50°S", fontsize=24, color=INK, ha="center", va="center", weight="bold")
for s_ in STATIONS:
    col = ST_VA if s_ == STATIONS[VAL] else ST_TR
    ax.scatter(*pxy([s_], -LAT), s=260, marker="^", color=col, edgecolor="white", lw=1.5, zorder=5)
    lx, ly = pxy([s_], -LAT + 10)
    ax.text(lx[0], ly[0], f"{s_}°E", fontsize=23, color=col, ha="center", va="center", weight="bold",
            path_effects=HALO)
sx, sy = pxy([LON0], -LAT)
ax.scatter(sx, sy, s=420, color=INK, zorder=6)
lx, ly = pxy([LON0 - 12], -LAT + 11)
ax.text(lx[0], ly[0], "start\n150°E", fontsize=23, color=INK, ha="center", va="center", weight="bold",
        path_effects=HALO)
ax_ = np.arange(LON0 + 8, LON0 + 62)                 # the jet carries the plume east (drawn inside the circle)
jx, jy = pxy(ax_, -LAT - 8)
ax.plot(jx[:-3], jy[:-3], color=C_LOSS, lw=4)
ax.annotate("", xy=(jx[-1], jy[-1]), xytext=(jx[-4], jy[-4]),
            arrowprops=dict(arrowstyle="-|>", color=C_LOSS, lw=4, mutation_scale=30))
mx, my = pxy([LON0 + 36], -LAT - 17)
ax.text(mx[0], my[0], "jet: east", fontsize=24, color=C_LOSS, ha="center", va="center", weight="bold")
r = 7.0
ax.set(xlim=(-r, r), ylim=(-r, r), aspect="equal")
ax.axis("off")
save(fig, "plume_map.png")

# ------------------------------------------------------------------ crops of two CC BY paper figures (SOURCES.md)
from PIL import Image, ImageDraw  # noqa: E402

PAP = FIGS / "papers"
b = Image.open(PAP / "beucler2024_fig1_climate_invariant_input_transforms.png").convert("RGB")
W, H = b.size                                        # 2400 x 2059; the q panel (raw) and the RH panel (transformed)
# inside the frames of the two panels; the bottom edge stops under the tick labels, above the frame line and the start
# of the arrow that leaves the q panel (rows 932-937 and 1904-1907 of the 2400 x 2059 file)
qbox = (int(0.2045 * W), int(0.2565 * H), int(0.3805 * W), 932)
rbox = (int(0.2045 * W), int(0.7265 * H), int(0.3805 * W), 1904)
q_, r_ = b.crop(qbox), b.crop(rbox)
gap = 40
out = Image.new("RGB", (q_.width + r_.width + gap, max(q_.height, r_.height)), "white")
out.paste(q_, (0, 0)); out.paste(r_, (q_.width + gap, 0))
out.save(PAP / "beucler2024_fig1_q_rh_panels.png")
print("wrote papers/beucler2024_fig1_q_rh_panels.png", out.size)
g = Image.open(PAP / "gao2026_fig1_sindy_shred_sst_architecture.png").convert("RGB")
W, H = g.size                                        # 2400 x 1560; panel A is the top 70 %
ga = g.crop((0, 0, W, int(0.70 * H)))
ImageDraw.Draw(ga).rectangle([int(0.735 * W), int(0.605 * H), W - 1, int(0.70 * H) - 1], fill="white")  # panel C
ga.save(PAP / "gao2026_fig1a_sindy_shred.png")
print("wrote papers/gao2026_fig1a_sindy_shred.png", ga.size)
w = Image.open(PAP / "williams2024_fig3a_shred_sst_three_sensors.png").convert("RGB")
wa = w.crop((0, 97, w.width, 1210))                 # rows "Ground Truth" and "SHRED (3 Sens.)"; QR/POD row and colorbar cut
wa.save(PAP / "williams2024_fig3a_truth_shred_rows.png")
print("wrote papers/williams2024_fig3a_truth_shred_rows.png", wa.size)
y = Image.open(PAP / "yuval2020_fig2_precipitation_vs_latitude.png").convert("RGB")
ya = y.crop((0, 0, 700, y.height))                  # panel a, mean precipitation; panel letter painted white
ImageDraw.Draw(ya).rectangle([0, 0, 50, 50], fill="white")
ya.save(PAP / "yuval2020_fig2a_mean_precipitation.png")
print("wrote papers/yuval2020_fig2a_mean_precipitation.png", ya.size)
h = Image.open(PAP / "harder2023_fig8_soft_vs_hard_constraint_tcw.png").convert("RGB")
panels = [(8, 8, 212, 231), (705, 245, 911, 468),        # LR input, HR truth
          (459, 8, 690, 231), (459, 245, 690, 468)]      # CNN soft-constrained, SmCL CNN (softmax constraint layer)
pw, ph, gap = 231, 223, 24
grid = Image.new("RGB", (2 * pw + gap, 2 * ph + gap), "white")
for k, bx in enumerate(panels):
    c = h.crop(bx)
    grid.paste(c, ((k % 2) * (pw + gap) + (pw - c.width) // 2, (k // 2) * (ph + gap)))
grid.save(PAP / "harder2023_fig8_lr_hr_soft_smcl.png")
print("wrote papers/harder2023_fig8_lr_hr_soft_smcl.png", grid.size)
c = Image.open(PAP / "cuomo2022_fig2_pinn_building_blocks.png").convert("RGB")
ca = c.crop((330, 71, 1418, 506))                   # the dashed "Physics Informed Network" box, closed on all sides:
ca.save(PAP / "cuomo2022_fig2_loss_terms.png")     # output u, derivative nodes, three loss terms; network cut
print("wrote papers/cuomo2022_fig2_loss_terms.png", ca.size)
yv = Image.open(PAP / "yuval2020_fig1_precipitable_water_hires_coarse_rf.png").convert("RGB")
y1 = yv.crop((0, 0, 1162, yv.height))              # panels a to c with their axes; the colorbar (x >= 1174) cut
y1.save(PAP / "yuval2020_fig1abc_no_colorbar.png")
print("wrote papers/yuval2020_fig1abc_no_colorbar.png", y1.size)
y2 = yv.crop((0, 0, 1162, 690))                     # thumbnail: titles to just below 45S; colorbar and the south cut
y2.save(PAP / "yuval2020_fig1abc_tropics.png")
print("wrote papers/yuval2020_fig1abc_tropics.png", y2.size)
