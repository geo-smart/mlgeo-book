"""Lecture 23b, second run through: the graph-network steps of notebook 4.5 on a river network.

The seismic example of lecture 23b (figscripts/lec23b_gnn_numbers.py, a copy of notebook 4.5) predicted
log10 PGA at stations hidden for one earthquake from the stations that recorded it. Here the same steps
(data, graph, baselines, three networks, leaderboard over 3 seeds, deployment test) are taken on a
synthetic river basin: predict log10 discharge at stream gauges hidden on one storm day from the gauges
that reported. The model classes, the training loop, the seeds and the leaderboard format are those of
lec23b_gnn_numbers.py; the changes are listed under "Networks" below.

Run from the repository root (about 2 minutes on a laptop; the 18 training runs go to parallel worker
processes, one thread each, so the results equal those of a serial run):
    pixi run python book/slides/2026/figscripts/lec23b_river.py
Writes book/slides/2026/figs/lec23b_river/numbers.json and the slide figures in the same folder:
    basin_map.png     the basin, one storm day: rainfall, gauges reporting or hidden, discharge
    two_graphs.png    the seismic 6-nearest-neighbor graph of 4.5 next to the river graph
    leaderboard.png   test error of baselines, floors and networks (3 seeds)
    hops_layers.png   error against the number of reaches to the nearest reporting gauge; 2, 4, 8 layers
    new_basin.png     deployment test: networks trained on basin A predict basin B
The figures carry no caption (every text in them is at least 20 pt, for a 1600 x 900 slide); the
source line goes under each image on the slide (a .credit block).

Physical assumptions of the generator (everything below is synthetic; no real basin is modeled)
----------------------------------------------------------------------------------------------
Basin (make_basin)
- The river network is a tree that drains to one outlet. Its nodes are gauge sites on reaches. Each node
  drains to exactly one downstream node (its parent; the outlet drains out of the basin) and receives
  0, 1 or 2 upstream nodes: 0 at a headwater gauge, 1 along a reach, 2 below a confluence. The tree is
  grown from the outlet: each new gauge is attached upstream of an existing headwater gauge (probability
  1 - P_BRANCH) or as the second upstream branch of a gauge that has one (P_BRANCH = 0.35, a confluence).
- Each node has a local subcatchment (the land that drains to it and not to an upstream gauge):
  area lognormal, median 30 km2, sigma 0.6 in natural log. Drainage area = local area + the local areas
  of every node upstream (km2), the quantity the area-ratio method uses.
- Reach length (from a node to its downstream node) = 0.8 * sqrt(local area) km, times a lognormal factor
  (sigma 0.2): longer reaches drain larger subcatchments. Used as an edge feature and for the drawing.
- Plot coordinates (km) come from a fan layout: the outlet at (0, 0); a node sits at its flow distance
  from the outlet, in the middle of an angular sector shared among the branches by their number of
  headwater gauges (45 to 135 degrees). The layout is a drawing, not a mapped basin: it sets where the
  storm rain falls and nothing else.
- Soil term: each node has a hidden runoff term s_i (log10, normal, sd 0.15), like the station term of
  the seismic example: some subcatchments shed more of their rain (clay, thin soils, pavement) than
  others (sand, deep soils, forest).
Storm days (make_days)
- One sample = one storm day. The record is a sequence of storm days, not a climate record: every day
  has a storm on top of a basin-wide background rain, so there is no dry day, no baseflow, no storage
  and no recession (numbers.json, data.climate, gives the rain and runoff totals, far wetter than any
  real basin). Only the basin wetness w_d (log10, antecedent soil moisture shared by the whole basin,
  the analogue of the event term) carries memory from day to day: it follows its own AR(1) process
  (coefficient 0.9, stationary sd 0.15) and does not respond to the rain. Neighboring days are alike,
  so the split is by blocks of days in time order (days 1-700 train, 701-850 validation, 851-1000
  test), no day in two sets.
- Rainfall (mm/day) at each subcatchment = background + storm. Background: lognormal, median 3 mm/day,
  the same over the basin on that day. Storm: a Gaussian footprint with a random center (anywhere within
  15 km of the basin's extent), radius 15 to 40 km (uniform) and a peak lognormal with median 40 mm/day
  (sigma 0.5 in natural log). Each subcatchment's rainfall is multiplied by a lognormal factor (sd 0.08
  in log10) for the small-scale variability of rain. The rainfall input of the networks is this true
  rainfall: as if a perfect radar product were available, which is optimistic.
- Runoff coefficient C = 0.25 * 10^(s_i + w_d), capped at 0.95 (rain cannot make more runoff than falls).
  Local runoff (m3/s) = C x rainfall (mm/day) x local area (km2) x 1000 / 86400.
- Routing: discharge at a node = its local runoff + LOSS x (sum of the discharges of its upstream
  neighbors), LOSS = 0.99 per reach (1% lost per reach to channel seepage and evaporation). Water is
  conserved except for that loss. Daily mean flow, no storage and no travel time: the storm water is
  assumed to reach the outlet within the day (a basin of about 2,000 km2 or less; a larger one would
  need lagged routing).
- Gauge error: the reported discharge = true discharge x 10^e, e normal with sd 0.04 in log10 (about
  10%, the order of a rating-curve error). Everything is done in log10 discharge (Q in m3/s).
Task (as in 4.5)
- On each day, hide 20 to 30% of the gauges at random. Inputs per node: reported log10 Q (0 where
  hidden), a mask flag (1 where hidden), log10 rainfall, log10 drainage area, each standardized with
  the training days of basin A. Predict log10 Q at the hidden gauges. Training draws new hidden gauges
  at every epoch; validation and test use 4 fixed sets per day (default_rng(7)).
- Score: mean absolute error (MAE) in log10 Q over the hidden gauges of the test days, the metric of
  the seismic leaderboard (so the two leaderboards read alike), with the factor 10^MAE (the typical
  multiplicative error); the root mean square error (RMSE) and 10^RMSE are reported too.
Baselines and floors (no learning)
- Drainage-area ratio: Q_hidden = Q_gauge x (A_hidden / A_gauge), with the reporting gauge fewest
  reaches away along the river, upstream, downstream or across a confluence; ties broken by the
  drainage area closest to the hidden gauge's. It is applied to every hidden gauge, with no limit on
  the area ratio and also across a confluence, where a hydrologist would not use it; the generator
  makes runoff exactly proportional to area, the method's own assumption.
- Area x rainfall ratio: the drainage-area ratio times P_hidden / P_gauge, where P is the mean rainfall
  over the drainage area of a gauge (its own subcatchment and every one upstream, weighted by local
  area). It uses the same true rainfall the networks receive, so networks and baseline see the same
  information; the drainage-area ratio uses no rainfall.
- Mean of reporting gauges: their mean log10 Q, the same at every hidden gauge.
- Floor 2 (noise only): the gauge error alone. Floor 1 (soil terms + noise): the error left if the
  rainfall, the wetness of the day and the routing were known exactly but every soil term was the basin
  average (s_i = 0). Methods that use the reporting gauges can go below floor 1, as the networks did in
  the seismic example: a gauge downstream already carries the soil terms of its upstream subcatchments.
Networks (copied from lec23b_gnn_numbers.py; hidden size 32, 128 for the fully connected network)
- Fully connected: all nodes flattened (4 numbers per node), 128 -> 128 -> one output per node.
- Graph convolution: the normalized adjacency of the UNDIRECTED river tree, self loops included.
- Message passing: the DIRECTED graph, every reach carried as two edges (downstream and upstream), edge
  features [1 if the message flows downstream else 0, log10(drainage area of sender / of receiver),
  reach length / 10 km]. One change from the seismic layer: the messages arriving at a node are SUMMED,
  not averaged, a choice motivated by flow accumulation (discharge adds at a confluence). It is only
  shaped like flow accumulation: the sum mixes messages from upstream and downstream neighbors (the
  direction is an edge feature, every weight is 1), each message is a learned function, and 2 layers
  reach 2 reaches, not the 10 to the outlet. The seismic averaging layer is also trained (2 layers,
  3 seeds) as a test of that choice. The layer's arithmetic
  is the seismic one, rearranged for speed: the message map is applied at the nodes before gathering
  (W [h_j, e] + b = W_h h_j + W_e e + b) and the sum uses index_add_; it equals the seismic formulation
  to 4e-8 on the same weights.
- Training loop: the seismic one unchanged (Adam, lr 1e-3, batch 32, at most 200 epochs, early stopping
  after 20 epochs without a better validation loss, best-epoch weights restored), seeds 0, 1, 2, one
  CPU thread per run. Message passing with 2, 4 and 8 layers. best_epoch is the epoch whose weights
  are restored. The 200-epoch limit is kept to match the seismic deck; numbers.json, epoch_limit,
  counts the runs that reached it (their scores are upper bounds: they were still improving).
  Training seconds are wall-clock seconds per run inside a worker process while 3 other runs share the
  machine (4 workers). They are rough: two runs of the script differ by a few seconds. The summed
  seconds of all runs are in numbers.json, training_cpu_time_s_sum.
Deployment test
- Basin B: a new random tree (BASIN_B_SEED, BASIN_B_NODES gauges), new soil terms, its own 150 storm
  days and 4 sets of hidden gauges per day (default_rng(8)). The graph networks trained on basin A run
  on it unchanged, with basin A's standardization; the fully connected network cannot (its first layer
  expects 4 x 50 inputs; the error it raises is recorded).
"""
import json
import os
import time
from collections import deque
from concurrent.futures import ProcessPoolExecutor
from multiprocessing import get_context
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F

torch.set_num_threads(1)  # tiny models: one thread is fastest, and sums are always added in the same order
SEEDS = [0, 1, 2]
LAYERS = [2, 4, 8]
HERE = Path(__file__).resolve().parent
FIGS = HERE.parent / "figs" / "lec23b_river"

# physical constants of the generator (see the docstring)
P_BRANCH = 0.35
AREA_MEDIAN_KM2, AREA_SIGMA_LN = 30.0, 0.6
SOIL_SD, WET_SD, WET_AR = 0.15, 0.15, 0.9
C0, C_MAX = 0.25, 0.95
LOSS = 0.99
GAUGE_SD = 0.04
MM_DAY_KM2_TO_M3S = 1000.0 / 86400.0
N_DAYS, SPLIT = 1000, (700, 150, 150)
BASIN_A_SEED, BASIN_A_NODES = 3, 50
BASIN_B_SEED, BASIN_B_NODES = 11, 70
HOP_BINS = [(1, 1, "1"), (2, 2, "2"), (3, 99, "3 or more")]


# ============================================================ 1. the basin and its storm days
def make_basin(n, seed):
    rng = np.random.default_rng(seed)
    parent, nchild = [-1], [0]
    while len(parent) < n:
        ones = [i for i in range(len(parent)) if nchild[i] == 1]
        tips = [i for i in range(len(parent)) if nchild[i] == 0]
        p = int(rng.choice(ones)) if (ones and rng.random() < P_BRANCH) else int(rng.choice(tips))
        parent.append(p)
        nchild.append(0)
        nchild[p] += 1
    parent = np.array(parent)
    children = [np.flatnonzero(parent == i) for i in range(n)]
    a_loc = AREA_MEDIAN_KM2 * np.exp(AREA_SIGMA_LN * rng.standard_normal(n))
    reach = 0.8 * np.sqrt(a_loc) * np.exp(0.2 * rng.standard_normal(n))
    a_acc = a_loc.copy()
    leaves = np.array([1.0 if len(children[i]) == 0 else 0.0 for i in range(n)])
    for i in range(n - 1, 0, -1):          # children always have larger indices than their parent
        a_acc[parent[i]] += a_acc[i]
        leaves[parent[i]] += leaves[i]
    # fan layout: radius = flow distance from the outlet, angle = middle of the branch's sector
    lo, hi = np.zeros(n), np.zeros(n)
    lo[0], hi[0] = np.deg2rad(45), np.deg2rad(135)
    r = np.zeros(n)
    for i in range(n):
        a = lo[i]
        for c in children[i]:
            w = (hi[i] - lo[i]) * leaves[c] / leaves[i]
            lo[c], hi[c] = a, a + w
            a += w
            r[c] = r[i] + reach[c]
    th = (lo + hi) / 2
    xy = np.stack([r * np.cos(th), r * np.sin(th)], 1)
    soil = SOIL_SD * rng.standard_normal(n)
    # reaches along the river between every pair of gauges (breadth-first search on the undirected tree)
    nbrs = [list(children[i]) + ([parent[i]] if parent[i] >= 0 else []) for i in range(n)]
    hops = np.zeros((n, n), dtype=int)
    for s in range(n):
        d = np.full(n, -1)
        d[s] = 0
        q = deque([s])
        while q:
            u = q.popleft()
            for v in nbrs[u]:
                if d[v] < 0:
                    d[v] = d[u] + 1
                    q.append(v)
        hops[s] = d
    up = np.zeros((n, n), dtype=bool)       # up[j, i]: gauge i is upstream of gauge j
    for i in range(n):
        j = parent[i]
        while j >= 0:
            up[j, i] = True
            j = parent[j]
    return dict(n=n, parent=parent, children=children, a_loc=a_loc, a_acc=a_acc, reach_km=reach, xy=xy,
                soil=soil, hops=hops, upstream_of=up, n_confluences=int(sum(len(c) == 2 for c in children)),
                n_headwaters=int(sum(len(c) == 0 for c in children)))


def make_days(b, n_days, seed):
    rng = np.random.default_rng(seed)
    n = b["n"]
    w = np.zeros(n_days)
    w[0] = WET_SD * rng.standard_normal()
    for d in range(1, n_days):
        w[d] = WET_AR * w[d - 1] + np.sqrt(1 - WET_AR ** 2) * WET_SD * rng.standard_normal()
    bg = 3.0 * np.exp(0.5 * rng.standard_normal(n_days))
    x0, x1 = b["xy"][:, 0].min() - 15, b["xy"][:, 0].max() + 15
    y0, y1 = b["xy"][:, 1].min() - 15, b["xy"][:, 1].max() + 15
    storm = dict(x=rng.uniform(x0, x1, n_days), y=rng.uniform(y0, y1, n_days), R=rng.uniform(15, 40, n_days),
                 peak=40.0 * np.exp(0.5 * rng.standard_normal(n_days)), bg=bg)
    d2 = (b["xy"][None, :, 0] - storm["x"][:, None]) ** 2 + (b["xy"][None, :, 1] - storm["y"][:, None]) ** 2
    rain = (bg[:, None] + storm["peak"][:, None] * np.exp(-d2 / (2 * storm["R"][:, None] ** 2)))
    rain = rain * 10 ** (0.08 * rng.standard_normal((n_days, n)))

    def route(soil):
        C = np.minimum(C0 * 10 ** (soil[None, :] + w[:, None]), C_MAX)
        Q = C * rain * b["a_loc"][None, :] * MM_DAY_KM2_TO_M3S
        for i in range(n - 1, 0, -1):
            Q[:, b["parent"][i]] += LOSS * Q[:, i]
        return Q

    Q_true = route(b["soil"])
    Q_ref = route(np.zeros(n))                       # soil terms unknown: the basin average everywhere
    err = GAUGE_SD * rng.standard_normal((n_days, n))
    capped = float((C0 * 10 ** (b["soil"][None, :] + w[:, None]) > C_MAX).mean())
    return dict(logQ=np.log10(Q_true) + err, logQ_true=np.log10(Q_true), logQ_ref=np.log10(Q_ref), rain=rain,
                wet=w, storm=storm, capped_fraction=capped)


# ============================================================ 2. task, masks, inputs (as notebook 4.5 section 2)
def draw_masks(rng, n_samples, n_stations, lo=0.2, hi=0.3):
    n_masked = rng.integers(int(np.ceil(lo * n_stations)), int(np.floor(hi * n_stations)) + 1, n_samples)
    rank = rng.random((n_samples, n_stations)).argsort(1).argsort(1)
    return rank < n_masked[:, None]


A = make_basin(BASIN_A_NODES, BASIN_A_SEED)
DA = make_days(A, N_DAYS, BASIN_A_SEED + 500)
N = A["n"]
tr = np.arange(SPLIT[0])
vd = np.arange(SPLIT[0], SPLIT[0] + SPLIT[1])
td = np.arange(SPLIT[0] + SPLIT[1], N_DAYS)
MU_Q, SD_Q = float(DA["logQ"][tr].mean()), float(DA["logQ"][tr].std())
MU_P, SD_P = float(np.log10(DA["rain"][tr]).mean()), float(np.log10(DA["rain"][tr]).std())
MU_A, SD_A = float(np.log10(A["a_acc"]).mean()), float(np.log10(A["a_acc"]).std())


def node_inputs(logQ, mask, rain, a_acc):
    zq = (logQ - MU_Q) / SD_Q
    zp = (np.log10(rain) - MU_P) / SD_P
    za = np.broadcast_to((np.log10(a_acc) - MU_A) / SD_A, zq.shape)
    return torch.tensor(np.stack([np.where(mask, 0.0, zq), mask.astype(float), zp, za], -1), dtype=torch.float32)


rng_eval = np.random.default_rng(7)
va, te = np.repeat(vd, 4), np.repeat(td, 4)
m_va, m_te = draw_masks(rng_eval, len(va), N), draw_masks(rng_eval, len(te), N)
X_va = node_inputs(DA["logQ"][va], m_va, DA["rain"][va], A["a_acc"])
X_te = node_inputs(DA["logQ"][te], m_te, DA["rain"][te], A["a_acc"])
y_te = DA["logQ"][te]

# basin B, never seen in training (section 9)
B = make_basin(BASIN_B_NODES, BASIN_B_SEED)
DB = make_days(B, SPLIT[2], BASIN_B_SEED + 500)
m_B = draw_masks(np.random.default_rng(8), 4 * SPLIT[2], B["n"])
dB = np.repeat(np.arange(SPLIT[2]), 4)
y_B = DB["logQ"][dB]
X_B = node_inputs(y_B, m_B, DB["rain"][dB], B["a_acc"])


# ============================================================ 3. graphs (as notebook 4.5 section 6)
def build_river_graph(b, aggregate="sum"):
    n = b["n"]
    child = np.arange(1, n)
    par = b["parent"][1:]
    Aund = np.zeros((n, n))
    Aund[child, par] = Aund[par, child] = 1
    A_tilde = Aund + np.eye(n)
    deg = A_tilde.sum(1)
    A_hat = A_tilde / np.sqrt(deg[:, None] * deg[None, :])
    # directed edges both ways: downstream (child -> parent) and upstream (parent -> child)
    src = np.concatenate([child, par])
    dst = np.concatenate([par, child])
    downstream = np.concatenate([np.ones(n - 1), np.zeros(n - 1)])
    length = np.concatenate([b["reach_km"][child], b["reach_km"][child]])
    edge = np.stack([downstream, np.log10(b["a_acc"][src] / b["a_acc"][dst]), length / 10.0], 1)
    # weight of each arriving message: 1 (sum, flow accumulation) or 1/number of neighbors (the seismic mean)
    w = np.ones(len(src)) if aggregate == "sum" else 1.0 / Aund.sum(1)[dst]
    f = lambda a: torch.tensor(a, dtype=torch.float32)  # noqa: E731
    return dict(A=Aund, A_hat=f(A_hat), src=torch.from_numpy(src), dst=torch.from_numpy(dst), edge=f(edge),
                w=f(w)[None, :, None], n_edges=len(src), degree=Aund.sum(1), aggregate=aggregate)


# ============================================================ 4. the three networks (copied, 4 node inputs)
class FullyConnected(torch.nn.Module):
    def __init__(self, n_stations=N, hidden=128, d_node=4):
        super().__init__()
        self.n_stations = n_stations
        self.net = torch.nn.Sequential(
            torch.nn.Linear(d_node * n_stations, hidden), torch.nn.ReLU(),
            torch.nn.Linear(hidden, hidden), torch.nn.ReLU(),
            torch.nn.Linear(hidden, n_stations))

    def forward(self, x, g=None):
        if x.shape[1] != self.n_stations:
            raise ValueError(f"built for {self.n_stations} gauges, got {x.shape[1]}")
        return self.net(x.flatten(1))


class GraphConv(torch.nn.Module):
    def __init__(self, n_layers=2, hidden=32, d_node=4):
        super().__init__()
        dims = [d_node] + [hidden] * n_layers
        self.layers = torch.nn.ModuleList(torch.nn.Linear(a, b) for a, b in zip(dims[:-1], dims[1:]))
        self.head = torch.nn.Linear(hidden, 1)

    def forward(self, x, g):
        h = x
        for layer in self.layers:
            h = torch.relu(g["A_hat"] @ layer(h))
        return self.head(h).squeeze(-1)


class MessagePassingLayer(torch.nn.Module):
    def __init__(self, d_in, hidden, d_edge=3):
        super().__init__()
        self.message = torch.nn.Linear(d_in + d_edge, hidden)
        self.update = torch.nn.Linear(d_in + hidden, hidden)

    def forward(self, h, g):
        # = relu(self.message(cat([h[:, src], edge]))), the seismic message, computed at the nodes first
        d = h.shape[-1]
        W, b = self.message.weight, self.message.bias
        m = torch.relu(F.linear(h, W[:, :d])[:, g["src"], :] + F.linear(g["edge"], W[:, d:], b))
        agg = torch.zeros(h.shape[0], h.shape[1], m.shape[-1]).index_add_(1, g["dst"], m * g["w"])
        return torch.relu(self.update(torch.cat([h, agg], -1)))


class MessagePassing(torch.nn.Module):
    def __init__(self, n_layers=2, hidden=32, d_node=4):
        super().__init__()
        dims = [d_node] + [hidden] * n_layers
        self.layers = torch.nn.ModuleList(MessagePassingLayer(a, b) for a, b in zip(dims[:-1], dims[1:]))
        self.head = torch.nn.Linear(hidden, 1)

    def forward(self, x, g):
        h = x
        for layer in self.layers:
            h = layer(h, g)
        return self.head(h).squeeze(-1)


# ============================================================ 5. training loop (copied from lec23b_gnn_numbers.py)
def n_weights(model):
    return sum(p.numel() for p in model.parameters())


def predict(model, X, g):
    model.eval()
    with torch.no_grad():
        return model(X, g).numpy() * SD_Q + MU_Q


def masked_mse(pred, obs, mask):
    return ((pred - obs) ** 2 * mask).sum() / mask.sum()


z_tr = torch.tensor((DA["logQ"][tr] - MU_Q) / SD_Q, dtype=torch.float32)
z_va, mva_t = torch.tensor((DA["logQ"][va] - MU_Q) / SD_Q, dtype=torch.float32), torch.tensor(m_va, dtype=torch.float32)


def train(model, g, seed, max_epochs=200, patience=20, lr=1e-3, batch_size=32):
    rng = np.random.default_rng(seed + 1000)
    opt = torch.optim.Adam(model.parameters(), lr=lr)
    n = len(z_tr)
    best, best_state, bad, history = np.inf, None, 0, {"train": [], "validation": []}
    t0 = time.time()
    for epoch in range(max_epochs):
        mask = draw_masks(rng, n, N)
        X = node_inputs(DA["logQ"][tr], mask, DA["rain"][tr], A["a_acc"])
        M = torch.tensor(mask, dtype=torch.float32)
        order = rng.permutation(n)
        model.train()
        total = 0.0
        for j in range(0, n, batch_size):
            idx = order[j:j + batch_size]
            loss = masked_mse(model(X[idx], g), z_tr[idx], M[idx])
            opt.zero_grad()
            loss.backward()
            opt.step()
            total += loss.item() * len(idx)
        model.eval()
        with torch.no_grad():
            val_loss = masked_mse(model(X_va, g), z_va, mva_t).item()
        history["train"].append(total / n)
        history["validation"].append(val_loss)
        if val_loss < best - 1e-5:
            best, bad, best_epoch = val_loss, 0, epoch + 1     # the epoch whose weights are restored
            best_state = {k: v.clone() for k, v in model.state_dict().items()}
        else:
            bad += 1
            if bad == patience:
                break
    model.load_state_dict(best_state)
    return dict(time_s=time.time() - t0, epochs=epoch + 1, best_epoch=best_epoch)


def job(spec):
    """One training run (a worker process): returns predictions on basin A's test days and on basin B."""
    name, kind, layers, aggregate, seed = spec
    torch.set_num_threads(1)
    gA, gB = build_river_graph(A, aggregate), build_river_graph(B, aggregate)
    make = {"fc": lambda: FullyConnected(), "gcn": lambda: GraphConv(n_layers=layers),
            "mp": lambda: MessagePassing(n_layers=layers)}[kind]
    torch.manual_seed(seed)
    model = make()
    g = None if kind == "fc" else gA
    info = train(model, g, seed)
    res = dict(name=name, seed=seed, weights=n_weights(model), pred=predict(model, X_te, g), **info)
    try:
        res["pred_B"] = predict(model, X_B, None if kind == "fc" else gB)
    except (ValueError, RuntimeError) as err:
        res["pred_B"], res["error_B"] = None, str(err).split("\n")[0]
    return res


# ============================================================ 6. baselines, evaluation helpers
def mae(pred, y, mask):
    return float(np.abs(pred - y)[mask].mean())


def rmse(pred, y, mask):
    return float(np.sqrt(((pred - y) ** 2)[mask].mean()))


def mean_of_reporting(y, mask):
    m = np.where(mask, 0.0, y).sum(1) / (~mask).sum(1)
    return np.repeat(m[:, None], y.shape[1], 1)


def nearest_gauge(b, mask):
    """For each sample and hidden gauge: the reporting gauge fewest reaches away (ties: closest area)."""
    H = b["hops"].astype(float)
    dla = np.abs(np.log10(b["a_acc"][:, None] / b["a_acc"][None, :]))
    near = np.full(mask.shape, -1)
    nhop = np.zeros(mask.shape, dtype=int)
    for s in range(len(mask)):
        cost = np.where(mask[s][None, :], np.inf, H + 0.01 * dla)     # area term < 1 reach: only breaks ties
        j = cost.argmin(1)
        near[s] = np.where(mask[s], j, -1)
        nhop[s] = np.where(mask[s], b["hops"][np.arange(b["n"]), j], 0)
    return near, nhop


def area_ratio(y, mask, b, near):
    pred = y.copy()
    for s in range(len(y)):
        h = np.flatnonzero(mask[s])
        g = near[s, h]
        pred[s, h] = y[s, g] + np.log10(b["a_acc"][h] / b["a_acc"][g])
    return pred


def basin_rain(b, rain):
    """Mean rainfall over each gauge's drainage area (its subcatchment and all upstream), area-weighted."""
    W = (b["upstream_of"] | np.eye(b["n"], dtype=bool)) * b["a_loc"][None, :]
    return rain @ W.T / W.sum(1)[None, :]


def area_rain_ratio(y, mask, b, near, rain):
    pred = area_ratio(y, mask, b, near)
    P = basin_rain(b, rain)
    for s in range(len(y)):
        h = np.flatnonzero(mask[s])
        pred[s, h] += np.log10(P[s, h] / P[s, near[s, h]])
    return pred


def bins_of(hop, mask):
    return {lab: mask & (hop >= a) & (hop <= b_) for a, b_, lab in HOP_BINS}


# ============================================================ 7. main: train in parallel, score, draw
def main():
    T0 = time.time()
    FIGS.mkdir(parents=True, exist_ok=True)
    out = {"source": "book/slides/2026/figscripts/lec23b_river.py (synthetic river basin; model code and training "
                     "loop copied from figscripts/lec23b_gnn_numbers.py)",
           "torch": torch.__version__, "threads_per_run": 1,
           "generator": dict(p_branch=P_BRANCH, local_area_median_km2=AREA_MEDIAN_KM2,
                             local_area_sigma_ln=AREA_SIGMA_LN, soil_term_sd_log10=SOIL_SD, wetness_sd_log10=WET_SD,
                             wetness_ar1=WET_AR, runoff_coefficient_median=C0, runoff_coefficient_cap=C_MAX,
                             loss_per_reach=LOSS, gauge_error_sd_log10=GAUGE_SD, n_days=N_DAYS, split_days=SPLIT,
                             basin_a=dict(seed=BASIN_A_SEED, nodes=BASIN_A_NODES),
                             basin_b=dict(seed=BASIN_B_SEED, nodes=BASIN_B_NODES))}
    out["data"] = dict(
        n_gauges=N, n_headwaters=A["n_headwaters"], n_confluences=A["n_confluences"],
        reaches_longest_path_to_outlet=int(A["hops"][0].max()),
        local_area_km2_min=float(A["a_loc"].min()), local_area_km2_max=float(A["a_loc"].max()),
        local_area_km2_median=float(np.median(A["a_loc"])),
        drainage_area_outlet_km2=float(A["a_acc"][0]), drainage_area_min_km2=float(A["a_acc"].min()),
        reach_km_median=float(np.median(A["reach_km"][1:])),
        soil_term_sd_sample=float(A["soil"].std(ddof=1)), soil_term_min=float(A["soil"].min()),
        soil_term_max=float(A["soil"].max()),
        rain_mm_day_median=float(np.median(DA["rain"])), rain_mm_day_p99=float(np.percentile(DA["rain"], 99)),
        discharge_m3s_min=float(10 ** DA["logQ"].min()), discharge_m3s_max=float(10 ** DA["logQ"].max()),
        discharge_outlet_m3s_median=float(10 ** np.median(DA["logQ"][:, 0])),
        log10Q_min=float(DA["logQ"].min()), log10Q_max=float(DA["logQ"].max()),
        runoff_coefficient_capped_fraction=DA["capped_fraction"], wetness_sd_sample=float(DA["wet"].std(ddof=1)),
        distinct_log10_drainage_areas_3_decimals=int(len(np.unique(np.round(np.log10(A["a_acc"]), 3)))),
        outlet_upstream_neighbors=int(len(A["children"][0])))
    # a sequence of storm days, not a climate: totals over all 1,000 days, from the true discharge
    p_basin = DA["rain"] @ A["a_loc"] / A["a_loc"].sum()                       # basin-mean rain, mm/day
    q_out = 10 ** DA["logQ_true"][:, 0] / A["a_acc"][0] / MM_DAY_KM2_TO_M3S   # outlet runoff, mm/day
    out["data"]["climate"] = dict(
        days_with_a_storm=N_DAYS, basin_mean_rain_mm_day_median=float(np.median(p_basin)),
        basin_mean_rain_mm_day_mean=float(p_basin.mean()), basin_mean_rain_mm_day_min=float(p_basin.min()),
        basin_mean_rain_mm_yr=float(365 * p_basin.mean()), outlet_runoff_mm_day_mean=float(q_out.mean()),
        outlet_runoff_mm_yr=float(365 * q_out.mean()), runoff_ratio=float(q_out.mean() / p_basin.mean()),
        rain_subcatchment_day_max_mm=float(DA["rain"].max()),
        background_rain_mm_day_median=float(np.median(DA["storm"]["bg"])),
        storm_peak_mm_day_median=float(np.median(DA["storm"]["peak"])))
    out["split"] = dict(days=dict(train=len(tr), validation=len(vd), test=len(td)),
                        samples=dict(train_per_epoch=len(tr), validation=len(va), test=len(te)),
                        masks_per_day_validation_test=4, masked_fraction=[0.2, 0.3],
                        masked_per_sample=[int(np.ceil(0.2 * N)), int(np.floor(0.3 * N))],
                        n_masked_test_values=int(m_te.sum()),
                        standardization=dict(mu_log10Q=MU_Q, sd_log10Q=SD_Q, mu_log10P=MU_P, sd_log10P=SD_P,
                                             mu_log10A=MU_A, sd_log10A=SD_A))
    gA = build_river_graph(A)
    out["graph"] = dict(n_nodes=N, n_reaches=N - 1, n_edges_directed=int(gA["n_edges"]),
                        degree_min=int(gA["degree"].min()), degree_max=int(gA["degree"].max()),
                        degree_mean=float(gA["degree"].mean()), hops_diameter=int(A["hops"].max()),
                        edge_features=["downstream flag", "log10 area ratio", "reach length / 10 km"],
                        aggregation="sum")
    print(json.dumps(out["data"], indent=1), flush=True)

    # ---- baselines and floors
    near_te, hop_te = nearest_gauge(A, m_te)
    baselines = {"drainage-area ratio": area_ratio(y_te, m_te, A, near_te),
                 "area × rainfall ratio": area_rain_ratio(y_te, m_te, A, near_te, DA["rain"][te]),
                 "mean of reporting gauges": mean_of_reporting(y_te, m_te)}
    floor_err = {"floor 1: soil terms + noise": (DA["logQ"] - DA["logQ_ref"])[te],
                 "floor 2: noise only": (DA["logQ"] - DA["logQ_true"])[te]}
    out["baselines"] = {k: dict(mae=mae(p, y_te, m_te), rmse=rmse(p, y_te, m_te), factor=10 ** mae(p, y_te, m_te),
                                factor_rmse=10 ** rmse(p, y_te, m_te)) for k, p in baselines.items()}
    out["floors"] = {k: dict(mae=float(np.abs(e)[m_te].mean()), rmse=float(np.sqrt((e ** 2)[m_te].mean())),
                             factor=float(10 ** np.abs(e)[m_te].mean())) for k, e in floor_err.items()}

    # cases: where the gauge used by the area ratio sits, and how different the two drainage areas are
    case = {}
    rel = np.full(m_te.shape, "", dtype=object)
    dla_used = np.zeros(m_te.shape)
    for s in range(len(te)):
        for h in np.flatnonzero(m_te[s]):
            g = near_te[s, h]
            rel[s, h] = "gauge upstream" if A["upstream_of"][h, g] else (
                "gauge downstream" if A["upstream_of"][g, h] else "gauge on another branch")
            dla_used[s, h] = abs(np.log10(A["a_acc"][h] / A["a_acc"][g]))
    for k in ("gauge upstream", "gauge downstream", "gauge on another branch"):
        case[k] = rel == k
    case["areas within a factor of 1.5"] = m_te & (dla_used <= np.log10(1.5))
    case["areas differ by more than a factor of 1.5"] = m_te & (dla_used > np.log10(1.5))
    ratio_used = (A["a_acc"][None, :] / A["a_acc"][near_te.clip(0)])[m_te]     # A_hidden / A_gauge
    out["area_ratio_use"] = dict(
        n=int(m_te.sum()), share_ratio_0p5_to_1p5=float(((ratio_used >= 0.5) & (ratio_used <= 1.5)).mean()),
        share_ratio_1_over_1p5_to_1p5=float(((ratio_used >= 1 / 1.5) & (ratio_used <= 1.5)).mean()),
        ratio_min=float(ratio_used.min()), ratio_max=float(ratio_used.max()))
    hop_masks = bins_of(hop_te, m_te)
    out["hidden_test_by_hops"] = {k: int(v.sum()) for k, v in hop_masks.items()}

    # ---- the 18 training runs, in parallel worker processes
    specs = [(f"message passing, {L} layers", "mp", L, "sum", s) for L in LAYERS[::-1] for s in SEEDS]
    specs += [("message passing, 2 layers, mean (seismic layer)", "mp", 2, "mean", s) for s in SEEDS]
    specs += [("graph convolution", "gcn", 2, "sum", s) for s in SEEDS]
    specs += [("fully connected", "fc", 2, "sum", s) for s in SEEDS]
    n_workers = max(1, min(4, (os.cpu_count() or 2) - 2))
    out["parallel_workers"] = n_workers
    t_train = time.time()
    with ProcessPoolExecutor(max_workers=n_workers, mp_context=get_context("spawn")) as ex:
        runs = list(ex.map(job, specs))
    out["training_wall_time_s"] = time.time() - t_train
    results = {}
    for r in runs:
        r["mae"], r["rmse"] = mae(r["pred"], y_te, m_te), rmse(r["pred"], y_te, m_te)
        results.setdefault(r["name"], []).append(r)
        print(f"{r['name']}, seed {r['seed']}: test MAE {r['mae']:.3f} after {r['epochs']} epochs "
              f"({r['time_s']:.0f} s)", flush=True)
    for v in results.values():
        v.sort(key=lambda r: r["seed"])
    out["training_cpu_time_s_sum"] = float(sum(r["time_s"] for r in runs))

    # ---- leaderboard (format of lec23b_gnn_numbers.py)
    rows = []
    for name, p in baselines.items():
        rows.append((name, mae(p, y_te, m_te)))
    out["leaderboard"] = {}
    for name, rs in results.items():
        maes, rmses = [r["mae"] for r in rs], [r["rmse"] for r in rs]
        out["leaderboard"][name] = dict(
            mae_mean=float(np.mean(maes)), mae_std=float(np.std(maes, ddof=1)), factor=float(10 ** np.mean(maes)),
            rmse_mean=float(np.mean(rmses)), rmse_std=float(np.std(rmses, ddof=1)),
            factor_rmse=float(10 ** np.mean(rmses)), weights=int(rs[0]["weights"]),
            train_time_s_mean=float(np.mean([r["time_s"] for r in rs])),
            per_seed=[dict(seed=r["seed"], mae=r["mae"], rmse=r["rmse"], epochs=r["epochs"],
                           best_epoch=r["best_epoch"], train_time_s=r["time_s"]) for r in rs])
        rows.append((name, float(np.mean(maes))))
    rows += [(k, v["mae"]) for k, v in out["floors"].items()]
    print("\nleaderboard (test MAE, log10 Q)")
    for name, v in sorted(rows, key=lambda t: t[1]):
        lb = out["leaderboard"].get(name)
        extra = (f" ± {lb['mae_std']:.3f}  rmse {lb['rmse_mean']:.3f}  {lb['weights']:>6,} weights  "
                 f"{lb['train_time_s_mean']:.1f} s") if lb else ""
        print(f"  {name:<50s} {v:.3f}{extra}  (x{10 ** v:.2f})")

    mp_names = [f"message passing, {L} layers" for L in LAYERS]
    best_mp = min(mp_names, key=lambda k: out["leaderboard"][k]["mae_mean"])
    out["best_message_passing"] = best_mp
    out["layers"] = {L: {k: out["leaderboard"][f"message passing, {L} layers"][k]
                         for k in ("mae_mean", "mae_std", "train_time_s_mean", "weights")} for L in LAYERS}

    # ---- error by reaches to the nearest reporting gauge, and by area-ratio case
    def per_mask(pred_list, masks):
        res = {}
        for k, m in masks.items():
            v = [mae(p, y_te, m) for p in pred_list]
            res[k] = dict(mean=float(np.mean(v)), std=float(np.std(v, ddof=1)) if len(v) > 1 else None)
        return res

    preds_of = {k: [p] for k, p in baselines.items()}
    preds_of.update({k: [r["pred"] for r in rs] for k, rs in results.items()})
    out["error_by_hops"] = dict(counts=out["hidden_test_by_hops"],
                                mae={k: per_mask(v, hop_masks) for k, v in preds_of.items()})
    out["error_by_hops"]["mae"]["floor 1: soil terms + noise"] = {
        k: dict(mean=float(np.abs(floor_err["floor 1: soil terms + noise"])[m].mean()), std=None)
        for k, m in hop_masks.items()}
    out["error_by_case"] = dict(counts={k: int(v.sum()) for k, v in case.items()},
                                mae={k: per_mask(preds_of[k], case) for k in
                                     ["drainage-area ratio", "area × rainfall ratio", "fully connected",
                                      "graph convolution"] + mp_names})
    out["epoch_limit"] = dict(max_epochs=200, runs_at_limit={k: int(sum(r["epochs"] == 200 for r in rs))
                                                             for k, rs in results.items()},
                              best_epoch_range={k: [int(min(r["best_epoch"] for r in rs)),
                                                    int(max(r["best_epoch"] for r in rs))]
                                                for k, rs in results.items()})
    print(json.dumps(out["error_by_hops"]["counts"]), flush=True)

    # ---- deployment: basin B
    near_B, hop_B = nearest_gauge(B, m_B)
    arB = area_ratio(y_B, m_B, B, near_B)
    arpB = area_rain_ratio(y_B, m_B, B, near_B, DB["rain"][dB])
    dep = {"drainage-area ratio": dict(mae=mae(arB, y_B, m_B), rmse=rmse(arB, y_B, m_B)),
           "area × rainfall ratio": dict(mae=mae(arpB, y_B, m_B), rmse=rmse(arpB, y_B, m_B)),
           "mean of reporting gauges": dict(mae=mae(mean_of_reporting(y_B, m_B), y_B, m_B),
                                            rmse=rmse(mean_of_reporting(y_B, m_B), y_B, m_B)),
           "floor 1: soil terms + noise": dict(mae=float(np.abs(DB["logQ"] - DB["logQ_ref"])[dB][m_B].mean())),
           "floor 2: noise only": dict(mae=float(np.abs(DB["logQ"] - DB["logQ_true"])[dB][m_B].mean()))}
    hopB_masks = bins_of(hop_B, m_B)
    dep["drainage-area ratio"]["by_hops"] = {k: mae(arB, y_B, m) for k, m in hopB_masks.items()}
    dep["area × rainfall ratio"]["by_hops"] = {k: mae(arpB, y_B, m) for k, m in hopB_masks.items()}
    out_of_range = (B["a_acc"] < A["a_acc"].min()) | (B["a_acc"] > A["a_acc"].max())
    for name, rs in results.items():
        if rs[0]["pred_B"] is None:
            dep[name] = "cannot run: " + rs[0]["error_B"]
            continue
        maes = [mae(r["pred_B"], y_B, m_B) for r in rs]
        dep[name] = dict(mae=float(np.mean(maes)), mae_std=float(np.std(maes, ddof=1)), per_seed=maes,
                         rmse=float(np.mean([rmse(r["pred_B"], y_B, m_B) for r in rs])),
                         on_basin_A=out["leaderboard"][name]["mae_mean"],
                         by_hops={k: float(np.mean([mae(r["pred_B"], y_B, m) for r in rs])) for k, m in hopB_masks.items()})
    for v in dep.values():
        if isinstance(v, dict):
            v["factor"] = 10 ** v["mae"]
    out["deployment_basin_B"] = dict(
        n_gauges=B["n"], n_headwaters=B["n_headwaters"], n_confluences=B["n_confluences"],
        drainage_area_outlet_km2=float(B["a_acc"][0]), reaches_longest_path_to_outlet=int(B["hops"][0].max()),
        days=SPLIT[2], samples=len(dB), n_masked_values=int(m_B.sum()),
        drainage_area_max_basin_A_km2=float(A["a_acc"].max()),
        gauges_B_above_largest_A_area=int((B["a_acc"] > A["a_acc"].max()).sum()),
        gauges_B_below_smallest_A_area=int((B["a_acc"] < A["a_acc"].min()).sum()),
        hidden_at_gauges_outside_A_area_range_fraction=float(out_of_range[None, :].repeat(len(dB), 0)[m_B].mean()),
        hidden_by_hops={k: int(m.sum()) for k, m in hopB_masks.items()},
        soil_term_sd_sample=float(B["soil"].std(ddof=1)), soil_term_sd_sample_basin_A=float(A["soil"].std(ddof=1)),
        hidden_at_headwater_fraction=float(np.array([len(c) == 0 for c in B["children"]])[None, :].repeat(len(dB), 0)[m_B].mean()),
        hidden_at_headwater_fraction_basin_A=float(np.array([len(c) == 0 for c in A["children"]])[None, :].repeat(len(te), 0)[m_te].mean()),
        results=dep)
    print(json.dumps({k: (v if isinstance(v, str) else round(v["mae"], 4)) for k, v in dep.items()}, indent=1))

    figures(out, results, baselines, hop_te, mp_names, best_mp)
    out["total_wall_time_s"] = time.time() - T0
    (FIGS / "numbers.json").write_text(json.dumps(out, indent=1, default=float, ensure_ascii=False), encoding="utf-8")
    print(f"wrote {FIGS / 'numbers.json'} in {out['total_wall_time_s']:.0f} s "
          f"(training: {out['training_wall_time_s']:.0f} s wall, {out['training_cpu_time_s_sum']:.0f} s summed over runs)")


# ============================================================ 8. figures (palette of lec23b_gnn_figs.py; every text >= 20 pt)
FS = 20                  # smallest font size in every figure (pt); at dpi 110, 20 pt = 31 px before the slide scales it
SHORT = {"message passing, 2 layers, mean (seismic layer)": "message passing, 2 layers, mean"}


def figures(out, results, baselines, hop_te, mp_names, best_mp):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.lines import Line2D
    from matplotlib.patches import FancyArrowPatch

    import mlgeo_synth  # read only: the seismic network of notebook 4.5, to draw its graph

    plt.rcParams.update({"font.size": FS, "axes.titlesize": 22, "axes.titleweight": "bold", "axes.labelsize": FS,
                         "xtick.labelsize": FS, "ytick.labelsize": FS, "legend.fontsize": FS})
    INK, MUTED = "#26241f", "#6e675c"
    GRAPH, FC_C, GCN_C, IDW_C, RED = "#CC79A7", "#0072B2", "#E69F00", "#8a857c", "#D55E00"
    MEAN_C = "#8e3b6e"       # the seismic averaging layer
    RIVER = "#3b6fa0"
    WHITE_BOX = dict(facecolor="white", edgecolor="none", pad=1.5)
    figs_out = {}
    gA = build_river_graph(A)

    def save(fig, name):
        fig.savefig(FIGS / name, dpi=110, bbox_inches="tight", pad_inches=0.15, facecolor="white")
        plt.close(fig)
        print("wrote", name, flush=True)

    def draw_river(ax, b, xy, color=RIVER, wmin=1.2, wmax=9.0, z=1):
        la = np.log10(b["a_acc"])
        lo_, hi_ = np.log10(AREA_MEDIAN_KM2 / 2), np.log10(3000)
        for i in range(1, b["n"]):
            p = b["parent"][i]
            lw = wmin + (wmax - wmin) * np.clip((la[i] - lo_) / (hi_ - lo_), 0, 1)
            ax.plot(*xy[[i, p]].T, color=color, lw=lw, solid_capstyle="round", zorder=z)
        ax.plot(*xy[0], marker="s", ms=16, color=INK, zorder=z + 3)

    # ---------- 1. basin map: the largest storm of the test days, its first set of hidden gauges
    d_show = int(td[np.argmax(DA["rain"][td].sum(1))])
    s_show = int(np.flatnonzero(te == d_show)[0])
    hid = m_te[s_show]
    st = {k: float(v[d_show]) for k, v in DA["storm"].items()}
    lq = DA["logQ"][d_show]
    figs_out["map"] = dict(day=d_show + 1, n_hidden=int(hid.sum()), storm_peak_mm_day=st["peak"],
                           storm_radius_km=st["R"], background_mm_day=st["bg"],
                           storm_field_max_mm_day=st["bg"] + st["peak"],
                           rain_max_mm_day=float(DA["rain"][d_show].max()),
                           rain_min_mm_day=float(DA["rain"][d_show].min()), outlet_Q_m3s=float(10 ** lq[0]),
                           Q_min_m3s=float(10 ** lq.min()), Q_max_m3s=float(10 ** lq.max()),
                           drainage_area_min_km2=float(A["a_acc"].min()), drainage_area_outlet_km2=float(A["a_acc"][0]))
    xy = A["xy"]
    pad = 12
    xl = (xy[:, 0].min() - pad, xy[:, 0].max() + pad)
    yl = (xy[:, 1].min() - pad, xy[:, 1].max() + pad)
    fig, axes = plt.subplots(1, 2, figsize=(16, 7.4), gridspec_kw=dict(wspace=0.5))
    ax = axes[0]
    gx, gy = np.meshgrid(np.linspace(*xl, 200), np.linspace(*yl, 200))
    field = st["bg"] + st["peak"] * np.exp(-((gx - st["x"]) ** 2 + (gy - st["y"]) ** 2) / (2 * st["R"] ** 2))
    im = ax.imshow(field, extent=(*xl, *yl), origin="lower", cmap="Blues", vmin=0, alpha=0.85, zorder=0)
    draw_river(ax, A, xy, color="#1f3b57")
    ax.scatter(*xy[~hid].T, s=120, color=INK, edgecolor="white", lw=1.2, zorder=4, label="gauge reporting")
    ax.scatter(*xy[hid].T, s=170, facecolor="white", edgecolor=RED, lw=2.8, zorder=5,
               label=f"gauge hidden ({hid.sum()})")
    ax.plot([], [], marker="s", ms=13, color=INK, ls="none", label="outlet")
    cax = ax.inset_axes([1.03, 0.05, 0.035, 0.9])
    cb = fig.colorbar(im, cax=cax)
    cb.set_label("storm field (mm/day)")
    ax.set_title(f"{N} gauges, one storm day")
    ax = axes[1]
    draw_river(ax, A, xy, color="#c9d6e3")
    sc = ax.scatter(*xy[~hid].T, c=lq[~hid], cmap="viridis", vmin=lq.min(), vmax=lq.max(), s=190, edgecolor="k",
                    zorder=4, label="reported")
    ax.scatter(*xy[hid].T, s=190, facecolor="white", edgecolor=RED, lw=2.8, zorder=5, label="hidden, to predict")
    cax = ax.inset_axes([1.03, 0.05, 0.035, 0.9])
    cb = fig.colorbar(sc, cax=cax)
    cb.set_label("log10 discharge (m³/s)")
    ax.set_title(f"discharge: {10 ** lq.min():.1f} to {10 ** lq.max():.0f} m³/s")
    # one legend at the right of both maps: the figure is wider than tall, as the slide is
    fig.legend(handles=[Line2D([], [], marker="o", ls="none", ms=12, color=INK, mec="white", label="reporting"),
                        Line2D([], [], marker="o", ls="none", ms=13, color=plt.cm.viridis(0.55), mec="k",
                               label="reporting\n(color: discharge)"),
                        Line2D([], [], marker="o", ls="none", ms=13, mfc="white", mec=RED, mew=2.8,
                               label=f"hidden ({hid.sum()}),\nto predict"),
                        Line2D([], [], marker="s", ls="none", ms=13, color=INK, label="outlet")],
               loc="center left", bbox_to_anchor=(0.99, 0.5), frameon=False, handletextpad=0.3, labelspacing=1.0)
    for ax in axes:
        ax.set_aspect("equal")
        ax.set_xlim(*xl); ax.set_ylim(*yl)
        ax.set_xlabel("east (km)")
    axes[0].set_ylabel("north (km)")
    save(fig, "basin_map.png")

    # ---------- 2. two graphs: the seismic 6-nearest-neighbor graph of 4.5 and the river tree
    df, _ = mlgeo_synth.event_station_table(n_events=800, n_stations=50, n_clusters=20, seed=0)
    sxy_all = df.groupby("station_id")[["station_x_km", "station_y_km"]].first().to_numpy()
    s_new = np.sort(np.random.default_rng(100).choice(50, 10, replace=False))
    sxy = sxy_all[np.setdiff1d(np.arange(50), s_new)]
    Dk = np.hypot(sxy[:, None, 0] - sxy[None, :, 0], sxy[:, None, 1] - sxy[None, :, 1])
    nnk = np.argsort(Dk + np.diag(np.full(40, np.inf)), axis=1)[:, :6]
    Ak = np.zeros((40, 40))
    Ak[np.repeat(np.arange(40), 6), nnk.ravel()] = 1
    Ak = np.maximum(Ak, Ak.T)
    seis = json.loads((HERE.parent / "figs" / "lec23b_gnn" / "numbers.json").read_text())
    assert int(Ak.sum()) == seis["graph"]["n_edges_directed"]     # 284: the graph of notebook 4.5
    figs_out["seismic_graph"] = dict(n_nodes=40, n_edges_directed=int(Ak.sum()), degree_min=int(Ak.sum(1).min()),
                                     degree_max=int(Ak.sum(1).max()))
    fig, axes = plt.subplots(1, 2, figsize=(17, 8.0), gridspec_kw=dict(wspace=0.08))
    ax = axes[0]
    for i, j in zip(*np.nonzero(np.triu(Ak))):
        ax.plot(*sxy[[i, j]].T, color=GRAPH, lw=1.5, alpha=0.8, zorder=1)
    ax.scatter(*sxy.T, marker="^", s=160, color=GRAPH, edgecolor=INK, lw=1, zorder=3)
    ax.set_title("stations (4.5): undirected")
    ax.set_xlim(-10, 210); ax.set_ylim(-62, 210)
    ax.text(100, -38, f"edge: among the 6 nearest\n{int(Ak.sum(1).min())} to {int(Ak.sum(1).max())} neighbors, "
            f"{int(Ak.sum())} directed edges", ha="center", va="center", color=MUTED)
    ax = axes[1]
    for i in range(1, N):
        ax.add_patch(FancyArrowPatch(xy[i], xy[A["parent"][i]], arrowstyle="-|>", mutation_scale=16, color=GRAPH,
                                     lw=2.0, shrinkA=7, shrinkB=7, zorder=2))
    conf = np.array([len(c) == 2 for c in A["children"]])
    head = np.array([len(c) == 0 for c in A["children"]])
    ax.scatter(*xy[~conf & ~head].T, s=110, color=GRAPH, edgecolor=INK, lw=1, zorder=3, label="along a reach")
    ax.scatter(*xy[conf].T, s=200, color="white", edgecolor=GRAPH, lw=2.6, zorder=3, label="below a confluence")
    ax.scatter(*xy[head].T, s=110, marker="D", color=GRAPH, edgecolor=INK, lw=1, zorder=3, label="headwater")
    ax.plot(*xy[0], marker="s", ms=17, color=INK, zorder=4)
    ax.text(xy[0, 0] + 5, xy[0, 1] - 1, "outlet", va="center")
    ax.set_title("gauges: a directed tree")
    span_x = xy[:, 0].max() - xy[:, 0].min()
    ax.set_xlim(xy[:, 0].min() - 8, xy[:, 0].max() + 30)
    ax.set_ylim(xy[:, 1].min() - 0.33 * span_x, xy[:, 1].max() + 8)
    ax.text(xy[:, 0].mean() + 11, xy[:, 1].min() - 0.18 * span_x,
            f"edge: a reach, water flows to the outlet\n{int(gA['degree'].min())} to {int(gA['degree'].max())} "
            f"neighbors, {N - 1} reaches, {int(gA['n_edges'])} directed edges", ha="center", va="center",
            color=MUTED)
    ax.legend(loc="upper right", frameon=False, handletextpad=0.2, borderaxespad=0.0)
    for ax in axes:
        ax.set_aspect("equal")
        ax.axis("off")
    save(fig, "two_graphs.png")

    # ---------- 3. leaderboard (weights are in the slide notes, not in the figure)
    COL = {"fully connected": FC_C, "graph convolution": GCN_C, **{k: GRAPH for k in mp_names},
           "message passing, 2 layers, mean (seismic layer)": MEAN_C}
    names = list(out["baselines"]) + ["fully connected", "graph convolution"] + mp_names
    val = {k: (out["leaderboard"][k]["mae_mean"] if k in out["leaderboard"] else out["baselines"][k]["mae"])
           for k in names}
    names.sort(key=lambda k: val[k])
    XCLIP = 0.2                     # the mean of reporting gauges is drawn off scale, with its value
    fig, ax = plt.subplots(figsize=(14, 7))
    for k, name in enumerate(names):
        if name in results:
            v = [r["mae"] for r in results[name]]
            mu_, sd_ = float(np.mean(v)), float(np.std(v, ddof=1))
            ax.errorbar(mu_, k, xerr=sd_, fmt="o", ms=16, color=COL[name], mec=INK, ecolor=INK, capsize=7, lw=2,
                        zorder=3)
            ax.scatter(v, [k] * 3, s=40, color="white", edgecolor=INK, lw=1, zorder=4)
            txt = f"{mu_:.3f} ± {sd_:.3f}  ×{10 ** mu_:.2f}"
        elif val[name] > XCLIP:
            mu_ = val[name]
            ax.annotate("", xy=(XCLIP * 0.995, k), xytext=(XCLIP * 0.86, k),
                        arrowprops=dict(arrowstyle="-|>", color=IDW_C, lw=4, mutation_scale=30))
            ax.text(XCLIP * 0.84, k, "off scale", va="center", ha="right", color=MUTED)
            txt = f"{mu_:.3f}{'':10s}×{10 ** mu_:.2f}"
        else:
            mu_ = val[name]
            rain_aware = name == "area × rainfall ratio"
            ax.scatter([mu_], [k], marker="s" if rain_aware else "D", s=230, color="white" if rain_aware else IDW_C,
                       edgecolor=IDW_C if rain_aware else INK, lw=3 if rain_aware else 1, zorder=3)
            txt = f"{mu_:.3f}{'':10s}×{10 ** mu_:.2f}"
        ax.text(XCLIP * 1.03, k, txt, va="center", ha="left", color=INK, family="monospace", clip_on=False)
    ax.text(XCLIP * 1.03, -0.85, "MAE ± std     factor", va="bottom", ha="left", color=MUTED, family="monospace",
            clip_on=False)
    for name, ls, lab, side in [("floor 1: soil terms + noise", "--", "floor 1", "left"),
                                ("floor 2: noise only", ":", "floor 2", "right")]:
        v = out["floors"][name]["mae"]
        ax.axvline(v, color=MUTED, ls=ls, lw=2, zorder=1)
        dx = 0.002 if side == "left" else -0.002
        ax.text(v + dx, -0.85, f"{lab} {v:.3f}", ha=side, va="bottom", color=MUTED, bbox=WHITE_BOX)
    ax.set_yticks(range(len(names)), names)
    ax.set_ylim(len(names) - 0.4, -1.3)
    ax.set_xlim(0, XCLIP)
    ax.set_xlabel("test MAE of log10 Q at hidden gauges (Q in m³/s)")
    ax.spines[["top", "right"]].set_visible(False)
    save(fig, "leaderboard.png")

    # ---------- 4. hops and layers
    eh = out["error_by_hops"]["mae"]
    labs = [lab for _, _, lab in HOP_BINS]
    xs = np.arange(len(labs))
    fig, axes = plt.subplots(1, 2, figsize=(15, 6.6), gridspec_kw=dict(width_ratios=[1.35, 1], wspace=0.3))
    ax = axes[0]
    ax.plot(xs, [eh["drainage-area ratio"][l]["mean"] for l in labs], marker="D", ms=13, color=IDW_C, mec=INK, lw=3,
            label="drainage-area ratio")
    ax.plot(xs, [eh["area × rainfall ratio"][l]["mean"] for l in labs], marker="s", ms=13, color=IDW_C, mfc="white",
            mec=IDW_C, mew=3, lw=3, ls="-.", label="area × rainfall ratio")
    ax.plot(xs, [eh["floor 1: soil terms + noise"][l]["mean"] for l in labs], ls="--", color=MUTED, lw=2,
            label="floor 1, soil terms + noise")
    show = ["message passing, 2 layers"] + ([best_mp] if best_mp != "message passing, 2 layers" else [])
    show += ["fully connected"]
    style = {"message passing, 2 layers": ("o", GRAPH), best_mp: ("s", "#8e3b6e"), "fully connected": ("^", FC_C)}
    for name in show:
        mk, c = style[name]
        ax.errorbar(xs, [eh[name][l]["mean"] for l in labs], yerr=[eh[name][l]["std"] for l in labs], marker=mk,
                    ms=13, color=c, mec=INK, lw=3, capsize=6, label=name)
    cnt = out["hidden_test_by_hops"]
    ax.set_xticks(xs, [f"{l}\n(n = {cnt[l]:,})" for l in labs])
    ax.set_xlabel("reaches from hidden gauge to nearest reporting gauge")
    ax.set_ylabel("test MAE, log10 Q (Q in m³/s)")
    ax.set_ylim(0, 0.19)
    ax.spines[["top", "right"]].set_visible(False)
    ax.set_title("farther from a gauge, larger error")
    ax = axes[1]
    lm = [out["layers"][L]["mae_mean"] for L in LAYERS]
    ls_ = [out["layers"][L]["mae_std"] for L in LAYERS]
    ax.errorbar(range(3), lm, yerr=ls_, marker="o", ms=15, color=GRAPH, mec=INK, lw=3, capsize=7,
                label="message passing")
    for k, L in enumerate(LAYERS):
        ax.scatter([k] * 3, [r["mae"] for r in results[f"message passing, {L} layers"]], s=40, color="white",
                   edgecolor=INK, zorder=4)
        ax.text(k, lm[k] - ls_[k] - 0.006, f"{lm[k]:.3f}\n{out['layers'][L]['train_time_s_mean']:.0f} s",
                ha="center", va="top")
    ar = out["baselines"]["drainage-area ratio"]["mae"]
    arp = out["baselines"]["area × rainfall ratio"]["mae"]
    ax.axhline(ar, color=IDW_C, lw=2.5, label="drainage-area ratio")
    ax.axhline(arp, color=IDW_C, lw=2.5, ls="-.", label="area × rainfall ratio")
    ax.set_xticks(range(3), [f"{L} layers" for L in LAYERS])
    ax.set_xlim(-0.5, 2.5)
    ax.set_ylim(0, max(max(lm) + max(ls_), ar) * 1.2)
    ax.set_ylabel("test MAE, log10 Q (Q in m³/s)")
    ax.spines[["top", "right"]].set_visible(False)
    ax.set_title("one layer = one reach")
    h, l = axes[0].get_legend_handles_labels()       # one legend for both panels: the lines are the same
    fig.legend(h, l, loc="center left", bbox_to_anchor=(0.99, 0.5), ncol=1, frameon=False, handletextpad=0.3,
               labelspacing=0.9)
    save(fig, "hops_layers.png")

    # ---------- 5. new basin
    dep = out["deployment_basin_B"]["results"]
    fig, axes = plt.subplots(1, 2, figsize=(17.5, 8.2), gridspec_kw=dict(width_ratios=[0.8, 1.15], wspace=1.0))
    fig.subplots_adjust(left=0.02, right=0.98)
    ax = axes[0]
    off = np.array([xy[:, 0].max() - B["xy"][:, 0].min() + 30, 0.0])
    bxy = B["xy"] + off
    draw_river(ax, A, xy, color="#9bb3c9")
    draw_river(ax, B, bxy, color=RIVER)
    ax.text(0, -9, f"A: trained on\n{N} gauges\n{A['a_acc'][0]:,.0f} km²", ha="center", va="top", color=MUTED)
    ax.text(off[0], -9, f"B: never seen\n{B['n']} gauges\n{B['a_acc'][0]:,.0f} km²", ha="center", va="top",
            color=RIVER, weight="bold")
    ax.set_aspect("equal")
    ax.axis("off")
    ax.set_ylim(-52, max(xy[:, 1].max(), bxy[:, 1].max()) + 5)
    ax.set_title("two basins, same physics")
    ax = axes[1]
    rows = [k for k in ["drainage-area ratio", "area × rainfall ratio", "graph convolution"] + mp_names
            + ["message passing, 2 layers, mean (seismic layer)", "mean of reporting gauges"]
            if isinstance(dep[k], dict)]
    rows.sort(key=lambda k: dep[k]["mae"])
    for k, name in enumerate(rows):
        v = dep[name]
        if name in results:
            ax.barh(k, v["mae"], xerr=v["mae_std"], color=COL[name], height=0.6, capsize=6, ecolor=INK)
            ax.scatter([v["on_basin_A"]], [k], marker="|", s=500, color=INK, lw=3, zorder=4)
            t = f"{v['mae']:.3f} ± {v['mae_std']:.3f}"
        elif name == "area × rainfall ratio":
            ax.barh(k, v["mae"], color="white", edgecolor=IDW_C, lw=3, hatch="//", height=0.6)
            t = f"{v['mae']:.3f}"
        else:
            ax.barh(k, v["mae"], color=IDW_C, height=0.6)
            t = f"{v['mae']:.3f}"
        ax.text(v["mae"] + v.get("mae_std", 0) + 0.015, k, t, va="center")
    k = len(rows)
    f1 = dep["floor 1: soil terms + noise"]["mae"]
    ax.axvline(f1, color=MUTED, ls="--", lw=2)
    ax.text(f1 + 0.01, k, "cannot run: built for 50 gauges", va="center", color=FC_C, style="italic", bbox=WHITE_BOX)
    ax.text(f1 - 0.006, -0.85, "floor 1", ha="right", color=MUTED, bbox=WHITE_BOX)
    ax.set_yticks(range(k + 1), [SHORT.get(r, r) for r in rows] + ["fully connected"])
    ax.set_ylim(k + 0.6, -1.3)
    ax.set_xlim(0, max(dep[n]["mae"] for n in rows) * 1.35)
    ax.set_xlabel("test MAE on basin B, log10 Q (Q in m³/s)")
    ax.spines[["top", "right"]].set_visible(False)
    ax.scatter([], [], marker="|", s=300, color=INK, lw=3, label="same network on basin A")
    ax.legend(frameon=False, loc="upper right")
    save(fig, "new_basin.png")
    out["figures"] = figs_out


if __name__ == "__main__":
    main()
