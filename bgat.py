import argparse
import glob
import os
import random
import re
import time

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import torch.nn.functional as F
from scipy.interpolate import UnivariateSpline
from scipy.ndimage import gaussian_filter
from scipy.sparse import coo_matrix
from scipy.sparse.csgraph import connected_components
from sklearn.cluster import DBSCAN
from sklearn.metrics import adjusted_rand_score, f1_score
from sklearn.neighbors import NearestNeighbors
from torch_geometric.data import Data
from torch_geometric.loader import DataLoader
from torch_geometric.nn import GATConv

K_GRAPH = 16
DENSITY_K = 8
COUNT_RADIUS_NM = 50.0
COUNT_SAT = 50
DROPOUT_P = 0.3
MC_PASSES = 50
THRESH = 0.51
UNC_THRESH = 0.10
MAX_FLAG_FRAC = 0.10
NEIGHBOR_K = 10
MIN_CLUSTER = 3
DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")
ROOT = os.path.dirname(os.path.abspath(__file__))
WEIGHTS = os.path.join(ROOT, "bgat.pth")
MODELS = ("base", "multishape", "dnapaint", "count")


class BGAT(nn.Module):
    def __init__(self, in_dim=5, hid=64, heads=4, p=DROPOUT_P):
        super().__init__()
        self.p = p
        self.gat1 = GATConv(in_dim, hid, heads=heads, dropout=p, concat=True)
        self.norm1 = nn.LayerNorm(hid * heads)
        self.gat2 = GATConv(hid * heads, hid, heads=1, dropout=p, concat=False)
        self.norm2 = nn.LayerNorm(hid)
        self.mlp = nn.Sequential(nn.Linear(hid, 32), nn.ReLU(), nn.Dropout(p), nn.Linear(32, 1))

    def forward(self, x, edge_index):
        x = F.dropout(x, p=self.p, training=True)
        x = F.elu(self.norm1(self.gat1(x, edge_index)))
        x = F.dropout(x, p=self.p, training=True)
        x = F.elu(self.norm2(self.gat2(x, edge_index)))
        return self.mlp(x).squeeze(-1)


def load_state(path=WEIGHTS, name="count"):
    state = torch.load(path, map_location=DEVICE)
    if isinstance(state, dict) and "model_state_dict" in state:
        state = state["model_state_dict"]
    if "gat1.lin.weight" not in state:
        if name not in state:
            raise KeyError(f"{path} holds the models {list(state)}, not '{name}'")
        state = state[name]
    return state


def load_model(path=WEIGHTS, name="count"):
    state = load_state(path, name)
    model = BGAT(in_dim=state["gat1.lin.weight"].shape[1]).to(DEVICE)
    model.load_state_dict(state, strict=True)
    return model


def warm_start_6(path=WEIGHTS, name="dnapaint"):
    state = dict(load_state(path, name))
    w = state["gat1.lin.weight"]
    state["gat1.lin.weight"] = torch.cat([w, torch.zeros(w.shape[0], 1, dtype=w.dtype)], 1)
    model = BGAT(in_dim=6).to(DEVICE)
    model.load_state_dict(state)
    return model


def count_feature(xy_nm):
    nb = NearestNeighbors(radius=COUNT_RADIUS_NM).fit(xy_nm).radius_neighbors(xy_nm, return_distance=False)
    n = np.array([len(a) - 1 for a in nb], dtype=np.float32)
    return np.clip(np.log1p(n) / np.log1p(COUNT_SAT), 0, 1).astype(np.float32)


def node_features(xy_nm, field_nm=None):
    xy_nm = np.asarray(xy_nm, np.float32)
    n = len(xy_nm)
    mn = xy_nm.min(0)
    rng = max(float((xy_nm.max(0) - mn).max()), 1e-6)
    xy_n = (xy_nm - mn) / rng
    d, _ = NearestNeighbors(n_neighbors=min(DENSITY_K + 1, n), algorithm="ball_tree").fit(xy_nm).kneighbors(xy_nm)
    mean_dist = d[:, 1:].mean(1)
    log_density = np.log1p(1.0 / np.clip(mean_dist, 1e-6, None))
    local = (log_density - log_density.min()) / max(log_density.max() - log_density.min(), 1e-6)
    norm = (field_nm if field_nm else rng) / 100.0
    g_mean = float(np.clip(mean_dist.mean() / norm, 0.0, 10.0))
    g_std = float(np.clip(mean_dist.std() / norm, 0.0, 10.0))
    return np.c_[xy_n, local, np.full(n, g_mean), np.full(n, g_std)].astype(np.float32)


def knn_edges(xy, k=K_GRAPH):
    n = len(xy)
    _, idx = NearestNeighbors(n_neighbors=min(k + 1, n), algorithm="ball_tree").fit(xy).kneighbors(xy)
    src = np.repeat(np.arange(n), idx.shape[1] - 1)
    dst = idx[:, 1:].reshape(-1)
    return torch.tensor(np.vstack([np.r_[src, dst], np.r_[dst, src]]), dtype=torch.long)


def build_graph(xy_nm, n_features=5, field_nm=None):
    xy_nm = np.asarray(xy_nm, np.float32)
    x = torch.tensor(node_features(xy_nm, field_nm))
    if n_features == 6:
        x = torch.cat([x, torch.from_numpy(count_feature(xy_nm))[:, None]], 1)
    return Data(x=x, edge_index=knn_edges(xy_nm))


@torch.no_grad()
def mc_predict(model, data, passes=MC_PASSES):
    model.eval()
    x, ei = data.x.to(DEVICE), data.edge_index.to(DEVICE)
    probs = torch.stack([torch.sigmoid(model(x, ei)) for _ in range(passes)]).cpu().numpy()
    return probs.mean(0), probs.std(0)


def decide(xy_nm, p_mean, unc, thresh=THRESH):
    raw = (p_mean >= thresh).astype(int)
    uncertain = unc >= UNC_THRESH
    cap = int(MAX_FLAG_FRAC * len(unc))
    if uncertain.sum() > cap:
        keep = np.argsort(-unc)[:cap]
        uncertain = np.zeros_like(uncertain)
        uncertain[keep] = True
    final = raw.copy()
    conf_idx = np.where(~uncertain)[0]
    if uncertain.any() and len(conf_idx) >= NEIGHBOR_K:
        _, nb = NearestNeighbors(n_neighbors=NEIGHBOR_K).fit(xy_nm[conf_idx]).kneighbors(xy_nm[uncertain])
        final[uncertain] = (raw[conf_idx][nb].mean(1) >= 0.5).astype(int)
    confidence = 1.0 - np.clip(unc / 0.5, 0, 1)
    return final, uncertain.astype(int), confidence


def tiles(xy, target_points=3000, halo_nm=300.0):
    """Yield (tx, ty, core, ext): the points of each tile, and the same points plus a halo."""
    n_side = max(1, int(round(np.sqrt(len(xy) / target_points))))
    mn, mx = xy.min(0), xy.max(0) + 1e-6
    step = (mx - mn) / n_side
    ti = np.minimum(((xy - mn) // step).astype(int), n_side - 1)
    for tx in range(n_side):
        for ty in range(n_side):
            core = np.where((ti[:, 0] == tx) & (ti[:, 1] == ty))[0]
            if len(core) == 0:
                continue
            lo = mn + step * [tx, ty] - halo_nm
            hi = mn + step * [tx + 1, ty + 1] + halo_nm
            yield tx, ty, core, np.where(np.all((xy >= lo) & (xy < hi), 1))[0]


def predict_tiled(model, xy, target_points=3000, halo_nm=300.0, log=True):
    n_feat = model.gat1.lin.weight.shape[1]
    p_mean, unc = np.full(len(xy), np.nan), np.full(len(xy), np.nan)
    t0 = time.time()
    for tx, ty, core, ext in tiles(xy, target_points, halo_nm):
        pm, u = mc_predict(model, build_graph(xy[ext], n_feat))
        pos = np.searchsorted(ext, core)
        p_mean[core], unc[core] = pm[pos], u[pos]
        if log:
            print(f"tile ({tx},{ty}): core {len(core):>5}  with halo {len(ext):>5}  mean p {pm[pos].mean():.3f}"
                  f"  [{time.time() - t0:.0f} s]", flush=True)
    return p_mean, unc


@torch.no_grad()
def attention_edges(model, xy):
    """First-layer attention (mean of the heads) of every directed edge j -> i, without self-loops."""
    model.eval()
    g = build_graph(xy, model.gat1.lin.weight.shape[1])
    _, (e, a) = model.gat1(g.x.to(DEVICE), g.edge_index.to(DEVICE), return_attention_weights=True)
    (src, dst), w = e.cpu().numpy(), a.mean(1).cpu().numpy()
    keep = src != dst
    m = coo_matrix((w[keep], (src[keep], dst[keep])), shape=(len(xy), len(xy))).tocsr().tocoo()  # sums repeated edges
    return m.row, m.col, m.data


def attention_clusters(model, xy, labels, tile=False, target_points=3000, halo_nm=300.0):
    """Cluster number of every localization (0 = none), from strong attention links between signal localizations."""
    xy, signal = np.asarray(xy, float), np.asarray(labels) == 1
    parts = tiles(xy, target_points, halo_nm) if tile else [(0, 0, np.arange(len(xy)), np.arange(len(xy)))]
    S, D, A = [], [], []
    for _, _, core, ext in parts:
        s, d, w = attention_edges(model, xy[ext])
        s, d = ext[s], ext[d]
        ok = np.isin(d, core) & signal[s] & signal[d]
        S.append(s[ok]); D.append(d[ok]); A.append(w[ok])
    s, d, w = np.concatenate(S), np.concatenate(D), np.concatenate(A)
    out = np.zeros(len(xy), int)
    if len(w) == 0:
        return out
    strong = w >= np.median(w)
    _, comp = connected_components(coo_matrix((w[strong], (s[strong], d[strong])), shape=(len(xy),) * 2), directed=False)
    ids = np.where(np.bincount(comp) >= MIN_CLUSTER)[0]
    number = np.zeros(comp.max() + 1, int)
    number[ids] = np.arange(1, len(ids) + 1)
    out[signal] = number[comp[signal]]
    return out


DRIFT_PIX, DRIFT_BLOCKS, DRIFT_SEARCH = 10.0, 12, 30


def _render(x, y, nb):
    return gaussian_filter(np.histogram2d(x, y, bins=nb, range=[[0, nb * DRIFT_PIX]] * 2)[0], 1.5)


def _xcorr_shift(ref, img):
    cc = np.fft.fftshift(np.real(np.fft.ifft2(np.fft.fft2(ref) * np.conj(np.fft.fft2(img)))))
    c = np.array(cc.shape) // 2
    s = DRIFT_SEARCH
    w = cc[c[0] - s:c[0] + s + 1, c[1] - s:c[1] + s + 1]
    i, j = np.unravel_index(w.argmax(), w.shape)

    def para(m, z, p):
        d = m - 2 * z + p
        return 0.0 if d == 0 else 0.5 * (m - p) / d
    di = para(w[i - 1, j], w[i, j], w[i + 1, j]) if 0 < i < w.shape[0] - 1 else 0.0
    dj = para(w[i, j - 1], w[i, j], w[i, j + 1]) if 0 < j < w.shape[1] - 1 else 0.0
    return -np.array([i + di - s, j + dj - s]) * DRIFT_PIX


def drift_correct(x, y, frame, iters=3):
    nb = int(np.ceil(max(x.max(), y.max()) / DRIFT_PIX)) + 1
    edges = np.linspace(frame.min(), frame.max() + 1, DRIFT_BLOCKS + 1)
    blk = np.digitize(frame, edges) - 1
    tc = 0.5 * (edges[:-1] + edges[1:])
    dx, dy = np.zeros(len(x)), np.zeros(len(x))
    for _ in range(iters):
        xc, yc = x - dx, y - dy
        ref = _render(xc, yc, nb)
        sh = np.array([_xcorr_shift(ref, _render(xc[blk == k], yc[blk == k], nb)) for k in range(DRIFT_BLOCKS)])
        sh -= sh.mean(0)
        dx += UnivariateSpline(tc, sh[:, 0], k=3, s=len(tc) * 4)(frame)
        dy += UnivariateSpline(tc, sh[:, 1], k=3, s=len(tc) * 4)(frame)
    print(f"drift range x {np.ptp(dx):.1f} nm, y {np.ptp(dy):.1f} nm")
    return x - dx, y - dy, dx, dy


def read_locs(path):
    df = pd.read_csv(path)
    if "x [nm]" in df.columns:
        return df, True
    df.columns = [c.strip().lower() for c in df.columns]
    ren = {c: "x" for c in df.columns if c.startswith("x") and "x" not in df.columns}
    ren.update({c: "y" for c in df.columns if c.startswith("y") and "y" not in df.columns})
    return df.rename(columns=ren), False


def labelled_graphs(files, n_features=5):
    graphs = []
    for f in files:
        df, _ = read_locs(f)
        g = build_graph(df[["x", "y"]].to_numpy(float), n_features)
        g.y = torch.tensor((df["label"].to_numpy() > 0).astype(np.float32))
        g.name = os.path.basename(f)
        graphs.append(g)
    return graphs


def csvs(folder):
    return sorted(f for f in glob.glob(os.path.join(folder, "*.csv")) if not os.path.basename(f).startswith("_"))


def every(files, n):
    return files[:: max(1, len(files) // n)][:n] if n else files


def val_f1(model, graphs, thresh=THRESH):
    model.eval()
    p, t = [], []
    with torch.no_grad():
        for g in graphs:
            p.append((torch.sigmoid(model(g.x.to(DEVICE), g.edge_index.to(DEVICE))) >= thresh).cpu().numpy())
            t.append(g.y.numpy())
    return f1_score(np.concatenate(t), np.concatenate(p), zero_division=0)


def pos_weight_of(graphs):
    y = torch.cat([g.y for g in graphs])
    return torch.tensor([(len(y) - y.sum()) / max(y.sum(), 1)], device=DEVICE)


STAGES = {
    "multishape": dict(init="base", features=5, lr=5e-5, epochs=40, patience=8, step=15, gamma=0.3,
                       train=[("expanded_training/train", None)], val=[("expanded_training/val", None)], seed=None),
    "dnapaint": dict(init="multishape", features=5, lr=1e-4, epochs=25, patience=6, step=10, gamma=0.3,
                     train=[("dnapaint_sim/train", None), ("expanded_training/train", 250)],
                     val=[("dnapaint_sim/val", None), ("expanded_training/val", 60)], seed=0),
    "count": dict(init="dnapaint", features=6, lr=3e-4, epochs=15, patience=5, step=6, gamma=0.3,
                  train=[("dnapaint_sim/train", None), ("expanded_training/train", None)],
                  val=[("dnapaint_sim/val", None), ("expanded_training/val", None)], seed=0),
}


def store(state, out_path, name):
    bundle = torch.load(out_path, map_location="cpu") if os.path.exists(out_path) else {}
    bundle[name] = {k: v.cpu() for k, v in state.items()}
    torch.save(bundle, out_path)


def finetune(stage, data_dir, weights, out_path):
    cfg = STAGES[stage]
    if cfg["seed"] is not None:
        torch.manual_seed(cfg["seed"])
        np.random.seed(cfg["seed"])
    os.makedirs(os.path.dirname(os.path.abspath(out_path)), exist_ok=True)
    train = sum((labelled_graphs(every(csvs(os.path.join(data_dir, d)), n), cfg["features"]) for d, n in cfg["train"]), [])
    vals = [labelled_graphs(every(csvs(os.path.join(data_dir, d)), n), cfg["features"]) for d, n in cfg["val"]]
    model = warm_start_6(weights, cfg["init"]) if cfg["features"] == 6 else load_model(weights, cfg["init"])
    crit = nn.BCEWithLogitsLoss(pos_weight=pos_weight_of(train))
    opt = torch.optim.Adam(model.parameters(), lr=cfg["lr"])
    sched = torch.optim.lr_scheduler.StepLR(opt, step_size=cfg["step"], gamma=cfg["gamma"])
    loader = DataLoader(train, batch_size=4, shuffle=True)
    print(f"{stage}: {len(train)} training graphs, validation sets {[len(v) for v in vals]}")
    hist, best, bad = [], -1.0, 0
    for ep in range(1, cfg["epochs"] + 1):
        model.train()
        tot = 0.0
        for bt in loader:
            bt = bt.to(DEVICE)
            opt.zero_grad()
            loss = crit(model(bt.x, bt.edge_index), bt.y)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 2.0)
            opt.step()
            tot += loss.item()
        sched.step()
        f1s = [val_f1(model, v) for v in vals]
        score = float(np.mean(f1s))
        hist.append(dict(epoch=ep, loss=tot / len(loader), **{f"val_f1_{i}": f for i, f in enumerate(f1s)}))
        msg = f"epoch {ep:2d}  loss {tot / len(loader):.4f}  val F1 {' / '.join(f'{f:.4f}' for f in f1s)}"
        if score > best:
            best, bad = score, 0
            store(model.state_dict(), out_path, stage)
            msg += "  [saved]"
        else:
            bad += 1
        print(msg, flush=True)
        if bad >= cfg["patience"]:
            print("early stop")
            break
    pd.DataFrame(hist).to_csv(os.path.splitext(out_path)[0] + f"_history_{stage}.csv", index=False)
    print(f"best mean val F1 {best:.4f} -> {out_path} ['{stage}']")


BASE = dict(lr=5e-4, epochs=200, patience=50, partitions=[500, 1000, 2000, 4000], min_graphs=512,
            pure_bg=0.15, field_nm=10_000, bg_points=3_600)


def _graph_from_features(xy, feats, y):
    return Data(x=torch.tensor(feats, dtype=torch.float), edge_index=knn_edges(xy), y=torch.tensor(y, dtype=torch.float))


def _partition(data, size):
    n = data.num_nodes
    mask = torch.zeros(n, dtype=torch.bool)
    mask[torch.randperm(n)[:size]] = True
    old2new = torch.full((n,), -1, dtype=torch.long)
    old2new[mask] = torch.arange(mask.sum())
    keep = mask[data.edge_index[0]] & mask[data.edge_index[1]]
    return Data(x=data.x[mask], edge_index=old2new[data.edge_index[:, keep]], y=data.y[mask])


def _rotated(g, angle):
    xy = g.x[:, :2].numpy().astype(np.float32)
    c, s = np.cos(angle), np.sin(angle)
    xy = (np.array([[c, -s], [s, c]], dtype=np.float32) @ xy.T).T
    mn = xy.min(0)
    rng = max(float((xy.max(0) - mn).max()), 1e-6)
    feats = np.c_[(xy - mn) / rng, g.x[:, 2:].numpy()]
    return _graph_from_features(xy, feats, g.y.numpy())


def _pure_background():
    xy = np.random.uniform(0, BASE["field_nm"], (BASE["bg_points"], 2)).astype(np.float32)
    g = _graph_from_features(xy, node_features(xy, BASE["field_nm"]), np.zeros(len(xy)))
    return _partition(g, min(random.choice(BASE["partitions"]), len(xy)))


def train_base(data_dir, out_path):
    os.makedirs(os.path.dirname(os.path.abspath(out_path)), exist_ok=True)

    def load(split):
        gs = []
        for f in csvs(os.path.join(data_dir, "SMLM_Ring_Data", split)):
            df, _ = read_locs(f)
            xy = df[["x", "y"]].to_numpy(np.float32)
            gs.append(_graph_from_features(xy, node_features(xy, BASE["field_nm"]), df["label"].to_numpy()))
        return gs
    train, val = load("train"), load("val")
    model = BGAT(in_dim=5).to(DEVICE)
    opt = torch.optim.Adam(model.parameters(), lr=BASE["lr"], weight_decay=1e-4)
    sched = torch.optim.lr_scheduler.ReduceLROnPlateau(opt, patience=15, factor=0.5, min_lr=1e-6)
    crit = nn.BCEWithLogitsLoss(pos_weight=pos_weight_of(train))
    best, bad, best_state, hist = 0.0, 0, None, []
    for ep in range(1, BASE["epochs"] + 1):
        model.train()
        epoch = []
        while len(epoch) < max(BASE["min_graphs"] // len(train), 1):
            for g in train:
                epoch.append(_partition(_rotated(g, random.uniform(0, 2 * np.pi)), random.choice(BASE["partitions"])))
        epoch += [_pure_background() for _ in range(max(1, int(len(epoch) * BASE["pure_bg"])))]
        random.shuffle(epoch)
        tot = 0.0
        for g in epoch:
            if g.num_nodes < 2 or g.edge_index.shape[1] == 0:
                continue
            opt.zero_grad()
            loss = crit(model(g.x.to(DEVICE), g.edge_index.to(DEVICE)), g.y.to(DEVICE))
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step()
            tot += loss.item()
        f1 = val_f1(model, val, thresh=0.5)
        sched.step(-f1)
        hist.append(dict(epoch=ep, loss=tot / len(epoch), val_f1=f1))
        if f1 > best:
            best, bad = f1, 0
            best_state = {k: v.clone() for k, v in model.state_dict().items()}
        else:
            bad += 1
        if ep % 5 == 0 or ep == 1:
            print(f"epoch {ep:3d}  loss {tot / len(epoch):.4f}  val F1 {f1:.4f}", flush=True)
        if bad >= BASE["patience"]:
            print("early stop")
            break
    store(best_state, out_path, "base")
    pd.DataFrame(hist).to_csv(os.path.splitext(out_path)[0] + "_history_base.csv", index=False)
    print(f"best val F1 {best:.4f} -> {out_path} ['base']")


SPACING_NM = 80.0


def dnapaint_tile(rng):
    side = rng.uniform(1700, 2300)
    merged = rng.random() < 0.35
    spot_density = rng.uniform(8, 18)
    locs_med = rng.uniform(35, 65) * (rng.uniform(0.3, 0.6) if merged else 1.0)
    spread = rng.uniform(3.5, 7) if merged else rng.uniform(5, 12)
    bg_frac = rng.uniform(0.01, 0.12) if merged else rng.uniform(0.05, 0.30)
    p_site = rng.uniform(0.7, 1.0)
    pad = 200
    n_rulers = rng.poisson(spot_density / 3 * ((side + 2 * pad) / 1000) ** 2)
    pts = []
    for _ in range(n_rulers):
        c = rng.uniform(-pad, side + pad, 2)
        th = rng.uniform(0, np.pi)
        u = np.array([np.cos(th), np.sin(th)])
        for s in (-1, 0, 1):
            if rng.random() > p_site:
                continue
            n = max(3, int(rng.lognormal(np.log(locs_med), 0.6)))
            site = c + s * SPACING_NM * u + rng.normal(0, 2.0, 2)
            pts.append(site + rng.normal(0, spread, (n, 2)))
    sig = np.vstack(pts) if pts else np.zeros((0, 2))
    sig = sig[np.all((sig >= 0) & (sig < side), 1)]
    n_bg_pts = int(round(bg_frac / (1 - bg_frac) * len(sig)))
    bg = []
    while sum(len(b) for b in bg) < n_bg_pts:
        size = rng.choice([1, 2, 3, 4, 5], p=[0.72, 0.16, 0.07, 0.03, 0.02])
        c = rng.uniform(0, side, 2)
        bg.append(c + rng.normal(0, spread, (size, 2)))
    bg = np.vstack(bg) if bg else np.zeros((0, 2))
    bg = bg[np.all((bg >= 0) & (bg < side), 1)]
    xy = np.vstack([sig, bg])
    lab = np.r_[np.ones(len(sig), int), np.zeros(len(bg), int)]
    o = rng.permutation(len(xy))
    return pd.DataFrame({"x": xy[o, 0], "y": xy[o, 1], "label": lab[o], "shape": "dnapaint"})


def simulate_dnapaint(out, splits=(("train", 500), ("val", 100), ("test", 100)), seed=7):
    rng = np.random.default_rng(seed)
    k = 0
    for split, n in splits:
        d = os.path.join(out, split)
        os.makedirs(d, exist_ok=True)
        for _ in range(n):
            df = dnapaint_tile(rng)
            while len(df) < 300:
                df = dnapaint_tile(rng)
            df.to_csv(os.path.join(d, f"dnapaint_field{k:04d}.csv"), index=False)
            k += 1
        print(f"{split}: {n} tiles -> {d}")


def cmd_predict(a):
    torch.manual_seed(a.seed)
    np.random.seed(a.seed)
    model = load_model(a.weights, a.model)
    df, thunderstorm = read_locs(a.input)
    if thunderstorm:
        x, y, f = df["x [nm]"].to_numpy(), df["y [nm]"].to_numpy(), df["frame"].to_numpy()
        if a.drift:
            x, y, df["drift_x"], df["drift_y"] = drift_correct(x, y, f)
        df["x"], df["y"] = x, y
    xy = df[["x", "y"]].to_numpy(float)
    if a.tile:
        p_mean, unc = predict_tiled(model, xy, a.tile_points, a.halo)
    else:
        p_mean, unc = mc_predict(model, build_graph(xy, model.gat1.lin.weight.shape[1]), a.passes)
    df["mean_prob"], df["uncertainty"] = p_mean, unc
    if a.vote:
        df["final_label"], df["was_resolved"], df["confidence"] = decide(xy, p_mean, unc, a.threshold)
    else:
        df["final_label"], df["was_resolved"] = (p_mean >= a.threshold).astype(int), 0
        df["confidence"] = 1.0 - np.clip(unc / 0.5, 0, 1)
    if a.sigma_qc and "sigma [nm]" in df.columns:
        df["final_label"] &= df["sigma [nm]"].between(*a.sigma_qc).astype(int)
    if a.clusters:
        df["cluster"] = attention_clusters(model, xy, df["final_label"], a.tile, a.tile_points, a.halo)
        print(f"{df['cluster'].max():,} clusters from the attention graph")
    out = a.output or os.path.splitext(a.input)[0] + "_bgat.csv"
    df.to_csv(out, index=False)
    stem = os.path.splitext(out)[0]
    df[df.final_label == 1].to_csv(stem + "_signal.csv", index=False)
    df[df.final_label == 0].to_csv(stem + "_background.csv", index=False)
    print(f"kept {int(df.final_label.sum()):,} of {len(df):,} localizations -> {out}")


def count_clusters(xy, eps, min_samples):
    return DBSCAN(eps=eps, min_samples=min_samples).fit_predict(xy).max() + 1 if len(xy) else 0


def cmd_evaluate(a):
    torch.manual_seed(a.seed)
    np.random.seed(a.seed)
    model = load_model(a.weights, a.model)
    n_feat = model.gat1.lin.weight.shape[1]
    rows = []
    for f in csvs(a.data):
        df, _ = read_locs(f)
        xy = df[["x", "y"]].to_numpy(float)
        p_mean, unc = mc_predict(model, build_graph(xy, n_feat), a.passes)
        final = decide(xy, p_mean, unc, a.threshold)[0] if a.vote else (p_mean >= a.threshold).astype(int)
        truth = (df["label"].to_numpy() > 0).astype(int)
        m = re.match(r"([a-z_]+?)(?:_field|_rep|_)?\d", os.path.basename(f))
        rows.append(dict(field=os.path.basename(f), shape=df["shape"].iloc[0] if "shape" in df else (m.group(1) if m else ""),
                         n=len(df), f1=f1_score(truth, final, zero_division=0),
                         ari=adjusted_rand_score(truth, final), mean_uncertainty=float(unc.mean()),
                         clusters_found=count_clusters(xy[final == 1], 100, 10),
                         clusters_true=count_clusters(xy[truth == 1], 120, 5)))
    res = pd.DataFrame(rows)
    print(res.groupby("shape")[["f1", "ari", "mean_uncertainty"]].mean().round(4).to_string())
    print(f"all {len(res)} fields: mean F1 {res.f1.mean():.3f} (range {res.f1.min():.3f}-{res.f1.max():.3f}), "
          f"correct number of clusters in {(res.clusters_found == res.clusters_true).sum()}")
    if a.output:
        res.to_csv(a.output, index=False)


def main():
    here = ROOT
    ap = argparse.ArgumentParser(prog="bgat", description="BGAT: Bayesian graph attention network for SMLM background removal")
    sub = ap.add_subparsers(dest="cmd", required=True)

    p = sub.add_parser("predict", help="label localizations as signal (1) or background (0)")
    p.add_argument("--input", required=True, help="CSV with x, y in nm, or a ThunderSTORM table")
    p.add_argument("--model", default="count", choices=MODELS, help="which trained model in the weights file")
    p.add_argument("--weights", default=WEIGHTS)
    p.add_argument("--output")
    p.add_argument("--threshold", type=float, default=THRESH)
    p.add_argument("--vote", action="store_true", help="resolve uncertain points by a vote of confident neighbours")
    p.add_argument("--clusters", action="store_true", help="also number the clusters, from strong attention links")
    p.add_argument("--drift", action="store_true", help="cross-correlation drift correction (ThunderSTORM input)")
    p.add_argument("--sigma-qc", type=float, nargs=2, metavar=("LO", "HI"), help="also require LO <= sigma [nm] <= HI")
    p.add_argument("--tile", action="store_true", help="run on overlapping tiles (large experimental fields)")
    p.add_argument("--tile-points", type=int, default=3000)
    p.add_argument("--halo", type=float, default=300.0)
    p.add_argument("--passes", type=int, default=MC_PASSES)
    p.add_argument("--seed", type=int, default=0)
    p.set_defaults(fn=cmd_predict)

    e = sub.add_parser("evaluate", help="F1 / ARI on labelled fields")
    e.add_argument("--data", required=True, help="folder of labelled CSV fields")
    e.add_argument("--model", default="multishape", choices=MODELS, help="which trained model in the weights file")
    e.add_argument("--weights", default=WEIGHTS)
    e.add_argument("--threshold", type=float, default=THRESH)
    e.add_argument("--vote", action="store_true", help="resolve uncertain points by a vote of confident neighbours")
    e.add_argument("--passes", type=int, default=MC_PASSES)
    e.add_argument("--output")
    e.add_argument("--seed", type=int, default=0)
    e.set_defaults(fn=cmd_evaluate)

    t = sub.add_parser("train", help="train one stage of the BGAT training chain")
    t.add_argument("--stage", required=True, choices=["base"] + list(STAGES))
    t.add_argument("--data", default=os.path.join(here, "data"))
    t.add_argument("--weights", default=WEIGHTS, help="weights file holding the model this stage starts from")
    t.add_argument("--out", default=os.path.join(here, "results", "bgat_retrained.pth"),
                   help="weights file the trained model is added to")
    t.set_defaults(fn=lambda a: train_base(a.data, a.out) if a.stage == "base" else finetune(a.stage, a.data, a.weights, a.out))

    s = sub.add_parser("simulate", help="simulate labelled DNA-PAINT nanoruler tiles")
    s.add_argument("--out", default=os.path.join(here, "data", "dnapaint_sim"))
    s.add_argument("--seed", type=int, default=7)
    s.set_defaults(fn=lambda a: simulate_dnapaint(a.out, seed=a.seed))

    a = ap.parse_args()
    a.fn(a)


if __name__ == "__main__":
    main()
