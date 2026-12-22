import os
import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch_geometric.nn import GATConv
from torch_geometric.data import Data
from sklearn.neighbors import NearestNeighbors
from sklearn.metrics import f1_score, precision_score
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from config import DATA, RESULTS, WEIGHTS
from bgat import BGAT, build_graph, mc_predict, load_model

MODEL_PATH = WEIGHTS
OUT_DIR = os.path.join(RESULTS, "synthetic_shape_test")

SHAPES = ["blob", "ring", "arc", "ellipse", "dumbbell", "filament", "lattice", "spiral",
          "star", "triangle", "cross", "square"]
FIELDS_PER_SHAPE = 6
FIELD_NM     = 10_000
CLUSTERS     = (20, 40)
PTS_PER_CLUSTER = (30, 60)
SIGNAL_FRAC  = (0.2, 0.5)
JITTER_NM    = 10

K_GRAPH   = 16
DENSITY_K = 8
MC_PASSES = 50
DROPOUT_P = 0.3
THRESH    = 0.51
SEED      = 0

rng_global = np.random.default_rng(SEED)
torch.manual_seed(SEED)
DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")
NAVY, GOLD, GREY, RED = "#0B4A8B", "#E8A817", "#9AA5B1", "#C0392B"

def _outline(vertices, n, rng):
    v = np.vstack([vertices, vertices[:1]])
    seg = np.diff(v, axis=0)
    lens = np.hypot(*seg.T)
    t = rng.uniform(0, lens.sum(), n)
    idx = np.searchsorted(np.cumsum(lens), t)
    frac = (t - np.r_[0, np.cumsum(lens)][idx]) / lens[idx]
    return v[idx] + seg[idx] * frac[:, None]

def shape_points(shape, n, rng):
    s = rng.uniform(0.8, 1.2)
    if shape == "blob":
        return rng.normal(0, 40 * s, (n, 2))
    if shape == "ring":
        a = rng.uniform(0, 2 * np.pi, n); r = 80 * s
        return np.c_[r * np.cos(a), r * np.sin(a)]
    if shape == "arc":
        span = rng.uniform(0.5, 1.4) * np.pi
        a = rng.uniform(0, span, n); r = 90 * s
        return np.c_[r * np.cos(a), r * np.sin(a)]
    if shape == "ellipse":
        a = rng.uniform(0, 2 * np.pi, n)
        return np.c_[110 * s * np.cos(a), 55 * s * np.sin(a)]
    if shape == "dumbbell":
        side = rng.integers(0, 3, n)
        p = rng.normal(0, 25 * s, (n, 2))
        p[side == 0, 0] -= 70 * s; p[side == 1, 0] += 70 * s
        p[side == 2] = np.c_[rng.uniform(-70, 70, (side == 2).sum()) * s, rng.normal(0, 8, (side == 2).sum())]
        return p
    if shape == "filament":
        steps = rng.normal(0, 0.25, 40).cumsum()
        path = np.c_[np.cos(steps), np.sin(steps)].cumsum(0) * 7 * s
        path -= path.mean(0)
        return path[rng.integers(0, len(path), n)]
    if shape == "lattice":
        g = (np.arange(3) - 1) * 60 * s
        nodes = np.array([(x, y) for x in g for y in g])
        return nodes[rng.integers(0, 9, n)] + rng.normal(0, 8, (n, 2))
    if shape == "spiral":
        t = rng.uniform(0.6, 3 * np.pi, n); r = 12 * s * t
        return np.c_[r * np.cos(t), r * np.sin(t)]
    if shape == "star":
        ang = np.arange(10) * np.pi / 5
        rad = np.where(np.arange(10) % 2 == 0, 110, 45) * s
        return _outline(np.c_[rad * np.cos(ang), rad * np.sin(ang)], n, rng)
    if shape == "triangle":
        ang = np.arange(3) * 2 * np.pi / 3 + np.pi / 2
        return _outline(np.c_[100 * s * np.cos(ang), 100 * s * np.sin(ang)], n, rng)
    if shape == "cross":
        arm = rng.integers(0, 2, n); L = rng.uniform(-100, 100, n) * s
        return np.where(arm[:, None] == 0, np.c_[L, np.zeros(n)], np.c_[np.zeros(n), L])
    if shape == "square":
        h = 75 * s
        return _outline(np.array([[-h, -h], [h, -h], [h, h], [-h, h]]), n, rng)
    raise ValueError(shape)

def make_field(shape, rng):
    n_cl = rng.integers(*CLUSTERS, endpoint=True)
    centres = []
    while len(centres) < n_cl:
        c = rng.uniform(400, FIELD_NM - 400, 2)
        if all(np.hypot(*(c - o)) > 500 for o in centres):
            centres.append(c)
    sig = []
    for c in centres:
        p = shape_points(shape, rng.integers(*PTS_PER_CLUSTER, endpoint=True), rng)
        th = rng.uniform(0, 2 * np.pi)
        rot = np.array([[np.cos(th), -np.sin(th)], [np.sin(th), np.cos(th)]])
        sig.append(p @ rot.T + c + rng.normal(0, JITTER_NM, p.shape))
    sig = np.vstack(sig)
    frac = rng.uniform(*SIGNAL_FRAC)
    n_bg = int(len(sig) * (1 - frac) / frac)
    bg = rng.uniform(0, FIELD_NM, (n_bg, 2))
    df = pd.DataFrame(np.vstack([sig, bg]), columns=["x", "y"])
    df["label"] = np.r_[np.ones(len(sig), int), np.zeros(n_bg, int)]
    df["shape"] = shape
    return df.sample(frac=1, random_state=int(rng.integers(1e9))).reset_index(drop=True)

def metrics(truth, pred):
    tp = int(((truth == 1) & (pred == 1)).sum()); fn = int(((truth == 1) & (pred == 0)).sum())
    tn = int(((truth == 0) & (pred == 0)).sum()); fp = int(((truth == 0) & (pred == 1)).sum())
    return dict(
        n_points=len(truth), true_signal=tp + fn, true_background=tn + fp,
        signal_retention_pct=100 * tp / max(tp + fn, 1),
        background_removal_pct=100 * tn / max(tn + fp, 1),
        background_in_kept_pct=100 * fp / max(tp + fp, 1),
        precision=precision_score(truth, pred, zero_division=0),
        f1=f1_score(truth, pred, zero_division=0),
    )

def plot_shape(shape, df, pred, m, path):
    xy = df[["x", "y"]].to_numpy(); t = df["label"].to_numpy()
    tp, fn = (t == 1) & (pred == 1), (t == 1) & (pred == 0)
    tn, fp = (t == 0) & (pred == 0), (t == 0) & (pred == 1)

    sig = xy[t == 1]
    cnt = NearestNeighbors(radius=1000).fit(sig).radius_neighbors(sig, return_distance=False)
    c = sig[np.argmax([len(i) for i in cnt])]
    win = (c[0] - 1000, c[0] + 1000, c[1] - 1000, c[1] + 1000)

    fig, axs = plt.subplots(2, 4, figsize=(18, 9.4))
    for row, (zoom, s) in enumerate([(False, 1.5), (True, 9)]):
        a = axs[row]
        a[0].scatter(*xy[t == 0].T, s=s, c=GREY, label="background")
        a[0].scatter(*xy[t == 1].T, s=s, c=NAVY, label="cluster")
        a[0].set_title("Ground truth")
        a[1].scatter(*xy[pred == 1].T, s=s, c=NAVY)
        a[1].set_title(f"Kept as signal ({(pred == 1).sum()})")
        a[2].scatter(*xy[pred == 0].T, s=s, c=GREY)
        a[2].set_title(f"Removed as background ({(pred == 0).sum()})")
        a[3].scatter(*xy[tp | tn].T, s=s, c="#DDDDDD", label="correct")
        a[3].scatter(*xy[fn].T, s=s * 2, c=RED, label=f"cluster lost ({fn.sum()})")
        a[3].scatter(*xy[fp].T, s=s * 2, c=GOLD, label=f"background kept ({fp.sum()})")
        a[3].set_title("Errors")
        for ax in a:
            ax.set_aspect("equal"); ax.set_xticks([]); ax.set_yticks([])
            if zoom:
                ax.set_xlim(win[0], win[1]); ax.set_ylim(win[2], win[3])
                ax.add_artist(plt.Line2D([win[0] + 100, win[0] + 600], [win[2] + 100] * 2, c="k", lw=3))
            else:
                ax.set_xlim(0, FIELD_NM); ax.set_ylim(0, FIELD_NM)
        if zoom:
            a[0].set_ylabel("Zoom (2 x 2 um, bar = 500 nm)", fontsize=11)
            a[3].legend(loc="upper right", fontsize=8, markerscale=1.5)
        else:
            a[0].set_ylabel("Full field (10 x 10 um)", fontsize=11)
            a[0].legend(loc="upper right", fontsize=8, markerscale=4)
            for ax in a: ax.add_patch(plt.Rectangle((win[0], win[2]), 2000, 2000, fill=False, ec="k", lw=1))
    fig.suptitle(f"{shape}  |  signal retained {m['signal_retention_pct']:.1f}%  |  "
                 f"background removed {m['background_removal_pct']:.1f}%  |  F1 {m['f1']:.3f}",
                 fontsize=14, fontweight="bold")
    plt.tight_layout(); fig.savefig(path, dpi=150); plt.close(fig)

def plot_templates(path):
    fig, axs = plt.subplots(2, 6, figsize=(15, 5.4))
    r = np.random.default_rng(1)
    for ax, s in zip(axs.flat, SHAPES):
        p = shape_points(s, 300, r) + r.normal(0, JITTER_NM, (300, 2))
        ax.scatter(*p.T, s=4, c=NAVY)
        ax.set_title(s)
        ax.set_xlim(-160, 160); ax.set_ylim(-160, 160); ax.set_aspect("equal")
        ax.set_xticks([]); ax.set_yticks([])
    fig.suptitle("Cluster shapes generated (300 localizations each, 320 x 320 nm window)", fontweight="bold")
    plt.tight_layout(); fig.savefig(path, dpi=150); plt.close(fig)

def plot_summary(summ, path):
    fig, ax = plt.subplots(figsize=(13, 5))
    x = np.arange(len(summ)); w = 0.38
    b1 = ax.bar(x - w / 2, summ.signal_retention_pct, w, color=NAVY, label="Cluster signal retained (%)")
    b2 = ax.bar(x + w / 2, summ.background_removal_pct, w, color=GREY, label="Background removed (%)")
    ax.bar_label(b1, fmt="%.0f", fontsize=8); ax.bar_label(b2, fmt="%.0f", fontsize=8)
    ax.set_xticks(x, list(summ.index))
    ax.set_ylim(0, 110); ax.set_ylabel("%"); ax.legend(loc="lower left"); ax.grid(axis="y", alpha=0.3)
    ax.set_title(f"BGAT on synthetic clusters: mean of {FIELDS_PER_SHAPE} fields per shape", fontweight="bold")
    plt.tight_layout(); fig.savefig(path, dpi=150); plt.close(fig)

def main():
    os.makedirs(os.path.join(OUT_DIR, "fields"), exist_ok=True)
    os.makedirs(os.path.join(OUT_DIR, "figures"), exist_ok=True)
    model = load_model(MODEL_PATH, "multishape")
    plot_templates(os.path.join(OUT_DIR, "figures", "00_shape_templates.png"))

    rows = []
    for shape in SHAPES:
        best = None
        for i in range(FIELDS_PER_SHAPE):
            df = make_field(shape, rng_global)
            p_mean, unc = mc_predict(model, build_graph(df[["x", "y"]].to_numpy(float)))
            pred = (p_mean >= THRESH).astype(int)
            m = metrics(df["label"].to_numpy(), pred)
            rows.append(dict(shape=shape, field=i, **m))
            out = df.assign(mean_prob=p_mean, uncertainty=unc, predicted=pred)
            out.to_csv(os.path.join(OUT_DIR, "fields", f"{shape}_field{i:02d}.csv"), index=False)
            print(f"{shape:<9} field {i}: n={m['n_points']:5d}  signal kept {m['signal_retention_pct']:5.1f}%  "
                  f"bg removed {m['background_removal_pct']:5.1f}%  F1 {m['f1']:.3f}")
            if i == 0:
                best = (df, pred, m)
        plot_shape(shape, *best, os.path.join(OUT_DIR, "figures", f"shape_{shape}.png"))

    res = pd.DataFrame(rows)
    res.to_csv(os.path.join(OUT_DIR, "per_field_results.csv"), index=False)
    summ = res.groupby("shape", sort=False)[["signal_retention_pct", "background_removal_pct",
                                             "background_in_kept_pct", "precision", "f1"]].mean()
    summ.to_csv(os.path.join(OUT_DIR, "per_shape_summary.csv"))
    plot_summary(summ, os.path.join(OUT_DIR, "figures", "01_summary.png"))
    print("\n=== Per-shape summary (mean over fields) ===\n", summ.round(3).to_string())
    print(f"\nSaved fields, figures and CSVs to {OUT_DIR}")

if __name__ == "__main__":
    main()
