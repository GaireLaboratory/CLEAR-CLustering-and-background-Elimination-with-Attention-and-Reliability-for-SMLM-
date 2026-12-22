"""Fig. 4: background localizations beside a cluster give most of their attention to background neighbours.

The attention shown is that of the second graph attention layer (one head) of the "multishape" model,
measured on the 72 shipped test fields with dropout off. For each localization the weights of its 16 nearest
neighbours are rescaled to sum to 100%; the graph also holds reverse links and self-links, reported
separately as "all links".

Cases: background localizations with 9-15 cluster members among their 16 neighbours.
Example in A and C, chosen by rule: among correctly removed cases with 5 background and 11 cluster
neighbours, the one whose background share is closest to the median.
"""
import glob
import os
import numpy as np
import pandas as pd
import torch
import torch.nn.functional as F
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.patheffects as pe
from matplotlib.patches import Patch
from config import DATA, RESULTS, WEIGHTS
from bgat import load_model, build_graph, DEVICE

FIELDS = os.path.join(DATA, "synthetic_test_fields")
OUT = os.path.join(RESULTS, "attention_figure"); os.makedirs(OUT, exist_ok=True)
K = 16
N_CLUSTER = 11
BG, CL, LINK, FOCAL, INK = "#111111", "#E3000F", "#1B2A9F", "#F5A300", "#222222"

plt.rcParams.update({"font.family": "sans-serif", "font.sans-serif": ["Arial", "DejaVu Sans"], "font.size": 12,
                     "axes.linewidth": 1.1, "pdf.fonttype": 42, "savefig.facecolor": "white",
                     "mathtext.fontset": "dejavusans"})


def field_attention(model, path):
    """Neighbours (n, 16), second-layer weights on them, and the background share of all incoming links."""
    df = pd.read_csv(path)
    y, n = df.label.to_numpy(), len(df)
    g = build_graph(df[["x", "y"]].to_numpy(float)).to(DEVICE)
    nb = g.edge_index[1, :n * K].cpu().numpy().reshape(n, K)
    with torch.no_grad():
        h = F.elu(model.norm1(model.gat1(g.x, g.edge_index)))
        _, (e, a) = model.gat2(h, g.edge_index, return_attention_weights=True)
    e, a = e.cpu().numpy(), a.mean(1).cpu().numpy()
    # edges n*K .. 2*n*K run neighbour -> localization, in the order of nb; a mutual pair is linked twice
    assert (e[0][n * K:2 * n * K].reshape(n, K) == nb).all()
    mutual = (nb[nb] == np.arange(n)[:, None, None]).any(2)
    w = a[n * K:2 * n * K].reshape(n, K) * (1 + mutual)
    from_bg = (e[0] != e[1]) & (y[e[0]] == 0)
    return df, nb, w / w.sum(1, keepdims=True), np.bincount(e[1][from_bg], a[from_bg], n)


def measure(model):
    rows = []
    for path in sorted(glob.glob(os.path.join(FIELDS, "*.csv"))):
        df, nb, w, all_bg = field_attention(model, path)
        y = df.label.to_numpy()
        bg = y[nb] == 0
        n_cl = K - bg.sum(1)
        s = np.where((y == 0) & (n_cl >= 9) & (n_cl <= 15))[0]
        rows.append(pd.DataFrame({
            "field": os.path.basename(path), "node": s, "cluster_neighbours": n_cl[s],
            "background_share": (w * bg).sum(1)[s], "equal_weighting": bg.mean(1)[s],
            "strongest_is_background": bg[np.arange(len(y)), w.argmax(1)][s],
            "background_share_all_links": all_bg[s], "predicted": df.predicted.to_numpy()[s]}))
    return pd.concat(rows, ignore_index=True)


def pick(t):
    q = t[(t.cluster_neighbours == N_CLUSTER) & (t.predicted == 0)]
    return q.loc[(q.background_share - q.background_share.median()).abs().idxmin()]


def main():
    model = load_model(WEIGHTS, "multishape").eval()
    t = measure(model)
    t.to_csv(os.path.join(OUT, "fig04_all_cases.csv"), index=False)
    ex = pick(t)
    df, nb, w, _ = field_attention(model, os.path.join(FIELDS, ex.field))
    xy, y, i = df[["x", "y"]].to_numpy(), df.label.to_numpy(), int(ex.node)
    nb, w = nb[i], w[i] * 100
    isc = y[nb] == 1

    fig = plt.figure(figsize=(13.2, 4.3))
    gs = fig.add_gridspec(1, 3, width_ratios=[1, 0.95, 1.25], wspace=0.3, left=0.02, right=0.99, top=0.9, bottom=0.16)

    ax = axA = fig.add_subplot(gs[0])
    pts = np.r_[xy[nb], xy[[i]]]
    mid, r = (pts.min(0) + pts.max(0)) / 2, max(np.ptp(pts, 0).max() / 2 * 1.2, 150)
    rest = (np.abs(xy - mid) <= r).all(1); rest[nb] = False; rest[i] = False
    ax.scatter(*xy[rest & (y == 0)].T, s=12, c=BG, alpha=0.3, lw=0)
    ax.scatter(*xy[rest & (y == 1)].T, s=12, c=CL, alpha=0.35, lw=0)
    for k in np.argsort(w):
        f = w[k] / w.max()
        ax.plot(*np.c_[xy[i], xy[nb[k]]], color=LINK, lw=0.8 + 10 * f, alpha=0.2 + 0.8 * f, solid_capstyle="butt", zorder=2)
    ax.scatter(*xy[nb[~isc]].T, s=48, c=BG, lw=0, zorder=3)
    ax.scatter(*xy[nb[isc]].T, s=48, c=CL, lw=0, zorder=3)
    ax.scatter(*xy[i], s=190, c=FOCAL, edgecolors=INK, linewidths=1.4, zorder=4)
    ax.annotate("$i$", xy[i], xytext=(-17, -2), textcoords="offset points", fontsize=17, ha="center", va="center", zorder=5)
    x0, y0 = mid - 0.9 * r
    ax.plot([x0, x0 + 100], [y0, y0], color="black", lw=4, solid_capstyle="butt", zorder=6)
    ax.text(x0 + 50, y0 + 0.04 * r, "100 nm", ha="center", va="bottom", zorder=6,
            path_effects=[pe.withStroke(linewidth=4, foreground="white")])
    ax.set(xlim=(mid[0] - r, mid[0] + r), ylim=(mid[1] - r, mid[1] + r), aspect="equal", xticks=[], yticks=[])

    ax = axB = fig.add_subplot(gs[1])
    q = t.groupby("cluster_neighbours").background_share.quantile([.25, .5, .75]).unstack() * 100
    x = q.index.to_numpy()
    ax.fill_between(x, q[.25], q[.75], color=LINK, alpha=0.18, lw=0, label="middle half of cases")
    ax.plot(x, q[.5], color=LINK, lw=2.4, marker="o", ms=6, label="median")
    ax.plot(x, (K - x) / K * 100, color=INK, lw=1.4, ls="--", label="equal weighting")
    ax.set(ylim=(0, 105), xticks=x, xlabel="cluster members among 16 neighbours",
           ylabel="attention on background\nneighbours (%)")
    ax.legend(frameon=False, loc="upper right", bbox_to_anchor=(1.06, 1.04), fontsize=10.5)
    ax.spines[["top", "right"]].set_visible(False)

    ax = axC = fig.add_subplot(gs[2])
    o = np.argsort(-w)
    ax.bar(np.arange(K), w[o], width=0.68, color=[CL if c else BG for c in isc[o]])
    ax.axhline(100 / K, color=INK, lw=1.2, ls="--")
    ax.text(K - 0.5, 100 / K + w.max() * 0.015, "equal weighting", ha="right", va="bottom", fontsize=10.5)
    ax.set(xticks=[], xlim=(-0.7, K - 0.3), ylim=(0, w.max() * 1.1), xlabel="16 neighbours of $i$, ranked",
           ylabel=r"attention $\alpha_{ij}$ (%)")
    ax.legend(handles=[Patch(color=BG, label=f"background neighbour ({(~isc).sum()}, total {w[~isc].sum():.0f}%)"),
                       Patch(color=CL, label=f"cluster neighbour ({isc.sum()}, total {w[isc].sum():.0f}%)")],
              frameon=False, loc="upper right")
    ax.spines[["top", "right"]].set_visible(False)

    for ax, letter in ((axA, "A"), (axB, "B"), (axC, "C")):
        b = ax.get_position()
        fig.text(b.x0 - (0.012 if ax is axA else 0.05), 0.925, letter, fontsize=18, fontweight="bold", va="bottom")
    out = os.path.join(OUT, "Fig04_attention")
    fig.savefig(out + ".png", dpi=400); fig.savefig(out + ".pdf")

    print(f"{len(t)} background localizations beside a cluster, {t.field.nunique()} fields")
    print(f"attention on background neighbours: {t.background_share.mean():.1%} (equal weighting {t.equal_weighting.mean():.1%})")
    print(f"above equal weighting: {(t.background_share > t.equal_weighting).mean():.1%}; over half: {(t.background_share > .5).mean():.1%}")
    print(f"strongest neighbour is background: {t.strongest_is_background.mean():.1%}; all links: {t.background_share_all_links.mean():.1%}")
    print(f"correctly removed: {(t.predicted == 0).mean():.1%}")
    e = t[t.cluster_neighbours == N_CLUSTER]
    print(f"with 5 background and 11 cluster neighbours: mean {e.background_share.mean():.1%} of {len(e)}")
    print(f"example: {ex.field}, row {i}, background share {ex.background_share:.1%}")
    print(out + ".png")


if __name__ == "__main__":
    main()
