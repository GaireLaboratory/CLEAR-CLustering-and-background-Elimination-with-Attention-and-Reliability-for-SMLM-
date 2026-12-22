import os
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.colors import ListedColormap
from matplotlib.patches import Rectangle
import matplotlib.patheffects as pe
from sklearn.neighbors import NearestNeighbors
from sklearn.cluster import DBSCAN
from config import DATA, RESULTS, WEIGHTS

HERE = os.path.join(RESULTS, "synthetic_shape_test")
FIELDS = os.path.join(DATA, "synthetic_test_fields")
OUT = os.path.join(HERE, "rows_of_three")
os.makedirs(OUT, exist_ok=True)

ORDER = ["filament", "cross", "dumbbell", "arc", "ring", "lattice",
         "ellipse", "square", "blob", "triangle", "spiral", "star"]
# The field of each morphology shown in the paper (Figs. 7-10 and Table 1).
PAPER_FIELD = {"filament": 2, "cross": 5, "dumbbell": 0, "arc": 2, "ring": 2, "lattice": 5,
               "ellipse": 4, "square": 2, "blob": 1, "triangle": 3, "spiral": 3, "star": 4}
PER_FILE = 3
DPI = 600

FIELD_NM, ZOOM_NM, CERT_MIN = 10_000, 1_600, 0.5
DB_EPS_NM, DB_MIN, TRUTH_EPS_NM = 100, 10, 120
CMAP = "viridis"
UNCLUSTERED = "#B4B4B4"
CLUSTER_COLOURS = ["#1F77B4", "#D62728", "#2CA02C", "#9467BD", "#FF7F0E", "#17BECF",
                   "#8C564B", "#E377C2", "#BCBD22", "#393B79", "#637939", "#AD494A"]

plt.rcParams.update({
    "font.family": "sans-serif", "font.sans-serif": ["Arial", "DejaVu Sans"], "font.size": 8,
    "pdf.fonttype": 42, "ps.fonttype": 42, "axes.linewidth": 0.6, "savefig.facecolor": "white",
})

def certainty(std):
    return 1.0 - np.clip(std / 0.5, 0, 1)

def zoom_centre(xy, truth):
    sig = xy[truth]
    ok = ~((sig[:, 0] > FIELD_NM * 0.55) & (sig[:, 1] > FIELD_NM * 0.55))
    ok &= (sig[:, 0] > ZOOM_NM) & (sig[:, 1] > ZOOM_NM) & (sig[:, 0] < FIELD_NM - ZOOM_NM) & (sig[:, 1] < FIELD_NM - ZOOM_NM)
    cand = sig[ok] if ok.any() else sig
    cnt = NearestNeighbors(radius=ZOOM_NM / 2).fit(sig).radius_neighbors(cand, return_distance=False)
    return cand[int(np.argmax([len(c) for c in cnt]))]

def cluster_groups(xy, kept, truth):
    lab = np.full(len(xy), -1)
    lab[kept] = DBSCAN(eps=DB_EPS_NM, min_samples=DB_MIN).fit_predict(xy[kept])
    ids = sorted(set(lab[kept]) - {-1})
    cents = np.array([xy[lab == k].mean(0) for k in ids]).reshape(-1, 2)
    colour_of, used = {}, {col: 0 for col in CLUSTER_COLOURS}
    for k, c in sorted(zip(ids, cents), key=lambda t: (t[1][1], t[1][0])):
        near = {colour_of[j] for j, cj in zip(ids, cents) if j in colour_of and np.hypot(*(c - cj)) < 3500}
        free = [col for col in CLUSTER_COLOURS if col not in near] or CLUSTER_COLOURS
        colour_of[k] = min(free, key=lambda col: used[col]); used[colour_of[k]] += 1
    colours = np.array([colour_of.get(k, UNCLUSTERED) for k in lab], dtype=object)
    n_true = len(set(DBSCAN(eps=TRUTH_EPS_NM, min_samples=5).fit_predict(xy[truth])) - {-1})
    return colours, len(ids), n_true

def load(shape):
    df = pd.read_csv(os.path.join(FIELDS, f"{shape}_field{PAPER_FIELD[shape]:02d}.csv"))
    xy = df[["x", "y"]].to_numpy()
    kept = df.predicted.to_numpy() == 1
    truth = df.label.to_numpy() == 1
    unc = df.uncertainty.to_numpy()
    colours, n_found, n_true = cluster_groups(xy, kept, truth)
    return dict(shape=shape, xy=xy, kept=kept, truth=truth, unc=unc, cert=certainty(unc),
                colours=colours, n_found=n_found, n_true=n_true,
                f1=2 * (kept & truth).sum() / (kept.sum() + truth.sum()))

def scalebar(ax, x0, y0, length, label, span, lw=2.0, fs=7, color="k"):
    ax.plot([x0, x0 + length], [y0, y0], color=color, lw=lw, solid_capstyle="butt", zorder=10)
    ax.text(x0 + length / 2, y0 + 0.025 * span, label, ha="center", va="bottom", fontsize=fs, zorder=10, color=color,
            fontweight="bold", path_effects=[pe.withStroke(linewidth=2.0, foreground="white")])

def style(ax, edge="#8A8A8A", lw=1.0):
    ax.set_xticks([]); ax.set_yticks([]); ax.set_aspect("equal")
    for sp in ax.spines.values(): sp.set_color(edge); sp.set_linewidth(lw)

def inset_bar_corner(pts, bx, by):
    z = ZOOM_NM
    corners = {
        "tr": (bx + 0.48 * z, by + 0.76 * z, (0.50, 1.0), (0.74, 1.0)),
        "tl": (bx + 0.16 * z, by + 0.76 * z, (0.0, 0.50), (0.74, 1.0)),
        "bl": (bx + 0.16 * z, by + 0.08 * z, (0.0, 0.50), (0.0, 0.26)),
        "br": (bx + 0.48 * z, by + 0.08 * z, (0.50, 1.0), (0.0, 0.26)),
    }
    u = (pts - [bx, by]) / z
    best = None
    for k, (x0, y0, rx, ry) in corners.items():
        n = np.sum((u[:, 0] >= rx[0]) & (u[:, 0] <= rx[1]) & (u[:, 1] >= ry[0]) & (u[:, 1] <= ry[1]))
        if best is None or n < best[0]: best = (n, x0, y0)
    return best[1], best[2]

def panel(fig, rect, painter, pts, zc):
    ax = fig.add_axes(rect)
    painter(ax, main=True)
    ax.set_xlim(0, FIELD_NM); ax.set_ylim(0, FIELD_NM); style(ax)
    bx, by = zc[0] - ZOOM_NM / 2, zc[1] - ZOOM_NM / 2
    ax.add_patch(Rectangle((bx, by), ZOOM_NM, ZOOM_NM, fill=False, ls=(0, (2.5, 1.5)), lw=0.9,
                           ec="#8A8A8A", zorder=9))
    scalebar(ax, 0.04 * FIELD_NM, 0.05 * FIELD_NM, 2000, "2 µm", FIELD_NM, lw=3.6, fs=18, color="#333333")
    ins = ax.inset_axes([0.60, 0.60, 0.40, 0.40])
    ins.set_facecolor("white")
    painter(ins, main=False)
    ins.set_xlim(bx, bx + ZOOM_NM); ins.set_ylim(by, by + ZOOM_NM); style(ins, "#6E6E6E", 1.2)
    x0, y0 = inset_bar_corner(pts, bx, by)
    scalebar(ins, x0, y0, 500, "500 nm", ZOOM_NM, lw=3.0, fs=15, color="#333333")

def draw_row(fig, d, letter, y0, fw, fh, W, X0, GAP):
    fx, fy = (lambda v: v / fw), (lambda v: v / fh)
    xy, kept, unc, cert, col = d["xy"], d["kept"], d["unc"], d["cert"], d["colours"]
    bg = ~kept
    zc = zoom_centre(xy, d["truth"])
    holder = {}

    def p_total(ax, main):
        ax.scatter(*xy.T, s=1.3 if main else 5, c="#000000", alpha=0.45 if main else 0.9, lw=0)

    def p_kept(ax, main):
        c = col[kept]; un = c == UNCLUSTERED
        ax.scatter(*xy[kept][un].T, s=1.0 if main else 4, c=UNCLUSTERED, alpha=0.45, lw=0)
        ax.scatter(*xy[kept][~un].T, s=1.6 if main else 6, c=list(c[~un]), alpha=0.8 if main else 0.95, lw=0)

    def p_bg(ax, main):
        o = np.argsort(-cert[bg])
        sc = ax.scatter(*xy[bg][o].T, s=1.3 if main else 6, c=cert[bg][o], cmap=CMAP, vmin=CERT_MIN, vmax=1,
                        alpha=0.45 if main else 0.95, lw=0)
        if main:
            holder["sc"] = plt.cm.ScalarMappable(cmap=CMAP, norm=plt.Normalize(CERT_MIN, 1))

    heads = [
        ("Total localizations", [f"n = {len(xy):,}   F1 = {d['f1']:.3f}", f"mean uncertainty {unc.mean():.3f}"]),
        ("Cluster signal (retained)", [f"n = {kept.sum():,}   clusters {d['n_found']} (true {d['n_true']})",
                                   f"certainty {cert[kept].mean():.3f}   uncertainty {unc[kept].mean():.3f}"]),
        ("Background (removed)", [f"n = {bg.sum():,}   mean certainty {cert[bg].mean():.3f}",
                                  f"mean uncertainty {unc[bg].mean():.3f}"]),
    ]
    pts = [xy, xy[kept], xy[bg]]
    for i, painter in enumerate([p_total, p_kept, p_bg]):
        x = X0 + i * (W + GAP)
        panel(fig, [fx(x), fy(y0), fx(W), fy(W)], painter, pts[i], zc)
        t, ls = heads[i]; ty = y0 + W + 0.07
        fig.text(fx(x), fy(ty + 0.70), t, fontsize=19, fontweight="bold", va="bottom")
        for j, l in enumerate(ls):
            fig.text(fx(x), fy(ty + 0.35 - j * 0.33), l, fontsize=17, va="bottom")

    cax = fig.add_axes([fx(X0 + 3 * W + 2 * GAP + 0.15), fy(y0 + 0.03), fx(0.17), fy(W - 0.06)])
    cb = fig.colorbar(holder["sc"], cax=cax)
    cb.set_label("MC dropout certainty", fontsize=17); cb.ax.tick_params(labelsize=16, width=1.0, length=5)
    cb.outline.set_linewidth(1.0)

    fig.text(fx(X0 - 0.16), fy(y0 + W / 2), f"{letter}   {d['shape'].capitalize()}", rotation=90,
             fontsize=23, fontweight="bold", ha="right", va="center")

def make(datas, letters, stem, dpi=DPI):
    W, GAP, X0, HDR, BOT, TOP = 4.1, 0.55, 0.8, 1.4, 0.15, 0.08
    fw = X0 + 3 * W + 2 * GAP + 1.45
    row_h = W + HDR
    fh = BOT + len(datas) * row_h + TOP
    fig = plt.figure(figsize=(fw, fh))
    for i, (d, L) in enumerate(zip(datas, letters)):
        draw_row(fig, d, L, BOT + (len(datas) - 1 - i) * row_h, fw, fh, W, X0, GAP)
    for ext in ("png", "pdf"):
        fig.savefig(os.path.join(OUT, f"{stem}.{ext}"), dpi=dpi)
    plt.close(fig)
    print("saved", stem)

def main():
    datas = [load(s) for s in ORDER]
    letters = [chr(ord("A") + i) for i in range(len(datas))]
    rows = []
    for d in datas:
        k = d["kept"]
        rows.append(dict(shape=d["shape"], n=len(k), clusters=f"{d['n_found']} / {d['n_true']}",
                         removed_pct=round(100 * (~k).mean()), f1=round(d["f1"], 3),
                         cert_kept=round(d["cert"][k].mean(), 3), cert_removed=round(d["cert"][~k].mean(), 3),
                         mean_unc=round(d["unc"].mean(), 3)))
    table = pd.DataFrame(rows)
    table.to_csv(os.path.join(HERE, "table1.csv"), index=False)
    print(table.to_string(index=False))
    for k in range(0, len(datas), PER_FILE):
        make(datas[k:k + PER_FILE], letters[k:k + PER_FILE], "Fig07_" + "".join(letters[k:k + PER_FILE]))
    make(datas, letters, "Fig07_all", dpi=300)

if __name__ == "__main__":
    main()
