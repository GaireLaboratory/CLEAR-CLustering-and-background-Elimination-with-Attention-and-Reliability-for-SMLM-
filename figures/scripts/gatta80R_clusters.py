import os
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from sklearn.cluster import DBSCAN
from gatta80R_split import ZX, ZY, ZOOM_NM
from gatta80R_common import EPS_NM, MIN_PTS, MARGIN, NOISE_C, INK, MUTED, cluster_colours, bar, finish
from fig11_line_profiles import ij_in_bgat_coords
from config import DATA, RESULTS, WEIGHTS

D = os.path.join(RESULTS, "gatta80R_v2"); os.makedirs(D, exist_ok=True)
SITE_EPS, SITE_MIN = 15, 6
ONE, TWO = 60, 130
KIND_C = {"1 site": "#009E73", "2 sites merged": "#E69F00", "3+ sites merged": "#D55E00"}
CHOSEN_C = "#0072B2"
plt.rcParams.update({"font.family": "Arial", "font.size": 9, "axes.linewidth": 0.7, "pdf.fonttype": 42,
                     "savefig.facecolor": "white"})

def wide(d):
    return d[d.x.between(ZX - MARGIN, ZX + ZOOM_NM + MARGIN) & d.y.between(ZY - MARGIN, ZY + ZOOM_NM + MARGIN)]

def inside(xy):
    return (xy[:, 0] >= ZX) & (xy[:, 0] < ZX + ZOOM_NM) & (xy[:, 1] >= ZY) & (xy[:, 1] < ZY + ZOOM_NM)

def length(p):
    return np.ptp((p - p.mean(0)) @ np.linalg.svd(p - p.mean(0), full_matrices=False)[2][0])

def analyse(d):
    xy = wide(d)[["x", "y"]].to_numpy()
    lab = DBSCAN(eps=EPS_NM, min_samples=MIN_PTS).fit_predict(xy)
    kinds = {"1 site": 0, "2 sites merged": 0, "3+ sites merged": 0}
    for l in set(lab) - {-1}:
        p = xy[lab == l]
        if not inside(p.mean(0, keepdims=True))[0]:
            continue
        L = length(p)
        kinds["1 site" if L < ONE else "2 sites merged" if L < TWO else "3+ sites merged"] += 1
    slab = DBSCAN(eps=SITE_EPS, min_samples=SITE_MIN).fit_predict(xy)
    sites = sum(inside(xy[slab == l].mean(0, keepdims=True))[0] for l in set(slab) - {-1})
    return xy, lab, kinds, sites

def main():
    df = pd.read_csv(os.path.join(D, "gatta80R_all_points.csv"))
    cols = [("Raw", df)] + [(f"p ≥ {c:.2f}", df[(df.fit_qc_pass == 1) & (df.mean_prob >= c)]) for c in (0.50, 0.70, 0.85, 0.95)]
    cols.append(("ImageJ final", ij_in_bgat_coords()))

    fig = plt.figure(figsize=(13, 5.9))
    top = fig.add_gridspec(1, 6, left=0.02, right=0.99, top=0.94, bottom=0.45, wspace=0.07)
    rows = []
    for j, (name, d) in enumerate(cols):
        xy, lab, kinds, sites = analyse(d)
        ax = fig.add_subplot(top[0, j])
        nz = lab < 0
        ax.scatter(xy[nz, 0], xy[nz, 1], s=1.0, c=NOISE_C, linewidths=0, rasterized=True)
        colours = cluster_colours(xy, lab)
        ax.scatter(xy[~nz, 0], xy[~nz, 1], s=1.6, c=[colours[l] for l in lab[~nz]], linewidths=0, rasterized=True)
        ax.set_xlim(ZX, ZX + ZOOM_NM); ax.set_ylim(ZY, ZY + ZOOM_NM)
        finish(ax)
        if j == 0:
            bar(ax, INK)
        chosen = name == "p ≥ 0.85"
        if chosen:
            for sp in ax.spines.values():
                sp.set_color(CHOSEN_C); sp.set_linewidth(1.8)
        ax.text(0, 1.03, name + ("  (chosen)" if chosen else ""), transform=ax.transAxes, fontsize=10.5, va="bottom",
                fontweight="bold" if chosen else "normal", color=CHOSEN_C if chosen else INK)
        n = sum(kinds.values())
        ax.text(0, -0.03, f"{n} clusters · {kinds['1 site']} single sites\n{sites} site-sized clusters (tight)",
                transform=ax.transAxes, fontsize=8, color=MUTED, va="top", linespacing=1.4)
        if j == 0:
            ax.text(-0.03, 1.03, "a", transform=ax.transAxes, fontsize=13, fontweight="bold", va="bottom", ha="right")
        rows.append(dict(set=name, points_in_box=int(inside(d[["x", "y"]].to_numpy()).sum()), clusters=n, **kinds,
                         site_sized_clusters=int(sites)))

    r = pd.DataFrame(rows)
    r.to_csv(os.path.join(D, "site_clusters.csv"), index=False)
    print(r.to_string(index=False))

    bot = fig.add_gridspec(1, 2, left=0.06, right=0.97, top=0.30, bottom=0.08, wspace=0.22)
    b = fig.add_subplot(bot[0, 0]); c = fig.add_subplot(bot[0, 1])
    x = np.arange(len(r)); base = np.zeros(len(r))
    for k, col in KIND_C.items():
        b.bar(x, r[k], bottom=base, color=col, width=0.62, label=k, edgecolor="white", linewidth=1)
        base += r[k].to_numpy()
    b.set_xticks(x, r.set.str.replace("  ", " "), fontsize=8.5)
    b.set_ylabel("clusters in box"); b.legend(frameon=False, fontsize=8, ncol=3, loc="upper left", bbox_to_anchor=(0, 1.2))
    b.text(-0.1, 1.12, "b", transform=b.transAxes, fontsize=13, fontweight="bold")
    c.bar(x, r.site_sized_clusters, color=["#9E9E9E"] + ["#BDBDBD"] * 2 + [CHOSEN_C, "#56B4E9", "#E69F00"], width=0.62)
    for i, v in enumerate(r.site_sized_clusters):
        c.text(i, v + 1, str(v), ha="center", va="bottom", fontsize=8.5)
    c.set_xticks(x, r.set, fontsize=8.5); c.set_ylabel("site-sized clusters")
    c.set_ylim(0, r.site_sized_clusters.max() * 1.18)
    c.text(-0.1, 1.12, "c", transform=c.transAxes, fontsize=13, fontweight="bold")
    c.text(0.0, 1.04, f"Site-sized clusters (DBSCAN {SITE_EPS} nm, ≥ {SITE_MIN} points)", transform=c.transAxes, fontsize=10)
    for ax in (b, c):
        ax.spines[["top", "right"]].set_visible(False)
        ax.grid(axis="y", color="#E6E6E6", lw=0.5); ax.set_axisbelow(True)
    fig.text(0.5, 0.0, f"a: DBSCAN eps {EPS_NM} nm, ≥ {MIN_PTS} points (as in the main figure); one colour per cluster, grey = unclustered. "
             f"b: clusters sized by length: < {ONE} nm one site, {ONE}–{TWO} nm two sites, ≥ {TWO} nm three or more. "
             "GATTA-PAINT 80R sites are 80 nm apart.", ha="center", va="bottom", fontsize=7.5, color=MUTED)
    out = os.path.join(D, "gatta80R_site_clusters")
    fig.savefig(out + ".png", dpi=300, bbox_inches="tight"); fig.savefig(out + ".pdf", bbox_inches="tight")
    print(out + ".png")

if __name__ == "__main__":
    main()
