import os
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.patheffects as pe
from gatta80R_split import ZX, ZY, ZOOM_NM
from gatta80R_common import NOISE_C, INK, MUTED, cluster_colours, bar, finish
from fig11_line_profiles import ij_in_bgat_coords
from gatta80R_clusters import CHOSEN_C, analyse
from config import DATA, RESULTS, WEIGHTS

D = os.path.join(RESULTS, "gatta80R_v2"); os.makedirs(D, exist_ok=True)
plt.rcParams.update({"font.family": "Arial", "pdf.fonttype": 42, "savefig.facecolor": "white"})

def big_bar(ax):
    x0, y0 = ZX + 0.06 * ZOOM_NM, ZY + 0.06 * ZOOM_NM
    ax.plot([x0, x0 + 500], [y0, y0], color=INK, lw=3.5, solid_capstyle="butt", zorder=5)
    ax.text(x0 + 250, y0 + 0.03 * ZOOM_NM, "500 nm", ha="center", va="bottom", fontsize=15, color=INK,
            zorder=5, path_effects=[pe.withStroke(linewidth=3, foreground="white")])

def main():
    df = pd.read_csv(os.path.join(D, "gatta80R_all_points.csv"))
    cols = [("Raw", df)] + [(f"p ≥ {c:.2f}", df[(df.fit_qc_pass == 1) & (df.mean_prob >= c)]) for c in (0.50, 0.70, 0.85, 0.95)]
    cols.append(("ThunderSTORM", ij_in_bgat_coords()))

    fig, axs = plt.subplots(2, 3, figsize=(13.5, 9.6), gridspec_kw=dict(wspace=0.06, hspace=0.16))
    fig.subplots_adjust(left=0.01, right=0.99, top=0.95, bottom=0.04)
    for j, (ax, (name, d)) in enumerate(zip(axs.flat, cols)):
        xy, lab, kinds, _ = analyse(d)
        nz = lab < 0
        ax.scatter(xy[nz, 0], xy[nz, 1], s=4, c=NOISE_C, linewidths=0, rasterized=True)
        colours = cluster_colours(xy, lab)
        ax.scatter(xy[~nz, 0], xy[~nz, 1], s=6, c=[colours[l] for l in lab[~nz]], linewidths=0, rasterized=True)
        ax.set_xlim(ZX, ZX + ZOOM_NM); ax.set_ylim(ZY, ZY + ZOOM_NM)
        finish(ax)
        if j == 0:
            big_bar(ax)
        chosen = name == "p ≥ 0.85"
        if chosen:
            for sp in ax.spines.values():
                sp.set_color(CHOSEN_C); sp.set_linewidth(2.5)
        ax.text(0, 1.015, name + ("  (chosen)" if chosen else ""), transform=ax.transAxes, fontsize=17, va="bottom",
                fontweight="bold" if chosen else "normal", color=CHOSEN_C if chosen else INK)
        ax.text(1, 1.015, f"{sum(kinds.values())} clusters", transform=ax.transAxes, fontsize=14, va="bottom",
                ha="right", color=MUTED)
    out = os.path.join(D, "Fig09_clustering")
    fig.savefig(out + ".png", dpi=300, bbox_inches="tight"); fig.savefig(out + ".pdf", bbox_inches="tight")
    print(out + ".png")

if __name__ == "__main__":
    main()
