import os
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.patheffects as pe
from matplotlib.colors import LinearSegmentedColormap, PowerNorm
from sklearn.cluster import DBSCAN
from scipy.spatial import cKDTree
from gatta80R_split import ZX, ZY, ZOOM_NM, PIX_NM, BLUR_NM, in_box, render
from config import DATA, RESULTS, WEIGHTS

D = os.path.join(RESULTS, "gatta80R_v2"); os.makedirs(D, exist_ok=True)
PANEL_DIR = os.path.join(D, "figure_panels")
EPS_NM, MIN_PTS, MARGIN = 40, 10, 200
SR_PCT, SR_GAMMA = 97, 0.6
OKABE_ITO = ["#0072B2", "#E69F00", "#009E73", "#CC79A7", "#D55E00", "#56B4E9"]
RAW_C, BG_C, NOISE_C, INK, MUTED = "#4D4D4D", "#A6A6A6", "#7F7F7F", "#1A1A1A", "#666666"
RED_HOT = LinearSegmentedColormap.from_list(
    "red_hot", [(0, "#000000"), (0.25, "#5A0000"), (0.5, "#C00000"), (0.72, "#FF2A00"), (0.88, "#FF9A00"),
                (1, "#FFF4D6")])
plt.rcParams.update({"font.family": "Arial", "font.size": 8, "axes.linewidth": 0.6, "axes.edgecolor": INK,
                     "text.color": INK, "pdf.fonttype": 42, "savefig.facecolor": "white"})

def cluster_colours(xy, labels):
    ids = [c for c in np.unique(labels) if c >= 0]
    cent = np.array([xy[labels == c].mean(0) for c in ids])
    near = cKDTree(cent).query_ball_point(cent, 500)
    col, count = {}, dict.fromkeys(OKABE_ITO, 0)
    for i in np.lexsort((cent[:, 0], -cent[:, 1])):
        used = {col.get(ids[j]) for j in near[i]}
        free = [c for c in OKABE_ITO if c not in used] or OKABE_ITO
        col[ids[i]] = min(free, key=lambda c: (count[c], OKABE_ITO.index(c)))
        count[col[ids[i]]] += 1
    return col

def bar(ax, colour):
    x0, y0 = ZX + 0.06 * ZOOM_NM, ZY + 0.06 * ZOOM_NM
    ax.plot([x0, x0 + 500], [y0, y0], color=colour, lw=2.2, solid_capstyle="butt")
    halo = "black" if colour == "white" else "white"
    ax.text(x0 + 250, y0 + 0.025 * ZOOM_NM, "500 nm", ha="center", va="bottom", fontsize=8, color=colour,
            path_effects=[pe.withStroke(linewidth=2.2, foreground=halo)])

def tag(ax, letter, title, note):
    if letter:
        ax.text(-0.01, 1.03, letter, transform=ax.transAxes, fontsize=12, fontweight="bold", va="bottom", ha="right")
    ax.text(0, 1.03, title, transform=ax.transAxes, fontsize=9.5, va="bottom")
    if note:
        ax.text(0, -0.025, note, transform=ax.transAxes, fontsize=7.5, color=MUTED, va="top")

def finish(ax):
    ax.set_xlim(ZX, ZX + ZOOM_NM); ax.set_ylim(ZY, ZY + ZOOM_NM)
    ax.set_aspect("equal"); ax.set_xticks([]); ax.set_yticks([])
    for s in ax.spines.values():
        s.set_color("#BFBFBF")

def load():
    df = pd.read_csv(os.path.join(D, "gatta80R_all_points.csv"))
    wide = df[(df.x.between(ZX - MARGIN, ZX + ZOOM_NM + MARGIN)) & (df.y.between(ZY - MARGIN, ZY + ZOOM_NM + MARGIN))]
    kept_w = wide[wide.final_label == 1]
    lab_w = DBSCAN(eps=EPS_NM, min_samples=MIN_PTS).fit_predict(kept_w[["x", "y"]])
    colours = cluster_colours(kept_w[["x", "y"]].to_numpy(), lab_w)
    kept_w = kept_w.assign(cluster=lab_w)
    box = df[in_box(df)]
    kept = kept_w[in_box(kept_w)]
    bg = box[box.final_label == 0]
    ref = render(box)
    norm = PowerNorm(gamma=SR_GAMMA, vmin=0, vmax=np.percentile(ref[ref > 0], SR_PCT))
    return box, kept, bg, colours, norm

def panels(box, kept, bg, colours, norm):
    n_cl = len(set(kept.cluster[kept.cluster >= 0]))

    def raw(ax):
        ax.scatter(box.x, box.y, s=1.2, c=RAW_C, linewidths=0, rasterized=True)

    def signal(ax):
        nz = kept.cluster < 0
        ax.scatter(kept.x[nz], kept.y[nz], s=1.2, c=NOISE_C, linewidths=0, rasterized=True)
        ax.scatter(kept.x[~nz], kept.y[~nz], s=1.6, c=[colours[l] for l in kept.cluster[~nz]], linewidths=0,
                   rasterized=True)

    def background(ax):
        ax.scatter(bg.x, bg.y, s=1.2, c=BG_C, linewidths=0, rasterized=True)

    def sr(s):
        def draw(ax):
            return ax.imshow(render(s), origin="lower", cmap=RED_HOT, norm=norm, interpolation="nearest",
                             extent=(ZX, ZX + ZOOM_NM, ZY, ZY + ZOOM_NM))
        return draw

    return {
        "a_raw_localizations": ("a", "Raw localizations", f"n = {len(box):,}", raw, INK),
        "b_bgat_signal_clusters": ("b", "BGAT signal", f"n = {len(kept):,} · {n_cl} clusters", signal, INK),
        "c_background_removed": ("c", "Background removed", f"n = {len(bg):,} ({100 * len(bg) / len(box):.0f}%)",
                                 background, INK),
        "d_raw_super_resolution": ("d", "Raw, rendered", "", sr(box), "white"),
        "e_bgat_signal_super_resolution": ("e", "BGAT signal, rendered", "", sr(kept), "white"),
        "f_background_super_resolution": ("f", "Background, rendered", "", sr(bg), "white"),
    }

def colorbar(fig, im, ax):
    fig.canvas.draw()
    p = ax.get_position()
    cax = fig.add_axes([p.x1 + 0.008, p.y0, 0.012 * 7.2 / fig.get_figwidth(), p.height])
    cb = fig.colorbar(im, cax=cax, ticks=[0, im.norm.vmax])
    cb.ax.set_yticklabels(["0", "max"]); cb.outline.set_linewidth(0.4); cb.ax.tick_params(length=2, labelsize=7)
    cb.set_label("localization density", fontsize=7.5, labelpad=-6)

def main():
    box, kept, bg, colours, norm = load()
    spec = panels(box, kept, bg, colours, norm)

    fig, axs = plt.subplots(2, 3, figsize=(7.2, 5.3), gridspec_kw=dict(wspace=0.08, hspace=0.2))
    im = None
    for ax, (letter, title, note, draw, bar_c) in zip(axs.ravel(), spec.values()):
        im = draw(ax) or im
        tag(ax, letter, title, note); finish(ax); bar(ax, bar_c)
    colorbar(fig, im, axs[1, 2])
    fig.text(0.5, 0.035, f"GATTA-PAINT 80R, 2 × 2 µm region. BGAT6 (p ≥ 0.85) on drift-corrected ThunderSTORM "
             f"localizations; clusters by DBSCAN ({EPS_NM} nm, ≥ {MIN_PTS} points).\n"
             f"Renders: {PIX_NM} nm pixels, {BLUR_NM} nm Gaussian, gamma {SR_GAMMA}, identical contrast in d–f.",
             ha="center", va="top", fontsize=7, color=MUTED, linespacing=1.4)
    out = os.path.join(D, "gatta80R_bgat_v2_figure")
    fig.savefig(out + ".png", dpi=600, bbox_inches="tight"); fig.savefig(out + ".pdf", bbox_inches="tight")
    plt.close(fig)
    print(out + ".png")

    os.makedirs(PANEL_DIR, exist_ok=True)
    for name, (letter, title, note, draw, bar_c) in spec.items():
        fig, ax = plt.subplots(figsize=(3.4, 3.4))
        im = draw(ax)
        tag(ax, "", title, note); finish(ax); bar(ax, bar_c)
        if im is not None:
            colorbar(fig, im, ax)
        fig.savefig(os.path.join(PANEL_DIR, f"gatta80R_{name}.png"), dpi=600, bbox_inches="tight")
        plt.close(fig)
    print(PANEL_DIR)

if __name__ == "__main__":
    main()
