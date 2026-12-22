import os
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.colors import PowerNorm
from scipy.ndimage import gaussian_filter1d
from scipy.signal import find_peaks
from gatta80R_split import IJ_CSV, ZX, ZY, ZOOM_NM, BLUR_NM, in_box, render
from gatta80R_common import RED_HOT, SR_PCT, SR_GAMMA, INK, MUTED, bar, finish, load
from config import DATA, RESULTS, WEIGHTS

D = os.path.join(RESULTS, "gatta80R_v2"); os.makedirs(D, exist_ok=True)
RULERS = [3, 2, 19]
HALF_W, EXTEND, RULER_PAD = 20, 200, 30
METHODS = [("Raw", "#9E9E9E"), ("ImageJ final", "#E69F00"), ("BGAT signal", "#0072B2")]
SHOW = {"ImageJ final": "ThunderSTORM", "BGAT signal": "CLEAR signal"}
plt.rcParams.update({"font.family": "Arial", "font.size": 15, "xtick.labelsize": 15, "ytick.labelsize": 15, "axes.labelsize": 17, "axes.linewidth": 1.0,
                     "xtick.major.width": 1.0, "ytick.major.width": 1.0, "xtick.major.size": 5, "ytick.major.size": 5, "pdf.fonttype": 42,
                     "savefig.facecolor": "white"})

def ij_in_bgat_coords():
    df = pd.read_csv(os.path.join(D, "gatta80R_all_points.csv"), usecols=["frame", "drift_x", "drift_y"])
    d = df.groupby("frame")[["drift_x", "drift_y"]].first()
    ij = pd.read_csv(IJ_CSV).rename(columns={"x [nm]": "x", "y [nm]": "y"})
    ij["x"] -= np.interp(ij.frame, d.index, d.drift_x)
    ij["y"] -= np.interp(ij.frame, d.index, d.drift_y)
    return ij

def line_for(pts):
    m = pts.mean(0)
    _, _, vt = np.linalg.svd(pts - m, full_matrices=False)
    u = vt[0] if vt[0][0] >= 0 else -vt[0]
    t = (pts - m) @ u
    span = (EXTEND - RULER_PAD, EXTEND + np.ptp(t) + RULER_PAD)
    return m + (t.min() - EXTEND) * u, m + (t.max() + EXTEND) * u, span

def profile(d, a, b):
    u = (b - a) / np.linalg.norm(b - a); n = np.array([-u[1], u[0]])
    xy = d[["x", "y"]].to_numpy() - a
    t, w = xy @ u, xy @ n
    L = np.linalg.norm(b - a)
    h, e = np.histogram(t[(np.abs(w) <= HALF_W) & (t >= 0) & (t <= L)], bins=np.arange(0, L + 1, 1))
    return 0.5 * (e[1:] + e[:-1]), gaussian_filter1d(h.astype(float), BLUR_NM), h

def peaks(t, g, span):
    on = (t >= span[0]) & (t <= span[1])
    pk, _ = find_peaks(np.where(on, g, 0), prominence=0.2 * g[on].max(), distance=40)
    pk = pk[np.argsort(g[pk])[-3:]]; pk.sort()
    return pk, np.diff(t[pk])

def main():
    box, kept, _, _, _ = load()
    ij = ij_in_bgat_coords()
    sets = {"Raw": box, "ImageJ final": ij[in_box(ij)], "BGAT signal": kept}
    lines = [line_for(kept[kept.cluster == c][["x", "y"]].to_numpy()) for c in RULERS]
    ref = render(box)
    norm = PowerNorm(gamma=SR_GAMMA, vmin=0, vmax=np.percentile(ref[ref > 0], SR_PCT))

    fig = plt.figure(figsize=(15, 11.5))
    outer = fig.add_gridspec(2, 1, height_ratios=[1.35, 1], hspace=0.28, left=0.06, right=0.99, top=0.96, bottom=0.07)
    gs_top = outer[0].subgridspec(1, 3, wspace=0.05)
    gs_bot = outer[1].subgridspec(1, 3, wspace=0.28)
    for j, name in enumerate(["Raw", "ImageJ final", "BGAT signal"]):
        ax = fig.add_subplot(gs_top[0, j])
        ax.imshow(render(sets[name]), origin="lower", cmap=RED_HOT, norm=norm, interpolation="nearest",
                  extent=(ZX, ZX + ZOOM_NM, ZY, ZY + ZOOM_NM))
        for k, (a, b, _) in enumerate(lines):
            ax.plot([a[0], b[0]], [a[1], b[1]], color="#00E5FF", lw=1.8)
            ax.text(b[0] + 25, b[1] + 25, str(k + 1), color="#00E5FF", fontsize=19, fontweight="bold")
        finish(ax); bar(ax, "white"); ax.texts[-1].set_fontsize(16)
        ax.text(0, 1.03, SHOW.get(name, name), transform=ax.transAxes, fontsize=19, va="bottom")
        if j == 0:
            ax.text(-0.04, 1.03, "a", transform=ax.transAxes, fontsize=24, fontweight="bold", va="bottom", ha="right")

    rows, bot_axes = [], []
    for k, (a, b, span) in enumerate(lines):
        ax = fig.add_subplot(gs_bot[0, k]); bot_axes.append(ax)
        res = {}
        for name, col in METHODS:
            t, g, h = profile(sets[name], a, b)
            on = (t >= span[0]) & (t <= span[1])
            res[name] = (h[on].sum(), h[~on].sum())
            pk, sep = peaks(t, g, span)
            if name == "Raw":
                ax.plot(t, g, color="#444444", lw=1.5, ls=(0, (3, 1.5)), label="Raw", zorder=4)
            else:
                ax.plot(t, g, color=col, lw=2.6 if name == "BGAT signal" else 2.0, label=SHOW.get(name, name), zorder=3 if name == "BGAT signal" else 2)
            if name == "BGAT signal":
                top = g.max() * 1.1
                for i in range(len(pk) - 1):
                    ax.annotate("", (t[pk[i]], top), (t[pk[i + 1]], top), arrowprops=dict(arrowstyle="<->", color=INK, lw=1.1, mutation_scale=14))
                    ax.text((t[pk[i]] + t[pk[i + 1]]) / 2, top * 1.02, f"{sep[i]:.0f}", ha="center", va="bottom", fontsize=17)
            rows.append(dict(ruler=k + 1, method=name, spacing_nm=" / ".join(f"{v:.0f}" for v in sep),
                             ruler_locs=int(res[name][0]), flank_locs=int(res[name][1])))
        raw_on = res["Raw"][0]
        note = "\n".join(f"{SHOW.get(n, n)}: ruler {100 * on_ / raw_on:.0f}% of raw, flanks {int(off)}" for n, (on_, off) in res.items() if n != "Raw")
        note = f"Raw: flanks {int(res['Raw'][1])}\n" + note
        ax.set_ylim(0, ax.get_ylim()[1] * 1.2); ax.set_xlim(0, t[-1])
        ax.spines[["top", "right"]].set_visible(False)
        ax.set_xlabel("distance along line (nm)")
        if k == 0:
            ax.set_ylabel("localizations per nm\n(smoothed)")
            ax.text(-0.3, 1.06, "b", transform=ax.transAxes, fontsize=24, fontweight="bold", va="bottom")
        ax.text(1.0, 1.0, f"line {k + 1}", transform=ax.transAxes, ha="right", va="top", fontsize=18, fontweight="bold")

    h, l = ax.get_legend_handles_labels()
    p0, p2 = bot_axes[0].get_position(), bot_axes[2].get_position()
    fig.legend(h, l, loc="lower center", bbox_to_anchor=((p0.x0 + p2.x1) / 2, p0.y1 + 0.015), ncol=3, frameon=False,
               fontsize=17, handlelength=2.6, columnspacing=3)
    out = os.path.join(D, "Fig11_line_profiles")
    fig.savefig(out + ".png", dpi=300, bbox_inches="tight"); fig.savefig(out + ".pdf", bbox_inches="tight")
    pd.DataFrame(rows).to_csv(os.path.join(D, "line_profiles.csv"), index=False)
    print(pd.DataFrame(rows).to_string(index=False))
    print(out + ".png")

if __name__ == "__main__":
    main()
