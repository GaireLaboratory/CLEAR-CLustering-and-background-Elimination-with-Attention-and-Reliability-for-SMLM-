import os
import sys
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.patheffects as pe
from matplotlib.patches import Rectangle
from scipy.ndimage import gaussian_filter
import gatta80R_metrics as M
from config import DATA, RESULTS, WEIGHTS

D = os.path.join(RESULTS, "gatta80R_v2"); os.makedirs(D, exist_ok=True)
IJ_CSV = os.path.join(DATA, "gatta80R", "gatta80R_postprocessed.csv")
RAW_CSV = os.path.join(DATA, "gatta80R", "gatta80R_raw.csv")
PRED_CSV = os.path.join(DATA, "gatta80R", "gatta80R_bgat_predictions.csv")  # the BGAT run used in the paper
CUT, SIG_LO, SIG_HI = 0.85, 50, 250
ZX, ZY, ZOOM_NM, PIX_NM, BLUR_NM = 9_500, 3_500, 2_000, 10, 4.8
INK, GREY, RED, BLUE, IJ_GREY = "#1A1A1A", "#555555", "#D62728", "#1F77B4", "#7F7F7F"
plt.rcParams.update({"font.family": "Arial", "font.size": 9, "axes.linewidth": 0.8, "axes.edgecolor": INK,
                     "text.color": INK, "pdf.fonttype": 42, "savefig.facecolor": "white"})

def in_box(d):
    return (d.x >= ZX) & (d.x < ZX + ZOOM_NM) & (d.y >= ZY) & (d.y < ZY + ZOOM_NM)

def render(d):
    e = (np.arange(ZX, ZX + ZOOM_NM + PIX_NM, PIX_NM), np.arange(ZY, ZY + ZOOM_NM + PIX_NM, PIX_NM))
    return gaussian_filter(np.histogram2d(d.x, d.y, bins=e)[0].T, BLUR_NM / PIX_NM)

def scale_bar(ax, x0, y0, length, label, colour, halo):
    ax.plot([x0, x0 + length], [y0, y0], color=colour, lw=2, solid_capstyle="butt", zorder=5)
    span = ax.get_ylim()[1] - ax.get_ylim()[0]
    ax.text(x0 + length / 2, y0 + 0.02 * span, label, ha="center", va="bottom", fontsize=9, color=colour,
            zorder=5, path_effects=[pe.withStroke(linewidth=2, foreground=halo)])

def header(ax, letter, title, sub):
    ax.text(-0.02, 1.13, letter, transform=ax.transAxes, fontsize=13, fontweight="bold", ha="right", va="bottom")
    ax.text(0, 1.13, title, transform=ax.transAxes, fontsize=11.5, va="bottom")
    ax.text(0, 1.015, sub, transform=ax.transAxes, fontsize=8.5, color=GREY, va="bottom", linespacing=1.35)

def main():
    if "--rerun" in sys.argv:  # your own run of: bgat.py predict ... --output results/gatta80R_v2/stage1_points.csv
        df = pd.read_csv(os.path.join(D, "stage1_points.csv"))
    else:  # the paper's run: shipped probabilities joined to the raw localizations
        df = pd.read_csv(RAW_CSV).merge(pd.read_csv(PRED_CSV), on="id", how="left", validate="1:1")
    ij = pd.read_csv(IJ_CSV).rename(columns={"x [nm]": "x", "y [nm]": "y"})
    qc = df["sigma [nm]"].between(SIG_LO, SIG_HI).to_numpy()
    model_bg = df.mean_prob.to_numpy() < CUT
    df["fit_qc_pass"] = qc.astype(int)
    df["final_label"] = (~model_bg & qc).astype(int)
    df["removed_by"] = np.where(model_bg, "BGAT", np.where(~qc, "fit_QC", ""))
    kept, removed = df[df.final_label == 1], df[df.final_label == 0]
    df.to_csv(os.path.join(D, "gatta80R_all_points.csv"), index=False)
    kept.to_csv(os.path.join(D, "gatta80R_cluster_signal.csv"), index=False)
    removed.to_csv(os.path.join(D, "gatta80R_background_removed.csv"), index=False)
    print(f"kept {len(kept):,} / {len(df):,}  removed by BGAT {model_bg.sum():,}, by fit QC only {(~model_bg & ~qc).sum():,}")

    lo = min(df.x.min(), df.y.min(), ij.x.min(), ij.y.min())
    ext = (lo, lo, max(df.x.max(), df.y.max(), ij.x.max(), ij.y.max()) - lo)
    sets = {"ImageJ postprocessed": ij, "BGAT v2 on raw": kept, "BGAT v2 removed": removed}
    rows, curves, gr = [], {}, {}
    for name, s in sets.items():
        res, q, frc = M.frc(s, ext)
        oo, _ = M.one_off(s.x.to_numpy(), s.y.to_numpy(), s.frame.to_numpy())
        curves[name] = (len(s), res, q, frc)
        gr[name] = M.pair_density(s.x.to_numpy(), s.y.to_numpy())
        rows.append(dict(method=name, n=len(s), frc_nm=round(res, 1), one_off_pct=round(100 * oo, 1),
                         ruler80_contrast=round(M.ruler_contrast(s.x, s.y), 3),
                         median_unc_nm=round(s["uncertainty_xy [nm]"].median(), 2)))
    met = pd.DataFrame(rows); met.to_csv(os.path.join(D, "metrics_vs_imagej.csv"), index=False)
    print(met.to_string(index=False))
    m_ij, m_bg = met.iloc[0], met.iloc[1]

    fig = plt.figure(figsize=(15, 8.8))
    gs = fig.add_gridspec(2, 4, wspace=0.18, hspace=0.42)
    a, b, c, d = (fig.add_subplot(gs[0, i]) for i in range(4))
    e, f, g = fig.add_subplot(gs[1, 0]), fig.add_subplot(gs[1, 1]), fig.add_subplot(gs[1, 2])
    h = fig.add_subplot(gs[1, 3])

    ijb, bk, br = ij[in_box(ij)], kept[in_box(kept)], removed[in_box(removed)]
    img_ij, img_bg = render(ijb), render(bk)
    for ax, img, letter, title, sub in (
            (a, img_ij, "a", "ImageJ (ThunderSTORM) final",
             f"merge + drift + sigma + density filter\nn = {len(ijb):,} in box"),
            (b, img_bg, "b", "BGAT v2 on raw (same box)",
             f"drift corrected, BGAT6 p ≥ {CUT}, sigma QC\nn = {len(bk):,} in box")):
        ax.imshow(img, origin="lower", cmap="hot", extent=(ZX, ZX + ZOOM_NM, ZY, ZY + ZOOM_NM),
                  vmax=np.percentile(img[img > 0], 99.5), interpolation="nearest")
        scale_bar(ax, ZX + 0.05 * ZOOM_NM, ZY + 0.05 * ZOOM_NM, 500, "500 nm", "white", "black")
        header(ax, letter, title, sub + f", {PIX_NM} nm px, {BLUR_NM} nm blur")

    c.scatter(bk.x, bk.y, s=2.5, c=INK, linewidths=0, rasterized=True)
    c.scatter(br.x, br.y, s=5, c=RED, linewidths=0, rasterized=True)
    c.set_xlim(ZX, ZX + ZOOM_NM); c.set_ylim(ZY, ZY + ZOOM_NM)
    scale_bar(c, ZX + 0.05 * ZOOM_NM, ZY + 0.05 * ZOOM_NM, 500, "500 nm", INK, "white")
    header(c, "c", "BGAT v2 split, magnified", f"black kept {len(bk):,}   red removed {len(br):,}\nper point, no density cut-off")

    d.imshow(render(br), origin="lower", cmap="hot", extent=(ZX, ZX + ZOOM_NM, ZY, ZY + ZOOM_NM),
             vmax=np.percentile(img_bg[img_bg > 0], 99.5), interpolation="nearest")
    scale_bar(d, ZX + 0.05 * ZOOM_NM, ZY + 0.05 * ZOOM_NM, 500, "500 nm", "white", "black")
    header(d, "d", "What BGAT removed (same box)", "rendered with panel b's contrast\nmostly low-precision one-off blinks")

    fov = df.x.max() - df.x.min()
    e.scatter(kept.x, kept.y, s=0.02, c=INK, linewidths=0, rasterized=True)
    e.scatter(removed.x, removed.y, s=0.15, c=RED, linewidths=0, rasterized=True)
    e.add_patch(Rectangle((ZX, ZY), ZOOM_NM, ZOOM_NM, fill=False, ec=RED, ls=(0, (2, 1.5)), lw=1))
    e.set_xlim(df.x.min(), df.x.max()); e.set_ylim(df.y.min(), df.y.max())
    scale_bar(e, df.x.min() + 0.04 * fov, df.y.min() + 0.04 * fov, 5000, "5 µm", INK, "white")
    header(e, "e", "BGAT v2 split, full field",
           f"kept {len(kept):,} of {len(df):,} raw ({100 * len(kept) / len(df):.0f}%)\nred = removed {len(removed):,}")
    for ax in (a, b, c, d, e):
        ax.set_aspect("equal"); ax.set_xticks([]); ax.set_yticks([])

    styles = {"ImageJ postprocessed": (IJ_GREY, "-"), "BGAT v2 on raw": (BLUE, "-"), "BGAT v2 removed": (RED, "--")}
    for name, (n, res, q, frc) in curves.items():
        col, ls = styles[name]
        lab = f"{name}: {res:.1f} nm" if res < 100 else f"{name}: no structure"
        f.plot(q * 1000, frc, color=col, ls=ls, lw=1.6, label=lab)
    f.axhline(1 / 7, color=GREY, lw=0.8, ls=":")
    f.text(0.6, 1 / 7 + 0.02, "1/7 threshold", fontsize=8, color=GREY, transform=f.get_yaxis_transform())
    f.set_xlim(0, 70); f.set_ylim(-0.05, 1.02); f.set_xlabel("spatial frequency (1/µm)"); f.set_ylabel("FRC")
    f.legend(frameon=False, fontsize=8, loc="upper right")
    header(f, "f", "Resolution (FRC)", "full field, halves = alternating 500-frame blocks\nlower = sharper")

    for name in ("ImageJ postprocessed", "BGAT v2 on raw"):
        rc, gv = gr[name]; m = rc > 20
        g.plot(rc[m], gv[m] / gv[(rc > 250)].mean(), color=styles[name][0], lw=1.6, label=name)
    g.axvline(80, color=GREY, lw=0.8, ls=":"); g.axvline(160, color=GREY, lw=0.8, ls=":")
    g.text(80, 1.0, " 80 nm", transform=g.get_xaxis_transform(), fontsize=8, color=GREY, va="top")
    g.text(160, 1.0, " 160 nm", transform=g.get_xaxis_transform(), fontsize=8, color=GREY, va="top")
    g.set_xlabel("pair distance (nm)"); g.set_ylabel("pair density / level at 250-300 nm")
    g.legend(frameon=False, fontsize=8, loc="center right")
    header(g, "g", "Nanoruler spacing", f"peak / dip contrast at 80 nm: ImageJ {m_ij.ruler80_contrast:.2f}, "
                                        f"BGAT v2 {m_bg.ruler80_contrast:.2f}\nhigher = cleaner rulers")

    labels = ["FRC resolution\n(nm, lower better)", "one-off blinks\n(% of points, lower better)",
              "median precision\n(nm, lower better)"]
    keys = ["frc_nm", "one_off_pct", "median_unc_nm"]
    yy = np.arange(len(keys))
    for off, row, col, name in ((-0.18, m_ij, IJ_GREY, "ImageJ"), (0.18, m_bg, BLUE, "BGAT v2")):
        vals = [row[k] for k in keys]
        h.barh(yy + off, vals, height=0.34, color=col, label=name)
        for y_, v in zip(yy + off, vals):
            h.text(v, y_, f" {v:g}", va="center", fontsize=8.5, color=INK)
    for y_, lab in zip(yy, labels):
        h.text(0, y_ - 0.42, lab.replace("\n", " "), fontsize=8.5, color=INK, va="bottom")
    h.set_yticks([]); h.set_ylim(len(keys) - 0.5, -0.9)
    h.spines["left"].set_visible(False)
    h.set_xlim(0, max(m_ij.frc_nm, m_bg.frc_nm) * 1.25)
    h.legend(frameon=False, fontsize=8, loc="lower right")
    header(h, "h", "Summary vs ImageJ", "reference-free measures, full field\none-off = site seen in ≤ 2 of 250-frame windows")
    for ax in (f, g, h):
        ax.spines[["top", "right"]].set_visible(False)

    out = os.path.join(D, "gatta80R_bgat_v2_vs_imagej")
    fig.savefig(out + ".png", dpi=300, bbox_inches="tight"); fig.savefig(out + ".pdf", bbox_inches="tight")
    print(out + ".png")

if __name__ == "__main__":
    main()
