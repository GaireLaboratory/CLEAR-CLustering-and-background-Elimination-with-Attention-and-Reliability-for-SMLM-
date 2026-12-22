import os
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.colors import PowerNorm
import gatta80R_metrics as M
from gatta80R_split import ZX, ZY, ZOOM_NM, PIX_NM, BLUR_NM, in_box, render
from gatta80R_common import RED_HOT, SR_PCT, SR_GAMMA, RAW_C, INK, MUTED, bar, tag, finish
from config import DATA, RESULTS, WEIGHTS

D = os.path.join(RESULTS, "gatta80R_v2"); os.makedirs(D, exist_ok=True)
SHOW = [0.50, 0.70, 0.85, 0.95]
CHOSEN = 0.85
CUTS = np.round(np.arange(0.30, 0.991, 0.01), 2)
KEPT_C, REM_C, J_C, GRID = "#1A1A1A", "#D62728", "#0072B2", "#E6E6E6"

def sweep(df):
    d = df[df.fit_qc_pass == 1]
    p = d.mean_prob.to_numpy()
    _, rec = M.one_off(d.x.to_numpy(), d.y.to_numpy(), d.frame.to_numpy())
    oo = rec <= 2
    rows = []
    for c in CUTS:
        rem = p < c
        rows.append(dict(cut=c, kept_pct=100 * (df.fit_qc_pass.astype(bool) & (df.mean_prob >= c)).mean(),
                         oneoff_removed_pct=100 * rem[oo].mean(), recurring_lost_pct=100 * rem[~oo].mean()))
    s = pd.DataFrame(rows)
    s["J"] = (s.oneoff_removed_pct - s.recurring_lost_pct) / 100
    edges = np.round(np.arange(0, 1.0001, 0.05), 2)
    b = np.clip(np.digitize(p, edges) - 1, 0, len(edges) - 2)
    bins = pd.DataFrame(dict(lo=edges[:-1], n=np.bincount(b, minlength=len(edges) - 1),
                             oneoff_pct=[100 * oo[b == i].mean() for i in range(len(edges) - 1)]))
    return s, bins

def style(ax):
    ax.spines[["top", "right"]].set_visible(False)
    ax.grid(axis="y", color=GRID, lw=0.5); ax.set_axisbelow(True)
    ax.tick_params(length=2, labelsize=7)

def main():
    df = pd.read_csv(os.path.join(D, "gatta80R_all_points.csv"))
    box = df[in_box(df)]
    ref = render(box)
    norm = PowerNorm(gamma=SR_GAMMA, vmin=0, vmax=np.percentile(ref[ref > 0], SR_PCT))
    s, bins = sweep(df)
    s.round(4).to_csv(os.path.join(D, "threshold_sweep.csv"), index=False)
    jmax = s.J.max(); plateau = s[s.J >= jmax - 0.01]
    at = s.set_index("cut").loc[CHOSEN]
    print(s[s.cut.isin(SHOW)].round(3).to_string(index=False))
    print(f"max J {jmax:.3f} at {s.cut[s.J.idxmax()]:.2f}; within 0.01 of max: {plateau.cut.min():.2f}-{plateau.cut.max():.2f}")

    fig = plt.figure(figsize=(9.2, 6.9))
    top = fig.add_gridspec(2, 5, left=0.06, right=0.99, top=0.95, bottom=0.44, wspace=0.06, hspace=0.12)
    cols = [("Raw", None)] + [(f"p ≥ {c:.2f}", c) for c in SHOW]
    for j, (title, c) in enumerate(cols):
        kept = box if c is None else box[(box.fit_qc_pass == 1) & (box.mean_prob >= c)]
        rem = box.drop(kept.index)
        a, b = fig.add_subplot(top[0, j]), fig.add_subplot(top[1, j])
        if c is None:
            a.scatter(box.x, box.y, s=0.8, c=RAW_C, linewidths=0, rasterized=True)
            note = f"n = {len(box):,}"
        else:
            a.scatter(kept.x, kept.y, s=0.8, c=KEPT_C, linewidths=0, rasterized=True)
            note = f"retained {len(kept):,} · removed {len(rem):,}"
        b.imshow(render(kept), origin="lower", cmap=RED_HOT, norm=norm, interpolation="nearest",
                 extent=(ZX, ZX + ZOOM_NM, ZY, ZY + ZOOM_NM))
        for ax, bc in ((a, INK), (b, "white")):
            finish(ax)
            if j == 0:
                bar(ax, bc)
            if c == CHOSEN:
                for sp in ax.spines.values():
                    sp.set_color(J_C); sp.set_linewidth(1.6)
        a.text(0, 1.03, title + ("  (chosen)" if c == CHOSEN else ""), transform=a.transAxes, fontsize=9,
               va="bottom", fontweight="bold" if c == CHOSEN else "normal", color=J_C if c == CHOSEN else INK)
        a.text(0, -0.025, note, transform=a.transAxes, fontsize=6.8, color=MUTED, va="top")
        if j == 0:
            a.text(-0.13, 1.03, "a", transform=a.transAxes, fontsize=12, fontweight="bold", va="bottom")
            a.text(-0.08, 0.5, "localizations", transform=a.transAxes, rotation=90, ha="center", va="center", fontsize=8.5)
            b.text(-0.08, 0.5, "rendered (retained)", transform=b.transAxes, rotation=90, ha="center", va="center", fontsize=8.5)

    bot = fig.add_gridspec(1, 3, left=0.06, right=0.99, top=0.35, bottom=0.08, wspace=0.32)
    k, l, m = (fig.add_subplot(bot[0, i]) for i in range(3))
    for ax in (k, l, m):
        style(ax)
        ax.axvline(CHOSEN, color=J_C, lw=0.9, ls=(0, (3, 2)))

    k.axvspan(plateau.cut.min(), plateau.cut.max(), color=J_C, alpha=0.10, lw=0)
    k.plot(s.cut, s.oneoff_removed_pct, color=KEPT_C, lw=1.6)
    k.plot(s.cut, s.recurring_lost_pct, color=REM_C, lw=1.6)
    k.plot(s.cut, 100 * s.J, color=J_C, lw=1.6)
    k.text(0.34, 61, "one-off blinks removed", fontsize=7, color=INK)
    k.text(0.45, 37, "J = removed − lost", fontsize=7, color=J_C)
    k.text(0.31, 4, "recurring sites lost", fontsize=7, color=INK)
    k.annotate(f"{at.oneoff_removed_pct:.0f}% removed\n{at.recurring_lost_pct:.0f}% lost",
               (CHOSEN, at.oneoff_removed_pct), xytext=(0.56, 88), fontsize=7, color=INK,
               arrowprops=dict(arrowstyle="-", color=MUTED, lw=0.6))
    k.set_xlim(0.3, 0.99); k.set_ylim(0, 100); k.set_xlabel("probability cut-off"); k.set_ylabel("% of points")
    tag(k, "b", "Background removed vs signal lost", "")

    l.bar(bins.lo + 0.025, bins.oneoff_pct, width=0.045, color=["#BDBDBD" if lo < CHOSEN else KEPT_C for lo in bins.lo])
    l.axhline(50, color=MUTED, lw=0.6, ls=":")
    l.text(0.01, 52, "50% one-off", fontsize=6.8, color=MUTED)
    l.text(0.80, 95, "grey = removed at 0.85\nblack = retained", fontsize=6.8, color=MUTED, ha="right", va="top")
    l.set_xlim(0, 1); l.set_ylim(0, 100); l.set_xlabel("BGAT probability"); l.set_ylabel("% one-off in slice")
    tag(l, "c", "One-off localization vs. BGAT probability", "")

    m.plot(s.cut, s.kept_pct, color=KEPT_C, lw=1.6)
    for c in SHOW:
        v = s.set_index("cut").kept_pct[c]
        m.plot(c, v, "o", ms=4.5, color=J_C if c == CHOSEN else KEPT_C, mec="white", mew=0.8)
        m.text(c - 0.015, v - 2, f"{v:.0f}%", fontsize=6.8, ha="right", va="top", color=INK)
    m.set_xlim(0.3, 0.99); m.set_ylim(40, 100); m.set_xlabel("probability cut-off"); m.set_ylabel("% of raw localizations retained")
    tag(m, "d", "Localizations retained", "")

    out = os.path.join(D, "Fig08_cutoff_selection")
    fig.savefig(out + ".png", dpi=400, bbox_inches="tight"); fig.savefig(out + ".pdf", bbox_inches="tight")
    print(out + ".png")

if __name__ == "__main__":
    main()
