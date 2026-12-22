"""Fig. 13: raw, ThunderSTORM and CLEAR renders of the 2x2 um region (10 nm pixels, 4.8 nm Gaussian, gamma 0.6).

Run gatta80R_split.py first. The figure in the paper was assembled outside this repository; this script draws the
same three renders from the same data, with the same rendering settings as Figs. 11 and 14. The dashed box marks
the region discussed in the text and was placed by eye.
"""
import os
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.colors import PowerNorm
from matplotlib.patches import Rectangle
from gatta80R_split import ZX, ZY, ZOOM_NM, in_box, render
from gatta80R_common import RED_HOT, SR_PCT, SR_GAMMA, bar, finish, load
from fig11_line_profiles import ij_in_bgat_coords
from config import RESULTS

D = os.path.join(RESULTS, "gatta80R_v2"); os.makedirs(D, exist_ok=True)
BOX = (ZX + 320, ZY + 240, 660, 660)  # x, y, width, height in nm


def main():
    box, kept, _, _, _ = load()
    ij = ij_in_bgat_coords()
    sets = (("Raw", box), ("ThunderSTORM", ij[in_box(ij)]), ("CLEAR", kept))
    ref = render(box)
    norm = PowerNorm(gamma=SR_GAMMA, vmin=0, vmax=np.percentile(ref[ref > 0], SR_PCT))
    fig, axes = plt.subplots(1, 3, figsize=(11.6, 4.15))
    for ax, (name, d) in zip(axes, sets):
        ax.imshow(render(d), origin="lower", cmap=RED_HOT, norm=norm, interpolation="nearest",
                  extent=(ZX, ZX + ZOOM_NM, ZY, ZY + ZOOM_NM))
        if name != "Raw":
            ax.add_patch(Rectangle(BOX[:2], *BOX[2:], fill=False, ec="#F2B701", lw=1.6, ls=(0, (5, 3))))
        bar(ax, "white")
        finish(ax)
        ax.set_title(name, fontsize=14)
        print(f"{name}: {len(d):,} localizations")
    fig.tight_layout()
    out = os.path.join(D, "Fig13_renders")
    fig.savefig(out + ".png", dpi=300); fig.savefig(out + ".pdf")
    print(out + ".png")


if __name__ == "__main__":
    main()
