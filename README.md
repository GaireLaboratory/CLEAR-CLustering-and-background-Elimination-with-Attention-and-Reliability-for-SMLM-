# CLEAR: Clustering and Background Elimination with Attention and Reliability for Single-Molecule Localization Microscopy

Code and data for CLEAR. Its core is BGAT, a Bayesian graph attention network. BGAT labels every single-molecule localization as cluster signal or background. Each localization is a node in a 16-nearest-neighbour graph. A two-layer graph attention network with Monte Carlo dropout (50 passes) gives a probability and an uncertainty for every localization.

> Osagie Okhuegbe, Sayed Waliullah Oli, Sunil Gaire. *CLEAR: Clustering and Background Elimination with Attention and Reliability for Single-Molecule Localization Microscopy*. [Preprint server], 2026. DOI: [to be added]

```
bgat.py              the BGAT code: model, graph, prediction, training, DNA-PAINT simulator
bgat.pth             trained weights: all four BGAT models in one file
figures/scripts/     scripts that make the figures in the paper
figures/images/      the figures (PNG and PDF)
data/                training, validation and test data, and the GATTA-PAINT 80R localizations
```

## Installation

```bash
pip install -r requirements.txt
```

Tested with Python 3.13, PyTorch 2.10 (CPU), PyTorch Geometric 2.7, scikit-learn 1.7, SciPy 1.16, pandas 2.3, NumPy 2.3 and Matplotlib 3.10. A GPU is not needed.

## Using BGAT

**Your own localizations** (a CSV file with `x` and `y` in nm):

```bash
python bgat.py predict --input my_locs.csv --model multishape
```

The output CSV adds `mean_prob`, `uncertainty`, `confidence` (the certainty 1 − u/0.5) and `final_label` (1 = signal, 0 = background) to every localization. Two further files, `*_signal.csv` and `*_background.csv`, hold the retained and the removed localizations. `was_resolved` is 1 where `--vote` decided the label. The vote is optional: it was not used for the results in the paper, and it lowers F1 on the synthetic test fields.

`--clusters` adds a `cluster` column (0 = none) from strong attention links between signal localizations. This is exploratory: it gives the correct number of clusters in 3 of the 72 synthetic test fields, against 69 for DBSCAN, which the paper uses.

**ThunderSTORM output**, as used for GATTA-PAINT 80R:

```bash
python bgat.py predict --input gatta80R_raw.csv --drift --tile --threshold 0.85 --sigma-qc 50 250
```

`--drift` applies cross-correlation drift correction. `--tile` runs the model on overlapping tiles of about 3,000 localizations, with a 300 nm halo. `--sigma-qc` also removes fits with σ outside 50–250 nm.

**Labelled fields** (F1, ARI and number of clusters; this checks the synthetic results in the paper):

```bash
python bgat.py evaluate --data data/synthetic_test_fields
```

As in the paper, the labels come from the 0.51 cut-off alone, and clusters are counted with DBSCAN (ε = 100 nm, at least 10 localizations). `--vote` adds the neighbour vote. `--output` saves the values of every field.

## Trained models

`bgat.pth` holds four models. Choose one with `--model`:

| `--model` | Features | Used for | Training |
|---|---|---|---|
| `base` | 5 | starting point | `python bgat.py train --stage base` |
| `multishape` | 5 | synthetic morphologies (default for `evaluate`) | `python bgat.py train --stage multishape` |
| `dnapaint` | 5 | starting point | `python bgat.py train --stage dnapaint` |
| `count` | 6 | GATTA-PAINT 80R (default for `predict`) | `python bgat.py train --stage count` |

Each stage starts from the model in the row above it, read from `bgat.pth` (`--weights`), and uses the data in `data/`. The trained model is added to `results/bgat_retrained.pth` (`--out`), so the shipped `bgat.pth` is never overwritten. To retrain the whole chain from your own weights, pass `--weights results/bgat_retrained.pth` from the second stage on. The sixth feature is the number of localizations within 50 nm.

In Python:

```python
from bgat import load_model, build_graph, mc_predict
model = load_model(name="count")
p_mean, uncertainty = mc_predict(model, build_graph(xy_nm, n_features=6))
```

## Reproducing the figures

Run from `figures/scripts/`. Outputs go to `results/` (set `BGAT_RESULTS` to change this). The figures as they appear in the paper are in `figures/images/`; the file names keep the script numbers, and the table gives the figure numbers used in the paper.

| Figure | Content | Script |
|---|---|---|
| Fig. 1 | CLEAR workflow | schematic, no script |
| Fig. 2 | The eight steps of CLEAR | schematic, no script |
| Fig. 3 | Graph construction | schematic, no script |
| Fig. 4 | Second-layer attention of background localizations beside clusters | `fig04_attention.py` |
| Fig. 5 | Monte Carlo dropout | schematic, no script |
| Fig. 6 | Uncertainty-aware decision | schematic, no script |
| Figs. 7–10, Table 1 | Twelve synthetic morphologies | `fig07_morphologies.py` |
| Fig. 11 | Cut-off selection on GATTA-PAINT 80R | `fig08_cutoff_selection.py` |
| Fig. 12 | Clustering at each cut-off | `fig09_clustering.py` |
| Fig. 13 | Raw, ThunderSTORM and CLEAR renders | `fig13_renders.py` (same data and rendering; the panel in the paper was made outside this repository) |
| Fig. 14 | Line profiles | `fig11_line_profiles.py` |

**Synthetic morphologies:**

```bash
python fig07_table1_test_fields.py   # optional: simulates the 72 test fields again and re-runs BGAT on them
python fig07_morphologies.py         # Figs. 7-10 and Table 1, from the fields and predictions in data/synthetic_test_fields/
python fig04_attention.py            # Fig. 4, from all 72 test fields; takes a few minutes
```

**GATTA-PAINT 80R:**

```bash
python gatta80R_split.py             # signal/background split, from the BGAT run used in the paper
python fig08_cutoff_selection.py
python fig09_clustering.py           # DBSCAN (ε = 40 nm, at least 10 localizations) at each cut-off
python fig11_line_profiles.py
python fig13_renders.py
```

These give the numbers in the paper exactly, and Figs. 11, 12 and 14 pixel for pixel. The probabilities of the paper's BGAT run are in `data/gatta80R/gatta80R_bgat_predictions.csv`. To run BGAT yourself instead:

```bash
python ../../bgat.py predict --input ../../data/gatta80R/gatta80R_raw.csv --drift --tile \
       --output ../../results/gatta80R_v2/stage1_points.csv
python gatta80R_split.py --rerun     # then the other scripts as above
```

Monte Carlo dropout is random, so a new run differs slightly (for example, 2,809 rather than 2,788 localizations retained in the region of Fig. 13).

`gatta80R_common.py`, `gatta80R_metrics.py`, `gatta80R_frc.py` and `gatta80R_clusters.py` are shared helpers used by these scripts.

## Input format

Each field is a CSV with columns `x` and `y` in nm. Labelled fields also have a `label` column (1 = signal, 0 = background). ThunderSTORM tables (`x [nm]`, `y [nm]`, `frame`, `sigma [nm]`, …) are detected automatically.

## License

MIT, see `LICENSE`.
