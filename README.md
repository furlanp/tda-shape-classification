# tda-shape-classification

Topological data analysis project: recognising shapes from point clouds with persistent homology.

## Install

With uv: `uv sync`. With pip: `python -m pip install .` or install the packages listed in `pyproject.toml`.

Run everything from the main folder.

## Main scripts

| Command | What it does |
|---|---|
| `python src/make_datasets.py` | makes the train / validation / test clouds (26 shapes, 500 points, change with `--n_points`) |
| `python src/compare_methods.py --params params.json` | compares all methods and classifiers on the clouds in `datasets/`, with chosen settings, and draws a heatmap |
| `python src/compare_sizes.py --sizes 500 1000 2500` | the same comparison for several numbers of points, plus the dictionary and the Betti rule |
| `python src/test_rotation.py` | are rotated, moved and resized shapes still recognised? (step 4 of the brief) |
| `python src/test_unseen_shapes.py` | homology of a shape that was left out of training, and a control for ball removal |
| `python src/single_scale.py` | Betti numbers of the 5 provided clouds, read at one scale: all 5 are recognised |
| `python src/report_figures.py` | figures of the report, saved in `shape_plots/report/` |
| `python src/compare_filtrations.py` | Rips against alpha inside the classifiers, on small clouds |
| `python src/run_pipeline.py --method stats --classifier rf` | one method with one classifier, with pictures of the mistakes (`--task shape` or `homology`) |
| `python src/tune.py --method radial` | looks for the best settings |
| `python src/test_ball_dictionary.py` | shape dictionary alone, on rotated clouds with 10,000 points |
| `python src/provided_dataset.py examples.jld2` | Betti numbers of the 5 provided clouds with the Rips rule, Z2 and Z3 (step 5 of the brief) |
| `python src/q5_analysis.py` | detailed analysis of the 5 provided clouds as a PDF: diagrams, curves, images, ball removal (about 8 minutes) |
| `python src/compare_rips_alpha.py` | Rips against alpha on 199 shape versions |
| `python src/stress_test.py` | where the Rips rule works and where it fails |
| `python src/ball_plot.py`, `compare_plot.py`, `stress_plot.py`, `plot_shapes.py`, `visualize_persistence_curves.py`, `visualize_persistence_images.py`, `visualize_ball_removal.py` | pictures |

Tables are saved in `stress_results/`, pictures in `shape_plots/`.

## Methods in the pipeline

`run_pipeline.py` has two choices: how a cloud becomes numbers (`--method`) and what decides from these numbers (`--classifier`).

| `--method` | Numbers made from the cloud |
|---|---|
| `d2`, `radial_hist` | distances between points / from the centre (geometry, no topology) |
| `stats`, `curves`, `silh`, `images` | statistics, Betti curves, silhouettes or images of the persistence diagrams |
| `radial --feat_args inner=stats` | the same after removing balls of growing size from the centre (`inner` = `stats`, `curves`, `silh` or `images`) |
| `stats_counts` | `stats` + number of points left after each ball |
| `betti` | the 3 Betti numbers |
| `story` | the 3 Betti numbers after each ball size |

| `--classifier` | |
|---|---|
| `rf`, `extra`, `svm`, `knn` | learn from the training clouds, work with every method |
| `betti_rule` | no training, only with `--method betti --task homology` |
| `dictionary` | no training, only with `--method story --task shape` |

To add a method, add it to `FEATURES` in `features.py` or `CLASSIFIERS` in `classifiers.py`, then to `EXTRACTORS` in `compare_methods.py` and `METHODS` in `compare_sizes.py`.

## How it works

1. `sampler.py` makes the point clouds.
2. `betti_alpha.py` builds the alpha complex, computes persistence and counts the long bars.
3. `ball_dictionary.py` removes a growing ball from the centre. The way the Betti numbers change tells which shape it is.
4. `features.py` turns persistence diagrams into numbers for a classifier (also with ball removal).

The Julia version of the first method is in `persistence.jl`, `shape_sampling.jl` and `cross_test.jl`.
