# tda-shape-classification

Topological data analysis project: recognising shapes from point clouds with persistent homology.

## Install

With uv: `uv sync`. With pip: `python -m pip install .` or install the packages listed in `pyproject.toml`.

Run everything from the main folder.

## Main scripts

| Command | What it does |
|---|---|
| `python src/make_datasets.py` | makes the train / validation / test clouds (26 shapes, 500 points) |
| `python src/run_pipeline.py --method radial --inner curves` | trains and tests one classifier (`--task shape` or `homology`) |
| `python src/tune.py --method radial` | looks for the best settings |
| `python src/compare_features.py` | one table with all methods, without and with ball removal |
| `python src/test_ball_dictionary.py` | shape dictionary: recognises shapes without training (10,000 points) |
| `python src/provided_dataset.py "examples 2.jld2"` | Betti numbers of the 5 provided clouds, with Z2 and Z3 |
| `python src/compare_rips_alpha.py` | Rips against alpha on 199 shape versions |
| `python src/stress_test.py` | where the Rips rule works and where it fails |
| `python src/ball_plot.py`, `compare_plot.py`, `stress_plot.py`, `plot_shapes.py` | pictures |

Tables are saved in `stress_results/`, pictures in `shape_plots/`.

## How it works

1. `sampler.py` makes the point clouds.
2. `betti_alpha.py` builds the alpha complex, computes persistence and counts the long bars.
3. `ball_dictionary.py` removes a growing ball from the centre. The way the Betti numbers change tells which shape it is.
4. `features.py` turns persistence diagrams into numbers for a classifier (also with ball removal).

The Julia version of the first method is in `persistence.jl`, `shape_sampling.jl` and `cross_test.jl`.
