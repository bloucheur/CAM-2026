# Graph-Regularized Riemannian Trust-Region Matrix Completion

This repository contains a minimal, self-contained Julia implementation of the
**Météo-France temperature imputation experiment** based on the algorithms for
Graph-Regularized Riemannian Trust-Region Matrix Completion (GR-RTRMC) proposed
in the paper

B. Loucheur, P.-A. Absil, and M. Journée. Graph-Regularized Low-Rank Matrix Completion by Variable Projection.

The matrix is *stations × time*; missing temperature entries are recovered by
GR-RTRMC and compared against the baselines **IDW, PCA, LMaFiT, SoftImpute, and
RTRMC** under two missingness scenarios: **Block** (contiguous time gaps at
selected stations) and **Spread** (entries removed uniformly at random).

## Installation and examples

Download or clone this repository and access the folder. Instantiate the
project environment:

```bash
julia --project=. -e 'using Pkg; Pkg.instantiate()'
```

R with the `ggplot2` package is required for the overlay plot (RCall).

Convert the Météo-France CSV to Arrow (one-off, partitioned by year). Edit the
source paths at the top of `scripts/ingest.jl` to point at
`meteofrance_nw_data.csv` and `meteofrance_nw_metadata.csv`
(temperature recorded every 6 minutes across the north-west France station
network, 2018):

```bash
julia --project=. scripts/ingest.jl
```

Run the imputation comparison across all methods and both scenarios:

```bash
julia --project=. scripts/experiment.jl
```

`scripts/experiment.jl` writes `results/table.csv` (RMSE in °C and runtime per
method, for both scenarios) and `results/overlay.pdf` (truth vs. each method
inside a masked gap).

## Layout

```
src/        vendored imputation algorithms, graph builders, Arrow I/O, masks, RCall plotting
scripts/    ingest.jl (CSV -> Arrow), experiment.jl (run + table + plot)
data/       generated Arrow dataset
results/    generated table.csv + maps
```
