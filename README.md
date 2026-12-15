# Hybrid route choice models

Code, processed data, trained models and results for the paper
**"Incorporating Graph Neural Networks into Route Choice Models"**.

Two hybrid route choice models extend the link-based recursive logit (RL) model with a residual component:

- **Res-RL**: residual layers `h^m = h^{m-1} + [log 2 - softplus(h^{m-1} θ_m)] ⊙ A`. These layers can only capture the cross-effects among the exits of the same intersection.
- **ResDGCN-RL**: the same layers, but with `S h^{m-1} θ_m`, where `S = α Z_F + β Z_Sin + γ Z_Sout`. The `Z` matrices are the first-order and second-order proximity matrices of the link graph, as in DGCN. Each layer propagates cross-effects one step further over the network.
  - α, β and γ are nonnegative and constrained to `α + β + γ = 3`. They are parametrised as `3·softmax(l_α, l_β, 0)`.
  - Without this constraint, `(cα, cβ, cγ, θ/c)` gives the same likelihood, so the scale of θ would not be identified.

The baselines are RL, RL with link size (RL-LS) and the nested RL (NRL). All models are estimated by maximum likelihood on map-matched taxi trajectories in San Francisco. The penalty `λ Σ_m ||θ_m||_F` is added to the loss of the hybrid models.

## Repository layout

```
attrl/                      models, training, evaluation, tables and figures
  rcm.py                    RL, Res-RL, ResDGCN-RL (sparse implementation for the city network)
  train.py                  training of RL / Res-RL / ResDGCN-RL   (--abg-sum3: alpha + beta + gamma = 3)
  train_baseline.py         RL-LS and NRL
  evaluate.py, eval_baseline.py, ed_eval.py, jsd_grouped.py, path_overlap.py, step_logp.py   test-set metrics
  param_se.py               standard errors (inverse Hessian; alpha, beta, gamma by the delta method)
  toy_example.py            Section 4 (mechanism demonstration), Tables 3 and 4
  rescale_abg_sum3.py       exact rescaling of lambda = 0 models to alpha + beta + gamma = 3
  build_paper_s3.sh         rebuilds all tables and figures of Section 5 from the runs
  setup_data.py             run once after cloning (joins the feature file, fills the holdout folders)
  data_city_neatfix5b/      processed data: network (net.npz, links.csv), trajectories (trajs.npz),
                            time-dependent link travel time and speed (feats_part*.npz), LINE embedding
  data_city_neatfix5b_th/   temporal holdout split (trajs.npz)
  data_city_neatfix5b_dh42/ destination holdout split (trajs.npz)
  runs/<network>/<run>/     trained models: best.pt, run_args.json (training arguments), history.jsonl,
                            test-set evaluation (eval_test.json, eval_ed_test.json, per-trip NLL)
  results/                  tables (.tex) and figures (.jpg) of the paper, standard errors (param_se/)
roadnet/                    construction of the route choice network from OpenStreetMap
  data/sf_drive_car_neatfix5b.gpkg   network geometry (nodes, edges), used by the map figures
mapmatch/                   map matching of the taxi GPS traces
traveltime/                 estimation of time-dependent link travel times
```

## Data

The raw GPS traces are the Cabspotting data set (Piorkowski et al., 2009, CRAWDAD `epfl/mobility`). They are not
redistributed here; please obtain them from CRAWDAD. This repository contains the processed data used in the paper:

- the route choice network built from OpenStreetMap (© OpenStreetMap contributors, ODbL);
- the map-matched trajectories of 14 weekdays, split into 8 days for training, 3 for validation and 3 for test;
- the temporal and destination holdout splits;
- the time-dependent link travel times and speeds.

The processing pipeline is `attrl/run_neatkd_pipeline.py --variant fix5b`. It runs the scripts in `roadnet/`, `mapmatch/` and `traveltime/`, and then `attrl/prepare_data.py`.

## Setup

Python 3.9 with `torch` (CPU), `numpy`, `scipy`, `pandas`, `matplotlib`, `threadpoolctl`, `nltk` (BLEU).
The maps additionally need `geopandas`, `shapely`, `pyproj` and `PIL`. The network construction additionally needs `osmnx`, `networkx`, `numba` and `neatnet` (Python 3.12).

```
cd attrl
python setup_data.py
```

## Reproducing the results

Each `runs/<network>/<run>/run_args.json` lists the exact training arguments of the model in that folder. For example, the main ResDGCN-RL model (M = 2, λ = 0.01):

```
python train.py --name city_neatfix5b/s3_resdgcn_lam0.01 --model resdgcn --abg-sum3 --data data_city_neatfix5b \
    --res-m 2 --lambda-ei 0.01 --lr-sys 1e-4 --lr-theta 3e-4 --epochs 50 --patience 5 \
    --init-from runs/city_neatfix5b/rl/best.pt
python evaluate.py --runs city_neatfix5b/s3_resdgcn_lam0.01 --split 2
python ed_eval.py --runs city_neatfix5b/s3_resdgcn_lam0.01
python param_se.py --runs city_neatfix5b/s3_resdgcn_lam0.01 --frac 0.5 --out results/param_se/fix5b/s3_resdgcn_lam0.01.csv
```

Run `bash build_paper_s3.sh` from `attrl/` to regenerate all tables and figures of Section 5 into `results/paper_s3/` (set `PY=...` if the interpreter is not `python`). The map figures download basemap tiles (OpenStreetMap, Esri) on the first run.

**Toy example (Section 4).** `python toy_example.py --iters 10000 --outdir results/toy_example` regenerates Tables 3
and 4 (α + β + γ = 3; `--free-abg` for unconstrained α, β, γ -> `results/toy_example_free/`).

Run names: `s3_` = ResDGCN-RL with α + β + γ = 3; `lam<λ>` = penalty coefficient; `_m<M>` = number of residual
layers (default M = 2); `resrl` / `s3_resdgcn` without `lam` = λ = 0.
The λ = 0 ResDGCN-RL models (`s3_resdgcn`, `s3_resdgcn_m*`) were trained without the constraint. They were then rescaled exactly to α + β + γ = 3 (`rescale_abg_sum3.py`): with λ = 0 the likelihood is unchanged by this rescaling, so their test NLL is identical to before.

## Paper items

| Paper | File (in `attrl/results/`) |
|---|---|
| Tables 3, 4 (toy example) | `toy_example/table_toy_estimates.tex`, `toy_example/table_toy_probabilities.tex` |
| Table 5 (estimates and performance) | `paper_s3/table_5_3.tex` |
| Table 6 (NLL by trip length) | `paper_s3/table_length_quartiles.tex` |
| Figures 11, 12 (cross-effects at one intersection) | `paper_s3/theta_junction_map_fix5b_s3.jpg`, `paper_s3/theta_submatrix_fix5b_main_s3.jpg` |
| Tables 7, 8 (penalty coefficient) | `paper_s3/table_lambda_resrl.tex`, `paper_s3/table_lambda_resdgcn.tex` |
| Figure 13 (model depth, λ = 0) | `paper_s3/layers_lam0_avg.jpg` |
| Figure 14 (expected link flows) | `paper_s3/flow_*_s12161_d8817_s3.jpg` |
| Figure 15, Table 9 (two routes) | `paper_s3/path_s12161_d8817_s3.jpg`, `paper_s3/table_route_utility.tex` |
| Table 10, Tables E.14, E.15 (holdouts) | `paper_s3/table_holdout.tex`, `paper_s3/table_param_th.tex`, `paper_s3/table_param_dh.tex` |
