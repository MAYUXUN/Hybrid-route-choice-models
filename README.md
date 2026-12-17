# Incorporating Graph Neural Networks into Route Choice Models

This repository contains the code and trained models for **Res-RL** and **ResDGCN-RL**. For details of the proposed models, please refer to:

Ma, Y., & Seo, T. (2025). Incorporating graph neural network into route choice model. *arXiv preprint arXiv:2503.02315*. https://arxiv.org/abs/2503.02315
## Quick start

With Python and PyTorch installed, run the toy example from the repository root. It compares route choice probabilities before and after a link removal and requires no taxi data.

```bash
cd attrl
python toy_example.py
```

## San Francisco case study

From `attrl/`, run `python setup_data.py` once to merge the travel-time and speed files and prepare the holdout folders. This step requires NumPy.

- [Model implementation](attrl/rcm.py) · [Training](attrl/train.py) · [Evaluation](attrl/evaluate.py)
- [Trained models](attrl/runs/) · [Tables and figures](attrl/results/paper_s3/)

## Trained models

The trained models are available in [`attrl/runs/`](attrl/runs/). Each model directory contains the checkpoint with the best validation performance (`best.pt`).

### Main experiments (`city_neatfix5b/`)

| Directory | Model or experiment |
|---|---|
| `rl` | Recursive Logit (RL) |
| `rlls` | Link Size Recursive Logit (RL-LS) |
| `nrl_e6` | Nested Recursive Logit (NRL) |
| `resrl_lam0.01` | Res-RL ($M=2$, $\lambda=0.01$) |
| `resdgcn_lam0.01` | ResDGCN-RL ($M=2$, $\lambda=0.01$) |
| `resrl_lam*`, `resdgcn_lam*` | Sensitivity analysis of the penalty coefficient $\lambda$ |
| `resrl_m*`, `resdgcn_m*` | Sensitivity analysis of model depth $M$ |
| `resrl`, `resdgcn` | Two-layer models without regularization ($M=2$, $\lambda=0$) |
| `randadj` | ResDGCN-RL with three randomly generated adjacency matrices (`best1.pt`, `best2.pt`, and `best3.pt`) |

For the sensitivity analysis of $\lambda$, $M$ is fixed at 2 and $\lambda \in \{0.01, 0.4, 0.8, 1.2, 1.6, 2\}$.
For the sensitivity analysis of model depth, $\lambda$ is fixed at 0 and $M \in \{1, 2, 3, 4, 5\}$.

### Holdout experiments

| Directory | Experiment |
|---|---|
| `city_neatfix5b_th` | Temporal holdout |
| `city_neatfix5b_dh42` | Destination holdout |

Both directories contain trained RL, Res-RL, and ResDGCN-RL models.

## Data sources

- **Taxi trajectories.** Michal Piorkowski, Natasa Sarafijanovic-Djukic, and Matthias Grossglauser, [CRAWDAD epfl/mobility](https://doi.org/10.15783/C7J010) (Cabspotting, 2009), [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/). The GPS traces were map-matched, filtered, and converted into link sequences. Travel times and speeds were estimated from the matched trips.
- **Road network.** © [OpenStreetMap contributors](https://www.openstreetmap.org/copyright), [ODbL 1.0](https://opendatacommons.org/licenses/odbl/1-0/). The network was simplified for taxi route choice modeling.
