# morl-eval

Preference-Conditioned Multi-Objective Reinforcement Learning Evaluation Framework

Code for the evaluation in *Rethinking Evaluation in Preference-Conditioned MORL*. Standard metrics (hypervolume, expected utility, sparsity, cardinality) are reported together with metrics that measure how a policy responds to its preference: conditioned expected utility gap (ΔEU), cosine similarity (CS), objective-wise controllability (OCO), local sensitivity (LS) and scalarised regret against a reference preference-to-solution mapping. The repository contains only the evaluation. Training code is not included: the framework takes the returns a trained policy obtains for a set of preferences and scores them.

## Environments

| Environment | Objectives | Discount factor | Reference front |
|---|---|---|---|
| Deep Sea Treasure (`deep-sea-treasure-v0`) | 2 | 0.99 | exact (10 solutions) |
| Minecart (`minecart-v0`) | 3 | 0.98 | heuristic (20 solutions) |
| Fruit-Tree Navigation (`fruit-tree-v0`) | 6 | 0.99 | exact (64 solutions) |

The discount factor is part of the protocol: it changes which solutions are optimal for which preference, so the evaluation, the reference and the reported returns must all use the same value.

## Installation

```bash
pip install -r requirements.txt
```

Python 3.10+ is recommended. `pymoo` must be pinned to **0.6.2**: the evaluation preference sets come from `equally_spaced_weights`, and other versions can produce a different set of weights. Environments come from `mo-gymnasium`.

## Input format

For each environment and method, one CSV of per-preference results, with one row per evaluated preference and training seed:

| Column | Meaning |
|---|---|
| `run_id` | evaluation run identifier |
| `training_seed` | training seed (1–5) |
| `w0`, `w1`, ... | preference weights, one per objective |
| `r0`, `r1`, ... | discounted return obtained for that preference, one per objective |

DST files use `t` (the treasure weight, `w0`) with `r0`, `r1`. If a seed has several runs, only the last one is used.

Expected locations (from the folder you run the scripts in):

```
results/deep-sea-treasure-v0/pref_line_{d3po,gpi,envelope}_clean.csv
results/minecart-v0/pref_simplex_{d3po,gpi,envelope}_clean.csv
results/fruit-tree-v0/pref_ftn_{d3po,gpi,envelope}_clean.csv
```

The evaluation preference sets (1,000 preferences per environment) are in `preferences/` as `.npy` files. To regenerate them, call `equally_spaced_weights` from `pymoo` (version 0.6.2).

## Computing the metrics

`compute_metrics.py` computes the standard metrics and the responsiveness metrics, both raw and scaled between the best fixed solution and the reference (Appendix A.1 of the paper):

```bash
python compute_metrics.py --algo d3po --env_id minecart-v0 --gamma 0.98 --exp_note clean --cd_tol 0.02
```

| Option | Meaning |
|---|---|
| `--algo` | `d3po`, `gpi` or `envelope` |
| `--env_id` | `deep-sea-treasure-v0`, `minecart-v0` or `fruit-tree-v0` |
| `--gamma` | discount factor of the environment (see the table above) |
| `--exp_note` | suffix of the input file (`clean`) |
| `--cd_tol` | Minecart only: returns closer than this in the normalised return space are merged when computing cardinality (0.02) |

## Reproducing the figures

| Script | Produces | Reads |
|---|---|---|
| `plot_2d_fronts.py` | DST fronts (Figure S2) | DST files |
| `plot_3d_fronts.py` | Minecart fronts (Figure S3) | Minecart files |
| `plot_line.py` | DST preference lines and regret | DST files, passed as `--gpi --envelope --d3po` plus `--target_gamma` |
| `plot_dst_partition.py` | DST partition strips, match and supported intervals (Figures S4–S6) | DST files |
| `plot_simplex.py` | Minecart simplex, partition and regret figures (Figures 2, S8, S9) | Minecart files |
| `plot_6d_regret.py` | FTN regret CDF, dominant-objective breakdown and partition confusion (Figure S1) | FTN files |

Shared plotting settings (method colours and labels) are in `plot_utils.py`. Each script prints the files it saves.

Example:

```bash
python plot_line.py --gpi results/deep-sea-treasure-v0/pref_line_gpi_clean.csv \
                    --envelope results/deep-sea-treasure-v0/pref_line_envelope_clean.csv \
                    --d3po results/deep-sea-treasure-v0/pref_line_d3po_clean.csv \
                    --target_gamma 0.99
```

## Using the framework on your own method

1. Evaluate your policy on the preference set of the environment and save a CSV in the format above (discounted returns).
2. Name it like the existing files (`pref_<...>_<algo>_clean.csv`) or add your method to the `ALGOS` table at the top of the script you want to run.
3. Run `compute_metrics.py` and the plotting scripts.

## Licence

See `LICENSE`.

## Citation

If you use this framework, please cite:

```bibtex
@article{morleval,
  title   = {Rethinking Evaluation in Preference-Conditioned {MORL}},
  author  = {Anonymous},
  journal = {arXiv preprint arXiv:XXXX.XXXXX},
  year    = {2026}
}
```