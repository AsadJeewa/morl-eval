# morl-eval

Preference-Conditioned Multi-Objective Reinforcement Learning Evaluation Framework

Code for the evaluation in *Rethinking Evaluation in Preference-Conditioned MORL*. The framework evaluates Envelope, GPI-LS and D3PO using standard MORL metrics (hypervolume, expected utility, sparsity and cardinality) alongside conditioned expected utility gap (ΔEU), cosine similarity (CS), objective-wise controllability (OCO), local sensitivity (LS) and scalarised regret.

The repository includes trained checkpoints for all three methods and environments, trained-policy evaluation scripts, and the saved preference-return CSVs used for the paper. Training implementations are provided by the dependencies. The reported metrics and figures can be reproduced directly from the saved CSVs without loading checkpoints or rerunning policy evaluations. To reproduce the paper from these results, skip to [Computing the metrics](#computing-the-metrics) and [Reproducing the figures](#reproducing-the-figures).

## Environments

| Environment | Objectives | Discount factor | Reference front | HV reference point |
|---|---:|---:|---|---|
| Deep Sea Treasure (`deep-sea-treasure-v0`) | 2 | 0.99 | Exact (10 solutions) | `[0, -50]` |
| Minecart (`minecart-v0`) | 3 | 0.98 | Heuristic (20 solutions in the paper) | `[-1, -1, -200]` |
| Fruit-Tree Navigation (`fruit-tree-v0`) | 6 | 0.99 | Exact (64 solutions) | `[0, 0, 0, 0, 0, 0]` |

The discount factor affects both returns and the reference front. Use the same discount factor for the evaluated returns and the corresponding metric calculations. Hypervolume reference points are shared by the two evaluators and `compute_metrics.py` through `REFERENCE_POINTS` in `morl_eval.py`. The Minecart front is an approximate benchmark, not a guaranteed optimal front.

## Installation

Clone the repository and install the dependencies in a dedicated Python environment:

```bash
git clone https://github.com/AsadJeewa/morl-eval.git
cd morl-eval
pip install -r requirements.txt
```

The requirements pin package versions and install the forks of [MORL-Baselines](https://github.com/AsadJeewa/morl-baselines), [MO-Gymnasium](https://github.com/AsadJeewa/MO-Gymnasium) and [reward-decomposition](https://github.com/AsadJeewa/reward-decomposition) (D3PO) used by the evaluators. These Git dependencies track their default branches. The evaluation preference generator uses `pymoo==0.6.2`.

Run all commands below from the root of this repository.

## Evaluating trained policies

Two evaluation scripts accommodate the different checkpoint formats and agent implementations:

- `morl_eval.py`: Envelope and GPI-LS (MORL-Baselines).
- `d3po_eval.py`: D3PO (reward-decomposition).

Both scripts use the same preference-generation and return-aggregation protocol and output format: 1,000 preferences generated with `equally_spaced_weights` (Riesz s-energy reference directions, seed 1000) and 100 episodes per preference by default. Each policy is evaluated at the requested preference, and its mean discounted vector return is recorded. Both evaluators also compute per-seed metrics, aggregate metrics across seeds and generate preference-response plots for two- and three-objective environments.

### Checkpoints

The repository includes 45 trained checkpoints (five training runs per method for each of the three environments). They are organised as follows:

```text
checkpoints/
├── envelope/
│   └── Envelope_*.tar
├── gpi/
│   └── GPI_*.tar
└── d3po/
    └── D3PO_<environment>__<run>/
        ├── main_ppo.rl_model
        ├── hparams.json
        └── norm_stats.pkl
```

The MORL-Baselines evaluator searches for matching `.tar` files recursively under `checkpoints/`. D3PO searches for matching directories under `checkpoints/d3po/`, loads the saved PPO policy and uses the observation normalisation statistics when available. The bundled checkpoints can be used directly; no separate checkpoint download is needed. Use checkpoints from trusted sources only.

### Envelope and GPI-LS

For example, evaluate Deep Sea Treasure checkpoints:

```bash
python morl_eval.py --algo=envelope --checkpoint_pattern="Envelope_DST*" --exp_note=reproduce
python morl_eval.py --algo=gpi --checkpoint_pattern="GPI_DST*" --exp_note=reproduce
```

Change `DST` to `Minecart` or `FTN` to evaluate the other environments. The environment is inferred from the checkpoint pattern, and the discount factor is read from the saved checkpoint configuration when available (otherwise the environment-specific default is used). Do not include the `.tar` extension in `--checkpoint_pattern`.

### D3PO

```bash
python d3po_eval.py --run_pattern="D3PO_DST*" --exp_note=reproduce
python d3po_eval.py --run_pattern="D3PO_Minecart*" --exp_note=reproduce
python d3po_eval.py --run_pattern="D3PO_FTN*" --exp_note=reproduce
```

Adjust patterns to match the actual checkpoint names (matching is case-sensitive on Linux). D3PO evaluates the saved PPO policy on CPU with deterministic action selection and vectorised episodes (`MOSyncVectorEnv`), rather than selecting policies from an archive. The discount factor is read from `hparams.json` by default; the included checkpoints use the discount factors in the table above. Its `--gamma`, `--max_episode_steps` (default 1000), `--env_id` and `--mine_config` options can be used to specify evaluation settings explicitly. Ensure the environment configuration, episode limit and discount factor match the experiment being reproduced.

Both evaluators accept `--num_eval_weights` and `--num_eval_episodes` to reduce evaluation cost for a smoke test:

```bash
python morl_eval.py --algo=envelope --checkpoint_pattern="Envelope_DST*" --num_eval_weights=10 --num_eval_episodes=2 --exp_note=test
python d3po_eval.py --run_pattern="D3PO_DST*" --num_eval_weights=10 --num_eval_episodes=2 --exp_note=test
```

Use a separate `--exp_note` such as `reproduce` or `test` to avoid appending to the supplied paper results.

## Preference-return CSVs

Each row represents the mean discounted return obtained for one preference and training seed.

| Column | Meaning |
|---|---|
| `run_id` | Evaluation run identifier |
| `training_seed` | Training seed |
| `algo` | `envelope`, `gpi` or `d3po` |
| `w0`, `w1`, ... | Preference weights |
| `r0`, `r1`, ... | Discounted vector return |
| `t`, `s` | Preference coordinates for 2- and 3-objective visualisations (where applicable) |

The supplied paper results use the suffix `clean`:

```text
results/deep-sea-treasure-v0/pref_line_{d3po,gpi,envelope}_clean.csv
results/minecart-v0/pref_simplex_{d3po,gpi,envelope}_clean.csv
results/fruit-tree-v0/pref_ftn_{d3po,gpi,envelope}_clean.csv
```

The shared metric script and comparative analyses select the last evaluation run per training seed where applicable. All methods should be evaluated on the same preference set for a given environment.

Both evaluators also write the following files in `results/<env_id>/`:

| File | Contents |
|---|---|
| `eval_weights_<d>d_n<N>.npy` | Shared evaluation preferences (`d` objectives, `N` requested preferences) |
| `metrics_seeds_<algo>_<exp_note>.csv` | Standard and raw controllability metrics per training seed |
| `metrics_summary_<algo>_<exp_note>.csv` | Across-seed mean and sample standard deviation for the evaluation batch |

For two- and three-objective environments, aggregate preference-response plots are also generated automatically. For FTN, use the dedicated analysis script below. The paper tables should be computed from the saved preference-return CSVs using `compute_metrics.py`, which also computes normalised metrics and the conditioned utility gap.

## Computing the metrics

The shared `compute_metrics.py` script computes the paper metrics from the saved preference-return CSVs, independently of how each policy was evaluated. Trained checkpoints are not needed for this step.

For example, compute the Minecart metrics for D3PO:

```bash
python compute_metrics.py standard --algo=d3po --env_id=minecart-v0 --gamma=0.98 --exp_note=clean --cd_tol=0.02
```

Replace `d3po` with `gpi` or `envelope` to evaluate the other methods. Use `--exp_note=reproduce` for results generated by the evaluation commands above.

| Subcommand | Description |
|---|---|
| `standard` | HV, EU, conditioned EU, ΔEU, sparsity, cardinality, CS, OCO and LS per seed; includes raw and normalised CS/LS and per-objective OCO |
| `scaled` | Selected metrics expressed as ratios to the reference |
| `anchor_scaled` | Anchor-based scaling using preference-independent and reference policies |
| `optimal` | Metrics for the exact or heuristic reference policy |
| `normalised` | Controllability metrics on raw and normalised returns |
| `regret` | Scalarised reference-front regret and reference-solution match rate |
| `anchors` | Reference, best fixed-solution and random-solution utility anchors; HV and front statistics |
| `floor` | Normalised CS of random and constant preference-independent reference mappings versus the reference policy |
| `random_leaf_hv` | FTN reference-mapping and random-leaf HV as a fraction of full-front HV |
| `merged_cd` | Cardinality after merging nearby non-dominated returns in normalised space |
| `oco` | OCO computed from the per-seed metrics CSV generated by an evaluator |

For DST and FTN, use `--gamma=0.99`. For Minecart, use `--gamma=0.98`; the paper's merged cardinality uses `--cd_tol=0.02`. The `standard` subcommand includes OCO, so separate per-seed metrics CSVs are not required. The standalone `oco` subcommand is the exception: it reads `metrics_seeds_<algo>_<exp_note>.csv` rather than the preference-return CSV.

The `scaled` subcommand divides selected metrics by their reference values; `anchor_scaled` instead uses preference-independent and reference-policy anchors. `anchors` and `anchor_scaled` also accept `--pool` to use the non-dominated union of selected runs as a best-known reference front (e.g. `--pool="gpi:clean,envelope:clean,d3po:clean"`). Normalised Minecart metrics use the fixed bounds in `compute_metrics.py`; DST and FTN use bounds from their exact reference fronts.

For example, compute reference-policy metrics and anchor-scaled metrics:

```bash
python compute_metrics.py optimal --env_id=fruit-tree-v0 --gamma=0.99 --exp_note=clean
python compute_metrics.py anchor_scaled --algo=d3po --env_id=minecart-v0 --gamma=0.98 --exp_note=clean --cd_tol=0.02
```

## Reproducing the figures

The plotting scripts read the supplied `clean` preference-return CSVs.

| Script | Output |
|---|---|
| `plot_2d_fronts.py` | DST fronts |
| `plot_3d_fronts.py` | Minecart reference, learned and augmented fronts; pairwise projections and reference utility gain |
| `plot_line.py` | DST preference lines and regret |
| `plot_dst_partition.py` | DST preference partitions, match rates and supported preference intervals (undiscounted and discounted) |
| `plot_simplex.py` | Minecart simplex, partition and regret figures |
| `plot_6d_regret.py` | FTN regret CDF, dominant-objective breakdown, leaf partition confusion and 2D projection of regret |

```bash
python plot_2d_fronts.py
python plot_3d_fronts.py
python plot_dst_partition.py
python plot_simplex.py
python plot_6d_regret.py
```

For the DST preference lines:

```bash
python plot_line.py --gpi pref_line_gpi_clean.csv \
                   --envelope pref_line_envelope_clean.csv \
                   --d3po pref_line_d3po_clean.csv \
                   --target_gamma 0.99
```

Pass only the filenames to `plot_line.py`; it resolves them relative to the DST results directory. To plot newly evaluated runs, update the relevant filename suffix or plotting configuration. Generated figures and analysis CSVs are written under `results/` in the corresponding environment directory.

## Using the framework on your own method

1. Evaluate the policy on the same preference set and save its mean discounted returns in the CSV format described above.
2. Use the corresponding environment-specific filename prefix (`pref_line`, `pref_simplex` or `pref_ftn`) followed by the method name and experiment suffix.
3. Run `compute_metrics.py standard` (or another metric subcommand). To include the method in comparative plots, update the corresponding plotting script's method list and shared plotting settings.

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
