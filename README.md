# morl-eval

Preference-Conditioned Multi-Objective Reinforcement Learning Evaluation Framework

Code for the evaluation in *Rethinking Evaluation in Preference-Conditioned MORL*. The framework evaluates Envelope, GPI-LS and D3PO using standard MORL metrics (hypervolume, expected utility, sparsity and cardinality) alongside conditioned expected utility gap (ΔEU), cosine similarity (CS), objective-wise controllability (OCO), local sensitivity (LS) and scalarised regret.

The repository contains trained-policy evaluation and analysis code. Training implementations are provided by the dependencies. The saved preference-return CSVs allow the reported metrics and figures to be reproduced without rerunning policy evaluations.

## Environments

| Environment | Objectives | Discount factor | Reference front |
|---|---:|---:|---|
| Deep Sea Treasure (`deep-sea-treasure-v0`) | 2 | 0.99 | Exact (10 solutions) |
| Minecart (`minecart-v0`) | 3 | 0.98 | Heuristic |
| Fruit-Tree Navigation (`fruit-tree-v0`) | 6 | 0.99 | Exact (64 solutions) |

The discount factor affects both returns and the reference front. Use the same discount factor for the evaluated returns and the corresponding metric calculations.

## Installation

Clone the repository and install the dependencies in a dedicated Python environment:

```bash
git clone https://github.com/AsadJeewa/morl-eval.git
cd morl-eval
pip install -r requirements.txt
```

The requirements include the forks of [MORL-Baselines](https://github.com/AsadJeewa/morl-baselines), [MO-Gymnasium](https://github.com/AsadJeewa/MO-Gymnasium) and [reward-decomposition](https://github.com/AsadJeewa/reward-decomposition) (D3PO) used by the evaluators. The evaluation preference generator uses `pymoo==0.6.2`.

Run all commands below from the root of this repository.

## Evaluating trained policies

Two evaluation scripts accommodate the different checkpoint formats and agent implementations:

- `morl_eval.py`: Envelope and GPI-LS (MORL-Baselines).
- `d3po_eval.py`: D3PO (reward-decomposition).

Both scripts save the evaluated preferences and their mean discounted vector returns in the same CSV format. The default evaluation uses 1,000 preferences generated with `equally_spaced_weights` (seed 1000) and 100 episodes per preference.

### Checkpoints

Place the checkpoint files in the following structure:

```text
checkpoints/
├── envelope/
│   └── Envelope_*.tar
├── gpi/
│   └── GPI_*.tar
└── d3po/
    └── D3PO_<environment>_<run>/
        ├── main_ppo.rl_model
        ├── hparams.json
        └── norm_stats.pkl
```

The MORL-Baselines evaluator searches for matching `.tar` files recursively under `checkpoints/`. D3PO uses its original checkpoint directories, including observation normalisation statistics when applicable. Use checkpoints from trusted sources only.

### Envelope and GPI-LS

For example, evaluate Deep Sea Treasure checkpoints:

```bash
python morl_eval.py --algo=envelope --checkpoint_pattern="Envelope_DST*" --exp_note=reproduce
python morl_eval.py --algo=gpi --checkpoint_pattern="GPI_DST*" --exp_note=reproduce
```

Change the checkpoint pattern to select the other environments (e.g. `*Minecart*` or `*FTN*`). The environment is inferred from the checkpoint pattern.

### D3PO

```bash
python d3po_eval.py --run_pattern="D3PO_DST*" --exp_note=reproduce
python d3po_eval.py --run_pattern="D3PO_Minecart*" --exp_note=reproduce
python d3po_eval.py --run_pattern="D3PO_FTN*" --exp_note=reproduce
```

Adjust patterns to match the actual checkpoint names (matching is case-sensitive on Linux). D3PO evaluates episodes in parallel and reads the discount factor from the training hyperparameters by default. Its `--gamma`, `--max_episode_steps` and `--mine_config` options can be used to specify evaluation settings explicitly. Ensure the environment configuration, episode limit and discount factor match the experiment being reproduced.

Both evaluators accept `--num_eval_weights` and `--num_eval_episodes` to reduce evaluation cost for a smoke test.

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

If a training seed has multiple evaluation runs, the analysis uses its last run. All methods should be evaluated on the same preference set for a given environment.

## Computing the metrics

The shared `compute_metrics.py` script operates on the preference-return CSVs, independently of how each policy was evaluated. Trained checkpoints are not needed for this step.

For example, compute the Minecart metrics for D3PO:

```bash
python compute_metrics.py standard --algo=d3po --env_id=minecart-v0 --gamma=0.98 --exp_note=clean --cd_tol=0.02
```

Replace `d3po` with `gpi` or `envelope` to evaluate the other methods. Use `--exp_note=reproduce` for results generated by the evaluation commands above.

| Subcommand | Description |
|---|---|
| `standard` | Standard MORL and preference responsiveness metrics per seed, with mean and standard deviation |
| `scaled` | Selected metrics expressed as ratios to the reference |
| `anchor_scaled` | Anchor-based scaling using preference-independent and reference policies |
| `optimal` | Metrics for the exact or heuristic reference policy |
| `normalised` | Controllability metrics on raw and normalised returns |
| `regret` | Scalarised regret and reference-solution match rate |

For DST and FTN, use `--gamma=0.99`. For Minecart, use `--gamma=0.98`; the paper's merged cardinality uses `--cd_tol=0.02`. The `standard` subcommand includes OCO, so separate per-seed metrics CSVs are not required.

## Reproducing the figures

The plotting scripts read the supplied `clean` preference-return CSVs.

| Script | Output |
|---|---|
| `plot_2d_fronts.py` | DST fronts |
| `plot_3d_fronts.py` | Minecart fronts |
| `plot_line.py` | DST preference lines and regret |
| `plot_dst_partition.py` | DST preference partitions and match rates |
| `plot_simplex.py` | Minecart simplex, partition and regret figures |
| `plot_6d_regret.py` | FTN regret CDF, dominant-objective breakdown and partition confusion |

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

Pass only the filenames to `plot_line.py`; it resolves them relative to the DST results directory. To plot newly evaluated runs, update the relevant filename suffix or plotting configuration.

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
