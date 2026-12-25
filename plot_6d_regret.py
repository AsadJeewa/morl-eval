import matplotlib

matplotlib.use("Agg")

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import matplotlib.ticker
from pathlib import Path
import mo_gymnasium as mo_gym

from plot_utils import (
    METHOD_COLOURS,
    METHOD_LABELS,
    keep_last_run_per_seed,
    legend_in_method_order,
)

ENV = "fruit-tree-v0"
GAMMA = 0.99  # discount factor of the reference front
N_OBJ = 6
SLICE = (0, 1)  # pair of preference weights used for the 2-D slice plot

# ---- configuration ----
RESULTS = Path(f"results/{ENV}")
NOTE = "clean"  # file suffix: pref_ftn_<algo>_<NOTE>.csv
# Subfolder of RESULTS holding each method's file ("" = RESULTS itself).
# e.g. Envelope from results/fruit-tree-v0/argmax/pref_ftn_envelope_clean.csv
SUBFOLDER = {"D3PO": "", "GPI-LS": "", "Envelope": ""}
ALGO_NAME = {"D3PO": "d3po", "GPI-LS": "gpi", "Envelope": "envelope"}
OUT_SUFFIX = ""  # appended to every output file name, e.g. "_argmax"
# (a method whose file is missing is skipped)

output_dir = RESULTS / "png"
output_dir.mkdir(parents=True, exist_ok=True)
saved = []

# Reference front: exact, since every leaf is non-dominated
front = np.array(mo_gym.make(ENV).unwrapped.pareto_front(gamma=GAMMA))
lo, hi = front.min(axis=0), front.max(axis=0)


def normalise(returns):
    return np.clip((returns - lo) / (hi - lo), 0.0, 1.0)


front_norm = normalise(front)
n_leaf = len(front)

w_cols = [f"w{i}" for i in range(N_OBJ)]
r_cols = [f"r{i}" for i in range(N_OBJ)]

# Per-preference regret, optimal leaf and realised leaf for each method
runs = {}
for method, algo in ALGO_NAME.items():
    path = RESULTS / SUBFOLDER.get(method, "") / f"pref_ftn_{algo}_{NOTE}.csv"
    if not path.is_file():
        print(f"Skipping {method}: {path} not found")
        continue

    df = keep_last_run_per_seed(pd.read_csv(path))
    print(
        f"{method}: {df.run_id.nunique()} runs, seeds {sorted(df.training_seed.unique())}"
    )

    parts = []
    for seed, g in df.groupby("training_seed"):
        W = g[w_cols].to_numpy()
        R = g[r_cols].to_numpy()

        utility = W @ front.T
        optimal_leaf = utility.argmax(axis=1)

        # leaf nearest to the realised return, in normalised return space
        dist = np.linalg.norm(normalise(R)[:, None] - front_norm[None], axis=2)
        realised_leaf = dist.argmin(axis=1)

        part = pd.DataFrame({"seed": np.full(len(W), seed)})
        for i, c in enumerate(w_cols):
            part[c] = W[:, i]
        part["regret"] = utility.max(axis=1) - (W * R).sum(axis=1)
        part["reference_leaf"] = optimal_leaf
        part["learned_leaf"] = realised_leaf
        part["agree"] = (optimal_leaf == realised_leaf).astype(float)
        part["dominant_objective"] = W.argmax(axis=1)
        parts.append(part)

    runs[method] = pd.concat(parts, ignore_index=True)

if not runs:
    raise SystemExit("No pref_ftn files found.")

for method, d in runs.items():
    per_seed = d.groupby("seed")[["regret", "agree"]].mean()
    print(
        f"{method}: regret {per_seed.regret.mean():.3f} ± {per_seed.regret.std(ddof=1):.3f}; "
        f"agreement with the optimal leaf {100 * per_seed.agree.mean():.1f} ± "
        f"{100 * per_seed.agree.std(ddof=1):.1f} %"
    )
    csv_path = output_dir.parent / f"csv_pref_regret_{method}{OUT_SUFFIX}.csv"
    d.to_csv(csv_path, index=False)
    saved.append(csv_path)

# 1. Regret distribution: mean and range over seeds
xs = np.linspace(0, max(d.regret.max() for d in runs.values()), 400)
fig, ax = plt.subplots(figsize=(5.2, 3.6))
for method, d in runs.items():
    curves = np.array(
        [[(g.regret <= x + 1e-5).mean() for x in xs] for _, g in d.groupby("seed")]
    )
    colour = METHOD_COLOURS[method]
    ax.plot(xs, curves.mean(0), color=colour, label=METHOD_LABELS[method])
    ax.fill_between(xs, curves.min(0), curves.max(0), color=colour, alpha=0.2)
ax.set_xlabel("Reference-front regret per preference")
ax.set_ylabel("Fraction of preferences with regret $\\leq x$")
ax.set_xlim(0, 2)
ax.set_xticks(np.arange(0, 2.1, 0.25))
ax.set_ylim(0, 1.02)
ax.grid(alpha=0.3)
legend_in_method_order(ax)
fig.tight_layout()
path = output_dir / f"ftn_regret_cdf{OUT_SUFFIX}.png"
fig.savefig(path, dpi=300, bbox_inches="tight")
saved.append(path)
# full-range version: symmetric log x axis (linear up to 1) so the whole tail is visible
ax.set_xscale("symlog", linthresh=1.0)
ax.set_xlim(0, xs.max())
ax.set_xticks([0, 0.25, 0.5, 1, 2, 5, 10])
ax.get_xaxis().set_major_formatter(matplotlib.ticker.ScalarFormatter())
fig.tight_layout()
path = output_dir / f"ftn_regret_cdf_full{OUT_SUFFIX}.png"
fig.savefig(path, dpi=300, bbox_inches="tight")
plt.close(fig)
saved.append(path)

# 2. Regret and agreement by dominant objective (objective with the largest weight)
fig, axes = plt.subplots(1, 2, figsize=(11, 3.6))
width = 0.8 / len(runs)
for j, (method, d) in enumerate(runs.items()):
    for ax, col in zip(axes, ["regret", "agree"]):
        means, stds = [], []
        for k in range(N_OBJ):
            per_seed = d[d.dominant_objective == k].groupby("seed")[col].mean()
            means.append(per_seed.mean())
            stds.append(per_seed.std(ddof=1))
        ax.bar(
            np.arange(N_OBJ) + j * width,
            means,
            width,
            yerr=stds,
            color=METHOD_COLOURS[method],
            label=METHOD_LABELS[method],
            capsize=2,
        )
for ax, title in zip(axes, ["Mean regret", "Agreement with the optimal leaf"]):
    ax.set_xticks(np.arange(N_OBJ) + 0.4 - width / 2)
    ax.set_xticklabels([f"$w_{k}$" for k in range(N_OBJ)])
    ax.set_xlabel("Objective with the largest preference weight")
    ax.set_title(title)
    ax.grid(alpha=0.2, axis="y")
legend_in_method_order(axes[0])
fig.tight_layout()
path = output_dir / f"ftn_by_dominant_objective{OUT_SUFFIX}.png"
fig.savefig(path, dpi=300, bbox_inches="tight")
plt.close(fig)
saved.append(path)

# 3. Partition: optimal leaf vs realised leaf (confusion matrix pooled over seeds)
fig, axes = plt.subplots(1, len(runs), figsize=(5 * len(runs), 4.6), squeeze=False)
for ax, (method, d) in zip(axes[0], runs.items()):
    M = np.zeros((n_leaf, n_leaf))
    np.add.at(M, (d.reference_leaf.to_numpy(), d.learned_leaf.to_numpy()), 1)
    # each row: share of the preferences whose optimal leaf is that leaf
    M /= np.maximum(M.sum(axis=1, keepdims=True), 1)
    im = ax.imshow(M, cmap="viridis", vmin=0, vmax=1, origin="lower")
    ax.set_title(METHOD_LABELS[method])
    ax.set_xlabel("Realised leaf")
    ax.set_ylabel("Optimal leaf")
    plt.colorbar(im, ax=ax, label="Share of preferences")
fig.tight_layout()
path = output_dir / f"ftn_partition_confusion{OUT_SUFFIX}.png"
fig.savefig(path, dpi=300, bbox_inches="tight")
plt.close(fig)
saved.append(path)

# 4. 2-D slice of the preference simplex (two weights; the other four are projected out)
a, b = SLICE
fig, axes = plt.subplots(1, len(runs), figsize=(5 * len(runs), 4.2), squeeze=False)
vmax = max(d.regret.quantile(0.98) for d in runs.values())
for ax, (method, d) in zip(axes[0], runs.items()):
    sc = ax.scatter(
        d[f"w{a}"],
        d[f"w{b}"],
        c=d.regret,
        cmap="viridis_r",
        s=6,
        alpha=0.5,
        vmin=0,
        vmax=vmax,
    )
    ax.set_title(METHOD_LABELS[method])
    ax.set_xlabel(f"$w_{a}$")
    ax.set_ylabel(f"$w_{b}$")
    ax.grid(alpha=0.2)
    plt.colorbar(sc, ax=ax, label="Reference-front regret (lower is better)")
fig.tight_layout()
path = output_dir / f"ftn_regret_slice_w{a}_w{b}{OUT_SUFFIX}.png"
fig.savefig(path, dpi=300, bbox_inches="tight")
plt.close(fig)
saved.append(path)

print()
for path in saved:
    print(f"Saved: {path}")
