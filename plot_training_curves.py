#!/usr/bin/env python3
"""
Plot the mean training curve of each algorithm with a shaded +/- 1 std band
(across seeds) from a Weights & Biases CSV export.

Expected CSV layout (the default W&B "export" format):
    global_step, "<run name> - <metric>", "<run name> - <metric>__MIN", ..., "<run name> - _step", ...
The run name must start with the algorithm: Envelope..., GPI..., D3PO...

Examples
    python plot_training_curves.py dst_hv.csv
    python plot_training_curves.py dst_hv.csv --metric hypervolume --out train_dst_hypervolume.png
    python plot_training_curves.py dst_sparsity.csv --legend inline --gamma 0.99
    python plot_training_curves.py minecart_sparsity.csv --drop_above 1
"""
import argparse
import warnings
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.lines import Line2D
from matplotlib.ticker import FuncFormatter

# prefix of the W&B run name -> (legend label, standard matplotlib colour)
ALGOS = {
    "d3po": ("D$^3$PO", "C2"),      # green
    "envelope": ("Envelope", "C1"),  # orange
    "gpi": ("GPI-LS", "C0"),         # blue
}
PRETTY = {
    "hypervolume": "Hypervolume",
    "eum": "Expected Utility",
    "sparsity": "Sparsity",
    "cardinality": "Cardinality",
}


def split_column(col):
    """'<run> - eval/hypervolume' -> ('<run>', 'hypervolume'); None for helper columns."""
    if col.endswith("__MIN") or col.endswith("__MAX") or " - " not in col:
        return None
    run, metric = col.rsplit(" - ", 1)
    metric = metric.split("/")[-1]
    if metric == "_step":
        return None
    return run, metric


def find_metric(df, requested):
    metrics = sorted({m for c in df.columns if (p := split_column(c)) for m in [p[1]]})
    if requested:
        if requested not in metrics:
            raise SystemExit(f"Metric '{requested}' not found. Available: {metrics}")
        return requested
    if len(metrics) != 1:
        raise SystemExit(f"Several metrics in the file, pass --metric. Available: {metrics}")
    return metrics[0]


def load_runs(df, metric, x_col, drop_above):
    """Return {algo_key: [(steps, values), ...]} with one entry per seed."""
    runs = {}
    for col in df.columns:
        parsed = split_column(col)
        if not parsed or parsed[1] != metric:
            continue
        run = parsed[0]
        key = run.split("_", 1)[0].lower()
        if key not in ALGOS:
            print(f"Skipping run with unknown algorithm prefix: {run}")
            continue
        sub = df[[x_col, col]].dropna()
        if drop_above is not None:
            n_before = len(sub)
            sub = sub[sub[col] <= drop_above]
            if len(sub) < n_before:
                print(f"{run}: dropped {n_before - len(sub)} point(s) above {drop_above}")
        runs.setdefault(key, []).append((sub[x_col].to_numpy(float), sub[col].to_numpy(float)))
    return runs


def mean_std(seed_runs, ddof, until_longest):
    """Mean and std across seeds on the union of logged steps (no extrapolation)."""
    grid = np.unique(np.concatenate([s for s, _ in seed_runs]))
    curves = []
    for steps, vals in seed_runs:
        y = np.interp(grid, steps, vals)
        y[(grid < steps[0]) | (grid > steps[-1])] = np.nan
        curves.append(y)
    Y = np.vstack(curves)
    n_valid = (~np.isnan(Y)).sum(axis=0)

    if not until_longest:  # only where every seed has data, so the mean never jumps
        keep = n_valid == len(seed_runs)
    else:
        keep = n_valid >= 1
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", category=RuntimeWarning)
        mean = np.nanmean(Y, axis=0)
        std = np.nanstd(Y, axis=0, ddof=ddof)
    std[n_valid < 2] = np.nan
    return grid[keep], mean[keep], std[keep], len(seed_runs)


def label_for(key, gamma):
    label = ALGOS[key][0]
    return f"{label} ($\\gamma={gamma}$)" if gamma is not None else label


def save_legend(keys, gamma, path):
    handles = [Line2D([0], [0], color=ALGOS[k][1], lw=1, label=label_for(k, gamma)) for k in keys]
    fig = plt.figure(figsize=(7, 0.4))
    fig.legend(handles=handles, loc="center", ncol=len(handles), frameon=False, fontsize=11, handlelength=2)
    fig.savefig(path, dpi=150, bbox_inches="tight")
    plt.close(fig)


def step_formatter(x, _):
    if x == 0:
        return "0"
    return f"{x / 1e6:g}M" if x >= 1e6 else f"{x / 1e3:g}k"


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("csv")
    ap.add_argument("--metric", help="e.g. hypervolume, eum, sparsity, cardinality (auto if only one in the file)")
    ap.add_argument("--out", help="output PNG (default: <csv stem>.png)")
    ap.add_argument("--x_col", default="global_step")
    ap.add_argument("--gamma", type=float, help="add (gamma=...) to the legend labels")
    ap.add_argument("--legend", choices=["separate", "inline", "none"], default="separate",
                    help="separate = a horizontal legend saved as <out>_legend.png (default)")
    ap.add_argument("--algos", nargs="+", default=["d3po", "gpi", "envelope"], help="draw order / subset")
    ap.add_argument("--ddof", type=int, default=1, help="1 = sample std (matches the tables), 0 = population")
    ap.add_argument("--until_longest", action="store_true",
                    help="draw each mean until its longest seed ends (default: until its shortest seed ends)")
    ap.add_argument("--drop_above", type=float, help="drop points above this value (e.g. one-off outliers)")
    ap.add_argument("--layout", choices=["overlay", "panels"], default="overlay",
                    help="panels = one subplot per algorithm (shared axes), so nothing overlaps")
    ap.add_argument("--xscale", choices=["linear", "log"], default="linear",
                    help="log spreads out the early steps where fast learners converge")
    ap.add_argument("--linestyles", action="store_true", help="solid / dashed / dash-dot lines so overlaps stay visible")
    ap.add_argument("--xmin", type=float)
    ap.add_argument("--xmax", type=float)
    ap.add_argument("--ymin", type=float)
    ap.add_argument("--ymax", type=float)
    ap.add_argument("--title")
    ap.add_argument("--ylabel")
    ap.add_argument("--alpha", type=float, default=0.18, help="opacity of the std band")
    args = ap.parse_args()

    df = pd.read_csv(args.csv)
    metric = find_metric(df, args.metric)
    runs = load_runs(df, metric, args.x_col, args.drop_above)
    keys = [k for k in args.algos if k in runs]
    if not keys:
        raise SystemExit("No matching runs found.")

    stats = {k: mean_std(runs[k], args.ddof, args.until_longest) for k in keys}
    for k in keys:
        x, mean, std, n_seeds = stats[k]
        print(f"{ALGOS[k][0]:10s} {n_seeds} seeds, steps {x.min():.0f}..{x.max():.0f}, final mean {mean[-1]:.4g} +/- {std[-1]:.3g}")

    ylabel = args.ylabel or PRETTY.get(metric, metric.replace("_", " ").title())
    dashes = {keys[i]: ["-", "--", "-."][i % 3] for i in range(len(keys))} if args.linestyles else {}

    def draw(ax, k):
        x, mean, std, _ = stats[k]
        colour = ALGOS[k][1]
        ax.plot(x, mean, color=colour, lw=1, ls=dashes.get(k, "-"), label=label_for(k, args.gamma))
        band = ~np.isnan(std)
        ax.fill_between(x[band], (mean - std)[band], (mean + std)[band], color=colour, alpha=args.alpha, lw=0)

    def style(ax):
        ax.set_xscale(args.xscale)
        lo = args.xmin
        if lo is None:
            lo = min(stats[k][0].min() for k in keys) if args.xscale == "log" else 0
        ax.set_xlim(lo, args.xmax)
        ax.set_ylim(args.ymin, args.ymax)
        ax.xaxis.set_major_formatter(FuncFormatter(step_formatter))
        ax.grid(True, linestyle="--", alpha=0.4)
        ax.spines["top"].set_visible(False)
        ax.spines["right"].set_visible(False)

    if args.layout == "panels":
        fig, axes = plt.subplots(1, len(keys), figsize=(3.6 * len(keys), 3.8), sharex=True, sharey=True)
        axes = np.atleast_1d(axes)
        for i, (ax, k) in enumerate(zip(axes, keys)):
            draw(ax, k)
            style(ax)
            ax.set_title(label_for(k, args.gamma), fontsize=12)
            ax.set_xlabel("Global Step", fontsize=11)
            if i == 0:
                ax.set_ylabel(ylabel, fontsize=12)
        if args.title:
            fig.suptitle(args.title, fontsize=13, fontweight="bold")
    else:
        fig, ax = plt.subplots(figsize=(7, 4.5))
        for k in keys:
            draw(ax, k)
        style(ax)
        ax.set_xlabel("Global Step", fontsize=12)
        ax.set_ylabel(ylabel, fontsize=12)
        if args.title:
            ax.set_title(args.title, fontsize=13, fontweight="bold")
        if args.legend == "inline":
            ax.legend(fontsize=10, framealpha=0.9)

    out = Path(args.out) if args.out else Path(args.csv).with_suffix(".png")  # same name as the CSV
    fig.tight_layout()
    fig.savefig(out, dpi=150, bbox_inches="tight")
    plt.close(fig)
    print(f"Saved {out}")

    if args.legend == "separate" and args.layout == "overlay":
        legend_path = out.with_name(out.stem + "_legend.png")
        save_legend(keys, args.gamma, legend_path)
        print(f"Saved {legend_path}")


if __name__ == "__main__":
    main()