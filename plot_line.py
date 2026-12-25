import argparse
from pathlib import Path

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from matplotlib.ticker import FuncFormatter

from plot_utils import METHOD_COLOURS, keep_last_run_per_seed

DST_TREASURES = np.array([0.7, 8.2, 11.5, 14.0, 15.1, 16.1, 19.6, 20.3, 22.4, 23.7])
DST_STEPS = np.array([1, 3, 5, 7, 8, 9, 13, 14, 17, 19])

RESULTS_DIR = Path("results/deep-sea-treasure-v0")
NOTE = "clean"  # input file: pref_line_<algo>_<NOTE>.csv
# Where each method's CSV is read from: "" = results/deep-sea-treasure-v0/, otherwise that subfolder of it
SUBFOLDER = {"D3PO": "", "GPI-LS": "", "Envelope": "softmax"}
ALGO_NAME = {
    "D3PO": "d3po",
    "GPI-LS": "gpi",
    "Envelope": "envelope",
}  # row label -> file name part
TAG = "together_common_gamma"  # suffix of the output files
NO_TREASURE_TOL = 1e-3  # a return further than this from every treasure return counts as "no treasure collected"


def get_dst_treasure_returns(gamma):
    treasure_returns = gamma ** (DST_STEPS - 1) * DST_TREASURES

    if gamma == 1.0:
        time_returns = -DST_STEPS.astype(float)
    else:
        time_returns = -(1 - gamma**DST_STEPS) / (1 - gamma)

    return np.column_stack((treasure_returns, time_returns))


def convert_gamma(df, source_gamma, target_gamma):
    df = df.copy()

    r0 = df["r0"].to_numpy(dtype=float)
    r1 = df["r1"].to_numpy(dtype=float)

    if source_gamma == 1.0:
        steps = np.rint(-r1).astype(int)
    else:
        gamma_power = 1.0 + r1 * (1.0 - source_gamma)
        gamma_power = np.clip(gamma_power, np.finfo(float).tiny, None)
        steps = np.rint(np.log(gamma_power) / np.log(source_gamma)).astype(int)

    steps = np.maximum(steps, 1)

    undiscounted_treasure = r0 / (source_gamma ** (steps - 1))

    if target_gamma == 1.0:
        converted_r0 = undiscounted_treasure
        converted_r1 = -steps.astype(float)
    else:
        converted_r0 = (target_gamma ** (steps - 1)) * undiscounted_treasure
        converted_r1 = -(1.0 - target_gamma**steps) / (1.0 - target_gamma)

    df["r0"] = converted_r0
    df["r1"] = converted_r1
    return df


def load_and_convert(filename, source_gamma, target_gamma):
    df = pd.read_csv(RESULTS_DIR / filename)
    df = keep_last_run_per_seed(df)
    return convert_gamma(df, source_gamma, target_gamma)


def per_seed_returns(df):
    return df.groupby(["training_seed", "t"], as_index=False)[["r0", "r1"]].mean()


def aggregate_runs(per_seed):
    grouped = per_seed.groupby("t", as_index=False)[["r0", "r1"]]
    mean_df = grouped.mean().sort_values("t")
    std_df = grouped.std(ddof=0).sort_values("t")
    return mean_df, std_df


def optimal_line(t, gamma):
    treasure_returns = get_dst_treasure_returns(gamma)
    weights = np.column_stack([t, 1.0 - t])
    utilities = weights @ treasure_returns.T
    best = np.argmax(utilities, axis=1)
    return treasure_returns[best]


def optimal_utility(t, gamma):
    treasure_returns = get_dst_treasure_returns(gamma)
    weights = np.column_stack([t, 1.0 - t])
    return (weights @ treasure_returns.T).max(axis=1)


def compute_regret(per_seed, gamma):
    """Regret per seed and weight, aggregated over seeds."""
    df = per_seed.copy()
    t = df["t"].to_numpy()
    utility = t * df["r0"].to_numpy() + (1.0 - t) * df["r1"].to_numpy()
    df["regret"] = optimal_utility(t, gamma) - utility

    grouped = df.groupby("t")["regret"]
    out = pd.DataFrame(
        {
            "t": grouped.mean().index,
            "regret_mean": grouped.mean().values,
            "regret_std": grouped.std(ddof=0).fillna(0.0).values,
        }
    )
    return out.sort_values("t")


def mean_regret_all_rows(df, gamma):
    """Mean regret over every evaluation preference (repeated preferences counted each time), averaged over seeds."""
    t = df["t"].to_numpy()
    regret = optimal_utility(t, gamma) - (
        t * df["r0"].to_numpy() + (1.0 - t) * df["r1"].to_numpy()
    )
    return pd.Series(regret).groupby(df["training_seed"].to_numpy()).mean().mean()


def nearest_treasure_index(r0, r1, gamma):
    """Treasure reached, numbered 1-10 as in the paper; 0 if the return matches no treasure (nothing collected)."""
    treasure_returns = get_dst_treasure_returns(gamma)
    points = np.column_stack([r0, r1])
    dists = np.linalg.norm(points[:, None, :] - treasure_returns[None, :, :], axis=2)
    return np.where(
        dists.min(axis=1) <= NO_TREASURE_TOL, np.argmin(dists, axis=1) + 1, 0
    )


def compute_partition(per_seed, gamma):
    """Partition per seed (not of the seed-mean return, which can match a treasure that no seed reaches)."""
    idx = nearest_treasure_index(
        per_seed["r0"].to_numpy(), per_seed["r1"].to_numpy(), gamma
    )
    return pd.DataFrame(
        {
            "training_seed": per_seed["training_seed"].to_numpy(),
            "t": per_seed["t"].to_numpy(),
            "treasure_idx": idx,
        }
    )


def optimal_partition(t, gamma):
    treasure_returns = get_dst_treasure_returns(gamma)
    weights = np.column_stack([t, 1.0 - t])
    return np.argmax(weights @ treasure_returns.T, axis=1) + 1


def plot_partition(ax, partition_df, color, label=None):
    """Median treasure across seeds (a value reached by some seed) as a step line, with the range across seeds shaded."""
    g = partition_df.groupby("t")["treasure_idx"]
    t = g.min().index.to_numpy()
    lo, hi = g.min().to_numpy(), g.max().to_numpy()
    mid = g.quantile(0.5, interpolation="lower").to_numpy()
    ax.fill_between(t, lo, hi, step="mid", color=color, alpha=0.15, linewidth=0)
    ax.step(t, mid, where="mid", color=color, linewidth=1.8, label=label)


def set_partition_axis(ax):
    ax.set_ylabel("Treasure reached")
    ax.set_yticks(range(len(DST_TREASURES) + 1))
    ax.set_yticklabels(["None"] + [str(i) for i in range(1, len(DST_TREASURES) + 1)])


def plot_pref_line(ax, mean_df, std_df, label, color):
    t = mean_df["t"].to_numpy()
    r0, r1 = mean_df["r0"].to_numpy(), mean_df["r1"].to_numpy()
    s0, s1 = std_df["r0"].fillna(0.0).to_numpy(), std_df["r1"].fillna(0.0).to_numpy()

    ax.plot(t, r0, label=f"{label} – Obj 0", color=color)
    ax.plot(t, r1, label=f"{label} – Obj 1", color=color)
    ax.fill_between(t, r0 - s0, r0 + s0, color=color, alpha=0.12)
    ax.fill_between(t, r1 - s1, r1 + s1, color=color, alpha=0.12)


def set_regret_axis(ax, symlog=True):
    """Envelope's time-outs at extreme preferences give regrets one to two orders of magnitude above the other
    methods. With symlog=True use a symmetric log axis (linear up to 1, logarithmic above) so every curve stays
    readable; with symlog=False keep the plain linear axis."""
    if not symlog:
        return
    ax.set_yscale("symlog", linthresh=1.0)
    ax.set_yticks([0, 0.25, 0.5, 1, 2, 5, 10, 20])
    ax.yaxis.set_major_formatter(FuncFormatter(lambda v, _: f"{v:g}"))
    ax.set_ylim(bottom=0)


def regret_ylabel(symlog=True):
    return "Regret (optimal − achieved utility" + (", symlog scale)" if symlog else ")")


def save_fig(fig, path):
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.tight_layout()
    fig.savefig(path, dpi=300, bbox_inches="tight")
    plt.close(fig)
    print(f"Saved: {path}")


def safe_name(label):
    """Filename-safe version of an algorithm label, e.g. 'D$^3$PO' -> 'D3PO'."""
    return (
        label.replace("$", "")
        .replace("^", "")
        .replace("\\mathrm", "")
        .replace(" ", "_")
    )


def save_individual_plots(
    label,
    mean_df,
    std_df,
    regret_df,
    partition_df,
    color,
    optimal_t,
    gamma,
    out_dir,
    symlog_regret=True,
    tag=None,
):
    """Save preference line, regret and partition plots for ONE algorithm."""
    name = safe_name(label) + (f"_{tag}" if tag else "")
    ind_dir = out_dir / "individual"

    t = mean_df["t"].to_numpy()
    r0, r1 = mean_df["r0"].to_numpy(), mean_df["r1"].to_numpy()
    s0, s1 = std_df["r0"].fillna(0.0).to_numpy(), std_df["r1"].fillna(0.0).to_numpy()

    # ---- 1. Preference line ----
    fig, ax = plt.subplots(figsize=(8, 6))
    ax.plot(t, r0, color=color, label="Obj 0")
    ax.plot(t, r1, color=color, linestyle="--", label="Obj 1")
    ax.fill_between(t, r0 - s0, r0 + s0, color=color, alpha=0.15)
    ax.fill_between(t, r1 - s1, r1 + s1, color=color, alpha=0.15)

    optimal_returns = optimal_line(optimal_t, gamma)
    ax.plot(
        optimal_t,
        optimal_returns[:, 0],
        color="black",
        linestyle=":",
        linewidth=2,
        label="Optimal Obj 0",
    )
    ax.plot(
        optimal_t,
        optimal_returns[:, 1],
        color="black",
        linestyle="-.",
        linewidth=2,
        label="Optimal Obj 1",
    )
    ax.set_xlabel(r"Treasure value weight $w_0$")
    ax.set_ylabel("Return")
    ax.set_title(rf"{label}: Mean Preference Line ($\gamma={gamma}$)")
    ax.grid(True)
    ax.legend()
    save_fig(fig, ind_dir / f"pref_line_{name}.png")

    # ---- 2. Regret ----
    rt = regret_df["t"].to_numpy()
    m = regret_df["regret_mean"].to_numpy()
    s = regret_df["regret_std"].to_numpy()
    fig, ax = plt.subplots(figsize=(8, 5))
    ax.plot(rt, m, color=color)
    ax.fill_between(rt, m - s, m + s, color=color, alpha=0.15)
    ax.set_xlabel(r"Treasure value weight $w_0$")
    ax.set_ylabel(regret_ylabel(symlog_regret))
    ax.set_title(rf"{label}: Regret per Preference ($\gamma={gamma}$)")
    set_regret_axis(ax, symlog_regret)
    ax.grid(True)
    save_fig(fig, ind_dir / f"regret_{name}.png")

    # ---- 3. Partition ----
    fig, ax = plt.subplots(figsize=(8, 5))
    plot_partition(ax, partition_df, color)
    ax.step(
        optimal_t,
        optimal_partition(optimal_t, gamma),
        where="mid",
        color="black",
        linestyle="--",
        linewidth=2,
    )
    ax.set_xlabel(r"Treasure value weight $w_0$")
    set_partition_axis(ax)
    ax.set_title(rf"{label}: Preference Partition ($\gamma={gamma}$)")
    ax.grid(True)
    save_fig(fig, ind_dir / f"partition_{name}.png")


def main():
    parser = argparse.ArgumentParser(
        description="Compare DST preference lines, regret and partitions under one common evaluation gamma."
    )

    parser.add_argument("--target_gamma", type=float, required=True)

    parser.add_argument("--source_gamma", type=float, default=0.99)

    parser.add_argument("--output_dir", default=None, help="default: RESULTS_DIR")
    parser.add_argument("--tag", default=TAG)
    parser.add_argument(
        "--symlog_regret",
        action=argparse.BooleanOptionalAction,
        default=True,
        help="plot regret on a symmetric log axis (default); use --no-symlog_regret for a linear axis",
    )

    args = parser.parse_args()
    out_dir = Path(args.output_dir) if args.output_dir else RESULTS_DIR

    labels = {"D3PO": r"D$^3$PO", "GPI-LS": "GPI-LS", "Envelope": "Envelope"}
    algorithms = [
        (
            labels[a],
            str(Path(SUBFOLDER[a]) / f"pref_line_{ALGO_NAME[a]}_{NOTE}.csv"),
            args.source_gamma,
            METHOD_COLOURS[a],
        )
        for a in ALGO_NAME
    ]

    results = []
    pref_rows, regret_rows, partition_rows = [], [], []

    for label, filename, source_gamma, color in algorithms:
        df = load_and_convert(filename, source_gamma, args.target_gamma)
        per_seed = per_seed_returns(df)
        mean_df, std_df = aggregate_runs(per_seed)
        regret_df = compute_regret(per_seed, args.target_gamma)
        partition_df = compute_partition(per_seed, args.target_gamma)

        results.append((label, mean_df, std_df, regret_df, partition_df, color))

        clean = label.replace("$", "").replace("^", "").replace("\\mathrm", "")
        pref_rows.append(
            mean_df.merge(std_df, on="t", suffixes=("_mean", "_std")).assign(algo=clean)
        )
        regret_rows.append(regret_df.assign(algo=clean))
        partition_rows.append(partition_df.assign(algo=clean))

        print(f"{label}: source gamma={source_gamma}, target gamma={args.target_gamma}")
        print(
            "Last runs:",
            df[["training_seed", "run_id"]].drop_duplicates().to_dict("records"),
        )
        print(
            f"{label}: mean regret = {mean_regret_all_rows(df, args.target_gamma):.4f}"
        )

    # ---- CSVs (all algorithms together) ----
    out_dir.mkdir(parents=True, exist_ok=True)
    pd.concat(pref_rows).to_csv(out_dir / f"pref_lines_{args.tag}.csv", index=False)
    pd.concat(regret_rows).to_csv(out_dir / f"regret_{args.tag}.csv", index=False)
    pd.concat(partition_rows).to_csv(
        out_dir / f"partitions_{args.tag}.csv", index=False
    )

    optimal_t = np.linspace(0.0, 1.0, 1000)

    # ---- 1. Preference lines ----
    fig, ax = plt.subplots(figsize=(8, 6))
    for label, mean_df, std_df, _, _, color in results:
        plot_pref_line(ax, mean_df, std_df, label, color)

    optimal_returns = optimal_line(optimal_t, args.target_gamma)
    ax.plot(
        optimal_t,
        optimal_returns[:, 0],
        color="black",
        linestyle="--",
        linewidth=2,
        label="Optimal Obj 0",
    )
    ax.plot(
        optimal_t,
        optimal_returns[:, 1],
        color="black",
        linestyle="--",
        linewidth=2,
        label="Optimal Obj 1",
    )
    ax.set_xlabel(r"Treasure value weight $w_0$")
    ax.set_ylabel("Return")
    ax.set_title(rf"Mean Preference Line ($\gamma={args.target_gamma}$)")
    ax.grid(True)
    ax.legend()
    save_fig(fig, out_dir / f"pref_line_{args.tag}.png")

    # ---- 2. Regret ----
    fig, ax = plt.subplots(figsize=(8, 5))
    for label, _, _, regret_df, _, color in results:
        t = regret_df["t"].to_numpy()
        m = regret_df["regret_mean"].to_numpy()
        s = regret_df["regret_std"].to_numpy()
        ax.plot(t, m, label=label, color=color)
        ax.fill_between(t, m - s, m + s, color=color, alpha=0.15)
    ax.set_xlabel(r"Treasure value weight $w_0$")
    ax.set_ylabel(regret_ylabel(args.symlog_regret))
    ax.set_title(rf"Regret per Preference ($\gamma={args.target_gamma}$)")
    set_regret_axis(ax, args.symlog_regret)
    ax.grid(True)
    ax.legend()
    save_fig(fig, out_dir / f"regret_{args.tag}.png")

    # ---- 3. Partitions ----
    fig, ax = plt.subplots(figsize=(8, 5))
    for label, _, _, _, partition_df, color in results:
        plot_partition(ax, partition_df, color, label=label)
    ax.step(
        optimal_t,
        optimal_partition(optimal_t, args.target_gamma),
        where="mid",
        color="black",
        linestyle="--",
        linewidth=2,
        label="Optimal",
    )
    ax.set_xlabel(r"Treasure value weight $w_0$")
    set_partition_axis(ax)
    ax.set_title(rf"Preference Partitions ($\gamma={args.target_gamma}$)")
    ax.grid(True)
    ax.legend()
    save_fig(fig, out_dir / f"partitions_{args.tag}.png")

    # ---- 4. Individual per-algorithm plots ----
    for label, mean_df, std_df, regret_df, partition_df, color in results:
        save_individual_plots(
            label,
            mean_df,
            std_df,
            regret_df,
            partition_df,
            color,
            optimal_t,
            args.target_gamma,
            out_dir,
            symlog_regret=args.symlog_regret,
            tag=args.tag,
        )


if __name__ == "__main__":
    main()
