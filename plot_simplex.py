"""
Minecart preference-simplex figures for all methods and the reference.

Reads results/minecart-v0/[<subfolder>/]pref_simplex_<algo>_clean.csv for each method (last run of each seed);
SUBFOLDER at the top chooses the subfolder per method. It bins the preferences onto a uniform
simplex grid and writes, into results/minecart-v0/csv:
  per method   pref_simplex_<tag>_{mean, mean_norm, mean_p5_p95, std, obj0_raw, obj1_raw, obj2_raw}.png
               pref_partition_<tag>_mean.png     reference vs learned partition
               pref_regret_<tag>_mean.png        regret against the reference front
               pref_partition_regret_<tag>_mean.csv
  (<tag> is <algo>_clean, or <algo>_<subfolder> for a method read from a subfolder, so outputs from different variants never overwrite each other)
  reference    pref_simplex_reference_mean.png, pref_simplex_reference_mean_norm.png
  combined     pref_simplex_all_mean.png, pref_simplex_all_mean_norm.png   (one row per method, shared colour bars)
EXTRA_PLOTS = True also writes the regret on a diverging scale and the regime agreement for each method.
"""

import matplotlib

matplotlib.use("Agg")

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from pathlib import Path
from matplotlib.colors import ListedColormap
from matplotlib.lines import Line2D
import mo_gymnasium as mo_gym

from plot_utils import keep_last_run_per_seed

RESULTS = Path("results/minecart-v0")
NOTE = "clean"  # input file: pref_simplex_<algo>_<NOTE>.csv
# Where each method's CSV is read from: "" = results/minecart-v0/, otherwise that subfolder of it
SUBFOLDER = {"D3PO": "", "GPI-LS": "", "Envelope": ""}
ALGO_NAME = {
    "D3PO": "d3po",
    "GPI-LS": "gpi",
    "Envelope": "envelope",
}  # row label -> file name part, in row order


def method_files():
    """row label -> (tag used in the output file names, input CSV)."""
    out = {}
    for label, algo in ALGO_NAME.items():
        sub = SUBFOLDER.get(label, "")
        tag = f"{algo}_{sub or NOTE}"  # e.g. d3po_clean
        out[label] = (tag, RESULTS / sub / f"pref_simplex_{algo}_{NOTE}.csv")
    return out


METHODS = method_files()
GAMMA = 0.98  # discount factor of the Minecart reference front
N = 50  # grid resolution
RADIUS = 1.0 / N
INCLUDE_REFERENCE = (
    True  # first row of the combined figure: reference return for each preference
)
SHOW_COLORBARS = True  # combined figure; False if the caption states the ranges
REGRET_VMIN, REGRET_VMAX = -0.1, 1.1  # shared colour limits of the regret plots
EXTRA_PLOTS = False
right_angle = False

RETURN_VMIN = np.array([0.0, 0.0, -1.3398])
RETURN_VMAX = np.array([1.0455, 1.0449, -0.2492])
DOT_SIZE = (180 / N) ** 2  # single-method figures
COMBINED_DOT_SIZE = (130 / N) ** 2  # smaller panels in the combined figure

output_dir = Path("results/minecart-v0/csv")
output_dir.mkdir(parents=True, exist_ok=True)
saved = []


def save_fig(fig, path):
    fig.savefig(path, dpi=300, bbox_inches="tight")
    plt.close(fig)
    saved.append(path)


# Reference front, and its regimes (front points optimal for at least one preference,
# numbered by their share of the simplex)
front = np.array(mo_gym.make("minecart-v0").unwrapped.pareto_front(gamma=GAMMA))
fine = np.array(
    [
        (i / 800, j / 800, (800 - i - j) / 800)
        for i in range(801)
        for j in range(801 - i)
    ]
)
fine_opt = (fine @ front.T).argmax(axis=1)
regimes = sorted(np.unique(fine_opt), key=lambda k: -np.mean(fine_opt == k))

LO, HI = RETURN_VMIN, RETURN_VMAX

# Colour limits for the P5-P95 plots, pooled over all methods
pooled = pd.concat(
    [keep_last_run_per_seed(pd.read_csv(path)) for _, path in METHODS.values()],
    ignore_index=True,
)
P5 = [np.percentile(pooled[c], 5) for c in ["r0", "r1", "r2"]]
P95 = [np.percentile(pooled[c], 95) for c in ["r0", "r1", "r2"]]

# Uniform simplex grid and its 2-D projection
grid_points = np.array(
    [[i / N, j / N, (N - i - j) / N] for i in range(N + 1) for j in range(N + 1 - i)]
)
W = grid_points / (grid_points.sum(axis=1, keepdims=True) + 1e-12)


def projection_xy(w):
    if right_angle:
        return np.stack([w[:, 0], w[:, 1]], axis=1)
    v0, v1, v2 = (
        np.array([0.0, 0.0]),
        np.array([1.0, 0.0]),
        np.array([0.5, np.sqrt(3) / 2]),
    )
    return w[:, 0:1] * v0 + w[:, 1:2] * v1 + w[:, 2:3] * v2


XY = projection_xy(W)
x, y = XY[:, 0], XY[:, 1]


def weight_label(k, bold=False):
    """Label for the corner w_k = 1 (bold when it is the panel's own objective)."""
    s = rf"w_{k}=1"
    return rf"$\mathbf{{{s}}}$" if bold else rf"${s}$"


def axis_label(k, bold=False):
    s = rf"w_{k}"
    return rf"$\mathbf{{{s}}}$" if bold else rf"${s}$"


def decorate_axis(ax, obj=None, fontsize=None):
    """obj is the objective plotted in this panel; its weight label is drawn in bold."""
    ax.set_aspect("equal", adjustable="box")
    if right_angle:
        ax.set_xlim(-0.02, 1.02)
        ax.set_ylim(-0.02, 1.02)
        ax.set_xlabel(axis_label(0, obj == 0))
        ax.set_ylabel(axis_label(1, obj == 1))
        ticks = [0, 0.25, 0.5, 0.75, 1.0]
        ax.set_xticks(ticks)
        ax.set_yticks(ticks)
    else:
        kw = dict(transform=ax.transAxes, zorder=10)
        if fontsize:
            kw["fontsize"] = fontsize
        ax.text(0.02, 0.0, weight_label(0, obj == 0), ha="left", va="bottom", **kw)
        ax.text(0.98, 0.0, weight_label(1, obj == 1), ha="right", va="bottom", **kw)
        ax.text(0.50, 1.00, weight_label(2, obj == 2), ha="center", va="top", **kw)
        ax.set_xlim(-0.05, 1.05)
        ax.set_ylim(-0.05, np.sqrt(3) / 2.0 + 0.05)
        ax.set_xticks([])
        ax.set_yticks([])
    ax.grid(True, alpha=0.2)


def cbar_extend(vals, vmin, vmax):
    below, above = (vals < vmin).any(), (vals > vmax).any()
    return (
        "both" if below and above else "min" if below else "max" if above else "neither"
    )


def make_simplex_plot(vals_list, vmin_list, vmax_list, titles, filename):
    fig, axes = plt.subplots(1, 3, figsize=(18, 5))
    for i, ax in enumerate(axes):
        vals = vals_list[i]
        sc = ax.scatter(
            x,
            y,
            c=vals,
            cmap="viridis",
            s=DOT_SIZE,
            alpha=0.7,
            vmin=vmin_list[i],
            vmax=vmax_list[i],
        )
        decorate_axis(ax, obj=i)
        ax.set_title(titles[i])
        plt.colorbar(
            sc,
            ax=ax,
            label=f"Objective {i} return",
            extend=cbar_extend(vals, vmin_list[i], vmax_list[i]),
        )
    fig.tight_layout()
    save_fig(fig, filename)


def analyse(df):
    """Per-preference quantities, then everything binned onto the simplex grid."""
    W_raw = df[["w0", "w1", "w2"]].to_numpy()
    R_raw = df[["r0", "r1", "r2"]].to_numpy()
    R_raw_norm = np.clip(
        (R_raw - LO) / (HI - LO), 0.0, 1.0
    )  # same normalisation as CS / LS

    ref_opt_raw = (W_raw @ front.T).argmax(axis=1)
    reg = list(regimes) + [
        k for k in np.unique(ref_opt_raw) if k not in regimes
    ]  # thin regimes missed by the fine grid
    regime_of = {k: r for r, k in enumerate(reg)}
    n_reg = len(reg)

    # regret against the reference front (negative: realised utility above the approximate reference)
    regret_raw = (W_raw @ front.T).max(axis=1) - (W_raw * R_raw).sum(axis=1)

    # reference regime of each preference vs the regime whose reference point is closest to the realised return
    ref_regime_raw = np.array([regime_of[k] for k in ref_opt_raw])
    reg_norm = np.clip((front[reg] - LO) / (HI - LO), 0.0, 1.0)
    learned_regime_raw = np.linalg.norm(
        R_raw_norm[:, None, :] - reg_norm[None, :, :], axis=2
    ).argmin(axis=1)
    agree_raw = (learned_regime_raw == ref_regime_raw).astype(float)

    print(
        f"  {n_reg} regimes; mean regret vs reference {regret_raw.mean():.3f}; "
        f"preferences above the reference {np.mean(regret_raw < 0) * 100:.1f}%; "
        f"regime agreement {agree_raw.mean() * 100:.1f}%"
    )

    mean_vals, std_vals, norm_vals = [], [], []
    regret_vals, agree_vals, learned_vals = [], [], []
    for gp in grid_points:
        mask = np.abs(W_raw - gp).max(axis=1) < RADIUS
        if mask.sum() > 0:
            mean_vals.append(R_raw[mask].mean(axis=0))
            std_vals.append(R_raw[mask].std(axis=0))
            norm_vals.append(R_raw_norm[mask].mean(axis=0))
            regret_vals.append(regret_raw[mask].mean())
            agree_vals.append(agree_raw[mask].mean())
            learned_vals.append(
                np.bincount(learned_regime_raw[mask], minlength=n_reg).argmax()
            )  # most common regime
        else:
            nearest = np.abs(W_raw - gp).sum(axis=1).argmin()
            mean_vals.append(R_raw[nearest])
            std_vals.append(np.zeros(3))
            norm_vals.append(R_raw_norm[nearest])
            regret_vals.append(regret_raw[nearest])
            agree_vals.append(agree_raw[nearest])
            learned_vals.append(learned_regime_raw[nearest])

    return {
        "R": np.array(mean_vals),
        "R_std": np.array(std_vals),
        "R_norm": np.array(norm_vals),
        "regret": np.array(regret_vals),
        "agree": np.array(agree_vals),
        "learned": np.array(learned_vals),
        "regimes": reg,
    }


def plot_method(name, tag, res):
    suffix = f"_{tag}"
    R, R_std, R_norm = res["R"], res["R_std"], res["R_norm"]

    make_simplex_plot(
        [R[:, i] for i in range(3)],
        RETURN_VMIN,
        RETURN_VMAX,
        [f"Objective {i} mean return" for i in range(3)],
        output_dir / f"pref_simplex{suffix}_mean.png",
    )

    # normalised (0 = worst, 1 = best), the quantity CS and LS are computed on
    make_simplex_plot(
        [R_norm[:, i] for i in range(3)],
        [0.0] * 3,
        [1.0] * 3,
        [f"Objective {i} mean return (normalised)" for i in range(3)],
        output_dir / f"pref_simplex{suffix}_mean_norm.png",
    )

    make_simplex_plot(
        [np.clip(R[:, i], P5[i], P95[i]) for i in range(3)],
        P5,
        P95,
        [f"Objective {i} mean return (P5–P95 clipped)" for i in range(3)],
        output_dir / f"pref_simplex{suffix}_mean_p5_p95.png",
    )

    make_simplex_plot(
        [R_std[:, i] for i in range(3)],
        [0.0] * 3,
        [R_std[:, i].max() if R_std[:, i].max() > 0 else 1.0 for i in range(3)],
        [f"Objective {i} standard deviation" for i in range(3)],
        output_dir / f"pref_simplex{suffix}_std.png",
    )

    for i in range(3):
        fig, ax = plt.subplots(figsize=(6, 5))
        sc = ax.scatter(
            x,
            y,
            c=R[:, i],
            cmap="viridis",
            s=DOT_SIZE,
            alpha=0.7,
            vmin=RETURN_VMIN[i],
            vmax=RETURN_VMAX[i],
        )
        decorate_axis(ax, obj=i)
        ax.set_title(f"Objective {i} mean return")
        plt.colorbar(
            sc,
            ax=ax,
            label=f"Objective {i} return",
            extend=cbar_extend(R[:, i], RETURN_VMIN[i], RETURN_VMAX[i]),
        )
        fig.tight_layout()
        save_fig(fig, output_dir / f"pref_simplex{suffix}_obj{i}_raw.png")

    # Partition and regret against the reference front.
    # Reference partition: reference-front point that is optimal for each preference.
    # Learned partition: reference-front point closest to the binned mean return, objectives scaled by the front's range.
    reference_indices = np.argmax(W @ front.T, axis=1)
    mins, maxs = front.min(axis=0), front.max(axis=0)
    scale = np.where(maxs > mins, maxs - mins, 1.0)
    reference_norm = (front - mins) / scale
    learned_norm = (R - mins) / scale
    learned_indices = np.argmin(
        np.linalg.norm(learned_norm[:, None, :] - reference_norm[None, :, :], axis=2),
        axis=1,
    )

    fig, axes = plt.subplots(1, 2, figsize=(12, 5))
    for ax, idx, title in zip(
        axes,
        [reference_indices, learned_indices],
        ["Approximate reference partition", "Learned partition"],
    ):
        # both panels share the colour scale (one value per reference point)
        sc = ax.scatter(
            x,
            y,
            c=idx,
            s=DOT_SIZE,
            cmap="tab20",
            alpha=0.7,
            vmin=-0.5,
            vmax=len(front) - 0.5,
        )
        ax.set_title(title)
        decorate_axis(ax)
    plt.colorbar(
        sc, ax=axes, label="Reference solution index", ticks=np.arange(len(front))
    )
    save_fig(fig, output_dir / f"pref_partition{suffix}_mean.png")

    reference_utility = np.max(W @ front.T, axis=1)
    learned_utility = np.sum(W * R, axis=1)
    regret = reference_utility - learned_utility

    fig, ax = plt.subplots(figsize=(6, 5))
    # reversed map so that, as for the returns, yellow = good (low regret); same limits for every method
    sc = ax.scatter(
        x,
        y,
        c=regret,
        s=DOT_SIZE,
        cmap="viridis_r",
        alpha=0.7,
        vmin=REGRET_VMIN,
        vmax=REGRET_VMAX,
    )
    decorate_axis(ax)
    extend = cbar_extend(regret, REGRET_VMIN, REGRET_VMAX)
    plt.colorbar(
        sc, ax=ax, label="Reference-front regret (lower is better)", extend=extend
    )
    if extend != "neither":
        print(
            f"  WARNING: regret range [{regret.min():.3f}, {regret.max():.3f}] is outside "
            f"[{REGRET_VMIN}, {REGRET_VMAX}]: widen the limits"
        )
    fig.tight_layout()
    save_fig(fig, output_dir / f"pref_regret{suffix}_mean.png")

    # the same quantities as numbers, one row per grid preference
    csv_path = output_dir / f"pref_partition_regret{suffix}_mean.csv"
    pd.DataFrame(
        {
            "w0": W[:, 0],
            "w1": W[:, 1],
            "w2": W[:, 2],
            "regret": regret,
            "reference_index": reference_indices,
            "learned_index": learned_indices,
        }
    ).to_csv(csv_path, index=False)
    saved.append(csv_path)

    if EXTRA_PLOTS:
        plot_extras(tag, res)


def plot_extras(tag, res):
    suffix = f"_{tag}"
    regret_vals, agree_vals, learned_vals, reg = (
        res["regret"],
        res["agree"],
        res["learned"],
        res["regimes"],
    )
    n_reg = len(reg)
    regime_of = {k: r for r, k in enumerate(reg)}
    ref_vals = np.array([regime_of[k] for k in (grid_points @ front.T).argmax(axis=1)])

    # Regret on a diverging scale: red = worse than the reference, blue = above the approximate reference
    regret_lim = max(
        np.ceil(np.abs(np.percentile(regret_vals, [2, 98])).max() * 20) / 20, 0.05
    )
    fig, ax = plt.subplots(figsize=(6, 5))
    sc = ax.scatter(
        x,
        y,
        c=regret_vals,
        cmap="RdBu_r",
        s=DOT_SIZE,
        alpha=0.8,
        vmin=-regret_lim,
        vmax=regret_lim,
    )
    decorate_axis(ax)
    ax.set_title("Regret relative to the reference front")
    plt.colorbar(
        sc,
        ax=ax,
        label="Regret",
        extend=cbar_extend(regret_vals, -regret_lim, regret_lim),
    )
    fig.tight_layout()
    save_fig(fig, output_dir / f"pref_simplex{suffix}_regret.png")

    # Reference regime, realised regime (most common over the neighbourhood) and agreement between them
    regime_cmap = ListedColormap([plt.get_cmap("tab10")(i) for i in range(n_reg)])
    fig, axes = plt.subplots(1, 3, figsize=(18, 5))
    for ax, vals, title in zip(
        axes[:2],
        [ref_vals, learned_vals],
        ["Reference regime", "Realised regime (nearest reference point)"],
    ):
        ax.scatter(
            x,
            y,
            c=vals,
            cmap=regime_cmap,
            vmin=-0.5,
            vmax=n_reg - 0.5,
            s=DOT_SIZE,
            alpha=0.9,
        )
        for r in range(n_reg):
            if (vals == r).sum() >= 20:
                cx, cy = XY[vals == r].mean(axis=0)
                ax.text(
                    cx,
                    cy,
                    str(r + 1),
                    ha="center",
                    va="center",
                    fontsize=13,
                    fontweight="bold",
                )
        decorate_axis(ax)
        ax.set_title(title)
    handles = [
        Line2D(
            [0],
            [0],
            marker="o",
            linestyle="",
            color=regime_cmap(r),
            label=f"{r + 1}: ({front[k, 0]:.2f}, {front[k, 1]:.2f}, {front[k, 2]:.2f})",
        )
        for r, k in enumerate(reg)
    ]
    axes[0].legend(
        handles=handles,
        title="regime: (ore 1, ore 2, fuel)",
        loc="upper left",
        bbox_to_anchor=(0.0, -0.02),
        ncol=2,
        fontsize=7,
    )
    sc = axes[2].scatter(
        x, y, c=agree_vals, cmap="viridis", s=DOT_SIZE, alpha=0.8, vmin=0.0, vmax=1.0
    )
    decorate_axis(axes[2])
    axes[2].set_title("Agreement with the reference regime")
    plt.colorbar(sc, ax=axes[2], label="Share in the reference regime")
    fig.tight_layout()
    save_fig(fig, output_dir / f"pref_simplex{suffix}_partition.png")


def combined_figure(rows, vmin, vmax, col_labels, filename, single_colorbar=False):
    """rows: list of (name, returns of shape (n_points, 3)); one colour bar per column shared by all rows,
    or a single bar for the whole figure (when every column has the same limits)."""
    n_rows = len(rows)
    fig, axes = plt.subplots(
        n_rows,
        3,
        figsize=(3.5 * 3, 3.0 * n_rows + (0.8 if SHOW_COLORBARS else 0.2)),
        squeeze=False,
        layout="constrained",
    )
    mappables = [None] * 3
    for r, (name, vals) in enumerate(rows):
        for j in range(3):
            ax = axes[r, j]
            mappables[j] = ax.scatter(
                x,
                y,
                c=vals[:, j],
                cmap="viridis",
                s=COMBINED_DOT_SIZE,
                alpha=0.7,
                vmin=vmin[j],
                vmax=vmax[j],
            )
            decorate_axis(ax, obj=j, fontsize=8)
            if r == 0:
                ax.set_title(col_labels[j])
            if j == 0:
                ax.set_ylabel(name, fontsize=12)
    if SHOW_COLORBARS and single_colorbar:
        allv = np.concatenate([v.ravel() for _, v in rows])
        fig.colorbar(
            mappables[0],
            ax=axes,
            orientation="horizontal",
            shrink=0.5,
            pad=0.02,
            aspect=40,
            extend=cbar_extend(allv, vmin[0], vmax[0]),
        )
    elif SHOW_COLORBARS:
        for j in range(3):
            allv = np.concatenate([v[:, j] for _, v in rows])
            fig.colorbar(
                mappables[j],
                ax=axes[:, j],
                orientation="horizontal",
                shrink=0.85,
                pad=0.02,
                aspect=30,
                extend=cbar_extend(allv, vmin[j], vmax[j]),
            )
    save_fig(fig, filename)


def main():
    rows = []
    for name, (tag, path) in METHODS.items():
        if not path.is_file():
            print(f"Skipping {name}: {path} not found")
            continue
        df = keep_last_run_per_seed(pd.read_csv(path))
        print(
            f"{name}: {df.run_id.nunique()} runs, seeds {sorted(df.training_seed.unique())}"
        )
        res = analyse(df)
        plot_method(name, tag, res)
        rows.append((name, res["R"]))
    if not rows:
        raise SystemExit("No pref_simplex files found.")

    # Reference: the return of the reference solution selected for each preference, in the same layout,
    # colour limits and normalisation as the methods
    R_ref = front[(W @ front.T).argmax(axis=1)]
    R_ref_norm = np.clip((R_ref - LO) / (HI - LO), 0.0, 1.0)
    make_simplex_plot(
        [R_ref[:, i] for i in range(3)],
        RETURN_VMIN,
        RETURN_VMAX,
        [f"Reference: objective {i} return" for i in range(3)],
        output_dir / "pref_simplex_reference_mean.png",
    )
    make_simplex_plot(
        [R_ref_norm[:, i] for i in range(3)],
        [0.0] * 3,
        [1.0] * 3,
        [f"Reference: objective {i} return (normalised)" for i in range(3)],
        output_dir / "pref_simplex_reference_mean_norm.png",
    )

    # Combined figure: one row per method (and the reference), shared colour limits
    if INCLUDE_REFERENCE:
        rows.insert(0, ("Reference", R_ref))
    cols = [f"Objective {j} return" for j in range(3)]
    combined_figure(
        rows, RETURN_VMIN, RETURN_VMAX, cols, output_dir / "pref_simplex_all_mean.png"
    )
    norm_rows = [(n, np.clip((R - LO) / (HI - LO), 0.0, 1.0)) for n, R in rows]
    combined_figure(
        norm_rows,
        [0.0] * 3,
        [1.0] * 3,
        [c + " (normalised)" for c in cols],
        output_dir / "pref_simplex_all_mean_norm.png",
        single_colorbar=True,
    )

    print()
    for path in saved:
        print(f"Saved: {path}")


if __name__ == "__main__":
    main()
