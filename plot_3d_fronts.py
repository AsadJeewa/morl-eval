import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import mo_gymnasium as mo_gym
from pathlib import Path

from morl_baselines.common.pareto import filter_pareto_dominated
from plot_utils import METHOD_COLOURS, keep_last_run_per_seed, legend_in_method_order

import matplotlib

matplotlib.use("Agg")

ENV_ID = "minecart-v0"
GAMMA = 0.98

RESULTS = Path("results/minecart-v0")
NOTE = "clean"  # input file: pref_simplex_<algo>_<NOTE>.csv
# Where each method's CSV is read from: "" = results/minecart-v0/, otherwise that subfolder of it
SUBFOLDER = {"D3PO": "", "GPI-LS": "", "Envelope": ""}
ALGO_NAME = {
    "D3PO": "d3po",
    "GPI-LS": "gpi",
    "Envelope": "envelope",
}  # row label -> file name part, in row order
TAG = ""  # suffix of the output files, e.g. "softmax" -> minecart_front_comparison_3d_softmax.png
SFX = f"_{TAG}" if TAG else ""


def algo_file(algo):
    return RESULTS / SUBFOLDER[algo] / f"pref_simplex_{ALGO_NAME[algo]}_{NOTE}.csv"


OUTPUT_DIR = RESULTS / "fronts"
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)


def load_algorithm_returns(file_path):
    df = pd.read_csv(file_path)

    df = keep_last_run_per_seed(df)

    return df[["r0", "r1", "r2"]].to_numpy()


def get_front(points):
    return np.array(list(filter_pareto_dominated(points)))


def point_in_front(point, front, atol=1e-6):
    return np.any(
        np.all(
            np.isclose(
                front,
                point,
                atol=atol,
            ),
            axis=1,
        )
    )


def barycentric_3d_to_2d(weights):
    v0 = np.array([0.0, 0.0])
    v1 = np.array([1.0, 0.0])
    v2 = np.array([0.5, np.sqrt(3) / 2])

    return weights[:, 0:1] * v0 + weights[:, 1:2] * v1 + weights[:, 2:3] * v2


def simplex_weights(n=101):
    weights = []

    grid = np.linspace(0, 1, n)

    for w0 in grid:
        for w1 in grid:
            w2 = 1.0 - w0 - w1

            if w2 >= -1e-10:
                weights.append(
                    [
                        w0,
                        w1,
                        max(w2, 0.0),
                    ]
                )

    return np.array(weights)


def plot_3d_fronts(
    reference_front,
    gpi_front,
    envelope_front,
    d3po_front,
    augmented_front,
):
    fig = plt.figure(figsize=(9, 7))
    ax = fig.add_subplot(111, projection="3d")

    # ax.scatter(
    #     reference_front[:, 0],
    #     reference_front[:, 1],
    #     reference_front[:, 2],
    #     label="Heuristic reference",
    #     marker="o",
    #     s=30,
    #     alpha=0.25,
    #     depthshade=False,
    # )

    ax.scatter(
        gpi_front[:, 0],
        gpi_front[:, 1],
        gpi_front[:, 2],
        label="GPI-LS",
        color=METHOD_COLOURS["GPI-LS"],
        marker="s",
        s=35,
        alpha=0.65,
        depthshade=False,
    )

    ax.scatter(
        envelope_front[:, 0],
        envelope_front[:, 1],
        envelope_front[:, 2],
        label="Envelope",
        color=METHOD_COLOURS["Envelope"],
        marker="^",
        s=45,
        alpha=0.65,
        depthshade=False,
    )

    ax.scatter(
        d3po_front[:, 0],
        d3po_front[:, 1],
        d3po_front[:, 2],
        label=r"D$^3$PO",
        color=METHOD_COLOURS["D3PO"],
        marker="x",
        s=55,
        alpha=0.9,
        linewidths=1.5,
        depthshade=False,
    )

    # ax.scatter(
    #     augmented_front[:, 0],
    #     augmented_front[:, 1],
    #     augmented_front[:, 2],
    #     label="Augmented front",
    #     marker="*",
    #     s=70,
    #     alpha=0.9,
    #     depthshade=False,
    # )

    ax.set_xlabel("Objective 0")
    ax.set_ylabel("Objective 1")
    ax.set_zlabel("Objective 2")

    legend_in_method_order(ax, first=("Heuristic reference", "Augmented front"))

    plt.tight_layout()

    path = OUTPUT_DIR / f"minecart_front_comparison_3d{SFX}.png"
    plt.savefig(
        path,
        dpi=300,
    )

    plt.close()

    print(f"Saved: {path}")


def plot_pairwise_fronts(
    reference_front,
    gpi_front,
    envelope_front,
    d3po_front,
    augmented_front,
):
    pairs = [
        (0, 1),
        (0, 2),
        (1, 2),
    ]

    fig, axes = plt.subplots(
        1,
        3,
        figsize=(15, 4),
    )

    for ax, (i, j) in zip(axes, pairs):
        ax.scatter(
            reference_front[:, i],
            reference_front[:, j],
            label="Heuristic reference",
            color="grey",
            marker="o",
            s=25,
            alpha=0.2,
            zorder=1,
        )

        ax.scatter(
            gpi_front[:, i],
            gpi_front[:, j],
            label="GPI-LS",
            color=METHOD_COLOURS["GPI-LS"],
            marker="s",
            s=30,
            alpha=0.65,
            zorder=2,
        )

        ax.scatter(
            envelope_front[:, i],
            envelope_front[:, j],
            label="Envelope",
            color=METHOD_COLOURS["Envelope"],
            marker="^",
            s=40,
            alpha=0.65,
            zorder=3,
        )

        ax.scatter(
            d3po_front[:, i],
            d3po_front[:, j],
            label=r"D$^3$PO",
            color=METHOD_COLOURS["D3PO"],
            marker="x",
            s=50,
            alpha=0.9,
            linewidths=1.5,
            zorder=4,
        )

        ax.scatter(
            augmented_front[:, i],
            augmented_front[:, j],
            label="Augmented front",
            color="black",
            marker="*",
            s=65,
            alpha=0.9,
            zorder=5,
        )

        ax.set_xlabel(f"Objective {i}")
        ax.set_ylabel(f"Objective {j}")

        ax.grid(alpha=0.3)

    legend_in_method_order(axes[0], first=("Heuristic reference", "Augmented front"))

    plt.tight_layout()

    path = OUTPUT_DIR / f"minecart_front_comparison_pairs{SFX}.png"
    plt.savefig(
        path,
        dpi=300,
    )

    plt.close()

    print(f"Saved: {path}")


def plot_3d_algorithm_fronts(
    gpi_front,
    envelope_front,
    d3po_front,
):
    fig = plt.figure(figsize=(9, 7))
    ax = fig.add_subplot(111, projection="3d")

    ax.scatter(
        gpi_front[:, 0],
        gpi_front[:, 1],
        gpi_front[:, 2],
        label="GPI-LS",
        color=METHOD_COLOURS["GPI-LS"],
        marker="s",
        s=35,
        alpha=0.7,
        depthshade=False,
    )

    ax.scatter(
        envelope_front[:, 0],
        envelope_front[:, 1],
        envelope_front[:, 2],
        label="Envelope",
        color=METHOD_COLOURS["Envelope"],
        marker="^",
        s=45,
        alpha=0.7,
        depthshade=False,
    )

    ax.scatter(
        d3po_front[:, 0],
        d3po_front[:, 1],
        d3po_front[:, 2],
        label=r"D$^3$PO",
        color=METHOD_COLOURS["D3PO"],
        marker="x",
        s=55,
        alpha=0.95,
        linewidths=1.5,
        depthshade=False,
    )

    ax.set_xlabel("Objective 0")
    ax.set_ylabel("Objective 1")
    ax.set_zlabel("Objective 2")

    legend_in_method_order(ax, first=("Heuristic reference", "Augmented front"))

    plt.tight_layout()

    path = OUTPUT_DIR / f"minecart_algorithm_fronts_3d{SFX}.png"
    plt.savefig(
        path,
        dpi=300,
    )

    plt.close()

    print(f"Saved: {path}")


def plot_pairwise_algorithm_fronts(
    gpi_front,
    envelope_front,
    d3po_front,
):
    pairs = [
        (0, 1),
        (0, 2),
        (1, 2),
    ]

    fig, axes = plt.subplots(
        1,
        3,
        figsize=(15, 4),
    )

    for ax, (i, j) in zip(axes, pairs):
        ax.scatter(
            gpi_front[:, i],
            gpi_front[:, j],
            label="GPI-LS",
            color=METHOD_COLOURS["GPI-LS"],
            marker="s",
            s=30,
            alpha=0.7,
            zorder=1,
        )

        ax.scatter(
            envelope_front[:, i],
            envelope_front[:, j],
            label="Envelope",
            color=METHOD_COLOURS["Envelope"],
            marker="^",
            s=40,
            alpha=0.7,
            zorder=2,
        )

        ax.scatter(
            d3po_front[:, i],
            d3po_front[:, j],
            label=r"D$^3$PO",
            color=METHOD_COLOURS["D3PO"],
            marker="x",
            s=50,
            alpha=0.95,
            linewidths=1.5,
            zorder=3,
        )

        ax.set_xlabel(f"Objective {i}")
        ax.set_ylabel(f"Objective {j}")

        ax.grid(alpha=0.3)

    legend_in_method_order(axes[0], first=("Heuristic reference", "Augmented front"))

    plt.tight_layout()

    path = OUTPUT_DIR / f"minecart_algorithm_fronts_pairs{SFX}.png"
    plt.savefig(
        path,
        dpi=300,
    )

    plt.close()

    print(f"Saved: {path}")


def plot_reference_utility_gap(
    reference_front,
    augmented_front,
):
    weights = simplex_weights(n=101)

    reference_utility = np.max(
        weights @ reference_front.T,
        axis=1,
    )

    augmented_utility = np.max(
        weights @ augmented_front.T,
        axis=1,
    )

    utility_gap = augmented_utility - reference_utility

    coords = barycentric_3d_to_2d(weights)

    fig, ax = plt.subplots(figsize=(6, 5))

    sc = ax.scatter(
        coords[:, 0],
        coords[:, 1],
        c=utility_gap,
        s=12,
        cmap="viridis",
        alpha=0.8,
    )

    ax.set_aspect(
        "equal",
        adjustable="box",
    )

    ax.set_xlim(
        -0.03,
        1.03,
    )

    ax.set_ylim(
        -0.03,
        np.sqrt(3) / 2 + 0.03,
    )

    ax.text(
        0.0,
        -0.035,
        "w0=1",
        ha="center",
        va="top",
    )

    ax.text(
        1.0,
        -0.035,
        "w1=1",
        ha="center",
        va="top",
    )

    ax.text(
        0.5,
        np.sqrt(3) / 2 + 0.02,
        "w2=1",
        ha="center",
        va="bottom",
    )

    ax.set_xticks([])
    ax.set_yticks([])

    plt.colorbar(
        sc,
        ax=ax,
        label="Augmented-reference utility gain",
    )

    plt.tight_layout()

    path = OUTPUT_DIR / f"minecart_reference_utility_gap{SFX}.png"
    plt.savefig(
        path,
        dpi=300,
    )

    plt.close()

    print(f"Saved: {path}")

    return utility_gap


def main():
    env = mo_gym.make(ENV_ID)

    reference_front = np.array(env.unwrapped.pareto_front(gamma=GAMMA))

    gpi_returns = load_algorithm_returns(algo_file("GPI-LS"))

    envelope_returns = load_algorithm_returns(algo_file("Envelope"))

    d3po_returns = load_algorithm_returns(algo_file("D3PO"))

    gpi_front = get_front(gpi_returns)

    envelope_front = get_front(envelope_returns)

    d3po_front = get_front(d3po_returns)

    all_points = np.vstack(
        [
            reference_front,
            gpi_front,
            envelope_front,
            d3po_front,
        ]
    )

    augmented_front = get_front(all_points)

    new_points = np.array(
        [
            point
            for point in augmented_front
            if not point_in_front(
                point,
                reference_front,
            )
        ]
    )

    print(
        "Heuristic reference front:",
        len(reference_front),
    )

    print(
        "GPI-LS front:",
        len(gpi_front),
    )

    print(
        "Envelope front:",
        len(envelope_front),
    )

    print(
        "D3PO front:",
        len(d3po_front),
    )

    print(
        "Augmented front:",
        len(augmented_front),
    )

    print(
        "New augmented nondominated points:",
        len(new_points),
    )

    plot_3d_fronts(
        reference_front,
        gpi_front,
        envelope_front,
        d3po_front,
        augmented_front,
    )

    plot_pairwise_fronts(
        reference_front,
        gpi_front,
        envelope_front,
        d3po_front,
        augmented_front,
    )

    plot_3d_algorithm_fronts(
        gpi_front,
        envelope_front,
        d3po_front,
    )

    plot_pairwise_algorithm_fronts(
        gpi_front,
        envelope_front,
        d3po_front,
    )

    utility_gap = plot_reference_utility_gap(
        reference_front,
        augmented_front,
    )

    print(
        "Mean augmented utility gain:",
        utility_gap.mean(),
    )

    print(
        "Maximum augmented utility gain:",
        utility_gap.max(),
    )

    print(
        "Fraction of preference space improved:",
        np.mean(utility_gap > 1e-6),
    )

    env.close()


if __name__ == "__main__":
    main()
