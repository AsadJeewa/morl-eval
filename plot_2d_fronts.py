import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from pathlib import Path

from plot_utils import METHOD_COLOURS, keep_last_run_per_seed, legend_in_method_order

import matplotlib

matplotlib.use("Agg")

GAMMA = 0.99

# Files must all be evaluated at GAMMA (use the cleaned files, not the raw mixed ones)
RESULTS = Path("results/deep-sea-treasure-v0")
NOTE = "clean"  # input file: pref_line_<algo>_<NOTE>.csv
# Where each method's CSV is read from: "" = results/deep-sea-treasure-v0/, otherwise that subfolder of it
SUBFOLDER = {"D3PO": "", "GPI-LS": "", "Envelope": ""}
ALGO_NAME = {
    "D3PO": "d3po",
    "GPI-LS": "gpi",
    "Envelope": "envelope",
}  # row label -> file name part, in row order
TAG = ""  # suffix of the output files, e.g. "softmax" -> dst_algorithm_fronts_outcome_space_softmax.png
SFX = f"_{TAG}" if TAG else ""


def algo_file(algo):
    return RESULTS / SUBFOLDER[algo] / f"pref_line_{ALGO_NAME[algo]}_{NOTE}.csv"


# Max distance (in return space) for a row to count as reaching a treasure.
# Rows further away (e.g. timeouts at about (0, -63)) are dropped.
TOL = 0.5

OUTPUT_DIR = RESULTS / "fronts"
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)


TREASURES = np.array(
    [
        0.7,
        8.2,
        11.5,
        14.0,
        15.1,
        16.1,
        19.6,
        20.3,
        22.4,
        23.7,
    ]
)

STEPS = np.array(
    [
        1,
        3,
        5,
        7,
        8,
        9,
        13,
        14,
        17,
        19,
    ]
)


def get_dst_treasure_returns(gamma):
    treasure_returns = gamma ** (STEPS - 1) * TREASURES

    if gamma == 1.0:
        time_returns = -STEPS.astype(float)
    else:
        time_returns = -(1 - gamma**STEPS) / (1 - gamma)

    return np.column_stack(
        (
            treasure_returns,
            time_returns,
        )
    )


def load_algorithm_returns(file_path):
    df = pd.read_csv(file_path)

    df = keep_last_run_per_seed(df)

    return df[["r0", "r1"]].to_numpy()


def classify_dst_returns(returns, gamma, tol=TOL):
    theoretical_returns = get_dst_treasure_returns(gamma)

    distances = np.linalg.norm(
        returns[:, None, :] - theoretical_returns[None, :, :],
        axis=2,
    )

    treasure_indices = np.argmin(
        distances,
        axis=1,
    )

    # drop rows that do not match any treasure (e.g. timeouts)
    valid = distances.min(axis=1) <= tol
    n_dropped = int((~valid).sum())
    treasure_indices = treasure_indices[valid]

    outcomes = np.column_stack(
        (
            TREASURES[treasure_indices],
            STEPS[treasure_indices],
        )
    )

    return outcomes, n_dropped


def unique_outcomes(outcomes):
    return np.unique(
        outcomes,
        axis=0,
    )


def plot_algorithm_fronts(
    gpi_outcomes,
    envelope_outcomes,
    d3po_outcomes,
):
    plt.figure(figsize=(7, 5))

    plt.scatter(
        TREASURES,
        STEPS,
        label="DST Pareto front",
        color="grey",
        marker="o",
        s=70,
        alpha=0.25,
        zorder=1,
    )

    plt.scatter(
        gpi_outcomes[:, 0],
        gpi_outcomes[:, 1],
        label="GPI-LS",
        color=METHOD_COLOURS["GPI-LS"],
        marker="s",
        s=45,
        alpha=0.75,
        zorder=2,
    )

    plt.scatter(
        envelope_outcomes[:, 0],
        envelope_outcomes[:, 1],
        label="Envelope",
        color=METHOD_COLOURS["Envelope"],
        marker="^",
        s=55,
        alpha=0.75,
        zorder=3,
    )

    plt.scatter(
        d3po_outcomes[:, 0],
        d3po_outcomes[:, 1],
        label=r"D$^3$PO",
        color=METHOD_COLOURS["D3PO"],
        marker="x",
        s=65,
        alpha=0.95,
        linewidths=1.5,
        zorder=4,
    )

    plt.xlabel("Treasure value")

    plt.ylabel("Steps")

    plt.xticks(
        TREASURES,
        [f"{t:g}" for t in TREASURES],
        rotation=45,
    )

    plt.yticks(STEPS)

    plt.gca().invert_yaxis()

    plt.grid(alpha=0.3)

    legend_in_method_order(plt.gca(), first=("DST Pareto front",))

    plt.tight_layout()

    path = OUTPUT_DIR / f"dst_algorithm_fronts_outcome_space{SFX}.png"
    plt.savefig(
        path,
        dpi=300,
    )

    plt.close()

    print(f"Saved: {path}")


def plot_algorithm_fronts_only(
    gpi_outcomes,
    envelope_outcomes,
    d3po_outcomes,
):
    plt.figure(figsize=(7, 5))

    plt.scatter(
        gpi_outcomes[:, 0],
        gpi_outcomes[:, 1],
        label="GPI-LS",
        color=METHOD_COLOURS["GPI-LS"],
        marker="s",
        s=45,
        alpha=0.75,
        zorder=1,
    )

    plt.scatter(
        envelope_outcomes[:, 0],
        envelope_outcomes[:, 1],
        label="Envelope",
        color=METHOD_COLOURS["Envelope"],
        marker="^",
        s=55,
        alpha=0.75,
        zorder=2,
    )

    plt.scatter(
        d3po_outcomes[:, 0],
        d3po_outcomes[:, 1],
        label=r"D$^3$PO",
        color=METHOD_COLOURS["D3PO"],
        marker="x",
        s=65,
        alpha=0.95,
        linewidths=1.5,
        zorder=3,
    )

    plt.xlabel("Treasure value")

    plt.ylabel("Steps")

    plt.xticks(
        TREASURES,
        [f"{t:g}" for t in TREASURES],
        rotation=45,
    )

    plt.yticks(STEPS)

    plt.gca().invert_yaxis()

    plt.grid(alpha=0.3)

    legend_in_method_order(plt.gca(), first=("DST Pareto front",))

    plt.tight_layout()

    path = OUTPUT_DIR / f"dst_algorithm_fronts_only_outcome_space{SFX}.png"
    plt.savefig(
        path,
        dpi=300,
    )

    plt.close()

    print(f"Saved: {path}")


def main():
    gpi_returns = load_algorithm_returns(algo_file("GPI-LS"))

    envelope_returns = load_algorithm_returns(algo_file("Envelope"))

    d3po_returns = load_algorithm_returns(algo_file("D3PO"))

    gpi_outcomes, gpi_dropped = classify_dst_returns(
        gpi_returns,
        GAMMA,
    )

    envelope_outcomes, envelope_dropped = classify_dst_returns(
        envelope_returns,
        GAMMA,
    )

    d3po_outcomes, d3po_dropped = classify_dst_returns(
        d3po_returns,
        GAMMA,
    )

    gpi_outcomes = unique_outcomes(gpi_outcomes)

    envelope_outcomes = unique_outcomes(envelope_outcomes)

    d3po_outcomes = unique_outcomes(d3po_outcomes)

    print(
        "DST Pareto outcomes:",
        len(TREASURES),
    )

    print(
        "GPI-LS outcomes:",
        len(gpi_outcomes),
        f"(dropped {gpi_dropped} non-treasure rows)",
    )

    print(
        "Envelope outcomes:",
        len(envelope_outcomes),
        f"(dropped {envelope_dropped} non-treasure rows)",
    )

    print(
        "D3PO outcomes:",
        len(d3po_outcomes),
        f"(dropped {d3po_dropped} non-treasure rows)",
    )

    print("\nGPI-LS:")

    print(gpi_outcomes)

    print("\nEnvelope:")

    print(envelope_outcomes)

    print("\nD3PO:")

    print(d3po_outcomes)

    plot_algorithm_fronts(
        gpi_outcomes,
        envelope_outcomes,
        d3po_outcomes,
    )

    plot_algorithm_fronts_only(
        gpi_outcomes,
        envelope_outcomes,
        d3po_outcomes,
    )


if __name__ == "__main__":
    main()
