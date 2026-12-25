import numpy as np
import pandas as pd
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.colors import ListedColormap
from matplotlib.patches import Patch
from pathlib import Path

GAMMA = 0.99
INTERVAL_GAMMAS = [1.0, 0.99]  # panels of the supported-intervals figure
TOL = 0.5  # max distance (return space) to count as reaching a treasure
N_BINS = 200  # resolution of the preference axis for the strip plot

RESULTS = Path("results/deep-sea-treasure-v0")
NOTE = "clean"  # input file: pref_line_<algo>_<NOTE>.csv
# Where each method's CSV is read from: "" = results/deep-sea-treasure-v0/, otherwise that subfolder of it
SUBFOLDER = {"D3PO": "", "GPI-LS": "", "Envelope": ""}
ALGO_NAME = {
    "D3PO": "d3po",
    "GPI-LS": "gpi",
    "Envelope": "envelope",
}  # row label -> file name part, in row order
LABEL = {"D3PO": r"D$^3$PO", "GPI-LS": "GPI-LS", "Envelope": "Envelope"}
TAG = (
    ""  # suffix of the output files, e.g. "softmax" -> dst_partition_strips_softmax.png
)
SFX = f"_{TAG}" if TAG else ""
FILES = {  # order of the rows in the figures (same as the table columns)
    LABEL[a]: RESULTS / SUBFOLDER[a] / f"pref_line_{ALGO_NAME[a]}_{NOTE}.csv"
    for a in ALGO_NAME
}
OUT = RESULTS / "fronts"
OUT.mkdir(parents=True, exist_ok=True)
SAVED = []  # paths of the files written, printed at the end

TREASURES = np.array([0.7, 8.2, 11.5, 14.0, 15.1, 16.1, 19.6, 20.3, 22.4, 23.7])
STEPS = np.array([1, 3, 5, 7, 8, 9, 13, 14, 17, 19])
K = len(TREASURES)


def treasure_returns(gamma):
    r0 = gamma ** (STEPS - 1) * TREASURES
    r1 = -STEPS.astype(float) if gamma == 1.0 else -(1 - gamma**STEPS) / (1 - gamma)
    return np.column_stack((r0, r1))


def reference_partition(t, gamma):
    """Index of the treasure maximising w0*r0 + (1-w0)*r1 for each w0."""
    R = treasure_returns(gamma)
    W = np.column_stack([t, 1 - t])
    return np.argmax(W @ R.T, axis=1)


def keep_last_run_per_seed(df):
    last = (
        df[["training_seed", "run_id"]]
        .drop_duplicates()
        .groupby("training_seed", as_index=False)
        .tail(1)
    )
    return df.merge(last, on=["training_seed", "run_id"], how="inner")


def classify(df, gamma, tol=TOL):
    """Nearest treasure per row; -1 if no treasure is within tol (e.g. timeouts)."""
    R = treasure_returns(gamma)
    pts = df[["r0", "r1"]].to_numpy(float)
    d = np.linalg.norm(pts[:, None, :] - R[None, :, :], axis=2)
    idx = d.argmin(axis=1)
    idx[d.min(axis=1) > tol] = -1
    return idx


def load(path):
    df = keep_last_run_per_seed(pd.read_csv(path))
    df = df.copy()
    df["cls"] = classify(df, GAMMA)
    df["ref"] = reference_partition(df["t"].to_numpy(), GAMMA)
    return df


def reference_intervals(gamma):
    t = np.linspace(0, 1, 100001)
    ref = reference_partition(t, gamma)
    out = {}
    for k in range(K):
        m = np.where(ref == k)[0]
        out[k] = (t[m[0]], t[m[-1]]) if len(m) else None
    return out


def strip(df):
    """Modal treasure per preference bin (across seeds and weights in the bin)."""
    bins = np.minimum((df["t"].to_numpy() * N_BINS).astype(int), N_BINS - 1)
    out = np.full(N_BINS, np.nan)
    for b in range(N_BINS):
        c = df["cls"].to_numpy()[bins == b]
        if len(c):
            vals, counts = np.unique(c, return_counts=True)
            out[b] = vals[counts.argmax()]
    return out


ROW_H = 0.6  # inches per row: identical in every figure and for every row


def row_label(ax, text):
    """Row label centred exactly on the row (axes coordinates), independent of tick/ylabel logic."""
    ax.set_ylim(0, 1)
    ax.set_yticks([])
    ax.text(
        -0.012,
        0.5,
        text,
        transform=ax.transAxes,
        ha="right",
        va="center",
        multialignment="right",
        fontsize=9,
        clip_on=False,
    )


def make_rows_fig(n_rows):
    """Figure with n_rows equal-height rows (reference + algorithms) sharing the w0 axis."""
    fig, axes = plt.subplots(
        n_rows,
        1,
        figsize=(9, ROW_H * n_rows + 1.2),
        gridspec_kw={"height_ratios": [1] * n_rows},
        sharex=True,
    )
    fig.subplots_adjust(bottom=0.2, left=0.2, hspace=0.15)
    for ax in axes[:-1]:
        ax.tick_params(axis="x", which="both", length=0)
    return fig, axes


def draw_reference_row(ax, ref_int, base, label_text=True):
    for k in range(K):
        iv = ref_int[k]
        ax.axvspan(iv[0], iv[1], color=base[k], alpha=1.0)
        if label_text and iv[1] - iv[0] > 0.025:
            ax.text(
                (iv[0] + iv[1]) / 2,
                0.5,
                f"T{k + 1}",
                ha="center",
                va="center",
                fontsize=8,
            )
    row_label(ax, "Optimal\ntreasure")
    ax.set_xlim(0, 1)


def plot_strips(data, ref_int):
    """Which treasure each algorithm reaches at each preference (one colour per treasure)."""
    names = list(data.keys())
    base = plt.cm.tab10(np.linspace(0, 1, 10))
    cmap = ListedColormap(
        np.vstack([[0.0, 0.0, 0.0, 1.0], base])
    )  # 0 = none (black), 1..10 = T1..T10

    fig, axes = make_rows_fig(len(names) + 1)
    draw_reference_row(axes[0], ref_int, base)

    for ax, name in zip(axes[1:], names):
        s = strip(data[name])
        img = np.where(np.isnan(s), np.nan, s + 1)  # none(-1)->0, T1->1 ...
        ax.imshow(
            img[None, :],
            aspect="auto",
            cmap=cmap,
            vmin=0,
            vmax=10,
            extent=[0, 1, 0, 1],
            interpolation="nearest",
        )
        row_label(ax, name)
    axes[-1].set_xlabel(r"Treasure value weight $w_0$")
    handles = [Patch(color=base[k], label=f"T{k + 1}") for k in range(K)]
    handles.append(Patch(color="black", label="none"))
    fig.legend(
        handles=handles,
        ncol=11,
        loc="lower center",
        fontsize=7,
        frameon=False,
        handletextpad=0.3,
        columnspacing=0.8,
    )
    path = OUT / f"dst_partition_strips{SFX}.png"
    fig.savefig(path, dpi=300, bbox_inches="tight")
    plt.close(fig)
    SAVED.append(path)


def plot_match(data, ref_int):
    """Simple view: reference treasure per preference, then green/red strips for right/wrong treasure."""
    t_mid = (np.arange(N_BINS) + 0.5) / N_BINS
    ref_bins = reference_partition(t_mid, GAMMA)
    names = list(data.keys())
    base = plt.cm.tab10(np.linspace(0, 1, 10))

    fig, axes = make_rows_fig(len(names) + 1)
    draw_reference_row(axes[0], ref_int, base)

    green, red, black = "#2ca02c", "#d62728", "black"
    for ax, name in zip(axes[1:], names):
        df = data[name]
        modal = strip(df)
        colors = []
        for b in range(N_BINS):
            if np.isnan(modal[b]):
                colors.append((1, 1, 1, 1))
            elif modal[b] == -1:
                colors.append(black)
            elif modal[b] == ref_bins[b]:
                colors.append(green)
            else:
                colors.append(red)
        agree = (df["cls"] == df["ref"]).mean()
        ax.imshow(
            np.array([matplotlib.colors.to_rgba(c) for c in colors])[None, :, :],
            aspect="auto",
            extent=[0, 1, 0, 1],
            interpolation="nearest",
        )
        row_label(ax, f"{name}\n{agree:.0%} correct")
    axes[-1].set_xlabel(r"Treasure value weight $w_0$")
    handles = [
        Patch(color=green, label="reaches the optimal treasure"),
        Patch(color=red, label="reaches a different treasure"),
        Patch(color="black", label="reaches no treasure"),
    ]
    fig.legend(handles=handles, ncol=3, loc="lower center", fontsize=8, frameon=False)
    path = OUT / f"dst_partition_match{SFX}.png"
    fig.savefig(path, dpi=300, bbox_inches="tight")
    plt.close(fig)
    SAVED.append(path)


def plot_intervals():
    """Supported preference intervals: treasure that is optimal at each w0, one panel per discount factor."""
    base = plt.cm.tab10(
        np.linspace(0, 1, 10)
    )  # same treasure colours as the other figures
    fig, axes = plt.subplots(1, len(INTERVAL_GAMMAS), figsize=(12, 3), sharey=True)
    for ax, gamma in zip(axes, INTERVAL_GAMMAS):
        iv_all = reference_intervals(gamma)
        for k in range(K):
            iv = iv_all[k]
            if iv is None:  # never strictly optimal (T8 at gamma = 1)
                continue
            ax.barh(k, iv[1] - iv[0], left=iv[0], height=1.0, color=base[k])
        ax.set_xlim(0, 1)
        ax.set_ylim(-0.5, K - 0.5)
        ax.set_yticks(range(K))
        ax.set_yticklabels([f"T{k + 1}" for k in range(K)])
        ax.set_xlabel(r"Treasure value weight $w_0$")
        ax.set_title(rf"$\gamma={gamma:g}$")
        ax.grid(axis="x", alpha=0.3)
        ax.set_axisbelow(True)
    axes[0].set_ylabel("Treasure")
    fig.tight_layout()
    path = OUT / "dst_supported_preference_intervals.png"
    fig.savefig(path, dpi=300)
    plt.close(fig)
    SAVED.append(path)


def per_treasure_table(name, df, ref_int):
    rows = []
    for k in range(K):
        in_ref = df["ref"] == k  # weights where k is optimal
        picked = df["cls"] == k  # weights where the policy reaches k
        recall = (picked & in_ref).sum() / in_ref.sum() if in_ref.sum() else np.nan
        precision = (picked & in_ref).sum() / picked.sum() if picked.sum() else np.nan
        lo, hi = ref_int[k] if ref_int[k] else (np.nan, np.nan)
        rows.append(
            {
                "algo": name.replace("$", "").replace("^", ""),
                "treasure": k + 1,
                "ref_lo": lo,
                "ref_hi": hi,
                "ref_width": hi - lo if ref_int[k] else 0.0,
                "reached_at_ref_weights": recall,  # share of its optimal weights where it picks k
                "picks_inside_ref": precision,  # share of its picks of k that are in the ref interval
                "n_picks": int(picked.sum()),
            }
        )
    return pd.DataFrame(rows)


def main():
    ref_int = reference_intervals(GAMMA)
    data = {name: load(p) for name, p in FILES.items()}

    plot_strips(data, ref_int)
    plot_match(data, ref_int)
    plot_intervals()

    # ---- per-treasure agreement table ----
    tab = pd.concat([per_treasure_table(n, d, ref_int) for n, d in data.items()])
    tab.to_csv(OUT / f"dst_partition_agreement{SFX}.csv", index=False)
    SAVED.append(OUT / f"dst_partition_agreement{SFX}.csv")

    # ---- overall partition agreement per algorithm ----
    print("Reference intervals (w0) at gamma =", GAMMA)
    for k in range(K):
        iv = ref_int[k]
        print(f"  T{k + 1}: {iv[0]:.4f} -> {iv[1]:.4f}  (width {iv[1] - iv[0]:.4f})")
    print()
    for name, df in data.items():
        agree = (df["cls"] == df["ref"]).mean()
        none = (df["cls"] == -1).mean()
        print(
            f"{name.replace('$', '').replace('^', '')}: partition agreement {agree:.3f}, "
            f"no-treasure rows {none:.3f}"
        )
        for seed, g in df.groupby("training_seed"):
            miss = g[g["cls"] == -1]
            onset = f"{miss['t'].min():.3f}" if len(miss) else "-"
            print(
                f"    seed {seed}: agreement {(g['cls'] == g['ref']).mean():.3f}, "
                f"no-treasure preferences {len(miss)}, first at w0 = {onset}"
            )
    print()
    pd.set_option("display.width", 200)
    print(tab.round(3).to_string(index=False))
    print()
    for path in SAVED:
        print(f"Saved: {path}")


if __name__ == "__main__":
    main()
