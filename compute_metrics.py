import re

import fire
import numpy as np
import pandas as pd
from pathlib import Path

from eval_utils import compute_all_controllability_metrics, dst_optimal_metrics, normalize_returns
from morl_baselines.common.weights import equally_spaced_weights
from plot_utils import get_dst_treasure_returns

DST = "deep-sea-treasure-v0"
MINECART = "minecart-v0"
FRUIT_TREE = "fruit-tree-v0"  # default depth 6, 6 objectives; exact front

# Frozen Minecart bounds: ideal / nadir of the reference front pooled with the evaluated returns
MINECART_LO = np.array([0.0, 0.0, -1.3398])
MINECART_HI = np.array([1.0455, 1.0449, -0.2492])

def load_eval_weights(env_id, algo, exp_note=""):
    """Evaluation weights used for this algorithm (identical across its seeds)."""
    path = Path(f"results/{env_id}/pref_line_{algo}_{exp_note}.csv")
    df = pd.read_csv(path)

    # keep the last run of the first seed, as in the other analysis scripts
    seed = df["training_seed"].min()
    df = df[df["training_seed"] == seed]
    last_run = df["run_id"].drop_duplicates().iloc[-1]

    return df[df["run_id"] == last_run]["w0"].to_numpy()


def compute_oco(env_id, algo, exp_note=""):
    """
    Per-seed OCO (mean of the per-objective Spearman controllabilities).
    Returns a DataFrame with columns including `seed` and `oco`.
    """
    path = Path(f"results/{env_id}/metrics_seeds_{algo}_{exp_note}.csv")
    df = pd.read_csv(path)

    obj_cols = [
        c for c in df.columns
        if c.startswith("objective_controllability_")
        and c.rsplit("_", 1)[-1].isdigit()
    ]

    df["oco"] = df[obj_cols].mean(axis=1)
    return df


def reference_front(env_id, gamma):
    """Exact front for DST and Fruit Tree, approximate reference front for Minecart."""
    if env_id in (MINECART, FRUIT_TREE):
        import mo_gymnasium as mo_gym

        return np.array(mo_gym.make(env_id).unwrapped.pareto_front(gamma=gamma))
    return get_dst_treasure_returns(gamma)


def bounds(env_id, gamma):
    """Fixed min-max bounds (nadir, ideal) per objective."""
    if env_id == MINECART:
        return MINECART_LO, MINECART_HI
    front = reference_front(env_id, gamma)  # DST and Fruit Tree: exact front
    return front.min(axis=0), front.max(axis=0)


def normalise(R, env_id, gamma):
    lo, hi = bounds(env_id, gamma)
    return np.clip(normalize_returns(R, min_r=lo, max_r=hi), 0.0, 1.0)


def optimal_returns(front, W):
    """Best front point for each preference."""
    return front[np.argmax(W @ front.T, axis=1)]


def load_runs(algo, env_id=DST, exp_note="", seeds=None):
    """Last run per seed as {seed: (weights, returns)} from the saved pref_line / pref_simplex CSV."""
    kind = "pref_line" if env_id == DST else "pref_simplex"  # Fruit Tree: assumed to use the pref_simplex layout
    df = pd.read_csv(Path(f"results/{env_id}/{kind}_{algo}_{exp_note}.csv"))
    if seeds:
        df = df[df["training_seed"].isin(seeds)]
    last = df[["training_seed", "run_id"]].drop_duplicates().groupby("training_seed", as_index=False).tail(1)
    df = df.merge(last, on=["training_seed", "run_id"])

    w_cols = [c for c in df.columns if re.fullmatch(r"w\d+", c)]
    r_cols = [c for c in df.columns if re.fullmatch(r"r\d+", c)]
    return {s: (g[w_cols].to_numpy(), g[r_cols].to_numpy()) for s, g in df.groupby("training_seed")}


def eval_weights(env_id, algo, exp_note=""):
    """Evaluation preferences saved with the runs; Fruit Tree falls back to the MORL-Baselines grid if there are none."""
    try:
        return next(iter(load_runs(algo, env_id, exp_note).values()))[0]
    except FileNotFoundError:
        if env_id != FRUIT_TREE:
            raise
        print("No saved runs found: using equally_spaced_weights(dim=6, n=1000, seed=1000)")
        return np.array(equally_spaced_weights(dim=6, n=1000, seed=1000))


def print_controllability(W, R, env_id, gamma):
    raw = compute_all_controllability_metrics(W, R)
    norm = compute_all_controllability_metrics(W, normalise(R, env_id, gamma))
    print(f"  CS : {raw['preference_controllability']:.3f}  (normalised {norm['preference_controllability']:.3f})")
    per_objective = ", ".join(f"{v:.3f}" for k, v in raw.items() if k.startswith("objective_controllability_"))
    print(f"  OCO: {raw['objective_controllability']:.3f}  (per objective: {per_objective})")
    print(f"  LS : {raw['local_sensitivity']:.3f}  (normalised {norm['local_sensitivity']:.3f})")


def oco_summary(env_id, algo, exp_note=""):
    """CLI wrapper: print per-seed OCO and the mean ± std across seeds."""
    df = compute_oco(env_id, algo, exp_note)

    print(df[["seed", "oco"]])
    print(f"\nOCO: {df['oco'].mean():.2f} ± {df['oco'].std(ddof=1):.2f}")


def optimal_summary(env_id=DST, gamma=0.99, ref_point=None, algo="gpi", exp_note="clean"):
    """CLI wrapper: metrics of the optimal policy (Minecart: approximate reference front; Fruit Tree: exact front)."""
    if env_id == FRUIT_TREE:
        from morl_baselines.common.pareto import filter_pareto_dominated
        from morl_baselines.common.performance_indicators import expected_utility, hypervolume, sparsity

        front = reference_front(env_id, gamma)
        W = eval_weights(env_id, algo, exp_note)
        ref = np.zeros(front.shape[1]) if ref_point is None else np.asarray(ref_point, dtype=float)
        nd = filter_pareto_dominated(front.tolist())

        print(f"Optimal policy, exact front (gamma={gamma}, {len(W)} preferences):")
        print(f"  HV : {hypervolume(ref, nd):.3f}  (reference point {ref.tolist()})")
        print(f"  SP : {sparsity(nd):.3f}")
        print(f"  EU : {expected_utility(nd, W.tolist()):.3f}")
        print(f"  CD : {len(nd)}")
        print_controllability(W, optimal_returns(front, W), env_id, gamma)
        return

    if ref_point is None:
        ref_point = np.array([0.0, -50.0])  # DST
    if env_id == MINECART:
        W, _ = next(iter(load_runs(algo, env_id, exp_note).values()))  # evaluation weights of that algorithm
        print(f"Reference policy, approximate front (gamma={gamma}, {len(W)} preferences):")
        print_controllability(W, optimal_returns(reference_front(env_id, gamma), W), env_id, gamma)
        return

    w0 = np.array(equally_spaced_weights(dim=2, n=1000, seed=1000))[:, 0]
    opt = dst_optimal_metrics(gamma, ref_point, w0)

    print(f"Optimal policy (gamma={gamma}, {len(w0)} preferences):")

    print(f"  HV : {opt['hypervolume']:.3f}")
    print(f"  SP: {opt['sparsity']:.3f}")
    print(f"  EUM : {opt['eum']:.3f}")
    print(f"  CD : {opt['cardinality']:.3f}")

    W = np.column_stack([w0, 1 - w0])
    print_controllability(W, optimal_returns(reference_front(env_id, gamma), W), env_id, gamma)


def normalised_summary(algo, env_id=DST, gamma=0.99, exp_note="", seeds=None):
    """CLI wrapper: CS and LS on raw and normalised returns, from the saved CSV (DST or Minecart)."""
    rows = []
    for seed, (W, R) in load_runs(algo, env_id, exp_note, seeds).items():
        raw = compute_all_controllability_metrics(W, R)
        norm = compute_all_controllability_metrics(W, normalise(R, env_id, gamma))
        rows.append({
            "seed": seed,
            "cs": raw["preference_controllability"], "cs_norm": norm["preference_controllability"],
            "ls": raw["local_sensitivity"], "ls_norm": norm["local_sensitivity"],
            "oco": raw["objective_controllability"],
            **{k.replace("objective_controllability_", "oco_"): v for k, v in raw.items() if k.startswith("objective_controllability_")},
        })
    out = pd.DataFrame(rows)

    print(out.round(3).to_string(index=False))
    for c in out.columns[1:]:
        print(f"{c}: {out[c].mean():.3f} ± {out[c].std(ddof=1):.3f}")


def regret_summary(algo, env_id=DST, gamma=0.99, exp_note="", seeds=None):
    """CLI wrapper: scalarised regret and share of preferences that reach the optimal front point (DST)."""
    front = reference_front(env_id, gamma)
    rows = []
    for seed, (W, R) in load_runs(algo, env_id, exp_note, seeds).items():
        utility = W @ front.T
        d = np.linalg.norm(R[:, None] - front[None], axis=2)
        hit = (d.min(axis=1) < 1e-3) & (d.argmin(axis=1) == utility.argmax(axis=1))
        rows.append({"seed": seed, "regret": (utility.max(axis=1) - (W * R).sum(axis=1)).mean(), "optimal_%": 100 * hit.mean()})
    out = pd.DataFrame(rows)

    print(out.round(3).to_string(index=False))
    for c in out.columns[1:]:
        print(f"{c}: {out[c].mean():.3f} ± {out[c].std(ddof=1):.3f}")


def cosine_similarity_score(W, R):
    """CS as defined in the paper: mean cosine between each preference and its return vector."""
    w = W / (np.linalg.norm(W, axis=1, keepdims=True) + 1e-8)
    r = R / (np.linalg.norm(R, axis=1, keepdims=True) + 1e-8)
    return float(np.mean(np.sum(w * r, axis=1)))


def floor_summary(env_id=DST, gamma=0.99, algo="gpi", exp_note="", n_draws=300, seed=0):
    """
    CLI wrapper: normalised CS of policies that ignore the preference, and of the reference policy.
    random: a random reference solution for each preference (mean over n_draws draws);
    constant: the same single reference solution for every preference, the one with the highest CS.
    """
    W = eval_weights(env_id, algo, exp_note)  # evaluation preferences
    front = reference_front(env_id, gamma)
    front_norm = normalise(front, env_id, gamma)
    rng = np.random.default_rng(seed)

    random_cs = np.mean([
        cosine_similarity_score(W, front_norm[rng.integers(0, len(front_norm), len(W))]) for _ in range(n_draws)
    ])
    constant_cs = [cosine_similarity_score(W, np.tile(p, (len(W), 1))) for p in front_norm]
    reference_cs = cosine_similarity_score(W, normalise(optimal_returns(front, W), env_id, gamma))

    print(f"CS floor, {env_id} (gamma={gamma}, {len(W)} preferences, {len(front)} reference solutions):")
    print(f"  random reference solution per preference : {random_cs:.3f}")
    print(f"  best single constant reference solution  : {max(constant_cs):.3f}  (worst {min(constant_cs):.3f})")
    print(f"  reference policy                         : {reference_cs:.3f}")


if __name__ == "__main__":
    fire.Fire({"optimal": optimal_summary, "oco": oco_summary, "normalised": normalised_summary, "regret": regret_summary, "floor": floor_summary})