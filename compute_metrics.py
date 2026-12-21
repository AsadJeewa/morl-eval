import re

import fire
import numpy as np
import pandas as pd
from pathlib import Path

from eval_utils import compute_all_controllability_metrics, normalize_returns
from morl_baselines.common.weights import equally_spaced_weights
from plot_utils import get_dst_treasure_returns
from morl_eval import REFERENCE_POINTS

DST = "deep-sea-treasure-v0"
MINECART = "minecart-v0"
FRUIT_TREE = "fruit-tree-v0"  # default depth 6, 6 objectives; exact front

# Frozen Minecart bounds: ideal / nadir of the reference front pooled with the evaluated returns
MINECART_LO = np.array([0.0, 0.0, -1.3398])
MINECART_HI = np.array([1.0455, 1.0449, -0.2492])


def load_eval_weights(df):
    seed_df = df[df["training_seed"] == df["training_seed"].min()]
    last_run = seed_df["run_id"].iloc[-1]
    weight_cols = [c for c in df.columns if c.startswith("w") and c[1:].isdigit()]

    return seed_df.loc[seed_df["run_id"] == last_run, weight_cols].to_numpy()


def compute_oco(env_id, algo, exp_note=""):
    """
    Per-seed OCO (mean of the per-objective Spearman controllabilities).
    Returns a DataFrame with columns including `seed` and `oco`.
    """
    path = Path(f"results/{env_id}/metrics_seeds_{algo}_{exp_note}.csv")
    df = pd.read_csv(path)

    obj_cols = [
        c
        for c in df.columns
        if c.startswith("objective_controllability_") and c.rsplit("_", 1)[-1].isdigit()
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
    kind = {
        DST: "pref_line",
        MINECART: "pref_simplex",
        FRUIT_TREE: "pref_ftn",
    }[env_id]
    df = pd.read_csv(Path(f"results/{env_id}/{kind}_{algo}_{exp_note}.csv"))
    if seeds:
        df = df[df["training_seed"].isin(seeds)]
    last = (
        df[["training_seed", "run_id"]]
        .drop_duplicates()
        .groupby("training_seed", as_index=False)
        .tail(1)
    )
    df = df.merge(last, on=["training_seed", "run_id"])

    w_cols = [c for c in df.columns if re.fullmatch(r"w\d+", c)]
    r_cols = [c for c in df.columns if re.fullmatch(r"r\d+", c)]
    return {
        s: (g[w_cols].to_numpy(), g[r_cols].to_numpy())
        for s, g in df.groupby("training_seed")
    }


GRID_SIZE = 1000  # fixed set of equally spaced preferences used for all metrics (paper, Evaluation Protocol)
REWARD_DIM = {DST: 2, MINECART: 3, FRUIT_TREE: 6}


def default_weights(env_id):
    """Evaluation preferences of the paper protocol, used when no saved runs are available."""
    return np.array(
        equally_spaced_weights(dim=REWARD_DIM[env_id], n=GRID_SIZE, seed=1000)
    )


def eval_weights(env_id, algo, exp_note=""):
    """Evaluation preferences saved with the runs; if there are no saved runs, the paper's default grid for that environment."""
    try:
        return next(iter(load_runs(algo, env_id, exp_note).values()))[0]
    except FileNotFoundError:
        print(
            f"No saved runs found: using the default evaluation preferences for {env_id}"
        )
        return default_weights(env_id)


def get_ref_point(env_id, dim, ref_point=None):
    """Reference point for HV: the given one, else REFERENCE_POINTS[env_id], else zeros (Fruit Tree)."""
    if ref_point is not None:
        return np.asarray(ref_point, dtype=float)
    ref = REFERENCE_POINTS.get(env_id)
    return np.zeros(dim) if ref is None else np.asarray(ref, dtype=float)


def print_controllability(W, R, env_id, gamma):
    raw = compute_all_controllability_metrics(W, R)
    norm = compute_all_controllability_metrics(W, normalise(R, env_id, gamma))
    print(
        f"  CS : {raw['preference_controllability']:.3f}  (normalised {norm['preference_controllability']:.3f})"
    )
    per_objective = ", ".join(
        f"{v:.3f}" for k, v in raw.items() if k.startswith("objective_controllability_")
    )
    print(
        f"  OCO: {raw['objective_controllability']:.3f}  (per objective: {per_objective})"
    )
    print(
        f"  LS : {raw['local_sensitivity']:.3f}  (normalised {norm['local_sensitivity']:.3f})"
    )


def oco_summary(env_id, algo, exp_note=""):
    """Print per-seed OCO and the mean ± std across seeds."""
    df = compute_oco(env_id, algo, exp_note)

    print(df[["seed", "oco"]])
    print(f"\nOCO: {df['oco'].mean():.2f} ± {df['oco'].std(ddof=1):.2f}")


def optimal_summary(
    env_id=DST, gamma=0.99, ref_point=None, algo="gpi", exp_note="clean"
):
    """Metrics of the optimal policy (Minecart: approximate reference front). Same code for all environments;
    evaluation preferences come from the saved CSV if there is one, otherwise the 1000-weight grid.
    """
    from morl_baselines.common.pareto import filter_pareto_dominated
    from morl_baselines.common.performance_indicators import (
        expected_utility,
        hypervolume,
        sparsity,
    )

    front = reference_front(env_id, gamma)
    W = eval_weights(env_id, algo, exp_note)
    ref = get_ref_point(env_id, front.shape[1], ref_point)
    nd = filter_pareto_dominated(front.tolist())

    kind = (
        "Reference policy, approximate front"
        if env_id == MINECART
        else "Optimal policy, exact front"
    )
    print(f"{kind} (gamma={gamma}, {len(W)} preferences):")
    print(f"  HV : {hypervolume(ref, nd):.3f}  (reference point {ref.tolist()})")
    print(f"  SP : {sparsity(nd):.3f}")
    print(f"  EU : {expected_utility(nd, W.tolist()):.3f}")
    print(f"  CD : {len(nd)}")
    print_controllability(W, optimal_returns(front, W), env_id, gamma)


def normalised_summary(algo, env_id=DST, gamma=0.99, exp_note="", seeds=None):
    """CS and LS on raw and normalised returns, from the saved CSV (DST or Minecart)."""
    rows = []
    for seed, (W, R) in load_runs(algo, env_id, exp_note, seeds).items():
        raw = compute_all_controllability_metrics(W, R)
        norm = compute_all_controllability_metrics(W, normalise(R, env_id, gamma))
        rows.append(
            {
                "seed": seed,
                "cs": raw["preference_controllability"],
                "cs_norm": norm["preference_controllability"],
                "ls": raw["local_sensitivity"],
                "ls_norm": norm["local_sensitivity"],
                "oco": raw["objective_controllability"],
                **{
                    k.replace("objective_controllability_", "oco_"): v
                    for k, v in raw.items()
                    if k.startswith("objective_controllability_")
                },
            }
        )
    out = pd.DataFrame(rows)

    print(out.round(3).to_string(index=False))
    for c in out.columns[1:]:
        print(f"{c}: {out[c].mean():.3f} ± {out[c].std(ddof=1):.3f}")


def regret_summary(algo, env_id=DST, gamma=0.99, exp_note="", seeds=None):
    """Scalarised regret and share of preferences that reach the optimal front point (DST)."""
    front = reference_front(env_id, gamma)
    rows = []
    for seed, (W, R) in load_runs(algo, env_id, exp_note, seeds).items():
        utility = W @ front.T
        d = np.linalg.norm(R[:, None] - front[None], axis=2)
        hit = (d.min(axis=1) < 1e-3) & (d.argmin(axis=1) == utility.argmax(axis=1))
        rows.append(
            {
                "seed": seed,
                "regret": (utility.max(axis=1) - (W * R).sum(axis=1)).mean(),
                "optimal_%": 100 * hit.mean(),
            }
        )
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
    Normalised CS of policies that ignore the preference, and of the reference policy.
    random: a random reference solution for each preference (mean over n_draws draws);
    constant: the same single reference solution for every preference, the one with the highest CS.
    """
    W = eval_weights(env_id, algo, exp_note)  # evaluation preferences
    front = reference_front(env_id, gamma)
    front_norm = normalise(front, env_id, gamma)
    rng = np.random.default_rng(seed)

    random_cs = np.mean(
        [
            cosine_similarity_score(
                W, front_norm[rng.integers(0, len(front_norm), len(W))]
            )
            for _ in range(n_draws)
        ]
    )
    constant_cs = [
        cosine_similarity_score(W, np.tile(p, (len(W), 1))) for p in front_norm
    ]
    reference_cs = cosine_similarity_score(
        W, normalise(optimal_returns(front, W), env_id, gamma)
    )

    print(
        f"CS floor, {env_id} (gamma={gamma}, {len(W)} preferences, {len(front)} reference solutions):"
    )
    print(f"  random reference solution per preference : {random_cs:.3f}")
    print(
        f"  best single constant reference solution  : {max(constant_cs):.3f}  (worst {min(constant_cs):.3f})"
    )
    print(f"  reference policy                         : {reference_cs:.3f}")


def random_leaf_hv(
    env_id=FRUIT_TREE, gamma=0.99, n_weights=(200, 1000), n_draws=300, seed=0
):
    """HV of the reference mapping and of a random leaf per preference, as a share of the full-front HV."""
    from morl_baselines.common.pareto import filter_pareto_dominated
    from morl_baselines.common.performance_indicators import hypervolume

    front = reference_front(env_id, gamma)
    ref = get_ref_point(env_id, front.shape[1])
    full = hypervolume(ref, filter_pareto_dominated(front.tolist()))
    rng = np.random.default_rng(seed)

    for n in n_weights:
        W = np.array(equally_spaced_weights(dim=front.shape[1], n=n, seed=1000))
        leaves = np.unique((W @ front.T).argmax(axis=1))
        ref_hv = hypervolume(ref, front[leaves].tolist())
        rand = [
            hypervolume(ref, front[np.unique(rng.integers(0, len(front), n))].tolist())
            / full
            for _ in range(n_draws)
        ]
        print(
            f"{n} preferences: reference reaches {len(leaves)} leaves, HV {ref_hv:.1f} ({100 * ref_hv / full:.1f}%); "
            f"random leaf per preference: {100 * np.mean(rand):.1f}% of full-front HV (mean of {n_draws} draws)"
        )


def merge_count(R, env_id, gamma, tol=0.02):
    """Number of non-dominated returns after merging those closer than tol in normalised space (greedy)."""
    from morl_baselines.common.pareto import filter_pareto_dominated

    nd = np.array(filter_pareto_dominated(normalise(R, env_id, gamma).tolist()))
    kept = []
    for p in nd:
        if all(np.linalg.norm(p - q) >= tol for q in kept):
            kept.append(p)
    return len(kept)


def merged_cd(algo, env_id=MINECART, gamma=0.98, exp_note="", seeds=None, tol=0.02):
    """CD after merging non-dominated returns closer than tol in normalised space (greedy)."""
    out = [
        merge_count(R, env_id, gamma, tol)
        for _, (W, R) in load_runs(algo, env_id, exp_note, seeds).items()
    ]
    print(f"{algo}: {np.mean(out):.3f} ± {np.std(out, ddof=1):.3f}  per-seed {out}")


def pooled_front(env_id, pool):
    """Best-known front: non-dominated set of all returns of all seeds of the pooled algorithms.
    pool: "algo:exp_note,algo:exp_note,..." e.g. "gpi:,envelope:,d3po:default"."""
    from morl_baselines.common.pareto import filter_pareto_dominated

    entries = pool.split(",") if isinstance(pool, str) else list(pool)
    returns = []
    for entry in entries:
        algo, _, note = str(entry).partition(":")
        for _, R in load_runs(algo, env_id, note).values():
            returns.append(R)
    return np.array(list(filter_pareto_dominated(np.vstack(returns).tolist())))


def anchor_values(env_id, gamma, algo, exp_note, ref_point=None, pool=None):
    """EU and HV of the optimum, the best single fixed solution and a random solution.
    With pool set, the reference is the best-known (pooled) front instead of the exact / heuristic one.
    """
    from morl_baselines.common.pareto import filter_pareto_dominated
    from morl_baselines.common.performance_indicators import (
        expected_utility,
        hypervolume,
        sparsity,
    )

    front = pooled_front(env_id, pool) if pool else reference_front(env_id, gamma)
    W = eval_weights(env_id, algo, exp_note)
    ref = get_ref_point(env_id, front.shape[1], ref_point)

    U = W @ front.T  # preferences x solutions
    nd = filter_pareto_dominated(front.tolist())
    return {
        "W": W,
        "ref": ref,
        "front": front,
        "eu_opt": expected_utility(nd, W.tolist()),
        "eu_const": U.mean(axis=0).max(),
        "eu_random": U.mean(),
        "hv_opt": hypervolume(ref, nd),
        "hv_single": max(hypervolume(ref, [p.tolist()]) for p in front),
        "cd_ref": len(nd),
        "sp_ref": sparsity(nd),
    }


def anchors(env_id=DST, gamma=0.99, algo="gpi", exp_note="", ref_point=None, pool=None):
    """Scale for reading EU and HV (optimum, best single fixed solution, random solution).
    pool="gpi:,envelope:,d3po:default" uses the best-known front of those runs instead of the exact / heuristic reference.
    """
    from morl_baselines.common.pareto import filter_pareto_dominated
    from morl_baselines.common.performance_indicators import hypervolume

    a = anchor_values(env_id, gamma, algo, exp_note, ref_point, pool)
    print(
        f"Anchors, {env_id} (gamma={gamma}, {len(a['W'])} preferences, reference: {'best-known pooled front' if pool else 'exact / heuristic front'}, {len(a['front'])} solutions):"
    )
    print(
        f"  EU : optimum {a['eu_opt']:.3f} | best single fixed {a['eu_const']:.3f} | random {a['eu_random']:.3f}"
    )
    print(
        f"       0.1 EU = {100 * 0.1 / (a['eu_opt'] - a['eu_const']):.1f}% of the optimum-minus-fixed gap"
    )
    print(
        f"  HV : optimum {a['hv_opt']:.3f} | best single solution {a['hv_single']:.3f}  (reference point {a['ref'].tolist()})"
    )

    print(
        f"  CD : reference front {a['cd_ref']} solutions | SP : reference front {a['sp_ref']:.3f}"
    )

    nd = filter_pareto_dominated(a["front"].tolist())
    d = a["front"].shape[1]
    for r in (0.0, -0.5, -1.0):  # HV optimum for other reference points
        print(
            f"  HV optimum at reference point {r} in every objective: {hypervolume(np.full(d, r), nd):.3f}"
        )


def anchor_scaled_summary(
    algo,
    env_id=DST,
    gamma=0.99,
    exp_note="",
    ref_point=None,
    seeds=None,
    pool=None,
    cd_tol=None,
):
    """Anchor-scaled table. Each seed's value is mapped to (x - floor) / (optimum - floor), where the floor is
    the best single fixed reference solution used for every preference (0 = ignores the preference, 1 = optimal):
    HV, EU, EU_cond (delivered utility), Delta_EU (share of the range lost), CS (normalised returns).
    CD is (CD - 1) / (CD_ref - 1) (a single solution is the floor) and OCO is divided by the reference OCO (its floor is zero).
    SP and LS have no natural floor and are not scaled. With pool set, the reference is the best-known (pooled) front.
    """
    from morl_baselines.common.pareto import filter_pareto_dominated
    from morl_baselines.common.performance_indicators import (
        expected_utility,
        hypervolume,
    )

    runs = load_runs(algo, env_id, exp_note, seeds)
    if not runs:
        raise ValueError("No evaluation runs found.")
    a = anchor_values(env_id, gamma, algo, exp_note, ref_point, pool)
    front, W_ref = a["front"], a["W"]

    # Reference values and floors that need the whole front
    R_ref = optimal_returns(front, W_ref)
    cs_ref = cosine_similarity_score(W_ref, normalise(R_ref, env_id, gamma))
    front_norm = normalise(front, env_id, gamma)
    cs_const = max(
        cosine_similarity_score(W_ref, np.tile(p, (len(W_ref), 1))) for p in front_norm
    )
    oco_ref = compute_all_controllability_metrics(W_ref, R_ref)[
        "objective_controllability"
    ]

    gaps = {
        "EU": a["eu_opt"] - a["eu_const"],
        "HV": a["hv_opt"] - a["hv_single"],
        "CS": cs_ref - cs_const,
        "CD": a["cd_ref"] - 1,
        "OCO": oco_ref,
    }
    for name, value in gaps.items():
        if not np.isfinite(value) or abs(value) < 1e-12:
            raise ValueError(
                f"Cannot scale {name}: the range between floor and optimum is {value}."
            )

    rows = []
    for seed, (W, R) in runs.items():
        nd = filter_pareto_dominated(np.unique(R, axis=0).tolist())
        eu = expected_utility(nd, W.tolist())
        eu_cond = float((W * R).sum(axis=1).mean())
        hv = hypervolume(a["ref"], nd)
        cs = compute_all_controllability_metrics(W, normalise(R, env_id, gamma))[
            "preference_controllability"
        ]
        oco = compute_all_controllability_metrics(W, R)["objective_controllability"]
        rows.append(
            {
                "seed": seed,
                "hv_scaled": (hv - a["hv_single"]) / gaps["HV"],
                "eu_scaled": (eu - a["eu_const"]) / gaps["EU"],
                "cd_scaled": (
                    (merge_count(R, env_id, gamma, cd_tol) if cd_tol else len(nd)) - 1
                )
                / gaps[
                    "CD"
                ],  # set size relative to the reference front, not overlap with it
                "eu_cond_scaled": (eu_cond - a["eu_const"]) / gaps["EU"],
                "gap_scaled": (eu - eu_cond)
                / gaps["EU"],  # Delta_EU as a share of the optimum-minus-floor range
                "cs_scaled": (cs - cs_const) / gaps["CS"],
                "oco_scaled": oco / gaps["OCO"],
                "hv_share_of_opt": hv / a["hv_opt"],
            }
        )
    out = pd.DataFrame(rows)

    print("Anchors (before scaling):")
    print(f"  EU  optimum {a['eu_opt']:.3f} | best fixed {a['eu_const']:.3f}")
    print(f"  HV  optimum {a['hv_opt']:.3f} | best single {a['hv_single']:.3f}")
    print(f"  CS  reference {cs_ref:.3f} | best constant {cs_const:.3f}")
    print(f"  CD  reference {a['cd_ref']} | OCO reference {oco_ref:.3f}")
    print()
    print(out.round(3).to_string(index=False))
    print()
    for c in out.columns[1:]:
        print(f"{c}: {out[c].mean():.3f} ± {out[c].std(ddof=1):.3f}")


def standard_summary(
    algo,
    env_id=DST,
    gamma=0.99,
    exp_note="",
    ref_point=None,
    seeds=None,
    scaled=False,
    cd_tol=None,
):
    """Every table metric per seed and mean ± std from the saved pref CSV:
    HV, EU, EU_cond, utility gap (Delta_EU = EU - EU_cond), SP, CD (non-dominated set) and CS, OCO, LS (all preferences; CS and LS raw and normalised).
    Set scaled=True for the supplementary table of ratios to the reference."""
    from morl_baselines.common.pareto import filter_pareto_dominated
    from morl_baselines.common.performance_indicators import (
        expected_utility,
        hypervolume,
        sparsity,
    )

    runs = load_runs(algo, env_id, exp_note, seeds)
    if not runs:
        raise ValueError("No evaluation runs found.")
    rows = []
    for seed, (W, R) in runs.items():
        ref = get_ref_point(env_id, R.shape[1], ref_point)
        nd = filter_pareto_dominated(np.unique(R, axis=0).tolist())

        raw = compute_all_controllability_metrics(W, R)
        norm = compute_all_controllability_metrics(W, normalise(R, env_id, gamma))
        per_obj = {
            k.replace("objective_controllability_", "oco_"): v
            for k, v in raw.items()
            if k.startswith("objective_controllability_")
            and k.rsplit("_", 1)[-1].isdigit()
        }

        eu = expected_utility(nd, W.tolist())
        eu_cond = float((W * R).sum(axis=1).mean())  # (1/N) sum_i w_i . J(w_i)

        rows.append(
            {
                "seed": seed,
                "HV": hypervolume(ref, nd),
                "EU": eu,
                "EU_cond": eu_cond,
                "Delta_EU": eu - eu_cond,  # utility gap
                "SP": sparsity(nd),
                "CD": merge_count(R, env_id, gamma, cd_tol) if cd_tol else len(nd),
                "CS": raw["preference_controllability"],
                "CS_norm": norm["preference_controllability"],
                "OCO": float(np.nanmean(list(per_obj.values()))),
                "LS": raw["local_sensitivity"],
                "LS_norm": norm["local_sensitivity"],
                **per_obj,
            }
        )
    out = pd.DataFrame(rows)

    if scaled:
        # Supplementary table: ratios to the exact / heuristic reference.
        # This is distinct from the anchor-based scaling in anchor_scaled_summary().
        front = reference_front(env_id, gamma)
        nd_ref = filter_pareto_dominated(front.tolist())
        ref = get_ref_point(env_id, front.shape[1], ref_point)
        W_ref = next(iter(runs.values()))[0]
        # All seeds must use the same preferences (order may differ).
        order = lambda W: W[np.lexsort(W.T)]
        for W, _ in runs.values():
            if W.shape != W_ref.shape or not np.allclose(
                order(W), order(W_ref), rtol=0, atol=1e-12
            ):
                raise ValueError(
                    "Scaled table requires identical evaluation preferences across seeds."
                )
        R_ref = optimal_returns(front, W_ref)
        raw_ref = compute_all_controllability_metrics(W_ref, R_ref)
        norm_ref = compute_all_controllability_metrics(
            W_ref, normalise(R_ref, env_id, gamma)
        )
        ref_oco = [
            v
            for k, v in raw_ref.items()
            if k.startswith("objective_controllability_")
            and k.rsplit("_", 1)[-1].isdigit()
        ]
        reference = {
            "HV": hypervolume(ref, nd_ref),
            "EU": expected_utility(nd_ref, W_ref.tolist()),
            "SP": sparsity(nd_ref),
            "CD": len(nd_ref),
            "CS_norm": norm_ref["preference_controllability"],
            "OCO": float(np.nanmean(ref_oco)),
            "LS_norm": norm_ref["local_sensitivity"],
        }
        for metric, value in reference.items():
            if not np.isfinite(value) or value == 0:
                raise ValueError(f"Cannot scale {metric}: reference value is {value}.")
            out[metric] = out[metric] / value
        # Delta_EU is omitted because its reference value is zero.
        out = out[["seed", *reference.keys()]]
        print("Reference values (before scaling):")
        for metric, value in reference.items():
            print(f"{metric}: {value:.9g}")
        print()

    print(out.round(3).to_string(index=False))
    print()
    for c in out.columns[1:]:
        print(f"{c}: {out[c].mean():.3f} ± {out[c].std(ddof=1):.3f}")


def scaled_summary(
    algo, env_id=DST, gamma=0.99, exp_note="", ref_point=None, seeds=None, cd_tol=None
):
    """Supplementary table: each metric divided by its reference value."""
    return standard_summary(
        algo, env_id, gamma, exp_note, ref_point, seeds, scaled=True, cd_tol=cd_tol
    )


if __name__ == "__main__":
    fire.Fire(
        {
            "optimal": optimal_summary,
            "oco": oco_summary,
            "normalised": normalised_summary,
            "regret": regret_summary,
            "floor": floor_summary,
            "random_leaf_hv": random_leaf_hv,
            "merged_cd": merged_cd,
            "anchors": anchors,
            "scaled": scaled_summary,
            "anchor_scaled": anchor_scaled_summary,
            "standard": standard_summary,
        }
    )
