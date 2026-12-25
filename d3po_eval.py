import json
import pickle
import secrets
from pathlib import Path

import fire
import matplotlib

matplotlib.use("Agg")
import mo_gymnasium as mo_gym
import numpy as np
import pandas as pd
import torch
from morl_baselines.common.weights import equally_spaced_weights
from morl_baselines.common.pareto import filter_pareto_dominated
from morl_baselines.common.performance_indicators import (
    hypervolume,
    sparsity,
    expected_utility,
)
from tqdm import tqdm
from ppo.agent import ContinuousAgent, DiscreteAgent

from eval_utils import compute_all_controllability_metrics
from morl_eval import REFERENCE_POINTS
from plot_utils import plot_mean_preferences

ROOT = Path(__file__).resolve().parent
CHECKPOINT_DIR = ROOT / "checkpoints" / "d3po"
RESULTS_DIR = ROOT / "results"


def infer_env_id(run_pattern):
    pattern = run_pattern.lower()
    if "deep-sea-treasure" in pattern or "dst" in pattern:
        return "deep-sea-treasure-v0"
    if "minecart" in pattern:
        return "minecart-v0"
    if "fruit-tree" in pattern or "ftn" in pattern:
        return "fruit-tree-v0"
    if "reacher" in pattern:
        return "mo-reacher-v4"
    raise ValueError("Cannot infer environment; specify --env_id.")


def evaluate_policy(agent, vec_envs, weights, mean, std, gamma, num_episodes):
    returns = []

    with torch.no_grad():
        for weight in tqdm(weights, desc="Evaluating preferences"):
            obs, _ = vec_envs.reset()
            curr_weights = torch.tensor(
                np.tile(weight, (num_episodes, 1)), dtype=torch.float32
            )
            env_rewards = np.zeros((num_episodes, weights.shape[1]), dtype=np.float32)
            gammas = np.ones((num_episodes, 1))
            finished = np.zeros(num_episodes, dtype=bool)
            episode_returns = []

            while not finished.all():
                obs = (obs - mean) / (std + 1e-8)
                actions, _ = agent.predict(
                    obs, curr_weights, deterministic=True, device="cpu"
                )
                obs, rewards, terminated, truncated, _ = vec_envs.step(actions)

                active = ~finished
                env_rewards[active] += gammas[active] * rewards[active]
                gammas[active] *= gamma

                newly_finished = (terminated | truncated) & active
                episode_returns.extend(env_rewards[newly_finished].copy())
                finished[newly_finished] = True

            returns.append(np.mean(episode_returns, axis=0))

    return np.asarray(returns)


def save_returns(env_id, training_seed, weights, returns, exp_note):
    num_obj = weights.shape[1]
    df = pd.DataFrame(
        {
            "run_id": secrets.token_urlsafe(4)[:6],
            "training_seed": training_seed,
            "algo": "d3po",
            **{f"w{i}": weights[:, i] for i in range(num_obj)},
            **{f"r{i}": returns[:, i] for i in range(num_obj)},
        }
    )

    if num_obj == 2:
        df["t"] = weights[:, 0]
        kind = "pref_line"
    elif num_obj == 3:
        df["t"] = weights[:, 0]
        df["s"] = weights[:, 1]
        kind = "pref_simplex"
    elif num_obj == 6:
        kind = "pref_ftn"
    else:
        kind = "pref_weights"

    out_dir = RESULTS_DIR / env_id
    out_dir.mkdir(parents=True, exist_ok=True)
    path = out_dir / f"{kind}_d3po_{exp_note}.csv"
    df.to_csv(path, mode="a", index=False, header=not path.exists())
    print(f"Saved results to {path}")


def save_seed_metrics(env_id, training_seed, weights, returns, exp_note):
    front = list(filter_pareto_dominated(returns.tolist()))
    metrics = {
        "seed": training_seed,
        "hv": hypervolume(np.asarray(REFERENCE_POINTS[env_id], dtype=float), front),
        "sparsity": sparsity(front),
        "eum": expected_utility(front, weights),
        "cardinality": len(front),
        **compute_all_controllability_metrics(weights, returns),
    }
    path = RESULTS_DIR / env_id / f"metrics_seeds_d3po_{exp_note}.csv"
    pd.DataFrame([metrics]).to_csv(
        path, mode="a", index=False, header=not path.exists()
    )
    print(
        f"HV: {metrics['hv']:.4f} | Sparsity: {metrics['sparsity']:.4f} | "
        f"EUM: {metrics['eum']:.4f} | Cardinality: {metrics['cardinality']}"
    )
    return metrics


def save_metrics_summary(env_id, seed_metrics, exp_note):
    df = pd.DataFrame(seed_metrics)
    summary = {}
    for col in df.columns.drop("seed"):
        summary[f"{col}_mean"] = df[col].mean()
        summary[f"{col}_std"] = df[col].std(ddof=1)
    summary["n_seeds"] = len(df)

    path = RESULTS_DIR / env_id / f"metrics_summary_d3po_{exp_note}.csv"
    pd.DataFrame([summary]).to_csv(
        path, mode="a", index=False, header=not path.exists()
    )


def main(
    run_pattern: str,
    env_id: str = None,
    num_eval_weights: int = 1000,
    num_eval_episodes: int = 100,
    exp_note: str = "default",
    max_episode_steps: int = 1000,
    mine_config: str = None,
    gamma: float = None,
    right_angled: bool = True,
):
    if num_eval_weights < 1 or num_eval_episodes < 1:
        raise ValueError("Evaluation weights and episodes must be positive.")

    model_paths = sorted(
        path for path in CHECKPOINT_DIR.glob(run_pattern) if path.is_dir()
    )
    if not model_paths:
        raise FileNotFoundError(
            f"No checkpoints matching {run_pattern} in {CHECKPOINT_DIR}"
        )

    env_id = env_id or infer_env_id(run_pattern)
    kwargs = {}
    if mine_config is not None and env_id == "minecart-v0":
        kwargs["config"] = mine_config

    if env_id not in REFERENCE_POINTS:
        raise ValueError(f"No hypervolume reference point for {env_id}")

    runs = []
    for model_path in model_paths:
        with (model_path / "hparams.json").open() as f:
            hparams = json.load(f)
        eval_gamma = hparams.get("gamma", 0.99) if gamma is None else gamma
        runs.append((model_path, hparams, eval_gamma))

    if len({run[2] for run in runs}) != 1:
        raise ValueError(
            "Checkpoints have different discount factors. Set --gamma explicitly."
        )

    out_dir = RESULTS_DIR / env_id
    out_dir.mkdir(parents=True, exist_ok=True)
    seed_metrics = []
    seed_returns = []
    seed_weights = []

    for model_path, hparams, eval_gamma in runs:
        training_seed = hparams["seed"]
        print(f"Evaluating {model_path.name}: seed={training_seed}, gamma={eval_gamma}")

        env = mo_gym.make(env_id, **kwargs)
        try:
            num_obj = env.unwrapped.reward_dim
            agent_cls = (
                ContinuousAgent
                if env.action_space.__class__.__name__ == "Box"
                else DiscreteAgent
            )
            agent = agent_cls(env, reward_size=num_obj).to("cpu")

            # Load only checkpoints from trusted sources.
            checkpoint = torch.load(
                model_path / "main_ppo.rl_model",
                map_location="cpu",
                weights_only=False,
            )
            agent.load_state_dict(checkpoint["agent_state_dict"])

            norm_path = model_path / "norm_stats.pkl"
            if norm_path.is_file():
                with norm_path.open("rb") as f:
                    norm_stats = pickle.load(f)
                mean = norm_stats.mean
                std = np.sqrt(norm_stats.var)
            else:
                mean = np.zeros(env.observation_space.shape)
                std = np.ones(env.observation_space.shape)

            vec_envs = mo_gym.wrappers.vector.MOSyncVectorEnv(
                [
                    lambda: mo_gym.make(
                        env_id, max_episode_steps=max_episode_steps, **kwargs
                    )
                    for _ in range(num_eval_episodes)
                ]
            )
            try:
                weights = np.asarray(
                    equally_spaced_weights(dim=num_obj, n=num_eval_weights, seed=1000)
                )
                returns = evaluate_policy(
                    agent, vec_envs, weights, mean, std, eval_gamma, num_eval_episodes
                )
            finally:
                vec_envs.close()
        finally:
            env.close()

        save_returns(env_id, training_seed, weights, returns, exp_note)
        np.save(out_dir / f"eval_weights_{num_obj}d_n{num_eval_weights}.npy", weights)
        seed_metrics.append(
            save_seed_metrics(env_id, training_seed, weights, returns, exp_note)
        )
        seed_weights.append(weights)
        seed_returns.append(returns)

    save_metrics_summary(env_id, seed_metrics, exp_note)

    mean_weights = seed_weights[0]
    if not all(np.array_equal(mean_weights, w) for w in seed_weights):
        raise ValueError("Evaluation preferences differ across seeds.")

    seed_returns = np.stack(seed_returns, axis=0)
    mean_returns = seed_returns.mean(axis=0)
    std_returns = (
        seed_returns.std(axis=0, ddof=1)
        if len(seed_returns) > 1
        else np.zeros_like(mean_returns)
    )

    env = mo_gym.make(env_id, **kwargs)
    try:
        plot_mean_preferences(
            weights=mean_weights,
            mean_returns=mean_returns,
            std_returns=std_returns,
            algo="d3po",
            env=env,
            gamma=eval_gamma,
            exp_note=exp_note,
            right_angled=right_angled,
        )
    finally:
        env.close()


if __name__ == "__main__":
    fire.Fire(main)
