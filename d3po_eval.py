import json
import pickle
import secrets
from pathlib import Path

import fire
import mo_gymnasium as mo_gym
import numpy as np
import pandas as pd
import torch
from morl_baselines.common.weights import equally_spaced_weights
from tqdm import tqdm
from ppo.agent import ContinuousAgent, DiscreteAgent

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


def main(
    run_pattern: str,
    env_id: str = None,
    num_eval_weights: int = 1000,
    num_eval_episodes: int = 100,
    exp_note: str = "default",
    max_episode_steps: int = 1000,
    mine_config: str = None,
    gamma: float = None,
):

    if num_eval_weights < 1 or num_eval_episodes < 1:
        raise ValueError("Evaluation weights and episodes must be positive.")

    model_paths = sorted(
        path for path in CHECKPOINT_DIR.glob(run_pattern) if path.is_dir()
    )
    if not model_paths:
        raise FileNotFoundError(f"No checkpoints matching {run_pattern} in {CHECKPOINT_DIR}")

    env_id = env_id or infer_env_id(run_pattern)
    kwargs = {}
    if mine_config is not None and env_id == "minecart-v0":
        kwargs["config"] = mine_config

    for model_path in model_paths:
        with (model_path / "hparams.json").open() as f:
            hparams = json.load(f)

        training_seed = hparams["seed"]
        eval_gamma = hparams.get("gamma", 0.99) if gamma is None else gamma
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
                    equally_spaced_weights(
                        dim=num_obj, n=num_eval_weights, seed=1000
                    )
                )
                returns = evaluate_policy(
                    agent, vec_envs, weights, mean, std, eval_gamma, num_eval_episodes
                )
            finally:
                vec_envs.close()
        finally:
            env.close()

        save_returns(env_id, training_seed, weights, returns, exp_note)


if __name__ == "__main__":
    fire.Fire(main)
