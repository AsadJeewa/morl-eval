"""Evaluate a trained preference-conditioned MORL policy.

Replace load_policy() with your checkpoint loading and action-selection code.
The supplied implementation uses random actions as an example.

Evaluate five trained checkpoints:
    python example_eval.py --algo=my_method --env_id=deep-sea-treasure-v0 --seeds 1 2 3 4 5 --num_eval_weights=1000 --num_eval_episodes=100 --exp_note=example

Compute metrics:
    python compute_metrics.py standard --algo=my_method --env_id=deep-sea-treasure-v0 --gamma=0.99 --exp_note=example

Adjust the seed IDs to match your checkpoints. Use --seed for a single checkpoint.
For other environments, change --env_id and use the corresponding discount
factor when computing metrics. For Minecart, also use --cd_tol=0.02.
"""

import argparse
import re
import secrets
from pathlib import Path

import mo_gymnasium as mo_gym
import numpy as np
import pandas as pd
from morl_baselines.common.weights import equally_spaced_weights

# Environment ID: (number of objectives, discount factor, CSV filename prefix)
ENVIRONMENTS = {
    "deep-sea-treasure-v0": (2, 0.99, "pref_line"),
    "minecart-v0": (3, 0.98, "pref_simplex"),
    "fruit-tree-v0": (6, 0.99, "pref_ftn"),
}


def load_policy(env, training_seed):
    """Return a callable act(observation, preference) -> action.

    Replace this function with your trained policy. Load the checkpoint
    corresponding to training_seed, use the appropriate observation
    preprocessing, and select actions in evaluation mode.
    For recurrent policies, also reset policy state at each episode.
    """
    return lambda observation, preference: env.action_space.sample()


def evaluate_policy(env, act, weights, gamma, num_eval_episodes):
    returns = []
    for weight in weights:
        episode_returns = []
        for _ in range(num_eval_episodes):
            obs, _ = env.reset()
            ret = np.zeros(len(weight), dtype=float)
            discount = 1.0
            done = False

            while not done:
                action = act(obs, weight)
                obs, reward, terminated, truncated, _ = env.step(action)
                ret += discount * np.asarray(reward)
                discount *= gamma
                done = terminated or truncated

            episode_returns.append(ret)

        returns.append(np.mean(episode_returns, axis=0))
    return np.asarray(returns)


def save_returns(path, algo, seed, weights, returns):
    dim = weights.shape[1]
    data = {
        "run_id": secrets.token_urlsafe(6),
        "training_seed": seed,
        "algo": algo,
        **{f"w{i}": weights[:, i] for i in range(dim)},
        **{f"r{i}": returns[:, i] for i in range(dim)},
    }
    if dim in (2, 3):
        data["t"] = weights[:, 0]
    if dim == 3:
        data["s"] = weights[:, 1]
    df = pd.DataFrame(data)
    path.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(path, mode="a", index=False, header=not path.exists())


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--env_id", choices=ENVIRONMENTS, default="deep-sea-treasure-v0"
    )
    parser.add_argument("--algo", default="example_random")
    seed_group = parser.add_mutually_exclusive_group()
    seed_group.add_argument("--seed", type=int, help="Training seed of one checkpoint")
    seed_group.add_argument(
        "--seeds", type=int, nargs="+", help="Training seeds of multiple checkpoints"
    )
    parser.add_argument("--eval_seed", type=int, default=None)
    parser.add_argument("--exp_note", default="example")
    parser.add_argument("--num_eval_weights", type=int, default=1000)
    parser.add_argument("--num_eval_episodes", type=int, default=100)
    args = parser.parse_args()

    if args.num_eval_weights < 2 or args.num_eval_episodes < 1:
        parser.error("Use at least two preferences and one episode.")
    if not all(re.fullmatch(r"[A-Za-z0-9_-]+", x) for x in (args.algo, args.exp_note)):
        parser.error("Use letters, numbers, underscores or hyphens in names.")

    seeds = (
        args.seeds
        if args.seeds is not None
        else [args.seed if args.seed is not None else 0]
    )
    if len(set(seeds)) != len(seeds):
        parser.error("Training seeds must be unique.")

    dim, gamma, prefix = ENVIRONMENTS[args.env_id]
    weights = np.asarray(
        equally_spaced_weights(dim=dim, n=args.num_eval_weights, seed=1000)
    )
    path = Path("results") / args.env_id / f"{prefix}_{args.algo}_{args.exp_note}.csv"

    if path.exists():
        existing = pd.read_csv(path)
        if set(seeds) & set(existing["training_seed"]):
            parser.error(
                "A requested seed is already in this file. Use a new --exp_note or specify only unevaluated seeds."
            )
        first_seed = existing["training_seed"].iloc[0]
        previous = existing.loc[
            existing["training_seed"] == first_seed, [f"w{i}" for i in range(dim)]
        ].to_numpy()
        if previous.shape != weights.shape or not np.allclose(
            previous, weights, atol=1e-12, rtol=0
        ):
            parser.error(
                "Existing results use different preferences. Use a new --exp_note."
            )

    for seed in seeds:
        print(f"Evaluating training seed {seed}")
        env = mo_gym.make(args.env_id)
        try:
            # Use a reproducible evaluation RNG seed for each training seed.
            if args.eval_seed is not None:
                env.reset(seed=args.eval_seed + seed)
                env.action_space.seed(args.eval_seed + seed)
            act = load_policy(env, seed)
            returns = evaluate_policy(env, act, weights, gamma, args.num_eval_episodes)
        finally:
            env.close()

        save_returns(path, args.algo, seed, weights, returns)
        print(f"Saved {len(weights)} preference-return pairs for seed {seed} to {path}")
    command = (
        f"python compute_metrics.py standard --algo={args.algo} "
        f"--env_id={args.env_id} --gamma={gamma} --exp_note={args.exp_note}"
    )
    if args.env_id == "minecart-v0":
        command += " --cd_tol=0.02"
    print(command)


if __name__ == "__main__":
    main()
