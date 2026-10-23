import os
import secrets
from pathlib import Path

import fire
import mo_gymnasium as mo_gym
import numpy as np
import pandas as pd
import torch
from gymnasium.wrappers import RecordVideo
from mo_gymnasium.wrappers import MORecordEpisodeStatistics
from tqdm import tqdm

from morl_baselines.common.weights import equally_spaced_weights
from morl_baselines.multi_policy.envelope.envelope import Envelope
from morl_baselines.common.pareto import filter_pareto_dominated
from morl_baselines.common.performance_indicators import hypervolume, sparsity, expected_utility
from morl_baselines.multi_policy.gpi_pd.gpi_pd import GPIPD

from plot_utils import plot_mean_preferences
from eval_utils import compute_all_controllability_metrics

def main(
    algo: str,
    seed: int = 0,
    num_eval_episodes: int = 100,
    num_eval_weights: int = 1000,
    num_neurons: int = 256,
    num_layers: int = 4,
    checkpoint_pattern: str = None,
    env_id: str = None,
    exp_note: str = "",
    record_video: bool = False,
    right_angled: bool = True,
    mine_config: str = "mine_config.json",
    ref_point: str = None,
):
    right_angled = str(right_angled).lower() == "true"
    net_arch = [int(num_neurons)] * int(num_layers)

    algo = (algo or "random").lower()
    is_gpi = "gpi" in algo
    is_env = "env" in algo
    is_random = not (is_gpi or is_env)

    if is_random:
        if env_id is None:
            raise ValueError("For random evaluation, specify --env_id")

        checkpoint_files = [None]

    else:
        if checkpoint_pattern:
            checkpoint_files = sorted(Path("checkpoints").glob(f"{checkpoint_pattern}.tar"))
            assert checkpoint_files, "No checkpoint files found!"

        pattern_lower = checkpoint_pattern.lower()

        if "deep-sea-treasure" in pattern_lower or "dst" in pattern_lower:
            env_id = "deep-sea-treasure-v0"
        elif "minecart" in pattern_lower:
            env_id = "minecart-v0"
        elif "reacher" in pattern_lower:
            env_id = "mo-reacher-v5"
        else:
            raise ValueError(
                f"Could not infer environment from checkpoint pattern: {checkpoint_pattern}"
            )
    kwargs = {}
    if record_video:
        kwargs["render_mode"] = "rgb_array"
    if mine_config and "minecart" in env_id.lower():
        kwargs["config"] = mine_config

    if ref_point is not None:
        import ast
        ref_point = np.array(ast.literal_eval(ref_point))
    elif env_id == "deep-sea-treasure-v0":
        ref_point = np.array([0.0, -50.0])
        gamma = 0.99
    elif env_id == "minecart-v0":
        ref_point = np.array([-1, -1, -200.0])
        gamma = 0.98
    elif "mo-reacher" in env_id:
        ref_point = np.array([-50, -50, -50, -50])
        gamma = 0.99
    else:
        print("Please specify a reference point for the environment")
        exit()
    env = mo_gym.make(env_id, **kwargs)
    env = MORecordEpisodeStatistics(env, gamma=gamma)
    if record_video:
        video_dir = f"./videos/{env_id}/{algo}_{exp_note}"
        os.makedirs(video_dir, exist_ok=True)

        env = RecordVideo(
            env,
            video_folder=video_dir,
            episode_trigger=lambda ep: True,
            #  episode_trigger=lambda e: e % 1000 == 0
        )

    obs, info = env.reset()
    done = False
    envelope = True
    # base_env = get_base_env(env.env)
    num_obj = env.unwrapped.reward_dim
    device = "cuda" if torch.cuda.is_available() else "cpu"
    agent = None
    checkpoint = None
    config = {}

    seed_metrics = []
    seed_weights = []
    seed_returns = []
    for checkpoint_file in tqdm(
        checkpoint_files, desc="Checkpoints", unit="checkpoint"
    ):
        checkpoint_name = (
            checkpoint_file.stem
            if checkpoint_file is not None
            else f"random_seed_{seed}"
        )

        print(f"\nEvaluating: {checkpoint_name}")

        if checkpoint_file is not None:
            checkpoint_location = str(checkpoint_file)
            checkpoint = torch.load(
                checkpoint_location,
                map_location=device,
            )

            config = checkpoint.get("config", {})
            gamma = config.get("gamma", gamma)
            training_seed = checkpoint.get("seed", seed)

        else:
            checkpoint_location = None
            checkpoint = None
            config = {}
            training_seed = seed
        if is_env:
            net_arch = config.get("net_arch", net_arch)
            envelope = config.get("envelope", envelope)
            agent = Envelope(
                env,
                net_arch=net_arch,
                envelope=envelope,
                log=False,
                device=device,
            )
        elif is_gpi:
            net_arch = config.get("net_arch", net_arch)
            num_nets = config.get("num_nets", 2)
            gpi_pd = config.get("gpi_pd", False)
            use_gpi = config.get("use_gpi", True)
            per = config.get("per", gpi_pd)
            # layer_norm = config.get("layer_norm", layer_norm)
            # drop_rate = config.get("drop_rate", drop_rate)
            agent = GPIPD(
                env,
                net_arch=net_arch,
                num_nets=num_nets,
                gpi_pd=gpi_pd,
                use_gpi=use_gpi,
                per=per,
                dyna=gpi_pd,
                # layer_norm=layer_norm,
                # drop_rate=drop_rate,
                log=False,
                device=device,
            )
        if checkpoint_file is not None:
            agent.load(checkpoint_location, load_replay_buffer=False)
        if is_gpi:
            for q_net in agent.q_nets:
                q_net.eval()
        if is_env:
            agent.q_net.eval()
            agent.target_q_net.eval()

        if not os.path.exists(f"results/{env_id}"):
            os.makedirs(f"results/{env_id}", exist_ok=True)

        weights = equally_spaced_weights(dim=num_obj, n=num_eval_weights, seed=1000)
        all_weights, all_returns = evaluate_policy(
            agent=agent,
            env=env,
            weights=weights,
            algo=algo,
            num_eval_episodes=num_eval_episodes,
            device=device,
            gamma=gamma
        )
        filtered_front = list(filter_pareto_dominated(all_returns.tolist()))
        hv = hypervolume(ref_point, filtered_front)
        sp = sparsity(filtered_front)
        eum = expected_utility(filtered_front, all_weights)
        card = len(filtered_front)

        print(f"HV: {hv:.4f} | Sparsity: {sp:.4f} | EUM: {eum:.4f} | Cardinality: {card}")

        ctrl_metrics = compute_all_controllability_metrics(all_weights, all_returns)
        print("Preference controllability:", ctrl_metrics["preference_controllability"])
        print("Local sensitivity:", ctrl_metrics["local_sensitivity"])
        print("Objective controllability:", [v for k, v in ctrl_metrics.items() if k.startswith("objective_controllability")])

        seed_metrics.append({
            "seed": training_seed,
            "hv": hv,
            "sparsity": sp,
            "eum": eum,
            "cardinality": card,
            **ctrl_metrics,
        })
        seed_filepath = f"results/{env_id}/metrics_seeds_{algo}_{exp_note}.csv"

        pd.DataFrame([seed_metrics[-1]]).to_csv(
            seed_filepath,
            mode="a",
            index=False,
            header=not os.path.isfile(seed_filepath),
        )
        run_id = secrets.token_urlsafe(4)[:6]
        plot_df = pd.DataFrame(
            {
                "run_id": run_id,
                "training_seed": training_seed,
                "algo": algo,
                **{f"w{i}": all_weights[:, i] for i in range(num_obj)},
                **{f"r{i}": all_returns[:, i] for i in range(num_obj)},
            }
        )

        if num_obj == 2:
            plot_df["t"] = all_weights[:, 0]
            filepath = f"results/{env.spec.id}/pref_line_{algo}_{exp_note}.csv"
        else:
            plot_df["t"] = all_weights[:, 0]
            plot_df["s"] = all_weights[:, 1]
            filepath = f"results/{env.spec.id}/pref_simplex_{algo}_{exp_note}.csv"

        plot_df.to_csv(
            filepath,
            mode="a",
            index=False,
            header=not Path(filepath).is_file(),
        )

        seed_weights.append(all_weights)
        seed_returns.append(all_returns)

    metrics_df = pd.DataFrame(seed_metrics)
    metric_cols = [c for c in metrics_df.columns if c != "seed"]

    summary = {}

    for col in metric_cols:
        summary[f"{col}_mean"] = metrics_df[col].mean()
        summary[f"{col}_std"] = metrics_df[col].std(ddof=1)

    summary["n_seeds"] = len(seed_metrics)

    summary_df = pd.DataFrame([summary])

    filepath = f"results/{env_id}/metrics_summary_{algo}_{exp_note}.csv"
    summary_df.to_csv(
        filepath, mode="a", index=False, header=not os.path.isfile(filepath)
    )

    seed_weights = np.stack(seed_weights, axis=0)
    seed_returns = np.stack(seed_returns, axis=0)

    mean_weights = seed_weights[0]
    mean_returns = seed_returns.mean(axis=0)
    std_returns = (
        seed_returns.std(axis=0, ddof=1)
        if len(seed_returns) > 1
        else np.zeros_like(mean_returns)
    )

    plot_mean_preferences(
        weights=mean_weights,
        mean_returns=mean_returns,
        std_returns=std_returns,
        algo=algo,
        env=env,
        gamma=gamma,
        exp_note=exp_note,
        right_angled=right_angled,
    )

    env.close()


def evaluate_policy(agent, env, weights, algo, num_eval_episodes, device, gamma=1):
    algo_lower = algo.lower()
    is_gpi = "gpi" in algo_lower
    is_env = "env" in algo_lower

    all_weights = []
    all_returns = []

    i = 0
    for w_np in tqdm(weights, desc="Evaluation weights", leave=False):
        i += 1

        episode_returns = []

        for episode in range(num_eval_episodes):
            obs, _ = env.reset()
            done = False
            ep_return = np.zeros(env.unwrapped.reward_dim, dtype=np.float32)
            discount = 1.0

            while not done:
                obs_tensor = torch.tensor(obs, dtype=torch.float32).to(device)
                w_tensor = torch.tensor(w_np, dtype=torch.float32).to(device)

                with torch.no_grad():
                    if is_gpi:
                        action = agent.gpi_action(obs_tensor, w_tensor)

                    elif is_env:
                        q = agent.q_net(obs_tensor.unsqueeze(0), w_tensor.unsqueeze(0))
                        action = (
                            torch.einsum("bar,r->ba", q, w_tensor).argmax(dim=1).item()
                        )

                    else:
                        action = env.action_space.sample()

                obs, r, terminated, truncated, _ = env.step(action)
                ep_return += discount * r
                discount *= gamma
                done = terminated or truncated
            episode_returns.append(ep_return)

        # Average the episodes for this preference
        mean_return = np.mean(episode_returns, axis=0)

        all_weights.append(w_np)
        all_returns.append(mean_return)
    return np.array(all_weights), np.array(all_returns)

if __name__ == "__main__":
    fire.Fire(main)
