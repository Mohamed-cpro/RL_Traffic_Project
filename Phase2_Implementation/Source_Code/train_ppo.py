import argparse
import random

from pathlib import Path

import numpy as np
import pandas as pd
import torch
import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt

from env.traffic_env import TrafficEnvironment
from agents.ppo_agent import PPOAgent


BASE = Path(__file__).resolve().parent


# ==========================================
# TRAINING FUNCTION
# ==========================================

def train(args):

    # Reproducibility

    random.seed(args.seed)

    np.random.seed(args.seed)

    torch.manual_seed(args.seed)

    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(args.seed)

    torch.set_num_threads(1)

    # Create environment

    env = TrafficEnvironment(
        scenario=args.scenario,
        cooperative=not args.independent,
        max_steps=args.steps,
        seed=args.seed
    )

    mode = (
        "independent"
        if args.independent
        else "cooperative"
    )

    # Output folders

    # ==========================================
# SEPARATE EXPERIMENT OUTPUTS
# ==========================================

    experiment_name = (
       f"ppo_{args.scenario}_"
    f"{mode}_seed{args.seed}"
    )

    if args.experiment_tag:

        experiment_name += f"_{args.experiment_tag}"

    model_dir = (
        BASE / "models" / experiment_name
    )

    result_dir = (
        BASE / "results" / experiment_name
    )

    model_dir.mkdir(
        parents=True,
        exist_ok=True
    )

    result_dir.mkdir(
        parents=True,
        exist_ok=True
    )

    # Create four PPO agents

    agents = [

        PPOAgent(
            state_size=env.state_size,
            action_size=env.action_size,
            lr=args.lr,
            gamma=args.gamma,
            clip=args.clip,
            epochs=args.epochs,
            batch_size=args.batch_size,
            entropy_coef=args.entropy_coef,
            reward_scale=args.reward_scale
        )

        for _ in range(env.num_agents)

    ]

    episode_results = []

    print("\n" + "=" * 55)

    print("PPO MULTI-AGENT TRAINING")

    print("=" * 55)

    print("Agents:", env.num_agents)

    print("Scenario:", args.scenario)

    print("Mode:", mode)

    print("Episodes:", args.episodes)

    print("Steps:", args.steps)

    print("=" * 55)

    # ======================================
    # EPISODE LOOP
    # ======================================

    for episode in range(args.episodes):

        states = env.reset()

        done = False

        info = {}

        cumulative_reward = 0.0

        queue_history = []

        action_counts = np.zeros(
            (env.num_agents, env.action_size),
            dtype=int
        )

        policy_losses = []
        value_losses = []
        entropy_values = []

        # ==================================
        # ENVIRONMENT LOOP
        # ==================================

        while not done:

            actions = []

            samples = []

            # Each intersection selects an action

            for i, agent in enumerate(agents):

                action, log_prob, value = (
                    agent.select_action(
                        states[i],
                        deterministic=False
                    )
                )

                actions.append(action)

                action_counts[i, action] += 1

                samples.append({

                    "state": states[i].copy(),

                    "action": action,

                    "log_prob": log_prob,

                    "value": value

                })

            # Execute actions

            next_states, rewards, done, info = env.step(
                actions
            )

            # Store transitions

            for i, agent in enumerate(agents):

                sample = samples[i]

                agent.remember(

                    state=sample["state"],

                    action=sample["action"],

                    logp=sample["log_prob"],

                    reward=rewards[i],

                    done=done,

                    value=sample["value"]

                )

            # Accumulate actual, unscaled rewards

            cumulative_reward += float(
                np.sum(rewards)
            )

            queue_history.append(
                info["queue_length"]
            )

            states = next_states

        # ==================================
        # UPDATE PPO AGENTS
        # ==================================

        for agent in agents:

            update_info = agent.update()

            if update_info:

                policy_losses.append(
                    update_info["policy_loss"]
                )

                value_losses.append(
                    update_info["value_loss"]
                )

                entropy_values.append(
                    update_info["entropy"]
                )

        # ==================================
        # CALCULATE EPISODE METRICS
        # ==================================

        total_actions = action_counts.sum()

        action_0 = int(
            action_counts[:, 0].sum()
        )

        action_1 = int(
            action_counts[:, 1].sum()
        )

        action_0_percentage = (
            action_0 / max(total_actions, 1)
        ) * 100

        action_1_percentage = (
            action_1 / max(total_actions, 1)
        ) * 100

        average_queue = float(
            np.mean(queue_history)
        )

        total_waiting = int(
            info["total_waiting"]
        )

        throughput = int(
            info["throughput"]
        )

        row = {

            "episode": episode + 1,

            "cumulative_reward": cumulative_reward,

            "average_queue": average_queue,

            "total_waiting": total_waiting,

            "throughput": throughput,

            "action_0_count": action_0,

            "action_1_count": action_1,

            "action_0_percentage": action_0_percentage,

            "action_1_percentage": action_1_percentage,

            "policy_loss": float(
                np.mean(policy_losses)
            ) if policy_losses else 0.0,

            "value_loss": float(
                np.mean(value_losses)
            ) if value_losses else 0.0,

            "entropy": float(
                np.mean(entropy_values)
            ) if entropy_values else 0.0,

            "scenario": args.scenario,

            "mode": mode,

            "seed": args.seed

        }

        episode_results.append(row)

        # ==================================
        # PRINT TRAINING PROGRESS
        # ==================================

        print(
            f"\nEpisode {episode + 1}/{args.episodes}"
        )

        print(
            f"Reward: {cumulative_reward:.2f}"
        )

        print(
            f"Average Queue: {average_queue:.2f}"
        )

        print(
            f"Total Waiting: {total_waiting}"
        )

        print(
            f"Throughput: {throughput}"
        )

        print(
            f"Action 0: {action_0_percentage:.2f}%"
        )

        print(
            f"Action 1: {action_1_percentage:.2f}%"
        )

        print(
            f"Entropy: {row['entropy']:.4f}"
        )

    # ======================================
    # SAVE TRAINED MODELS
    # ======================================

    for i, agent in enumerate(agents):

        agent.save(
            model_dir / f"ppo_agent_{i}.pth"
        )

    # ======================================
    # SAVE CSV RESULTS
    # ======================================

    df = pd.DataFrame(
        episode_results
    )

    csv_path = (
        result_dir / "ppo_training.csv"
    )

    df.to_csv(
        csv_path,
        index=False
    )

    # ======================================
    # GENERATE TRAINING GRAPHS
    # ======================================

    metrics = [

        "cumulative_reward",

        "average_queue",

        "total_waiting",

        "throughput",

        "action_0_percentage",

        "action_1_percentage",

        "entropy"

    ]

    for metric in metrics:

        fig, ax = plt.subplots(
            figsize=(10, 5)
        )

        ax.plot(
            df["episode"],
            df[metric],
            alpha=0.4,
            label="Episode"
        )

        ax.plot(
            df["episode"],
            df[metric].rolling(
                window=10,
                min_periods=1
            ).mean(),
            linewidth=2,
            label="10-episode moving average"
        )

        ax.set_xlabel("Episode")

        ax.set_ylabel(metric)

        ax.set_title(
            f"PPO Training - {metric}"
        )

        ax.legend()

        ax.grid(alpha=0.3)

        fig.tight_layout()

        fig.savefig(
            result_dir / f"{metric}.png",
            dpi=180
        )

        plt.close(fig)

    # ======================================
    # FINAL SUMMARY
    # ======================================

    print("\n" + "=" * 55)

    print("PPO TRAINING COMPLETED")

    print("=" * 55)

    print("Models saved:", model_dir)

    print("Results saved:", result_dir)

    print("\nLast episode results:")

    print(
        df.iloc[-1].to_string()
    )

    print("\nTraining CSV:", csv_path)

    print("=" * 55)


# ==========================================
# MAIN
# ==========================================

def main():

    parser = argparse.ArgumentParser(
        description="Multi-Agent PPO Traffic Signal Training"
    )

    parser.add_argument(
        "--episodes",
        type=int,
        default=100
    )

    parser.add_argument(
        "--scenario",
        choices=[
            "low",
            "medium",
            "high",
            "unbalanced"
        ],
        default="medium"
    )

    parser.add_argument(
        "--steps",
        type=int,
        default=200
    )

    parser.add_argument(
        "--seed",
        type=int,
        default=42
    )

    parser.add_argument(
        "--independent",
        action="store_true"
    )

    parser.add_argument(
        "--lr",
        type=float,
        default=1e-4
    )

    parser.add_argument(
        "--gamma",
        type=float,
        default=0.99
    )

    parser.add_argument(
        "--clip",
        type=float,
        default=0.2
    )

    parser.add_argument(
        "--epochs",
        type=int,
        default=5
    )

    parser.add_argument(
        "--batch-size",
        type=int,
        default=64
    )

    parser.add_argument(
        "--entropy-coef",
        type=float,
        default=0.03
    )

    parser.add_argument(
        "--reward-scale",
        type=float,
        default=0.01
    )
    parser.add_argument(
    "--experiment-tag",
    type=str,
    default="",
    help="Optional tag for separate experiments."
)

    args = parser.parse_args()

    if args.episodes < 1 or args.steps < 1:
        parser.error("Episodes and steps must be positive.")

    train(args)


if __name__ == "__main__":

    main()