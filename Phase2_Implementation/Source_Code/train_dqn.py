import argparse
import random
from pathlib import Path

import torch
import numpy as np
import pandas as pd
import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt

from env.traffic_env import TrafficEnvironment
from agents.dqn_agent import DQNAgent
from evaluation.metrics import Metrics


# ==========================
# Project paths
# ==========================

BASE_DIR = Path(__file__).resolve().parent

MODELS_DIR = BASE_DIR / "models"
RESULTS_DIR = BASE_DIR / "results"


def main():

    # ==========================
    # Command-line arguments
    # ==========================

    parser = argparse.ArgumentParser(
        description="Multi-Agent DQN Traffic Signal Training"
    )

    parser.add_argument(
        "--episodes",
        type=int,
        default=100
    )

    parser.add_argument(
        "--scenario",
        choices=["low", "medium", "high", "unbalanced"],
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
        action="store_true",
        help="Disable neighbor information sharing"
    )

    args = parser.parse_args()

    if args.episodes < 1 or args.steps < 1:
        parser.error("Episodes and steps must be positive.")

    cooperative = not args.independent

    mode = (
        "cooperative"
        if cooperative
        else "independent"
    )

    # Keep the original default model paths
    # Separate additional experiments

    if (
        args.scenario == "medium"
        and cooperative
        and args.seed == 42
    ):

        model_dir = MODELS_DIR
        result_dir = RESULTS_DIR

    else:

        experiment_name = (
            f"{args.scenario}_{mode}_seed{args.seed}"
        )

        model_dir = MODELS_DIR / experiment_name
        result_dir = RESULTS_DIR / experiment_name

    model_dir.mkdir(parents=True, exist_ok=True)
    result_dir.mkdir(parents=True, exist_ok=True)

    # ==========================
    # Reproducibility
    # ==========================

    random.seed(args.seed)
    np.random.seed(args.seed)
    torch.manual_seed(args.seed)

    torch.set_num_threads(1)

    # ==========================
    # Environment and agents
    # ==========================

    env = TrafficEnvironment(
        scenario=args.scenario,
        cooperative=cooperative,
        max_steps=args.steps,
        seed=args.seed
    )

    agents = [
        DQNAgent(
            state_size=env.state_size,
            action_size=env.action_size
        )
        for _ in range(env.num_agents)
    ]

    results = []

    print("=" * 65)
    print("MULTI-AGENT DQN TRAFFIC SIGNAL TRAINING")
    print("=" * 65)

    print(f"Number of agents: {env.num_agents}")
    print(f"State size:       {env.state_size}")
    print(f"Action size:      {env.action_size}")
    print(f"Episodes:         {args.episodes}")
    print(f"Steps per episode:{args.steps}")
    print(f"Traffic scenario: {args.scenario}")
    print(f"Training mode:    {mode}")
    print(f"Random seed:      {args.seed}")

    print("=" * 65)

    # ==========================
    # Training loop
    # ==========================

    for episode in range(args.episodes):

        states = env.reset()

        metrics = Metrics()

        done = False

        while not done:

            # Select actions

            actions = [
                agents[i].act(states[i], training=True)
                for i in range(env.num_agents)
            ]

            # Apply actions

            next_states, rewards, done, info = env.step(
                actions
            )

            # Train each agent

            for i in range(env.num_agents):

                agents[i].remember(
                    states[i],
                    actions[i],
                    rewards[i],
                    next_states[i],
                    done
                )

                agents[i].train()

                # Update target network

                if env.current_step % 50 == 0:

                    agents[i].update_target()

            metrics.update(rewards, info)

            states = next_states

        # Reduce exploration

        for agent in agents:

            agent.decay_epsilon()

        # Calculate episode results

        result = metrics.calculate(info)

        result["episode"] = episode + 1
        result["epsilon"] = agents[0].epsilon
        result["scenario"] = args.scenario
        result["mode"] = mode
        result["seed"] = args.seed

        results.append(result)

        print(
            f"Episode {episode + 1}/{args.episodes} | "
            f"Reward: {result['cumulative_reward']:.2f} | "
            f"Queue: {result['average_queue']:.2f} | "
            f"Waiting: {result['total_waiting']} | "
            f"Throughput: {result['throughput']} | "
            f"Epsilon: {agents[0].epsilon:.3f}"
        )

    # ==========================
    # Save trained models
    # ==========================

    print("\nSaving trained models...")

    for i, agent in enumerate(agents):

        model_path = model_dir / f"dqn_agent_{i}.pth"

        agent.save(model_path)

        print(f"Saved: {model_path.name}")

    # ==========================
    # Save training results
    # ==========================

    df = pd.DataFrame(results)

    df.to_csv(
        result_dir / "dqn_training.csv",
        index=False
    )

    # ==========================
    # Generate training graphs
    # ==========================

    plot_metrics = {
        "cumulative_reward": "Cumulative Reward",
        "average_queue": "Average Network Queue Length",
        "total_waiting": "Total Waiting (Vehicle-Steps)",
        "throughput": "Throughput (Vehicles)",
        "epsilon": "Exploration Rate"
    }

    for metric, label in plot_metrics.items():

        plt.figure(figsize=(10, 5))

        plt.plot(
            df["episode"],
            df[metric],
            color="steelblue",
            alpha=0.4,
            label="Episode Result"
        )

        plt.plot(
            df["episode"],
            df[metric].rolling(
                window=10,
                min_periods=1
            ).mean(),
            color="darkorange",
            linewidth=2,
            label="10-Episode Moving Average"
        )

        plt.xlabel("Episode")
        plt.ylabel(label)

        plt.title(
            f"DQN Training - {label}\n"
            f"{args.scenario.capitalize()} Traffic | {mode}"
        )

        plt.legend()
        plt.grid(alpha=0.3)
        plt.tight_layout()

        plt.savefig(
            result_dir / f"{metric}.png",
            dpi=200
        )

        plt.close()

    # ==========================
    # Training summary
    # ==========================

    window = min(10, len(df))

    first_episodes = df.head(window)
    last_episodes = df.tail(window)

    summary = []

    for metric in [
        "cumulative_reward",
        "average_queue",
        "total_waiting",
        "throughput"
    ]:

        first_mean = first_episodes[metric].mean()
        last_mean = last_episodes[metric].mean()

        summary.append({
            "metric": metric,
            "first_episodes_mean": first_mean,
            "last_episodes_mean": last_mean
        })

    summary_df = pd.DataFrame(summary)

    summary_df.to_csv(
        result_dir / "training_summary.csv",
        index=False
    )

    print("\n" + "=" * 65)
    print("TRAINING SUMMARY")
    print("=" * 65)

    print(summary_df.to_string(index=False))

    print("\n" + "=" * 65)
    print("TRAINING COMPLETED SUCCESSFULLY")
    print("=" * 65)

    print(f"Models saved in:\n{model_dir}")
    print(f"\nResults saved in:\n{result_dir}")


if __name__ == "__main__":
    main()